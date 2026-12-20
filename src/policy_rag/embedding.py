import os
from pathlib import Path

import httpx

from policy_rag.config import Settings


def _cache_dir(model_name: str) -> Path:
    return Path.home() / ".cache" / "policy_rag" / "models" / model_name.replace("/", "__")


def _list_modelscope_blobs(client: httpx.Client, model_name: str) -> list[str]:
    api = f"https://www.modelscope.cn/api/v1/models/{model_name}/repo/files"
    r = client.get(api, params={"Revision": "master", "Recursive": "true"})
    r.raise_for_status()
    data = r.json()
    files = (data.get("Data") or {}).get("Files") or data.get("Files") or []
    blobs = [f["Path"] for f in files if f.get("Type") == "blob" and f.get("Path")]
    # 不需要的文件：文档、git 属性、onnx 副本、与 safetensors 重复的 pytorch bin
    skip = {"README.md", ".gitattributes", "configuration.json"}
    if "model.safetensors" in blobs:
        skip.add("pytorch_model.bin")
    return [b for b in blobs if b not in skip and not b.startswith("onnx/") and not b.endswith(".onnx")]


def download_from_modelscope(model_name: str, target_dir: Path) -> Path:
    """从 ModelScope 拉取 sentence-transformers 模型文件到 target_dir。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://www.modelscope.cn/api/v1/models/{model_name}/repo"
    timeout = httpx.Timeout(120.0, connect=15.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        blobs = _list_modelscope_blobs(client, model_name)
        for rel in blobs:
            dest = target_dir / rel
            if dest.exists() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            with client.stream("GET", base, params={"Revision": "master", "FilePath": rel}) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_bytes(1024 * 256):
                        f.write(chunk)
            tmp.replace(dest)
    return target_dir


class LocalEmbedder:
    """本地 embedding（sentence-transformers），不需要任何 Embedding API。

    默认 BAAI/bge-small-zh-v1.5：512 维，约 100MB，适合 20 万 chunk 以内的政策库。
    数据量大/效果要求高可换 BAAI/bge-m3（1024 维，约 2.2GB）。

    - LOCAL_EMBEDDING_SOURCE=modelscope（默认，国内快）：首次从 ModelScope 下载到
      ~/.cache/policy_rag/models/<模型名>/，失败时回退 HuggingFace（可配合 HF_ENDPOINT 镜像）
    - LOCAL_EMBEDDING_SOURCE=huggingface：直接走 HF 缓存
    - LOCAL_EMBEDDING_MODEL 也可以传本地目录路径
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
        source: str = "modelscope",
    ):
        self.model_name = model_name
        self.device = device
        self.source = (source or "modelscope").strip().lower()
        self._model = None

    def _resolve_model_path(self) -> str:
        p = Path(self.model_name).expanduser()
        if p.exists():
            return str(p)
        if self.source == "modelscope":
            cache_dir = _cache_dir(self.model_name)
            marker = cache_dir / "modules.json"
            if marker.exists() and marker.stat().st_size > 0:
                return str(cache_dir)
            try:
                print(f"[LocalEmbedder] 从 ModelScope 下载 {self.model_name} → {cache_dir} ...")
                download_from_modelscope(self.model_name, cache_dir)
                print("[LocalEmbedder] 下载完成")
                return str(cache_dir)
            except Exception as exc:  # 网络失败回退 HuggingFace
                print(f"[LocalEmbedder] ModelScope 下载失败（{exc}），回退 HuggingFace")
        return self.model_name

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - 依赖缺失时的提示
                raise RuntimeError(
                    "本地 embedding 需要安装 sentence-transformers：\n"
                    "  uv pip install -e '.[local]'\n"
                    "或改用 EMBEDDING_PROVIDER=none（纯 BM25，无需向量）"
                ) from exc
            self._model = SentenceTransformer(self._resolve_model_path(), device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vecs = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]


def build_local_embedder(settings: Settings) -> LocalEmbedder:
    return LocalEmbedder(
        settings.local_embedding_model,
        settings.local_embedding_device,
        settings.local_embedding_source,
    )

def ensure_local_model(model_name: str, source: str = "modelscope") -> str:
    """返回本地模型目录路径：本地目录直接用；否则从 ModelScope 下载（带缓存），失败回退 HuggingFace 模型名。"""
    p = Path(model_name).expanduser()
    if p.exists():
        return str(p)
    if (source or "modelscope").strip().lower() == "modelscope":
        cache_dir = _cache_dir(model_name)
        marker = cache_dir / "config.json"
        weights = cache_dir / "model.safetensors"
        if marker.exists() and weights.exists() and weights.stat().st_size > 0:
            return str(cache_dir)
        try:
            print(f"[models] 从 ModelScope 下载 {model_name} → {cache_dir} ...")
            download_from_modelscope(model_name, cache_dir)
            print("[models] 下载完成")
            return str(cache_dir)
        except Exception as exc:  # 网络失败回退 HuggingFace
            print(f"[models] ModelScope 下载失败（{exc}），回退 HuggingFace")
    return model_name
