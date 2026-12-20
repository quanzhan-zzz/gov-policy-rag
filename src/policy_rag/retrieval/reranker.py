import httpx

from policy_rag.config import Settings
from policy_rag.models import Chunk


class Reranker:
    """Rerank：local（sentence-transformers CrossEncoder，默认）| api（HTTP）| none（不重排）。

    统一输出 0~1 的 rerank_score：
    - local：CrossEncoder 单 logit 经 sigmoid 压到 0~1，可用 MIN_RELEVANCE 做相关性阈值
    - api：DashScope text-rerank 协议返回的 relevance_score
    - none：不重排，rerank_score = RRF 融合分数（阈值在 grade 节点里自动关闭）
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = (settings.rerank_provider or "local").strip().lower()
        self._cross_encoder = None

    @property
    def enabled(self) -> bool:
        return self.provider != "none"

    # ---------------- local CrossEncoder ----------------
    def _device(self) -> str:
        """auto 默认 cpu：实测本机（Apple Silicon）bge-reranker-base 上 CPU 比 MPS 快（14 chunks：1.45s vs 2.49s）。"""
        dev = (self.settings.rerank_local_device or "auto").strip().lower()
        if dev in {"cpu", "mps", "cuda"}:
            return dev
        return "cpu"

    def _local_model(self):
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            from policy_rag.embedding import ensure_local_model

            model_path = ensure_local_model(
                self.settings.rerank_local_model, self.settings.local_embedding_source
            )
            self._cross_encoder = CrossEncoder(
                model_path,
                device=self._device(),
                max_length=self.settings.rerank_max_length,
            )
        return self._cross_encoder

    def _rerank_local(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        model = self._local_model()
        pairs = [(query, c.text) for c in chunks]
        raw_scores = model.predict(
            pairs,
            batch_size=self.settings.rerank_batch_size,
            show_progress_bar=False,
        )
        out: list[Chunk] = []
        for c, s in zip(chunks, raw_scores):
            item = c.model_copy(deep=True)
            # sentence-transformers 的 CrossEncoder 对 num_labels=1 已内置 Sigmoid，predict 输出即 0~1 概率
            item.rerank_score = max(0.0, min(1.0, float(s)))
            out.append(item)
        out.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return out[:top_k]

    # ---------------- api（DashScope text-rerank 协议） ----------------
    def _rerank_api(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        payload = {
            "model": self.settings.rerank_model,
            "input": {"query": query, "documents": [c.text for c in chunks]},
            "parameters": {"top_n": min(top_k, len(chunks)), "return_documents": False},
        }
        headers = {
            "Authorization": f"Bearer {self.settings.rerank_api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = httpx.post(self.settings.rerank_api_url, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            results = resp.json()["output"]["results"]
        except Exception:
            for c in chunks:
                c.rerank_score = c.score
            return chunks[:top_k]
        out: list[Chunk] = []
        for r in results:
            idx = r.get("index")
            if idx is None or idx >= len(chunks):
                continue
            c = chunks[idx].model_copy(deep=True)
            c.rerank_score = float(r.get("relevance_score", 0.0))
            out.append(c)
        out.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return out[:top_k]

    def warmup(self) -> None:
        """启动预热：本地 CrossEncoder 提前加载（约 2s），避免首个请求冷启动。"""
        if self.provider == "local":
            self._local_model()

    # ---------------- 入口 ----------------
    def rerank(self, query: str, chunks: list[Chunk], top_k: int | None = None) -> list[Chunk]:
        top_k = top_k or self.settings.rerank_top_k
        if not chunks:
            return []
        if self.provider == "none":
            for c in chunks:
                c.rerank_score = c.score
            return chunks[:top_k]
        if self.provider == "local":
            return self._rerank_local(query, chunks, top_k)
        if self.provider == "api":
            if not self.settings.rerank_api_url:
                for c in chunks:
                    c.rerank_score = c.score
                return chunks[:top_k]
            return self._rerank_api(query, chunks, top_k)
        raise ValueError(f"未知 RERANK_PROVIDER：{self.provider}（可选 local / api / none）")
