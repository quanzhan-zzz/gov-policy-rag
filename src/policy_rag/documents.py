import re
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from policy_rag.config import Settings
from policy_rag.ingest.chunker import chunk_document
from policy_rag.ingest.indexer import (
    delete_doc_chunks,
    init_schema,
    load_all_chunks,
    upsert_chunks,
)
from policy_rag.ingest.loader import RawDoc, _clean, _guess_title, read_text
from policy_rag.job_store import JobStore
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.bm25 import BM25Index

ALLOWED_SUFFIXES = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

Report = Callable[[int, str], None]


class DocumentError(ValueError):
    """用户可读的文档处理错误（接口层转成 4xx）。"""


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    stem = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", stem).strip("_")
    return (stem or "document")[:80]


def _clamp(v: object, n: int) -> str:
    return str(v or "").strip()[:n]


def _check_date(v: str, label: str) -> str:
    v = (v or "").strip()
    if v and not _DATE_RE.match(v):
        raise DocumentError(f"{label}格式应为 YYYY-MM-DD：{v}")
    return v


class DocumentService:
    """文档管理：上传（后台任务 + 进度）、删除、重建 BM25。

    上传流程：解析 → 标题感知分块 → 分批本地 embedding → 写 pgvector → 重建 BM25。
    通过 create_upload_job() 创建任务（同步校验并立即返回 job_id），
    process_upload_job() 在后台线程执行，过程中更新 job 的 progress/message。
    """

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        bm25: BM25Index,
        job_store: JobStore | None = None,
    ):
        self.settings = settings
        self.llm = llm
        self.bm25 = bm25
        self._lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self.on_change = None  # 可选回调：文档入库/删除成功后通知（如让办事方案引用缓存失效）
        self._pending: dict[str, tuple[str, str, bytes, dict]] = {}
        # 任务状态放 Redis（TTL 24h，多 worker 共享）；Redis 不可用时 JobStore 自动用内存
        self.jobs = job_store or JobStore(
            settings.redis_url, ttl_seconds=settings.job_ttl_seconds
        )
        self.uploads_dir = settings.raw_dir / "uploads"

    # ---------------- 校验 ----------------
    def _validate(self, filename: str, data: bytes, meta: dict | None) -> tuple[str, str, str, dict]:
        name = Path(filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise DocumentError(
                f"不支持的文件类型「{suffix or '无扩展名'}」，支持：{', '.join(sorted(ALLOWED_SUFFIXES))}"
            )
        if not data:
            raise DocumentError("文件内容为空")
        if len(data) > MAX_UPLOAD_BYTES:
            raise DocumentError(f"文件过大（上限 {MAX_UPLOAD_BYTES // 1024 // 1024} MB）")
        if not self.llm.embedding_enabled:
            raise DocumentError("当前 EMBEDDING_PROVIDER=none，未启用向量，无法入库；请改为 local 或 openai")
        m = meta or {}
        clean = {
            "title": _clamp(m.get("title"), 200),
            "doc_number": _clamp(m.get("doc_number"), 80),
            "region": _clamp(m.get("region"), 40),
            "effective_date": _check_date(_clamp(m.get("effective_date"), 10), "生效日期"),
            "expiry_date": _check_date(_clamp(m.get("expiry_date"), 10), "失效日期"),
        }
        return name, suffix, _safe_stem(name), clean

    # ---------------- 任务：创建 / 查询 ----------------
    def create_upload_job(self, filename: str, data: bytes, meta: dict | None = None) -> str:
        name, suffix, stem, clean = self._validate(filename, data, meta)
        job_id = uuid.uuid4().hex[:12]
        self.jobs.create(
            job_id,
            {
                "filename": name,
                "doc_id": stem,
                "status": "queued",
                "progress": 0,
                "message": "排队中…",
                "result": None,
                "error": None,
                "created_at": time.time(),
            },
        )
        with self._pending_lock:
            self._pending[job_id] = (name, suffix, data, clean)
        return job_id

    def get_job(self, job_id: str) -> dict | None:
        return self.jobs.get(job_id)

    def _notify_change(self) -> None:
        cb = getattr(self, "on_change", None)
        if callable(cb):
            try:
                cb()
            except Exception:  # noqa: BLE001 - 回调失败不影响文档操作
                pass

    def _update_job(self, job_id: str, **fields) -> None:
        self.jobs.update(job_id, **fields)

    def process_upload_job(self, job_id: str) -> None:
        """后台执行上传任务（由 FastAPI BackgroundTasks 在线程池里调用）。"""
        with self._pending_lock:
            pending = self._pending.pop(job_id, None)
        if not pending:
            self._update_job(job_id, status="error", error="任务数据丢失", message="任务数据丢失")
            return
        name, suffix, data, meta = pending
        self._update_job(job_id, status="running", progress=2, message="正在保存文件…")

        def report(pct: int, msg: str) -> None:
            self._update_job(job_id, progress=max(0, min(100, int(pct))), message=msg)

        try:
            result = self._ingest(name, suffix, data, meta, report)
            self._update_job(job_id, status="done", progress=100, message="入库完成", result=result)
            self._notify_change()
        except DocumentError as exc:
            self._update_job(job_id, status="error", error=str(exc), message=str(exc))
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            self._update_job(job_id, status="error", error=err, message=err)

    # ---------------- 同步接口（脚本/测试兼容） ----------------
    def ingest_bytes(self, filename: str, data: bytes, meta: dict | None = None) -> dict:
        name, suffix, _stem, clean = self._validate(filename, data, meta)
        return self._ingest(name, suffix, data, clean)

    # ---------------- 入库核心 ----------------
    def _ingest(self, name: str, suffix: str, data: bytes, meta: dict, report: Report | None = None) -> dict:
        def rp(pct: int, msg: str) -> None:
            if report:
                report(pct, msg)

        stem = _safe_stem(name)
        doc_id = stem
        title = meta.get("title", "")
        doc_number = meta.get("doc_number", "")
        region = meta.get("region", "")
        effective_date = meta.get("effective_date", "")
        expiry_date = meta.get("expiry_date", "")

        with self._lock:
            rp(6, "正在保存文件…")
            self.uploads_dir.mkdir(parents=True, exist_ok=True)
            # 同名文档只保留一份上传文件（避免不同后缀重复）
            for old in self.uploads_dir.glob(f"{stem}.*"):
                if old.suffix.lower() in ALLOWED_SUFFIXES:
                    old.unlink(missing_ok=True)
            path = self.uploads_dir / f"{stem}{suffix}"
            path.write_bytes(data)

            rp(12, "正在解析文档内容…")
            try:
                text = _clean(read_text(path))
            except Exception as exc:  # noqa: BLE001
                path.unlink(missing_ok=True)
                raise DocumentError(f"解析失败：{type(exc).__name__}: {exc}") from exc
            if len(text) < 50:
                path.unlink(missing_ok=True)
                raise DocumentError("解析出的文本过短（扫描版 PDF 暂不支持 OCR）")

            rp(20, "正在按章节切分…")
            doc = RawDoc(
                doc_id=doc_id,
                text=text,
                title=title or _guess_title(text) or stem,
                doc_number=doc_number,
                region=region,
                effective_date=effective_date,
                expiry_date=expiry_date,
                source_file=str(path),
            )
            chunks = chunk_document(doc)
            total = len(chunks)
            rp(28, f"切分为 {total} 个分块，开始向量化…")

            # 分批 embedding，便于报告进度
            embeddings: list[list[float]] = []
            batch = max(1, self.settings.embedding_batch_size)
            done = 0
            for i in range(0, total, batch):
                part = chunks[i : i + batch]
                embeddings.extend(self.llm.embed([c.text for c in part]))
                done += len(part)
                rp(30 + int(55 * done / max(1, total)), f"本地向量化 {done}/{total} 个分块…")

            rp(87, "正在写入向量库（pgvector）…")
            init_schema(self.settings, self.llm.embedding_dim)
            replaced = delete_doc_chunks(self.settings, doc_id)
            n = upsert_chunks(self.settings, chunks, embeddings)

            rp(94, "正在重建关键词索引（BM25）…")
            total_chunks = self._refresh_bm25()
            rp(99, "整理结果…")

        return {
            "ok": True,
            "doc_id": doc_id,
            "title": doc.title,
            "chunks": n,
            "replaced_chunks": replaced,
            "total_chunks": total_chunks,
        }

    def _refresh_bm25(self) -> int:
        chunks = load_all_chunks(self.settings)
        self.bm25.rebuild(chunks)
        return len(chunks)

    # ---------------- 删除 ----------------
    def delete_document(self, doc_id: str) -> dict:
        with self._lock:
            removed = delete_doc_chunks(self.settings, doc_id)
            if removed == 0:
                raise DocumentError(f"文档不存在：{doc_id}")
            if self.uploads_dir.exists():
                for old in self.uploads_dir.glob(f"{doc_id}.*"):
                    if old.suffix.lower() in ALLOWED_SUFFIXES:
                        old.unlink(missing_ok=True)
            try:
                total = self._refresh_bm25()
            except Exception:
                total = 0
        self._notify_change()
        return {"ok": True, "doc_id": doc_id, "removed_chunks": removed, "total_chunks": total}
