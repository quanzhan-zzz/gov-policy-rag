import json
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

from langgraph.types import Command

from policy_rag.agents.precheck_builder import build_precheck_graph
from policy_rag.agents.precheck_nodes import PrecheckNodes
from policy_rag.config import Settings
from policy_rag.ingest.loader import _clean, read_text
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.retriever import HybridRetriever
from policy_rag.retrieval.vector_store import VectorStore

ALLOWED_SUFFIXES = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}
MAX_FILE_CHARS = 4000
CASE_TTL = 24 * 3600
CASE_PREFIX = "policyrag:precheck:"
CASE_IDX_KEY = "policyrag:precheck:idx"  # ZSET score=updated_at → case_id（「我的办事」列表用）
MAX_UPLOAD_FILES = 5                 # 一次预检最多上传 5 份材料
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 单个文件最大 10MB


class PrecheckError(ValueError):
    """用户可读的预检错误（接口层转 4xx）。"""


def validate_upload_files(files: list[tuple[str, bytes]]) -> None:
    """上传限额校验：最多 5 份、单文件 ≤ 10MB（避免超大请求拖垮预检线程池）。"""
    if len(files or []) > MAX_UPLOAD_FILES:
        raise PrecheckError(f"一次最多上传 {MAX_UPLOAD_FILES} 份材料文件")
    for name, data in files or []:
        if data is not None and len(data) > MAX_UPLOAD_BYTES:
            raise PrecheckError(
                f"文件「{name}」超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 限制"
            )


class PrecheckService:
    """办事材料预检服务：解析上传材料 → 跑 Multi-Agent 图（可中断等人工复核）→ 结果存 Redis。"""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        vector_store: VectorStore,
        bm25: BM25Index | None,
        reranker: Reranker,
    ):
        self.settings = settings
        self.retriever = HybridRetriever(settings, llm, vector_store, bm25, reranker)
        nodes = PrecheckNodes(llm=llm, retriever=self.retriever)
        self.graph = build_precheck_graph(nodes)

        self._mem_cases: OrderedDict[str, dict] = OrderedDict()
        self._client = None
        if redis_lib is not None and settings.redis_url:
            try:
                c = redis_lib.Redis.from_url(
                    settings.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=2.0,
                )
                c.ping()
                self._client = c
            except Exception:
                self._client = None

    # ---------------- case 存储（Redis 优先，内存兜底） ----------------
    def _save_case(self, case: dict) -> None:
        if self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.set(CASE_PREFIX + case["case_id"], json.dumps(case, ensure_ascii=False), ex=CASE_TTL)
                pipe.zadd(CASE_IDX_KEY, {case["case_id"]: float(case.get("updated_at") or time.time())})
                pipe.execute()
                return
            except Exception:
                pass
        self._mem_cases[case["case_id"]] = case
        self._mem_cases.move_to_end(case["case_id"])
        while len(self._mem_cases) > 200:
            self._mem_cases.popitem(last=False)

    def list_cases(self, limit: int = 30) -> list[dict]:
        """预检单列表（按 updated_at 倒序，给「我的办事」用）。"""
        limit = max(1, min(int(limit or 30), 100))
        cases: list[dict] = []
        if self._client is not None:
            try:
                ids = self._client.zrevrange(CASE_IDX_KEY, 0, max(0, limit * 2 - 1))
                if ids:
                    raw = self._client.mget([CASE_PREFIX + cid for cid in ids])
                    stale: list[str] = []
                    for cid, r in zip(ids, raw):
                        if not r:
                            stale.append(cid)
                            continue
                        try:
                            cases.append(json.loads(r))
                        except Exception:
                            stale.append(cid)
                    if stale:
                        self._client.zrem(CASE_IDX_KEY, *stale)
            except Exception:
                cases = []
        if not cases:
            cases = list(self._mem_cases.values())[::-1]
        out: list[dict] = []
        for case in sorted(cases, key=lambda c: float(c.get("updated_at") or 0), reverse=True)[:limit]:
            rep = case.get("final_report") or case.get("report") or {}
            out.append(
                {
                    "kind": "precheck",
                    "case_id": case.get("case_id") or "",
                    "status": case.get("status") or "",
                    "applicant_type": case.get("applicant_type") or "",
                    "needs_human_review": bool(case.get("needs_human_review")),
                    "summary": str(rep.get("summary") or "")[:80],
                    "updated_at": case.get("updated_at") or case.get("created_at") or 0,
                }
            )
        return out

    def get_case(self, case_id: str) -> dict | None:
        if self._client is not None:
            try:
                raw = self._client.get(CASE_PREFIX + case_id)
                if raw:
                    return json.loads(raw)
            except Exception:
                pass
        return self._mem_cases.get(case_id)

    # ---------------- 上传材料解析（复用 ingest.loader） ----------------
    def _parse_files(self, files: list[tuple[str, bytes]]) -> list[dict]:
        out: list[dict] = []
        for name, data in files or []:
            filename = Path(str(name or "file")).name
            suffix = Path(filename).suffix.lower()
            if suffix not in ALLOWED_SUFFIXES:
                out.append(
                    {
                        "filename": filename,
                        "readable": False,
                        "text": "",
                        "error": f"不支持的文件类型：{suffix or '无扩展名'}",
                    }
                )
                continue
            try:
                with TemporaryDirectory() as td:
                    p = Path(td) / filename
                    p.write_bytes(data)
                    text = _clean(read_text(p))
                if len(text) < 10:
                    out.append(
                        {
                            "filename": filename,
                            "readable": False,
                            "text": "",
                            "error": "解析文本过短（扫描件暂不支持 OCR）",
                        }
                    )
                else:
                    out.append(
                        {"filename": filename, "readable": True, "text": text[:MAX_FILE_CHARS], "error": ""}
                    )
            except Exception as exc:  # noqa: BLE001
                out.append(
                    {
                        "filename": filename,
                        "readable": False,
                        "text": "",
                        "error": f"解析失败：{type(exc).__name__}",
                    }
                )
        return out

    # ---------------- 状态 → 返回给前端的 case ----------------
    def _to_case(self, case_id: str, state: dict, status: str) -> dict:
        return {
            "case_id": case_id,
            "status": status,  # awaiting_review | done
            "report": state.get("report"),
            "final_report": state.get("final_report"),
            "issues": state.get("issues") or [],
            "materials_found": state.get("materials_found") or [],
            "policy_requirements": state.get("policy_requirements") or [],
            "policy_evidence": state.get("policy_evidence") or [],
            "applicant_type": state.get("applicant_type") or "",
            "needs_human_review": bool(state.get("needs_human_review")),
            "trace": state.get("trace") or [],
            "updated_at": time.time(),
        }

    def _status_of(self, case_id: str, state: dict) -> str:
        try:
            snap = self.graph.get_state({"configurable": {"thread_id": case_id}})
            if getattr(snap, "interrupts", None):
                return "awaiting_review"
        except Exception:
            pass
        if state.get("review_decision"):
            return "done"
        if "__interrupt__" in state or (state.get("needs_human_review") and not state.get("final_report")):
            return "awaiting_review"
        return "done"

    # ---------------- 对外接口 ----------------
    def start(self, self_report: str, files: list[tuple[str, bytes]]) -> dict:
        if not (self_report or "").strip() and not files:
            raise PrecheckError("请至少填写申请人自述，或上传一份材料文件")
        validate_upload_files(files)
        case_id = uuid.uuid4().hex[:12]
        parsed = self._parse_files(files)
        initial = {
            "case_id": case_id,
            "self_report": (self_report or "").strip(),
            "files": parsed,
            "iteration": 0,
            "trace": [],
        }
        cfg = {"configurable": {"thread_id": case_id}}
        state = self.graph.invoke(initial, cfg)
        status = self._status_of(case_id, state)
        case = self._to_case(case_id, state, status)
        case["created_at"] = case["updated_at"]
        self._save_case(case)
        return case

    def resume(self, case_id: str, decision: str, comment: str = "") -> dict:
        existing = self.get_case(case_id)
        if existing is None:
            raise PrecheckError(f"预检单不存在：{case_id}")
        if existing.get("status") != "awaiting_review":
            raise PrecheckError("该预检单当前不需要人工复核")
        decision = (decision or "").strip().lower()
        if decision not in {"approve", "needs_info", "reject"}:
            raise PrecheckError("decision 只能是 approve / needs_info / reject")
        cfg = {"configurable": {"thread_id": case_id}}
        state = self.graph.invoke(
            Command(resume={"decision": decision, "comment": comment or ""}), cfg
        )
        status = self._status_of(case_id, state)
        case = self._to_case(case_id, state, status)
        case["created_at"] = existing.get("created_at", case["updated_at"])
        self._save_case(case)
        return case
