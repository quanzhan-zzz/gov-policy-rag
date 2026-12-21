"""工具实现：政策检索 / 材料清单 / 办理指引 / 事项识别。

设计原则：
- **结构化返回值 + 明确边界**：读工具纯函数；写工具经 `DraftStore` 做两阶段确认/幂等/TTL，便于单测与替换持久化实现，也便于直接映射成 MCP tool / OpenAI function；
- **错误也是结构化数据**（返回 `{"error": ...}` 而不是抛异常），让模型能读到并自行纠正参数；
- **不在这里调 LLM**：工具只做确定性查询，避免 tool 内部再套一层生成导致不可控。
"""

import json
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

MatterId = Literal["gongzufang", "getihu"]

MATTER_ALIASES: dict[str, MatterId] = {
    "gongzufang": "gongzufang",
    "公租房": "gongzufang",
    "公租房申请": "gongzufang",
    "getihu": "getihu",
    "个体户": "getihu",
    "个体工商户": "getihu",
    "个体工商户信息确认": "getihu",
}

POLICY_DB: dict[str, dict[str, Any]] = {
    "gongzufang": {
        "name": "公租房申请",
        "materials": ["承诺书", "身份证"],
        "materials_note": "",
        "conditions": "家庭住房、收入和财产方面须符合所在地市、县人民政府规定的保障条件（具体收入线以当地公布为准）",
        "time_limit": "法定办结 55 个工作日，承诺办结 54 个工作日",
        "locations": "常州市天宁区红梅街道便民服务中心等 14 个街道窗口",
        "hotline": "0519-12345",
        "source": "公租房申请_详版",
    },
    "getihu": {
        "name": "个体工商户信息确认",
        "materials": [],
        "materials_note": "该事项政策原文办理材料表为空：无需自备纸质材料",
        "conditions": "个体工商户首次办理涉税事宜时，对税务机关依据外部信息交换系统获取的登记表单信息及其他税务管理信息进行确认",
        "time_limit": "即办件：法定办结 1 个工作日，承诺办结 1 个工作日",
        "locations": "常州市政务服务中心一号楼二楼办税服务厅 1-16 号综合服务窗口",
        "hotline": "12366",
        "source": "个体工商户信息确认_详版",
    },
}


# 可选注入的真实检索器（HybridRetriever）；None 时 search_policy 回退静态 POLICY_DB（单测/离线）
_RETRIEVER = None


def configure_retriever(retriever) -> None:
    """注入真实 HybridRetriever：之后 search_policy 走「向量 + BM25 + RRF + rerank」检索。"""
    global _RETRIEVER
    _RETRIEVER = retriever


def get_configured_retriever():
    return _RETRIEVER


class DraftStore:
    """材料清单草稿（写操作演示）：两阶段确认 + request_id 幂等 + 线程安全内存存储（TTL 1h）。"""

    def __init__(self, ttl_seconds: float = 3600.0, clock: Callable[[], float] | None = None):
        self.ttl = ttl_seconds
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._by_token: dict[str, dict] = {}
        self._by_request: dict[str, str] = {}

    def _purge(self, now: float) -> None:
        expired = [t for t, d in self._by_token.items() if now - d["created_at"] > self.ttl]
        for t in expired:
            d = self._by_token.pop(t)
            if d.get("request_id") and self._by_request.get(d["request_id"]) == t:
                self._by_request.pop(d["request_id"], None)

    def create(self, matter: str, applicant_type: str, note: str, request_id: str) -> dict:
        now = self._clock()
        with self._lock:
            self._purge(now)
            if request_id and request_id in self._by_request:
                token = self._by_request[request_id]
                return {"reused": True, "draft": dict(self._by_token[token]), "confirm_token": token}
            data = POLICY_DB[matter]
            token = uuid.uuid4().hex[:16]
            draft = {
                "draft_id": "draft-" + uuid.uuid4().hex[:8],
                "request_id": request_id,
                "matter": matter,
                "matter_name": data["name"],
                "materials": list(data["materials"]),
                "materials_note": data["materials_note"],
                "applicant_type": (applicant_type or "")[:40],
                "note": (note or "")[:200],
                "status": "pending_confirmation",
                "created_at": now,
            }
            self._by_token[token] = draft
            if request_id:
                self._by_request[request_id] = token
            return {"reused": False, "draft": dict(draft), "confirm_token": token}

    def confirm(self, token: str) -> dict | None:
        with self._lock:
            self._purge(self._clock())
            draft = self._by_token.get(token)
            if draft is None:
                return None
            if draft["status"] == "confirmed":
                return {"status": "already_confirmed", "draft": dict(draft)}
            draft["status"] = "confirmed"
            draft["confirmed_at"] = time.time()
            return {"status": "confirmed", "draft": dict(draft)}

    def list_drafts(self, limit: int | None = None) -> list[dict]:
        with self._lock:
            self._purge(self._clock())
            rows = sorted((dict(d) for d in self._by_token.values()), key=lambda d: d["created_at"], reverse=True)
            return rows[: max(1, int(limit))] if limit else rows

    def reset(self) -> None:
        with self._lock:
            self._by_token.clear()
            self._by_request.clear()


_DRAFTS = DraftStore()


def configure_draft_store(store) -> None:
    """注入草稿存储实现（默认内存 DraftStore；API 运行时可切到 PostgresDraftStore）。"""
    global _DRAFTS
    _DRAFTS = store


def get_draft_store():
    return _DRAFTS


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def normalize_matter(matter: str | None, query: str = "") -> str | None:
    """把 `gongzufang` / `公租房` / `个体户` 等写法统一；未知返回 None。"""
    for raw in (matter or "", query or ""):
        s = (raw or "").strip()
        if not s:
            continue
        if s in MATTER_ALIASES:
            return MATTER_ALIASES[s]
        if "公租房" in s:
            return "gongzufang"
        if "个体" in s or "两证" in s or "12366" in s:
            return "getihu"
    return None


def search_policy(query: str, matter: str = "") -> str:
    """检索政务政策知识库：优先走真实 HybridRetriever（向量+BM25+RRF+rerank），返回原文分块与引用元数据；未注入时回退静态政策库。

    Args:
        query: 用户问题或检索关键词，例如「公租房申请需要哪些材料」。
        matter: 可选事项 ID：gongzufang / getihu；留空则从 query 推断。
    """
    mid = normalize_matter(matter, query)
    retriever = _RETRIEVER
    if retriever is not None:
        try:
            chunks = retriever.retrieve([query], top_k=5, rerank_query=query)
        except Exception as exc:  # noqa: BLE001
            return _dump({"error": f"检索失败：{type(exc).__name__}: {exc}", "query": query, "matter": mid or "unknown"})
        results = []
        for i, c in enumerate(chunks or [], 1):
            meta = getattr(c, "meta", None)
            score = c.rerank_score if getattr(c, "rerank_score", None) is not None else getattr(c, "score", 0.0)
            results.append(
                {
                    "ref": i,
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": (getattr(meta, "title", "") if meta else "") or "",
                    "section": getattr(c, "section", "") or "",
                    "score": round(float(score or 0.0), 4),
                    "text": (c.text or "")[:600],
                }
            )
        if not results:
            return _dump(
                {
                    "query": query,
                    "matter": mid or "unknown",
                    "results": [],
                    "engine": "hybrid_bm25_vector_rerank",
                    "note": "知识库未检索到相关分块：不要编造，说明无法回答或建议拨打 12345 咨询",
                }
            )
        return _dump({"query": query, "matter": mid or "unknown", "results": results, "engine": "hybrid_bm25_vector_rerank"})
    # 静态回退（未注入检索器 / 单测 / 离线）
    if mid is None:
        return _dump(
            {
                "error": "无法确定事项，请补充「公租房」或「个体工商户」",
                "available_matters": ["gongzufang", "getihu"],
            }
        )
    data = POLICY_DB[mid]
    return _dump({"matter": mid, "query": query, **data, "engine": "static_policy_db"})


def list_materials(matter: MatterId) -> str:
    """列出某个事项需要的办理材料；无需材料时返回空数组与说明。

    Args:
        matter: 事项 ID，只能是 gongzufang（公租房申请）或 getihu（个体工商户信息确认）。
    """
    mid = normalize_matter(matter)
    if mid is None:
        return _dump({"error": f"未知事项：{matter}", "available_matters": ["gongzufang", "getihu"]})
    data = POLICY_DB[mid]
    return _dump(
        {
            "matter": mid,
            "name": data["name"],
            "materials": data["materials"],
            "note": data["materials_note"],
            "source": data["source"],
        }
    )


def get_service_info(matter: MatterId) -> str:
    """查询办理地点、办公时间与咨询/监督电话。

    Args:
        matter: 事项 ID：gongzufang 或 getihu。
    """
    mid = normalize_matter(matter)
    if mid is None:
        return _dump({"error": f"未知事项：{matter}", "available_matters": ["gongzufang", "getihu"]})
    data = POLICY_DB[mid]
    return _dump(
        {
            "matter": mid,
            "locations": data["locations"],
            "hours": "周一至周五 上午 9:00-12:00，下午 13:00-17:00（法定节假日除外）",
            "consult_hotline": data["hotline"],
            "source": data["source"],
        }
    )


def detect_matter(text: str) -> str:
    """从一句话里识别事项 ID（gongzufang / getihu / unknown）。用于路由，不调用 LLM。

    Args:
        text: 用户输入，例如「我想申请公租房」。
    """
    mid = normalize_matter("", text)
    return _dump({"matter": mid or "unknown", "text": text[:120]})


def create_checklist_draft(matter: MatterId, applicant_type: str = "", note: str = "", request_id: str = "") -> str:
    """（写操作，两阶段）生成办事材料清单草稿：第一次只返回待确认预览 + confirm_token，确认后才保存（当前为进程内演示存储）。

    Args:
        matter: 事项 ID：gongzufang 或 getihu。
        applicant_type: 申请人类型/情形，可空。
        note: 备注（如办理方式），可空。
        request_id: 幂等键（客户端生成；相同 request_id 重复调用返回同一草稿，不重复创建；留空自动生成）。
    """
    mid = normalize_matter(matter)
    if mid is None:
        return _dump({"error": f"未知事项：{matter}", "available_matters": ["gongzufang", "getihu"]})
    rid = (request_id or "").strip() or ("req-" + uuid.uuid4().hex[:10])
    res = _DRAFTS.create(mid, applicant_type, note, rid)
    draft = res["draft"]
    if draft["status"] == "confirmed":
        return _dump(
            {
                "status": "already_confirmed",
                "request_id": rid,
                "draft": draft,
                "reused": True,
                "note": "幂等命中：该 request_id 已确认过，未重复创建",
            }
        )
    return _dump(
        {
            "status": "pending_confirmation",
            "request_id": rid,
            "confirm_token": res["confirm_token"],
            "preview": draft,
            "reused": res["reused"],
            "note": "写操作需人工确认：请调用 confirm_checklist_draft(confirm_token) 确认，否则忽略即可（当前不会确认保存）",
        }
    )


def confirm_checklist_draft(confirm_token: str) -> str:
    """（写操作）确认材料清单草稿：凭 create_checklist_draft 返回的 confirm_token 保存（当前为进程内演示存储）；重复确认幂等。

    Args:
        confirm_token: create_checklist_draft 返回的确认 token。
    """
    token = (confirm_token or "").strip()
    if not token:
        return _dump({"error": "缺少 confirm_token"})
    res = _DRAFTS.confirm(token)
    if res is None:
        return _dump({"error": "confirm_token 不存在或已过期（草稿未保存）"})
    return _dump(res)


def list_checklist_drafts() -> str:
    """列出当前进程内保存的材料清单草稿（只读，调试/演示用）。"""
    drafts = _DRAFTS.list_drafts()
    return _dump(
        {"drafts": drafts, "total": len(drafts), "confirmed": sum(1 for d in drafts if d["status"] == "confirmed")}
    )


def reset_drafts_for_tests() -> None:
    _DRAFTS.reset()


# 工具注册表：name -> (callable, 是否只读)；False = 写操作（tool loop 会要求人工确认）
TOOL_REGISTRY = {
    "search_policy": (search_policy, True),
    "list_materials": (list_materials, True),
    "get_service_info": (get_service_info, True),
    "detect_matter": (detect_matter, True),
    "create_checklist_draft": (create_checklist_draft, False),
    "confirm_checklist_draft": (confirm_checklist_draft, False),
    "list_checklist_drafts": (list_checklist_drafts, True),
}


def call_tool(name: str, arguments: dict[str, Any] | str | None) -> str:
    """按名字调用工具，做参数校验并返回 JSON 字符串；任何错误都转成结构化错误。"""
    fn_entry = TOOL_REGISTRY.get(name)
    if fn_entry is None:
        return _dump({"error": f"未知工具：{name}", "available_tools": sorted(TOOL_REGISTRY)})
    fn, _readonly = fn_entry
    args = arguments
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError as exc:
            return _dump({"error": f"arguments 不是合法 JSON：{exc.msg}"})
    if not isinstance(args, dict):
        return _dump({"error": "arguments 必须是 JSON object"})
    try:
        return fn(**args)
    except TypeError as exc:
        return _dump({"error": f"参数不匹配：{exc}"})
    except Exception as exc:  # noqa: BLE001 - 工具错误要回给模型，不能打断 loop
        return _dump({"error": f"{type(exc).__name__}: {exc}"})
