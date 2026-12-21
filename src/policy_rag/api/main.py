import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from policy_rag.agents.precheck_service import PrecheckError, PrecheckService
from policy_rag.apply.nodes import precheck_text
from policy_rag.apply.service import ApplyService
from policy_rag.bad_cases import BadCaseService
from policy_rag.config import get_settings
from policy_rag.conversation import ConversationStore
from policy_rag.documents import DocumentError
from policy_rag.feedback import ALLOWED_REASONS, ALLOWED_VOTES, FeedbackStore
from policy_rag.ingest.indexer import get_document, list_documents
from policy_rag.observability import get_tracer
from policy_rag.pipeline import build_pipeline
from policy_rag.retrieval.retriever import HybridRetriever
from policy_rag.suggestions import suggest_followups
from policy_rag.tools.assistant_service import AssistantService
from policy_rag.tools.assistant_store import make_approval_store, make_draft_store

STATIC_DIR = Path(__file__).parent / "static"


def _warmup() -> None:
    """后台预热本地模型（embedding + CrossEncoder reranker + jieba），避免首个请求冷启动。"""
    try:
        pipeline = get_pipeline()
        if getattr(pipeline.llm, "embedding_enabled", False):
            pipeline.llm.embed(["预热"])
        if pipeline.reranker.enabled:
            pipeline.reranker.warmup()
        pipeline.bm25.search("预热", top_k=1)  # 触发 jieba 词典初始化
    except Exception as exc:  # noqa: BLE001
        print(f"[warmup] skipped: {type(exc).__name__}: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warmup, daemon=True, name="warmup").start()
    try:
        yield
    finally:
        get_tracer().flush()


app = FastAPI(title="政务政策问答 RAG · 边聊边办", version="0.9.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_pipeline = None
_precheck_service = None
_apply_service: ApplyService | None = None
_assistant_service: AssistantService | None = None
_bad_case_service: BadCaseService | None = None
_conversations = ConversationStore(get_settings().redis_url, get_settings().redis_ttl_seconds)
_feedback = FeedbackStore(get_settings().redis_url, get_settings().redis_ttl_seconds)


def _invalidate_apply_citations() -> None:
    """知识库文档变化后，让边聊边办方案引用的缓存失效（服务未初始化则无需处理）。"""
    if _apply_service is not None:
        _apply_service.invalidate_caches()


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline()
        _pipeline.service.on_change = _invalidate_apply_citations
    return _pipeline


class ChatRequest(BaseModel):
    question: str
    conversation_id: str | None = None


class AssistantRunRequest(BaseModel):
    question: str
    request_id: str | None = None


class AssistantConfirmRequest(BaseModel):
    confirmation_id: str
    approve: bool
    note: str = ""


NODE_LABELS = {
    "normalize": "意图识别",
    "direct": "直接回复",
    "rewrite": "查询改写",
    "retrieve": "混合检索",
    "grade": "相关性重排",
    "expand": "放宽条件重试",
    "generate": "生成回答",
    "verify": "依据校验",
    "regenerate": "严格模式重答",
    "finalize": "收尾",
    "refuse": "拒答",
}


def _step_detail(node: str, delta: dict) -> str:
    if node == "normalize":
        intent = delta.get("intent", "")
        filters = delta.get("filters") or {}
        parts = [f"意图：{intent}"]
        if filters:
            parts.append("条件：" + "，".join(f"{k}={v}" for k, v in filters.items()))
        return " · ".join(parts)
    if node == "rewrite":
        return f"生成 {len(delta.get('rewritten_queries') or [])} 条查询"
    if node == "retrieve":
        return f"召回候选 {len(delta.get('candidates') or [])} 个"
    if node == "grade":
        return f"重排保留 {len(delta.get('reranked') or [])} 个"
    if node == "generate":
        return f"生成 {len(delta.get('answer') or '')} 字"
    if node == "verify":
        conf = delta.get("confidence", 0) or 0
        return f"grounded={delta.get('grounded')} · 置信度 {float(conf):.2f}"
    if node == "direct":
        return "无需检索"
    if node == "refuse":
        return "无可靠依据，拒答"
    if node == "regenerate":
        return f"第 {delta.get('verify_retry', 1)} 次重答"
    if node == "expand":
        return "放宽过滤条件后重试"
    return ""


def _payload(state: dict, t0: float) -> dict:
    chunks = []
    for c in state.get("reranked") or []:
        meta = c.meta
        score = c.rerank_score if c.rerank_score is not None else c.score
        chunks.append(
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": meta.title if meta else "",
                "doc_number": meta.doc_number if meta else "",
                "section": c.section,
                "text": c.text,
                "score": round(float(score or 0.0), 4),
                "vector_rank": c.vector_rank,
                "bm25_rank": c.bm25_rank,
            }
        )
    intent = state.get("intent", "")
    refused = bool(state.get("refused", False))
    suggestions = (
        []
        if (refused or intent == "out_of_scope")
        else suggest_followups(state.get("question", ""), intent, state.get("answer", ""))
    )
    return {
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "grounded": state.get("grounded", False),
        "confidence": state.get("confidence", 0.0),
        "intent": intent,
        "filters": state.get("filters") or {},
        "rewritten_queries": state.get("rewritten_queries", []),
        "chunks": chunks,
        "refused": refused,
        "suggestions": suggestions,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _sse(obj: dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def get_apply_service() -> ApplyService:
    global _apply_service
    if _apply_service is None:
        p = get_pipeline()
        retriever = HybridRetriever(p.settings, p.llm, p.vector_store, p.bm25, p.reranker)
        _apply_service = ApplyService(p.settings, p.llm, retriever)
    return _apply_service


def get_assistant_service() -> AssistantService:
    """工具助手：真实混合检索 + Function Calling + Postgres 审批/草稿存储（失败回退内存）。"""
    global _assistant_service
    if _assistant_service is None:
        p = get_pipeline()
        retriever = HybridRetriever(p.settings, p.llm, p.vector_store, p.bm25, p.reranker)
        drafts = make_draft_store(p.settings.database_url)
        approvals = make_approval_store(p.settings.database_url)
        _assistant_service = AssistantService(
            p.settings,
            p.llm,
            retriever,
            approvals=approvals,
            drafts=drafts,
        )
    return _assistant_service


def get_bad_case_service() -> BadCaseService:
    global _bad_case_service
    if _bad_case_service is None:
        _bad_case_service = BadCaseService(get_settings(), _feedback, _conversations)
    return _bad_case_service


def _stream_apply(conv_id: str, question: str):
    """边聊边办 SSE：step → token → done（done 里带 mode=apply 与结构化卡片 apply）。"""
    def gen():
        with get_tracer().trace(
            "api.apply.stream",
            input={"question": question},
            session_id=conv_id,
            tags=["api", "apply", "stream"],
        ) as trace:
            try:
                for evt in _traced_iter(get_apply_service().stream(conv_id, question), trace):
                    if evt.get("type") == "done":
                        evt["conversation_id"] = conv_id
                        evt["trace_id"] = trace.trace_id
                        _conversations.append(conv_id, question, evt.get("answer", ""), evt)
                        trace.update_metadata(
                            {"mode": "apply", "matter": (evt.get("apply") or {}).get("matter_id", "")}
                        )
                        trace.set_output({"answer": evt.get("answer", ""), "mode": "apply"})
                    yield _sse(evt)
            except Exception as exc:  # noqa: BLE001
                trace.update_metadata({"error": f"{type(exc).__name__}: {exc}"})
                yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return gen()


def _traced_iter(iterator, trace):
    """让同步生成器每次 next() 都在当前调用上下文激活 trace。"""
    while True:
        with get_tracer().use_trace(trace):
            try:
                item = next(iterator)
            except StopIteration:
                return
        yield item


def _initial_state(question: str, conversation_id: str | None, stream_tokens: bool) -> dict:
    return {
        "question": question,
        "history": _conversations.get_history(conversation_id),
        "stream_tokens": stream_tokens,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    """status=ok；redis=ok（Redis 可用）/ memory（内存兜底）/ down（配置了但连不上）。"""
    return {"status": "ok", "redis": _conversations.status()}


# ---------------- 问答（多轮会话） ----------------


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    """一次性返回（非流式）。带 conversation_id 时会带上最近几轮历史，实现追问。"""
    t0 = time.perf_counter()
    conv_id = req.conversation_id or _conversations.new_id()
    with get_tracer().trace(
        "api.chat",
        input={"question": req.question},
        session_id=conv_id,
        tags=["api", "chat"],
    ) as trace:
        # 边聊边办：第一人称发起公租房申请（或已有进行中的办事任务）→ 走办事图；其余仍走 RAG 问答
        if get_apply_service().route(conv_id, req.question) == "apply":
            payload = get_apply_service().run(conv_id, req.question)
            payload["conversation_id"] = conv_id
            payload["trace_id"] = trace.trace_id
            _conversations.append(conv_id, req.question, payload.get("answer", ""), payload)
            trace.update_metadata(
                {"mode": "apply", "matter": (payload.get("apply") or {}).get("matter_id", "")}
            )
            trace.set_output({"answer": payload.get("answer", ""), "mode": "apply"})
            return payload
        state = get_pipeline().graph.invoke(_initial_state(req.question, conv_id, False))
        payload = _payload(state, t0)
        payload["conversation_id"] = conv_id
        payload["trace_id"] = trace.trace_id
        _conversations.append(conv_id, req.question, state.get("answer", ""), payload)
        trace.update_metadata(
            {
                "mode": "qa",
                "intent": payload.get("intent", ""),
                "grounded": payload.get("grounded"),
                "refused": payload.get("refused"),
            }
        )
        trace.set_output(
            {"answer": payload.get("answer", ""), "mode": "qa", "intent": payload.get("intent", "")}
        )
        return payload


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE：step（节点完成）→ token（逐字生成，custom 流）→ step … → done（含 conversation_id）。"""
    conv_id = req.conversation_id or _conversations.new_id()
    if get_apply_service().route(conv_id, req.question) == "apply":
        return StreamingResponse(
            _stream_apply(conv_id, req.question),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )
    graph = get_pipeline().graph

    def gen():
        t0 = time.perf_counter()
        state: dict = {"question": req.question}
        with get_tracer().trace(
            "api.chat.stream",
            input={"question": req.question},
            session_id=conv_id,
            tags=["api", "chat", "stream"],
        ) as trace:
            try:
                initial = _initial_state(req.question, conv_id, True)
                for mode, chunk in _traced_iter(
                    graph.stream(initial, stream_mode=["updates", "custom"]), trace
                ):
                    if mode == "custom":
                        if isinstance(chunk, dict) and chunk.get("type") == "token" and chunk.get("delta"):
                            yield _sse({"type": "token", "delta": chunk.get("delta", "")})
                        continue
                    for node, delta in (chunk or {}).items():
                        if not isinstance(delta, dict):
                            continue
                        state.update(delta)
                        yield _sse(
                            {
                                "type": "step",
                                "node": node,
                                "label": NODE_LABELS.get(node, node),
                                "detail": _step_detail(node, delta),
                            }
                        )
                payload = _payload(state, t0)
                payload["conversation_id"] = conv_id
                payload["trace_id"] = trace.trace_id
                _conversations.append(conv_id, req.question, state.get("answer", ""), payload)
                trace.update_metadata(
                    {
                        "mode": "qa",
                        "intent": payload.get("intent", ""),
                        "grounded": payload.get("grounded"),
                        "refused": payload.get("refused"),
                    }
                )
                trace.set_output({"answer": state.get("answer", ""), "mode": "qa"})
                yield _sse({"type": "done", **payload})
            except Exception as exc:  # noqa: BLE001
                trace.update_metadata({"error": f"{type(exc).__name__}: {exc}"})
                yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )



class RegenerateRequest(BaseModel):
    conversation_id: str
    turn_index: int | None = None


@app.post("/chat/regenerate")
def chat_regenerate(req: RegenerateRequest) -> StreamingResponse:
    """重答（仅最后一轮政策问答）：流式重新生成并原地替换该轮，不新增轮次；清除该轮旧反馈。"""
    conv = _conversations.get_conversation(req.conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"会话不存在：{req.conversation_id}")
    msgs = conv.get("messages") or []
    if not msgs:
        raise HTTPException(status_code=400, detail="会话没有可重答的轮次")
    idx = len(msgs) - 1 if req.turn_index is None else int(req.turn_index)
    if idx != len(msgs) - 1:
        raise HTTPException(status_code=400, detail="只支持重答最后一轮回答")
    last = msgs[idx]
    if str(last.get("mode") or "") == "apply":
        raise HTTPException(status_code=400, detail="办事任务不支持重答，请直接继续对话补充信息")
    question = str(last.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="该轮缺少原始问题，无法重答")
    graph = get_pipeline().graph
    conv_id = req.conversation_id

    def gen():
        t0 = time.perf_counter()
        state: dict = {"question": question}
        with get_tracer().trace(
            "api.chat.regenerate",
            input={"question": question, "turn_index": idx},
            session_id=conv_id,
            tags=["api", "chat", "regenerate"],
        ) as trace:
            try:
                initial = {
                    "question": question,
                    "history": _conversations.get_history(conv_id, exclude_last=True),
                    "stream_tokens": True,
                }
                for mode, chunk in _traced_iter(
                    graph.stream(initial, stream_mode=["updates", "custom"]), trace
                ):
                    if mode == "custom":
                        if isinstance(chunk, dict) and chunk.get("type") == "token" and chunk.get("delta"):
                            yield _sse({"type": "token", "delta": chunk.get("delta", "")})
                        continue
                    for node, delta in (chunk or {}).items():
                        if not isinstance(delta, dict):
                            continue
                        state.update(delta)
                        yield _sse(
                            {
                                "type": "step",
                                "node": node,
                                "label": NODE_LABELS.get(node, node),
                                "detail": _step_detail(node, delta),
                            }
                        )
                payload = _payload(state, t0)
                payload["conversation_id"] = conv_id
                payload["trace_id"] = trace.trace_id
                payload["regenerated"] = True
                payload["turn_index"] = idx
                _conversations.replace_last(conv_id, question, state.get("answer", ""), payload)
                _feedback.clear_turn(conv_id, idx)
                trace.update_metadata({"regenerated": True, "turn_index": idx})
                trace.set_output({"answer": state.get("answer", ""), "regenerated": True})
                yield _sse({"type": "done", **payload})
            except Exception as exc:  # noqa: BLE001
                trace.update_metadata({"error": f"{type(exc).__name__}: {exc}"})
                yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )



# ---------------- 对话历史 ----------------


@app.get("/conversations")
def conversations_api(limit: int = 30) -> dict:
    """会话列表（按更新时间倒序）——给前端「对话历史」侧栏用。"""
    return {"conversations": _conversations.list_conversations(limit=limit)}


@app.get("/conversations/{conversation_id}")
def conversation_detail_api(conversation_id: str) -> dict:
    """某个会话的完整轮次（question + answer + citations + intent ...），刷新页面后恢复对话用。

    每条轮次合并该轮的反馈（`feedback`：up/down + reason + comment），前端恢复时直接回显。
    """
    conv = _conversations.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"会话不存在：{conversation_id}")
    for i, msg in enumerate(conv.get("messages") or []):
        fb = _feedback.get_turn(conversation_id, i)
        if fb:
            msg["feedback"] = fb
    return conv


@app.delete("/conversations/{conversation_id}")
def delete_conversation_api(conversation_id: str) -> dict:
    existed = _conversations.delete_conversation(conversation_id)
    if _apply_service is not None:
        _apply_service.clear(conversation_id)  # 同步清理办事快照，避免孤儿任务
    _feedback.clear_conversation(conversation_id)
    if not existed:
        raise HTTPException(status_code=404, detail=f"会话不存在：{conversation_id}")
    return {"ok": True, "conversation_id": conversation_id}


# ---------------- 边聊边办（对话式办事引导：槽位 + 办事方案 + 预检入口） ----------------


@app.get("/apply")
def apply_list_api(limit: int = 30) -> dict:
    """「我的办事」：办事实务列表（按更新时间倒序，含事项/状态/槽位进度/预检 case）。"""
    return {"applies": get_apply_service().list_tasks(limit=limit)}


@app.get("/apply/{conversation_id}")
def apply_state_api(conversation_id: str) -> dict:
    """当前会话的办事任务快照（matter_id / status / slots / plan / precheck_case_id）；没有则 null。"""
    return {"apply": get_apply_service().snapshot(conversation_id)}


@app.delete("/apply/{conversation_id}")
def apply_clear_api(conversation_id: str) -> dict:
    """退出/清除当前办事任务。"""
    get_apply_service().clear(conversation_id)
    return {"ok": True, "conversation_id": conversation_id}


# ---------------- AI 工具助手（Function Calling / MCP + 人工审批） ----------------


@app.post("/assistant/run")
def assistant_run_api(req: AssistantRunRequest) -> dict:
    """跑一次工具循环；遇到写操作返回 pending_confirmation，不自动执行。"""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="question 最长 1000 字")
    request_id = (req.request_id or "").strip()
    if len(request_id) > 120:
        raise HTTPException(status_code=400, detail="request_id 最长 120 字符")
    with get_tracer().trace(
        "api.assistant.run",
        input={"question": question, "request_id": request_id},
        session_id=request_id or None,
        tags=["api", "assistant", "tool"],
    ) as trace:
        try:
            result = get_assistant_service().run(question, request_id or None)
            trace.update_metadata(
                {
                    "status": result.get("status"),
                    "tool_names": [t.get("name") for t in (result.get("tool_trace") or [])],
                    "confirmation_id": (
                        (result.get("pending_confirmation") or {}).get("confirmation_id")
                    ),
                }
            )
            trace.set_output(
                {
                    "status": result.get("status"),
                    "answer": result.get("answer", ""),
                    "request_id": result.get("request_id"),
                }
            )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"工具助手调用失败：{type(exc).__name__}: {exc}") from exc


@app.post("/assistant/confirm")
def assistant_confirm_api(req: AssistantConfirmRequest) -> dict:
    """人工确认/拒绝审批单；重复确认幂等，拒绝永不执行写工具。"""
    with get_tracer().trace(
        "api.assistant.confirm",
        input={
            "confirmation_id": req.confirmation_id,
            "approve": req.approve,
            "note": req.note,
        },
        metadata={"tool": "assistant_approval"},
        tags=["api", "assistant", "approval"],
    ) as trace:
        try:
            result = get_assistant_service().confirm(
                req.confirmation_id.strip(), bool(req.approve), (req.note or "").strip()
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"审批执行失败：{type(exc).__name__}: {exc}") from exc
        if result is None:
            raise HTTPException(status_code=404, detail=f"审批单不存在：{req.confirmation_id}")
        trace.update_metadata(
            {"status": result.get("status"), "request_id": result.get("request_id")}
        )
        trace.set_output(
            {
                "status": result.get("status"),
                "answer": result.get("answer", ""),
                "reused": result.get("reused"),
            }
        )
        return result


@app.get("/assistant/drafts")
def assistant_drafts_api(limit: int = 50) -> dict:
    """已确认的材料清单草稿列表。"""
    return get_assistant_service().list_drafts(limit=limit)


@app.get("/assistant/approvals")
def assistant_approvals_api(limit: int = 30) -> dict:
    """最近人工审批审计记录（pending/approved/rejected/failed/expired）。"""
    return get_assistant_service().list_approvals(limit=limit)


@app.post("/apply/{conversation_id}/precheck")
async def apply_precheck_api(
    conversation_id: str,
    files: list[UploadFile] = File(default=[]),
) -> dict:
    """边聊边办卡片内预检：用当前槽位拼出自述 → 跑 Multi-Agent 预检 → case_id 写回任务快照。

    刷新/恢复会话时前端按快照里的 precheck_case_id 调 `GET /precheck/{case_id}` 还原结果。
    """
    apply_service = get_apply_service()
    snap = await run_in_threadpool(apply_service.snapshot, conversation_id)
    if not snap or snap.get("status") != "planned":
        raise HTTPException(status_code=400, detail="当前会话没有可预检的办事方案")
    plan = snap.get("plan") or {}
    if plan.get("precheck_enabled") is False:
        raise HTTPException(status_code=400, detail="该事项无需材料预检，按办理路径核对登记信息即可")
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一份材料文件")
    payload = [(f.filename or "file", await f.read()) for f in files]
    self_report = (snap.get("plan") or {}).get("precheck_text") or precheck_text(snap.get("slots") or {})
    service = get_precheck_service()
    with get_tracer().trace(
        "api.apply.precheck",
        input={"conversation_id": conversation_id, "files": [name for name, _ in payload]},
        session_id=conversation_id,
        tags=["api", "apply", "precheck"],
    ) as trace:
        try:
            case = await run_in_threadpool(service.start, self_report, payload)
            await run_in_threadpool(apply_service.attach_precheck, conversation_id, case["case_id"])
            trace.update_metadata({"case_id": case.get("case_id"), "status": case.get("status")})
            trace.set_output({"case_id": case.get("case_id"), "status": case.get("status")})
            return case
        except PrecheckError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- 办事材料预检（Multi-Agent：Supervisor + 4 子 Agent + 人工复核） ----------------


class ReviewRequest(BaseModel):
    decision: str          # approve | needs_info | reject
    comment: str = ""


def get_precheck_service() -> PrecheckService:
    global _precheck_service
    if _precheck_service is None:
        p = get_pipeline()
        _precheck_service = PrecheckService(
            p.settings, p.llm, p.vector_store, p.bm25, p.reranker
        )
    return _precheck_service


@app.post("/precheck")
async def precheck_api(
    self_report: str = Form(""),
    files: list[UploadFile] = File(default=[]),
) -> dict:
    """上传申请人自述 + 材料文件 → 跑 Multi-Agent 预检。

    返回 `status`：`done`（无需人工复核，含 final_report）或 `awaiting_review`（等人工 approve/needs_info/reject）。
    """
    payload = [(f.filename or "file", await f.read()) for f in files]
    service = get_precheck_service()
    with get_tracer().trace(
        "api.precheck.start",
        input={"self_report": self_report[:500], "files": [name for name, _ in payload]},
        tags=["api", "precheck"],
    ) as trace:
        try:
            case = await run_in_threadpool(service.start, self_report, payload)
            trace.update_metadata({"case_id": case.get("case_id"), "status": case.get("status")})
            trace.set_output({"case_id": case.get("case_id"), "status": case.get("status")})
            return case
        except PrecheckError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/precheck")
def precheck_list_api(limit: int = 30) -> dict:
    """「我的办事」：预检单列表（按更新时间倒序，含 status / 申请人类型 / 摘要）。"""
    return {"cases": get_precheck_service().list_cases(limit=limit)}


@app.get("/precheck/{case_id}")
def precheck_detail_api(case_id: str) -> dict:
    case = get_precheck_service().get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"预检单不存在：{case_id}")
    return case


@app.post("/precheck/{case_id}/review")
def precheck_review_api(case_id: str, req: ReviewRequest) -> dict:
    """人工复核：resume 被 interrupt 挂起的图，写回 review_decision 并 finalize。"""
    service = get_precheck_service()
    with get_tracer().trace(
        "api.precheck.review",
        input={"case_id": case_id, "decision": req.decision, "comment": req.comment},
        session_id=case_id,
        tags=["api", "precheck", "human-review"],
    ) as trace:
        try:
            case = service.resume(case_id, req.decision, req.comment)
            trace.update_metadata({"status": case.get("status")})
            trace.set_output({"case_id": case_id, "status": case.get("status")})
            return case
        except PrecheckError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- 答案反馈（👍/👎 + 原因，Redis 存储；供质量分析 / 回显） ----------------


class FeedbackRequest(BaseModel):
    conversation_id: str
    turn_index: int              # 会话内第几轮（0 起，对应 /conversations/{id} 的 messages 下标）
    vote: str                    # up | down
    reason: str = ""             # "" | wrong_answer | bad_citation | outdated | other（仅在 down 时有意义）
    comment: str = ""


class PromoteBadCaseRequest(BaseModel):
    gold_answer: str
    key_points: list[str] = Field(default_factory=list)
    expected_behavior: str = "answer"
    category: str = ""
    difficulty: str = "medium"
    must_not: list[str] = Field(default_factory=list)
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    note: str = ""


class IgnoreBadCaseRequest(BaseModel):
    note: str = ""


@app.post("/feedback")
def feedback_api(req: FeedbackRequest) -> dict:
    """给某条回答提交/修改反馈（同一轮再次提交覆盖）。"""
    vote = (req.vote or "").strip().lower()
    if vote not in ALLOWED_VOTES:
        raise HTTPException(status_code=400, detail="vote 只能是 up / down")
    reason = (req.reason or "").strip()
    if reason not in ALLOWED_REASONS:
        raise HTTPException(status_code=400, detail="reason 不在允许范围：wrong_answer / bad_citation / outdated / other")
    if len(req.comment or "") > 300:
        raise HTTPException(status_code=400, detail="comment 最长 300 字")
    conv = _conversations.get_conversation(req.conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"会话不存在：{req.conversation_id}")
    msgs = conv.get("messages") or []
    if not 0 <= req.turn_index < len(msgs):
        raise HTTPException(status_code=400, detail=f"turn_index 超出范围（0..{len(msgs) - 1}）")
    mode = str(msgs[req.turn_index].get("mode") or "qa")
    record = _feedback.add(
        req.conversation_id, req.turn_index, vote, reason if vote == "down" else "", req.comment, mode
    )
    trace_id = str(msgs[req.turn_index].get("trace_id") or "")
    if trace_id:
        get_tracer().score_trace(
            trace_id,
            "user.feedback",
            1.0 if vote == "up" else 0.0,
            comment=(reason + " " + (req.comment or "")).strip(),
        )
    return {"ok": True, "feedback": record}


@app.get("/feedback/stats")
def feedback_stats_api() -> dict:
    """反馈聚合：总量 / 好评率 / 踩的原因分布 / 问答与办事分布 / 最近 10 条。"""
    return _feedback.stats()


# ---------------- Bad Case 回流工作台（反馈/拒答 → 人工复核 → 评测集） ----------------


@app.get("/bad-cases")
def bad_cases_api(status: str = "", source: str = "", limit: int = 50) -> dict:
    """聚合点踩、拒答、grounded=false、judge 不一致样本；带决策快照。"""
    return get_bad_case_service().list_cases(status=status, source=source, limit=limit)


@app.post("/bad-cases/{case_id}/promote")
def bad_case_promote_api(case_id: str, req: PromoteBadCaseRequest) -> dict:
    """人工补 gold_answer/key_points 后追加 promoted_questions.jsonl。"""
    try:
        result = get_bad_case_service().promote(case_id, req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"Bad Case 不存在：{case_id}")
    return result


@app.post("/bad-cases/{case_id}/ignore")
def bad_case_ignore_api(case_id: str, req: IgnoreBadCaseRequest) -> dict:
    try:
        result = get_bad_case_service().ignore(case_id, req.note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"Bad Case 不存在：{case_id}")
    return result


@app.post("/bad-cases/{case_id}/reopen")
def bad_case_reopen_api(case_id: str) -> dict:
    try:
        result = get_bad_case_service().reopen(case_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"Bad Case 不存在：{case_id}")
    return result


# ---------------- 知识库：列表 / 上传（后台任务 + 进度）/ 详情 / 删除 ----------------


@app.get("/documents")
def documents_api() -> dict:
    docs = list_documents(get_pipeline().settings)
    return {"documents": docs, "total_chunks": sum(int(d.get("chunks") or 0) for d in docs)}


@app.post("/documents/upload", status_code=202)
async def upload_document_api(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(""),
    doc_number: str = Form(""),
    region: str = Form(""),
    effective_date: str = Form(""),
    expiry_date: str = Form(""),
) -> dict:
    """上传：同步校验后立即返回 job_id（202），解析/向量化/入库在后台线程执行。

    轮询 GET /documents/jobs/{job_id} 查看 progress / message / status(done|error)。
    """
    data = await file.read()
    meta = {
        "title": title,
        "doc_number": doc_number,
        "region": region,
        "effective_date": effective_date,
        "expiry_date": expiry_date,
    }
    pipeline = get_pipeline()
    try:
        job_id = pipeline.service.create_upload_job(file.filename or "document.txt", data, meta)
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    background_tasks.add_task(pipeline.service.process_upload_job, job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/documents/jobs/{job_id}")
def upload_job_api(job_id: str) -> dict:
    job = get_pipeline().service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"任务不存在：{job_id}")
    return job


@app.get("/documents/{doc_id}")
def document_detail_api(doc_id: str) -> dict:
    """文档详情 + 全部分块（按顺序），用于预览。"""
    detail = get_document(get_pipeline().settings, doc_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"文档不存在：{doc_id}")
    return detail


@app.delete("/documents/{doc_id}")
def delete_document_api(doc_id: str) -> dict:
    pipeline = get_pipeline()
    try:
        return pipeline.service.delete_document(doc_id)
    except DocumentError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
