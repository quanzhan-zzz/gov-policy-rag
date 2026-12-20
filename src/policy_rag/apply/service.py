"""边聊边办服务：意图路由（政策问答 ↔ 办事任务）+ 图执行 + 快照持久化。"""

import re
import time

from policy_rag.apply.builder import build_apply_graph
from policy_rag.apply.nodes import EXIT_RE, RESTART_RE, ApplyNodes, slot_rows
from policy_rag.apply.state import APPLY_NODE_LABELS, REQUIRED_SLOTS, SLOT_DEFS, TASK_NAME
from policy_rag.apply.store import ApplyStore
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.retriever import HybridRetriever

# 明确的第一人称办理意图（仅公租房事项已接入；其他事项不劫持，仍走政策问答）
_APPLY_CMD_RE = re.compile(r"(我想|我要|帮我|给我|打算|准备|想要).{0,6}(申请|办理|办|预约)")
_APPLY_DIRECT_RE = re.compile(r"(边聊边办|开始办理|开始申请)")
_QA_CUE_RE = re.compile(r"(怎么|如何|什么|哪些|咨询|请问|条件|标准|流程|时限|吗|？|\?)")
# 办事任务进行中：用户这句话像「政策问题」还是「补充信息」
_QUESTION_RE = re.compile(r"(多少|什么|哪些|怎么|如何|多久|哪里|在哪|电话|地址|吗|呢|是否|能不能|可不可以|[?？])")
_SLOT_CUE_RE = re.compile(
    r"(户籍|户口|新就业|外来务工|务工|中等偏下|住房困难|低收入|低保|"
    r"经办人|代办|委托|本人办|自己办|亲自|无房|有房|自有住房|(?<!公)租房|借住|"
    r"收入\s*\d|\d+\s*(元|块|万|千))"
)


class ApplyService:
    def __init__(
        self,
        settings,
        llm: LLMClient,
        retriever: HybridRetriever | None = None,
        store: ApplyStore | None = None,
        nodes: ApplyNodes | None = None,
    ):
        self.settings = settings
        self.store = store or ApplyStore(
            getattr(settings, "redis_url", None), getattr(settings, "redis_ttl_seconds", 7 * 24 * 3600)
        )
        self.nodes = nodes or ApplyNodes(llm=llm, retriever=retriever)
        self.graph = build_apply_graph(self.nodes)

    # ---------------- 路由：这轮走「边聊边办」还是「政策问答」 ----------------
    @staticmethod
    def is_apply_intent(message: str) -> bool:
        """是否第一人称发起「公租房申请」办理。问题式表达（怎么申请/需要什么材料）不劫持，交给 RAG。"""
        m = (message or "").strip()
        if not m or "公租房" not in m:
            return False
        if _APPLY_DIRECT_RE.search(m):
            return True
        if _QA_CUE_RE.search(m):
            return False
        if _APPLY_CMD_RE.search(m):
            return True
        return bool(re.search(r"(申请|办理)(一下)?公租房", m))

    def route(self, conversation_id: str, message: str) -> str:
        m = (message or "").strip()
        snap = self.store.get(conversation_id)
        active = bool(snap and snap.get("status") in {"collecting", "planned"})
        if active:
            if EXIT_RE.search(m) or RESTART_RE.search(m):
                return "apply"
            if _QUESTION_RE.search(m) and not _SLOT_CUE_RE.search(m):
                return "qa"  # 办到一半问政策 → 先答问题，任务状态保留
            return "apply"
        return "apply" if self.is_apply_intent(m) else "qa"

    # ---------------- 状态查询 / 清理 ----------------
    def snapshot(self, conversation_id: str) -> dict | None:
        return self.store.get(conversation_id)

    def clear(self, conversation_id: str) -> None:
        self.store.clear(conversation_id)

    def invalidate_caches(self) -> None:
        """知识库文档上传/删除后调用：清空方案引用缓存。"""
        self.nodes.invalidate_citations()

    def attach_precheck(self, conversation_id: str, case_id: str) -> None:
        """把卡片内预检的 case_id 写回任务快照（刷新/恢复会话后可重新拉取结果）。"""
        snap = self.store.get(conversation_id)
        if snap is None:
            raise ValueError(f"办事任务不存在：{conversation_id}")
        saved = {
            "status": snap.get("status") or "planned",
            "slots": snap.get("slots") or {},
            "plan": snap.get("plan"),
            "precheck_case_id": case_id,
        }
        self.store.save(conversation_id, saved)

    def _initial_state(self, conversation_id: str, message: str) -> dict:
        snap = self.store.get(conversation_id) or {}
        return {
            "message": message,
            "intent": "continue",
            "slots": dict(snap.get("slots") or {}),
            "missing": [],
            "plan": snap.get("plan"),
            "status": snap.get("status") or "collecting",
        }

    def _persist(self, conversation_id: str, state: dict) -> None:
        status = state.get("status") or "collecting"
        if status == "cancelled":
            self.store.clear(conversation_id)
            return
        prev = self.store.get(conversation_id) or {}
        slots = state.get("slots") or {}
        plan = state.get("plan")
        snapshot = {"status": status, "slots": slots, "plan": plan}
        # 槽位 / 方案没变（例如「好的」重申方案）→ 保留上次预检 case；信息或方案一变则作废
        if prev.get("precheck_case_id") and prev.get("slots") == slots and prev.get("plan") == plan:
            snapshot["precheck_case_id"] = prev["precheck_case_id"]
        self.store.save(conversation_id, snapshot)

    @staticmethod
    def _step_detail(node: str, delta: dict, state: dict) -> str:
        slots = state.get("slots") or {}
        missing = state.get("missing") or []
        if node == "extract":
            filled = sum(1 for k in REQUIRED_SLOTS if slots.get(k))
            detail = f"已收集 {filled}/{len(REQUIRED_SLOTS)} 项"
            detail += " · LLM 抽取" if state.get("llm_used") else " · 规则快速通道"
            if missing:
                detail += " · 待补：" + "、".join(SLOT_DEFS[k]["label"] for k in missing)
            return detail
        if node == "ask":
            return f"一次列出缺失的 {len(missing)} 项，等待用户补充"
        if node == "plan":
            plan = delta.get("plan") or state.get("plan") or {}
            return (
                f"材料 {len(plan.get('materials') or [])} 项 · 办理步骤 {len(plan.get('procedure') or [])} 步"
                f" · 政策引用 {len(plan.get('citations') or [])} 条"
            )
        if node == "reply":
            return "方案已生成，重申当前方案"
        if node == "cancel":
            return "已清除本次办理信息"
        return ""

    @staticmethod
    def _payload(state: dict, t0: float, conversation_id: str | None = None) -> dict:
        plan = state.get("plan") or {}
        status = state.get("status") or "collecting"
        card = dict(state.get("card") or {})
        card.setdefault("task", TASK_NAME)
        card.setdefault("status", status)
        card.setdefault("slots", slot_rows(state.get("slots") or {}))
        card.setdefault("missing", state.get("missing") or [])
        payload = {
            "mode": "apply",
            "answer": state.get("reply") or "",
            "citations": [
                {
                    "index": c.get("ref"),
                    "chunk_id": c.get("chunk_id", ""),
                    "doc_id": c.get("doc_id", ""),
                    "title": c.get("title", ""),
                    "section": c.get("section", ""),
                    "snippet": c.get("snippet", ""),
                }
                for c in (plan.get("citations") or [])
            ],
            "grounded": True,
            "confidence": 0.0,
            "refused": False,
            "intent": "apply_task" if status != "cancelled" else "apply_cancelled",
            "filters": {},
            "rewritten_queries": [],
            "chunks": [],
            "apply": card,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id
        return payload

    # ---------------- 对外执行 ----------------
    def run(self, conversation_id: str, message: str) -> dict:
        """非流式：跑一轮图，返回与 RAG `done` 对齐的 payload（mode=apply）。"""
        t0 = time.perf_counter()
        initial = self._initial_state(conversation_id, message)
        state = dict(initial)
        state.update(self.graph.invoke(initial) or {})
        self._persist(conversation_id, state)
        return self._payload(state, t0, conversation_id)

    def stream(self, conversation_id: str, message: str):
        """流式：逐步 yield step → token → done（字段与 /chat/stream 对齐，额外带 mode / apply）。"""
        t0 = time.perf_counter()
        initial = self._initial_state(conversation_id, message)
        state = dict(initial)

        def gen():
            for chunk in self.graph.stream(initial, stream_mode="updates"):
                for node, delta in (chunk or {}).items():
                    if not isinstance(delta, dict):
                        continue
                    state.update(delta)
                    yield {
                        "type": "step",
                        "node": node,
                        "label": APPLY_NODE_LABELS.get(node, node),
                        "detail": self._step_detail(node, delta, state),
                    }
            self._persist(conversation_id, state)
            payload = self._payload(state, t0, conversation_id)
            if payload["answer"]:
                yield {"type": "token", "delta": payload["answer"]}
            yield {"type": "done", **payload}

        return gen()
