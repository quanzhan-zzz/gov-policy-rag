"""边聊边办服务：事项路由（政策问答 ↔ 办事）+ 图执行 + 快照持久化 + 办事列表。"""

import re
import time

from policy_rag.apply.builder import build_apply_graph
from policy_rag.apply.matters import DEFAULT_MATTER_ID, MATTERS, Matter, resolve_matter_id
from policy_rag.apply.nodes import EXIT_RE, RESTART_RE, ApplyNodes
from policy_rag.apply.store import ApplyStore
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.retriever import HybridRetriever

# 明确的第一人称办理意图（目前接入两个事项；其他事项不劫持，仍走政策问答）
_APPLY_CMD_RE = re.compile(r"(我想|我要|帮我|给我|打算|准备|想要).{0,6}(申请|办理|办|预约|确认)")
_APPLY_DIRECT_RE = re.compile(r"(边聊边办|开始办理|开始申请|开始确认)")
_QA_CUE_RE = re.compile(r"(怎么|如何|什么|哪些|咨询|请问|条件|标准|流程|时限|吗|？|\?)")
# 办事任务进行中：用户这句话像「政策问题」还是「补充信息」
_QUESTION_RE = re.compile(r"(多少|什么|哪些|怎么|如何|多久|哪里|在哪|电话|地址|吗|呢|是否|能不能|可不可以|[?？])")
_FIRST_PERSON_RE = re.compile(r"(我|本人|自己|帮我|给我)")
_SLOT_CUE_RE = re.compile(
    r"(户籍|户口|新就业|外来务工|务工|中等偏下|住房困难|低收入|低保|"
    r"经办人|代办|委托|本人办|自己办|亲自|无房|有房|自有住房|(?<!公)租房|借住|"
    r"收入\s*\d|\d+\s*(元|块|万|千)|"
    r"首次|办税|涉税|两证整合|营业执照|电子税务局|网上办|窗口办|线下办|现场办)"
)


class ApplyService:
    def __init__(
        self,
        settings,
        llm: LLMClient,
        retriever: HybridRetriever | None = None,
        store: ApplyStore | None = None,
        nodes: ApplyNodes | None = None,
        matters: dict[str, Matter] | None = None,
    ):
        self.settings = settings
        self.matters = matters or MATTERS
        self.store = store or ApplyStore(
            getattr(settings, "redis_url", None), getattr(settings, "redis_ttl_seconds", 7 * 24 * 3600)
        )
        self.nodes = nodes or ApplyNodes(llm=llm, retriever=retriever, matters=self.matters)
        self.graph = build_apply_graph(self.nodes)

    # ---------------- 路由：这轮走「边聊边办」还是「政策问答」 ----------------
    @staticmethod
    def is_apply_intent(message: str) -> bool:
        """是否第一人称发起某个已接入事项的办理。问题式表达（怎么申请/需要什么材料）不劫持，交给 RAG。"""
        m = (message or "").strip()
        matter_id = resolve_matter_id(m)
        if not m or matter_id is None:
            return False
        if _APPLY_DIRECT_RE.search(m):
            return True
        if _QA_CUE_RE.search(m):
            return False
        if _APPLY_CMD_RE.search(m):
            return True
        return bool(re.search(r"(申请|办理|确认)(一下)?(公租房|个体工商户|个体户)", m))

    def route(self, conversation_id: str, message: str) -> str:
        m = (message or "").strip()
        snap = self.store.get(conversation_id)
        active = bool(snap and snap.get("status") in {"collecting", "planned"})
        resolved = resolve_matter_id(m)
        if active:
            if EXIT_RE.search(m) or RESTART_RE.search(m):
                return "apply"
            current = (snap or {}).get("matter_id") or DEFAULT_MATTER_ID
            if resolved and resolved != current and self.is_apply_intent(m):
                return "apply"  # 切换事项 → _initial_state 里清空旧任务重开
            if _QUESTION_RE.search(m) and not _SLOT_CUE_RE.search(m):
                return "qa"  # 办到一半问政策 → 先答问题，任务状态保留
            if _QUESTION_RE.search(m) and not _FIRST_PERSON_RE.search(m):
                return "qa"  # 非第一人称的提问（如「首次办税需要什么材料？」）不当作补充信息
            return "apply"
        return "apply" if self.is_apply_intent(m) else "qa"

    # ---------------- 状态查询 / 清理 / 缓存 ----------------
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
        saved = {k: snap[k] for k in ("status", "matter_id", "task", "slots", "plan") if k in snap}
        saved.setdefault("status", "planned")
        saved["precheck_case_id"] = case_id
        self.store.save(conversation_id, saved)

    def list_tasks(self, limit: int = 30) -> list[dict]:
        """「我的办事」列表：按更新时间倒序返回任务摘要。"""
        out: list[dict] = []
        for snap in self.store.list_snapshots(limit):
            cid = snap.get("conversation_id") or ""
            matter_id = snap.get("matter_id") or DEFAULT_MATTER_ID
            matter = self.matters.get(matter_id) or self.matters[DEFAULT_MATTER_ID]
            slots = snap.get("slots") or {}
            filled = sum(1 for k in matter.required_slots if slots.get(k))
            plan = snap.get("plan") or {}
            out.append(
                {
                    "kind": "apply",
                    "conversation_id": cid,
                    "matter_id": matter.id,
                    "task": snap.get("task") or matter.name,
                    "status": snap.get("status") or "collecting",
                    "filled": filled,
                    "total": len(matter.required_slots),
                    "has_plan": bool(plan),
                    "precheck_case_id": snap.get("precheck_case_id") or "",
                    "updated_at": snap.get("updated_at") or 0,
                    "summary": (plan.get("summary") or "")[:80],
                }
            )
        return out[:limit]

    def _initial_state(self, conversation_id: str, message: str) -> dict:
        snap = self.store.get(conversation_id) or {}
        resolved = resolve_matter_id(message)
        active = snap.get("status") in {"collecting", "planned"}
        matter_id = snap.get("matter_id") or resolved or DEFAULT_MATTER_ID
        if active and resolved and resolved != matter_id and self.is_apply_intent(message):
            # 切换事项：清空旧任务重新开始（如正在办个体户，又说「我想申请公租房」）
            matter_id = resolved
            snap = {}
        return {
            "message": message,
            "intent": "continue",
            "matter_id": matter_id,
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
        matter = self.nodes.matter_of(state)
        slots = state.get("slots") or {}
        plan = state.get("plan")
        snapshot = {
            "status": status,
            "matter_id": matter.id,
            "task": matter.name,
            "slots": slots,
            "plan": plan,
        }
        # 槽位 / 方案没变（例如「好的」重申方案）→ 保留上次预检 case；信息或方案一变则作废
        if prev.get("precheck_case_id") and prev.get("slots") == slots and prev.get("plan") == plan:
            snapshot["precheck_case_id"] = prev["precheck_case_id"]
        self.store.save(conversation_id, snapshot)

    @staticmethod
    def _step_detail(node: str, delta: dict, state: dict, matter: Matter) -> str:
        slots = state.get("slots") or {}
        missing = state.get("missing") or []
        if node == "extract":
            filled = sum(1 for k in matter.required_slots if slots.get(k))
            detail = f"已收集 {filled}/{len(matter.required_slots)} 项"
            detail += " · LLM 抽取" if state.get("llm_used") else " · 规则快速通道"
            if missing:
                detail += " · 待补：" + "、".join(matter.slot_defs[k].label for k in missing)
            return detail
        if node == "ask":
            return f"一次列出缺失的 {len(missing)} 项，等待用户补充"
        if node == "plan":
            plan = delta.get("plan") or state.get("plan") or {}
            mats = len(plan.get("materials") or [])
            mat_text = f"材料 {mats} 项" if mats else "无需自备材料"
            return (
                f"{mat_text} · 办理步骤 {len(plan.get('procedure') or [])} 步"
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
        card.setdefault("matter_id", state.get("matter_id") or DEFAULT_MATTER_ID)
        card.setdefault("task", MATTERS[DEFAULT_MATTER_ID].name)
        card.setdefault("status", status)
        card.setdefault("slots", [])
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
                    matter = self.nodes.matter_of(state)
                    yield {
                        "type": "step",
                        "node": node,
                        "label": {
                            "extract": "槽位抽取",
                            "ask": "追问缺失信息",
                            "plan": "生成办事方案",
                            "reply": "方案说明",
                            "cancel": "退出办理",
                        }.get(node, node),
                        "detail": self._step_detail(node, delta, state, matter),
                    }
            self._persist(conversation_id, state)
            payload = self._payload(state, t0, conversation_id)
            if payload["answer"]:
                yield {"type": "token", "delta": payload["answer"]}
            yield {"type": "done", **payload}

        return gen()
