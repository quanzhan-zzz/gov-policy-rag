"""边聊边办 · 通用图节点：槽位抽取 → 追问 / 方案生成 / 重申 / 退出。

事项差异（槽位、规则、材料/流程/时限、引用关键词）在 `matters.py` 的 Matter 配置里；
本文件只放通用流程：
- 槽位抽取 = 规则快通道 + LLM 兜底口语线索（见 `needs_llm_extract`）；
- 方案由事项规则 + 政策原文引用生成（不让 LLM 判资格）；
- 引用按事项缓存（知识库文档变更时由 ApplyService.invalidate_caches 失效）。
"""

import json
import re
import time
from typing import Any

from policy_rag.apply.matters import (
    DEFAULT_MATTER_ID,
    GONGZUFANG,
    MATTERS,
    Matter,
)
from policy_rag.apply.state import ApplyState
from policy_rag.llm import prompts
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.retriever import HybridRetriever

EXIT_RE = re.compile(r"(不办了|不想办了|取消办理|取消申请|退出办理|退出|算了不办)")
RESTART_RE = re.compile(r"(重新开始|重新办理|从头开始|重来)")

# 「好的/谢谢」这类没有新信息的回复：不调 LLM（保持方案不变，直接重申卡片）
_SOCIAL_RE = re.compile(
    r"^(好的?|好滴|好嘞|嗯+|哦+|知道了|明白了|收到|谢谢(你)?|感谢|行|可以|ok|okay)[。.!！~～\s]*$",
    re.I,
)
# 规则抽到槽位后，若句子里还有这些「规则覆盖不到的口语线索」，仍交给 LLM 兜底
_SOFT_CUE_RE = re.compile(
    r"(毕业|刚工作|上班|打工|退休|失业|创业|个体|困难户|新市民|外地人|本地人|"
    r"人才引进|落户|收入不高|收入较低|收入低|几千)"
)
# 规则没抽到槽位时，只有句子里出现槽位线索才需要 LLM（「我想申请公租房 / 确认个体户」这类纯发起指令直接快速通过）
_ANY_SLOT_CUE_RE = re.compile(
    r"(户籍|户口|新就业|外来务工|务工|中等偏下|住房困难|低收入|低保|"
    r"经办人|代办|委托|本人办|自己办|亲自|无房|有房|自有住房|(?<!公)租房|借住|"
    r"收入\s*\d|\d+\s*(元|块|万|千)|毕业|刚工作|上班|打工|退休|失业|创业|"
    r"首次|办税|涉税|两证|营业执照|网上办|窗口|电子税务局)"
)


def _rule_intent(text: str) -> str:
    if EXIT_RE.search(text or ""):
        return "cancel"
    if RESTART_RE.search(text or ""):
        return "restart"
    return ""


def needs_llm_extract(message: str, rule: dict[str, str], rule_intent: str) -> bool:
    """槽位抽取的 LLM 快速通道：常见回答/纯指令/社交句只用规则，省掉一次 LLM 往返。

    仍会调 LLM 的两类情况：
    - 规则已抽到槽位，但句子里有规则覆盖不到的口语线索（如「刚毕业」可能隐含申请人类型）；
    - 规则没抽到槽位，但句子里有槽位线索（交给 LLM 兜底口语表达）。
    """
    msg = (message or "").strip()
    if not msg or rule_intent:
        return False
    if _SOCIAL_RE.match(msg):
        return False
    if rule:
        return bool(_SOFT_CUE_RE.search(msg))
    return bool(_ANY_SLOT_CUE_RE.search(msg))


# ---------------- 兼容导出（默认事项：公租房） ----------------
def rule_slots(message: str) -> dict[str, str]:
    return GONGZUFANG.rule_slots(message)


def precheck_text(slots: dict[str, str]) -> str:
    return GONGZUFANG.precheck_text(slots)


def normalize_slot(key: str, value: Any) -> str:
    return GONGZUFANG.normalize_slot(key, value)


# ---------------- 文案 ----------------
def _profile_lines(matter: Matter, slots: dict[str, str]) -> list[str]:
    lines: list[str] = []
    for key in matter.slot_order:
        val = slots.get(key)
        if val:
            lines.append(f"{matter.slot_defs[key].label}：{val}")
    return lines


def _ask_text(matter: Matter, slots: dict[str, str], missing: list[str]) -> str:
    parts = [
        f"好的，我来帮您办理「{matter.name}」。信息齐全后，我会按您的情况生成材料清单、办理路径和政策依据。"
    ]
    profile = _profile_lines(matter, slots)
    if profile:
        parts.append("已确认：\n- " + "\n- ".join(profile))
    q_lines = []
    for i, key in enumerate(missing, 1):
        d = matter.slot_defs[key]
        q_lines.append(f"{i}. {d.label}：{d.hint}")
    parts.append("还需要您补充（可以一次回复）：\n" + "\n".join(q_lines))
    if len(missing) >= 2 and matter.ask_example:
        parts.append(f"例如：「{matter.ask_example}」。")
    return "\n\n".join(parts)


class ApplyNodes:
    def __init__(
        self,
        llm: LLMClient,
        retriever: HybridRetriever | None = None,
        cite_cache_ttl: float = 600.0,
        matters: dict[str, Matter] | None = None,
    ):
        self.llm = llm
        self.retriever = retriever
        self.matters = matters or MATTERS
        # 方案引用只依赖知识库内容（与用户槽位无关）→ 按事项缓存，避免每次 plan 重跑 5-6 路检索
        self._cite_cache: dict[str, tuple[float, list[dict], dict[str, list[int]], dict[str, str]]] = {}
        self.cite_cache_ttl = float(cite_cache_ttl)
        self.cite_cache_hits = 0
        self.cite_cache_misses = 0

    def invalidate_citations(self) -> None:
        """知识库文档变化（上传/删除）后调用，让引用缓存失效。"""
        self._cite_cache.clear()

    def matter_of(self, state: dict) -> Matter:
        matter_id = state.get("matter_id") or DEFAULT_MATTER_ID
        return self.matters.get(matter_id) or self.matters[DEFAULT_MATTER_ID]

    # ---------------- 1. 槽位抽取 ----------------
    def extract(self, state: dict) -> dict:
        matter = self.matter_of(state)
        message = (state.get("message") or "").strip()
        prev_slots = dict(state.get("slots") or {})
        rule_intent = _rule_intent(message)
        rule = matter.rule_slots(message)

        data: dict = {}
        llm_used = False
        if needs_llm_extract(message, rule, rule_intent):
            try:
                user = (
                    "【已收集槽位】" + json.dumps(prev_slots, ensure_ascii=False) + "\n"
                    "【用户最新消息】" + message
                )
                data = self.llm.chat_json(prompts.APPLY_SLOT_SYSTEM, user) or {}
                llm_used = True
            except Exception:
                data = {}

        llm_intent = str(data.get("intent") or "").strip()
        intent = rule_intent or (llm_intent if llm_intent in {"continue", "restart", "cancel"} else "continue")

        if intent == "cancel":
            return {
                "intent": "cancel",
                "matter_id": matter.id,
                "slots": prev_slots,
                "missing": [],
                "plan": None,
                "status": "cancelled",
            }

        base = {} if intent == "restart" else prev_slots
        llm_slots = data.get("slots") if isinstance(data.get("slots"), dict) else {}
        merged = dict(base)
        for key in matter.slot_order:
            # 规则优先（显式关键词最可靠），LLM 补规则没覆盖到的表达
            val = matter.normalize_slot(key, rule.get(key)) or matter.normalize_slot(key, llm_slots.get(key))
            if val:
                merged[key] = val

        changed = merged != prev_slots
        missing = [k for k in matter.required_slots if not merged.get(k)]
        # 槽位一变，旧方案作废（重新生成）
        plan = None if (changed or intent == "restart") else state.get("plan")
        return {
            "intent": intent,
            "matter_id": matter.id,
            "slots": merged,
            "missing": missing,
            "plan": plan,
            "llm_used": llm_used,
            "status": "collecting" if missing else ("planned" if plan else "collecting"),
        }

    # ---------------- 2. 追问缺失信息（一次问全） ----------------
    def ask(self, state: dict) -> dict:
        matter = self.matter_of(state)
        slots = state.get("slots") or {}
        missing = state.get("missing") or [k for k in matter.required_slots if not slots.get(k)]
        filled = sum(1 for k in matter.required_slots if slots.get(k))
        card = {
            "type": "slots",
            "matter_id": matter.id,
            "task": matter.name,
            "status": "collecting",
            "slots": matter.slot_rows(slots),
            "missing": missing,
            "progress": {"filled": filled, "total": len(matter.required_slots)},
        }
        return {"reply": _ask_text(matter, slots, missing), "card": card, "status": "collecting"}

    # ---------------- 3. 生成办事方案（规则 + 原文引用） ----------------
    def plan(self, state: dict) -> dict:
        matter = self.matter_of(state)
        slots = dict(state.get("slots") or {})
        citations, refs, texts = self._collect_citations(matter)
        plan = matter.build_plan(slots, refs, texts)
        plan["task"] = matter.name
        plan["profile"] = _profile_lines(matter, slots)
        plan["citations"] = citations
        plan.setdefault("precheck_enabled", matter.precheck_enabled)
        filled = sum(1 for k in matter.required_slots if slots.get(k))
        card = {
            "type": "plan",
            "matter_id": matter.id,
            "task": matter.name,
            "status": "planned",
            "slots": matter.slot_rows(slots),
            "missing": [],
            "progress": {"filled": filled, "total": len(matter.required_slots)},
            "plan": plan,
            "precheck_text": plan.get("precheck_text") or "",
        }
        return {
            "reply": self._plan_text(matter, slots, plan),
            "card": card,
            "plan": plan,
            "status": "planned",
        }

    # ---------------- 4. 已有方案时再说话：重申方案卡片 ----------------
    def reply(self, state: dict) -> dict:
        matter = self.matter_of(state)
        slots = dict(state.get("slots") or {})
        plan = state.get("plan") or self.plan({"matter_id": matter.id, "slots": slots})["plan"]
        filled = sum(1 for k in matter.required_slots if slots.get(k))
        card = {
            "type": "plan",
            "matter_id": matter.id,
            "task": matter.name,
            "status": "planned",
            "slots": matter.slot_rows(slots),
            "missing": [],
            "progress": {"filled": filled, "total": len(matter.required_slots)},
            "plan": plan,
            "precheck_text": plan.get("precheck_text") or "",
        }
        nxt = (
            "您可以直接上传材料做「材料预检」"
            if plan.get("precheck_enabled", True)
            else "该事项无需材料预检，按方案里的路径核对登记信息即可"
        )
        text = (
            "办事方案已经生成，见下方卡片。\n\n"
            f"{nxt}；如果要修改条件，直接告诉我即可。"
        )
        return {"reply": text, "card": card, "plan": plan, "status": "planned"}

    # ---------------- 5. 退出办理 ----------------
    def cancel(self, state: dict) -> dict:
        matter = self.matter_of(state)
        card = {
            "type": "cancelled",
            "matter_id": matter.id,
            "task": matter.name,
            "status": "cancelled",
            "slots": matter.slot_rows({}),
            "missing": list(matter.required_slots),
            "progress": {"filled": 0, "total": len(matter.required_slots)},
        }
        text = (
            f"好的，已退出本次「{matter.name}」办理，已填写的信息已清除。\n\n"
            "您仍然可以继续咨询政策问题；需要办理时，说出事项即可重新开始（如「我想申请公租房」「我想确认个体工商户信息」）。"
        )
        return {"reply": text, "card": card, "slots": {}, "plan": None, "status": "cancelled"}

    # ---------------- 引用检索（按事项缓存） ----------------
    def _collect_citations(
        self, matter: Matter
    ) -> tuple[list[dict], dict[str, list[int]], dict[str, str]]:
        """检索政策原文并映射到引用编号：返回 (citations, {需求: [ref,...]}, {需求: 归一化原文})。"""
        if self.retriever is None:
            return [], {}, {}
        now = time.time()
        cached = self._cite_cache.get(matter.id)
        if cached is not None:
            ts, cached_citations, cached_refs, cached_texts = cached
            if now - ts < self.cite_cache_ttl:
                self.cite_cache_hits += 1
                return (
                    [dict(c) for c in cached_citations],
                    {k: list(v) for k, v in cached_refs.items()},
                    dict(cached_texts),
                )
        self.cite_cache_misses += 1
        try:
            chunks = self.retriever.retrieve(
                list(matter.cite_queries),
                top_k=10,
                rerank_query=matter.cite_rerank_query,
            )
        except Exception:
            chunks = []
        # 只使用本事项的政策分块，避免跨文档误引
        pool = []
        for c in chunks or []:
            title = getattr(getattr(c, "meta", None), "title", "") or ""
            if matter.doc_keyword in title or matter.doc_keyword in (c.text or "")[:80]:
                pool.append(c)
        norm = [re.sub(r"\s+", "", c.text or "") for c in pool]

        citations: list[dict] = []
        ref_of: dict[str, int] = {}
        refs: dict[str, list[int]] = {}
        texts: dict[str, str] = {}
        for need, pred in matter.cite_needs:
            for c, t in zip(pool, norm):
                if not pred(t):
                    continue
                if c.chunk_id not in ref_of:
                    citations.append(
                        {
                            "ref": len(citations) + 1,
                            "chunk_id": c.chunk_id,
                            "doc_id": c.doc_id,
                            "title": (getattr(c.meta, "title", "") if c.meta else "") or "",
                            "section": c.section or "",
                            "snippet": (c.text or "")[:100],
                        }
                    )
                    ref_of[c.chunk_id] = len(citations)
                refs[need] = [ref_of[c.chunk_id]]
                texts[need] = t
                break
        self._cite_cache[matter.id] = (
            now,
            [dict(c) for c in citations],
            {k: list(v) for k, v in refs.items()},
            dict(texts),
        )
        return citations, refs, texts

    def _plan_text(self, matter: Matter, slots: dict[str, str], plan: dict) -> str:
        def cites(items: list[int]) -> str:
            return "".join(f"[{n}]" for n in items or [])

        lines = [plan["summary"], ""]
        lines.append("【需要准备的材料】")
        mats = plan.get("materials") or []
        if mats:
            for i, m in enumerate(mats, 1):
                lines.append(f"{i}. {m['name']}（{m['note']}）{cites(m.get('cite'))}")
        else:
            lines.append("· " + (plan.get("materials_note") or "无需自备材料") + cites(plan.get("materials_cite")))
        lines.append("")
        lines.append("【办理路径】")
        for i, step in enumerate(plan.get("procedure") or [], 1):
            lines.append(f"{i}. {step['text']}{cites(step.get('cite'))}")
        lines.append("")
        lines.append("【时限】" + plan["time_limit"]["text"] + cites(plan["time_limit"].get("cite")))
        lines.append("【办理形式】" + plan["channels"]["text"] + cites(plan["channels"].get("cite")))
        svc = plan.get("service_info") or {}
        if svc.get("locations"):
            locs = svc["locations"]
            more = f" 等共 {len(locs)} 个办理点" if len(locs) > 3 else ""
            lines.append("【办理地点】" + "；".join(locs[:3]) + more + cites(svc.get("cite", {}).get("locations")))
        if svc.get("hours"):
            lines.append("【办理时间】" + svc["hours"] + cites(svc.get("cite", {}).get("hours")))
        hot = []
        if svc.get("consult"):
            hot.append(f"咨询电话 {svc['consult']}")
        if svc.get("hotline"):
            hot.append(f"监督投诉 {svc['hotline']}")
        if hot:
            lines.append("【咨询投诉】" + "；".join(hot) + cites(svc.get("cite", {}).get("consult")))
        lines.append("")
        lines.append("【提示】" + " ".join(plan.get("notes") or []))
        lines.append("")
        if plan.get("precheck_enabled", True):
            lines.append("下一步：点击下方卡片「开始预检」上传材料，我会调用 Multi-Agent 预检核对缺件与一致性；也可以直接携带材料到窗口办理。")
        else:
            lines.append("下一步：该事项无需材料预检；按上方办理路径核对登记信息、补正并确认即可（支持网上办理 / 窗口办理）。")
        return "\n".join(lines)
