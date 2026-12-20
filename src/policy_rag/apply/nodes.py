"""边聊边办 · 公租房申请：槽位抽取 → 追问 / 生成办事方案。

设计取舍：
- 槽位抽取 = 规则（高精度兜底，否定句单独处理）+ LLM（补规则覆盖不到的口语表达），规则优先；
- 资格判断不交给 LLM：材料清单 / 办理路径 / 时限全部由政策原文规则生成，并从知识库检索对应原文分块做引用；
- 收入线、住房困难标准等「由当地政府公布」的数值，知识库没有就如实说明，不编造。
"""

import json
import re
import time
from typing import Any

from policy_rag.apply.state import (
    HOME_TYPE,
    MIGRANT_WORKER,
    NEW_EMPLOYED,
    REQUIRED_SLOTS,
    SLOT_DEFS,
    SLOT_ORDER,
    TASK_NAME,
)
from policy_rag.llm import prompts
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.retriever import HybridRetriever

EXIT_RE = re.compile(r"(不办了|不想办了|取消办理|取消申请|退出办理|退出|算了不办)")
RESTART_RE = re.compile(r"(重新开始|重新办理|从头开始|重来)")

# 政策原文引用需求 → 匹配分块正文的关键词（用于把方案条目挂到 [n] 引用上）
CITE_NEEDS: tuple[tuple[str, Any], ...] = (
    ("materials", lambda t: "承诺书" in t and "身份证" in t),
    ("authorize", lambda t: "授权委托书" in t),
    ("procedure_local", lambda t: "户主向户口所在地" in t),
    ("procedure_employer", lambda t: "向用人单位提交书面申请" in t),
    ("conditions", lambda t: "家庭住房" in t and "收入" in t and "财产" in t),
    ("time_limit", lambda t: "法定办结" in t and "承诺办结时限" in t),
    ("channels", lambda t: "窗口办理" in t and "网上办理" in t),
)


# ---------------- 规则抽取（高精度兜底，也是单测重点） ----------------
def _rule_intent(text: str) -> str:
    if EXIT_RE.search(text or ""):
        return "cancel"
    if RESTART_RE.search(text or ""):
        return "restart"
    return ""


def _rule_applicant_type(text: str) -> str:
    """取最后一次被肯定提到的类型（处理「不是新就业，是外来务工」这类改口）。"""
    hits: list[tuple[int, str]] = []
    table = (
        ("新就业", NEW_EMPLOYED),
        ("外来务工", MIGRANT_WORKER),
        ("务工人员", MIGRANT_WORKER),
        ("中等偏下", HOME_TYPE),
        ("住房困难", HOME_TYPE),
        ("低收入家庭", HOME_TYPE),
        ("低保家庭", HOME_TYPE),
        ("户籍家庭", HOME_TYPE),
    )
    for kw, val in table:
        start = 0
        while True:
            i = text.find(kw, start)
            if i < 0:
                break
            start = i + len(kw)
            prefix = text[max(0, i - 4):i]
            if re.search(r"(不是|不属于|并非|非)\s*$", prefix):
                continue  # 「不是新就业人员」
            hits.append((i, val))
    if not hits:
        return ""
    hits.sort()
    return hits[-1][1]


def _rule_contact_agent(text: str) -> str:
    """是否委托经办人代办；否定句「无经办人代办 / 本人办理」判否，「由经办人代办」判是。"""
    for clause in re.split(r"[，。；,;！？!?\n]", text or ""):
        c = clause.strip()
        if not c:
            continue
        if re.search(r"(无|没有|没|不需要|不用|无需|不找|不是|不委托|不请).{0,6}(经办人|代办|委托)", c):
            return "否"
        m = re.search(r"(本人|自己|亲自).{0,2}(办理|去办|申请|办|提交)", c)
        if m and not re.search(r"(不需要|不用|不).{0,3}$", c[: m.start()]):
            return "否"
        if c.endswith(("吗", "呢", "么")):
            continue  # 问句不当作肯定陈述
        if re.search(
            r"(由|让|找|请|委托|通过|安排).{0,4}(经办人|代办|他人)|"
            r"经办人.{0,2}代办|代办.{0,2}申请|委托.{0,2}(代办|办理|他人|代理)|"
            r"(有|需要|要).{0,2}(经办人|代办)",
            c,
        ):
            return "是"
    return ""


def _rule_income(text: str) -> str:
    if re.search(r"(暂无收入|无收入|没有收入|零收入|无固定收入)", text or ""):
        return "暂无收入"
    m = re.search(
        r"(?:家庭人均月收入|人均月收入|家庭月收入|月收入|收入)[^\d\n]{0,8}(\d+(?:\.\d+)?)\s*(万|千|元|块)?",
        text or "",
    )
    if not m:
        return ""
    num = m.group(1)
    unit = m.group(2) or "元"
    return f"{num}{unit}/月"


def _rule_housing(text: str) -> str:
    t = text or ""
    if re.search(r"(无自有住房|无房|没有房|没房|名下无房|无住房)", t):
        return "无自有住房"
    m = re.search(r"((?<!公)租房|借住|住父母|住亲戚)", t)
    if m:
        return m.group(1)
    if re.search(r"(有自有住房|名下有房|有房|自有住房)", t):
        return "有自有住房"
    return ""


def _rule_hukou(text: str) -> str:
    t = text or ""
    if re.search(r"(非本市|外地|非本地|外省|不是本市).{0,3}(户籍|户口)", t):
        return "非本市户籍"
    if re.search(r"(本市|本地|常州).{0,3}(户籍|户口)", t):
        return "本市户籍"
    return ""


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
# 规则没抽到槽位时，只有句子里出现槽位线索才需要 LLM（「我想申请公租房」这类纯发起指令直接快速通过）
_ANY_SLOT_CUE_RE = re.compile(
    r"(户籍|户口|新就业|外来务工|务工|中等偏下|住房困难|低收入|低保|"
    r"经办人|代办|委托|本人办|自己办|亲自|无房|有房|自有住房|(?<!公)租房|借住|"
    r"收入\s*\d|\d+\s*(元|块|万|千)|毕业|刚工作|上班|打工|退休|失业|创业|个体)"
)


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


def rule_slots(message: str) -> dict[str, str]:
    """纯规则的槽位抽取（LLM 失败/未配置时也能工作）。只返回抽到的键。"""
    out: dict[str, str] = {}
    for key, fn in (
        ("applicant_type", _rule_applicant_type),
        ("income", _rule_income),
        ("housing", _rule_housing),
        ("contact_agent", _rule_contact_agent),
        ("hukou", _rule_hukou),
    ):
        val = fn(message)
        if val:
            out[key] = val
    return out


def normalize_slot(key: str, value: Any) -> str:
    """把 LLM 或规则给出的槽位值规范成界面/方案用的标准值；无法识别返回空串。"""
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "unknown", "n/a"}:
        return ""
    if s in {"未知", "不确定", "未提及", "未提供", "不清楚"}:
        return ""
    if key == "applicant_type":
        if "新就业" in s:
            return NEW_EMPLOYED
        if "外来务工" in s or "务工" in s:
            return MIGRANT_WORKER
        if any(k in s for k in ("中等偏下", "住房困难", "低收入", "低保", "户籍家庭")):
            return HOME_TYPE
        return ""
    if key == "contact_agent":
        if s in {"是", "有", "需要", "已委托", "true", "True"} or s.startswith(("是", "有", "需要")):
            return "是"
        if s in {"否", "无", "没有", "不需要", "本人", "本人办理", "false", "False"} or s.startswith(
            ("否", "没有", "无", "不需要", "本人")
        ):
            return "否"
        return ""
    if key == "hukou":
        if "非" in s or "外地" in s or "外省" in s:
            return "非本市户籍"
        if "本市" in s or "本地" in s or "常州" in s:
            return "本市户籍"
        return ""
    if key in {"income", "housing"}:
        return s[:40]
    return ""


# ---------------- 卡片与文案 ----------------
def slot_rows(slots: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in SLOT_ORDER:
        d = SLOT_DEFS[key]
        rows.append(
            {
                "key": key,
                "label": d["label"],
                "hint": d["hint"],
                "value": slots.get(key) or "",
                "required": key in REQUIRED_SLOTS,
            }
        )
    return rows


def _profile_lines(slots: dict[str, str]) -> list[str]:
    lines: list[str] = []
    if slots.get("applicant_type"):
        lines.append(f"申请人类型：{slots['applicant_type']}")
    if slots.get("hukou"):
        lines.append(f"户籍：{slots['hukou']}")
    if slots.get("income"):
        lines.append(f"家庭人均月收入：{slots['income']}")
    if slots.get("housing"):
        lines.append(f"住房情况：{slots['housing']}")
    if slots.get("contact_agent"):
        lines.append("是否委托经办人代办：" + slots["contact_agent"])
    return lines


def _ask_text(slots: dict[str, str], missing: list[str]) -> str:
    parts = [f"好的，我来帮您办理「{TASK_NAME}」。信息齐全后，我会按您的情况生成材料清单、办理路径和政策依据。"]
    profile = _profile_lines(slots)
    if profile:
        parts.append("已确认：\n- " + "\n- ".join(profile))
    q_lines = []
    for i, key in enumerate(missing, 1):
        d = SLOT_DEFS[key]
        q_lines.append(f"{i}. {d['label']}：{d['hint']}")
    parts.append("还需要您补充（可以一次回复）：\n" + "\n".join(q_lines))
    if len(missing) >= 2:
        parts.append("例如：「城市中等偏下收入住房困难家庭，月收入 1800 元，无房，本人办理，没有经办人代办」。")
    return "\n\n".join(parts)


def precheck_text(slots: dict[str, str]) -> str:
    """把槽位拼成给现有预检 Multi-Agent 用的申请人自述。"""
    parts = [f"本人申请公租房，申请人类型为{slots.get('applicant_type') or '不确定'}"]
    if slots.get("hukou"):
        parts.append(f"户籍为{slots['hukou']}")
    parts.append(f"家庭人均月收入{slots.get('income') or '未提供'}")
    parts.append(f"住房情况：{slots.get('housing') or '未提供'}")
    if slots.get("contact_agent") == "是":
        parts.append("本次由经办人代办申请，需提供授权委托书")
    else:
        parts.append("本人办理（无经办人代办）")
    return "，".join(parts) + "。"


class ApplyNodes:
    def __init__(
        self,
        llm: LLMClient,
        retriever: HybridRetriever | None = None,
        cite_cache_ttl: float = 600.0,
    ):
        self.llm = llm
        self.retriever = retriever
        # 方案引用只依赖知识库内容（与用户槽位无关）→ 缓存 6 个政策分块映射，避免每次 plan 重跑 5 路检索
        self._cite_cache: tuple[float, list[dict], dict[str, list[int]]] | None = None
        self.cite_cache_ttl = float(cite_cache_ttl)
        self.cite_cache_hits = 0
        self.cite_cache_misses = 0

    def invalidate_citations(self) -> None:
        """知识库文档变化（上传/删除）后调用，让引用缓存失效。"""
        self._cite_cache = None

    # ---------- 1. 槽位抽取 ----------
    def extract(self, state: dict) -> dict:
        message = (state.get("message") or "").strip()
        prev_slots = dict(state.get("slots") or {})
        rule_intent = _rule_intent(message)
        rule = rule_slots(message)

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
                "slots": prev_slots,
                "missing": [],
                "plan": None,
                "status": "cancelled",
            }

        base = {} if intent == "restart" else prev_slots
        llm_slots = data.get("slots") if isinstance(data.get("slots"), dict) else {}
        merged = dict(base)
        for key in SLOT_ORDER:
            # 规则优先（显式关键词最可靠），LLM 补规则没覆盖到的表达
            val = normalize_slot(key, rule.get(key)) or normalize_slot(key, llm_slots.get(key))
            if val:
                merged[key] = val

        changed = merged != prev_slots
        missing = [k for k in REQUIRED_SLOTS if not merged.get(k)]
        # 槽位一变，旧方案作废（重新生成）
        plan = None if (changed or intent == "restart") else state.get("plan")
        return {
            "intent": intent,
            "slots": merged,
            "missing": missing,
            "plan": plan,
            "llm_used": llm_used,
            "status": "collecting" if missing else ("planned" if plan else "collecting"),
        }

    # ---------- 2. 追问缺失信息（一次问全） ----------
    def ask(self, state: dict) -> dict:
        slots = state.get("slots") or {}
        missing = state.get("missing") or [k for k in REQUIRED_SLOTS if not slots.get(k)]
        filled = sum(1 for k in REQUIRED_SLOTS if slots.get(k))
        card = {
            "type": "slots",
            "task": TASK_NAME,
            "status": "collecting",
            "slots": slot_rows(slots),
            "missing": missing,
            "progress": {"filled": filled, "total": len(REQUIRED_SLOTS)},
        }
        return {"reply": _ask_text(slots, missing), "card": card, "status": "collecting"}

    # ---------- 3. 生成办事方案（规则 + 原文引用，不让 LLM 判资格） ----------
    def plan(self, state: dict) -> dict:
        slots = dict(state.get("slots") or {})
        plan = self._build_plan(slots)
        filled = sum(1 for k in REQUIRED_SLOTS if slots.get(k))
        card = {
            "type": "plan",
            "task": TASK_NAME,
            "status": "planned",
            "slots": slot_rows(slots),
            "missing": [],
            "progress": {"filled": filled, "total": len(REQUIRED_SLOTS)},
            "plan": plan,
            "precheck_text": plan["precheck_text"],
        }
        return {"reply": self._plan_text(slots, plan), "card": card, "plan": plan, "status": "planned"}

    # ---------- 4. 已有方案时再说话：重申方案卡片 ----------
    def reply(self, state: dict) -> dict:
        slots = dict(state.get("slots") or {})
        plan = state.get("plan") or self._build_plan(slots)
        filled = sum(1 for k in REQUIRED_SLOTS if slots.get(k))
        card = {
            "type": "plan",
            "task": TASK_NAME,
            "status": "planned",
            "slots": slot_rows(slots),
            "missing": [],
            "progress": {"filled": filled, "total": len(REQUIRED_SLOTS)},
            "plan": plan,
            "precheck_text": plan["precheck_text"],
        }
        text = (
            "办事方案已经生成，见下方卡片。\n\n"
            "您可以直接上传材料做「材料预检」；如果要修改条件（例如改成新就业人员、改为委托经办人代办），"
            "直接告诉我即可。"
        )
        return {"reply": text, "card": card, "plan": plan, "status": "planned"}

    # ---------- 5. 退出办理 ----------
    def cancel(self, state: dict) -> dict:
        card = {
            "type": "cancelled",
            "task": TASK_NAME,
            "status": "cancelled",
            "slots": slot_rows({}),
            "missing": list(REQUIRED_SLOTS),
            "progress": {"filled": 0, "total": len(REQUIRED_SLOTS)},
        }
        text = (
            f"好的，已退出本次「{TASK_NAME}」办理，已填写的信息已清除。\n\n"
            "您仍然可以继续咨询政策问题；需要办理时，说「我想申请公租房」即可重新开始。"
        )
        return {"reply": text, "card": card, "slots": {}, "plan": None, "status": "cancelled"}

    # ---------------- 方案构建 ----------------
    def _collect_citations(self) -> tuple[list[dict], dict[str, list[int]]]:
        """检索政策原文并映射到引用编号：返回 (citations, {需求: [ref,...]})。

        结果只依赖知识库内容（同一事项的 6 个政策分块固定），因此带 TTL 缓存；
        文档上传/删除由 ApplyService.invalidate_caches() 主动失效。
        """
        if self.retriever is None:
            return [], {}
        now = time.time()
        if self._cite_cache is not None:
            ts, cached_citations, cached_refs = self._cite_cache
            if now - ts < self.cite_cache_ttl:
                self.cite_cache_hits += 1
                return (
                    [dict(c) for c in cached_citations],
                    {k: list(v) for k, v in cached_refs.items()},
                )
        self.cite_cache_misses += 1
        queries = [
            "公租房申请 办理材料 承诺书 身份证",
            "公租房申请 受理条件 家庭住房 收入 财产",
            "公租房申请 办理流程 户口所在地 街道办事处 用人单位",
            "公租房申请 法定办结时限 承诺办结时限",
            "公租房申请 经办人 授权委托书",
        ]
        try:
            chunks = self.retriever.retrieve(
                queries,
                top_k=8,
                rerank_query="公租房申请 办理材料 受理条件 办理流程 办理时限 授权委托书",
            )
        except Exception:
            chunks = []
        # 只使用「公租房申请」这一篇政策的分块，避免跨文档误引
        pool = []
        for c in chunks or []:
            title = getattr(getattr(c, "meta", None), "title", "") or ""
            if "公租房" in title or "公租房" in (c.text or "")[:80]:
                pool.append(c)
        norm = [re.sub(r"\s+", "", c.text or "") for c in pool]

        citations: list[dict] = []
        ref_of: dict[str, int] = {}
        refs: dict[str, list[int]] = {}
        for need, pred in CITE_NEEDS:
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
                break
        self._cite_cache = (
            now,
            [dict(c) for c in citations],
            {k: list(v) for k, v in refs.items()},
        )
        return citations, refs

    def _build_plan(self, slots: dict[str, str]) -> dict:
        citations, refs = self._collect_citations()
        at = slots.get("applicant_type") or "不确定"
        contact = slots.get("contact_agent") or "否"
        is_employer = at in (NEW_EMPLOYED, MIGRANT_WORKER)
        mat_cite = refs.get("materials", [])
        auth_cite = refs.get("authorize", [])
        proc_cite = refs.get("procedure_employer" if is_employer else "procedure_local", [])
        cond_cite = refs.get("conditions", [])
        time_cite = refs.get("time_limit", [])
        chan_cite = refs.get("channels", [])

        materials: list[dict[str, Any]] = [
            {"name": "承诺书", "required": True, "note": "申请人自备，纸质 1 份，必要性：必要", "cite": list(mat_cite)},
            {"name": "身份证", "required": True, "note": "申请人自备，纸质 1 份，必要性：必要", "cite": list(mat_cite)},
        ]
        if contact == "是":
            materials.append(
                {
                    "name": "授权委托书",
                    "required": True,
                    "note": "经办人代办必须提供，用于证明代理行为的合法性",
                    "cite": list(auth_cite),
                }
            )

        if is_employer:
            procedure = [
                {"text": "向用人单位提交书面申请和相关材料", "cite": list(proc_cite)},
                {"text": "用人单位审核后，统一向所在地市、县人民政府住房保障主管部门报送", "cite": list(proc_cite)},
                {"text": "住房保障主管部门自收到申请材料之日起 15 个工作日内提出审核意见", "cite": list(proc_cite)},
                {
                    "text": "审核符合条件的公示 10 日；无异议或异议不成立的予以登记，并书面通知用人单位",
                    "cite": list(proc_cite),
                },
            ]
        else:
            procedure = [
                {"text": "由户主向户口所在地街道办事处或镇人民政府提交书面申请和相关材料", "cite": list(proc_cite)},
                {
                    "text": "街道办事处/镇人民政府自收到申请材料之日起 15 个工作日内提出初审意见并公示，公示期 10 日",
                    "cite": list(proc_cite),
                },
                {"text": "住房保障主管部门自收到转送材料之日起 10 个工作日内审核家庭住房情况", "cite": list(proc_cite)},
                {"text": "民政部门自收到转送材料与审核意见之日起 10 个工作日内审核家庭收入情况", "cite": list(proc_cite)},
                {
                    "text": "审核符合条件的公示 10 日；无异议或异议不成立的予以登记，并书面通知申请人",
                    "cite": list(proc_cite),
                },
            ]

        notes: list[dict[str, Any]] = [
            {
                "label": "准入条件",
                "status": "check",
                "text": "家庭住房、收入和财产方面须符合所在地市、县人民政府规定的保障条件；"
                "具体收入线、住房困难标准由当地政府公布并动态调整（知识库未收录具体数值，需以窗口审核为准）。",
                "cite": list(cond_cite),
            }
        ]
        if is_employer:
            notes.append(
                {
                    "label": "申报渠道",
                    "status": "info",
                    "text": "新就业人员、外来务工人员向用人单位提交申请，由用人单位审核后统一报送住房保障主管部门。",
                    "cite": list(proc_cite),
                }
            )
        notes.append(
            {
                "label": "经办人代办",
                "status": "info",
                "text": "须提供授权委托书。" if contact == "是" else "本人办理，无需授权委托书。",
                "cite": list(auth_cite) if contact == "是" else [],
            }
        )

        summary = (
            f"已按您的情况生成「{TASK_NAME}」办事方案：{at}，家庭人均月收入 {slots.get('income') or '未提供'}，"
            f"住房情况 {slots.get('housing') or '未提供'}，"
            f"{'委托经办人代办' if contact == '是' else '本人办理'}。"
            f"需准备 {len(materials)} 项材料（{'、'.join(m['name'] for m in materials)}），"
            + ("由用人单位审核后统一报送。" if is_employer else "由户主向户口所在地街道办事处或镇人民政府提交书面申请。")
            + "提交前可先上传材料做一次材料预检。"
        )

        preview = precheck_text(slots)
        return {
            "task": TASK_NAME,
            "summary": summary,
            "profile": _profile_lines(slots),
            "materials": materials,
            "procedure": procedure,
            "eligibility_notes": notes,
            "time_limit": {
                "legal": "55 个工作日",
                "promised": "54 个工作日",
                "text": "法定办结 55 个工作日，承诺办结 54 个工作日（不含听证、招标、拍卖、检验、检测、检疫、鉴定和专家评审等时间）",
                "cite": list(time_cite),
            },
            "channels": {
                "text": "窗口办理 / 网上办理（互联网咨询、收件、预审、受理、办理）",
                "cite": list(chan_cite),
            },
            "notes": [
                "知识库未收录当地收入线、住房困难标准及家庭财产标准的具体数值，是否符合条件以街道/住保部门审核为准。",
                "正式提交时以窗口/网上办事指南的最新要求为准。",
            ],
            "citations": citations,
            "precheck_text": preview,
        }

    def _plan_text(self, slots: dict[str, str], plan: dict) -> str:
        def cites(items: list[int]) -> str:
            return "".join(f"[{n}]" for n in items or [])

        lines = [plan["summary"], ""]
        lines.append("【需要准备的材料】")
        for i, m in enumerate(plan["materials"], 1):
            lines.append(f"{i}. {m['name']}（{m['note']}）{cites(m.get('cite'))}")
        lines.append("")
        lines.append("【办理路径】")
        for i, step in enumerate(plan["procedure"], 1):
            lines.append(f"{i}. {step['text']}{cites(step.get('cite'))}")
        lines.append("")
        lines.append("【时限】" + plan["time_limit"]["text"] + cites(plan["time_limit"].get("cite")))
        lines.append("【办理形式】" + plan["channels"]["text"] + cites(plan["channels"].get("cite")))
        lines.append("")
        lines.append("【提示】" + " ".join(plan["notes"]))
        lines.append("")
        lines.append("下一步：点击下方卡片「开始预检」上传材料，我会调用 Multi-Agent 预检核对缺件与一致性；也可以直接携带材料到窗口办理。")
        return "\n".join(lines)
