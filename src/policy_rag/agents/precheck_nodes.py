"""办事材料预检 Multi-Agent 的节点实现。

Supervisor（LLM 在合法候选里选下一步 + 规则兜底 + 步数上限）调度四个子 Agent：
  material_agent     材料解析（规则关键词 + LLM 结构化抽取）
  policy_agent       政策检索（复用 HybridRetriever：向量 + BM25 + RRF + rerank）→ 抽要求
  consistency_agent  一致性校验（确定性规则为主 + LLM 复核补充）
  report_agent       生成带引用的预检报告
最后按需进入 human_review（LangGraph interrupt，等待人工 approve / needs_info / reject）→ finalize。
"""

import json
import re
import time

from langgraph.types import interrupt

from policy_rag.agents.precheck_state import AGENT_LABELS, MAX_AGENT_STEPS
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.retriever import HybridRetriever

SUPERVISOR_SYSTEM = """你是政务材料预检系统的 Supervisor，负责调度多个子 Agent。
根据当前进度，从【可选 Agent】里选择下一个要执行的（必须是候选之一），并给出理由。
只输出 JSON：{"next": "<候选之一>", "reason": "一句话理由"}
调度原则：材料解析 → 政策检索 → 一致性校验 → 生成报告；候选里还有未完成的必要步骤时不要选 END。"""

MATERIAL_SYSTEM = """你是「材料解析 Agent」。根据【申请人自述】和【上传材料】判断申请情况，只输出 JSON：
{
  "applicant_type": "城市中等偏下收入住房困难家庭 | 新就业人员 | 外来务工人员 | 不确定",
  "form_fields": {"income_provided": true/false, "housing_provided": true/false, "contact_agent": true/false, "summary": "一句话概括"},
  "materials_found": [{"name": "身份证", "present": true/false, "evidence": "依据", "source": "文件名", "confidence": 0.0}]
}
规则：
- 只依据给到的文字判断，不要臆造；无法解析的文件 present 记 false 并说明
- 常见材料：身份证、承诺书、授权委托书；看到其他材料也可以列
- 自述或材料里出现"经办人/代办/委托他人" → contact_agent = true
- 自述提到收入 / 住房情况 → income_provided / housing_provided 相应置 true
- 无法判断申请人类型时给"不确定\""""

POLICY_SYSTEM = """你是「政策检索 Agent」的信息抽取模块。下面是按序编号的政策原文片段 [1][2]…
请抽取办理该事项的要求（材料、条件、程序），只输出 JSON：
{"requirements": [{"requirement": "一条明确要求（含关键数字）", "mandatory": true/false, "evidence": [1, 2]}]}
规则：
- 只能出自给的片段，每条要求至少带一个片段编号，不要编造
- 材料类 / 条件类要求 mandatory=true；最多 8 条"""

CHECK_SYSTEM = """你是「一致性校验 Agent」的复核模块。只找「自述 / 表单」与「上传材料 / 政策要求」之间明确互相矛盾的问题（如姓名不一致、自述与材料说法冲突），只输出 JSON：
{"issues": [{"type": "inconsistent", "severity": "high | medium | low", "detail": "矛盾点描述", "evidence_refs": [1]}]}
规则：
- 缺件、信息不足（无法核验）、流程提示由确定性规则处理，不需要你输出
- 只依据给到的文字，不要臆测材料未出现的内容；没有矛盾就返回 {"issues": []}"""

REPORT_SYSTEM = """你是「报告生成 Agent」。根据给定的结构化预检结果，生成简洁、可执行的预检报告摘要与下一步建议，只输出 JSON：
{"summary": "2-3 句话结论（是否建议受理、主要问题）", "next_steps": ["给申请人的下一步建议，最多 5 条"]}
要求：不要新增没有依据的结论；有缺件时明确列出要补什么。"""

ALLOWED_ISSUE_TYPES = {"missing_material", "inconsistent", "unverifiable", "not_eligible", "process_note"}
ALLOWED_SEVERITIES = {"high", "medium", "low"}
APPLICANT_TYPES = {"城市中等偏下收入住房困难家庭", "新就业人员", "外来务工人员", "不确定"}
CORE_MATERIALS = ("身份证", "承诺书", "授权委托书")
# 「无经办人代办 / 不需要委托」这类否定表达不能被当成"存在经办人"
_AGENT_NEG_RE = re.compile(r"(无|没有|不需要|不用|未|非|无需)[^，。；,;]{0,8}?(经办人|代办|委托)")
_AGENT_POS_KEYWORDS = ("经办人", "代办", "委托他人", "委托代理")


def mentions_contact_agent(text: str) -> bool:
    """自述里是否真的提到「由经办人/代办」——按分句判断，排除「无经办人代办」这类否定句。"""
    if not text:
        return False
    for clause in re.split(r"[，。；,;！？!?\n]", text):
        if not any(k in clause for k in _AGENT_POS_KEYWORDS):
            continue
        if _AGENT_NEG_RE.search(clause):
            continue  # 该分句是否定说法
        return True
    return False


class PrecheckNodes:
    def __init__(self, llm: LLMClient, retriever: HybridRetriever | None, max_steps: int = MAX_AGENT_STEPS):
        self.llm = llm
        self.retriever = retriever
        self.max_steps = max_steps

    # ---------------- helpers ----------------
    def _chat_json(self, system: str, user: str) -> dict:
        try:
            data = self.llm.chat_json(system, user)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _trace_item(state: dict, node: str, started: float, **extra) -> list[dict]:
        trace = list(state.get("trace") or [])
        item = {
            "node": node,
            "label": AGENT_LABELS.get(node, node),
            "ms": round((time.perf_counter() - started) * 1000),
        }
        item.update(extra)
        trace.append(item)
        return trace

    # ---------------- Supervisor ----------------
    @staticmethod
    def _candidates(state: dict) -> list[str]:
        cands: list[str] = []
        if "materials_found" not in state:
            cands.append("material_agent")
        if "policy_requirements" not in state:
            cands.append("policy_agent")
        if "issues" not in state:
            cands.append("consistency_agent")
        if not state.get("report"):
            cands.append("report_agent")
        if cands:
            return cands
        if state.get("needs_human_review") and not state.get("review_decision"):
            return ["human_review"]
        if not state.get("final_report"):
            return ["finalize"]
        return ["END"]

    def _supervisor_brief(self, state: dict, candidates: list[str]) -> str:
        files = state.get("files") or []
        names = "、".join(str(f.get("filename") or "") for f in files) or "（无）"
        done = []
        if "materials_found" in state:
            done.append("材料解析")
        if "policy_requirements" in state:
            done.append("政策检索")
        if "issues" in state:
            done.append("一致性校验")
        if state.get("report"):
            done.append("报告生成")
        pending = [c for c in candidates if c not in ("END", "finalize", "human_review")]
        return (
            f"【申请人自述】{(state.get('self_report') or '（空）')[:200]}\n"
            f"【上传文件】{names}\n"
            f"【已完成】{'、'.join(done) or '无'}\n"
            f"【待办】{pending or candidates}\n"
            f"可选 Agent：{', '.join(candidates)}"
        )

    def supervisor(self, state: dict) -> dict:
        started = time.perf_counter()
        iteration = int(state.get("iteration") or 0)
        trace = list(state.get("trace") or [])
        if iteration >= self.max_steps:
            trace.append(
                {
                    "node": "supervisor",
                    "label": AGENT_LABELS["supervisor"],
                    "next": "END",
                    "reason": "达到步数上限，强制结束",
                }
            )
            return {"next_agent": "END", "trace": trace, "iteration": iteration}

        candidates = self._candidates(state)
        if len(candidates) == 1:
            nxt, reason = candidates[0], "仅剩必经步骤"
        else:
            data = self._chat_json(SUPERVISOR_SYSTEM, self._supervisor_brief(state, candidates))
            pick = str(data.get("next") or "").strip()
            if pick in candidates:
                nxt, reason = pick, str(data.get("reason") or "LLM 规划")[:120]
            else:
                nxt, reason = candidates[0], "LLM 选择无效，按默认顺序"

        trace.append(
            {
                "node": "supervisor",
                "label": AGENT_LABELS["supervisor"],
                "next": nxt,
                "next_label": AGENT_LABELS.get(nxt, nxt),
                "reason": reason,
                "ms": round((time.perf_counter() - started) * 1000),
            }
        )
        return {"next_agent": nxt, "trace": trace, "iteration": iteration + 1}

    # ---------------- 1. 材料解析 Agent ----------------
    def material_agent(self, state: dict) -> dict:
        started = time.perf_counter()
        files = state.get("files") or []
        self_report = (state.get("self_report") or "").strip()

        # 规则：文件名 + 文本关键词
        rule_mats: list[dict] = []
        for name in CORE_MATERIALS:
            hits = [
                str(f.get("filename") or "文件")
                for f in files
                if name in ((f.get("filename") or "") + "\n" + (f.get("text") or ""))
            ]
            rule_mats.append(
                {
                    "name": name,
                    "present": bool(hits),
                    "evidence": "关键词命中" if hits else "",
                    "source": "、".join(hits)[:120],
                    "confidence": 0.95 if hits else 0.0,
                }
            )

        brief_parts = []
        for f in files:
            if f.get("readable", True):
                brief_parts.append(f"- 《{f.get('filename')}》：{(f.get('text') or '')[:700]}")
            else:
                brief_parts.append(f"- 《{f.get('filename')}》：无法解析（{f.get('error') or '未知原因'}）")
        user = (
            f"【申请人自述】\n{self_report or '（未填写）'}\n\n【上传材料】\n"
            + ("\n".join(brief_parts) or "（未上传文件）")
        )
        data = self._chat_json(MATERIAL_SYSTEM, user)

        applicant_type = str(data.get("applicant_type") or "不确定").strip()
        if applicant_type not in APPLICANT_TYPES:
            if "新就业" in applicant_type:
                applicant_type = "新就业人员"
            elif "外来务工" in applicant_type:
                applicant_type = "外来务工人员"
            elif "收入" in applicant_type or "住房困难" in applicant_type:
                applicant_type = "城市中等偏下收入住房困难家庭"
            else:
                applicant_type = "不确定"
        if applicant_type == "不确定":  # 关键词兜底（LLM 未识别出类型时）
            if "新就业" in self_report:
                applicant_type = "新就业人员"
            elif "外来务工" in self_report or "务工" in self_report:
                applicant_type = "外来务工人员"
            elif any(k in self_report for k in ("中等偏下", "住房困难", "低收入", "低保", "户籍家庭")):
                applicant_type = "城市中等偏下收入住房困难家庭"

        raw_form = data.get("form_fields") if isinstance(data.get("form_fields"), dict) else {}
        form_fields = {
            "income_provided": bool(raw_form.get("income_provided")),
            "housing_provided": bool(raw_form.get("housing_provided")),
            "contact_agent": bool(raw_form.get("contact_agent")),
            "summary": str(raw_form.get("summary") or "")[:200],
        }
        # 自述关键词兜底（LLM 漏抽时；否定表达「无经办人代办」不算）
        if mentions_contact_agent(self_report):
            form_fields["contact_agent"] = True
        if any(k in self_report for k in ("收入", "月收入", "元")):
            form_fields["income_provided"] = True
        if any(k in self_report for k in ("住房", "无房", "租房", "房产")):
            form_fields["housing_provided"] = True

        # 合并 LLM 抽取的 materials_found 与规则命中
        merged: dict[str, dict] = {}
        for x in data.get("materials_found") or []:
            if not isinstance(x, dict) or not str(x.get("name") or "").strip():
                continue
            name = str(x["name"]).strip()
            merged[name] = {
                "name": name,
                "present": bool(x.get("present")),
                "evidence": str(x.get("evidence") or "")[:160],
                "source": str(x.get("source") or "")[:120],
                "confidence": float(x.get("confidence") or 0.6),
            }
        for r in rule_mats:
            cur = merged.get(r["name"])
            if cur is None:
                merged[r["name"]] = dict(r)
            elif r["present"] and not cur["present"]:
                cur.update(
                    present=True,
                    source=r["source"],
                    evidence=cur.get("evidence") or r["evidence"],
                    confidence=max(float(cur.get("confidence") or 0.6), 0.95),
                )

        materials_found = list(merged.values())
        trace = self._trace_item(
            state, "material_agent", started,
            applicant_type=applicant_type, materials=len(materials_found),
        )
        return {
            "applicant_type": applicant_type,
            "form_fields": form_fields,
            "materials_found": materials_found,
            "trace": trace,
        }

    # ---------------- 2. 政策检索 Agent（复用现有 RAG 检索 + rerank） ----------------
    def policy_agent(self, state: dict) -> dict:
        started = time.perf_counter()
        applicant_type = state.get("applicant_type") or "不确定"
        queries = [
            "公租房申请 办理材料 承诺书 身份证",
            "公租房申请 受理条件 家庭住房 收入 财产",
            "公租房申请 经办人 授权委托书",
        ]
        if applicant_type in ("新就业人员", "外来务工人员"):
            queries.append("新就业人员 外来务工人员 公租房 申请程序 用人单位")
        else:
            queries.append("公租房申请 办理流程 审核 决定 时限")

        chunks = []
        if self.retriever is not None:
            try:
                chunks = self.retriever.retrieve(
                    queries, top_k=5, rerank_query="公租房申请需要提交哪些材料，需要符合什么条件"
                )
            except Exception:
                chunks = []

        evidence: list[dict] = []
        for i, c in enumerate(chunks, 1):
            meta = getattr(c, "meta", None)
            score = c.rerank_score if c.rerank_score is not None else c.score
            evidence.append(
                {
                    "ref": i,
                    "chunk_id": c.chunk_id,
                    "title": (meta.title if meta else "") or "",
                    "section": c.section or "",
                    "text": (c.text or "")[:900],
                    "score": round(float(score or 0.0), 4),
                }
            )

        reqs: list[dict] = []
        if evidence:
            context = "\n\n".join(f"[{e['ref']}] {e['text']}" for e in evidence)
            data = self._chat_json(
                POLICY_SYSTEM, f"【申请人类型】{applicant_type}\n\n【政策资料】\n{context}"
            )
            for x in data.get("requirements") or []:
                if not isinstance(x, dict) or not str(x.get("requirement") or "").strip():
                    continue
                ev = [
                    int(n)
                    for n in (x.get("evidence") or [])
                    if isinstance(n, (int, float)) and 1 <= int(n) <= len(evidence)
                ]
                reqs.append(
                    {
                        "requirement": str(x["requirement"]).strip()[:200],
                        "mandatory": bool(x.get("mandatory", True)),
                        "evidence": ev[:4],
                    }
                )

        trace = self._trace_item(
            state, "policy_agent", started, evidence=len(evidence), requirements=len(reqs)
        )
        return {
            "policy_queries": queries,
            "policy_evidence": evidence,
            "policy_requirements": reqs[:8],
            "trace": trace,
        }

    # ---------------- 3. 一致性校验 Agent（规则优先 + LLM 复核） ----------------
    def consistency_agent(self, state: dict) -> dict:
        started = time.perf_counter()
        materials = state.get("materials_found") or []
        reqs = state.get("policy_requirements") or []
        form = state.get("form_fields") or {}
        applicant_type = state.get("applicant_type") or "不确定"
        self_report = state.get("self_report") or ""
        present_names = [str(m.get("name") or "") for m in materials if m.get("present")]

        def has(*kws: str) -> bool:
            return any(any(k in n for k in kws) for n in present_names)

        def refs_for(*kws: str) -> list[int]:
            out: list[int] = []
            for r in reqs:
                if any(k in str(r.get("requirement") or "") for k in kws):
                    for n in r.get("evidence") or []:
                        if n not in out:
                            out.append(int(n))
            return out

        issues: list[dict] = []
        # 1) 必要材料缺件（确定性）
        if not has("承诺书"):
            issues.append({"type": "missing_material", "severity": "high", "detail": "缺少必要材料：承诺书", "evidence_refs": refs_for("承诺书")})
        if not has("身份证"):
            issues.append({"type": "missing_material", "severity": "high", "detail": "缺少必要材料：身份证", "evidence_refs": refs_for("身份证")})
        contact_agent = bool(form.get("contact_agent")) or mentions_contact_agent(self_report)
        if contact_agent and not has("授权委托书"):
            issues.append({"type": "missing_material", "severity": "high", "detail": "由经办人代办，但未提供授权委托书（经办人必须提供授权委托书）", "evidence_refs": refs_for("授权委托书", "经办人")})

        # 2) 关键信息缺失 → 无法核对条件
        if applicant_type == "不确定":
            issues.append({"type": "unverifiable", "severity": "medium", "detail": "申请人类型不明确（城市中等偏下收入住房困难家庭 / 新就业人员 / 外来务工人员），无法核对适用条件", "evidence_refs": refs_for("申请", "条件")})
        missing_info = [p for p, ok in (("家庭收入", form.get("income_provided")), ("家庭住房", form.get("housing_provided"))) if not ok]
        if missing_info:
            issues.append({"type": "unverifiable", "severity": "medium", "detail": "自述未提供" + "、".join(missing_info) + "情况，无法核对申请条件", "evidence_refs": refs_for("家庭住房", "收入")})

        # 3) 新就业 / 外来务工人员：流程提示
        if applicant_type in ("新就业人员", "外来务工人员"):
            issues.append({"type": "process_note", "severity": "low", "detail": "新就业人员、外来务工人员应向用人单位提交书面申请，由用人单位审核后统一报送住房保障主管部门", "evidence_refs": refs_for("用人单位")})

        # 4) LLM 复核（只补充非缺件类问题；缺件以确定性规则为准）
        user = (
            f"【申请人类型】{applicant_type}\n"
            f"【申请人自述】{self_report[:300]}\n"
            f"【表单信息】{json.dumps(form, ensure_ascii=False)}\n"
            f"【材料解析结果】{json.dumps([{'name': m.get('name'), 'present': m.get('present')} for m in materials], ensure_ascii=False)}\n"
            f"【政策要求】{json.dumps(reqs, ensure_ascii=False)[:1500]}"
        )
        data = self._chat_json(CHECK_SYSTEM, user)
        existing_sig = {(i["type"], i["detail"][:16]) for i in issues}
        for x in data.get("issues") or []:
            if not isinstance(x, dict):
                continue
            t = str(x.get("type") or "").strip()
            sev = str(x.get("severity") or "medium").strip()
            detail = str(x.get("detail") or "").strip()
            if t not in ALLOWED_ISSUE_TYPES or sev not in ALLOWED_SEVERITIES or not detail:
                continue
            if t != "inconsistent":
                # 缺件 / 无法核验 / 流程提示 以确定性规则为准，避免 LLM 重复与臆造（如"未提供户籍证明"）
                continue
            sig = (t, detail[:16])
            if sig in existing_sig:
                continue
            existing_sig.add(sig)
            ev = [
                int(n)
                for n in (x.get("evidence_refs") or [])
                if isinstance(n, (int, float)) and 1 <= int(n) <= len(state.get("policy_evidence") or [])
            ]
            issues.append({"type": t, "severity": sev, "detail": detail[:200], "evidence_refs": ev[:4]})

        needs_human = any(i["severity"] == "high" or i["type"] == "unverifiable" for i in issues)
        trace = self._trace_item(
            state, "consistency_agent", started, issues=len(issues), needs_human_review=needs_human
        )
        return {"issues": issues, "needs_human_review": needs_human, "trace": trace}

    # ---------------- 4. 报告生成 Agent ----------------
    def report_agent(self, state: dict) -> dict:
        started = time.perf_counter()
        reqs = state.get("policy_requirements") or []
        mats = state.get("materials_found") or []
        issues = state.get("issues") or []
        evidence = state.get("policy_evidence") or []
        applicant_type = state.get("applicant_type") or "不确定"

        req_text = " ".join(str(r.get("requirement") or "") for r in reqs)
        required_flags = {
            "承诺书": ("承诺书" in req_text) if reqs else True,
            "身份证": ("身份证" in req_text) if reqs else True,
            "授权委托书": ("授权委托书" in req_text) if reqs else False,
        }
        by_name = {str(m.get("name") or ""): m for m in mats}
        checklist: list[dict] = []
        for name, required in required_flags.items():
            m = by_name.get(name)
            present = bool(m and m.get("present"))
            if not required and not present:
                continue
            note = ""
            if m:
                note = str(m.get("source") or "") or str(m.get("evidence") or "")
            checklist.append({"item": name, "required": required, "present": present, "note": note[:80]})
        for m in mats:
            n = str(m.get("name") or "")
            if n and n not in required_flags and m.get("present"):
                checklist.append({"item": n, "required": False, "present": True, "note": str(m.get("source") or "")[:80]})

        conditions = [
            str(r.get("requirement") or "")
            for r in reqs
            if r.get("mandatory")
            and not any(k in str(r.get("requirement") or "") for k in ("承诺书", "身份证", "授权委托书"))
        ][:6]

        citations = [
            {
                "ref": e["ref"],
                "title": e.get("title") or "",
                "section": e.get("section") or "",
                "snippet": (e.get("text") or "")[:120],
                "chunk_id": e.get("chunk_id") or "",
                "score": e.get("score"),
            }
            for e in evidence[:5]
        ]

        brief = json.dumps(
            {
                "applicant_type": applicant_type,
                "checklist": checklist,
                "conditions": conditions,
                "issues": [
                    {"type": i["type"], "severity": i["severity"], "detail": i["detail"]} for i in issues
                ],
                "needs_human_review": bool(state.get("needs_human_review")),
            },
            ensure_ascii=False,
        )
        data = self._chat_json(REPORT_SYSTEM, brief)
        summary = str(data.get("summary") or "").strip()
        next_steps = [str(x).strip() for x in (data.get("next_steps") or []) if str(x).strip()][:5]

        missing_items = [c["item"] for c in checklist if c["required"] and not c["present"]]
        if not summary:
            summary = "预检完成：" + (
                "材料齐全，可继续核对申请条件。" if not missing_items else "缺少必要材料：" + "、".join(missing_items) + "。"
            )
        if not next_steps:
            next_steps = [f"补充材料：{it}" for it in missing_items]
            if any(i["type"] == "unverifiable" for i in issues):
                next_steps.append("补充家庭收入 / 住房信息后复核申请条件")
            if state.get("needs_human_review"):
                next_steps.append("提交人工复核")
            if not next_steps:
                next_steps = ["材料齐全，可携带原件到政务服务中心窗口办理"]

        report = {
            "case_id": state.get("case_id") or "",
            "applicant_type": applicant_type,
            "summary": summary,
            "checklist": checklist,
            "conditions": conditions,
            "issues": issues,
            "next_steps": next_steps,
            "citations": citations,
            "needs_human_review": bool(state.get("needs_human_review")),
            "generated_at": time.time(),
        }
        trace = self._trace_item(state, "report_agent", started, issues=len(issues), checklist=len(checklist))
        return {"report": report, "trace": trace}

    # ---------------- 5. 人工复核（interrupt / resume） ----------------
    def human_review(self, state: dict) -> dict:
        started = time.perf_counter()
        decision = interrupt(
            {
                "type": "precheck_review",
                "case_id": state.get("case_id") or "",
                "report": state.get("report"),
                "issues": state.get("issues") or [],
            }
        )
        if isinstance(decision, dict):
            d = str(decision.get("decision") or "approve").strip()
            c = str(decision.get("comment") or "").strip()
        else:
            d, c = str(decision or "approve").strip(), ""
        trace = self._trace_item(state, "human_review", started, decision=d)
        return {"review_decision": d, "review_comment": c, "trace": trace}

    # ---------------- 6. 收尾 ----------------
    def finalize(self, state: dict) -> dict:
        started = time.perf_counter()
        report = dict(state.get("report") or {})
        if state.get("review_decision"):
            report["review"] = {
                "decision": state.get("review_decision"),
                "comment": state.get("review_comment") or "",
            }
            report["status"] = "reviewed"
        else:
            report["status"] = "auto_passed"
        trace = self._trace_item(state, "finalize", started, status=report["status"])
        return {"final_report": report, "trace": trace}
