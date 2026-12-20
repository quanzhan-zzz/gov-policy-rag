from langgraph.types import Command

from policy_rag.agents.precheck_builder import build_precheck_graph
from policy_rag.agents.precheck_nodes import PrecheckNodes, mentions_contact_agent
from policy_rag.models import Chunk, DocMeta

MATERIALS_OK = {
    "applicant_type": "城市中等偏下收入住房困难家庭",
    "form_fields": {
        "income_provided": True,
        "housing_provided": True,
        "contact_agent": False,
        "summary": "户籍家庭申请公租房",
    },
    "materials_found": [
        {"name": "身份证", "present": True, "evidence": "身份证", "source": "身份证.txt", "confidence": 0.9},
        {"name": "承诺书", "present": True, "evidence": "承诺书", "source": "承诺书.txt", "confidence": 0.9},
    ],
}
REQS = [
    {"requirement": "需提交承诺书1份（必要）", "mandatory": True, "evidence": [1]},
    {"requirement": "需提交身份证1份（必要）", "mandatory": True, "evidence": [1]},
    {"requirement": "家庭住房、收入和财产方面符合规定条件", "mandatory": True, "evidence": [1]},
]


class FakeLLM:
    """按 system prompt 关键字返回预置 JSON；Supervisor 选「可选 Agent」里的第一个候选。"""

    def __init__(self, materials=None, reqs=None, issues=None, report=None):
        self.materials = materials if materials is not None else MATERIALS_OK
        self.reqs = REQS if reqs is None else reqs
        self.issues = issues or []
        self.report = report or {"summary": "fake 预检摘要", "next_steps": ["按提示补正"]}
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        if "Supervisor" in system:
            line = next((l for l in user.splitlines() if l.startswith("可选 Agent：")), "")
            cands = [c.strip() for c in line.split("：", 1)[-1].split(",") if c.strip()]
            return {"next": cands[0] if cands else "END", "reason": "fake-supervisor"}
        if "材料解析" in system:
            return self.materials
        if "政策检索" in system:
            return {"requirements": self.reqs}
        if "一致性校验" in system:
            return {"issues": self.issues}
        if "报告生成" in system:
            return self.report
        return {}


class StubRetriever:
    def retrieve(self, queries, **kwargs):
        meta = DocMeta(doc_id="公租房申请_详版", title="公租房申请")
        return [
            Chunk(
                chunk_id="公租房申请_详版#chunk_003",
                doc_id="公租房申请_详版",
                section="办理材料",
                text="办理材料：承诺书、身份证各1份，必要；城市中等偏下收入家庭需在家庭住房、收入和财产方面符合规定条件。",
                meta=meta,
                score=0.9,
                rerank_score=0.99,
            )
        ]


def _graph(llm, max_steps=10):
    nodes = PrecheckNodes(llm=llm, retriever=StubRetriever(), max_steps=max_steps)
    return build_precheck_graph(nodes)


FILES_OK = [
    {"filename": "身份证.txt", "readable": True, "text": "居民身份证 姓名 张三", "error": ""},
    {"filename": "承诺书.txt", "readable": True, "text": "承诺书 本人承诺所填信息真实有效", "error": ""},
]
SELF_REPORT = "本人为本市户籍家庭，家庭人均月收入1800元，无自有住房，家庭财产符合规定，申请公租房。"


def test_precheck_complete_case_runs_all_agents_and_auto_passes():
    llm = FakeLLM()
    graph = _graph(llm)
    cfg = {"configurable": {"thread_id": "case-ok"}}
    state = graph.invoke(
        {"case_id": "case-ok", "self_report": SELF_REPORT, "files": FILES_OK, "iteration": 0, "trace": []},
        cfg,
    )
    # 4 个子 Agent 都跑过
    nodes = [t["node"] for t in state["trace"]]
    for a in ("material_agent", "policy_agent", "consistency_agent", "report_agent"):
        assert a in nodes
    # 材料齐全、信息完整 → 无需人工复核 → finalize 自动通过
    assert state.get("needs_human_review") is False
    assert state["final_report"]["status"] == "auto_passed"
    checklist = {c["item"]: c for c in state["final_report"]["checklist"]}
    assert checklist["承诺书"]["present"] and checklist["身份证"]["present"]
    # 每条结论有政策引用
    assert state["final_report"]["citations"]


def test_precheck_missing_material_interrupts_and_resumes_with_review():
    mats = {
        "applicant_type": "城市中等偏下收入住房困难家庭",
        "form_fields": {"income_provided": True, "housing_provided": True, "contact_agent": False, "summary": "缺身份证"},
        "materials_found": [
            {"name": "承诺书", "present": True, "evidence": "承诺书", "source": "承诺书.txt", "confidence": 0.9}
        ],
    }
    llm = FakeLLM(materials=mats)
    graph = _graph(llm)
    cfg = {"configurable": {"thread_id": "case-missing"}}
    state = graph.invoke(
        {
            "case_id": "case-missing",
            "self_report": SELF_REPORT,
            "files": [FILES_OK[1]],
            "iteration": 0,
            "trace": [],
        },
        cfg,
    )
    # 缺身份证（high）→ needs_human_review → human_review 节点 interrupt 挂起
    issue_types = {i["type"] for i in state["issues"]}
    assert "missing_material" in issue_types
    assert state["needs_human_review"] is True
    assert graph.get_state(cfg).interrupts  # 确实中断等待人工复核
    assert state.get("final_report") is None

    # 人工复核 resume → 继续 finalize
    final = graph.invoke(
        Command(resume={"decision": "needs_info", "comment": "请补交身份证"}), cfg
    )
    assert final["final_report"]["status"] == "reviewed"
    assert final["final_report"]["review"]["decision"] == "needs_info"
    assert graph.get_state(cfg).interrupts == ()


def test_supervisor_respects_max_steps():
    llm = FakeLLM()
    graph = _graph(llm, max_steps=2)
    cfg = {"configurable": {"thread_id": "case-limit"}}
    state = graph.invoke(
        {"case_id": "case-limit", "self_report": SELF_REPORT, "files": FILES_OK, "iteration": 0, "trace": []},
        cfg,
    )
    sup = [t for t in state["trace"] if t["node"] == "supervisor"]
    assert len(sup) == 3 and sup[-1]["next"] == "END" and "上限" in sup[-1]["reason"]
    assert state.get("final_report") is None  # 未跑完就强制结束


def test_contact_agent_keyword_ignores_negation():
    assert mentions_contact_agent("由经办人代办申请") is True
    assert mentions_contact_agent("委托他人办理") is True
    assert mentions_contact_agent("无经办人代办") is False
    assert mentions_contact_agent("本人自行办理，不需要委托") is False
