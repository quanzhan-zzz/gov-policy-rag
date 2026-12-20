from typing import Any, TypedDict

# Supervisor 循环上限（防止异常情况下死循环）
MAX_AGENT_STEPS = 10

SUB_AGENTS = (
    "material_agent",
    "policy_agent",
    "consistency_agent",
    "report_agent",
)

AGENT_LABELS = {
    "supervisor": "Supervisor · 调度",
    "material_agent": "材料解析 Agent",
    "policy_agent": "政策检索 Agent",
    "consistency_agent": "一致性校验 Agent",
    "report_agent": "报告生成 Agent",
    "human_review": "人工复核",
    "finalize": "归档结果",
    "END": "结束",
}


class PrecheckState(TypedDict, total=False):
    # ---- 输入 ----
    case_id: str
    self_report: str                     # 申请人自述 / 表单说明
    files: list[dict[str, Any]]          # [{filename, readable, text, error}]
    # ---- Supervisor ----
    iteration: int                       # 已决策步数（上限 MAX_AGENT_STEPS）
    next_agent: str                      # 本次要跳转的节点
    trace: list[dict[str, Any]]          # 每步 {node, ...} 便于前端展示 / 评测
    # ---- material_agent ----
    applicant_type: str                  # 城市中等偏下收入住房困难家庭 / 新就业人员 / 外来务工人员 / 不确定
    form_fields: dict[str, Any]          # {income_provided, housing_provided, contact_agent, summary}
    materials_found: list[dict[str, Any]]  # [{name, present, evidence, source, confidence}]
    # ---- policy_agent ----
    policy_queries: list[str]
    policy_evidence: list[dict[str, Any]]   # [{ref, chunk_id, title, section, text, score}]
    policy_requirements: list[dict[str, Any]]  # [{requirement, mandatory, evidence:[ref...]}]
    # ---- consistency_agent ----
    issues: list[dict[str, Any]]         # [{type, severity, detail, evidence_refs}]
    needs_human_review: bool
    # ---- report_agent ----
    report: dict[str, Any] | None
    # ---- human_review ----
    review_decision: str | None           # approve / needs_info / reject
    review_comment: str | None
    final_report: dict[str, Any] | None
