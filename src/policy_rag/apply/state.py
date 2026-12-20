"""边聊边办（对话式办事引导）的状态与槽位定义。

第一个事项：公租房申请（常州，知识库为《公租房申请_详版》）。
槽位是任务状态机里的结构化信息，由「用户自述 + LLM 抽取 + 规则兜底」共同填充；
资格判断不交给 LLM，而是由规则 + 政策原文引用生成「办事方案」。
"""

from typing import Any, TypedDict

TASK_NAME = "公租房申请"

HOME_TYPE = "城市中等偏下收入住房困难家庭"
NEW_EMPLOYED = "新就业人员"
MIGRANT_WORKER = "外来务工人员"
APPLICANT_TYPES = (HOME_TYPE, NEW_EMPLOYED, MIGRANT_WORKER)

# 槽位顺序 = 展示顺序
SLOT_ORDER = ("applicant_type", "income", "housing", "contact_agent", "hukou")

# 必填 4 项：缺任何一项都先追问（一次列全，不一问一答）
REQUIRED_SLOTS = ("applicant_type", "income", "housing", "contact_agent")

SLOT_DEFS: dict[str, dict[str, str]] = {
    "applicant_type": {
        "label": "申请人类型",
        "hint": "城市中等偏下收入住房困难家庭 / 新就业人员 / 外来务工人员",
    },
    "income": {"label": "家庭人均月收入", "hint": "例如：1800 元/月（暂无收入也可说明）"},
    "housing": {"label": "住房情况", "hint": "例如：无自有住房 / 有自有住房 / 租房"},
    "contact_agent": {"label": "是否委托经办人代办", "hint": "是 / 否"},
    "hukou": {"label": "户籍", "hint": "例如：本市户籍 / 非本市户籍（选填）"},
}

APPLY_NODE_LABELS = {
    "extract": "槽位抽取",
    "ask": "追问缺失信息",
    "plan": "生成办事方案",
    "reply": "方案说明",
    "cancel": "退出办理",
}


class ApplyState(TypedDict, total=False):
    # ---- 本轮输入 ----
    message: str
    intent: str                      # continue | restart | cancel
    # ---- 任务状态（由 ApplyStore 持久化，下一轮作为输入传回） ----
    slots: dict[str, str]            # 已收集槽位
    missing: list[str]               # 缺失的必填槽位
    plan: dict[str, Any] | None      # 办事方案（材料 / 路径 / 条件提示 / 引用）
    status: str                      # collecting | planned | cancelled
    # ---- 本轮输出 ----
    llm_used: bool                   # 槽位抽取是否调用了 LLM（False = 规则快速通道）
    reply: str
    card: dict[str, Any] | None      # 前端「边聊边办」卡片
