"""边聊边办（对话式办事引导）的状态定义。

事项差异（槽位、规则、方案、引用）见 `matters.py`；本文件只放图状态与节点标签。
"""

from typing import Any, TypedDict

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
    matter_id: str                   # gongzufang | getihu（事项配置见 matters.py）
    # ---- 任务状态（由 ApplyStore 持久化，下一轮作为输入传回） ----
    slots: dict[str, str]            # 已收集槽位
    missing: list[str]               # 缺失的必填槽位
    plan: dict[str, Any] | None      # 办事方案（材料 / 路径 / 条件 / 时限 / 办理指引 / 引用）
    status: str                      # collecting | planned | cancelled
    # ---- 本轮输出 ----
    llm_used: bool                   # 槽位抽取是否调用了 LLM（False = 规则快速通道）
    reply: str
    card: dict[str, Any] | None      # 前端「边聊边办」卡片
