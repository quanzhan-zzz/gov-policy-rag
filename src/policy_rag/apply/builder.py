"""边聊边办 LangGraph 图：START → extract（槽位抽取）→ 条件边 → ask / plan / reply / cancel → END。

每轮对话是图的一次执行；任务状态（slots / plan）由 ApplyService 存入 Redis 快照并在下一轮作为输入传回，
因此服务重启、多 worker 也能接着聊（不依赖进程内 checkpoint）。
"""

from langgraph.graph import END, START, StateGraph

from policy_rag.apply.nodes import ApplyNodes
from policy_rag.apply.state import ApplyState


def route_after_extract(state: ApplyState) -> str:
    if state.get("intent") == "cancel":
        return "cancel"
    if state.get("missing"):
        return "ask"
    if not state.get("plan"):
        return "plan"
    return "reply"


def build_apply_graph(nodes: ApplyNodes):
    g = StateGraph(ApplyState)
    g.add_node("extract", nodes.extract)
    g.add_node("ask", nodes.ask)
    g.add_node("plan", nodes.plan)
    g.add_node("reply", nodes.reply)
    g.add_node("cancel", nodes.cancel)

    g.add_edge(START, "extract")
    g.add_conditional_edges(
        "extract",
        route_after_extract,
        {"ask": "ask", "plan": "plan", "reply": "reply", "cancel": "cancel"},
    )
    for name in ("ask", "plan", "reply", "cancel"):
        g.add_edge(name, END)
    return g.compile()
