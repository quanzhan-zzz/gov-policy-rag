from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from policy_rag.agents.precheck_nodes import PrecheckNodes
from policy_rag.agents.precheck_state import PrecheckState
from policy_rag.observability import wrap_graph_node

# 由 supervisor 条件路由到的节点（最后两个是收尾 / 人工复核）
AGENT_NODES = (
    "material_agent",
    "policy_agent",
    "consistency_agent",
    "report_agent",
    "human_review",
    "finalize",
)


def route_after_supervisor(state: PrecheckState) -> str:
    nxt = state.get("next_agent") or "END"
    return nxt if (nxt in AGENT_NODES or nxt == "END") else "END"


def build_precheck_graph(nodes: PrecheckNodes, checkpointer=None):
    """Supervisor 循环图：START → supervisor →（条件边）子 Agent / human_review / finalize → 回到 supervisor → END。"""
    g = StateGraph(PrecheckState)
    g.add_node("supervisor", wrap_graph_node("precheck.supervisor", nodes.supervisor))
    g.add_node("end", lambda state: {})
    for name in AGENT_NODES:
        g.add_node(name, wrap_graph_node(f"precheck.{name}", getattr(nodes, name)))

    g.add_edge(START, "supervisor")
    mapping = {name: name for name in AGENT_NODES}
    mapping["END"] = "end"
    g.add_conditional_edges("supervisor", route_after_supervisor, mapping)
    for name in AGENT_NODES:
        g.add_edge(name, "supervisor")
    g.add_edge("end", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
