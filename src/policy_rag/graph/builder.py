from langgraph.graph import END, START, StateGraph

from policy_rag.config import Settings
from policy_rag.graph.nodes import Nodes
from policy_rag.graph.state import RAGState
from policy_rag.llm.client import LLMClient
from policy_rag.observability import wrap_graph_node
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.vector_store import VectorStore


def route_after_gate(state: RAGState) -> str:
    """normalize 与 rewrite 并行完成后，按意图决定是否检索。"""
    return "retrieve" if state.get("intent") in {"policy_qa", "procedure"} else "direct"


def route_after_grade(state: RAGState) -> str:
    if state.get("reranked"):
        return "generate"
    if state.get("expand_retry", 0) < 1:
        return "expand"
    return "refuse"


def route_after_verify(state: RAGState) -> str:
    if state.get("grounded"):
        return "finalize"
    if state.get("verify_retry", 0) < 1:
        return "regenerate"
    return "finalize"


def build_graph(
    settings: Settings,
    llm: LLMClient,
    vector_store: VectorStore,
    bm25: BM25Index | None,
    reranker: Reranker,
    cache=None,
):
    nodes = Nodes(settings, llm, vector_store, bm25, reranker, cache=cache)
    g = StateGraph(RAGState)

    g.add_node("gate", lambda state: {})
    g.add_node("normalize", wrap_graph_node("rag.normalize", nodes.normalize))
    g.add_node("direct", wrap_graph_node("rag.direct", nodes.direct_answer))
    g.add_node("rewrite", wrap_graph_node("rag.rewrite", nodes.rewrite))
    g.add_node("retrieve", wrap_graph_node("rag.retrieve", nodes.retrieve))
    g.add_node("grade", wrap_graph_node("rag.grade", nodes.grade))
    g.add_node("expand", wrap_graph_node("rag.expand", nodes.expand))
    g.add_node("generate", wrap_graph_node("rag.generate", nodes.generate))
    g.add_node("verify", wrap_graph_node("rag.verify", nodes.verify))
    g.add_node("regenerate", wrap_graph_node("rag.regenerate", nodes.regenerate))
    g.add_node("finalize", wrap_graph_node("rag.finalize", nodes.finalize))
    g.add_node("refuse", wrap_graph_node("rag.refuse", nodes.refuse))

    # normalize（意图/过滤条件）与 rewrite（查询改写）互不依赖 → 并行发起两次 LLM 调用，
    # 在 gate 汇合后按意图路由；相较串行可省掉一整次 LLM 往返延迟。
    g.add_edge(START, "normalize")
    g.add_edge(START, "rewrite")
    g.add_edge("normalize", "gate")
    g.add_edge("rewrite", "gate")
    g.add_conditional_edges(
        "gate", route_after_gate, {"retrieve": "retrieve", "direct": "direct"}
    )
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "expand": "expand", "refuse": "refuse"},
    )
    g.add_edge("expand", "retrieve")
    g.add_edge("generate", "verify")
    g.add_conditional_edges(
        "verify", route_after_verify, {"finalize": "finalize", "regenerate": "regenerate"}
    )
    g.add_edge("regenerate", "generate")
    g.add_edge("finalize", END)
    g.add_edge("direct", END)
    g.add_edge("refuse", END)
    return g.compile()
