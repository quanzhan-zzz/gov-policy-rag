import pytest

from policy_rag.config import Settings
from policy_rag.graph.nodes import Nodes
from policy_rag.models import Chunk
from policy_rag.retrieval.reranker import Reranker


def _chunks():
    return [
        Chunk(chunk_id="a", doc_id="d", text="a", score=0.9),
        Chunk(chunk_id="b", doc_id="d", text="b", score=0.1),
    ]


def test_reranker_none_is_passthrough_by_rrf_score():
    r = Reranker(Settings(rerank_provider="none"))
    assert r.enabled is False
    out = r.rerank("q", _chunks(), top_k=1)
    assert len(out) == 1 and out[0].chunk_id == "a" and out[0].rerank_score == 0.9


def test_reranker_unknown_provider_raises():
    r = Reranker(Settings(rerank_provider="bogus"))
    with pytest.raises(ValueError):
        r.rerank("q", _chunks(), top_k=1)


def test_ablation_switches_skip_llm_calls():
    # 关闭改写：直接返回原问题，不调用 LLM
    n1 = Nodes(Settings(enable_rewrite=False), llm=None, vector_store=None, bm25=None, reranker=None)
    assert n1.rewrite({"question": "公租房怎么申请？"}) == {"rewritten_queries": ["公租房怎么申请？"]}
    # 关闭依据校验：直接 grounded=True，不调用 LLM
    n2 = Nodes(Settings(enable_verify=False), llm=None, vector_store=None, bm25=None, reranker=None)
    assert n2.verify({"answer": "随便什么回答"})["grounded"] is True
