from policy_rag.config import Settings
from policy_rag.graph.builder import build_graph
from policy_rag.graph.nodes import Nodes
from policy_rag.llm_cache import LLMCache, cache_key
from policy_rag.models import Chunk
from policy_rag.retrieval.reranker import Reranker


def test_graph_fans_out_normalize_and_rewrite_from_start():
    s = Settings(rerank_provider="none", llm_cache_enabled=False)
    g = build_graph(s, llm=object(), vector_store=None, bm25=None, reranker=Reranker(s))
    edges = {(e.source, e.target) for e in g.get_graph().edges}
    assert ("__start__", "normalize") in edges and ("__start__", "rewrite") in edges
    assert ("normalize", "gate") in edges and ("rewrite", "gate") in edges


def test_verify_rejects_missing_or_invalid_citation_without_llm():
    n = Nodes(Settings(enable_verify=True), llm=None, vector_store=None, bm25=None, reranker=None)
    chunks = [Chunk(chunk_id="a", doc_id="d", text="t")]
    assert n.verify({"answer": "没有引用", "reranked": chunks})["grounded"] is False
    assert n.verify({"answer": "越界引用[3]", "reranked": chunks})["grounded"] is False


class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        return self.payload


class _FakeCache:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v):
        self.d[k] = v


def test_normalize_and_rewrite_hit_cache_on_second_call():
    cache = _FakeCache()
    st = {"question": "如何申请公租房？"}
    llm1 = _FakeLLM({"intent": "procedure", "region": "上海"})
    n1 = Nodes(Settings(enable_rewrite=True), llm=llm1, vector_store=None, bm25=None, reranker=None, cache=cache)
    assert n1.normalize(dict(st))["intent"] == "procedure"
    assert n1.normalize(dict(st))["intent"] == "procedure"
    assert llm1.calls == 1  # 第二次命中缓存

    llm2 = _FakeLLM({"queries": ["公租房申请流程"]})
    n2 = Nodes(Settings(enable_rewrite=True), llm=llm2, vector_store=None, bm25=None, reranker=None, cache=cache)
    # 无历史时 rewrite 会把原问题放在第一条
    assert n2.rewrite(dict(st))["rewritten_queries"] == ["如何申请公租房？", "公租房申请流程"]
    assert n2.rewrite(dict(st))["rewritten_queries"] == ["如何申请公租房？", "公租房申请流程"]
    assert llm2.calls == 1


def test_llm_cache_memory_roundtrip():
    c = LLMCache(use_redis=False)
    assert c.backend == "memory"
    key = cache_key("normalize:v1", "如何申请公租房")
    assert c.get(key) is None
    c.set(key, {"intent": "procedure"})
    assert c.get(key) == {"intent": "procedure"}
