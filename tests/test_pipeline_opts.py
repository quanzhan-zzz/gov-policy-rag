from policy_rag.config import Settings
from policy_rag.graph.nodes import Nodes


class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        return self.payload


def test_rewrite_is_a_separate_llm_call_after_normalize():
    """回归：尝试过把意图识别+改写合并成一次 LLM 调用，评测从 100% 掉到 93.5%，已回滚为独立调用。"""
    norm_llm = _FakeLLM({"intent": "procedure", "region": "上海"})
    n = Nodes(Settings(enable_rewrite=True), llm=norm_llm, vector_store=None, bm25=None, reranker=None)
    out = n.normalize(
        {"question": "那需要什么材料？", "history": [{"question": "如何申请公租房", "answer": "…"}]}
    )
    assert out["intent"] == "procedure" and out["filters"] == {"region": "上海"}
    assert "rewritten_queries" not in out  # normalize 不再顺带产出改写查询

    rw_llm = _FakeLLM({"queries": ["公租房申请需要什么材料", "公共租赁住房 材料清单"]})
    n2 = Nodes(Settings(enable_rewrite=True), llm=rw_llm, vector_store=None, bm25=None, reranker=None)
    assert n2.rewrite({"question": "那需要什么材料？", "history": []}) == {
        "rewritten_queries": ["那需要什么材料？", "公租房申请需要什么材料", "公共租赁住房 材料清单"]
    }
    assert rw_llm.calls == 1
