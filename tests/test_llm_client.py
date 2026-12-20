from policy_rag.llm.client import _extract_json
from policy_rag.models import Chunk
from policy_rag.retrieval.hybrid import rrf_fuse


def test_extract_json_plain_and_fenced():
    assert _extract_json('{"intent": "policy_qa"}')["intent"] == "policy_qa"
    fenced = '```json\n{"intent": "procedure", "region": "上海"}\n```'
    assert _extract_json(fenced)["region"] == "上海"


def test_rrf_without_vector_degrades_to_bm25():
    bm25 = [Chunk(chunk_id="a", doc_id="d", text="a"), Chunk(chunk_id="b", doc_id="d", text="b")]
    fused = rrf_fuse([], bm25, k=60, top_k=10)
    assert [c.chunk_id for c in fused] == ["a", "b"]
    assert fused[0].vector_rank is None and fused[0].bm25_rank == 1
