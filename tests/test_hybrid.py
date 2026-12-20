from policy_rag.models import Chunk
from policy_rag.retrieval.hybrid import rrf_fuse


def _c(cid: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d", text=cid)


def test_rrf_prefers_common_hit():
    vec = [_c("a"), _c("b"), _c("c")]
    bm25 = [_c("b"), _c("d")]
    fused = rrf_fuse(vec, bm25, k=60, top_k=10)
    assert fused[0].chunk_id == "b"
    assert {c.chunk_id for c in fused} == {"a", "b", "c", "d"}
    assert fused[0].vector_rank == 2 and fused[0].bm25_rank == 1
