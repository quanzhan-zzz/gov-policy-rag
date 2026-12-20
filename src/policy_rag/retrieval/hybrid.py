from policy_rag.models import Chunk


def rrf_fuse(
    vector_results: list[Chunk],
    bm25_results: list[Chunk],
    k: int = 60,
    top_k: int = 20,
) -> list[Chunk]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)。"""
    merged: dict[str, Chunk] = {}
    scores: dict[str, float] = {}
    for rank, c in enumerate(vector_results, start=1):
        item = merged.setdefault(c.chunk_id, c.model_copy(deep=True))
        item.vector_rank = rank
        scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
    for rank, c in enumerate(bm25_results, start=1):
        item = merged.setdefault(c.chunk_id, c.model_copy(deep=True))
        item.bm25_rank = rank
        scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
    for cid, c in merged.items():
        c.score = scores[cid]
    return sorted(merged.values(), key=lambda c: c.score, reverse=True)[:top_k]
