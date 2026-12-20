from policy_rag.config import Settings
from policy_rag.llm.client import LLMClient
from policy_rag.models import Chunk
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.hybrid import rrf_fuse
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.vector_store import VectorStore


class HybridRetriever:
    """混合检索 + 重排（把问答图 retrieve/grade 的能力抽成可复用函数，供多 Agent 预检的 policy_agent 使用）。

    等价于：对每条 query 做 embed_query → 向量检索 + BM25 → RRF 融合 → 合并候选 → rerank(top_k) → 阈值过滤。
    """

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        vector_store: VectorStore,
        bm25: BM25Index | None,
        reranker: Reranker,
    ):
        self.settings = settings
        self.llm = llm
        self.vector_store = vector_store
        self.bm25 = bm25
        self.reranker = reranker

    def retrieve(
        self,
        queries: list[str],
        filters: dict | None = None,
        top_k: int | None = None,
        rerank_query: str | None = None,
    ) -> list[Chunk]:
        filters = filters or {}
        if not queries:
            return []
        embed_on = getattr(self.llm, "embedding_enabled", True)
        bm25_on = bool(self.settings.enable_bm25 and self.bm25)

        merged: dict[str, Chunk] = {}
        for query in queries:
            qv = self.llm.embed_query([query]) if embed_on else []
            vec = self.vector_store.search(qv[0], filters=filters) if qv else []
            kw = (
                self.bm25.search(query, top_k=self.settings.bm25_top_k, filters=filters)
                if bm25_on
                else []
            )
            fused = rrf_fuse(vec, kw, k=self.settings.rrf_k, top_k=self.settings.vector_top_k)
            for c in fused:
                prev = merged.get(c.chunk_id)
                if prev is None or c.score > prev.score:
                    merged[c.chunk_id] = c

        candidates = sorted(merged.values(), key=lambda c: c.score, reverse=True)[
            : self.settings.vector_top_k
        ]
        if not candidates:
            return []

        k = top_k or self.settings.rerank_top_k
        if getattr(self.reranker, "enabled", False):
            q = rerank_query or queries[0]
            scored = self.reranker.rerank(q, candidates, top_k=len(candidates))
            kept = [c for c in scored if (c.rerank_score or 0.0) >= self.settings.min_relevance]
            return kept[:k]

        for c in candidates:
            c.rerank_score = c.score
        return candidates[:k]
