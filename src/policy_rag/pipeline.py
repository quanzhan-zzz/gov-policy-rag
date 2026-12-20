from dataclasses import dataclass

from policy_rag.config import Settings, get_settings
from policy_rag.documents import DocumentService
from policy_rag.graph.builder import build_graph
from policy_rag.ingest.indexer import load_all_chunks
from policy_rag.llm.client import LLMClient
from policy_rag.llm_cache import LLMCache
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.vector_store import VectorStore


@dataclass
class Pipeline:
    settings: Settings
    graph: object
    llm: LLMClient
    vector_store: VectorStore
    bm25: BM25Index
    service: DocumentService
    reranker: Reranker


def _load_bm25(settings: Settings) -> BM25Index:
    """优先从 pgvector 全量重建 BM25（与向量库同源）；数据库不可用时退回本地 pickle。"""
    try:
        return BM25Index(load_all_chunks(settings))
    except Exception:
        p = settings.processed_dir / "bm25.pkl"
        try:
            return BM25Index.load(p) if p.exists() else BM25Index([])
        except Exception:
            return BM25Index([])


def build_pipeline(settings: Settings | None = None) -> Pipeline:
    settings = settings or get_settings()
    llm = LLMClient(settings)
    vector_store = VectorStore(settings)
    bm25 = _load_bm25(settings)
    reranker = Reranker(settings)
    cache = (
        LLMCache(settings.redis_url, settings.llm_cache_ttl_seconds)
        if settings.llm_cache_enabled
        else None
    )
    graph = build_graph(settings, llm, vector_store, bm25, reranker, cache=cache)
    service = DocumentService(settings, llm, bm25)
    return Pipeline(
        settings=settings,
        graph=graph,
        llm=llm,
        vector_store=vector_store,
        bm25=bm25,
        service=service,
        reranker=reranker,
    )
