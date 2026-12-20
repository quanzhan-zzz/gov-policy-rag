from typing import Any, TypedDict

from policy_rag.models import Chunk


class RAGState(TypedDict, total=False):
    question: str
    intent: str
    filters: dict[str, Any]
    rewritten_queries: list[str]
    candidates: list[Chunk]
    reranked: list[Chunk]
    answer: str
    citations: list[dict]
    grounded: bool
    confidence: float
    expand_retry: int
    verify_retry: int
    refused: bool
    error: str | None
    # 多轮对话：最近几轮 {"question": ..., "answer": ...}
    history: list[dict]
    # 是否逐 token 流式输出（/chat/stream 传 True，/chat 传 False）
    stream_tokens: bool
