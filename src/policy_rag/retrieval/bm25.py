import pickle
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from policy_rag.models import Chunk
from policy_rag.retrieval.filters import meta_matches

_STOP = set("的 了 和 是 在 与 及 或 对 为 等 中 有 将 由 从 到 按 并 其 之 而 也 就 都 但 如 若 则 以 于".split())
_PUNCT = re.compile(r"^[\W_]+$")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for t in jieba.lcut(text):
        t = t.strip()
        if not t or _PUNCT.match(t) or t in _STOP:
            continue
        tokens.append(t)
    return tokens


class BM25Index:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.rebuild(chunks or [])

    def rebuild(self, chunks: list[Chunk]) -> None:
        """原地重建索引：上传/删除文档后调用，运行中的图节点持有的是同一个对象。"""
        self.chunks = chunks
        self.corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[Chunk]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        out: list[Chunk] = []
        for i in ranked:
            if scores[i] <= 0:
                break
            c = self.chunks[i]
            if filters and not meta_matches(c.meta.model_dump() if c.meta else {}, filters):
                continue
            item = c.model_copy(deep=True)
            item.score = float(scores[i])
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        with path.open("rb") as f:
            return pickle.load(f)
