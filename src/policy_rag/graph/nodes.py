import re

from policy_rag.config import Settings
from policy_rag.graph.state import RAGState
from policy_rag.llm import prompts
from policy_rag.llm.client import LLMClient
from policy_rag.llm_cache import cache_key
from policy_rag.models import Chunk
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.hybrid import rrf_fuse
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.vector_store import VectorStore

_CITE_RE = re.compile(r"\[(\d+)\]")
REFUSE_TEXT = "根据现有政策资料无法回答该问题，建议咨询当地政务服务热线或查阅官方原文。"
_VAGUE_SET = {
    "如何申请", "怎么申请", "如何办理", "怎么办理", "怎么办", "怎么弄",
    "需要什么", "需要什么材料", "需要哪些材料", "需要什么条件", "要什么材料",
}


def is_truly_vague(question: str) -> bool:
    """没有任何主题的泛问才算模糊（缺地区不算）；其余 ambiguous 一律兜底为 procedure。"""
    q = re.sub(r"[\s？?。.!！,，、]", "", question or "")
    return len(q) <= 4 or q in _VAGUE_SET


def history_text(state: RAGState, max_turns: int = 4, max_chars: int = 260) -> str:
    """把最近几轮对话拼成给 LLM 的【对话历史】文本。"""
    history = state.get("history") or []
    lines: list[str] = []
    for turn in history[-max_turns:]:
        q = (turn.get("question") or "").strip()
        a = (turn.get("answer") or "").strip().replace("\n", " ")
        if len(a) > max_chars:
            a = a[:max_chars] + "…"
        if q:
            lines.append(f"用户：{q}")
        if a:
            lines.append(f"助手：{a}")
    return "\n".join(lines)


class Nodes:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        vector_store: VectorStore,
        bm25: BM25Index | None,
        reranker: Reranker,
        cache=None,
    ):
        self.settings = settings
        self.llm = llm
        self.vector_store = vector_store
        self.bm25 = bm25
        self.reranker = reranker
        self.cache = cache

    def _chat_json_cached(self, namespace: str, system: str, user: str) -> dict:
        """带缓存的结构化 LLM 调用（normalize / rewrite 的输入输出确定，适合缓存）。"""
        key = None
        if self.cache is not None:
            key = cache_key(namespace, user)
            cached = self.cache.get(key)
            if cached:
                return cached
        data = self.llm.chat_json(system, user)
        if self.cache is not None and key and data:
            self.cache.set(key, data)
        return data

    # ---------- 1. 意图识别 + 过滤条件抽取 ----------
    def normalize(self, state: RAGState) -> dict:
        question = state["question"]
        hist = history_text(state)
        user_msg = f"【对话历史】\n{hist}\n\n【当前问题】\n{question}" if hist else question
        data = self._chat_json_cached("normalize:v1", prompts.INTENT_SYSTEM, user_msg)
        intent = data.get("intent") or "policy_qa"
        if intent not in {"policy_qa", "procedure", "chitchat", "out_of_scope", "ambiguous"}:
            intent = "policy_qa"
        # 兜底：只有"如何申请/怎么办"这类没有主题的泛问才是 ambiguous；
        # 带具体事项（如"如何申请公租房"）或属于追问（有历史）时一律走检索。
        if intent == "ambiguous" and (hist or not is_truly_vague(question)):
            intent = "procedure"
        filters = {k: data.get(k) for k in ("region", "date", "doc_number") if data.get(k)}
        return {
            "intent": intent,
            "filters": filters,
            "expand_retry": state.get("expand_retry", 0),
            "verify_retry": state.get("verify_retry", 0),
            "refused": False,
        }

    # ---------- 2. 非检索分支 ----------
    def direct_answer(self, state: RAGState) -> dict:
        intent = state.get("intent")
        if intent == "ambiguous":
            answer = "您的问题信息不够完整，请补充所在城市、具体事项或政策名称，我再帮您查询。"
        elif intent == "chitchat":
            answer = "您好，我是政务政策问答助手，可以帮您查询政策文件、办事条件和材料要求。"
        else:
            answer = "该问题超出政务政策问答范围，我无法回答。"
        return {"answer": answer, "citations": [], "grounded": True, "confidence": 0.0, "refused": False}

    # ---------- 3. 查询改写（多轮：把追问改写成可独立检索的查询） ----------
    def rewrite(self, state: RAGState) -> dict:
        q = state["question"]
        if not self.settings.enable_rewrite:  # 消融：关闭改写，直接用原问题检索
            return {"rewritten_queries": [q]}
        hist = history_text(state)
        user_msg = f"【对话历史】\n{hist}\n\n【当前问题】\n{q}" if hist else q
        data = self._chat_json_cached("rewrite:v1", prompts.REWRITE_SYSTEM, user_msg)
        queries = [x.strip() for x in (data.get("queries") or []) if isinstance(x, str) and x.strip()]
        if not hist and q not in queries:
            queries.insert(0, q)
        if not queries:
            queries = [q]
        return {"rewritten_queries": queries[:3]}

    # ---------- 4. 混合检索（向量 + BM25 → RRF） ----------
    def retrieve(self, state: RAGState) -> dict:
        queries = state.get("rewritten_queries") or [state["question"]]
        filters = state.get("filters") or {}
        if state.get("expand_retry", 0) > 0:
            filters = {}  # 放宽过滤条件后重试
        merged: dict[str, Chunk] = {}
        embed_on = getattr(self.llm, "embedding_enabled", True)
        bm25_on = bool(self.settings.enable_bm25 and self.bm25)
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
        return {"candidates": candidates}

    # ---------- 5. 相关性打分（rerank + 阈值过滤） ----------
    def grade(self, state: RAGState) -> dict:
        candidates = state.get("candidates") or []
        if not candidates:
            return {"reranked": []}
        if self.reranker.enabled:
            # 用改写后的第一条查询做重排：追问已被消解成独立查询（如「公租房申请需要什么材料」）
            queries = state.get("rewritten_queries") or [state["question"]]
            rerank_query = queries[0] if queries else state["question"]
            scored = self.reranker.rerank(rerank_query, candidates, top_k=len(candidates))
            threshold = self.settings.min_relevance
        else:
            for c in candidates:
                c.rerank_score = c.score
            scored = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
            threshold = 0.0
        kept = [c for c in scored if (c.rerank_score or 0.0) >= threshold][
            : self.settings.rerank_top_k
        ]
        return {"reranked": kept}

    # ---------- 6. 扩召回（放宽过滤后重试一次） ----------
    def expand(self, state: RAGState) -> dict:
        return {"expand_retry": state.get("expand_retry", 0) + 1}

    # ---------- 7. 带引用生成 ----------
    def generate(self, state: RAGState) -> dict:
        context_chunks = state.get("reranked") or []
        if not context_chunks:
            return {"answer": REFUSE_TEXT, "citations": [], "grounded": False, "refused": True}
        lines = []
        for i, c in enumerate(context_chunks, start=1):
            meta = c.meta
            title = meta.title if meta else ""
            doc_number = meta.doc_number if meta else ""
            lines.append(f"[{i}] {title}（{doc_number}｜{c.section}）\n{c.text}")
        context = "\n\n".join(lines)
        strict = state.get("verify_retry", 0) > 0
        system = prompts.ANSWER_STRICT_SYSTEM if strict else prompts.ANSWER_SYSTEM
        user = f"【资料】\n{context}\n\n【问题】\n{state['question']}"
        answer = self._generate_answer(state, system, user)
        refs = [int(x) for x in _CITE_RE.findall(answer)]
        citations: list[dict] = []
        seen: set[int] = set()
        for n in refs:
            if 1 <= n <= len(context_chunks) and n not in seen:
                seen.add(n)
                c = context_chunks[n - 1]
                meta = c.meta
                citations.append(
                    {
                        "index": n,
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "title": meta.title if meta else "",
                        "section": c.section,
                        "snippet": c.text[:120],
                    }
                )
        return {"answer": answer, "citations": citations}

    def _generate_answer(self, state: RAGState, system: str, user: str) -> str:
        """流式模式下逐 token 通过 LangGraph custom stream 推给前端，再拼成完整回答。"""
        if not state.get("stream_tokens"):
            return self.llm.chat(system, user).strip()
        try:
            from langgraph.config import get_stream_writer

            writer = get_stream_writer()
        except Exception:
            return self.llm.chat(system, user).strip()

        parts: list[str] = []
        try:
            for delta in self.llm.chat_stream(system, user):
                parts.append(delta)
                writer({"type": "token", "delta": delta})
        except Exception:
            if parts:
                raise
            # 网关不支持 stream 时回退一次性生成
            return self.llm.chat(system, user).strip()
        return "".join(parts).strip()

    # ---------- 8. 依据校验 ----------
    def verify(self, state: RAGState) -> dict:
        if not self.settings.enable_verify:  # 消融：跳过依据校验（不做严格模式重答）
            return {"grounded": True, "confidence": 0.0}
        answer = state.get("answer", "")
        context_chunks = state.get("reranked") or []
        refs = [int(x) for x in _CITE_RE.findall(answer)]
        valid = sorted({n for n in refs if 1 <= n <= len(context_chunks)})
        invalid = [n for n in refs if n < 1 or n > len(context_chunks)]
        if not valid or invalid:
            # 没有引用 / 出现越界引用 → 直接判不通过（确定性检查，不花 LLM 调用）
            return {"grounded": False, "confidence": 0.0}
        # 只把被引用的分块送给校验模型（保留原始编号）：比送全部 top5 更省 token/延迟
        context = "\n\n".join(f"[{n}] {context_chunks[n - 1].text}" for n in valid)
        user = f"【资料（回答引用的分块）】\n{context}\n\n【回答】\n{answer}"
        data = self.llm.chat_json(prompts.VERIFY_SYSTEM, user)
        grounded = bool(data.get("grounded", False))
        if data.get("bad_citations"):
            grounded = False
        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return {"grounded": grounded, "confidence": confidence}

    # ---------- 9. 校验失败 → 严格模式重答 ----------
    def regenerate(self, state: RAGState) -> dict:
        return {"verify_retry": state.get("verify_retry", 0) + 1}

    # ---------- 10. 收尾 ----------
    def finalize(self, state: RAGState) -> dict:
        if state.get("grounded"):
            return {}
        answer = state.get("answer", "")
        try:
            confidence = float(state.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return {
            "answer": answer + "\n\n（提示：以上内容依据不足，请以官方发布的原文为准。）",
            "confidence": min(confidence, 0.3),
        }

    # ---------- 11. 拒答 ----------
    def refuse(self, state: RAGState) -> dict:
        return {"answer": REFUSE_TEXT, "citations": [], "grounded": False, "refused": True, "confidence": 0.0}
