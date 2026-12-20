import psycopg
from psycopg.rows import dict_row

from policy_rag.config import Settings
from policy_rag.models import Chunk, DocMeta
from policy_rag.retrieval.filters import sql_where


def _vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


class VectorStore:
    def __init__(self, settings: Settings):
        self.settings = settings

    def search(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> list[Chunk]:
        top_k = top_k or self.settings.vector_top_k
        where, params = sql_where(filters)
        sql = f"""
            SELECT chunk_id, doc_id, title, doc_number, region, level, publish_date,
                   effective_date, expiry_date, section, text, meta,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE {where}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        vec = _vec_literal(query_embedding)
        with psycopg.connect(self.settings.database_url, row_factory=dict_row) as conn:
            rows = conn.execute(sql, [vec, *params, vec, top_k]).fetchall()
        out: list[Chunk] = []
        for r in rows:
            meta = DocMeta.model_validate(r["meta"]) if r.get("meta") else None
            out.append(
                Chunk(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    section=r["section"] or "",
                    text=r["text"],
                    meta=meta,
                    score=float(r["score"] or 0.0),
                )
            )
        return out
