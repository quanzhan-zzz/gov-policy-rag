import json
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from policy_rag.config import Settings
from policy_rag.models import Chunk, DocMeta

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    doc_number TEXT NOT NULL DEFAULT '',
    region TEXT NOT NULL DEFAULT '',
    level TEXT NOT NULL DEFAULT '',
    publish_date TEXT NOT NULL DEFAULT '',
    effective_date TEXT NOT NULL DEFAULT '',
    expiry_date TEXT NOT NULL DEFAULT '',
    section TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    meta JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_region ON chunks (region);
"""


def _vec_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


def init_schema(settings: Settings, dim: int | None = None) -> None:
    dim = dim or settings.embedding_dim
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(DDL.format(dim=dim))


def upsert_chunks(settings: Settings, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
    sql = """
    INSERT INTO chunks (chunk_id, doc_id, title, doc_number, region, level,
                        publish_date, effective_date, expiry_date, section, text, meta, embedding)
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::vector)
    ON CONFLICT (chunk_id) DO UPDATE SET
        title = EXCLUDED.title,
        doc_number = EXCLUDED.doc_number,
        region = EXCLUDED.region,
        level = EXCLUDED.level,
        publish_date = EXCLUDED.publish_date,
        effective_date = EXCLUDED.effective_date,
        expiry_date = EXCLUDED.expiry_date,
        section = EXCLUDED.section,
        text = EXCLUDED.text,
        meta = EXCLUDED.meta,
        embedding = EXCLUDED.embedding
    """
    rows = []
    for c, e in zip(chunks, embeddings):
        m = c.meta
        rows.append(
            (
                c.chunk_id,
                c.doc_id,
                m.title if m else "",
                m.doc_number if m else "",
                m.region if m else "",
                m.level if m else "",
                m.publish_date if m else "",
                m.effective_date if m else "",
                m.expiry_date if m else "",
                c.section,
                c.text,
                json.dumps(m.model_dump() if m else {}, ensure_ascii=False),
                _vec_literal(e),
            )
        )
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def save_chunks_jsonl(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")


def load_chunks_jsonl(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(Chunk.model_validate_json(line))
    return chunks


def load_all_chunks(settings: Settings) -> list[Chunk]:
    """从 pgvector 读取全部 chunk（用于重建 BM25 索引）。表不存在时抛异常，由调用方兜底。"""
    sql = "SELECT chunk_id, doc_id, section, text, meta FROM chunks ORDER BY doc_id, chunk_id"
    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        rows = conn.execute(sql).fetchall()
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
            )
        )
    return out


def delete_doc_chunks(settings: Settings, doc_id: str) -> int:
    """删除某篇文档的全部 chunk；表不存在时返回 0。"""
    try:
        with psycopg.connect(settings.database_url) as conn:
            cur = conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
            conn.commit()
            return int(cur.rowcount or 0)
    except psycopg.errors.UndefinedTable:
        return 0


def list_documents(settings: Settings) -> list[dict]:
    """按 doc_id 聚合出已入库文档列表；表不存在时返回空列表。"""
    sql = """
        SELECT doc_id,
               MAX(title) AS title,
               MAX(doc_number) AS doc_number,
               MAX(region) AS region,
               MAX(level) AS level,
               MAX(effective_date) AS effective_date,
               MAX(expiry_date) AS expiry_date,
               COUNT(*)::int AS chunks
        FROM chunks
        GROUP BY doc_id
        ORDER BY doc_id
    """
    try:
        with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
            rows = conn.execute(sql).fetchall()
    except psycopg.errors.UndefinedTable:
        return []
    return [dict(r) for r in rows]


def get_document(settings: Settings, doc_id: str) -> dict | None:
    """文档详情 + 按顺序返回全部分块（用于前端预览/分块查看）。"""
    sql = """
        SELECT chunk_id, section, text, title, doc_number, region, effective_date, expiry_date
        FROM chunks
        WHERE doc_id = %s
        ORDER BY chunk_id
    """
    try:
        with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
            rows = conn.execute(sql, (doc_id,)).fetchall()
    except psycopg.errors.UndefinedTable:
        return None
    if not rows:
        return None
    first = rows[0]
    return {
        "doc_id": doc_id,
        "title": first["title"] or doc_id,
        "doc_number": first["doc_number"] or "",
        "region": first["region"] or "",
        "effective_date": first["effective_date"] or "",
        "expiry_date": first["expiry_date"] or "",
        "chunks": [
            {
                "chunk_id": r["chunk_id"],
                "section": r["section"] or "",
                "text": r["text"],
                "chars": len(r["text"] or ""),
            }
            for r in rows
        ],
    }
