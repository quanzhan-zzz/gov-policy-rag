"""离线入库脚本。

用法：
  python scripts/ingest.py --dry-run   # 只解析 + 分块，输出 data/processed/chunks.jsonl（不需要 API / DB）
  python scripts/ingest.py             # 全流程：分块 → embedding → 入库 pgvector → 构建 BM25
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_rag.config import get_settings
from policy_rag.ingest.chunker import chunk_document
from policy_rag.ingest.indexer import init_schema, save_chunks_jsonl, upsert_chunks
from policy_rag.ingest.loader import load_documents
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.bm25 import BM25Index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-chars", type=int, default=700)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args()

    settings = get_settings()
    raw_dir = Path(args.raw_dir) if args.raw_dir else settings.raw_dir
    docs = load_documents(raw_dir)
    if not docs:
        print(f"未在 {raw_dir} 找到文档，请放入 .pdf/.docx/.html/.txt 文件（可配 .meta.json 元数据）")
        return

    chunks = []
    for d in docs:
        chunks.extend(chunk_document(d, max_chars=args.max_chars, overlap=args.overlap))
    out_path = settings.processed_dir / "chunks.jsonl"
    save_chunks_jsonl(chunks, out_path)
    print(f"文档 {len(docs)} 篇 → 分块 {len(chunks)} 个 → {out_path}")
    if args.dry_run:
        return

    # BM25 不依赖模型，始终构建
    bm25 = BM25Index(chunks)
    bm25_path = settings.processed_dir / "bm25.pkl"
    bm25.save(bm25_path)
    print(f"BM25 索引已保存：{bm25_path}")

    llm = LLMClient(settings)
    if not llm.embedding_enabled:
        print("EMBEDDING_PROVIDER=none：跳过 pgvector，检索将只用 BM25（关键词）")
        return
    dim = llm.embedding_dim
    embeddings = llm.embed([c.text for c in chunks])
    init_schema(settings, dim)
    n = upsert_chunks(settings, chunks, embeddings)
    print(f"已写入 pgvector：{n} 个 chunk（dim={dim}）")


if __name__ == "__main__":
    main()
