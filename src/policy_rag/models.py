from pydantic import BaseModel, Field


class DocMeta(BaseModel):
    doc_id: str
    title: str = ""
    doc_number: str = ""
    issuer: str = ""
    region: str = ""
    level: str = ""
    publish_date: str = ""
    effective_date: str = ""
    expiry_date: str = ""
    url: str = ""
    source_file: str = ""


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    section: str = ""
    meta: DocMeta | None = None
    score: float = 0.0
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    title: str = ""
    section: str = ""
    snippet: str = ""


class EvalItem(BaseModel):
    id: str
    question: str
    category: str = "fact_single"
    difficulty: str = "medium"
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_answer: str = ""
    expected_behavior: str = "answer"  # answer | refuse | clarify
    key_points: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
