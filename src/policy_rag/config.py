from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM（OpenAI 兼容）
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    # 推理模型可传 none 关闭思考（如 hy4flash-free / DeepSeek-R1 类模型）；普通模型留空
    llm_reasoning_effort: str = "none"

    # Embedding：local（本地 sentence-transformers）| openai（OpenAI 兼容 API）| none（纯 BM25）
    embedding_provider: str = "local"
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5"
    local_embedding_device: str = "cpu"
    # 模型下载源：modelscope（国内快）| huggingface
    local_embedding_source: str = "modelscope"
    # bge-zh-v1.5 检索查询前缀（官方建议：仅查询加，文档不加；换 bge-m3 可留空）
    local_embedding_query_prefix: str = "为这个句子生成表示以用于检索相关文章："

    # 仅 EMBEDDING_PROVIDER=openai 时使用
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 10

    # Rerank：local（本地 CrossEncoder，默认）| api（HTTP，DashScope text-rerank 协议）| none（不重排，按 RRF 融合分数）
    rerank_provider: str = "local"
    rerank_local_model: str = "BAAI/bge-reranker-base"
    rerank_local_device: str = "auto"          # auto | cpu | mps
    rerank_max_length: int = 512
    rerank_batch_size: int = 8

    # 仅 RERANK_PROVIDER=api 时使用
    rerank_api_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = "gte-rerank-v2"

    # ---- 消融开关（默认全开；评测/对比时用环境变量关掉） ----
    enable_bm25: bool = True       # False → 仅向量检索（不走 BM25 混合）
    enable_rewrite: bool = True    # False → 不改写，直接用原问题检索
    enable_verify: bool = True     # False → 跳过依据校验（不做严格模式重答）

    database_url: str = "postgresql://postgres:postgres@localhost:5432/policy_rag"

    # Redis：会话历史 + 上传任务状态（docker compose 里的 redis 服务）
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl_seconds: int = 7 * 24 * 3600      # 会话历史 TTL（秒）
    job_ttl_seconds: int = 24 * 3600            # 上传任务状态 TTL（秒）
    llm_cache_enabled: bool = True              # normalize / rewrite 的 LLM JSON 结果缓存到 Redis
    llm_cache_ttl_seconds: int = 24 * 3600

    vector_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_k: int = 5   # rerank 后送入生成的上下文条数（v2 分块 + 查询前缀后 K=5 即 Recall@5=100%）
    rrf_k: int = 60
    min_relevance: float = 0.35

    data_dir: Path = Path("data")

    # ---- Observability（可选 Langfuse；无 Key 时仍可写本地 JSONL trace） ----
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "local"
    langfuse_release: str = "gov-policy-rag@0.9.0"
    langfuse_sample_rate: float = 1.0
    trace_jsonl_enabled: bool = True
    trace_jsonl_path: Path = Path("data/traces/traces.jsonl")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"


@lru_cache
def get_settings() -> Settings:
    return Settings()
