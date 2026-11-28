import os

ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./careermatch.db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
# Require real MiniLM inference by default; the hashing backend is test/demo-only and must be opted into.
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers").strip().lower()
EMBEDDING_DIM = 384
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "20"))
LLM_MAX_TOOL_ITERATIONS = int(os.getenv("LLM_MAX_TOOL_ITERATIONS", "4"))
AUTH_SECRET = os.getenv("AUTH_SECRET", "local-development-only-change-me")
CORS_ORIGINS = [
    x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if x.strip()
]
MAX_RESUME_BYTES = int(os.getenv("MAX_RESUME_BYTES", str(5 * 1024 * 1024)))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
MAX_SEARCH_CANDIDATES = max(1, int(os.getenv("MAX_SEARCH_CANDIDATES", "1000")))
# Cross-Encoder inference is substantially more expensive than first-stage retrieval.
# Only the leading candidates are reranked; the rest retain hybrid order.
MAX_RERANK_CANDIDATES = max(
    1, min(int(os.getenv("MAX_RERANK_CANDIDATES", "100")), MAX_SEARCH_CANDIDATES)
)
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
DB_POOL_TIMEOUT_SECONDS = float(os.getenv("DB_POOL_TIMEOUT_SECONDS", "10"))
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "0").lower() in ("1", "true", "yes")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_REVISION = os.getenv("RERANKER_REVISION", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
