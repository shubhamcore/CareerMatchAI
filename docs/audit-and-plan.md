# Repository audit and implementation plan

Audit completed against the repository as it existed at the start of this request. Existing paths reviewed: `backend/app/{config,database,embeddings,search,rag,rerank,main,jobs}.py`, backend tests/evaluation fixtures and report, Docker/requirements, README, and React/Vite source.

## Starting architecture

- A single FastAPI module owned startup, profile, upload, search, explanations, saved jobs, and a hand-written assistant router.
- `database.py` directly opened a new psycopg or SQLite connection per helper. Startup created tables through DDL; there were no versioned migrations, normalized skill/preference tables, pool management, or database readiness checks.
- Jobs held a JSON skills value and one inline vector. PostgreSQL used pgvector; SQLite serialized a vector and ran cosine comparisons in Python.
- Embeddings lazily imported Sentence Transformers but caught every exception and silently used signed feature hashing. Status/health did not distinguish the backend. Jobs were embedded one-by-one only when the entire table was empty; content changes and model changes could leave stale vectors. Candidate profiles had no vectors.
- Retrieval materialized all jobs, scored them in Python, then sliced. The PostgreSQL FTS query was separate from candidate generation; experience and explicit skill filters were absent. Ranking was a one-off weighted formula with weakly explained features. Optional cross-encoder reranked all retrieved rows and had no bounded candidate pool or graceful error path.
- RAG sent whole short descriptions, returned a separate evidence array, but had no passage selection, per-claim citations, schema validation, abstention threshold, or source-reference validation. LLM exceptions were converted to a response notice; arbitrary prose was otherwise trusted.
- Assistant routing used regexes, not provider tool calling. Candidate IDs came from request bodies and had no authentication/authorization, so preferences and saved-job data were not isolated. No message/conversation storage or deletion controls existed.
- Frontend was a dense single-file React component with hardcoded demo candidate identity, transient chat/explanation state, no real chat history, job detail route, pagination, evaluation dashboard, or authentication. CSS was one long minified line.
- Evaluation compared only feature-hashing vector and the current hybrid search on five positive-only, synthetic query rows. It had no negative judgments, keyword baseline, reranking, precision@k, latency, RAG checks, model metadata, or assertion that neural embeddings were active. The committed-looking metrics therefore could not substantiate neural retrieval claims.
- Tests covered six narrow SQLite behaviors, but did not exercise API authorization, model mode, stale embeddings, tool calling, pagination, provider failures, citation validation, or PostgreSQL. Docker Compose was not verifiable in this workspace (Docker CLI/daemon unavailable).
- Security issues: wildcard CORS, publicly exposed demo database credentials, no auth/rate limit/upload cap, `candidate_id` spoofing, resume text saved with the rest of profile, and unrestricted error detail in upload parsing. Synthetic jobs were clearly marked in the README, which is preserved.

## Implementation plan

1. Replace implicit embedding fallback with explicit backend modes, model/status metadata, batched normalized inference, hashes and warmup; force real model in neural evaluation.
2. Add versioned Alembic migration and normalized relational storage; move repository code behind a database layer, preserve SQLite demo support, and improve seeds/ingestion/upsert freshness.
3. Build candidate generation and filter/pagination paths; compare weighted fusion to RRF; add bounded cross-encoder reranking and transparent component scores.
4. Make RAG evidence structured and claim-linked, validate citations, enforce abstention, and keep a deterministic no-key path.
5. Implement typed LLM tool calling with iteration caps and deterministic fallback; add account-scoped auth, conversations, feedback, deletion, and preference memory.
6. Expand evaluation to four retrieval variants, ranking/latency measures, and RAG support/citation checks; prohibit neural metrics when the real model is absent.
7. Improve frontend states/views and CI/tests where practical; clearly mark portions blocked by unavailable infrastructure/provider credentials.

This plan prioritizes correctness and verified implementation. Real PostgreSQL/model-provider validation will be explicitly reported if infrastructure or credentials remain unavailable.
