# CareerMatch AI

[![CI](https://github.com/shubhamcore/CareerMatchAI/actions/workflows/ci.yml/badge.svg)](https://github.com/shubhamcore/CareerMatchAI/actions/workflows/ci.yml)

A candidate-aware job-discovery MVP combining real MiniLM embeddings, hybrid retrieval, transparent ranking, evidence-grounded answers and a conversational job-matching agent.

> **Demo data:** the bundled catalogue contains 15 synthetic listings. Company names and `example.com` URLs are illustrative placeholders, not live vacancies. Do not treat search output or offline benchmark results as claims about live jobs or production relevance.

## Try the demo

Open the dashboard and search for `Python backend internships involving AI agents`. Inspect the match breakdown, switch to reciprocal rank fusion, then try the assistant with `Show me Python internships` and a listing detail request such as `Tell me about job-001`. The local assistant uses deterministic tools when no provider key is configured.

See [local verification](docs/local-verification.md) for the latest checks and reproduction scope.

## Architecture

React sends search and assistant requests to FastAPI. Search combines MiniLM cosine similarity with keyword retrieval, then ranks eligible listings using skills, preferences and feedback. The assistant reads candidate-scoped conversation history, calls typed search and listing tools, and returns explanations with references to the evidence it retrieved. SQLite supports local demos. PostgreSQL uses Alembic migrations with pgvector and full-text indexes.

| Component | Implementation |
| --- | --- |
| Search, filters and ranking | [`backend/app/search.py`](backend/app/search.py), [`backend/app/database.py`](backend/app/database.py) |
| Assistant, tool contracts and evidence | [`backend/app/agent.py`](backend/app/agent.py), [`backend/app/rag.py`](backend/app/rag.py) |
| Schema and refresh | [`backend/app/models.py`](backend/app/models.py), [`backend/ingest_jobs.py`](backend/ingest_jobs.py) |
| Regression tests | [`backend/tests`](backend/tests) |

The local demo uses 15 synthetic listings. The eight-case RAG check measures citation IDs and abstention. It does not measure whether every generated claim follows from its citations. The PostgreSQL integration and live LLM provider require separate verification.

## Refresh the catalogue

The catalogue importer accepts CSV and JSON snapshots. It reuses embeddings for unchanged listings and commits updates and optional deactivation in one database transaction. Failed imports preserve the previous snapshot. Use a distinct source name for each feed and stable listing IDs. Use `--deactivate-missing` only with a complete, nonempty snapshot of that source.

```bash
cd backend
python ingest_jobs.py data/sample_feed.json --source-name sample-feed --deactivate-missing
```

## Run it

### Docker Compose

Requires Docker Engine/Desktop with Compose. Compose is configured but has **not** been started in this review environment.

```bash
cp .env.example .env
# Set POSTGRES_PASSWORD and AUTH_SECRET. LLM_API_KEY is optional.
docker compose up --build
```

Intended endpoints are `http://localhost:5173` (frontend), `http://localhost:8000` (API) and PostgreSQL/pgvector. Container startup and PostgreSQL runtime still require an actual smoke test.

### Local SQLite demo

Use Python 3.11+ and Node.js 22+. Real `sentence-transformers/all-MiniLM-L6-v2` inference is required by default; missing model inference fails rather than silently substituting fake semantic embeddings. `EMBEDDING_BACKEND=hash-fallback` is a clearly labelled, non-semantic, test-only option.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
DATABASE_URL=sqlite:///./careermatch.db uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev -- --host 0.0.0.0
```

SQLite is a local/demo path that stores vectors as JSON and computes similarity in Python. PostgreSQL is the intended indexed path: pgvector cosine retrieval and PostgreSQL full-text search. Apply production schema changes with Alembic, not `create_all`.

## Implemented

- **Embeddings:** Sentence Transformers MiniLM, pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384-D normalized vectors, batching, warmup and caching. Real inference was verified in this workspace.
- **Retrieval:** dense and keyword retrieval, weighted and RRF fusion, personalized ranking components, hard location/work-mode/employment filters and bounded candidate pools. Public pages remain capped at 50 results. The API reranks the complete bounded candidate pool before slicing pages; pool size and `has_more` refer to that actual pool.
- **Optional reranker:** Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, pinned revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. It is **disabled by default**. When enabled, only the leading `MAX_RERANK_CANDIDATES` items (default 100) are sent to the Cross-Encoder; the rest preserve first-stage order. First-stage hybrid scores remain separate from raw Cross-Encoder outputs. API responses expose candidate limit, actual reranked count, final rank and reranker provenance. Non-finite or malformed predictions fail safely back to first-stage order.
- **RAG:** evidence carries source IDs and source URLs. Citation IDs are checked against retrieved evidence; the validator also rejects supported-looking claims that conflict with certain structured location/salary facts. Deterministic fallback and abstention work without a provider key. These lexical/field checks are safeguards, not semantic entailment proof.
- **Assistant tools:** typed bounded tools include search, filters, job details, `explain_job` (validated RAG), saves, preference updates and comparison. OpenAI-compatible tool-call parsing, malformed responses, retries, argument validation, iteration limits and fallback are unit-tested with mocked responses. A live provider has not been tested.
- **Candidate controls:** candidate-scoped profiles, saves, feedback and conversations; resume extraction is size-limited and retention is opt-in. These behaviors have tests, but this is not an independent privacy/security audit.
- **UI and operations:** responsive dashboard, filters, account/demo flow, conversations, ranking breakdown, feedback and evaluation-history view. Job provenance is retained; all bundled catalogue entries are synthetic. No live job feed is configured.

## API

FastAPI docs are at `/docs` while the API is running. Routes use `/api`, including:

- `GET /health`, `GET /jobs`, `GET /jobs/{job_id}`, `POST /search`
- `POST /auth/register`, `/auth/login`, `/auth/demo`; `GET /auth/me`
- `GET|PUT /me/profile`; resume endpoints under `/me/resume`
- Candidate-scoped saved jobs, feedback and assistant conversation/history routes
- `POST /explain`, `POST /assistant`
- `GET /evaluations/runs` and `GET /evaluations/latest.json`

Replace development secrets before any shared deployment. Avoid logging resumes, passwords, provider keys or raw tool arguments.

## Tests and verification

The focused suite is run with:

```bash
cd backend
python -m unittest discover -s tests -v
```

Frontend checks:

```bash
cd frontend
npm ci
npm run lint
npm run format:check
npm run build
```

[GitHub Actions](https://github.com/shubhamcore/CareerMatchAI/actions/workflows/ci.yml) checks Python formatting and tests, the frontend production build, and migrations and vector search on PostgreSQL 16 with pgvector.

### PostgreSQL integration test

`tests/test_postgres_integration.py` resets the `public` schema of a dedicated database whose name must contain `test`, runs Alembic from empty, checks the HNSW cosine, GIN full-text and model metadata indexes (including exactly one model index), inserts real `vector(384)` values and verifies cosine-distance ordering. Run only against a disposable test database:

```bash
cd backend
POSTGRES_TEST_URL='postgresql+psycopg://user:pass@localhost:5432/careermatch_test' \
  python -m unittest discover -s tests -p 'test_postgres_integration.py' -v
```

Use the GitHub Actions integration job for the PostgreSQL result. The local verification report covers the SQLite path.

## Offline retrieval comparison

Run `python backend/evaluate_retrieval_smoke.py` from the repository root with the default, pinned MiniLM model and the backend dependencies installed. It builds a temporary SQLite index and applies identical queries to keyword search, weighted hybrid ranking and reciprocal rank fusion.

| Ranking | nDCG@10 | MRR@10 | Recall@5 |
| --- | ---: | ---: | ---: |
| Keyword | 0.6684 | 0.6917 | 0.8125 |
| Weighted hybrid | 0.8527 | 0.9062 | 0.8958 |
| Reciprocal rank fusion | 0.7833 | 0.8438 | 0.9375 |

The [eight synthetic queries and their relevance labels](backend/data/retrieval_smoke_qrels.json) cover all 15 fixture listings. Grades were assigned by a coding assistant before running the comparison and have not been independently reviewed. The [per-query results](docs/retrieval-smoke-results.json) show the retrieved rankings. These results apply to this fixture set. They do not estimate relevance on live job traffic or validate the separate pooled benchmark.

## Pooled retrieval evaluation status

The old `EVALUATION_RESULTS.json` numbers used an incomplete relevance set as if it were closed-world. That report has been invalidated and must not be cited as current performance.

The corrected data marks unjudged query/job pairs as unknown. `python build_judgment_pool.py` collects top-10 candidates from keyword, dense, weighted, RRF and Cross-Encoder retrieval on the pinned model, including system ranks, source provenance and a full job snapshot (location, work mode, employment type, experience, skills and description). The current pool contains **187 pairs** across 15 queries and is explicitly marked pending human grades. It is not a metric report.

Use the CSV workflow so reviewers can judge each query against the actual job context rather than only the title:

```bash
cd backend
python export_judgment_template.py
# Review data/retrieval_judgment_template.csv; assign grade 0..3,
# reviewer_id and a concise review_rationale for every pair.
python import_judgment_template.py
```

The rubric is embedded in `data/retrieval_judgment_pool.json`. Grade 0 = not relevant, 1 = weakly relevant, 2 = relevant, and 3 = highly relevant. Where possible, have a second reviewer independently grade the pool and reconcile disagreements before importing the agreed final grades. The CSV importer records one final grade and reviewer/rationale per pair; it cannot verify annotator independence or calculate inter-rater agreement. The importer leaves the pool pending until every pair has a valid grade, reviewer ID and rationale. The evaluation script checks the v2 pool schema and job snapshots before running. Do not grade based only on company names, and do not treat unpooled pairs as negatives.

After assigning every pooled pair a grade `0..3`, reviewer ID and rationale, and importing the completed CSV so `annotation_status` becomes `complete`, run:

```bash
cd backend
RERANKER_ENABLED=1 python evaluate.py
```

The evaluator refuses to emit retrieval metrics until every pooled pair is annotated and every evaluated system's top 10 is in that pool. Unpooled jobs remain unknown, not negative. No current retrieval metrics are reported because the pool has not yet received human relevance grades. The Cross-Encoder should remain disabled in the app until a valid comparison supports enabling it.

## Independent RAG evaluation status

`data/rag_eval_cases.json` has hand-annotated expected evidence IDs plus abstention cases for unsupported salary, instruction-like/misleading source text and contradictory location fields. `python evaluate_rag.py` writes a review artifact with exact citation-ID coverage and abstention outcomes; it deliberately does **not** compute entailment/support using the same lexical function as the runtime validator. Semantic claim support remains a human-review task. Provider responses are exercised in automated tests via mocks, not by calling a live model provider.

## Exact review outcomes (2026-11-27)

- MiniLM inference: **verified**, pinned revision above; 384 dimensions and vector norm `1.0000000`. The retrieval-pool collector completed against the pinned model and Cross-Encoder revisions, producing 187 pooled pairs; grades remain pending.
- Backend suite: **20 tests run, 19 passed, 1 PostgreSQL integration test skipped** because `POSTGRES_TEST_URL` was not provided. `compileall`, `ruff check` and `ruff format --check` passed.
- Pagination: API tests add 105 jobs to the 15 fixture jobs and verify offsets `0`, `50` and `100`, 120 distinct results, pool size and `has_more`; public `limit=51` is rejected.
- RAG review run: 8 hand-annotated cases; citation-reference validity 1.0, expected evidence-ID coverage 0.6154, and abstention accuracy 1.0. These structural checks are not semantic claim-support scores; an independent human review remains required.
- Mocked RAG/agent provider paths exercise citations, unsupported claims, misleading/contradictory sources, malformed messages, retries, invalid tool arguments, iteration caps and fallback. No live provider call was made.
- SQLite migration from an empty file: **passed** at `a91225d5f16a (head)`; `job_embeddings_model_idx` count verified as exactly one. PostgreSQL empty-database migration, HNSW/GIN index creation and actual pgvector insertion/retrieval are blocked locally.
- Frontend: `npm ci`, ESLint, Prettier check and Vite build all **passed** with exact direct dependency versions.
- At the time of this review, Docker Compose, browser-driven end-to-end testing and live ingestion remained unverified.
- Cross-Encoder work is bounded by `MAX_RERANK_CANDIDATES` (default 100); set a smaller value for CPU-only deployments and benchmark the latency/quality trade-off before increasing it.

## Latest maintenance pass (2026-11-28)

- Added a configurable Cross-Encoder budget, explicit API metadata for the reranked count, and safe fallback for non-finite or malformed model predictions. The candidate tail remains in first-stage order.
- Added tests for the API-level reranker budget, top-N work bound, tail-order preservation and invalid-score fallback.
- Expanded the human-judgment pool with full job-context snapshots and an embedded relevance rubric. Added CSV export/import tooling with validation for stale query/job labels, duplicate graded pairs, grade range, reviewer ID and rationale.
- Local verification: Python compilation passed. The SQLite-focused suite completed **29 passing tests** when run with a temporary, external test-only pgvector type shim; the PostgreSQL integration test was skipped. The empty-file SQLite Alembic migration also reached `a91225d5f16a (head)` using that shim. The shim validates the SQLite path only and is not part of the repository; it does not prove PostgreSQL/pgvector behavior.
- `pgvector` and `ruff` could not be installed in this runtime because package-registry DNS/network access was unavailable. `npm ci` also timed out during dependency retrieval, so frontend lint/build were not re-run in this pass. Docker, PostgreSQL, live provider calls and browser-driven end-to-end tests remain unverified.

## Evidence-bounded resume bullets

- Extended a FastAPI job-discovery MVP with bounded multi-page retrieval, weighted/RRF fusion and separated first-stage/Cross-Encoder ranking provenance.
- Added mocked-provider tests for typed OpenAI-compatible tool calls and citation-validated RAG, plus a pooled human-judgment evaluation workflow that refuses incomplete qrels.
- Added a PostgreSQL/pgvector integration test and CI service configuration; state that PostgreSQL behavior is verified only after the workflow passes.
