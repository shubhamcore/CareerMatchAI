# Local verification

Release review on 28 November 2026.

## Changes

- Catalogue refresh validates the source snapshot, reuses embeddings whose content hashes match, and commits listing updates plus optional deactivation together. A failed write rolls back the whole refresh.
- The readiness endpoint reports unavailable when initial indexing fails. Search ranking computes the requested skill set once per query instead of once per listing.
- Search controls submit a filtered search directly. The assistant has a separate action, and the frontend discards superseded results.

## Checks

| Check | Result |
| --- | --- |
| Backend suite | 31 passed on SQLite with the declared test requirements. The pgvector integration test was skipped. |
| SQLite migration | A new database reached Alembic revision `a91225d5f16a`. |
| Frontend | Dependency installation, ESLint, Prettier and Vite production build passed. |
| RAG review | Eight author-annotated cases. Citation reference validity 1.0, evidence ID coverage 0.6154, abstention accuracy 1.0. See `rag-review-local.json`. |

The catalogue uses synthetic data. The RAG checks cover citation references and abstention in the deterministic path. The pooled retrieval judgments are pending, so the release does not report retrieval quality metrics. Docker Compose, PostgreSQL/pgvector runtime and live LLM provider calls remain unverified.
