"""Collect reproducible candidate pools for human qrels annotation; emits no metrics."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import (
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    MAX_SEARCH_CANDIDATES,
    DATABASE_URL,
    RERANKER_ENABLED,
    RERANKER_MODEL,
    RERANKER_REVISION,
)
from app.database import (
    existing_job_hashes,
    get_job_text,
    get_jobs,
    init_db,
    retrieve_keyword_candidates,
    retrieve_vector_candidates,
    upsert_jobs,
)
from app.embeddings import backend_name, embed, embed_many, warmup
from app.jobs import JOBS
from app.rerank import rerank, reranker_status, warmup as warmup_reranker
from app.search import _weight_config, search_jobs

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "data/retrieval_judgment_pool.json")
    args = parser.parse_args()
    if args.depth < 1 or args.depth > 50:
        raise SystemExit("--depth must be in the range 1..50")

    init_db()
    status = warmup()
    if status.get("backend") != "sentence-transformers":
        raise SystemExit(
            "Pool collection requires the configured real Sentence Transformers backend"
        )
    upsert_jobs(JOBS, {}, backend_name(), EMBEDDING_REVISION)
    pending = [
        job
        for job in JOBS
        if job["id"] not in existing_job_hashes(JOBS, backend_name(), EMBEDDING_REVISION)
    ]
    for offset in range(0, len(pending), 64):
        batch = pending[offset : offset + 64]
        vectors = embed_many([get_job_text(job) for job in batch])
        upsert_jobs(
            batch,
            {job["id"]: vec for job, vec in zip(batch, vectors)},
            backend_name(),
            EMBEDDING_REVISION,
        )
    fixture_ids = {job["id"] for job in JOBS}
    catalogue_ids = {job["id"] for job in get_jobs(limit=10000)}
    if catalogue_ids != fixture_ids:
        raise SystemExit(
            "Use an isolated evaluation database containing only the 15 bundled fixture jobs"
        )

    dataset = json.loads((ROOT / "data/evaluation_queries.json").read_text())
    queries = []
    reranker_warmup = warmup_reranker() if RERANKER_ENABLED else {"enabled": False}
    for row in dataset["queries"]:
        query = row["query"]
        keyword, _ = retrieve_keyword_candidates(query, {}, max(200, len(JOBS)))
        vector, _ = retrieve_vector_candidates(
            embed(query),
            {},
            backend_name(),
            EMBEDDING_REVISION,
            max(200, len(JOBS)),
        )
        weighted = search_jobs(query, limit=len(JOBS), strategy="weighted", pool_size=len(JOBS))
        rrf = search_jobs(query, limit=len(JOBS), strategy="rrf", pool_size=len(JOBS))
        ranked = {
            "keyword": [job[0]["id"] for job in keyword],
            "dense": [
                job[0]["id"] for job in sorted(vector, key=lambda row: (-row[1], row[0]["id"]))
            ],
            "weighted": [job["id"] for job in weighted["results"]],
            "rrf": [job["id"] for job in rrf["results"]],
        }
        if RERANKER_ENABLED:
            first_stage = search_jobs(
                query, limit=len(JOBS), strategy="weighted", pool_size=len(JOBS)
            )
            reranked = rerank(query, first_stage["results"], top_n=len(first_stage["results"]))
            ranked["cross_encoder"] = [job["id"] for job in reranked]
        pooled = set()
        for ids in ranked.values():
            pooled.update(job_id for job_id in ids[: args.depth] if job_id in fixture_ids)
        details = []
        for job_id in sorted(pooled):
            job = next(item for item in JOBS if item["id"] == job_id)
            details.append(
                {
                    "job_id": job_id,
                    "title": job["title"],
                    "company": job["company"],
                    "job_snapshot": {
                        "location": job.get("location", "Unspecified"),
                        "work_mode": job.get("work_mode", "Unspecified"),
                        "employment_type": job.get("employment_type", "Unspecified"),
                        "experience": job.get("experience", "Unspecified"),
                        "skills": job.get("skills", []),
                        "description": job.get("description", ""),
                    },
                    "source_name": job.get("source_name", "synthetic-demo"),
                    "source_url": job.get("source_url", job.get("url")),
                    "synthetic": True,
                    "system_ranks": {
                        name: ids.index(job_id) + 1 if job_id in ids else None
                        for name, ids in ranked.items()
                    },
                    "grade": None,
                    "review_rationale": None,
                    "reviewer_id": None,
                }
            )
        queries.append({"query_id": row["query_id"], "query": query, "pooled_jobs": details})

    output = {
        "pool_version": "synthetic-retrieval-pool-v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset["dataset_version"],
        "collection": {
            "job_count": len(JOBS),
            "query_count": len(queries),
            "depth_per_system": args.depth,
        },
        "embedding": {
            "backend": status["backend"],
            "model": EMBEDDING_MODEL,
            "revision": EMBEDDING_REVISION,
            "dimension": status["dimension"],
        },
        "reranker": {
            "enabled": RERANKER_ENABLED,
            "model": RERANKER_MODEL,
            "revision": RERANKER_REVISION,
            "status": reranker_status(),
            "warmup": reranker_warmup,
        },
        "search_configuration": {
            "weighted_fusion_weights": _weight_config(),
            "candidate_cap": MAX_SEARCH_CANDIDATES,
            "database_backend": DATABASE_URL.split(":", 1)[0],
            "pooling_depth": args.depth,
        },
        "annotation_status": "pending_human_judgments",
        "annotation_policy": {
            "unit": "one query-job pair",
            "grade_scale": {
                "0": "Not relevant: the job does not materially address the candidate query.",
                "1": "Weakly relevant: adjacent topic or partial overlap, but important intent/skill mismatch.",
                "2": "Relevant: meaningful match, with one or more notable fit gaps.",
                "3": "Highly relevant: strong match to the role intent and important stated skills/constraints.",
            },
            "review_guidance": [
                "Judge the query against the full job snapshot, not only the title or company.",
                "Respect explicit location, work-mode, experience and employment constraints.",
                "Do not infer unstated salary, employer quality, hiring status or requirements.",
                "Use a reviewer ID and concise rationale for every assigned grade.",
                "Where possible, obtain a second independent reviewer and adjudicate disagreements.",
                "Unpooled pairs are unknown; do not treat them as non-relevant.",
            ],
        },
        "instruction": (
            "Assign grades 0-3 and concise rationales to every pooled pair. "
            "Do not mark unpooled pairs as non-relevant. Set annotation_status=complete "
            "only after all pooled pairs are reviewed."
        ),
        "queries": queries,
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "pooled_pairs": sum(len(row["pooled_jobs"]) for row in queries),
                "annotation_status": output["annotation_status"],
                "embedding": output["embedding"],
                "reranker_enabled": RERANKER_ENABLED,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
