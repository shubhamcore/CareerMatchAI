"""Compare keyword and MiniLM hybrid ranking on the fully labeled fixture catalogue."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).parent


def main():
    fixture = json.loads((ROOT / "data/retrieval_smoke_qrels.json").read_text(encoding="utf-8"))
    with TemporaryDirectory() as folder:
        os.environ["DATABASE_URL"] = f"sqlite:///{Path(folder, 'smoke.db').as_posix()}"
        os.environ["EMBEDDING_BACKEND"] = "sentence-transformers"
        from app.config import EMBEDDING_REVISION
        from app.database import engine, get_job_text, init_db, upsert_jobs
        from app.embeddings import backend_name, embed_many, warmup
        from app.jobs import JOBS
        from app.search import search_jobs
        from evaluate import _keyword_rank, ranking_metrics

        ids = {job["id"] for job in JOBS}
        if ids != set(fixture["catalogue_ids"]):
            raise ValueError(
                "Catalogue IDs changed. Review the fixture judgments before rerunning."
            )
        status = warmup()
        if status["backend"] != "sentence-transformers" or not status["ready"]:
            raise RuntimeError("This comparison requires the real MiniLM backend")
        init_db()
        try:
            vectors = embed_many([get_job_text(job) for job in JOBS])
            upsert_jobs(
                JOBS,
                dict(zip((job["id"] for job in JOBS), vectors, strict=True)),
                backend_name(),
                EMBEDDING_REVISION,
            )
            rows = []
            for case in fixture["queries"]:
                if case["grades"].keys() - ids:
                    raise ValueError(f"Unknown judgment ID for {case['query']}")
                grades = {job_id: case["grades"].get(job_id, 0) for job_id in ids}
                query = case["query"]
                ranked = {"keyword": [job["id"] for job in _keyword_rank(query, JOBS)]}
                for strategy in ("weighted", "rrf"):
                    result = search_jobs(query, limit=len(JOBS), strategy=strategy)
                    ranked[strategy] = [job["id"] for job in result["results"]]
                rows.append(
                    {
                        "query": query,
                        "systems": {
                            name: {"top_10": ranking[:10], **ranking_metrics(ranking, grades)}
                            for name, ranking in ranked.items()
                        },
                    }
                )
        finally:
            engine.dispose()
    summary = {
        system: {
            metric: round(sum(row["systems"][system][metric] for row in rows) / len(rows), 4)
            for metric in ("nDCG@10", "MRR@10", "Recall@5")
        }
        for system in ("keyword", "weighted", "rrf")
    }
    report = {
        "model_revision": EMBEDDING_REVISION,
        "jobs": len(ids),
        "queries": len(rows),
        "judgment_policy": fixture["judgment_policy"],
        "metrics": summary,
        "cases": rows,
    }
    (ROOT.parent / "docs/retrieval-smoke-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
