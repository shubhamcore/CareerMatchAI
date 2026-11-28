"""Run independently annotated RAG cases and emit a human-reviewable artifact."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import EMBEDDING_REVISION, LLM_API_KEY, LLM_MODEL
from app.database import init_db, upsert_jobs
from app.embeddings import backend_name
from app.jobs import JOBS
from evaluate import evaluate_rag

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/rag_eval_cases.json")
    parser.add_argument("--output", type=Path, default=ROOT / "RAG_REVIEW_RESULTS.json")
    args = parser.parse_args()
    init_db()
    upsert_jobs(JOBS, {}, backend_name(), EMBEDDING_REVISION)
    dataset = json.loads(args.dataset.read_text())
    result = evaluate_rag(dataset)
    output = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset["dataset_version"],
        "annotation_status": "author-annotated; independent reviewer still required",
        "provider_enabled": bool(LLM_API_KEY),
        "provider_model": LLM_MODEL if LLM_API_KEY else None,
        "result": result,
        "limitations": "Only exact evidence-ID coverage and abstention are automatically reported. Semantic claim support and contradictory-source adjudication require independent human review; no lexical entailment score is reported.",
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "metrics": result["metrics"],
                "human_review": output["annotation_status"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
