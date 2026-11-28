"""Export the pooled retrieval candidates to a human-readable CSV for grading."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent
FIELDS = [
    "query_id",
    "query",
    "job_id",
    "title",
    "company",
    "location",
    "work_mode",
    "employment_type",
    "experience",
    "skills",
    "description",
    "source_name",
    "source_url",
    "synthetic",
    "system_ranks",
    "grade",
    "reviewer_id",
    "review_rationale",
]


def export_template(pool_path: Path, output_path: Path) -> int:
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    rows = []
    for query_row in pool.get("queries", []):
        for candidate in query_row.get("pooled_jobs", []):
            snapshot = candidate.get("job_snapshot", {})
            rows.append(
                {
                    "query_id": query_row["query_id"],
                    "query": query_row["query"],
                    "job_id": candidate["job_id"],
                    "title": candidate.get("title", ""),
                    "company": candidate.get("company", ""),
                    "location": snapshot.get("location", ""),
                    "work_mode": snapshot.get("work_mode", ""),
                    "employment_type": snapshot.get("employment_type", ""),
                    "experience": snapshot.get("experience", ""),
                    "skills": "; ".join(snapshot.get("skills", [])),
                    "description": snapshot.get("description", ""),
                    "source_name": candidate.get("source_name", ""),
                    "source_url": candidate.get("source_url", ""),
                    "synthetic": str(bool(candidate.get("synthetic", False))).lower(),
                    "system_ranks": json.dumps(candidate.get("system_ranks", {}), sort_keys=True),
                    "grade": "" if candidate.get("grade") is None else candidate["grade"],
                    "reviewer_id": candidate.get("reviewer_id") or "",
                    "review_rationale": candidate.get("review_rationale") or "",
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT / "data/retrieval_judgment_pool.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/retrieval_judgment_template.csv"
    )
    args = parser.parse_args()
    count = export_template(args.pool, args.output)
    print(json.dumps({"output": str(args.output), "rows": count}, indent=2))


if __name__ == "__main__":
    main()
