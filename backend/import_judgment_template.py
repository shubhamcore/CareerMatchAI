"""Validate human grades from CSV and merge them into the pooled JSON file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent


def import_template(pool_path: Path, csv_path: Path) -> dict:
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    lookup = {
        (query["query_id"], job["job_id"]): job
        for query in pool.get("queries", [])
        for job in query.get("pooled_jobs", [])
    }
    query_text = {query["query_id"]: query["query"] for query in pool.get("queries", [])}
    if not lookup:
        raise ValueError("Judgment pool contains no query/job pairs")
    imported = 0
    seen: set[tuple[str, str]] = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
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
            "grade",
            "reviewer_id",
            "review_rationale",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            grade_text = (row.get("grade") or "").strip()
            if not grade_text:
                continue
            key = ((row.get("query_id") or "").strip(), (row.get("job_id") or "").strip())
            if key not in lookup:
                raise ValueError(f"Unknown query/job pair in CSV: {key[0]} / {key[1]}")
            if key in seen:
                raise ValueError(f"Duplicate query/job pair in CSV: {key[0]} / {key[1]}")
            seen.add(key)
            if (row.get("query") or "").strip() != query_text[key[0]]:
                raise ValueError(f"Query text changed or is stale in CSV: {key[0]}")
            target = lookup[key]
            if (row.get("title") or "").strip() != target.get("title", ""):
                raise ValueError(f"Job title changed or is stale in CSV: {key[1]}")
            if (row.get("company") or "").strip() != target.get("company", ""):
                raise ValueError(f"Job company changed or is stale in CSV: {key[1]}")
            snapshot = target.get("job_snapshot", {})
            expected_context = {
                "location": snapshot.get("location", ""),
                "work_mode": snapshot.get("work_mode", ""),
                "employment_type": snapshot.get("employment_type", ""),
                "experience": snapshot.get("experience", ""),
                "skills": "; ".join(snapshot.get("skills", [])),
                "description": snapshot.get("description", ""),
            }
            for column, expected in expected_context.items():
                if (row.get(column) or "").strip() != expected:
                    raise ValueError(f"Job context changed or is stale in CSV: {key[1]} / {column}")
            grade = int(grade_text)
            if grade not in range(4):
                raise ValueError(f"Grade must be an integer from 0 to 3: {key[0]} / {key[1]}")
            reviewer_id = (row.get("reviewer_id") or "").strip()
            rationale = (row.get("review_rationale") or "").strip()
            if not reviewer_id or not rationale:
                raise ValueError(f"Reviewer ID and rationale are required: {key[0]} / {key[1]}")
            target["grade"] = grade
            target["reviewer_id"] = reviewer_id
            target["review_rationale"] = rationale
            imported += 1

    all_graded = all(
        isinstance(job.get("grade"), int)
        and job["grade"] in range(4)
        and bool(job.get("reviewer_id"))
        and bool(job.get("review_rationale"))
        for query in pool.get("queries", [])
        for job in query.get("pooled_jobs", [])
    )
    pool["annotation_status"] = "complete" if all_graded else "pending_human_judgments"
    pool_path.write_text(json.dumps(pool, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total = len(lookup)
    return {
        "imported_rows": imported,
        "graded_pairs": sum(1 for job in lookup.values() if job.get("grade") is not None),
        "total_pairs": total,
        "annotation_status": pool["annotation_status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT / "data/retrieval_judgment_pool.json")
    parser.add_argument("--input", type=Path, default=ROOT / "data/retrieval_judgment_template.csv")
    args = parser.parse_args()
    print(json.dumps(import_template(args.pool, args.input), indent=2))


if __name__ == "__main__":
    main()
