from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from export_judgment_template import export_template
from import_judgment_template import import_template


class JudgmentTemplateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pool_path = self.root / "pool.json"
        self.csv_path = self.root / "grades.csv"
        pool = {
            "pool_version": "test-v1",
            "annotation_status": "pending_human_judgments",
            "queries": [
                {
                    "query_id": "q1",
                    "query": "Python backend internship",
                    "pooled_jobs": [
                        {
                            "job_id": "j1",
                            "title": "Backend Intern",
                            "company": "Example",
                            "job_snapshot": {
                                "location": "Remote",
                                "work_mode": "Remote",
                                "employment_type": "Internship",
                                "experience": "Fresher",
                                "skills": ["Python", "FastAPI"],
                                "description": "Build Python APIs.",
                            },
                            "source_name": "synthetic-demo",
                            "source_url": "https://example.invalid/job",
                            "synthetic": True,
                            "system_ranks": {"dense": 1},
                            "grade": None,
                            "reviewer_id": None,
                            "review_rationale": None,
                        },
                        {
                            "job_id": "j2",
                            "title": "Data Analyst",
                            "company": "Example",
                            "job_snapshot": {
                                "location": "Pune",
                                "work_mode": "On-site",
                                "employment_type": "Full-time",
                                "experience": "2+ years",
                                "skills": ["SQL"],
                                "description": "Analyze business reports.",
                            },
                            "source_name": "synthetic-demo",
                            "source_url": "https://example.invalid/job2",
                            "synthetic": True,
                            "system_ranks": {"dense": 2},
                            "grade": None,
                            "reviewer_id": None,
                            "review_rationale": None,
                        },
                    ],
                }
            ],
        }
        self.pool_path.write_text(json.dumps(pool), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_contains_job_context_needed_for_relevance_grading(self):
        rows = export_template(self.pool_path, self.csv_path)
        self.assertEqual(rows, 2)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            exported = list(csv.DictReader(handle))
        self.assertEqual(exported[0]["skills"], "Python; FastAPI")
        self.assertEqual(exported[0]["description"], "Build Python APIs.")
        self.assertEqual(exported[0]["query"], "Python backend internship")

    def test_import_keeps_pool_pending_until_every_pair_is_graded(self):
        export_template(self.pool_path, self.csv_path)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[0].update(
            grade="3", reviewer_id="reviewer-a", review_rationale="Strong Python API match."
        )
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        result = import_template(self.pool_path, self.csv_path)
        self.assertEqual(result["annotation_status"], "pending_human_judgments")
        self.assertEqual(result["graded_pairs"], 1)

    def test_import_marks_complete_only_after_all_pairs_have_valid_reviewer_notes(self):
        export_template(self.pool_path, self.csv_path)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row.update(
                grade="2", reviewer_id="reviewer-a", review_rationale="Relevant skills and role."
            )
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        result = import_template(self.pool_path, self.csv_path)
        self.assertEqual(result["annotation_status"], "complete")
        saved = json.loads(self.pool_path.read_text(encoding="utf-8"))
        self.assertTrue(
            all(pair["grade"] == 2 for q in saved["queries"] for pair in q["pooled_jobs"])
        )

    def test_import_rejects_invalid_grade_or_unknown_pair(self):
        export_template(self.pool_path, self.csv_path)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[0].update(grade="4", reviewer_id="reviewer-a", review_rationale="Invalid grade.")
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ValueError):
            import_template(self.pool_path, self.csv_path)

    def test_import_rejects_edited_job_context(self):
        export_template(self.pool_path, self.csv_path)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[0].update(grade="2", reviewer_id="reviewer-a", review_rationale="Relevant.")
        rows[0]["description"] = "Changed description"
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Job context changed"):
            import_template(self.pool_path, self.csv_path)

    def test_import_rejects_stale_query_text(self):
        export_template(self.pool_path, self.csv_path)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[0].update(grade="2", reviewer_id="reviewer-a", review_rationale="Relevant.")
        rows[0]["query"] = "stale query text"
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Query text changed"):
            import_template(self.pool_path, self.csv_path)

    def test_import_rejects_duplicate_graded_pairs(self):
        export_template(self.pool_path, self.csv_path)
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        duplicate = dict(rows[0])
        for row in (rows[0], duplicate):
            row.update(grade="2", reviewer_id="reviewer-a", review_rationale="Relevant.")
        rows.append(duplicate)
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Duplicate query/job pair"):
            import_template(self.pool_path, self.csv_path)


if __name__ == "__main__":
    unittest.main()
