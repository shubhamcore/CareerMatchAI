"""Validated CSV/JSON ingestion. Run from backend: python ingest_jobs.py path.csv --source-name partner-x"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from app.config import EMBEDDING_REVISION
from app.database import (
    deactivate_missing_source_jobs,
    existing_job_hashes,
    get_job_text,
    init_db,
    session_scope,
    upsert_jobs,
)
from app.embeddings import backend_name, embed_many, warmup

log = logging.getLogger("careermatch.ingest")


class JobInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str | None = None
    title: str = Field(min_length=2, max_length=250)
    company: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=10, max_length=30000)
    skills: list[str] = Field(default_factory=list, max_length=100)
    experience: str = Field(default="Unspecified", max_length=120)
    location: str = Field(default="Unspecified", max_length=200)
    work_mode: str = Field(default="Unspecified", max_length=40)
    employment_type: str = Field(default="Unspecified", max_length=80)
    salary: str | None = Field(default=None, max_length=160)
    source_url: str = Field(min_length=8, max_length=2000)
    published_at: str | None = None
    expires_at: str | None = None
    last_updated_at: str | None = None

    @field_validator("skills", mode="before")
    @classmethod
    def normalize_skills(cls, value):
        if value is None or value == "":
            return []
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    value = parsed
                else:
                    value = value.split(";")
            except json.JSONDecodeError:
                value = value.replace(",", ";").split(";")
        if not isinstance(value, list) or any(not isinstance(skill, str) for skill in value):
            raise ValueError("Skills must be a list of strings or a delimited string")
        skills = list(dict.fromkeys(skill.strip() for skill in value if skill.strip()))
        if any(len(skill) > 100 for skill in skills):
            raise ValueError("Each skill must be at most 100 characters")
        return skills


def _date(value):
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat()


def load_records(path: Path):
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("JSON root must be an array of job objects")
    elif path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as fh:
            raw = list(csv.DictReader(fh))
    else:
        raise ValueError("Input must be CSV or JSON")
    parsed = []
    seen_ids = set()
    seen_urls = set()
    for n, item in enumerate(raw, 1):
        try:
            row = JobInput.model_validate(item).model_dump()
        except ValidationError as exc:
            raise ValueError(f"Record {n} failed validation: {exc.errors()[0]['msg']}") from exc
        url = row["source_url"].strip()
        if not url.lower().startswith(("https://", "http://")):
            raise ValueError(f"Record {n}: source_url must be http(s)")
        row["published_at"] = _date(row["published_at"])
        row["expires_at"] = _date(row["expires_at"])
        row["last_updated_at"] = _date(row["last_updated_at"])
        row["id"] = (row["id"] or "").strip() or "job-" + hashlib.sha256(url.encode()).hexdigest()[
            :20
        ]
        if len(row["id"]) > 128:
            raise ValueError(f"Record {n}: job ID exceeds 128 characters")
        if row["id"] in seen_ids or url in seen_urls:
            raise ValueError(f"Duplicate job ID or source URL at record {n}")
        seen_ids.add(row["id"])
        seen_urls.add(url)
        row["source_url"] = url
        parsed.append(row)
    return parsed


def ingest(
    path: Path, source_name: str, batch_size=64, deactivate_missing=False, allow_non_neural=False
):
    source_name = source_name.strip()
    if not source_name or len(source_name) > 120 or source_name == "synthetic-demo":
        raise ValueError("Use a distinct source name of 1 to 120 characters")
    if not 1 <= batch_size <= 512:
        raise ValueError("Batch size must be between 1 and 512")
    rows = load_records(path)
    if not rows and deactivate_missing:
        raise ValueError("An empty import cannot deactivate a source catalogue")
    init_db()
    status = warmup()
    if not status.get("ready"):
        raise RuntimeError("Embedding backend is unavailable")
    if status.get("backend") != "sentence-transformers" and not allow_non_neural:
        raise RuntimeError(
            "Ingestion requires real Sentence Transformers inference; use --allow-non-neural only for local/dev imports"
        )
    model = backend_name()
    vectors_by_id = {}
    # Finish inference before writing. A failed batch leaves the current catalogue intact.
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        valid = existing_job_hashes(batch, model, EMBEDDING_REVISION)
        pending = [row for row in batch if row["id"] not in valid]
        vectors = embed_many([get_job_text(row) for row in pending])
        vectors_by_id.update((row["id"], vec) for row, vec in zip(pending, vectors, strict=True))
    with session_scope() as session:
        for start in range(0, len(rows), batch_size):
            upsert_jobs(
                rows[start : start + batch_size],
                vectors_by_id,
                model,
                EMBEDDING_REVISION,
                source_name,
                session=session,
                enforce_source=True,
            )
        deactivated = (
            deactivate_missing_source_jobs(
                source_name, {row["id"] for row in rows}, session=session
            )
            if deactivate_missing
            else 0
        )
    return {
        "source_name": source_name,
        "records": len(rows),
        "embedded": len(vectors_by_id),
        "deactivated": deactivated,
        "embedding_backend": backend_name(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--deactivate-missing", action="store_true")
    parser.add_argument(
        "--allow-non-neural",
        action="store_true",
        help="Explicitly permits the dev feature hash fallback; never use for production retrieval evaluation",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        print(
            json.dumps(
                ingest(
                    args.path,
                    args.source_name,
                    max(1, min(args.batch_size, 512)),
                    args.deactivate_missing,
                    args.allow_non_neural,
                ),
                indent=2,
            )
        )
    except Exception as exc:
        parser.error(str(exc))
