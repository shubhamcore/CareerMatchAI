"""SQLAlchemy engine and repository operations; vector search runs in pgvector on PostgreSQL."""

from __future__ import annotations
import hashlib
import json
import logging
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from sqlalchemy import create_engine, select, func, text, delete, and_, or_, event
from sqlalchemy.orm import joinedload, selectinload, sessionmaker
from .config import DATABASE_URL, EMBEDDING_DIM, DB_POOL_SIZE, DB_POOL_TIMEOUT_SECONDS
from .models import (
    Base,
    Candidate,
    CandidateEmbedding,
    CandidatePreference,
    CandidateSkill,
    Conversation,
    EvaluationRun,
    Job,
    JobEmbedding,
    JobSkill,
    Message,
    SavedJob,
    SearchFeedback,
)

log = logging.getLogger(__name__)
engine_kwargs = {"pool_pre_ping": True, "pool_timeout": DB_POOL_TIMEOUT_SECONDS}
if DATABASE_URL.startswith("sqlite"):
    engine_kwargs.update(connect_args={"check_same_thread": False})
else:
    engine_kwargs.update(pool_size=DB_POOL_SIZE, max_overflow=DB_POOL_SIZE)
engine = create_engine(DATABASE_URL, **engine_kwargs)
if DATABASE_URL.startswith("sqlite"):

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, _):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
IS_PG = engine.dialect.name == "postgresql"


@contextmanager
def session_scope():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db():
    """SQLite is a self-contained dev/test mode. PostgreSQL is migration-managed."""
    if not IS_PG:
        Base.metadata.create_all(engine)
    else:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))


def get_job_text(job: dict) -> str:
    skills = job.get("skills") or []
    return "\n".join(
        filter(
            None,
            [
                job.get("title", ""),
                job.get("company", ""),
                "Skills: " + ", ".join(skills),
                job.get("experience", ""),
                job.get("location", ""),
                job.get("work_mode", ""),
                job.get("employment_type", ""),
                job.get("description", ""),
            ],
        )
    )


def _hash(text_value: str) -> str:
    return hashlib.sha256(text_value.encode("utf-8")).hexdigest()


def _job_dict(job: Job) -> dict:
    return {
        "id": job.id,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "work_mode": job.work_mode,
        "employment_type": job.employment_type,
        "experience": job.experience,
        "skills": sorted(s.skill for s in job.skills),
        "description": job.description,
        "url": job.source_url,
        "source_url": job.source_url,
        "source_name": job.source_name,
        "salary": job.salary,
        "published_at": job.published_at.isoformat() if job.published_at else None,
        "last_updated_at": job.last_updated_at.isoformat() if job.last_updated_at else None,
    }


def _load_jobs(session, ids=None, offset=0, limit=None):
    now = datetime.now(timezone.utc)
    stmt = (
        select(Job)
        .options(joinedload(Job.skills))
        .where(
            Job.is_active.is_(True),
            or_(Job.expires_at.is_(None), Job.expires_at > now),
            or_(Job.published_at.is_(None), Job.published_at <= now),
        )
        .order_by(Job.id)
    )
    if ids is not None:
        stmt = stmt.where(Job.id.in_(ids))
    if limit is not None:
        stmt = stmt.offset(offset).limit(limit)
    return session.execute(stmt).unique().scalars().all()


def get_jobs(limit=1000, offset=0):
    with session_scope() as session:
        return [_job_dict(j) for j in _load_jobs(session, offset=offset, limit=limit)]


def get_job(job_id: str):
    with session_scope() as session:
        job = (
            session.execute(
                select(Job)
                .options(joinedload(Job.skills))
                .where(Job.id == job_id)
                .where(
                    Job.is_active.is_(True),
                    or_(Job.expires_at.is_(None), Job.expires_at > datetime.now(timezone.utc)),
                    or_(Job.published_at.is_(None), Job.published_at <= datetime.now(timezone.utc)),
                )
            )
            .unique()
            .scalar_one_or_none()
        )
        return _job_dict(job) if job else None


def existing_job_hashes(jobs: list[dict], model_name: str, model_revision: str) -> set[str]:
    hashes = {j["id"]: _hash(get_job_text(j)) for j in jobs}
    if not hashes:
        return set()
    with session_scope() as session:
        rows = session.execute(
            select(Job.id, Job.content_hash, JobEmbedding.content_hash)
            .outerjoin(
                JobEmbedding,
                and_(
                    JobEmbedding.job_id == Job.id,
                    JobEmbedding.model_name == model_name,
                    JobEmbedding.model_revision == model_revision,
                ),
            )
            .where(Job.id.in_(hashes))
        ).all()
        return {
            job_id
            for job_id, current_hash, vector_hash in rows
            if hashes[job_id] == current_hash == vector_hash
        }


def upsert_jobs(
    jobs: list[dict],
    vectors_by_id: dict[str, list[float]],
    model_name: str,
    model_revision: str,
    source_name="synthetic-demo",
    *,
    session=None,
    enforce_source=False,
):
    """Idempotent bulk upsert; preserves embeddings when source content is unchanged."""
    ids = [item["id"] for item in jobs]
    with session_scope() if session is None else nullcontext(session) as session:
        existing = (
            session.execute(select(Job).options(selectinload(Job.skills)).where(Job.id.in_(ids)))
            .unique()
            .scalars()
            .all()
            if ids
            else []
        )
        jobs_by_id = {j.id: j for j in existing}
        embeddings = (
            session.execute(
                select(JobEmbedding).where(
                    JobEmbedding.job_id.in_(ids),
                    JobEmbedding.model_name == model_name,
                    JobEmbedding.model_revision == model_revision,
                )
            )
            .scalars()
            .all()
            if ids
            else []
        )
        embeddings_by_id = {e.job_id: e for e in embeddings}
        for item in jobs:
            doc_hash = _hash(get_job_text(item))
            job = jobs_by_id.get(item["id"])
            is_new = job is None
            if enforce_source and not is_new and job.source_name != source_name:
                raise ValueError(f"Job ID {item['id']} already belongs to a different source")
            if is_new:
                job = Job(id=item["id"], title=item["title"], company=item["company"])
                session.add(job)
            changed = is_new or job.content_hash != doc_hash
            incoming_skills = list(
                dict.fromkeys(str(s).strip() for s in item.get("skills", []) if str(s).strip())
            )
            old_skills = {s.skill for s in job.skills} if not is_new else set()

            def parse_date(value):
                if not value:
                    return None
                return (
                    datetime.fromisoformat(value.replace("Z", "+00:00"))
                    if isinstance(value, str)
                    else value
                )

            metadata = {
                "title": item["title"],
                "company": item["company"],
                "location": item.get("location", ""),
                "work_mode": item.get("work_mode", "Unspecified"),
                "employment_type": item.get("employment_type", "Unspecified"),
                "experience": item.get("experience", "Unspecified"),
                "description": item.get("description", ""),
                "source_url": item.get("source_url", item.get("url", "")),
                "source_name": item.get("source_name", source_name),
                "salary": item.get("salary"),
                "published_at": parse_date(item.get("published_at")),
                "expires_at": parse_date(item.get("expires_at")),
                "is_active": bool(item.get("is_active", True)),
            }
            for key, value in metadata.items():
                setattr(job, key, value)
            job.search_document = " ".join(
                [
                    item.get("title", ""),
                    item.get("company", ""),
                    item.get("description", ""),
                    " ".join(incoming_skills),
                ]
            )
            job.content_hash = doc_hash
            if changed:
                job.last_updated_at = parse_date(item.get("last_updated_at")) or datetime.now(
                    timezone.utc
                )
            if old_skills != set(incoming_skills):
                job.skills = [JobSkill(skill=s) for s in incoming_skills]
            embedding = embeddings_by_id.get(item["id"])
            vector = vectors_by_id.get(item["id"])
            if (
                enforce_source
                and vector is None
                and (embedding is None or embedding.content_hash != doc_hash)
            ):
                raise ValueError("Catalogue changed during import. Retry the refresh.")
            if vector is not None and (
                changed or embedding is None or embedding.content_hash != doc_hash
            ):
                if embedding is None:
                    embedding = JobEmbedding(
                        job_id=item["id"],
                        model_name=model_name,
                        model_revision=model_revision,
                        vector_dimension=EMBEDDING_DIM,
                        content_hash=doc_hash,
                        embedding=vector,
                    )
                    session.add(embedding)
                else:
                    embedding.content_hash = doc_hash
                    embedding.vector_dimension = EMBEDDING_DIM
                    embedding.embedding = vector
        session.flush()


def _job_filter_stmt(filters: dict):
    now = datetime.now(timezone.utc)
    stmt = select(Job).where(
        Job.is_active.is_(True),
        or_(Job.expires_at.is_(None), Job.expires_at > now),
        or_(Job.published_at.is_(None), Job.published_at <= now),
    )
    if filters.get("location"):
        stmt = stmt.where(Job.location.ilike(f"%{filters['location']}%"))
    if filters.get("work_mode"):
        stmt = stmt.where(Job.work_mode.ilike(f"%{filters['work_mode']}%"))
    if filters.get("employment_type"):
        stmt = stmt.where(Job.employment_type.ilike(f"%{filters['employment_type']}%"))
    if filters.get("experience"):
        level = filters["experience"].lower()
        if level in {"fresher", "internship", "intern"}:
            stmt = stmt.where(
                or_(
                    Job.experience.ilike("%fresher%"),
                    Job.experience.ilike("%intern%"),
                    Job.experience.ilike("%0-1%"),
                )
            )
        else:
            stmt = stmt.where(Job.experience.ilike(f"%{filters['experience']}%"))
    skills = filters.get("skills") or []
    for skill in skills:
        stmt = stmt.where(
            select(JobSkill.job_id)
            .where(JobSkill.job_id == Job.id, JobSkill.skill.ilike(skill))
            .exists()
        )
    return stmt


def retrieve_vector_candidates(
    query_vector: list[float],
    filters: dict | None = None,
    model_name: str = "",
    model_revision: str = "main",
    limit=200,
):
    filters = filters or {}
    with session_scope() as session:
        if IS_PG:
            allowed = _job_filter_stmt(filters).with_only_columns(Job.id).order_by(None).subquery()
            distance = JobEmbedding.embedding.cosine_distance(query_vector)
            stmt = (
                select(Job.id, (1.0 - distance).label("dense"))
                .join(JobEmbedding, JobEmbedding.job_id == Job.id)
                .where(
                    JobEmbedding.model_name == model_name,
                    JobEmbedding.model_revision == model_revision,
                    JobEmbedding.vector_dimension == EMBEDDING_DIM,
                    JobEmbedding.content_hash == Job.content_hash,
                    Job.id.in_(select(allowed.c.id)),
                )
                .order_by(distance)
                .limit(limit)
            )
            rows = session.execute(stmt).all()
            ids = [r.id for r in rows]
            scores = {r.id: float(r.dense) for r in rows}
            jobs = _load_jobs(session, ids)
            total = session.execute(
                select(func.count()).select_from(
                    _job_filter_stmt(filters).with_only_columns(Job.id).order_by(None).subquery()
                )
            ).scalar_one()
            return [(_job_dict(j), scores.get(j.id)) for j in jobs], int(total)
        jobs = (
            session.execute(
                _job_filter_stmt(filters).options(
                    joinedload(Job.embeddings), joinedload(Job.skills)
                )
            )
            .unique()
            .scalars()
            .all()
        )
        import numpy as np

        q = np.asarray(query_vector, dtype=np.float32)
        rows = []
        for job in jobs:
            emb = next(
                (
                    e
                    for e in job.embeddings
                    if e.model_name == model_name
                    and e.model_revision == model_revision
                    and e.content_hash == job.content_hash
                ),
                None,
            )
            if emb is not None:
                rows.append(
                    (_job_dict(job), float(np.dot(q, np.asarray(emb.embedding, dtype=np.float32))))
                )
        rows.sort(key=lambda x: (-x[1], x[0]["id"]))
        return rows[:limit], len(jobs)


def retrieve_keyword_candidates(query_text: str, filters: dict | None = None, limit=200):
    filters = filters or {}
    with session_scope() as session:
        if IS_PG:
            allowed = _job_filter_stmt(filters).with_only_columns(Job.id).order_by(None).subquery()
            vec = func.to_tsvector("english", Job.search_document)
            query = func.websearch_to_tsquery("english", query_text)
            stmt = (
                select(Job.id, func.ts_rank_cd(vec, query).label("rank"))
                .where(Job.id.in_(select(allowed.c.id)), vec.op("@@")(query))
                .order_by(func.ts_rank_cd(vec, query).desc())
                .limit(limit)
            )
            rows = session.execute(stmt).all()
            ids = [r.id for r in rows]
            scores = {r.id: float(r.rank) for r in rows}
            return [(_job_dict(j), scores.get(j.id)) for j in _load_jobs(session, ids)], len(rows)
        jobs = (
            session.execute(_job_filter_stmt(filters).options(joinedload(Job.skills)))
            .unique()
            .scalars()
            .all()
        )
        from .search import terms

        query_terms = terms(query_text)
        n = max(1, len(query_terms))
        rows = []
        for job in jobs:
            text_value = " ".join(
                [
                    job.title,
                    job.company,
                    job.description,
                    job.location,
                    job.work_mode,
                    job.experience,
                    *[s.skill for s in job.skills],
                ]
            )
            score = len(query_terms & terms(text_value)) / n
            if score > 0:
                rows.append((_job_dict(job), score))
        rows.sort(key=lambda x: (-x[1], x[0]["id"]))
        return rows[:limit], len(jobs)


def retrieve_candidates(
    query_vector: list[float],
    query_text: str,
    filters: dict | None = None,
    model_name: str = "",
    model_revision: str = "main",
    candidate_pool=100,
):
    """Return bounded dense/FTS union. PostgreSQL ranks in DB; SQLite is test/demo-only."""
    filters = filters or {}
    with session_scope() as session:
        if IS_PG:
            base = _job_filter_stmt(filters).with_only_columns(Job.id).order_by(None).subquery()
            distance = JobEmbedding.embedding.cosine_distance(query_vector)
            dense_stmt = (
                select(Job.id, (1.0 - distance).label("dense"))
                .join(JobEmbedding, JobEmbedding.job_id == Job.id)
                .where(
                    JobEmbedding.model_name == model_name,
                    JobEmbedding.model_revision == model_revision,
                    JobEmbedding.vector_dimension == EMBEDDING_DIM,
                    JobEmbedding.content_hash == Job.content_hash,
                    Job.id.in_(select(base.c.id)),
                )
                .order_by(distance)
                .limit(candidate_pool)
            )
            dense = {r.id: float(r.dense) for r in session.execute(dense_stmt)}
            fts = {}
            if query_text.strip():
                tsdoc = func.to_tsvector("english", Job.search_document)
                tsquery = func.websearch_to_tsquery("english", query_text)
                fts_stmt = (
                    select(Job.id, func.ts_rank_cd(tsdoc, tsquery).label("rank"))
                    .where(Job.id.in_(select(base.c.id)), tsdoc.op("@@")(tsquery))
                    .order_by(func.ts_rank_cd(tsdoc, tsquery).desc())
                    .limit(candidate_pool)
                )
                fts = {r.id: float(r.rank) for r in session.execute(fts_stmt)}
            dense_rank = {job_id: rank for rank, job_id in enumerate(dense, 1)}
            fts_rank = {job_id: rank for rank, job_id in enumerate(fts, 1)}
            union = set(dense) | set(fts)
            # Bound the dense/FTS union itself, not each stream independently.
            ids = sorted(
                union,
                key=lambda job_id: (
                    -(
                        1 / (60 + dense_rank.get(job_id, 10**9))
                        + 1 / (60 + fts_rank.get(job_id, 10**9))
                    ),
                    job_id,
                ),
            )[:candidate_pool]
            jobs = _load_jobs(session, ids=ids)
            total = session.execute(
                select(func.count()).select_from(
                    _job_filter_stmt(filters).with_only_columns(Job.id).order_by(None).subquery()
                )
            ).scalar_one()
            return [(_job_dict(j), dense.get(j.id), fts.get(j.id)) for j in jobs], int(total)
        jobs = (
            session.execute(_job_filter_stmt(filters).options(joinedload(Job.embeddings)))
            .unique()
            .scalars()
            .all()
        )
        import numpy as np

        q = np.asarray(query_vector, dtype=np.float32)
        rows = []
        from .search import terms

        qterms = terms(query_text)
        for job in jobs:
            emb = next(
                (
                    e
                    for e in job.embeddings
                    if e.model_name == model_name
                    and e.model_revision == model_revision
                    and e.content_hash == job.content_hash
                ),
                None,
            )
            dense = (
                float(np.dot(q, np.asarray(emb.embedding, dtype=np.float32)))
                if emb is not None
                else None
            )
            text_value = " ".join(
                [
                    job.title,
                    job.company,
                    job.description,
                    job.location,
                    job.work_mode,
                    job.experience,
                    *[s.skill for s in job.skills],
                ]
            )
            jt = terms(text_value)
            qn = len(qterms)
            lexical = len(qterms & jt) / qn if qn else 0.0
            rows.append((_job_dict(job), dense, lexical))
        dense_rows = sorted(
            (row for row in rows if row[1] is not None), key=lambda row: (-row[1], row[0]["id"])
        )[:candidate_pool]
        keyword_rows = sorted(rows, key=lambda row: (-row[2], row[0]["id"]))[:candidate_pool]
        dense_rank = {row[0]["id"]: rank for rank, row in enumerate(dense_rows, 1)}
        keyword_rank = {row[0]["id"]: rank for rank, row in enumerate(keyword_rows, 1)}
        by_id = {row[0]["id"]: row for row in rows}
        union = set(dense_rank) | set(keyword_rank)
        bounded = sorted(
            union,
            key=lambda job_id: (
                -(
                    1 / (60 + dense_rank.get(job_id, 10**9))
                    + 1 / (60 + keyword_rank.get(job_id, 10**9))
                ),
                job_id,
            ),
        )[:candidate_pool]
        return [by_id[job_id] for job_id in bounded], len(jobs)


def ensure_candidate(candidate_id: str, display_name="Candidate", email=None, password_hash=None):
    with session_scope() as session:
        candidate = session.get(Candidate, candidate_id)
        if candidate is None:
            candidate = Candidate(
                id=candidate_id, display_name=display_name, email=email, password_hash=password_hash
            )
            candidate.preferences = CandidatePreference()
            session.add(candidate)
        return candidate_id


def get_profile(candidate_id: str):
    with session_scope() as session:
        c = (
            session.execute(
                select(Candidate)
                .options(joinedload(Candidate.skills), joinedload(Candidate.preferences))
                .where(Candidate.id == candidate_id)
            )
            .unique()
            .scalar_one_or_none()
        )
        if c is None:
            return None
        p = c.preferences
        return {
            "name": c.display_name,
            "skills": [x.skill for x in c.skills],
            "experience": p.experience_level if p else "Fresher",
            "location": p.preferred_location if p else "",
            "work_mode": p.work_mode if p else "Any",
            "employment_type": p.employment_type if p else "Any",
            "desired_role": p.desired_roles if p else "",
            "resume_retention_opt_in": c.resume_retention_opt_in,
        }


def _candidate_profile_hash(c: Candidate) -> str:
    p = c.preferences
    return _hash(
        " ".join(
            [
                c.display_name,
                p.experience_level if p else "",
                p.preferred_location if p else "",
                p.work_mode if p else "",
                p.employment_type if p else "",
                p.desired_roles if p else "",
                *[x.skill for x in c.skills],
            ]
        )
    )


def get_candidate_vector(candidate_id: str, model_name: str, model_revision: str):
    with session_scope() as session:
        c = (
            session.execute(
                select(Candidate)
                .options(joinedload(Candidate.skills), joinedload(Candidate.preferences))
                .where(Candidate.id == candidate_id)
            )
            .unique()
            .scalar_one_or_none()
        )
        if c is None:
            return None
        embedding = session.get(CandidateEmbedding, (candidate_id, model_name, model_revision))
        if not embedding or embedding.content_hash != _candidate_profile_hash(c):
            return None
        return embedding.embedding


def save_profile(
    profile_id: str,
    data: dict,
    vector: list[float] | None = None,
    model_name="",
    model_revision="main",
):
    with session_scope() as session:
        c = session.get(Candidate, profile_id)
        if c is None:
            c = Candidate(id=profile_id, display_name=data.get("name") or "Candidate")
            session.add(c)
            session.flush()
        c.display_name = data.get("name") or "Candidate"
        optin = bool(data.get("resume_retention_opt_in", False))
        c.resume_retention_opt_in = optin
        c.resume_text = (data.get("resume_text") or None) if optin else None
        p = c.preferences or CandidatePreference(candidate_id=profile_id)
        p.experience_level = data.get("experience") or "Unspecified"
        p.preferred_location = data.get("location") or ""
        p.work_mode = data.get("work_mode") or "Any"
        p.employment_type = data.get("employment_type") or "Any"
        p.desired_roles = data.get("desired_role") or ""
        c.preferences = p
        c.skills = [
            CandidateSkill(skill=s.strip())
            for s in dict.fromkeys(data.get("skills", []))
            if s.strip()
        ]
        session.flush()
        emb = session.get(CandidateEmbedding, (profile_id, model_name, model_revision))
        if vector is not None:
            digest = _candidate_profile_hash(c)
            if emb is None:
                session.add(
                    CandidateEmbedding(
                        candidate_id=profile_id,
                        model_name=model_name,
                        model_revision=model_revision,
                        vector_dimension=EMBEDDING_DIM,
                        content_hash=digest,
                        embedding=vector,
                    )
                )
            else:
                emb.vector_dimension = EMBEDDING_DIM
                emb.content_hash = digest
                emb.embedding = vector
        elif emb is not None:
            session.delete(emb)


def get_saved_jobs(candidate_id: str):
    with session_scope() as session:
        ids = (
            session.execute(
                select(SavedJob.job_id)
                .where(SavedJob.candidate_id == candidate_id)
                .order_by(SavedJob.created_at.desc())
            )
            .scalars()
            .all()
        )
        jobs = _load_jobs(session, ids=ids)
        idx = {j.id: _job_dict(j) for j in jobs}
        return [idx[i] for i in ids if i in idx]


def set_saved_job(candidate_id: str, job_id: str, saved=True):
    with session_scope() as session:
        exists = session.get(Job, job_id)
        if exists is None:
            raise ValueError("Job does not exist")
        if session.get(Candidate, candidate_id) is None:
            raise ValueError("Candidate does not exist")
        row = session.get(SavedJob, (candidate_id, job_id))
        if saved and row is None:
            session.add(SavedJob(candidate_id=candidate_id, job_id=job_id))
        elif not saved and row is not None:
            session.delete(row)


def delete_candidate(candidate_id: str):
    with session_scope() as session:
        c = session.get(Candidate, candidate_id)
        if c is None:
            return False
        session.delete(c)
        return True


def create_account(email: str, password_hash: str, display_name: str, candidate_id: str):
    with session_scope() as session:
        c = Candidate(
            id=candidate_id,
            email=email.lower(),
            password_hash=password_hash,
            display_name=display_name,
        )
        c.preferences = CandidatePreference()
        session.add(c)


def get_account_by_email(email: str):
    with session_scope() as session:
        c = (
            session.execute(
                select(Candidate)
                .options(joinedload(Candidate.preferences))
                .where(func.lower(Candidate.email) == email.lower())
            )
            .unique()
            .scalar_one_or_none()
        )
        return (
            {"id": c.id, "password_hash": c.password_hash, "display_name": c.display_name}
            if c
            else None
        )


def save_resume_text(candidate_id: str, text_value: str | None, opt_in: bool):
    with session_scope() as session:
        c = session.get(Candidate, candidate_id)
        if c is None:
            raise ValueError("Candidate does not exist")
        c.resume_retention_opt_in = opt_in
        c.resume_text = text_value if opt_in else None
        if not opt_in:
            session.execute(
                delete(CandidateEmbedding).where(CandidateEmbedding.candidate_id == candidate_id)
            )


def has_resume(candidate_id: str):
    with session_scope() as session:
        c = session.get(Candidate, candidate_id)
        return bool(c and c.resume_text)


def save_conversation_message(
    candidate_id: str, conversation_id: str | None, role: str, content: str, tool_trace=None
):
    import uuid

    with session_scope() as session:
        conv = session.get(Conversation, conversation_id) if conversation_id else None
        if conv is not None and conv.candidate_id != candidate_id:
            raise PermissionError("Conversation does not belong to authenticated candidate")
        if conv is None:
            conv = Conversation(id=uuid.uuid4().hex, candidate_id=candidate_id, title=content[:80])
            session.add(conv)
            session.flush()
        session.add(
            Message(
                id=uuid.uuid4().hex,
                conversation_id=conv.id,
                role=role,
                content=content,
                tool_trace=json.dumps(tool_trace) if tool_trace else None,
            )
        )
        return conv.id


def get_conversation_messages(candidate_id: str, conversation_id: str, limit=30):
    with session_scope() as session:
        conv = session.get(Conversation, conversation_id)
        if conv is None or conv.candidate_id != candidate_id:
            raise PermissionError("Conversation not found")
        rows = (
            session.execute(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return [{"role": m.role, "content": m.content} for m in reversed(rows)]


def get_feedback_scores(candidate_id: str):
    with session_scope() as session:
        rows = session.execute(
            select(SearchFeedback.job_id, func.avg(SearchFeedback.relevance))
            .where(SearchFeedback.candidate_id == candidate_id)
            .group_by(SearchFeedback.job_id)
        ).all()
        return {job_id: float(score) / 2.0 for job_id, score in rows}


def save_evaluation_run(
    dataset_version: str, embedding_model: str, config_data: dict, results: dict
):
    import uuid

    with session_scope() as session:
        run = EvaluationRun(
            id=uuid.uuid4().hex,
            dataset_version=dataset_version,
            embedding_model=embedding_model,
            config_json=json.dumps(config_data),
            results_json=json.dumps(results),
        )
        session.add(run)
        return run.id


def latest_evaluation_runs(limit=10):
    """Return only runs produced from fully reviewed pooled relevance judgments."""
    with session_scope() as session:
        rows = (
            session.execute(select(EvaluationRun).order_by(EvaluationRun.created_at.desc()))
            .scalars()
            .all()
        )
        valid = []
        for row in rows:
            results = json.loads(row.results_json)
            dataset = results.get("dataset", {})
            if not dataset.get("pool_annotations_complete") or not dataset.get("judgement_method"):
                continue
            valid.append(
                {
                    "id": row.id,
                    "dataset_version": row.dataset_version,
                    "embedding_model": row.embedding_model,
                    "config": json.loads(row.config_json),
                    "results": results,
                    "created_at": row.created_at.isoformat(),
                }
            )
            if len(valid) >= limit:
                break
        return valid


def delete_conversation(candidate_id: str, conversation_id: str):
    with session_scope() as session:
        conv = session.get(Conversation, conversation_id)
        if conv is None or conv.candidate_id != candidate_id:
            return False
        session.delete(conv)
        return True


def record_feedback(candidate_id: str, job_id: str, query: str, relevance: int):
    import uuid

    with session_scope() as session:
        session.add(
            SearchFeedback(
                id=uuid.uuid4().hex,
                candidate_id=candidate_id,
                job_id=job_id,
                query=query,
                relevance=relevance,
            )
        )


def deactivate_missing_source_jobs(source_name: str, keep_ids: set[str], *, session=None):
    with session_scope() if session is None else nullcontext(session) as session:
        stmt = select(Job).where(Job.source_name == source_name, Job.is_active.is_(True))
        if keep_ids:
            stmt = stmt.where(Job.id.not_in(keep_ids))
        rows = session.execute(stmt).scalars().all()
        now = datetime.now(timezone.utc)
        for job in rows:
            job.is_active = False
            job.last_updated_at = now
        return len(rows)


def count_jobs(filters=None):
    with session_scope() as session:
        return int(
            session.execute(
                select(func.count()).select_from(_job_filter_stmt(filters or {}).subquery())
            ).scalar_one()
        )
