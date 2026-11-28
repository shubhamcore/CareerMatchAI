from __future__ import annotations
import io
import logging
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError

from .agent import run_agent
from .config import (
    CORS_ORIGINS,
    ENVIRONMENT,
    MAX_RESUME_BYTES,
    MAX_SEARCH_CANDIDATES,
    MAX_RERANK_CANDIDATES,
    RATE_LIMIT_PER_MINUTE,
    EMBEDDING_REVISION,
)
from .database import (
    IS_PG,
    count_jobs,
    create_account,
    delete_candidate,
    ensure_candidate,
    delete_conversation,
    existing_job_hashes,
    get_conversation_messages,
    get_job,
    get_job_text,
    get_jobs,
    get_profile,
    get_saved_jobs,
    init_db,
    latest_evaluation_runs,
    record_feedback,
    save_profile,
    save_resume_text,
    set_saved_job,
    upsert_jobs,
)
from .embeddings import (
    EmbeddingUnavailable,
    backend_name,
    backend_status,
    embed,
    embed_many,
    warmup,
)
from .jobs import JOBS
from .search import search_jobs
from .rag import explain
from .rerank import rerank, reranker_status
from .schemas import (
    AssistantRequest,
    FeedbackRequest,
    ExplainRequest,
    LoginRequest,
    ProfileRequest,
    RegisterRequest,
    SavedJobRequest,
    SearchRequest,
)
from .security import (
    authenticated_candidate,
    check_production_secret,
    hash_password,
    issue_token,
    verify_password,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("careermatch.api")
_rate_buckets = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_production_secret()
    init_db()
    status = warmup()
    app.state.catalogue_ready = False
    if status.get("ready"):
        try:
            ready = existing_job_hashes(JOBS, backend_name(), EMBEDDING_REVISION)
            pending = [j for j in JOBS if j["id"] not in ready]
            vectors = embed_many([get_job_text(j) for j in pending])
            upsert_jobs(
                JOBS,
                {j["id"]: v for j, v in zip(pending, vectors, strict=True)},
                backend_name(),
                EMBEDDING_REVISION,
            )
            app.state.catalogue_ready = True
            log.info(
                "catalogue_embedding_sync jobs=%d embedded=%d backend=%s",
                len(JOBS),
                len(pending),
                backend_name(),
            )
        except Exception as exc:
            log.exception("Catalogue embedding sync failed error_type=%s", type(exc).__name__)
    else:
        upsert_jobs(JOBS, {}, backend_name(), EMBEDDING_REVISION)
    if ENVIRONMENT == "development":
        ensure_candidate("demo", "Demo Candidate")
    app.state.db_ready = True
    try:
        yield
    finally:
        app.state.db_ready = False
        app.state.catalogue_ready = False


app = FastAPI(
    title="CareerMatch AI",
    version="2.0.0",
    description="Authenticated job discovery with vector search, hybrid ranking, RAG and tool-calling agent.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    allow_credentials=True,
)


@app.middleware("http")
async def in_memory_rate_limit(request: Request, call_next):
    if request.url.path in {"/api/health/live", "/api/health/ready"}:
        return await call_next(request)
    now = time.monotonic()
    key = request.client.host if request.client else "unknown"
    bucket = _rate_buckets[key]
    while bucket and bucket[0] < now - 60:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MINUTE:
        return JSONResponse(
            {"detail": "Rate limit exceeded"}, status_code=429, headers={"Retry-After": "60"}
        )
    bucket.append(now)
    return await call_next(request)


@app.exception_handler(EmbeddingUnavailable)
async def embedding_error_handler(request, exc):
    return JSONResponse(
        {
            "detail": "The configured embedding model is unavailable; check /api/health and model download/configuration."
        },
        status_code=503,
    )


@app.get("/api/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/api/health/ready")
def readiness():
    state = backend_status()
    ready = bool(
        getattr(app.state, "db_ready", False)
        and getattr(app.state, "catalogue_ready", False)
        and state.get("ready")
    )
    return JSONResponse(
        {
            "ready": ready,
            "embedding": state,
            "database": "postgresql+pgvector" if IS_PG else "sqlite-dev",
        },
        status_code=200 if ready else 503,
    )


@app.get("/api/health")
def health():
    return {
        "status": "ok" if getattr(app.state, "catalogue_ready", False) else "degraded",
        "database": "postgresql+pgvector" if IS_PG else "sqlite-dev",
        "jobs": count_jobs(),
        "embedding": backend_status(),
        "reranker": reranker_status(),
        "ranking_fusion": "weighted or rrf",
        "llm_configured": bool(__import__("app.config", fromlist=["LLM_API_KEY"]).LLM_API_KEY),
    }


@app.post("/api/auth/demo")
def demo_auth():
    if ENVIRONMENT != "development":
        raise HTTPException(404, "Not found")
    ensure_candidate("demo", "Demo Candidate")
    return {
        "access_token": issue_token("demo"),
        "token_type": "bearer",
        "candidate_id": "demo",
        "display_name": "Demo Candidate",
    }


@app.post("/api/auth/register", status_code=201)
def register(req: RegisterRequest):
    cid = uuid.uuid4().hex
    try:
        create_account(req.email, hash_password(req.password), req.display_name.strip(), cid)
    except IntegrityError:
        raise HTTPException(409, "An account with that email already exists")
    return {
        "access_token": issue_token(cid),
        "token_type": "bearer",
        "candidate_id": cid,
        "display_name": req.display_name.strip(),
    }


@app.post("/api/auth/login")
def login(req: LoginRequest):
    from .database import get_account_by_email

    account = get_account_by_email(req.email)
    if not account or not verify_password(req.password, account["password_hash"] or ""):
        raise HTTPException(
            401, "Invalid email or password", headers={"WWW-Authenticate": "Bearer"}
        )
    return {
        "access_token": issue_token(account["id"]),
        "token_type": "bearer",
        "candidate_id": account["id"],
        "display_name": account["display_name"],
    }


@app.get("/api/auth/me")
def auth_me(candidate_id: str = Depends(authenticated_candidate)):
    profile = get_profile(candidate_id)
    return {"candidate_id": candidate_id, "display_name": profile.get("name", "Candidate")}


@app.get("/api/evaluations/runs")
def evaluation_runs(limit: int = 5):
    if not 1 <= limit <= 20:
        raise HTTPException(422, "limit must be between 1 and 20")
    return {"runs": latest_evaluation_runs(limit)}


@app.get("/api/evaluations/latest.json")
def latest_evaluation_json():
    runs = latest_evaluation_runs(1)
    if not runs:
        raise HTTPException(404, "No evaluation run has been recorded")
    return runs[0]["results"]


@app.get("/api/jobs")
def list_jobs(limit: int = 50, offset: int = 0):
    if not 1 <= limit <= 100 or not 0 <= offset <= 10000:
        raise HTTPException(422, "Invalid pagination")
    return {
        "jobs": get_jobs(limit, offset),
        "total": count_jobs(),
        "limit": limit,
        "offset": offset,
    }


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    job["is_synthetic"] = job.get("source_name") == "synthetic-demo"
    return {"job": job}


@app.post("/api/search")
def search(req: SearchRequest, candidate_id: str = Depends(authenticated_candidate)):
    started = time.perf_counter()
    profile = get_profile(candidate_id) or {}
    filters = {
        k: v
        for k, v in {
            "location": req.location,
            "work_mode": req.work_mode,
            "employment_type": req.employment_type,
            "experience": req.experience,
            "skills": req.skills,
        }.items()
        if v and v != "Any"
    }
    # Rank then rerank a bounded pool before applying the requested page.
    data = search_jobs(
        req.query,
        filters,
        limit=MAX_SEARCH_CANDIDATES,
        offset=0,
        preferences=profile,
        strategy=req.fusion,
        candidate_id=candidate_id,
        pool_size=MAX_SEARCH_CANDIDATES,
    )
    first_stage_strategy = data["fusion"]
    ranked = rerank(req.query, data["results"], top_n=MAX_RERANK_CANDIDATES)
    for rank, job in enumerate(ranked, 1):
        job.setdefault("first_stage_score", job.get("score"))
        job["final_rank"] = rank
        job["ranking_provenance"] = {
            "first_stage": first_stage_strategy,
            "first_stage_score": job.get("first_stage_score"),
            "reranker_applied": bool(job.get("reranker_applied")),
            "reranker_model": job.get("reranker_model"),
            "reranker_score": job.get("reranker_score"),
            "reranker_score_type": job.get("reranker_score_type"),
            "reranker_status": job.get("reranker_status"),
            "final_rank": rank,
        }
    page = ranked[req.offset : req.offset + req.limit]
    latency = (time.perf_counter() - started) * 1000
    data.update(
        results=page,
        offset=req.offset,
        limit=req.limit,
        has_more=req.offset + req.limit < len(ranked),
        candidate_pool_size=len(ranked),
        candidate_pool_truncated=data["total"] > len(ranked),
        latency_ms=round(latency, 2),
        retrieval_backend=backend_name(),
        reranker={
            **reranker_status(),
            "candidate_limit": MAX_RERANK_CANDIDATES,
            "candidates_processed": sum(1 for job in ranked if job.get("reranker_applied")),
        },
        reranked_candidate_count=sum(1 for job in ranked if job.get("reranker_applied")),
        reranker_candidate_limit=MAX_RERANK_CANDIDATES,
        score_note="Rank signals are not calibrated probabilities.",
    )
    log.info(
        "search candidate=%s fusion=%s results=%d latency_ms=%.2f",
        candidate_id,
        data["fusion"],
        len(page),
        latency,
    )
    return data


@app.get("/api/me/profile")
def profile(candidate_id: str = Depends(authenticated_candidate)):
    return {"profile": get_profile(candidate_id)}


@app.put("/api/me/profile")
def update_profile(req: ProfileRequest, candidate_id: str = Depends(authenticated_candidate)):
    data = req.model_dump()
    vector = None
    try:
        vector = embed(
            " ".join(
                [
                    data["desired_role"],
                    data["experience"],
                    data["location"],
                    data["work_mode"],
                    *data["skills"],
                ]
            )
        )
    except EmbeddingUnavailable:
        pass  # profile remains usable while strict model is unavailable
    save_profile(candidate_id, data, vector, backend_name(), EMBEDDING_REVISION)
    return {
        "profile": get_profile(candidate_id),
        "message": "Preferences saved. Resume retention follows your explicit opt-in.",
    }


@app.delete("/api/me")
def delete_me(candidate_id: str = Depends(authenticated_candidate)):
    delete_candidate(candidate_id)
    return {"deleted": True}


@app.post("/api/me/resume/parse")
async def parse_resume(
    file: UploadFile = File(...), candidate_id: str = Depends(authenticated_candidate)
):
    raw = await file.read(MAX_RESUME_BYTES + 1)
    await file.close()
    if len(raw) > MAX_RESUME_BYTES:
        raise HTTPException(413, "Resume exceeds configured upload size limit")
    filename = (file.filename or "").lower()
    ext = filename.rsplit(".", 1)[-1]
    if ext not in {"pdf", "docx", "txt", "md"}:
        raise HTTPException(415, "Upload a PDF, DOCX, TXT or Markdown resume")
    try:
        if ext == "pdf":
            from pypdf import PdfReader

            text_value = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
        elif ext == "docx":
            from docx import Document

            text_value = "\n".join(p.text for p in Document(io.BytesIO(raw)).paragraphs)
        else:
            text_value = raw.decode("utf-8", errors="strict")
    except Exception:
        log.info("resume_parse_failed candidate=%s extension=%s", candidate_id, ext)
        raise HTTPException(
            400, "Could not parse resume; check that the file is valid and text-readable"
        )
    if len(text_value) > 12000:
        text_value = text_value[:12000]
    known = [
        "Python",
        "FastAPI",
        "SQL",
        "PostgreSQL",
        "JavaScript",
        "React",
        "Docker",
        "AWS",
        "Machine Learning",
        "RAG",
        "LLM",
        "Embeddings",
        "PyTorch",
        "Java",
        "C++",
        "Flask",
        "Redis",
        "Git",
        "Linux",
        "Kubernetes",
        "REST APIs",
        "Sentence Transformers",
    ]
    skills = [
        skill
        for skill in known
        if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", text_value, re.I)
    ]
    # Parsing is transient by default; retention requires explicit later profile opt-in.
    return {
        "filename": file.filename,
        "text": text_value,
        "skills": skills,
        "retained": False,
        "candidate_id": candidate_id,
    }


@app.delete("/api/me/resume")
def delete_resume(candidate_id: str = Depends(authenticated_candidate)):
    save_resume_text(candidate_id, None, False)
    return {"deleted": True}


@app.get("/api/saved")
def saved_jobs(candidate_id: str = Depends(authenticated_candidate)):
    jobs = get_saved_jobs(candidate_id)
    return {"job_ids": [j["id"] for j in jobs], "jobs": jobs}


@app.post("/api/saved")
def set_saved(req: SavedJobRequest, candidate_id: str = Depends(authenticated_candidate)):
    try:
        set_saved_job(candidate_id, req.job_id, req.saved)
    except ValueError:
        raise HTTPException(404, "Job not found")
    return {"job_ids": [j["id"] for j in get_saved_jobs(candidate_id)]}


@app.post("/api/explain")
def explain_matches(req: ExplainRequest, candidate_id: str = Depends(authenticated_candidate)):
    ids = list(dict.fromkeys(req.job_ids))
    jobs = [get_job(x) for x in ids]
    if any(x is None for x in jobs):
        raise HTTPException(404, "One or more job IDs were not found")
    return explain(get_profile(candidate_id) or {}, jobs, question=req.question, query=req.question)


@app.post("/api/assistant")
def assistant(req: AssistantRequest, candidate_id: str = Depends(authenticated_candidate)):
    message = (req.message or req.query or "").strip()
    if not message:
        raise HTTPException(422, "Provide message")
    try:
        return run_agent(message, candidate_id, req.conversation_id)
    except PermissionError:
        raise HTTPException(404, "Conversation not found")


@app.delete("/api/assistant/history/{conversation_id}")
def delete_assistant_history(
    conversation_id: str, candidate_id: str = Depends(authenticated_candidate)
):
    if not delete_conversation(candidate_id, conversation_id):
        raise HTTPException(404, "Conversation not found")
    return {"deleted": True}


@app.get("/api/assistant/history/{conversation_id}")
def assistant_history(conversation_id: str, candidate_id: str = Depends(authenticated_candidate)):
    try:
        return {"messages": get_conversation_messages(candidate_id, conversation_id)}
    except PermissionError:
        raise HTTPException(404, "Conversation not found")


@app.post("/api/feedback")
def feedback(req: FeedbackRequest, candidate_id: str = Depends(authenticated_candidate)):
    if not get_job(req.job_id):
        raise HTTPException(404, "Job not found")
    record_feedback(candidate_id, req.job_id, req.query, req.relevance)
    return {"recorded": True}
