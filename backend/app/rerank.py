"""Bounded optional cross-encoder reranker; first-stage signals remain separate."""

from __future__ import annotations

import logging
import math
import time
from functools import lru_cache

from .config import (
    MAX_RERANK_CANDIDATES,
    RERANKER_ENABLED,
    RERANKER_MODEL,
    RERANKER_REVISION,
)

log = logging.getLogger(__name__)
_status = {
    "enabled": RERANKER_ENABLED,
    "model": RERANKER_MODEL,
    "revision": RERANKER_REVISION,
    "ready": False,
    "error": None,
    "last_latency_ms": None,
    "candidate_limit": MAX_RERANK_CANDIDATES,
}


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(RERANKER_MODEL, revision=RERANKER_REVISION)
    _status.update(ready=True, error=None)
    return model


def reranker_status():
    return {**_status, "candidate_limit": MAX_RERANK_CANDIDATES}


def warmup():
    if not RERANKER_ENABLED:
        return {**_status, "warmup_ms": 0.0}
    started = time.perf_counter()
    try:
        _cross_encoder()
    except Exception as exc:
        _status.update(ready=False, error=f"{type(exc).__name__}: {exc}")
    return {**_status, "warmup_ms": round((time.perf_counter() - started) * 1000, 3)}


def rerank(query, jobs, top_n=20):
    """Rerank up to `top_n` jobs. Callers may set it to the entire bounded pool.

    `score` remains the original first-stage hybrid score. The model's uncalibrated
    output is stored separately in `reranker_score` and explicitly marked as a raw
    cross-encoder score, never as a probability. Only the first `top_n` candidates are
    scored; the remainder preserve first-stage order and are explicitly marked.
    """
    if not jobs:
        return jobs
    if not RERANKER_ENABLED:
        return [
            {
                **job,
                "first_stage_score": job.get("score"),
                "reranker_applied": False,
                "reranker_status": "disabled",
            }
            for job in jobs
        ]

    head_size = max(1, min(int(top_n), len(jobs)))
    head, tail = jobs[:head_size], jobs[head_size:]
    try:
        model = _cross_encoder()
        pairs = [
            (
                query,
                f"{job.get('title', '')} at {job.get('company', '')}. Skills: "
                f"{', '.join(job.get('skills') or [])}. {job.get('description') or ''}",
            )
            for job in head
        ]
        started = time.perf_counter()
        scores = list(model.predict(pairs, show_progress_bar=False))
        elapsed = (time.perf_counter() - started) * 1000
        if len(scores) != len(head):
            raise RuntimeError(
                f"Cross-Encoder returned {len(scores)} scores for {len(head)} candidates"
            )
        numeric_scores = [float(value) for value in scores]
        if not all(math.isfinite(value) for value in numeric_scores):
            raise RuntimeError("Cross-Encoder returned a non-finite score")
        ranked = []
        for job, value in zip(head, numeric_scores):
            ranked.append(
                {
                    **job,
                    "first_stage_score": job.get("score"),
                    "reranker_score": float(value),
                    "reranker_score_type": "raw_cross_encoder_output_not_probability",
                    "reranker_applied": True,
                    "reranker_model": RERANKER_MODEL,
                    "reranker_revision": RERANKER_REVISION,
                    "reranker_latency_ms": round(elapsed, 2),
                }
            )
        ranked.sort(key=lambda job: (-job["reranker_score"], job["id"]))
        _status.update(ready=True, error=None, last_latency_ms=round(elapsed, 2))
        untouched_tail = [
            {
                **job,
                "first_stage_score": job.get("score"),
                "reranker_applied": False,
                "reranker_status": "outside_top_n_budget",
            }
            for job in tail
        ]
        return ranked + untouched_tail
    except Exception as exc:
        _status.update(ready=False, error=f"{type(exc).__name__}: {exc}")
        log.exception("Cross-encoder unavailable; preserving first-stage ordering")
        return [
            {
                **job,
                "first_stage_score": job.get("score"),
                "reranker_applied": False,
                "reranker_status": "unavailable",
            }
            for job in jobs
        ]
