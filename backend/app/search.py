"""Bounded candidate retrieval and explainable weighted/RRF rank fusion."""

from __future__ import annotations
import json
import os
import re
from .config import EMBEDDING_REVISION, MAX_SEARCH_CANDIDATES
from .database import retrieve_candidates, get_candidate_vector, get_feedback_scores
from .embeddings import embed, backend_name

STOP = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "into",
    "that",
    "this",
    "you",
    "your",
    "are",
    "job",
    "role",
    "find",
    "looking",
    "involving",
    "want",
    "need",
    "an",
    "a",
    "of",
    "to",
    "on",
    "at",
    "me",
    "my",
    "please",
}
DEFAULT_WEIGHTS = {
    "dense": 0.42,
    "keyword": 0.23,
    "skills": 0.15,
    "experience": 0.08,
    "preferences": 0.08,
    "feedback": 0.04,
}


def terms(text):
    return {t for t in re.findall(r"[a-z0-9+#.]+", (text or "").lower()) if t not in STOP}


def _weight_config():
    try:
        supplied = json.loads(os.getenv("RANKING_WEIGHTS_JSON", "{}"))
        raw = {
            **DEFAULT_WEIGHTS,
            **{k: float(v) for k, v in supplied.items() if k in DEFAULT_WEIGHTS},
        }
        if any(v < 0 for v in raw.values()) or sum(raw.values()) <= 0:
            raise ValueError
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}
    except Exception:
        return DEFAULT_WEIGHTS.copy()


def _exp_fit(candidate_experience, job_experience):
    c = (candidate_experience or "").lower()
    j = (job_experience or "").lower()
    if not c or c in {"any", "unspecified"} or not j or j in {"unspecified", "not stated"}:
        return None
    if any(x in c for x in ("fresher", "intern", "student", "0-1")):
        if any(x in j for x in ("fresher", "intern", "0-1")):
            return 1.0
        if "0-2" in j or "entry" in j or "junior" in j:
            return 0.75
        return 0.0
    numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", c)]
    required = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", j)]
    if numbers and required:
        candidate_years = max(numbers)
        low, high = (min(required), max(required))
        return (
            1.0 if low <= candidate_years <= high else (0.5 if candidate_years >= low - 1 else 0.0)
        )
    return None


def _pref_fit(job, preferences):
    values = []
    loc = (preferences.get("location") or "").strip().lower()
    mode = (preferences.get("work_mode") or "").strip().lower()
    emp = (preferences.get("employment_type") or "").strip().lower()
    if loc:
        values.append(
            1.0
            if loc in job["location"].lower()
            or (loc == "remote" and job["work_mode"].lower() == "remote")
            else 0.0
        )
    if mode and mode != "any":
        values.append(1.0 if mode in job["work_mode"].lower() else 0.0)
    if emp and emp != "any":
        values.append(1.0 if emp in job["employment_type"].lower() else 0.0)
    return sum(values) / len(values) if values else None


def search_jobs(
    query,
    filters=None,
    limit=10,
    offset=0,
    preferences=None,
    strategy=None,
    pool_size=None,
    candidate_id=None,
):
    filters = filters or {}
    preferences = preferences or {}
    limit = max(1, min(int(limit), MAX_SEARCH_CANDIDATES))
    offset = max(0, int(offset))
    strategy = (strategy or os.getenv("RANKING_FUSION", "weighted")).lower()
    if strategy not in {"weighted", "rrf"}:
        strategy = "weighted"
    weights = _weight_config()
    expanded_query = " ".join(
        filter(
            None,
            [query, " ".join(preferences.get("skills", [])), preferences.get("desired_role", "")],
        )
    )
    vector = embed(expanded_query)
    profile_vector_used = False
    feedback_scores = get_feedback_scores(candidate_id) if candidate_id else {}
    if candidate_id:
        saved_vector = get_candidate_vector(candidate_id, backend_name(), EMBEDDING_REVISION)
        if saved_vector is not None:
            import numpy as np

            blended = 0.8 * np.asarray(vector, dtype=np.float32) + 0.2 * np.asarray(
                saved_vector, dtype=np.float32
            )
            norm = float(np.linalg.norm(blended))
            if norm:
                vector = (blended / norm).tolist()
                profile_vector_used = True
    configured_cap = max(1, int(MAX_SEARCH_CANDIDATES))
    requested_pool = int(pool_size or max(50, (offset + limit) * 5))
    candidate_pool = min(configured_cap, max(1, requested_pool))
    retrieved, total = retrieve_candidates(
        vector, expanded_query, filters, backend_name(), EMBEDDING_REVISION, candidate_pool
    )
    all_requested = {s.lower() for s in (filters.get("skills") or [])} | {
        s.lower() for s in preferences.get("skills", [])
    }
    # Add named skills mentioned verbatim by the query, not arbitrary overlapping words.
    query_lower = expanded_query.lower()
    all_job_skills = {s.lower() for job, _, _ in retrieved for s in job.get("skills", [])}
    all_requested |= {s for s in all_job_skills if s and s in query_lower}
    results = []
    for job, dense, lexical_raw in retrieved:
        job_skill_set = {s.lower() for s in job.get("skills", [])}
        matched = sorted(job_skill_set & all_requested)
        skill_score = (len(matched) / len(all_requested)) if all_requested else None
        lex = lexical_raw
        if lex is not None and lex > 1:
            lex = lex / (lex + 0.2)
        exp = _exp_fit(preferences.get("experience"), job.get("experience"))
        pref = _pref_fit(job, preferences)
        dense_score = None if dense is None else max(0.0, min(1.0, float(dense)))
        comps = {
            "dense": dense_score,
            "keyword": None if lex is None else max(0.0, min(1.0, float(lex))),
            "skills": skill_score,
            "experience": exp,
            "preferences": pref,
            "feedback": feedback_scores.get(job["id"]),
        }
        results.append(
            {
                **job,
                "component_scores": comps,
                "skill_overlap": matched,
                "score": 0.0,
                "ranking_strategy": strategy,
                "dense_score": comps["dense"],
                "keyword_score": comps["keyword"],
                "skill_score": skill_score,
            }
        )
    # Rank lists are derived separately; missing signals do not receive a positive score.
    rank_maps = {}
    for key in ("dense", "keyword", "skills", "experience", "preferences", "feedback"):
        ordered = sorted(
            (r for r in results if r["component_scores"][key] is not None),
            key=lambda r: (-r["component_scores"][key], r["id"]),
        )
        rank_maps[key] = {r["id"]: i + 1 for i, r in enumerate(ordered)}
    for row in results:
        present = [(k, w) for k, w in weights.items() if row["component_scores"][k] is not None]
        if strategy == "weighted":
            denom = sum(w for _, w in present) or 1.0
            score = sum(row["component_scores"][k] * w for k, w in present) / denom
        else:
            # Weighted reciprocal rank fusion; deliberately an ordering score, not probability.
            score = sum(
                weights[k] / (60 + rank_maps[k][row["id"]])
                for k, _ in present
                if row["id"] in rank_maps[k]
            )
        row["score"] = round(float(score), 6)
        row["ranking_breakdown"] = {
            "strategy": strategy,
            "weights": weights,
            "components": row["component_scores"],
            "ranks": {k: rank_maps[k].get(row["id"]) for k in weights},
            "note": "Relative rank signal only; not a probability.",
        }
    results.sort(key=lambda r: (-r["score"], r["id"]))
    pool_size_actual = len(results)
    return {
        "results": results[offset : offset + limit],
        "total": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + limit < pool_size_actual,
        "candidate_pool_size": pool_size_actual,
        "candidate_pool_truncated": total > pool_size_actual,
        "fusion": strategy,
        "profile_embedding_used": profile_vector_used,
        "score_note": "Ranking score is a relative ordering signal, not a calibrated probability.",
    }
