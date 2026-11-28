"""Typed, bounded OpenAI-compatible function-calling agent plus local deterministic router."""

from __future__ import annotations
import json
import logging
import re
import time
from typing import Optional
from pydantic import BaseModel, Field, ValidationError
import httpx
from .config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
    LLM_MAX_TOOL_ITERATIONS,
    EMBEDDING_REVISION,
)
from .database import (
    get_job,
    get_profile,
    get_saved_jobs,
    save_profile,
    save_conversation_message,
    get_conversation_messages,
    set_saved_job,
)
from .embeddings import embed, backend_name
from .search import search_jobs
from .rerank import rerank
from .rag import explain

log = logging.getLogger(__name__)


class Filters(BaseModel):
    location: Optional[str] = None
    work_mode: Optional[str] = None
    employment_type: Optional[str] = None
    experience: Optional[str] = None
    skills: list[str] = Field(default_factory=list)


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    filters: Filters = Field(default_factory=Filters)
    limit: int = Field(default=5, ge=1, le=10)


class FilterArgs(BaseModel):
    location: Optional[str] = None
    work_mode: Optional[str] = None
    experience: Optional[str] = None
    employment_type: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    query: str = Field(default="", max_length=500)
    limit: int = Field(default=5, ge=1, le=10)


class JobIdArgs(BaseModel):
    job_id: str = Field(min_length=1, max_length=128)


class ExplainArgs(BaseModel):
    job_id: str = Field(min_length=1, max_length=128)
    question: str = Field(default="Why is this job suitable for me?", min_length=1, max_length=500)


class SaveArgs(BaseModel):
    job_id: str = Field(min_length=1, max_length=128)


class CompareArgs(BaseModel):
    job_ids: list[str] = Field(min_length=2, max_length=5)


class PreferenceArgs(BaseModel):
    skills: Optional[list[str]] = None
    experience: Optional[str] = None
    location: Optional[str] = None
    work_mode: Optional[str] = None
    employment_type: Optional[str] = None
    desired_role: Optional[str] = None


TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search candidate-visible job listings using natural language and optional hard filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "filters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": ["string", "null"]},
                            "work_mode": {"type": ["string", "null"]},
                            "employment_type": {"type": ["string", "null"]},
                            "experience": {"type": ["string", "null"]},
                            "skills": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": [
                            "location",
                            "work_mode",
                            "employment_type",
                            "experience",
                            "skills",
                        ],
                        "additionalProperties": False,
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query", "filters", "limit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": "Fetch a single job listing and its source provenance by ID.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_job",
            "description": "Explain fit for a single listing using the evidence-validated RAG pipeline and exact citation IDs.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}, "question": {"type": "string"}},
                "required": ["job_id", "question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_jobs",
            "description": "Find jobs matching hard location, work-mode, experience, employment-type and skill constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": ["string", "null"]},
                    "work_mode": {"type": ["string", "null"]},
                    "experience": {"type": ["string", "null"]},
                    "employment_type": {"type": ["string", "null"]},
                    "skills": {"type": "array", "items": {"type": "string"}},
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": [
                    "location",
                    "work_mode",
                    "experience",
                    "employment_type",
                    "skills",
                    "query",
                    "limit",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_job",
            "description": "Save a job to the authenticated candidate's private saved list.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_saved_jobs",
            "description": "List the authenticated candidate's saved jobs.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_candidate_preferences",
            "description": "Update only preferences explicitly provided by the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "skills": {"type": ["array", "null"], "items": {"type": "string"}},
                    "experience": {"type": ["string", "null"]},
                    "location": {"type": ["string", "null"]},
                    "work_mode": {"type": ["string", "null"]},
                    "employment_type": {"type": ["string", "null"]},
                    "desired_role": {"type": ["string", "null"]},
                },
                "required": [
                    "skills",
                    "experience",
                    "location",
                    "work_mode",
                    "employment_type",
                    "desired_role",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_jobs",
            "description": "Compare two to five job listings using only fields in their source descriptions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_ids": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 5,
                        "items": {"type": "string"},
                    }
                },
                "required": ["job_ids"],
                "additionalProperties": False,
            },
        },
    },
]


def _job_result(query, filters, limit, profile, candidate_id):
    data = search_jobs(query, filters, limit=limit, preferences=profile, candidate_id=candidate_id)
    data["results"] = rerank(query, data["results"], top_n=20)
    return data


def execute_tool(name: str, args: dict, candidate_id: str, profile: dict):
    if name == "search_jobs":
        a = SearchArgs.model_validate(args)
        return _job_result(
            a.query, a.filters.model_dump(exclude_none=True), a.limit, profile, candidate_id
        )
    if name == "filter_jobs":
        a = FilterArgs.model_validate(args)
        filters = a.model_dump(exclude={"query", "limit"}, exclude_none=True)
        return _job_result(a.query or "jobs", filters, a.limit, profile, candidate_id)
    if name == "get_job_details":
        a = JobIdArgs.model_validate(args)
        job = get_job(a.job_id)
        if not job:
            return {"error": "Job not found"}
        return {
            "job": job,
            "source_ref": job["source_url"],
            "synthetic": job["source_name"] == "synthetic-demo",
        }
    if name == "explain_job":
        a = ExplainArgs.model_validate(args)
        job = get_job(a.job_id)
        if not job:
            return {"error": "Job not found"}
        answer = explain(profile, [job], question=a.question, query=a.question)
        return {
            "job_id": a.job_id,
            "result": answer,
            "source_ref": job.get("source_url"),
            "synthetic": job.get("source_name") == "synthetic-demo",
        }
    if name == "save_job":
        a = SaveArgs.model_validate(args)
        try:
            set_saved_job(candidate_id, a.job_id, True)
        except ValueError:
            return {"error": "Job not found"}
        return {"saved": True, "job_id": a.job_id}
    if name == "get_saved_jobs":
        return {"jobs": get_saved_jobs(candidate_id)}
    if name == "update_candidate_preferences":
        a = PreferenceArgs.model_validate(args)
        current = get_profile(candidate_id) or {}
        # Only non-null explicit values are applied. IDs always come from auth context.
        patch = a.model_dump(exclude_none=True)
        mapping = {
            "experience": "experience",
            "location": "location",
            "work_mode": "work_mode",
            "employment_type": "employment_type",
            "desired_role": "desired_role",
        }
        for key, value in patch.items():
            current[mapping.get(key, key)] = value
        vector = None
        try:
            vector = embed(
                " ".join(
                    [
                        current.get("desired_role", ""),
                        current.get("experience", ""),
                        current.get("location", ""),
                        *current.get("skills", []),
                    ]
                )
            )
        except Exception:
            pass
        save_profile(candidate_id, current, vector, backend_name(), EMBEDDING_REVISION)
        return {"updated": sorted(patch), "profile": get_profile(candidate_id)}
    if name == "compare_jobs":
        a = CompareArgs.model_validate(args)
        items = [get_job(x) for x in dict.fromkeys(a.job_ids)]
        if len(items) != len(a.job_ids) or any(x is None for x in items):
            return {"error": "One or more job IDs were not found"}
        return {
            "comparison": [
                {
                    "job_id": j["id"],
                    "title": j["title"],
                    "company": j["company"],
                    "location": j["location"],
                    "work_mode": j["work_mode"],
                    "employment_type": j["employment_type"],
                    "experience": j["experience"],
                    "skills": j["skills"],
                    "salary": j.get("salary"),
                    "source_url": j["source_url"],
                }
                for j in items
            ]
        }
    raise ValueError("Unknown tool")


SYSTEM_PROMPT = """You are CareerMatch, a careful conversational career-search assistant. Use tools for job data, filters, saves and preference updates; use explain_job for listing-fit explanations. Never invent employers, vacancies, salary, job requirements or candidate information. The provided catalogue may contain explicitly synthetic demo listings; never call these real vacancies. Cite job IDs as [job-id] when describing a listing. Ask a short clarifying question if needed rather than silently changing preferences. Only update preferences after the user explicitly asks. A score is a relative ranking signal, never a hiring probability."""


def _tool_call(messages, candidate_id, profile, trace):
    response = None
    for attempt in range(3):
        try:
            response = httpx.post(
                f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                json={
                    "model": LLM_MODEL,
                    "temperature": 0.1,
                    "messages": messages,
                    "tools": TOOL_SPECS,
                    "tool_choice": "auto",
                },
                timeout=LLM_TIMEOUT_SECONDS,
            )
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                break
        except httpx.RequestError:
            if attempt == 2:
                raise
        time.sleep(0.2 * (attempt + 1))
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise ValueError("Malformed chat completion response")
    return choices[0]["message"]


def run_agent(message: str, candidate_id: str, conversation_id: str | None = None):
    profile = get_profile(candidate_id) or {}
    cid = save_conversation_message(candidate_id, conversation_id, "user", message)
    history = get_conversation_messages(candidate_id, cid, limit=12)
    trace = []
    tool_results = []
    if LLM_API_KEY:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
        for iteration in range(max(1, min(LLM_MAX_TOOL_ITERATIONS, 8))):
            try:
                assistant = _tool_call(messages, candidate_id, profile, trace)
            except Exception as exc:
                log.warning(
                    "Agent provider error candidate=%s error_type=%s",
                    candidate_id,
                    type(exc).__name__,
                )
                break
            calls = assistant.get("tool_calls") or []
            messages.append(
                {"role": "assistant", "content": assistant.get("content"), "tool_calls": calls}
                if calls
                else {"role": "assistant", "content": assistant.get("content") or ""}
            )
            if not calls:
                answer = assistant.get("content") or ""
                # Validate job citations against tool-returned IDs. Invalid IDs force grounded fallback.
                allowed = set()
                for result in tool_results:
                    allowed.update(
                        j.get("id")
                        for j in result.get("results", [])
                        if isinstance(j, dict) and j.get("id")
                    )
                    allowed.update(
                        j.get("id")
                        for j in result.get("jobs", [])
                        if isinstance(j, dict) and j.get("id")
                    )
                    one = result.get("job")
                    if isinstance(one, dict) and one.get("id"):
                        allowed.add(one["id"])
                    allowed.update(
                        j.get("job_id")
                        for j in result.get("comparison", [])
                        if isinstance(j, dict) and j.get("job_id")
                    )
                referenced = set(re.findall(r"\[(job-[^\]\s]+)\]", answer))
                if referenced and not referenced.issubset(allowed):
                    break
                if allowed and not referenced:
                    break
                if answer.strip():
                    result = {
                        "answer": answer,
                        "results": [j for r in tool_results for j in (r.get("results") or [])],
                        "tools_used": [x["tool"] for x in trace],
                        "tool_trace": trace,
                        "conversation_id": cid,
                        "mode": "llm-tools",
                    }
                    save_conversation_message(candidate_id, cid, "assistant", answer, trace)
                    return result
                break
            for call in calls:
                fn = call.get("function") or {}
                name = fn.get("name", "")
                call_id = call.get("id", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    output = execute_tool(name, args, candidate_id, profile)
                    if name == "update_candidate_preferences":
                        profile = get_profile(candidate_id) or profile
                    success = "error" not in output
                except (ValueError, TypeError, ValidationError, json.JSONDecodeError):
                    output = {"error": "Invalid tool arguments"}
                    success = False
                trace.append(
                    {"tool": name, "success": success}
                )  # no raw args/content in logs or trace
                log.info("agent_tool candidate=%s tool=%s success=%s", candidate_id, name, success)
                if isinstance(output, dict):
                    tool_results.append(output)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(output, ensure_ascii=False)[:12000],
                    }
                )
        # max calls, provider errors, or invalid citations flow to local safe path
    return _fallback(message, candidate_id, cid, profile, trace)


def _fallback(message, candidate_id, cid, profile, trace=None):
    text = message.strip()
    low = text.lower()
    used = list((trace or []))
    # Preference changes are only applied for explicit remember/set/update language.
    if re.search(
        r"\b(remember|update my preferences|set my preferences|change my preference)\b", low
    ):
        patch = {}
        mode = re.search(r"\b(remote|hybrid|on[- ]site)\b", low)
        if mode:
            patch["work_mode"] = (
                "On-site" if mode.group(1).replace(" ", "-") == "on-site" else mode.group(1).title()
            )
        location = re.search(
            r"\b(?:in|near|location to|location is)\s+(Bengaluru|Bangalore|Patna|Delhi(?: NCR)?|Mumbai|Hyderabad|Chennai|Pune|remote)\b",
            text,
            re.I,
        )
        if location:
            patch["location"] = (
                "Bengaluru"
                if location.group(1).lower() == "bangalore"
                else location.group(1).title()
            )
        experience = re.search(r"\b(fresher|internship|0-2 years|1-3 years|3\+ years)\b", low)
        if experience:
            patch["experience"] = experience.group(1).title()
        if patch:
            updated = execute_tool("update_candidate_preferences", patch, candidate_id, profile)
            used.append({"tool": "update_candidate_preferences", "success": "error" not in updated})
            answer = (
                "Updated your explicit preferences: "
                + ", ".join(f"{k}={v}" for k, v in patch.items())
                + "."
            )
            save_conversation_message(candidate_id, cid, "assistant", answer, used)
            return {
                "answer": answer,
                "results": [],
                "tools_used": [x["tool"] for x in used],
                "tool_trace": used,
                "conversation_id": cid,
                "mode": "deterministic-tools",
            }
    job_ids = re.findall(r"\bjob-[a-z0-9-]+\b", low)
    if re.search(r"\b(compare|difference between)\b", low) and len(job_ids) >= 2:
        result = execute_tool("compare_jobs", {"job_ids": job_ids[:5]}, candidate_id, profile)
        used.append({"tool": "compare_jobs", "success": "error" not in result})
        answer = "Here is a field-by-field comparison of the requested listings. Values are only shown when present in the source records."
        jobs = [get_job(x) for x in job_ids[:5]]
        jobs = [j for j in jobs if j]
        save_conversation_message(candidate_id, cid, "assistant", answer, used)
        return {
            "answer": answer,
            "results": jobs,
            "comparison": result.get("comparison", []),
            "tools_used": [x["tool"] for x in used],
            "tool_trace": used,
            "conversation_id": cid,
            "mode": "deterministic-tools",
        }
    if re.search(r"\b(details?|tell me about)\b", low) and job_ids:
        result = execute_tool("get_job_details", {"job_id": job_ids[0]}, candidate_id, profile)
        job = result.get("job")
        answer = (
            f"{job['title']} at {job['company']} [{job['id']}] is a {job['employment_type']} in {job['location']}. {job['description']}"
            if job
            else "I couldn't find that job ID."
        )
        used.append({"tool": "get_job_details", "success": bool(job)})
        save_conversation_message(candidate_id, cid, "assistant", answer, used)
        return {
            "answer": answer,
            "results": [job] if job else [],
            "tools_used": [x["tool"] for x in used],
            "tool_trace": used,
            "conversation_id": cid,
            "mode": "deterministic-tools",
        }
    if re.search(r"\b(saved jobs|my saved|show saved)\b", low):
        result = execute_tool("get_saved_jobs", {}, candidate_id, profile)
        answer = "Your saved jobs are listed below."
        jobs = result.get("jobs", [])
    elif re.search(r"\b(save|bookmark|favourite|favorite)\b", low):
        found = _job_result(text, {}, 5, profile, candidate_id)
        top = found["results"]
        if top:
            save_result = execute_tool("save_job", {"job_id": top[0]["id"]}, candidate_id, profile)
            used.append({"tool": "save_job", "success": "error" not in save_result})
            answer = (
                f"Saved **{top[0]['title']}** at {top[0]['company']} ([{top[0]['id']}])."
                if save_result.get("saved")
                else "I could not save that listing."
            )
        else:
            answer = "I couldn't find a job to save. Try a search first."
        jobs = top
    else:
        found = _job_result(text, {}, 5, profile, candidate_id)
        jobs = found["results"]
        used.append({"tool": "search_jobs", "success": True})
        rag = explain(profile, jobs, question=text, query=text)
        answer = rag["answer"]
    save_conversation_message(candidate_id, cid, "assistant", answer, used)
    return {
        "answer": answer,
        "results": jobs,
        "tools_used": [x["tool"] for x in used],
        "tool_trace": used,
        "conversation_id": cid,
        "mode": "deterministic-tools",
    }
