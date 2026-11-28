"""Reproducible offline retrieval and RAG evaluation; run from backend/.

By default the script refuses to emit retrieval measurements unless actual
Sentence Transformers inference is active. `--allow-fallback` is diagnostic only.
"""

from __future__ import annotations
import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from app.config import (
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    MAX_SEARCH_CANDIDATES,
    RERANKER_ENABLED,
    RERANKER_MODEL,
    RERANKER_REVISION,
    DATABASE_URL,
)
from app.database import (
    get_jobs,
    init_db,
    retrieve_keyword_candidates,
    retrieve_vector_candidates,
    upsert_jobs,
    existing_job_hashes,
    get_job_text,
    get_job,
)
from app.embeddings import backend_name, embed, embed_many, warmup
from app.jobs import JOBS
from app.rag import explain
from app.rerank import rerank, reranker_status, warmup as warmup_reranker
from app.search import _weight_config, search_jobs, terms

ROOT = Path(__file__).parent


def pctl(values, p):
    if not values:
        return None
    vals = sorted(values)
    i = max(0, min(len(vals) - 1, math.ceil(p * len(vals)) - 1))
    return round(vals[i], 3)


def ranking_metrics(ranked_ids, judgements, ks=(5, 10)):
    relevant = {j: g for j, g in judgements.items() if g > 0}
    out = {}
    for k in ks:
        top = ranked_ids[:k]
        retrieved = sum(1 for jid in top if judgements.get(jid, 0) > 0)
        out[f"Recall@{k}"] = round(retrieved / max(1, len(relevant)), 4)
        out[f"Precision@{k}"] = round(retrieved / k, 4)
    out["MRR@10"] = round(
        next(
            (1 / (i + 1) for i, jid in enumerate(ranked_ids[:10]) if judgements.get(jid, 0) > 0),
            0.0,
        ),
        4,
    )
    dcg = sum(
        (2 ** judgements.get(jid, 0) - 1) / math.log2(i + 2)
        for i, jid in enumerate(ranked_ids[:10])
    )
    ideal = sorted(relevant.values(), reverse=True)[:10]
    idcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
    out["nDCG@10"] = round(dcg / idcg, 4) if idcg else 0.0
    return out


def _keyword_rank(query, jobs):
    q = terms(query)
    n = len(q)

    def score(job):
        doc = terms(
            " ".join(
                [
                    job["title"],
                    job["company"],
                    job["description"],
                    job["location"],
                    job["work_mode"],
                    job["experience"],
                    *job["skills"],
                ]
            )
        )
        return len(q & doc) / max(1, n)

    return sorted(jobs, key=lambda j: (-score(j), j["id"]))


def evaluate_rag(dataset):
    """Evaluate citation identity and abstention against manual source annotations.

    Claim entailment is intentionally not reduced to the lexical validator used by
    generation; the report carries annotated cases for independent human review.
    """
    cases = dataset["cases"]
    rows = []
    valid_refs = total_claims = abstain_correct = 0
    latencies = []
    for case in cases:
        overrides = case.get("job_overrides", {})
        jobs = []
        for job_id in case["job_ids"]:
            job = get_job(job_id)
            if job and job_id in overrides:
                job = {**job, **overrides[job_id]}
            if job:
                jobs.append(job)
        started = time.perf_counter()
        result = explain(case["candidate"], jobs, case["question"], case["query"])
        elapsed = (time.perf_counter() - started) * 1000
        latencies.append(elapsed)
        expected_abstain = bool(case["expect_abstain"])
        abstain_correct += int(bool(result["abstained"]) == expected_abstain)
        available = {e["evidence_id"] for e in result.get("evidence", [])}
        case_cited = set()
        for claim in result.get("claims", []):
            total_claims += 1
            refs = claim.get("evidence_refs", [])
            is_valid = bool(refs) and all(ref in available for ref in refs)
            valid_refs += int(is_valid)
            case_cited.update(ref for ref in refs if ref in available)
        rows.append(
            {
                "case_id": case["case_id"],
                "mode": result.get("mode"),
                "expected_abstain": expected_abstain,
                "actual_abstain": bool(result["abstained"]),
                "abstention_correct": bool(result["abstained"]) == expected_abstain,
                "answer": result["answer"],
                "claims": result.get("claims", []),
                "gold_supported_facts": case.get("gold_supported_facts", []),
                "gold_evidence_ids_present_in_claim_citations": sorted(
                    case_cited
                    & {
                        eid
                        for fact in case.get("gold_supported_facts", [])
                        for eid in fact["evidence_ids"]
                    }
                ),
                "annotation_note": case.get("annotation_note"),
                "latency_ms": round(elapsed, 3),
            }
        )
    gold_count = sum(
        len(fact["evidence_ids"]) for case in cases for fact in case.get("gold_supported_facts", [])
    )
    cited_gold_count = sum(
        len(
            set(fact["evidence_ids"])
            & {ref for claim in row["claims"] for ref in claim.get("evidence_refs", [])}
        )
        for case, row in zip(cases, rows)
        for fact in case.get("gold_supported_facts", [])
    )
    return {
        "metrics": {
            "citation_reference_validity": round(valid_refs / max(1, total_claims), 4),
            "annotated_evidence_id_coverage": round(cited_gold_count / max(1, gold_count), 4),
            "abstention_accuracy": round(abstain_correct / max(1, len(cases)), 4),
            "latency_ms": {"p50": pctl(latencies, 0.5), "p95": pctl(latencies, 0.95)},
        },
        "manual_semantic_support_review": "required; no lexical support rate is reported",
        "annotation_policy": dataset.get("annotation_policy"),
        "per_case": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Run explicitly labelled diagnostic measurements on feature hashing (not neural semantics)",
    )
    parser.add_argument(
        "--retrieval-dataset", type=Path, default=ROOT / "data/evaluation_queries.json"
    )
    parser.add_argument("--rag-dataset", type=Path, default=ROOT / "data/rag_eval_cases.json")
    parser.add_argument(
        "--judgment-pool", type=Path, default=ROOT / "data/retrieval_judgment_pool.json"
    )
    args = parser.parse_args()
    init_db()
    state = warmup()
    if state.get("backend") != "sentence-transformers" and not args.allow_fallback:
        raise SystemExit(
            "Evaluation blocked: active backend is not Sentence Transformers. Install/load the configured model, or pass --allow-fallback for a clearly non-neural diagnostic run."
        )
    if RERANKER_ENABLED is False:
        raise SystemExit(
            "Full comparison requires RERANKER_ENABLED=1 to measure Cross-Encoder candidates as well"
        )
    if not args.judgment_pool.exists():
        raise SystemExit(
            "No pooled qrels file. Run `RERANKER_ENABLED=1 python build_judgment_pool.py`, independently annotate every pooled pair, then set annotation_status=complete."
        )
    pool_data = json.loads(args.judgment_pool.read_text())
    retrieval = json.loads(args.retrieval_dataset.read_text())
    if pool_data.get("pool_version") != "synthetic-retrieval-pool-v2":
        raise SystemExit(
            "Judgment pool is missing the v2 job-context snapshot and annotation rubric; rebuild it with build_judgment_pool.py."
        )
    if pool_data.get("dataset_version") != retrieval.get("dataset_version"):
        raise SystemExit("Judgment pool was built from a different retrieval dataset version")
    if (
        pool_data.get("embedding", {}).get("model") != EMBEDDING_MODEL
        or pool_data.get("embedding", {}).get("revision") != EMBEDDING_REVISION
        or pool_data.get("embedding", {}).get("dimension") != state.get("dimension")
    ):
        raise SystemExit(
            "Judgment pool embedding model/revision differs from the configured pinned model"
        )
    if (
        pool_data.get("reranker", {}).get("model") != RERANKER_MODEL
        or pool_data.get("reranker", {}).get("revision") != RERANKER_REVISION
    ):
        raise SystemExit("Judgment pool reranker model/revision differs from current configuration")
    search_config = pool_data.get("search_configuration", {})
    if (
        search_config.get("weighted_fusion_weights") != _weight_config()
        or search_config.get("candidate_cap") != MAX_SEARCH_CANDIDATES
        or search_config.get("database_backend") != DATABASE_URL.split(":", 1)[0]
    ):
        raise SystemExit(
            "Judgment pool search configuration differs from current evaluation settings"
        )
    if pool_data.get("annotation_status") != "complete":
        raise SystemExit(
            "Retrieval metrics blocked: pooled qrels are pending human grades; no incomplete-judgment metrics will be emitted."
        )
    if pool_data.get("collection", {}).get("depth_per_system", 0) < 10 or not pool_data.get(
        "reranker", {}
    ).get("enabled"):
        raise SystemExit(
            "Judgment pool must contain top-10 candidates from keyword, dense, weighted, RRF and Cross-Encoder systems"
        )
    pooled_by_query = {row["query_id"]: row for row in pool_data.get("queries", [])}
    pooled_judgements = {}
    for query_row in retrieval["queries"]:
        pooled = pooled_by_query.get(query_row["query_id"])
        if not pooled or pooled.get("query") != query_row["query"]:
            raise SystemExit(f"Pooled judgments missing or stale for query {query_row['query_id']}")
        judgments = {}
        for pair in pooled.get("pooled_jobs", []):
            snapshot = pair.get("job_snapshot", {})
            required_snapshot = {
                "location",
                "work_mode",
                "employment_type",
                "experience",
                "skills",
                "description",
            }
            if required_snapshot - set(snapshot):
                raise SystemExit(
                    f"Pooled job snapshot incomplete for {query_row['query_id']} / {pair.get('job_id')}"
                )
            grade = pair.get("grade")
            if (
                not isinstance(grade, int)
                or not 0 <= grade <= 3
                or not pair.get("reviewer_id")
                or not pair.get("review_rationale")
            ):
                raise SystemExit(
                    f"Pooled judgments incomplete for {query_row['query_id']} / {pair.get('job_id')}"
                )
            judgments[pair["job_id"]] = grade
        pooled_judgements[query_row["query_id"]] = judgments
    # Idempotently refresh only fixture IDs; unrelated ingested catalogue rows are untouched.
    upsert_jobs(JOBS, {}, backend_name(), EMBEDDING_REVISION)
    pending = [
        j
        for j in JOBS
        if j["id"] not in existing_job_hashes(JOBS, backend_name(), EMBEDDING_REVISION)
    ]
    for start in range(0, len(pending), 64):
        batch = pending[start : start + 64]
        vectors = embed_many([get_job_text(j) for j in batch])
        upsert_jobs(
            batch, {j["id"]: v for j, v in zip(batch, vectors)}, backend_name(), EMBEDDING_REVISION
        )
    rag_data = json.loads(args.rag_dataset.read_text())
    jobs = get_jobs(limit=10000)
    if {job["id"] for job in jobs} != {job["id"] for job in JOBS}:
        raise SystemExit(
            "Evaluation requires an isolated database containing only the 15 bundled fixture jobs"
        )
    qrows = retrieval["queries"]
    for row in qrows:
        row["judgements"] = pooled_judgements[row["query_id"]]
    all_variants = {
        "keyword_only": [],
        "dense_vector": [],
        "hybrid_weighted": [],
        "hybrid_rrf": [],
        "hybrid_cross_encoder": [],
    }
    latency = {key: [] for key in all_variants}
    cross_encoder_rerank_latency = []
    cross_encoder_end_to_end_latency = []
    per_query = []
    rerank_warmup = warmup_reranker()
    if not reranker_status().get("ready"):
        raise SystemExit(f"Cross-Encoder unavailable: {reranker_status().get('error')}")
    for row in qrows:
        query = row["query"]
        judgements = {key: int(value) for key, value in row["judgements"].items()}
        start = time.perf_counter()
        keyword, _ = retrieve_keyword_candidates(query, {}, 200)
        latency["keyword_only"].append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        query_vector = embed(query)
        dense, _ = retrieve_vector_candidates(
            query_vector, {}, backend_name(), EMBEDDING_REVISION, 200
        )
        dense = sorted(dense, key=lambda item: (-item[1], item[0]["id"]))
        latency["dense_vector"].append((time.perf_counter() - start) * 1000)
        weighted_start = time.perf_counter()
        weighted = search_jobs(query, limit=200, strategy="weighted")
        latency["hybrid_weighted"].append((time.perf_counter() - weighted_start) * 1000)
        start = time.perf_counter()
        cross_encoder_ranked = rerank(query, weighted["results"], top_n=len(weighted["results"]))
        cross_encoder_rerank_latency.append((time.perf_counter() - start) * 1000)
        cross_encoder_end_to_end_latency.append((time.perf_counter() - weighted_start) * 1000)
        start = time.perf_counter()
        rrf = search_jobs(query, limit=200, strategy="rrf")
        latency["hybrid_rrf"].append((time.perf_counter() - start) * 1000)
        lists = {
            "keyword_only": [item[0]["id"] for item in keyword],
            "dense_vector": [item[0]["id"] for item in dense],
            "hybrid_weighted": [job["id"] for job in weighted["results"]],
            "hybrid_rrf": [job["id"] for job in rrf["results"]],
            "hybrid_cross_encoder": [job["id"] for job in cross_encoder_ranked],
        }
        for name, ids in lists.items():
            unjudged_top10 = set(ids[:10]) - set(judgements)
            if unjudged_top10:
                raise SystemExit(
                    f"Pooled qrels omit {name} top-10 for {row['query_id']}: "
                    f"{sorted(unjudged_top10)}; rebuild pool after retrieval/config changes and annotate it."
                )
            all_variants[name].append(ranking_metrics(ids, judgements))
        row_out = {
            "query_id": row["query_id"],
            "query": query,
            "pooled_judged_pairs": len(judgements),
            "judged_positive": sum(value > 0 for value in judgements.values()),
            "judged_negative": sum(value == 0 for value in judgements.values()),
            "results": {},
        }
        for name, ids in lists.items():
            row_out["results"][name] = {
                "top10": ids[:10],
                "metrics": all_variants[name][-1],
            }
        per_query.append(row_out)
    summary = {}
    for name, runs in all_variants.items():
        summary[name] = {
            metric: round(statistics.mean(run[metric] for run in runs), 4) for metric in runs[0]
        }
        latency_field = "latency_ms"
        summary[name][latency_field] = {
            "p50": pctl(latency[name], 0.5),
            "p95": pctl(latency[name], 0.95),
        }
    summary["hybrid_cross_encoder"]["reranking_latency_ms"] = {
        "p50": pctl(cross_encoder_rerank_latency, 0.5),
        "p95": pctl(cross_encoder_rerank_latency, 0.95),
    }
    summary["hybrid_cross_encoder"]["end_to_end_latency_ms"] = {
        "p50": pctl(cross_encoder_end_to_end_latency, 0.5),
        "p95": pctl(cross_encoder_end_to_end_latency, 0.95),
    }
    rag_result = evaluate_rag(rag_data)
    output = {
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "version": retrieval["dataset_version"],
            "type": retrieval["dataset_type"],
            "query_count": len(qrows),
            "job_count": len(jobs),
            "closed_world": False,
            "judgement_method": "pooled top-10 results from keyword, dense, weighted, RRF and Cross-Encoder; every pooled pair grade-checked before evaluation",
            "pool_annotations_complete": True,
            "pool_version": pool_data["pool_version"],
            "pool_depth_per_system": pool_data["collection"]["depth_per_system"],
            "pooled_pairs": sum(len(q["judgements"]) for q in qrows),
            "judgment_pool_version": pool_data["pool_version"],
            "judged_pooled_pairs": sum(len(q["judgements"]) for q in qrows),
            "explicit_zero_judgements": sum(
                v == 0 for q in qrows for v in q["judgements"].values()
            ),
            "limitations": "Small synthetic benchmark. Metrics apply to the judged retrieval pool, not the full job universe; unpooled pairs are unknown, never treated as non-relevant. Relevance grades need independent review.",
        },
        "embedding": {
            "backend": state["backend"],
            "model": EMBEDDING_MODEL if state["backend"] == "sentence-transformers" else None,
            "revision": EMBEDDING_REVISION if state["backend"] == "sentence-transformers" else None,
            "dimension": state["dimension"],
            "is_neural_model": state["backend"] == "sentence-transformers",
        },
        "retrieval_configuration": {
            "fusion_weights": search_jobs("test", limit=1)["results"][0]["ranking_breakdown"][
                "weights"
            ]
            if jobs
            else {},
            "reranker_enabled": RERANKER_ENABLED,
            "reranker_model": RERANKER_MODEL if RERANKER_ENABLED else None,
            "reranker_revision": RERANKER_REVISION if RERANKER_ENABLED else None,
            "reranker_warmup_ms": rerank_warmup.get("warmup_ms"),
            "retrieval_candidate_cap": 200,
            "database_backend": DATABASE_URL.split(":", 1)[0],
        },
        "retrieval_metrics": summary,
        "per_query": per_query,
        "rag": {
            "dataset_version": rag_data["dataset_version"],
            "type": rag_data["dataset_type"],
            **rag_result,
        },
        "claims_policy": "Metrics are measured by this run. Retrieval score is never treated as probability. Fallback runs are diagnostic only.",
    }
    # Persist a DB run and artifacts; machine-readable and human report are both regenerated.
    run_id = __import__("uuid").uuid4().hex
    from app.database import session_scope, EvaluationRun

    with session_scope() as session:
        session.add(
            EvaluationRun(
                id=run_id,
                dataset_version=retrieval["dataset_version"],
                embedding_model=state["backend"]
                + ":"
                + (
                    EMBEDDING_MODEL if state["backend"] == "sentence-transformers" else "non-neural"
                ),
                config_json=json.dumps(output["retrieval_configuration"]),
                results_json=json.dumps(output),
            )
        )
    json_path = ROOT / "EVALUATION_RESULTS.json"
    md_path = ROOT / "EVALUATION_REPORT.md"
    json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# CareerMatch AI evaluation run",
        f"\n- Run: `{run_id}`",
        f"- UTC: `{output['evaluation_date_utc']}`",
        f"- Dataset: `{retrieval['dataset_version']}` / {len(qrows)} queries / {len(jobs)} jobs",
        f"- Embedding backend: `{state['backend']}` (neural={state['backend'] == 'sentence-transformers'})",
        "\n## Retrieval metrics\n",
        "| Variant | Recall@5 | Recall@10 | Precision@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in summary.items():
        if metrics.get("status"):
            lines.append(f"| {name} | — | — | — | — | — | — | — |")
        else:
            latency_metrics = metrics.get("latency_ms", metrics.get("end_to_end_latency_ms", {}))
            lines.append(
                f"| {name} | {metrics['Recall@5']:.4f} | {metrics['Recall@10']:.4f} | {metrics['Precision@10']:.4f} | {metrics['MRR@10']:.4f} | {metrics['nDCG@10']:.4f} | {latency_metrics.get('p50')} | {latency_metrics.get('p95')} |"
            )
    lines += [
        "\n## RAG checks\n",
        f"- Citation reference validity: {rag_result['metrics']['citation_reference_validity']}",
        f"- Annotated evidence-ID coverage: {rag_result['metrics']['annotated_evidence_id_coverage']}",
        f"- Abstention accuracy: {rag_result['metrics']['abstention_accuracy']}",
        "- Semantic claim support: not automatically scored; review the annotated per-case output independently.",
        "\n## Limitations\n",
        output["dataset"]["limitations"],
        "All scores above were generated by this exact run; inspect the per-query judgments and machine-readable JSON. Feature hashing is not neural semantic retrieval and must not be used in portfolio claims about Sentence Transformers.",
    ]
    md_path.write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "run_id": run_id,
                "report": str(json_path),
                "summary": summary,
                "rag": rag_result["metrics"],
                "embedding": output["embedding"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
