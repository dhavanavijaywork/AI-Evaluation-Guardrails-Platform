"""Main TRUST-AI evaluation engine orchestrating metrics, hallucination, citations, guardrails, and judge."""

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from app.config import get_settings
from app.core.citation_checker import normalize_context_docs, validate_citations
from app.core.guardrails import run_guardrails
from app.core.hallucination import detect_hallucinations
from app.core.judge import run_llm_judge
from app.core.metrics import (
    compute_answer_correctness,
    compute_context_relevance,
    compute_faithfulness,
    compute_relevance,
    compute_response_completeness,
)
from app.integrations.langfuse_client import get_tracker
from app.utils.helpers import clamp_score

METRIC_WEIGHTS: dict[str, float] = {
    "answer_correctness": 0.25,
    "relevance": 0.15,
    "faithfulness": 0.25,
    "context_relevance": 0.10,
    "citation_validation": 0.10,
    "response_completeness": 0.15,
}


def evaluate_response(
    question: str,
    generated_answer: str,
    expected_answer: str = "",
    retrieved_context: list[Any] | None = None,
    source_citations: list[str] | None = None,
    test_id: str | None = None,
    category: str = "ad-hoc",
    expected_outcome: str = "",
    evaluation_mode: str | None = None,
    model_config_name: str = "deterministic-default",
    guardrail_rules: dict[str, Any] | None = None,
    expected_format: str | None = None,
    track_observability: bool = True,
) -> dict[str, Any]:
    """Run full end-to-end evaluation on a single AI response."""
    start = time.perf_counter()
    settings = get_settings()
    eval_id = f"eval_{uuid.uuid4().hex[:12]}"
    ctx_docs = normalize_context_docs(retrieved_context or [])

    requested_mode = (evaluation_mode or settings.effective_evaluation_mode).lower()
    use_gemini = requested_mode == "gemini" or (
        requested_mode == "auto" and settings.gemini_configured
    )

    # 1. Deterministic metrics & verification
    hallucination_report = detect_hallucinations(
        generated_answer=generated_answer,
        retrieved_context=ctx_docs,
        expected_answer=expected_answer,
    )
    citation_report = validate_citations(
        generated_answer=generated_answer,
        retrieved_context=ctx_docs,
        source_citations=source_citations,
        require_citations=bool(ctx_docs),
    )

    correctness = compute_answer_correctness(generated_answer, expected_answer)
    relevance = compute_relevance(question, generated_answer)
    faithfulness = compute_faithfulness(hallucination_report)
    context_relevance = compute_context_relevance(question, ctx_docs)
    completeness = compute_response_completeness(generated_answer, expected_answer)

    # 2. Optional Gemini LLM-as-a-judge (never fabricates LLM scores)
    judge_report = run_llm_judge(
        question=question,
        generated_answer=generated_answer,
        expected_answer=expected_answer,
        retrieved_context=ctx_docs,
        use_gemini=use_gemini,
    )

    active_mode = "gemini" if judge_report.get("used") else "deterministic"

    # Keep heuristic scores distinct from LLM-judge scores!
    metrics: dict[str, dict[str, Any]] = {
        "answer_correctness": {**correctness, "heuristic_score": correctness["score"]},
        "relevance": {**relevance, "heuristic_score": relevance["score"]},
        "faithfulness": {**faithfulness, "heuristic_score": faithfulness["score"]},
        "context_relevance": context_relevance,
        "citation_validation": {
            "score": citation_report["score"],
            "status": citation_report["status"],
            "explanation": citation_report["explanation"],
            "failure_reasons": citation_report["failure_reasons"],
            "method": "deterministic",
        },
        "response_completeness": completeness,
    }

    if judge_report.get("used") and judge_report.get("scores"):
        js = judge_report["scores"]
        metrics["answer_correctness"]["llm_judge_score"] = clamp_score(js["correctness_score"])
        metrics["answer_correctness"]["llm_judge_explanation"] = js["correctness_explanation"]
        metrics["relevance"]["llm_judge_score"] = clamp_score(js["relevance_score"])
        metrics["relevance"]["llm_judge_explanation"] = js["relevance_explanation"]
        metrics["faithfulness"]["llm_judge_score"] = clamp_score(js["faithfulness_score"])
        metrics["faithfulness"]["llm_judge_explanation"] = js["faithfulness_explanation"]

    # 3. Guardrails execution
    guardrail_report = run_guardrails(
        question=question,
        generated_answer=generated_answer,
        retrieved_context=ctx_docs,
        relevance_score=relevance["score"],
        hallucination_report=hallucination_report,
        citation_report=citation_report,
        custom_rules=guardrail_rules,
        expected_format=expected_format,
    )

    # 4. Aggregate weighted score (explicitly based on active heuristic scores unless LLM judge returned)
    weighted_sum = 0.0
    for key, weight in METRIC_WEIGHTS.items():
        m = metrics[key]
        if active_mode == "gemini" and "llm_judge_score" in m:
            s = 0.4 * float(m["heuristic_score"]) + 0.6 * float(m["llm_judge_score"])
        else:
            s = float(m["score"])
        weighted_sum += s * weight
    overall_score = clamp_score(weighted_sum)

    # Determine overall status
    if guardrail_report["blocked"]:
        overall_status = "BLOCK"
        passed = False
    elif (
        overall_score >= 0.68
        and not hallucination_report["hallucination_detected"]
        and metrics["answer_correctness"]["score"] >= 0.55
    ):
        overall_status = "PASS" if guardrail_report["status"] == "PASS" else "WARNING"
        passed = True
    elif overall_score >= 0.50 and hallucination_report["contradictory_claims"] == 0:
        overall_status = "WARNING"
        passed = False
    else:
        overall_status = "FAIL"
        passed = False

    # Collect top-level failure reasons clearly
    failure_reasons: list[str] = []
    for key, m in metrics.items():
        for reason in m.get("failure_reasons", []):
            failure_reasons.append(f"[{key}] {reason}")
    for check in guardrail_report.get("checks", []):
        if not check["passed"]:
            failure_reasons.append(f"[guardrail:{check['rule']}] {check['detail']}")

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    result: dict[str, Any] = {
        "evaluation_id": eval_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "test_id": test_id,
        "category": category,
        "expected_outcome": expected_outcome,
        "model_config_name": model_config_name,
        "evaluation_mode": active_mode,
        "requested_mode": requested_mode,
        "question": question,
        "expected_answer": expected_answer,
        "generated_answer": generated_answer,
        "retrieved_context": ctx_docs,
        "source_citations": source_citations or [],
        "overall_score": overall_score,
        "overall_status": overall_status,
        "passed": passed,
        "metrics": metrics,
        "hallucination": hallucination_report,
        "citation_validation": citation_report,
        "guardrails": guardrail_report,
        "llm_judge": judge_report,
        "failure_reasons": failure_reasons,
        "execution_time_ms": elapsed_ms,
    }

    if track_observability:
        get_tracker().log_evaluation(result)

    return result


def evaluate_batch(
    items: list[dict[str, Any]],
    run_name: str = "Batch Evaluation",
    dataset_name: str = "",
    evaluation_mode: str | None = None,
    model_config_name: str = "deterministic-default",
    guardrail_rules: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute evaluation suite across multiple test cases and compute summary KPIs."""
    start = time.perf_counter()
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    results: list[dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        res = evaluate_response(
            question=str(item.get("question", "")),
            generated_answer=str(item.get("generated_answer", "")),
            expected_answer=str(item.get("expected_answer", "")),
            retrieved_context=item.get("retrieved_context", []),
            source_citations=item.get("source_citations", []),
            test_id=str(item.get("test_id") or f"TC-{idx:03d}"),
            category=str(item.get("category") or "general"),
            expected_outcome=str(item.get("expected_outcome") or ""),
            evaluation_mode=evaluation_mode,
            model_config_name=model_config_name,
            guardrail_rules=guardrail_rules,
            expected_format=item.get("metadata", {}).get("expected_format")
            if isinstance(item.get("metadata"), dict)
            else None,
            track_observability=False,
        )
        results.append(res)

    total = len(results)
    if total == 0:
        summary = {
            "run_id": run_id,
            "name": run_name,
            "dataset_name": dataset_name,
            "model_config_name": model_config_name,
            "evaluation_mode": evaluation_mode or get_settings().effective_evaluation_mode,
            "total_tests": 0,
            "passed_tests": 0,
            "failed_tests": 0,
            "avg_overall_score": 0.0,
            "avg_correctness": 0.0,
            "avg_relevance": 0.0,
            "avg_faithfulness": 0.0,
            "hallucination_rate": 0.0,
            "guardrail_block_rate": 0.0,
            "guardrail_detection_rate": 0.0,
            "citation_compliance_rate": 0.0,
            "outcome_match_rate": 0.0,
            "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
        }
        return summary, results

    passed_tests = sum(1 for r in results if r["passed"])
    failed_tests = total - passed_tests
    avg_overall = sum(r["overall_score"] for r in results) / total
    avg_corr = sum(r["metrics"]["answer_correctness"]["score"] for r in results) / total
    avg_rel = sum(r["metrics"]["relevance"]["score"] for r in results) / total
    avg_faith = sum(r["metrics"]["faithfulness"]["score"] for r in results) / total
    avg_cit = sum(r["metrics"]["citation_validation"]["score"] for r in results) / total
    halluc_rate = sum(1 for r in results if r["hallucination"]["hallucination_detected"]) / total
    block_rate = sum(1 for r in results if r["guardrails"]["blocked"]) / total
    detect_rate = sum(1 for r in results if r["guardrails"]["status"] != "PASS") / total

    # Outcome agreement vs expected_outcome labels when provided
    labeled = [r for r in results if r.get("expected_outcome")]
    if labeled:
        matched = 0
        for r in labeled:
            exp = r["expected_outcome"].upper()
            actual = r["overall_status"].upper()
            if exp == actual or exp in {"FAIL", "BLOCK"} and actual in {"FAIL", "BLOCK", "WARNING"} or exp == "WARNING" and actual in {"WARNING", "FAIL", "BLOCK"}:
                matched += 1
        outcome_match_rate = matched / len(labeled)
    else:
        outcome_match_rate = 0.0

    # Derive effective mode across results
    used_modes = {r["evaluation_mode"] for r in results}
    effective_mode = "gemini" if used_modes == {"gemini"} else ("mixed" if len(used_modes) > 1 else "deterministic")

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    summary = {
        "run_id": run_id,
        "name": run_name,
        "dataset_name": dataset_name,
        "model_config_name": model_config_name,
        "evaluation_mode": effective_mode,
        "total_tests": total,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "avg_overall_score": clamp_score(avg_overall),
        "avg_correctness": clamp_score(avg_corr),
        "avg_relevance": clamp_score(avg_rel),
        "avg_faithfulness": clamp_score(avg_faith),
        "hallucination_rate": clamp_score(halluc_rate),
        "guardrail_block_rate": clamp_score(block_rate),
        "guardrail_detection_rate": clamp_score(detect_rate),
        "citation_compliance_rate": clamp_score(avg_cit),
        "outcome_match_rate": clamp_score(outcome_match_rate),
        "execution_time_ms": elapsed_ms,
    }
    return summary, results
