"""Regression testing engine comparing a candidate evaluation run against a baseline run."""

from typing import Any


def compare_runs(
    baseline_summary: dict[str, Any],
    baseline_results: list[dict[str, Any]],
    candidate_summary: dict[str, Any],
    candidate_results: list[dict[str, Any]],
    score_drop_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare baseline and candidate evaluation results on identical test cases."""
    metric_keys = [
        ("avg_overall_score", "higher"),
        ("avg_correctness", "higher"),
        ("avg_relevance", "higher"),
        ("avg_faithfulness", "higher"),
        ("citation_compliance_rate", "higher"),
        ("hallucination_rate", "lower"),
        ("guardrail_block_rate", "lower"),
        ("execution_time_ms", "lower"),
    ]

    metric_deltas: dict[str, dict[str, Any]] = {}
    improvements: list[str] = []
    regressions: list[str] = []

    for key, direction in metric_keys:
        base_val = float(baseline_summary.get(key, 0.0))
        cand_val = float(candidate_summary.get(key, 0.0))
        delta = round(cand_val - base_val, 4)

        if abs(delta) < 1e-6:
            winner = "tie"
            trend = "unchanged"
        elif (direction == "higher" and delta > 0) or (direction == "lower" and delta < 0):
            winner = "candidate"
            trend = "improved"
            improvements.append(f"{key}: {base_val:.4f} -> {cand_val:.4f} ({delta:+.4f})")
        else:
            winner = "baseline"
            trend = "regressed"
            if key != "execution_time_ms" or abs(delta) > 50.0:
                regressions.append(f"{key}: {base_val:.4f} -> {cand_val:.4f} ({delta:+.4f})")

        metric_deltas[key] = {
            "baseline": round(base_val, 4),
            "candidate": round(cand_val, 4),
            "delta": delta,
            "better_direction": direction,
            "winner": winner,
            "trend": trend,
        }

    # Per-test comparison by test_id
    base_map = {str(r.get("test_id")): r for r in baseline_results if r.get("test_id")}
    cand_map = {str(r.get("test_id")): r for r in candidate_results if r.get("test_id")}
    common_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))

    newly_failing: list[dict[str, Any]] = []
    newly_passing: list[dict[str, Any]] = []
    new_hallucinations: list[dict[str, Any]] = []
    new_guardrail_failures: list[dict[str, Any]] = []
    score_drops: list[dict[str, Any]] = []
    score_gains: list[dict[str, Any]] = []

    for tid in common_ids:
        b = base_map[tid]
        c = cand_map[tid]
        b_pass = bool(b.get("passed"))
        c_pass = bool(c.get("passed"))
        b_score = float(b.get("overall_score", 0.0))
        c_score = float(c.get("overall_score", 0.0))
        delta = round(c_score - b_score, 4)

        b_halluc = bool(b.get("hallucination_detected", b.get("hallucination", {}).get("hallucination_detected", False)))
        c_halluc = bool(c.get("hallucination_detected", c.get("hallucination", {}).get("hallucination_detected", False)))

        b_guard = b.get("guardrail_status", b.get("guardrails", {}).get("status", "PASS"))
        c_guard = c.get("guardrail_status", c.get("guardrails", {}).get("status", "PASS"))

        if b_pass and not c_pass:
            newly_failing.append({"test_id": tid, "baseline_score": b_score, "candidate_score": c_score, "delta": delta})
        elif not b_pass and c_pass:
            newly_passing.append({"test_id": tid, "baseline_score": b_score, "candidate_score": c_score, "delta": delta})

        if not b_halluc and c_halluc:
            new_hallucinations.append({"test_id": tid, "baseline_score": b_score, "candidate_score": c_score})

        if b_guard == "PASS" and c_guard in {"WARNING", "BLOCK"}:
            new_guardrail_failures.append({"test_id": tid, "baseline_guardrail": b_guard, "candidate_guardrail": c_guard})

        if delta <= -score_drop_threshold:
            score_drops.append({"test_id": tid, "baseline_score": b_score, "candidate_score": c_score, "delta": delta})
        elif delta >= score_drop_threshold:
            score_gains.append({"test_id": tid, "baseline_score": b_score, "candidate_score": c_score, "delta": delta})

    has_regression = bool(
        newly_failing
        or new_hallucinations
        or new_guardrail_failures
        or metric_deltas["avg_overall_score"]["delta"] <= -score_drop_threshold
    )

    return {
        "baseline_run": baseline_summary.get("run_id") or baseline_summary.get("name"),
        "candidate_run": candidate_summary.get("run_id") or candidate_summary.get("name"),
        "common_tests_compared": len(common_ids),
        "has_regression": has_regression,
        "status": "REGRESSION_DETECTED" if has_regression else "NO_REGRESSION",
        "metric_deltas": metric_deltas,
        "improvements": improvements,
        "regressions": regressions,
        "newly_failing_tests": newly_failing,
        "newly_passing_tests": newly_passing,
        "new_hallucinations": new_hallucinations,
        "new_guardrail_failures": new_guardrail_failures,
        "score_drops": score_drops,
        "score_gains": score_gains,
    }
