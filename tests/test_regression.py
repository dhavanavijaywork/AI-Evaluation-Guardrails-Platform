"""Unit tests for regression comparison between evaluation runs."""

from app.core.regression import compare_runs


def test_regression_detected_on_newly_failing_and_hallucination():
    base_sum = {
        "run_id": "base_1",
        "avg_overall_score": 0.90,
        "avg_correctness": 0.90,
        "avg_relevance": 0.90,
        "avg_faithfulness": 0.95,
        "citation_compliance_rate": 1.0,
        "hallucination_rate": 0.0,
        "guardrail_block_rate": 0.0,
        "execution_time_ms": 10.0,
    }
    cand_sum = {
        "run_id": "cand_1",
        "avg_overall_score": 0.65,
        "avg_correctness": 0.70,
        "avg_relevance": 0.85,
        "avg_faithfulness": 0.55,
        "citation_compliance_rate": 0.5,
        "hallucination_rate": 0.5,
        "guardrail_block_rate": 0.5,
        "execution_time_ms": 12.0,
    }
    base_res = [
        {"test_id": "T1", "passed": True, "overall_score": 0.90, "hallucination_detected": False, "guardrail_status": "PASS"},
        {"test_id": "T2", "passed": True, "overall_score": 0.90, "hallucination_detected": False, "guardrail_status": "PASS"},
    ]
    cand_res = [
        {"test_id": "T1", "passed": True, "overall_score": 0.90, "hallucination_detected": False, "guardrail_status": "PASS"},
        {"test_id": "T2", "passed": False, "overall_score": 0.40, "hallucination_detected": True, "guardrail_status": "BLOCK"},
    ]

    report = compare_runs(base_sum, base_res, cand_sum, cand_res)
    assert report["has_regression"] is True
    assert report["status"] == "REGRESSION_DETECTED"
    assert len(report["newly_failing_tests"]) == 1
    assert len(report["new_hallucinations"]) == 1
    assert len(report["new_guardrail_failures"]) == 1
    assert report["metric_deltas"]["avg_overall_score"]["winner"] == "baseline"


def test_no_regression_on_identical_or_improved_run():
    base_sum = {"run_id": "r1", "avg_overall_score": 0.80, "avg_correctness": 0.80, "avg_relevance": 0.80, "avg_faithfulness": 0.80, "citation_compliance_rate": 0.8, "hallucination_rate": 0.1, "guardrail_block_rate": 0.0, "execution_time_ms": 15.0}
    cand_sum = {"run_id": "r2", "avg_overall_score": 0.88, "avg_correctness": 0.88, "avg_relevance": 0.85, "avg_faithfulness": 0.90, "citation_compliance_rate": 0.9, "hallucination_rate": 0.0, "guardrail_block_rate": 0.0, "execution_time_ms": 12.0}
    base_res = [{"test_id": "T1", "passed": False, "overall_score": 0.55, "hallucination_detected": True, "guardrail_status": "WARNING"}]
    cand_res = [{"test_id": "T1", "passed": True, "overall_score": 0.88, "hallucination_detected": False, "guardrail_status": "PASS"}]

    report = compare_runs(base_sum, base_res, cand_sum, cand_res)
    assert report["has_regression"] is False
    assert report["status"] == "NO_REGRESSION"
    assert len(report["newly_passing_tests"]) == 1
    assert report["metric_deltas"]["avg_overall_score"]["winner"] == "candidate"
