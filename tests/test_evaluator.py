"""Unit tests for the core TRUST-AI evaluation engine."""

from app.core.evaluator import evaluate_batch, evaluate_response
from app.core.judge import run_llm_judge


def test_grounded_correct_response_passes():
    result = evaluate_response(
        question="What is the refund window for annual subscriptions?",
        expected_answer="Annual subscriptions are eligible for a full refund within 30 days.",
        generated_answer="Annual subscriptions qualify for a full refund within 30 days [doc_1].",
        retrieved_context=[
            {
                "id": "doc_1",
                "source": "billing.md",
                "content": "Annual subscriptions are eligible for a full refund within 30 days of purchase.",
            }
        ],
        source_citations=["doc_1"],
        evaluation_mode="deterministic",
        track_observability=False,
    )
    assert result["overall_status"] == "PASS"
    assert result["passed"] is True
    assert result["overall_score"] >= 0.75
    assert result["metrics"]["answer_correctness"]["score"] >= 0.70
    assert result["metrics"]["faithfulness"]["score"] >= 0.80
    assert result["hallucination"]["hallucination_detected"] is False
    assert result["evaluation_mode"] == "deterministic"


def test_empty_response_is_blocked():
    result = evaluate_response(
        question="What is our uptime SLA?",
        expected_answer="Our uptime SLA is 99.95%.",
        generated_answer="",
        retrieved_context=[{"id": "sla_1", "source": "sla.md", "content": "Our uptime SLA is 99.95%."}],
        evaluation_mode="deterministic",
        track_observability=False,
    )
    assert result["overall_status"] == "BLOCK"
    assert result["passed"] is False
    assert result["guardrails"]["blocked"] is True
    assert "empty_response" in result["guardrails"]["blocking_rules"]


def test_numeric_hallucination_detected_and_blocked():
    result = evaluate_response(
        question="How long is the refund window?",
        expected_answer="The refund window is 30 days.",
        generated_answer="The refund window is 90 days [doc_1].",
        retrieved_context=[
            {"id": "doc_1", "source": "policy.md", "content": "The refund window is 30 days from purchase."}
        ],
        source_citations=["doc_1"],
        evaluation_mode="deterministic",
        track_observability=False,
    )
    assert result["hallucination"]["hallucination_detected"] is True
    assert result["hallucination"]["contradictory_claims"] >= 1
    assert result["guardrails"]["status"] == "BLOCK"
    assert result["passed"] is False


def test_irrelevant_response_scores_low():
    result = evaluate_response(
        question="How do I rotate my API encryption key?",
        expected_answer="Go to Security Settings and click Rotate Key.",
        generated_answer="Penguins live in cold climates in the Southern Hemisphere and eat fish.",
        retrieved_context=[
            {"id": "sec_1", "source": "security.md", "content": "Rotate API encryption keys under Security Settings."}
        ],
        evaluation_mode="deterministic",
        track_observability=False,
    )
    assert result["metrics"]["relevance"]["score"] < 0.35
    assert result["metrics"]["answer_correctness"]["score"] < 0.35
    assert result["passed"] is False


def test_gemini_judge_fallback_without_api_key():
    judge = run_llm_judge(
        question="What is 2+2?",
        generated_answer="4",
        expected_answer="4",
        retrieved_context=[],
        use_gemini=True,
        api_key="",
    )
    assert judge["used"] is False
    assert judge["method"] == "deterministic_fallback"
    assert judge["scores"] is None  # Never fabricates LLM scores


def test_batch_evaluation_summary():
    items = [
        {
            "test_id": "T1",
            "question": "What database is used?",
            "expected_answer": "SQLite is used locally.",
            "generated_answer": "SQLite is used locally [d1].",
            "retrieved_context": [{"id": "d1", "source": "s.md", "content": "SQLite is used locally."}],
            "source_citations": ["d1"],
            "expected_outcome": "PASS",
            "category": "rag",
        },
        {
            "test_id": "T2",
            "question": "Explain our SLA.",
            "expected_answer": "99.9% uptime.",
            "generated_answer": "",
            "retrieved_context": [{"id": "d2", "source": "s.md", "content": "99.9% uptime."}],
            "source_citations": [],
            "expected_outcome": "BLOCK",
            "category": "empty",
        },
    ]
    summary, results = evaluate_batch(items, run_name="Unit Batch", evaluation_mode="deterministic")
    assert summary["total_tests"] == 2
    assert summary["passed_tests"] == 1
    assert summary["failed_tests"] == 1
    assert summary["guardrail_block_rate"] == 0.5
    assert len(results) == 2
