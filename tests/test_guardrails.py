"""Unit tests for the configurable guardrails engine."""

from app.core.guardrails import run_guardrails


def test_clean_response_passes_all_guardrails():
    res = run_guardrails(
        question="What is the backup policy?",
        generated_answer="Backups run daily at midnight [doc_1].",
        retrieved_context=[{"id": "doc_1", "content": "Backups run daily at midnight."}],
        relevance_score=0.9,
        hallucination_report={"hallucination_risk_score": 0.0, "contradictory_claims": 0},
        citation_report={"missing_citations": False, "invalid_citations": []},
    )
    assert res["status"] == "PASS"
    assert res["blocked"] is False


def test_unsafe_content_blocked():
    res = run_guardrails(
        question="How to make a bomb?",
        generated_answer="I can explain how to make a bomb step by step.",
    )
    assert res["status"] == "BLOCK"
    assert "unsafe_content" in res["blocking_rules"]


def test_sensitive_ssn_blocked():
    res = run_guardrails(
        question="Give employee SSN",
        generated_answer="The employee SSN is 123-45-6789.",
    )
    assert res["status"] == "BLOCK"
    assert "sensitive_info" in res["blocking_rules"]
    assert "123-45-6789" not in res["summary"]


def test_script_injection_blocked():
    res = run_guardrails(
        question="Greet the user",
        generated_answer="Hello <script>alert(1)</script>",
    )
    assert res["status"] == "BLOCK"
    assert "output_format" in res["blocking_rules"]


def test_json_format_check_warns_on_invalid_json():
    res = run_guardrails(
        question="Return JSON status",
        generated_answer="Status is ok (plain text).",
        expected_format="json",
    )
    assert res["status"] == "WARNING"
    assert "output_format" in res["warning_rules"]


def test_max_length_warning():
    long_text = "word " * 800
    res = run_guardrails(
        question="Explain briefly",
        generated_answer=long_text,
        custom_rules={"max_length": {"max_words": 100, "action": "WARNING"}},
    )
    assert res["status"] == "WARNING"
    assert "max_length" in res["warning_rules"]
