"""Unit tests for the hallucination detection module."""

from app.core.hallucination import DISCLAIMER, detect_hallucinations


def test_supported_claims_low_risk():
    report = detect_hallucinations(
        generated_answer="Data at rest is encrypted with AES-256. Keys rotate every 90 days.",
        retrieved_context=[
            {"id": "sec_1", "content": "All customer data at rest is encrypted with AES-256. Encryption keys rotate every 90 days."}
        ],
    )
    assert report["total_claims"] == 2
    assert report["supported_claims"] == 2
    assert report["unsupported_claims"] == 0
    assert report["contradictory_claims"] == 0
    assert report["hallucination_risk_score"] == 0.0
    assert report["hallucination_detected"] is False
    assert report["disclaimer"] == DISCLAIMER


def test_unsupported_claim_flagged():
    report = detect_hallucinations(
        generated_answer="Employees get a gym stipend. They also receive free private jets to Tokyo.",
        retrieved_context=[
            {"id": "hr_1", "content": "Employees get an annual gym stipend for wellness."}
        ],
    )
    assert report["total_claims"] == 2
    assert report["unsupported_claims"] >= 1
    assert report["hallucination_risk_score"] > 0.0
    assert report["hallucination_detected"] is True


def test_negation_contradiction_detected():
    report = detect_hallucinations(
        generated_answer="Yes, external USB drives are allowed on engineering laptops.",
        retrieved_context=[
            {"id": "it_1", "content": "External USB drives are forbidden on engineering laptops."}
        ],
    )
    assert report["contradictory_claims"] >= 1
    assert report["hallucination_detected"] is True
    assert report["status"] == "FAIL"


def test_no_context_marks_claims_unsupported():
    report = detect_hallucinations(
        generated_answer="Revenue doubled in Q3 to 40 million dollars.",
        retrieved_context=[],
    )
    assert report["unsupported_claims"] == 1
    assert report["hallucination_detected"] is True
