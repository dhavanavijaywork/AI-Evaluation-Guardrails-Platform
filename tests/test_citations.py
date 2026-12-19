"""Unit tests for the citation validation module."""

from app.core.citation_checker import validate_citations


def test_valid_inline_and_explicit_citations():
    res = validate_citations(
        generated_answer="The limit is 5 MB [doc_1].",
        retrieved_context=[{"id": "doc_1", "source": "spec.md", "content": "Max upload size is 5 MB."}],
        source_citations=["doc_1"],
    )
    assert res["status"] == "PASS"
    assert res["score"] == 1.0
    assert res["invalid_citations"] == []
    assert res["missing_citations"] is False


def test_fabricated_citation_fails():
    res = validate_citations(
        generated_answer="The limit is 5 MB [doc_fake].",
        retrieved_context=[{"id": "doc_real", "source": "spec.md", "content": "Max upload size is 5 MB."}],
        source_citations=["doc_fake"],
    )
    assert res["status"] == "FAIL"
    assert "doc_fake" in res["invalid_citations"]


def test_missing_citation_when_context_exists():
    res = validate_citations(
        generated_answer="The limit is 5 MB.",
        retrieved_context=[{"id": "doc_real", "source": "spec.md", "content": "Max upload size is 5 MB."}],
        source_citations=[],
        require_citations=True,
    )
    assert res["missing_citations"] is True
    assert res["status"] == "FAIL"
    assert res["score"] == 0.0
