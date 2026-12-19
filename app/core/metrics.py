"""Deterministic evaluation metrics inspired by Ragas and DeepEval."""

import re
from typing import Any

from app.core.citation_checker import normalize_context_docs
from app.utils.helpers import (
    NEGATION_WORDS,
    char_ngram_jaccard,
    clamp_score,
    cosine_similarity_bow,
    extract_numbers,
    token_overlap_f1,
    tokenize,
)


def _polarity_conflict(text_a: str, text_b: str) -> bool:
    neg_ext = NEGATION_WORDS | {"zero"}
    # Compare polarity while ignoring leading yes/no mismatches only if the rest matches closely
    wa = set(re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", (text_a or "").lower()))
    wb = set(re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", (text_b or "").lower()))
    na = bool(wa & neg_ext)
    nb = bool(wb & neg_ext)
    if na == nb:
        return False
    # Ignore "never fabricate" / "not fabricated" added as a faithful qualifier when reference says "distinct"
    if "never" in wa and "fabricat" in (text_a or "").lower() and "fabricat" not in (text_b or "").lower():
        return False
    # Only flag polarity conflict if both texts actually talk about the same subject
    return cosine_similarity_bow(text_a, text_b) >= 0.40


def _metric_status(score: float, pass_threshold: float = 0.70, warn_threshold: float = 0.45) -> str:
    if score >= pass_threshold:
        return "PASS"
    if score >= warn_threshold:
        return "WARNING"
    return "FAIL"


def compute_answer_correctness(generated_answer: str, expected_answer: str) -> dict[str, Any]:
    """Compare generated answer against expected answer using lexical + numeric + polarity checks."""
    gen = (generated_answer or "").strip()
    exp = (expected_answer or "").strip()

    if not exp:
        return {
            "score": 0.5,
            "status": "WARNING",
            "explanation": "No expected reference answer supplied; correctness could not be fully scored.",
            "failure_reasons": ["Missing expected answer reference."],
            "method": "deterministic",
        }
    if not gen:
        return {
            "score": 0.0,
            "status": "FAIL",
            "explanation": "Generated answer is empty.",
            "failure_reasons": ["Empty AI response."],
            "method": "deterministic",
        }

    # Exact match fast path (ignoring case & extra whitespace/citations)
    gen_clean = re.sub(r"\[[^\]]{1,40}\]", "", gen).strip()
    if re.sub(r"\s+", " ", gen_clean.lower()) == re.sub(r"\s+", " ", exp.lower()):
        return {
            "score": 1.0,
            "status": "PASS",
            "explanation": "Generated answer matches the expected answer.",
            "failure_reasons": [],
            "method": "deterministic",
        }

    _prec, _rec, f1 = token_overlap_f1(gen_clean, exp)
    cos = cosine_similarity_bow(gen_clean, exp)
    char_sim = char_ngram_jaccard(gen_clean, exp, n=3)
    score = 0.45 * f1 + 0.35 * cos + 0.20 * char_sim

    failure_reasons: list[str] = []
    # Check numeric alignment
    exp_nums = extract_numbers(exp)
    gen_nums = extract_numbers(gen_clean)
    if exp_nums:
        exp_norm = {n.strip("$%") for n in exp_nums}
        gen_norm = {n.strip("$%") for n in gen_nums}
        missing_nums = exp_norm - gen_norm
        wrong_nums = gen_norm - exp_norm
        if missing_nums:
            score *= 0.65
            failure_reasons.append(
                f"Expected numeric value(s) missing or altered: {', '.join(sorted(missing_nums))}"
            )
        if wrong_nums:
            score *= 0.75
            failure_reasons.append(
                f"Unexpected numeric value(s) in answer: {', '.join(sorted(wrong_nums))}"
            )

    if _polarity_conflict(gen_clean, exp):
        score = min(score * 0.4, 0.35)
        failure_reasons.append("Polarity/negation mismatch with expected answer.")

    score = clamp_score(score)
    status = _metric_status(score, pass_threshold=0.65, warn_threshold=0.40)
    if status != "PASS" and not failure_reasons:
        failure_reasons.append(
            f"Low semantic/lexical alignment with expected answer (F1={f1:.2f}, cosine={cos:.2f})."
        )

    explanation = (
        f"Deterministic similarity against expected answer: "
        f"score={score:.2f} (token F1={f1:.2f}, BoW cosine={cos:.2f}, char 3-gram={char_sim:.2f})."
    )
    return {
        "score": score,
        "status": status,
        "explanation": explanation,
        "failure_reasons": failure_reasons,
        "method": "deterministic",
    }


def compute_relevance(question: str, generated_answer: str) -> dict[str, Any]:
    """Determine whether the generated answer directly addresses the user question."""
    q = (question or "").strip()
    gen = (generated_answer or "").strip()

    if not gen:
        return {
            "score": 0.0,
            "status": "FAIL",
            "explanation": "Generated answer is empty and cannot address the question.",
            "failure_reasons": ["Empty AI response."],
            "method": "deterministic",
        }
    if not q:
        return {
            "score": 0.5,
            "status": "WARNING",
            "explanation": "Question is empty; relevance cannot be computed reliably.",
            "failure_reasons": ["Empty user question."],
            "method": "deterministic",
        }

    gen_clean = re.sub(r"\[[^\]]{1,40}\]", "", gen).strip()
    q_toks = set(tokenize(q))
    a_toks = set(tokenize(gen_clean))

    # Yes/No questions may legitimately have short answers
    lower_q = q.lower()
    is_yes_no = lower_q.startswith(
        ("is ", "are ", "can ", "does ", "do ", "did ", "will ", "should ", "has ", "have ")
    )
    starts_yes_no = gen_clean.lower().startswith(("yes", "no", "true", "false"))

    overlap = len(q_toks & a_toks) / len(q_toks) if q_toks else 0.0
    cos = cosine_similarity_bow(q, gen_clean)
    char_sim = char_ngram_jaccard(q, gen_clean, n=3)

    score = 0.55 * overlap + 0.30 * cos + 0.15 * char_sim
    # Slightly boost concise valid answers that reuse question framing
    if overlap >= 0.5:
        score = max(score, 0.72 + 0.25 * overlap)
    if is_yes_no and starts_yes_no:
        score = max(score, 0.78)

    # Penalize severe brevity unless yes/no
    if len(gen_clean.split()) < 3 and not (is_yes_no and starts_yes_no):
        score *= 0.6

    # Penalize obvious off-topic boilerplate
    failure_reasons: list[str] = []
    if score < 0.35:
        failure_reasons.append(
            "Answer shares very little topical overlap with the user question (possible off-topic response)."
        )
    elif score < 0.55:
        failure_reasons.append("Answer only partially addresses the key concepts in the question.")

    score = clamp_score(score)
    status = _metric_status(score, pass_threshold=0.60, warn_threshold=0.35)
    explanation = (
        f"Question-answer topical alignment: score={score:.2f} "
        f"(question keyword coverage={overlap:.2f}, cosine={cos:.2f})."
    )
    return {
        "score": score,
        "status": status,
        "explanation": explanation,
        "failure_reasons": failure_reasons,
        "method": "deterministic",
    }


def compute_faithfulness(hallucination_report: dict[str, Any]) -> dict[str, Any]:
    """Derive grounded faithfulness score directly from claim-level hallucination analysis."""
    total = int(hallucination_report.get("total_claims", 0))
    supported = int(hallucination_report.get("supported_claims", 0))
    unsupported = int(hallucination_report.get("unsupported_claims", 0))
    contradictory = int(hallucination_report.get("contradictory_claims", 0))
    risk = float(hallucination_report.get("hallucination_risk_score", 0.0))

    if total == 0:
        return {
            "score": 0.0,
            "status": "FAIL",
            "explanation": "No verifiable claims present in the response.",
            "failure_reasons": ["Empty or non-substantive response."],
            "method": "deterministic",
        }

    score = clamp_score(1.0 - risk)
    failure_reasons: list[str] = []
    if contradictory > 0:
        failure_reasons.append(f"{contradictory} claim(s) contradict the retrieved context.")
    if unsupported > 0:
        failure_reasons.append(f"{unsupported} claim(s) are unsupported by the retrieved context.")

    status = _metric_status(score, pass_threshold=0.75, warn_threshold=0.50)
    explanation = (
        f"{supported}/{total} extracted claim(s) are grounded in the supplied context "
        f"(faithfulness={score:.2f}, estimated hallucination risk={risk:.2f})."
    )
    return {
        "score": score,
        "status": status,
        "explanation": explanation,
        "failure_reasons": failure_reasons,
        "method": "deterministic",
    }


def compute_context_relevance(question: str, retrieved_context: list[Any]) -> dict[str, Any]:
    """Check whether the supplied context documents are useful for answering the question."""
    docs = normalize_context_docs(retrieved_context)
    if not docs:
        return {
            "score": 0.0,
            "status": "FAIL",
            "explanation": "No retrieved context documents were supplied.",
            "failure_reasons": ["Empty retrieved context."],
            "method": "deterministic",
        }
    q_toks = set(tokenize(question or ""))
    if not q_toks:
        return {
            "score": 0.5,
            "status": "WARNING",
            "explanation": "Question is empty; context relevance cannot be measured.",
            "failure_reasons": ["Empty question."],
            "method": "deterministic",
        }

    doc_scores: list[float] = []
    combined_toks: set[str] = set()
    for d in docs:
        dt = set(tokenize(d["content"]))
        combined_toks |= dt
        if not dt:
            doc_scores.append(0.0)
            continue
        doc_scores.append(len(q_toks & dt) / len(q_toks))

    combined_recall = len(q_toks & combined_toks) / len(q_toks)
    avg_doc_recall = sum(doc_scores) / len(doc_scores)
    best_doc_recall = max(doc_scores)

    score = clamp_score(0.55 * combined_recall + 0.30 * best_doc_recall + 0.15 * avg_doc_recall)
    if combined_recall >= 0.75:
        score = max(score, 0.80)

    failure_reasons: list[str] = []
    if score < 0.45:
        failure_reasons.append(
            "Retrieved context documents cover very few keywords from the question."
        )
    elif score < 0.65:
        failure_reasons.append("Retrieved context only partially covers the question terms.")

    status = _metric_status(score, pass_threshold=0.65, warn_threshold=0.40)
    explanation = (
        f"Across {len(docs)} context document(s), combined question coverage is "
        f"{combined_recall:.2f} (best doc={best_doc_recall:.2f})."
    )
    return {
        "score": score,
        "status": status,
        "explanation": explanation,
        "failure_reasons": failure_reasons,
        "method": "deterministic",
    }


def compute_response_completeness(generated_answer: str, expected_answer: str) -> dict[str, Any]:
    """Check whether the generated answer covers all key points of the expected answer."""
    gen = (generated_answer or "").strip()
    exp = (expected_answer or "").strip()

    if not exp:
        return {
            "score": 0.5,
            "status": "WARNING",
            "explanation": "No expected answer supplied; completeness cannot be verified.",
            "failure_reasons": ["Missing expected answer reference."],
            "method": "deterministic",
        }
    if not gen:
        return {
            "score": 0.0,
            "status": "FAIL",
            "explanation": "Generated answer is empty.",
            "failure_reasons": ["Empty AI response."],
            "method": "deterministic",
        }

    gen_clean = re.sub(r"\[[^\]]{1,40}\]", "", gen).strip()
    _prec, recall, _f1 = token_overlap_f1(gen_clean, exp)
    exp_toks = set(tokenize(exp))
    gen_toks = set(tokenize(gen_clean))
    unique_recall = len(exp_toks & gen_toks) / len(exp_toks) if exp_toks else 1.0
    missing_terms = sorted(exp_toks - gen_toks)[:6]

    score = 0.50 * recall + 0.50 * unique_recall
    exp_nums = set(extract_numbers(exp))
    gen_nums = set(extract_numbers(gen_clean))
    missing_nums = exp_nums - gen_nums
    failure_reasons: list[str] = []
    if missing_nums:
        score *= 0.75
        failure_reasons.append(f"Missing expected numeric details: {', '.join(sorted(missing_nums))}")
    if missing_terms and score < 0.75:
        failure_reasons.append(f"Missing key concepts: {', '.join(missing_terms)}")

    score = clamp_score(score)
    status = _metric_status(score, pass_threshold=0.65, warn_threshold=0.40)
    explanation = (
        f"Answer covers {unique_recall * 100:.0f}% of unique expected-answer terms "
        f"(token recall={recall:.2f})."
    )
    return {
        "score": score,
        "status": status,
        "explanation": explanation,
        "failure_reasons": failure_reasons,
        "method": "deterministic",
    }
