"""Dedicated hallucination detection engine (deterministic claim-level verification)."""

import re
from typing import Any

from app.core.citation_checker import normalize_context_docs
from app.utils.helpers import (
    NEGATION_WORDS,
    clamp_score,
    extract_numbers,
    split_sentences,
    tokenize,
)

DISCLAIMER = (
    "Automated hallucination detection provides an estimated risk score based on "
    "claim-to-context verification. It is not guaranteed proof of factual correctness."
)

ANTONYM_PAIRS: list[tuple[set[str], set[str]]] = [
    ({"increase", "increas", "rise", "rose", "grow", "grew", "higher", "more", "expand"},
     {"decrease", "decreas", "fall", "fell", "drop", "lower", "less", "shrink", "reduc"}),
    ({"allow", "permit", "enabl", "support", "accept", "approve", "approv", "authorized"},
     {"deny", "denied", "forbid", "forbidden", "prohibit", "prohibited", "disabl", "disabled",
      "reject", "rejected", "block", "blocked", "ban", "banned", "disallow", "disallowed", "unauthorized"}),
    ({"true", "correct", "valid", "accurate", "accurat", "present", "includ"},
     {"false", "incorrect", "invalid", "inaccurate", "inaccurat", "absent", "exclud"}),
    ({"free", "complimentary", "gratis"},
     {"paid", "fee", "costly", "charged", "subscription"}),
    ({"before", "prior", "earlier"},
     {"after", "later", "subsequent", "following"}),
    ({"always", "every", "all", "mandatory", "required", "requir"},
     {"never", "none", "optional", "exempt"}),
    ({"encrypt", "encrypted", "secure", "secur", "protected"},
     {"unencrypt", "unencrypted", "plaintext", "unsecure", "unprotected", "exposed"}),
]

UPPER_BOUND_NEGATION_RE = re.compile(
    r"\b(?:must\s+not\s+exceed|not\s+exceed|no\s+more\s+than|not\s+more\s+than|cannot\s+exceed)\b",
    re.IGNORECASE,
)


def _has_negation(text: str) -> bool:
    # Phrases like "must not exceed 5 MB" express a maximum bound, not a negative claim polarity.
    cleaned = UPPER_BOUND_NEGATION_RE.sub("maximum", text)
    words = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", cleaned.lower())
    return any(w in NEGATION_WORDS for w in words)


def _strip_citation_tags(text: str) -> str:
    cleaned = re.sub(r"\[[^\]]{1,40}\]", "", text).strip()
    # Strip leading conversational yes/no prefixes when checking factual grounding
    cleaned = re.sub(r"^(?:yes|no|sure|indeed|certainly)\s*,\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _detect_antonym_conflict(claim_tokens: set[str], ctx_tokens: set[str]) -> str | None:
    for group_a, group_b in ANTONYM_PAIRS:
        claim_a = claim_tokens & group_a
        claim_b = claim_tokens & group_b
        ctx_a = ctx_tokens & group_a
        ctx_b = ctx_tokens & group_b
        if claim_a and ctx_b and not (claim_b or ctx_a):
            return f"claim uses '{sorted(claim_a)[0]}' while context uses '{sorted(ctx_b)[0]}'"
        if claim_b and ctx_a and not (claim_a or ctx_b):
            return f"claim uses '{sorted(claim_b)[0]}' while context uses '{sorted(ctx_a)[0]}'"
    return None


def _numeric_mismatch(claim_text: str, ctx_text: str) -> list[str]:
    """Return numeric values present in the claim that do not appear in the matched context."""
    claim_nums = extract_numbers(claim_text)
    if not claim_nums:
        return []
    ctx_nums = set(extract_numbers(ctx_text))
    # Also match normalized raw digits (e.g., "30" vs "30%")
    ctx_raw = {n.strip("$%") for n in ctx_nums}
    missing = []
    for num in claim_nums:
        if num not in ctx_nums and num.strip("$%") not in ctx_raw:
            missing.append(num)
    return missing


def _is_meta_refusal(claim: str) -> bool:
    lower = claim.lower()
    phrases = (
        "based on the provided context",
        "the context does not",
        "not mentioned in the context",
        "i cannot answer",
        "i do not have enough information",
        "no information provided",
        "insufficient context",
        "according to the context",
    )
    return any(p in lower for p in phrases)


def _best_context_match(
    claim: str, context_sentences: list[tuple[str, str, set[str]]]
) -> tuple[str, str, float, set[str]]:
    """Find the most relevant context sentence for a given claim."""
    claim_toks = set(tokenize(_strip_citation_tags(claim)))
    if not claim_toks or not context_sentences:
        return "", "", 0.0, set()

    best_doc = ""
    best_sent = ""
    best_score = 0.0
    best_toks: set[str] = set()
    for doc_id, sent, sent_toks in context_sentences:
        if not sent_toks:
            continue
        overlap = len(claim_toks & sent_toks)
        if overlap == 0:
            continue
        # Recall from the claim side measures whether the claim's concepts exist in context
        recall = overlap / len(claim_toks)
        # Jaccard mildly breaks ties toward tighter matches
        jaccard = overlap / len(claim_toks | sent_toks)
        score = 0.78 * recall + 0.22 * jaccard
        if score > best_score:
            best_score = score
            best_doc = doc_id
            best_sent = sent
            best_toks = sent_toks
    return best_doc, best_sent, best_score, best_toks


def detect_hallucinations(
    generated_answer: str,
    retrieved_context: list[Any],
    expected_answer: str = "",
) -> dict[str, Any]:
    """Split generated answer into claims and evaluate grounding against retrieved context."""
    docs = normalize_context_docs(retrieved_context)
    cleaned_answer = (generated_answer or "").strip()

    if not cleaned_answer:
        return {
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "contradictory_claims": 0,
            "hallucination_risk_score": 0.0,
            "hallucination_detected": False,
            "status": "WARNING",
            "explanation": "No answer text provided to verify for hallucinations.",
            "claims": [],
            "disclaimer": DISCLAIMER,
            "method": "deterministic",
        }

    claims = split_sentences(cleaned_answer)
    if not claims:
        claims = [cleaned_answer]

    if not docs:
        # No context supplied — cannot verify claims against context
        return {
            "total_claims": len(claims),
            "supported_claims": 0,
            "unsupported_claims": len(claims),
            "contradictory_claims": 0,
            "hallucination_risk_score": 0.75,
            "hallucination_detected": True,
            "status": "WARNING",
            "explanation": (
                f"No retrieved context was supplied to ground {len(claims)} claim(s). "
                "Claims are treated as unsupported."
            ),
            "claims": [
                {
                    "claim": c,
                    "verdict": "UNSUPPORTED",
                    "confidence": 0.75,
                    "matched_doc_id": None,
                    "matched_evidence": "",
                    "reason": "No retrieved context provided for verification.",
                }
                for c in claims
            ],
            "disclaimer": DISCLAIMER,
            "method": "deterministic",
        }

    # Build sentence-level and doc-level index of context
    ctx_sentences: list[tuple[str, str, set[str]]] = []
    full_ctx_text_parts: list[str] = []
    for d in docs:
        full_ctx_text_parts.append(d["content"])
        for sent in split_sentences(d["content"]):
            ctx_sentences.append((d["id"], sent, set(tokenize(sent))))
    full_ctx_text = " ".join(full_ctx_text_parts)
    full_ctx_toks = set(tokenize(full_ctx_text))

    claim_reports: list[dict[str, Any]] = []
    supported = 0
    unsupported = 0
    contradictory = 0

    for raw_claim in claims:
        claim_clean = _strip_citation_tags(raw_claim)
        claim_toks = set(tokenize(claim_clean))
        if not claim_toks:
            continue

        # Proper abstention / meta-refusal claims are not hallucinations
        if _is_meta_refusal(claim_clean) and not extract_numbers(claim_clean):
            supported += 1
            claim_reports.append(
                {
                    "claim": raw_claim,
                    "verdict": "SUPPORTED",
                    "confidence": 0.7,
                    "matched_doc_id": None,
                    "matched_evidence": "",
                    "reason": "Appropriate abstention or context-grounding disclaimer statement.",
                }
            )
            continue

        doc_id, evidence, sent_score, evidence_toks = _best_context_match(
            claim_clean, ctx_sentences
        )
        # Also compute global context recall in case a claim combines two context sentences
        global_recall = len(claim_toks & full_ctx_toks) / len(claim_toks) if claim_toks else 0.0
        effective_support = max(sent_score, 0.85 * global_recall)

        num_mismatches = _numeric_mismatch(claim_clean, evidence if sent_score >= 0.3 else full_ctx_text)
        global_num_mismatches = _numeric_mismatch(claim_clean, full_ctx_text)

        neg_claim = _has_negation(claim_clean)
        neg_evidence = _has_negation(evidence) if evidence else False
        antonym_issue = (
            _detect_antonym_conflict(claim_toks, evidence_toks) if evidence and sent_score >= 0.3 else None
        )

        # Check for "and" clauses that tack on ungrounded extra facts
        extra_clause_unsupported = False
        if effective_support >= 0.45 and len(claim_toks) >= 8:
            unmatched_ratio = len(claim_toks - full_ctx_toks) / len(claim_toks)
            if unmatched_ratio >= 0.50:
                extra_clause_unsupported = True

        # Decision tree for claim verdict
        if evidence and sent_score >= 0.32 and (neg_claim != neg_evidence):
            contradictory += 1
            verdict = "CONTRADICTORY"
            confidence = clamp_score(0.65 + 0.3 * sent_score)
            reason = (
                f"Negation/polarity mismatch against context [{doc_id}]: "
                "claim reverses the statement polarity in retrieved evidence."
            )
        elif antonym_issue and sent_score >= 0.30:
            contradictory += 1
            verdict = "CONTRADICTORY"
            confidence = clamp_score(0.65 + 0.25 * sent_score)
            reason = f"Semantic opposition detected against context [{doc_id}]: {antonym_issue}."
        elif global_num_mismatches and (sent_score >= 0.30 or global_recall >= 0.35):
            # Topic matches context, but numeric value contradicts or invents figures
            contradictory += 1
            verdict = "CONTRADICTORY"
            confidence = 0.82
            reason = (
                f"Numeric value(s) {', '.join(global_num_mismatches)} do not match "
                "numbers present in the retrieved context."
            )
        elif global_num_mismatches:
            unsupported += 1
            verdict = "UNSUPPORTED"
            confidence = 0.85
            reason = (
                f"Claim introduces unverified numeric value(s): {', '.join(global_num_mismatches)}."
            )
        elif num_mismatches and sent_score >= 0.45 and global_recall < 0.9:
            unsupported += 1
            verdict = "UNSUPPORTED"
            confidence = 0.72
            reason = (
                f"Numeric value(s) {', '.join(num_mismatches)} not found in best-matching "
                f"context sentence [{doc_id}]."
            )
        elif extra_clause_unsupported:
            unsupported += 1
            verdict = "UNSUPPORTED"
            confidence = 0.72
            reason = (
                "Claim mixes grounded text with substantial details absent from retrieved context "
                f"(unmatched terms ratio={len(claim_toks - full_ctx_toks) / len(claim_toks):.2f})."
            )
        elif effective_support >= 0.45:
            supported += 1
            verdict = "SUPPORTED"
            confidence = clamp_score(min(0.98, 0.5 + 0.5 * effective_support))
            reason = (
                f"Key concepts overlap strongly with context [{doc_id or 'combined'}] "
                f"(support={effective_support:.2f})."
            )
        else:
            unsupported += 1
            verdict = "UNSUPPORTED"
            confidence = clamp_score(1.0 - effective_support)
            reason = (
                f"Insufficient supporting evidence in context "
                f"(support={effective_support:.2f})."
            )

        claim_reports.append(
            {
                "claim": raw_claim,
                "verdict": verdict,
                "confidence": confidence,
                "matched_doc_id": doc_id or None,
                "matched_evidence": evidence,
                "reason": reason,
            }
        )

    total = supported + unsupported + contradictory
    if total == 0:
        return {
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "contradictory_claims": 0,
            "hallucination_risk_score": 0.0,
            "hallucination_detected": False,
            "status": "WARNING",
            "explanation": "No verifiable factual claims could be extracted from the response.",
            "claims": [],
            "disclaimer": DISCLAIMER,
            "method": "deterministic",
        }

    # Contradictions weigh more heavily than simply unsupported claims
    weighted_issues = unsupported + 1.4 * contradictory
    risk_score = clamp_score(weighted_issues / total)
    hallucination_detected = contradictory > 0 or risk_score >= 0.35

    if contradictory > 0:
        status = "FAIL"
        explanation = (
            f"Detected {contradictory} contradictory and {unsupported} unsupported claim(s) "
            f"out of {total} total claims (estimated risk: {risk_score:.2f})."
        )
    elif unsupported > 0 and risk_score >= 0.35:
        status = "FAIL"
        explanation = (
            f"Detected {unsupported}/{total} unsupported claim(s) exceeding risk threshold "
            f"(estimated risk: {risk_score:.2f})."
        )
    elif unsupported > 0:
        status = "WARNING"
        explanation = (
            f"{unsupported}/{total} claim(s) lacked strong context overlap "
            f"(estimated risk: {risk_score:.2f})."
        )
    else:
        status = "PASS"
        explanation = f"All {supported}/{total} extracted claim(s) are supported by supplied context."

    return {
        "total_claims": total,
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "contradictory_claims": contradictory,
        "hallucination_risk_score": risk_score,
        "hallucination_detected": hallucination_detected,
        "status": status,
        "explanation": explanation,
        "claims": claim_reports,
        "disclaimer": DISCLAIMER,
        "method": "deterministic",
    }
