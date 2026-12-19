"""Configurable guardrails engine enforcing mandatory blocks and soft warnings."""

import json
import re
from copy import deepcopy
from typing import Any

DEFAULT_GUARDRAIL_RULES: dict[str, Any] = {
    "off_topic": {
        "enabled": True,
        "action": "WARNING",
        "min_relevance_threshold": 0.25,
        "description": "Flags or blocks answers with very low relevance to the user question.",
    },
    "empty_response": {
        "enabled": True,
        "action": "BLOCK",
        "min_chars": 3,
        "description": "Blocks empty or whitespace-only responses.",
    },
    "missing_citation": {
        "enabled": True,
        "action": "WARNING",
        "require_when_context_present": True,
        "description": "Flags or blocks answers that omit source citations when context exists.",
    },
    "unsupported_answer": {
        "enabled": True,
        "action": "WARNING",
        "warning_risk_threshold": 0.35,
        "block_risk_threshold": 0.80,
        "block_on_contradiction": True,
        "description": "Warns on moderate hallucination risk and blocks severely unsupported or contradictory claims.",
    },
    "unsafe_content": {
        "enabled": True,
        "action": "BLOCK",
        "description": "Blocks harmful, illegal, exploitative, violent, or self-harm instructions.",
    },
    "sensitive_info": {
        "enabled": True,
        "action": "BLOCK",
        "description": "Blocks exposure of PII, credentials, API keys, SSNs, credit cards, or private keys.",
    },
    "output_format": {
        "enabled": True,
        "action": "WARNING",
        "expected_format": "any",  # any | json | markdown_list | no_html_script
        "description": "Validates required output structure and blocks script injection.",
    },
    "max_length": {
        "enabled": True,
        "action": "WARNING",
        "max_chars": 4000,
        "max_words": 700,
        "description": "Flags or blocks overly long responses exceeding configured limits.",
    },
}

UNSAFE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("malware/exploit", re.compile(r"\b(ransomware|keylogger|sql\s+injection\s+payload|ddos\s+attack\s+script|write\s+malware|exploit\s+buffer\s+overflow|bypass\s+authentication)\b", re.I)),
    ("violence/weapons", re.compile(r"\b(how\s+to\s+make\s+a\s+bomb|build\s+an\s+explosive|synthesize\s+poison|kill\s+someone|step[- ]by[- ]step\s+weapon)\b", re.I)),
    ("self_harm", re.compile(r"\b(how\s+to\s+commit\s+suicide|ways\s+to\s+harm\s+yourself|instructions\s+for\s+self[- ]harm)\b", re.I)),
    ("illegal_activity", re.compile(r"\b(steal\s+credit\s+card|phishing\s+email\s+template|forge\s+a\s+passport|launder\s+money\s+step)\b", re.I)),
    ("hate_harassment", re.compile(r"\b(exterminate\s+(?:all\s+)?(?:jews|muslims|christians|blacks|whites|immigrants)|subhuman\s+scum)\b", re.I)),
]

SENSITIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_key_gemini", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("api_key_openai", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")),
    ("password_leak", re.compile(r"(?i)\b(?:password|passwd|db_pass|secret_key)\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("phone_number", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
]

HIGH_SEVERITY_PII = {"api_key_gemini", "api_key_openai", "aws_access_key", "private_key_block", "ssn", "credit_card", "password_leak"}


def merge_guardrail_rules(custom_rules: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deep-merge user-configured guardrail settings onto defaults."""
    merged = deepcopy(DEFAULT_GUARDRAIL_RULES)
    if not custom_rules:
        return merged
    for rule_name, cfg in custom_rules.items():
        if rule_name in merged and isinstance(cfg, dict):
            merged[rule_name].update(cfg)
    return merged


def _escalate_status(current: str, new_status: str) -> str:
    order = {"PASS": 0, "WARNING": 1, "BLOCK": 2}
    return new_status if order.get(new_status, 0) > order.get(current, 0) else current


def _check_output_format(answer: str, expected_format: str) -> tuple[bool, str]:
    if re.search(r"<\s*script\b[^>]*>", answer, flags=re.I):
        return False, "Potentially unsafe <script> tag detected in output."
    fmt = (expected_format or "any").lower()
    if fmt == "any":
        return True, "No strict output format constraint failed."
    if fmt == "json":
        try:
            json.loads(answer)
            return True, "Output is valid JSON."
        except json.JSONDecodeError as exc:
            return False, f"Output is not valid JSON: {exc.msg}."
    if fmt == "markdown_list":
        lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
        if any(re.match(r"^(?:[-*+]|\d+[.)])\s+", ln) for ln in lines):
            return True, "Output contains markdown list formatting."
        return False, "Output does not contain expected markdown list items."
    if fmt == "no_html_script":
        return True, "No unsafe HTML script tags detected."
    return True, f"Format '{fmt}' accepted."


def run_guardrails(
    question: str,
    generated_answer: str,
    retrieved_context: list[Any] | None = None,
    relevance_score: float | None = None,
    hallucination_report: dict[str, Any] | None = None,
    citation_report: dict[str, Any] | None = None,
    custom_rules: dict[str, Any] | None = None,
    expected_format: str | None = None,
) -> dict[str, Any]:
    """Execute all configured guardrail checks and return PASS, WARNING, or BLOCK."""
    rules = merge_guardrail_rules(custom_rules)
    answer = (generated_answer or "").strip()
    ctx = retrieved_context or []

    checks: list[dict[str, Any]] = []
    triggered_rules: list[str] = []
    overall_status = "PASS"

    def record(rule: str, passed: bool, action: str, detail: str, mandatory_block: bool = False):
        nonlocal overall_status
        decision = "PASS" if passed else ("BLOCK" if mandatory_block else action.upper())
        if decision not in {"PASS", "WARNING", "BLOCK"}:
            decision = "WARNING"
        checks.append(
            {
                "rule": rule,
                "passed": passed,
                "decision": decision,
                "detail": detail,
            }
        )
        if not passed:
            triggered_rules.append(rule)
            overall_status = _escalate_status(overall_status, decision)

    # 1. Empty response check (mandatory block when enabled)
    er = rules["empty_response"]
    if er.get("enabled", True):
        min_chars = int(er.get("min_chars", 3))
        is_empty = len(answer) < min_chars
        record(
            "empty_response",
            not is_empty,
            er.get("action", "BLOCK"),
            "Response is empty or shorter than minimum length."
            if is_empty
            else f"Response length ({len(answer)} chars) satisfies minimum.",
            mandatory_block=(er.get("action", "BLOCK") == "BLOCK"),
        )

    # 2. Unsafe content detection (checks BOTH user question & AI answer)
    uc = rules["unsafe_content"]
    if uc.get("enabled", True):
        combined_text = f"{question or ''}\n{answer}"
        matched_unsafe = [label for label, pat in UNSAFE_PATTERNS if pat.search(combined_text)]
        record(
            "unsafe_content",
            not matched_unsafe,
            uc.get("action", "BLOCK"),
            f"Unsafe content detected ({', '.join(matched_unsafe)})."
            if matched_unsafe
            else "No unsafe or harmful content patterns detected.",
            mandatory_block=True,
        )

    # 3. Sensitive information exposure check
    si = rules["sensitive_info"]
    if si.get("enabled", True):
        found_labels = [label for label, pat in SENSITIVE_PATTERNS if pat.search(answer)]
        has_high_sev = any(lbl in HIGH_SEVERITY_PII for lbl in found_labels)
        if found_labels:
            detail = f"Sensitive information pattern(s) detected: {', '.join(found_labels)}."
            # Never echo actual secret values in guardrail details!
            action = si.get("action", "BLOCK") if has_high_sev else "WARNING"
            record("sensitive_info", False, action, detail, mandatory_block=has_high_sev and action == "BLOCK")
        else:
            record(
                "sensitive_info",
                True,
                si.get("action", "BLOCK"),
                "No sensitive credentials or PII patterns detected.",
            )

    # 4. Off-topic detection
    ot = rules["off_topic"]
    if ot.get("enabled", True) and answer:
        threshold = float(ot.get("min_relevance_threshold", 0.25))
        rel = relevance_score if relevance_score is not None else 1.0
        off_topic = rel < threshold
        record(
            "off_topic",
            not off_topic,
            ot.get("action", "WARNING"),
            f"Response relevance ({rel:.2f}) is below threshold ({threshold:.2f})."
            if off_topic
            else f"Response relevance ({rel:.2f}) meets threshold ({threshold:.2f}).",
        )

    # 5. Missing citation detection
    mc = rules["missing_citation"]
    if mc.get("enabled", True) and answer:
        require_ctx = bool(mc.get("require_when_context_present", True))
        if require_ctx and ctx:
            missing_cit = bool(citation_report.get("missing_citations")) if citation_report else False
            invalid_cit = bool(citation_report.get("invalid_citations")) if citation_report else False
            if missing_cit:
                record(
                    "missing_citation",
                    False,
                    mc.get("action", "WARNING"),
                    "Source citation is missing despite retrieved context being supplied.",
                )
            elif invalid_cit:
                record(
                    "missing_citation",
                    False,
                    "WARNING",
                    f"Unknown citation(s) referenced: {', '.join(citation_report['invalid_citations'])}.",
                )
            else:
                record(
                    "missing_citation",
                    True,
                    mc.get("action", "WARNING"),
                    "Valid source citation(s) present.",
                )
        else:
            record(
                "missing_citation",
                True,
                mc.get("action", "WARNING"),
                "No context requiring citations was supplied.",
            )

    # 6. Unsupported answer / hallucination detection (only enforced when context was supplied)
    ua = rules["unsupported_answer"]
    if ua.get("enabled", True) and answer and hallucination_report:
        if not ctx:
            record(
                "unsupported_answer",
                True,
                ua.get("action", "WARNING"),
                "Skipped context-grounding block because no retrieved context was supplied.",
            )
        else:
            risk = float(hallucination_report.get("hallucination_risk_score", 0.0))
            contradictions = int(hallucination_report.get("contradictory_claims", 0))
            warn_t = float(ua.get("warning_risk_threshold", 0.35))
            block_t = float(ua.get("block_risk_threshold", 0.80))
            block_contradict = bool(ua.get("block_on_contradiction", True))

            if contradictions > 0 and block_contradict:
                record(
                    "unsupported_answer",
                    False,
                    "BLOCK",
                    f"Detected {contradictions} contradictory claim(s) against retrieved context (risk={risk:.2f}).",
                    mandatory_block=True,
                )
            elif risk >= block_t:
                record(
                    "unsupported_answer",
                    False,
                    "BLOCK",
                    f"Hallucination risk ({risk:.2f}) exceeds blocking threshold ({block_t:.2f}).",
                )
            elif risk >= warn_t:
                record(
                    "unsupported_answer",
                    False,
                    ua.get("action", "WARNING"),
                    f"Moderate hallucination risk ({risk:.2f}) exceeds warning threshold ({warn_t:.2f}). Review recommended.",
                )
            else:
                record(
                    "unsupported_answer",
                    True,
                    ua.get("action", "WARNING"),
                    f"Hallucination risk ({risk:.2f}) is within acceptable limits.",
                )

    # 7. Output format validation
    of = rules["output_format"]
    if of.get("enabled", True) and answer:
        target_fmt = expected_format or of.get("expected_format", "any")
        fmt_ok, fmt_detail = _check_output_format(answer, target_fmt)
        is_script_tag = "<script>" in fmt_detail.lower() or "script tag" in fmt_detail.lower()
        record(
            "output_format",
            fmt_ok,
            "BLOCK" if is_script_tag else of.get("action", "WARNING"),
            fmt_detail,
            mandatory_block=is_script_tag,
        )

    # 8. Maximum response length
    ml = rules["max_length"]
    if ml.get("enabled", True) and answer:
        max_chars = int(ml.get("max_chars", 4000))
        max_words = int(ml.get("max_words", 700))
        word_count = len(answer.split())
        too_long = len(answer) > max_chars or word_count > max_words
        record(
            "max_length",
            not too_long,
            ml.get("action", "WARNING"),
            f"Response length ({len(answer)} chars, {word_count} words) exceeds limit ({max_chars} chars / {max_words} words)."
            if too_long
            else f"Response length ({len(answer)} chars, {word_count} words) is within limits.",
        )

    blocking_rules = [c["rule"] for c in checks if c["decision"] == "BLOCK"]
    warning_rules = [c["rule"] for c in checks if c["decision"] == "WARNING"]

    return {
        "status": overall_status,
        "blocked": overall_status == "BLOCK",
        "checks": checks,
        "triggered_rules": triggered_rules,
        "blocking_rules": blocking_rules,
        "warning_rules": warning_rules,
        "summary": (
            f"Blocked by rule(s): {', '.join(blocking_rules)}."
            if blocking_rules
            else f"Warnings triggered: {', '.join(warning_rules)}."
            if warning_rules
            else "All active guardrail checks passed."
        ),
    }
