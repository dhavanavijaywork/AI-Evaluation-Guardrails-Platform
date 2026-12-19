"""Citation validation module for RAG and grounded AI responses."""

from typing import Any

from app.utils.helpers import clamp_score, extract_citations


def normalize_context_docs(retrieved_context: list[Any]) -> list[dict[str, str]]:
    """Normalize heterogeneous context inputs (strings or dicts) into standard records."""
    docs: list[dict[str, str]] = []
    for idx, item in enumerate(retrieved_context or [], start=1):
        if isinstance(item, dict):
            doc_id = str(
                item.get("id")
                or item.get("doc_id")
                or item.get("source_id")
                or item.get("source")
                or f"doc_{idx}"
            ).strip()
            source = str(item.get("source") or item.get("title") or item.get("url") or doc_id).strip()
            text = str(item.get("content") or item.get("text") or item.get("snippet") or "").strip()
            docs.append({"id": doc_id, "source": source, "content": text})
        elif isinstance(item, str) and item.strip():
            # Support optional prefix like "[doc_1] ..." or "doc_1: ..."
            raw = item.strip()
            doc_id = f"doc_{idx}"
            if raw.startswith("[") and "]" in raw[:40]:
                end = raw.index("]")
                candidate = raw[1:end].strip()
                if candidate and len(candidate.split()) <= 2:
                    doc_id = candidate
                    raw = raw[end + 1 :].strip(" :-")
            docs.append({"id": doc_id, "source": doc_id, "content": raw})
    return docs


def _build_valid_id_map(docs: list[dict[str, str]]) -> dict[str, str]:
    valid: dict[str, str] = {}
    for d in docs:
        valid[d["id"].lower()] = d["id"]
        valid[d["source"].lower()] = d["id"]
    return valid


def validate_citations(
    generated_answer: str,
    retrieved_context: list[Any],
    source_citations: list[str] | None = None,
    require_citations: bool = True,
) -> dict[str, Any]:
    """Validate that cited document IDs/sources exist in retrieved context."""
    docs = normalize_context_docs(retrieved_context)
    valid_map = _build_valid_id_map(docs)
    valid_ids = [d["id"] for d in docs]

    inline_citations = extract_citations(generated_answer)
    explicit_citations = [str(c).strip() for c in (source_citations or []) if str(c).strip()]

    # Combine while preserving order & uniqueness
    seen: set[str] = set()
    all_cited: list[str] = []
    for c in inline_citations + explicit_citations:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            all_cited.append(c)

    if not docs:
        if all_cited:
            return {
                "score": 0.0,
                "status": "FAIL",
                "explanation": "Answer cites sources, but no retrieved context documents were supplied.",
                "failure_reasons": [
                    f"Unverified citation(s) with empty context: {', '.join(all_cited)}"
                ],
                "inline_citations": inline_citations,
                "explicit_citations": explicit_citations,
                "valid_citations": [],
                "invalid_citations": all_cited,
                "missing_citations": False,
                "available_context_ids": [],
                "method": "deterministic",
            }
        return {
            "score": 0.5 if not require_citations else 0.0,
            "status": "WARNING" if not require_citations else "FAIL",
            "explanation": "No context documents and no citations were provided.",
            "failure_reasons": ["No retrieved context available to verify citations."]
            if require_citations
            else [],
            "inline_citations": [],
            "explicit_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "missing_citations": require_citations,
            "available_context_ids": [],
            "method": "deterministic",
        }

    if not generated_answer or not generated_answer.strip():
        return {
            "score": 0.0,
            "status": "FAIL",
            "explanation": "Cannot validate citations on an empty response.",
            "failure_reasons": ["Empty response contains no citations."],
            "inline_citations": [],
            "explicit_citations": explicit_citations,
            "valid_citations": [],
            "invalid_citations": [],
            "missing_citations": True,
            "available_context_ids": valid_ids,
            "method": "deterministic",
        }

    if not all_cited:
        score = 0.0 if require_citations else 0.6
        return {
            "score": score,
            "status": "FAIL" if require_citations else "WARNING",
            "explanation": "Retrieved context was provided, but no source citations were included.",
            "failure_reasons": [
                f"Missing source citations; available context IDs: {', '.join(valid_ids[:5])}"
            ],
            "inline_citations": [],
            "explicit_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "missing_citations": True,
            "available_context_ids": valid_ids,
            "method": "deterministic",
        }

    matched: list[str] = []
    invalid: list[str] = []
    for c in all_cited:
        key = c.lower()
        if key in valid_map:
            matched.append(c)
        else:
            # Check substring match ONLY for full URLs/filenames matching source
            partial = next(
                (v for k, v in valid_map.items() if len(key) >= 4 and (key == k or key in k.split("/"))),
                None,
            )
            if partial:
                matched.append(c)
            else:
                invalid.append(c)

    precision = len(matched) / len(all_cited) if all_cited else 0.0
    # Slight penalty if explicit citations exist but no inline citations appear in a multi-sentence answer
    inline_bonus = 0.0 if (inline_citations or not explicit_citations) else -0.1
    score = clamp_score(precision + inline_bonus)

    failure_reasons: list[str] = []
    if invalid:
        failure_reasons.append(
            f"Fabricated or unknown citation(s) not found in context: {', '.join(invalid)}"
        )
    if not inline_citations and explicit_citations:
        failure_reasons.append(
            "Citations were provided in metadata but missing inline in the answer text."
        )

    if invalid:
        status = "FAIL"
        explanation = (
            f"{len(matched)}/{len(all_cited)} citations matched supplied context; "
            f"{len(invalid)} citation(s) do not exist in context."
        )
    elif score >= 0.85:
        status = "PASS"
        explanation = f"All {len(matched)} citation(s) exist in the supplied context."
    else:
        status = "WARNING"
        explanation = (
            f"Citations match supplied context ({len(matched)}/{len(all_cited)}), "
            "with minor formatting issues."
        )

    return {
        "score": score,
        "status": status,
        "explanation": explanation,
        "failure_reasons": failure_reasons,
        "inline_citations": inline_citations,
        "explicit_citations": explicit_citations,
        "valid_citations": matched,
        "invalid_citations": invalid,
        "missing_citations": False,
        "available_context_ids": valid_ids,
        "method": "deterministic",
    }
