"""Shared text normalization, tokenization, and path safety helpers."""

import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "must", "can", "could", "of", "at", "by",
        "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up",
        "down", "in", "out", "on", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how", "all",
        "any", "both", "each", "few", "more", "most", "other", "some", "such",
        "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "s", "t", "just", "don", "now", "and", "or", "but", "if", "because",
        "as", "until", "while", "that", "this", "these", "those", "it", "its",
        "they", "them", "their", "we", "our", "you", "your", "he", "him", "his",
        "she", "her", "what", "which", "who", "whom", "also", "using", "used",
    }
)

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no", "not", "never", "none", "neither", "nobody", "nothing", "nowhere",
        "hardly", "scarcely", "barely", "doesn't", "don't", "didn't", "isn't",
        "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "won't",
        "wouldn't", "can't", "cannot", "couldn't", "shouldn't", "without", "fails",
        "failed", "unable", "false", "incorrect", "invalid", "unsupported",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace safely."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def tokenize(text: str, remove_stopwords: bool = True, keep_numbers: bool = True) -> list[str]:
    """Tokenize text into alphanumeric word tokens with light stemming."""
    if not text:
        return []
    pattern = r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?" if keep_numbers else r"[a-zA-Z]+(?:'[a-zA-Z]+)?"
    raw_tokens = re.findall(pattern, text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        if len(tok) <= 1 and not tok.isdigit():
            continue
        tokens.append(light_stem(tok))
    return tokens


def light_stem(word: str) -> str:
    """Minimal deterministic suffix normalization for English text."""
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix in ("ingly", "edly", "ation", "ition", "ment", "ness", "ities", "ity", "ies"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "ies":
                return word[:-3] + "y"
            return word[: -len(suffix)]
    for suffix in ("ing", "ers", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def split_sentences(text: str) -> list[str]:
    """Split text into clean, non-empty sentences or bullet claims."""
    if not text or not text.strip():
        return []
    cleaned = text.replace("\r\n", "\n").strip()
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    claims: list[str] = []
    for line in lines:
        # Remove leading list bullets or numbering markers
        line = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        # Protect common abbreviations and decimal numbers
        protected = re.sub(r"\b(e\.g|i\.e|Dr|Mr|Mrs|Ms|Prof|vs|etc|Inc|Ltd|Co)\.", r"\1<DOT>", line, flags=re.I)
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            # Drop inline citation tags only for length check, keep them in text
            if len(restored) >= 4:
                claims.append(restored)
    return claims


def extract_numbers(text: str) -> list[str]:
    """Extract numeric tokens (years, percentages, decimals, currencies)."""
    if not text:
        return []
    matches = re.findall(r"\$?\d+(?:[.,]\d+)?%?", text)
    return [m.replace(",", "") for m in matches]


def extract_citations(text: str) -> list[str]:
    """Extract inline citation markers like [doc_1], [SRC-02], (Source: doc_3), [1]."""
    if not text:
        return []
    found: list[str] = []
    # Bracketed citations: [doc_1], [1], [DOC-2], [doc_1, doc_2]
    for group in re.findall(r"\[([A-Za-z0-9_.:/\-,\s]{1,60})\]", text):
        for item in group.split(","):
            cid = item.strip()
            if cid and not cid.lower().startswith("redacted") and len(cid.split()) <= 2:
                found.append(cid)
    # Parenthetical source tags: (Source: doc_1) or (Ref: doc_2)
    for item in re.findall(r"\((?:source|src|ref|doc|citation)\s*:\s*([A-Za-z0-9_.:/\-]+)\)", text, flags=re.I):
        found.append(item.strip())
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for cid in found:
        key = cid.lower()
        if key not in seen:
            seen.add(key)
            unique.append(cid)
    return unique


def token_overlap_f1(text_a: str, text_b: str) -> tuple[float, float, float]:
    """Compute token-level precision, recall, and F1 between text_a (pred) and text_b (ref)."""
    toks_a = tokenize(text_a)
    toks_b = tokenize(text_b)
    if not toks_a and not toks_b:
        return 1.0, 1.0, 1.0
    if not toks_a or not toks_b:
        return 0.0, 0.0, 0.0
    ca, cb = Counter(toks_a), Counter(toks_b)
    common = sum((ca & cb).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    precision = common / len(toks_a)
    recall = common / len(toks_b)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def cosine_similarity_bow(text_a: str, text_b: str) -> float:
    """Compute cosine similarity between bag-of-words vectors of two texts."""
    toks_a = tokenize(text_a)
    toks_b = tokenize(text_b)
    if not toks_a or not toks_b:
        return 0.0
    ca, cb = Counter(toks_a), Counter(toks_b)
    keys = set(ca.keys()) & set(cb.keys())
    if not keys:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in keys)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def char_ngram_jaccard(text_a: str, text_b: str, n: int = 3) -> float:
    """Compute character n-gram Jaccard similarity for paraphrase/typo resilience."""
    a = normalize_text(text_a)
    b = normalize_text(text_b)
    if not a or not b:
        return 0.0
    if len(a) < n or len(b) < n:
        return 1.0 if a == b else 0.0
    sa = {a[i : i + n] for i in range(len(a) - n + 1)}
    sb = {b[i : i + n] for i in range(len(b) - n + 1)}
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def clamp_score(value: float) -> float:
    """Clamp numeric score cleanly to [0.0, 1.0] rounded to 4 decimals."""
    return round(max(0.0, min(1.0, float(value))), 4)


def safe_filename(filename: str, allowed_extensions: Iterable[str] = (".json", ".csv")) -> str:
    """Sanitize uploaded or downloaded filenames to prevent path traversal."""
    base = Path(filename).name
    base = re.sub(r"[^A-Za-z0-9._\-]", "_", base).strip("._")
    if not base:
        base = "dataset.json"
    ext = Path(base).suffix.lower()
    allowed = {e.lower() for e in allowed_extensions}
    if ext not in allowed:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed)}")
    return base


def resolve_safe_path(base_dir: Path, filename: str) -> Path:
    """Resolve a filename strictly within base_dir, blocking traversal attempts."""
    clean = Path(filename).name
    if clean != filename or ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError("Invalid file path; path traversal is not allowed.")
    resolved_base = base_dir.resolve()
    target = (resolved_base / clean).resolve()
    if resolved_base not in target.parents and target != resolved_base:
        raise ValueError("Resolved path escapes allowed directory.")
    return target
