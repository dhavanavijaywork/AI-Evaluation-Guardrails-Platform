"""Optional LLM-as-a-judge orchestrator (Gemini + optional DeepEval status check)."""

from typing import Any

from app.core.citation_checker import normalize_context_docs
from app.integrations.gemini import GeminiJudgeClient


def check_deepeval_available() -> bool:
    """Detect whether DeepEval is installed in the current environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("deepeval") is not None
    except Exception:
        return False


def run_llm_judge(
    question: str,
    generated_answer: str,
    expected_answer: str,
    retrieved_context: list[Any],
    use_gemini: bool = False,
    api_key: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Optionally invoke Gemini judge; never fabricates LLM scores."""
    deepeval_installed = check_deepeval_available()

    if not use_gemini:
        return {
            "enabled": False,
            "used": False,
            "method": "deterministic",
            "provider": None,
            "model": None,
            "deepeval_installed": deepeval_installed,
            "message": (
                "Deterministic heuristic evaluation mode is active. "
                "Enable Gemini mode with GEMINI_API_KEY for LLM-as-a-judge scoring."
            ),
            "error": None,
            "scores": None,
        }

    client = GeminiJudgeClient(api_key=api_key, model=model_name)
    if not client.is_available:
        return {
            "enabled": True,
            "used": False,
            "method": "deterministic_fallback",
            "provider": "gemini",
            "model": client.model,
            "deepeval_installed": deepeval_installed,
            "message": (
                "Gemini API key not configured; fell back cleanly to deterministic evaluation."
            ),
            "error": "GEMINI_API_KEY missing or invalid placeholder.",
            "scores": None,
        }

    docs = normalize_context_docs(retrieved_context)
    context_text = "\n\n".join(f"[{d['id']}] ({d['source']}): {d['content']}" for d in docs)

    outcome = client.evaluate(
        question=question,
        generated_answer=generated_answer,
        expected_answer=expected_answer,
        context_text=context_text,
    )
    if outcome.get("used"):
        return {
            "enabled": True,
            "used": True,
            "method": "llm_judge",
            "provider": "gemini",
            "model": outcome["model"],
            "latency_ms": outcome.get("latency_ms"),
            "deepeval_installed": deepeval_installed,
            "message": f"LLM-as-a-judge scoring completed using {outcome['model']}.",
            "error": None,
            "scores": outcome["scores"],
        }

    return {
        "enabled": True,
        "used": False,
        "method": "deterministic_fallback",
        "provider": "gemini",
        "model": outcome.get("model"),
        "deepeval_installed": deepeval_installed,
        "message": (
            f"Gemini judge unavailable ({outcome.get('error')}). "
            "Deterministic scores were used instead."
        ),
        "error": outcome.get("error"),
        "scores": None,
    }
