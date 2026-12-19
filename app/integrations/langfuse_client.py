"""Optional Langfuse observability integration with safe local-logging fallback."""

from typing import Any

from app.config import get_settings
from app.utils.logging_config import get_logger

logger = get_logger("integrations.langfuse")


class ObservabilityTracker:
    """Sends evaluation traces to Langfuse if configured, else logs locally."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = None
        self.enabled = False
        self.backend = "local_logging"

        if not settings.langfuse_configured:
            return

        try:
            from langfuse import Langfuse  # type: ignore

            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            self.enabled = True
            self.backend = "langfuse"
            logger.info("Langfuse observability enabled", extra={"host": settings.langfuse_host})
        except Exception as exc:
            logger.info(
                "Langfuse unavailable; falling back to local structured logging",
                extra={"reason": type(exc).__name__},
            )
            self._client = None
            self.enabled = False
            self.backend = "local_logging"

    def log_evaluation(self, result: dict[str, Any]) -> None:
        """Record an evaluation event without logging secrets or sensitive raw PII."""
        metrics = result.get("metrics", {})
        log_payload = {
            "evaluation_id": result.get("evaluation_id"),
            "test_id": result.get("test_id"),
            "evaluation_mode": result.get("evaluation_mode"),
            "overall_score": result.get("overall_score"),
            "overall_status": result.get("overall_status"),
            "guardrail_status": result.get("guardrails", {}).get("status"),
            "guardrail_rules": result.get("guardrails", {}).get("triggered_rules", []),
            "execution_time_ms": result.get("execution_time_ms"),
            "scores": {k: v.get("score") for k, v in metrics.items() if isinstance(v, dict)},
            "observability_backend": self.backend,
        }
        logger.info("evaluation_completed", extra=log_payload)

        if self.enabled and self._client is not None:
            try:
                trace = self._client.trace(
                    id=result.get("evaluation_id"),
                    name="trust_ai_evaluation",
                    metadata={
                        "mode": result.get("evaluation_mode"),
                        "category": result.get("category"),
                        "guardrail_status": result.get("guardrails", {}).get("status"),
                        "model_config": result.get("model_config_name"),
                    },
                )
                for metric_name, metric_data in metrics.items():
                    if isinstance(metric_data, dict) and "score" in metric_data:
                        trace.score(
                            name=metric_name,
                            value=float(metric_data["score"]),
                            comment=str(metric_data.get("explanation", ""))[:200],
                        )
            except Exception as exc:
                logger.warning(
                    "Failed to export trace to Langfuse; continuing locally",
                    extra={"reason": type(exc).__name__},
                )

    def flush(self) -> None:
        if self.enabled and self._client is not None:
            try:
                self._client.flush()
            except Exception:
                pass


_tracker_instance: ObservabilityTracker | None = None


def get_tracker() -> ObservabilityTracker:
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = ObservabilityTracker()
    return _tracker_instance
