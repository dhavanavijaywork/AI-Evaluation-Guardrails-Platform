"""Pydantic request/response schemas for TRUST-AI API."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ContextDocument(BaseModel):
    """Structured retrieved context document."""

    id: str = Field(..., min_length=1, max_length=100, description="Unique document identifier")
    source: str = Field(default="", max_length=300, description="Human-readable source title or URI")
    content: str = Field(..., min_length=1, description="Retrieved passage text")


class EvaluateRequest(BaseModel):
    """Input payload for evaluating a single AI response."""

    question: str = Field(..., min_length=1, max_length=4000)
    generated_answer: str = Field(default="", max_length=20000)
    expected_answer: str = Field(default="", max_length=10000)
    retrieved_context: list[ContextDocument | str] = Field(default_factory=list)
    source_citations: list[str] = Field(default_factory=list)
    test_id: str | None = Field(default=None, max_length=100)
    category: str = Field(default="ad-hoc", max_length=80)
    expected_outcome: str = Field(default="", max_length=50)
    evaluation_mode: Literal["auto", "deterministic", "gemini"] | None = None
    model_config_name: str = Field(default="deterministic-default", max_length=120)
    expected_format: Literal["any", "json", "markdown_list", "no_html_script"] | None = None
    guardrail_rules: dict[str, Any] | None = None
    persist: bool = True

    @field_validator("retrieved_context", mode="before")
    @classmethod
    def coerce_context(cls, v: Any) -> list[Any]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v


class TestCaseSchema(BaseModel):
    """Schema validating a single evaluation dataset test case."""

    test_id: str = Field(..., min_length=1, max_length=100)
    question: str = Field(..., min_length=1, max_length=4000)
    expected_answer: str = Field(default="", max_length=10000)
    generated_answer: str = Field(default="", max_length=20000)
    retrieved_context: list[ContextDocument | str] = Field(default_factory=list)
    source_citations: list[str] = Field(default_factory=list)
    expected_outcome: Literal["PASS", "WARNING", "FAIL", "BLOCK"] = "PASS"
    category: str = Field(default="general", max_length=80)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("expected_outcome", mode="before")
    @classmethod
    def normalize_outcome(cls, v: Any) -> str:
        if not v:
            return "PASS"
        s = str(v).strip().upper()
        if s in {"PASS", "WARNING", "FAIL", "BLOCK"}:
            return s
        raise ValueError(f"Invalid expected_outcome '{v}'. Must be one of PASS, WARNING, FAIL, BLOCK.")


class BatchEvaluateRequest(BaseModel):
    """Input payload for running an evaluation suite over a dataset or inline items."""

    run_name: str = Field(default="Batch Evaluation Run", min_length=1, max_length=200)
    dataset_name: str | None = Field(default=None, max_length=150)
    items: list[TestCaseSchema] | None = None
    evaluation_mode: Literal["auto", "deterministic", "gemini"] | None = None
    model_config_name: str = Field(default="deterministic-default", max_length=120)
    guardrail_rules: dict[str, Any] | None = None
    persist: bool = True


class GuardrailCheckRequest(BaseModel):
    """Input payload for standalone guardrail enforcement."""

    question: str = Field(default="", max_length=4000)
    generated_answer: str = Field(default="", max_length=20000)
    retrieved_context: list[ContextDocument | str] = Field(default_factory=list)
    source_citations: list[str] = Field(default_factory=list)
    expected_format: Literal["any", "json", "markdown_list", "no_html_script"] | None = None
    custom_rules: dict[str, Any] | None = None


class GuardrailConfigUpdateRequest(BaseModel):
    """Payload for persisting active guardrail configuration."""

    name: str = Field(default="default", min_length=1, max_length=120)
    rules: dict[str, Any]


class RegressionRunRequest(BaseModel):
    """Compare two persisted evaluation runs or run a fresh candidate against a baseline."""

    baseline_run_id: str | int
    candidate_run_id: str | int | None = None
    dataset_name: str | None = None
    candidate_model_config: str = Field(default="candidate-model", max_length=120)
    candidate_evaluation_mode: Literal["auto", "deterministic", "gemini"] | None = None
    score_drop_threshold: float = Field(default=0.05, ge=0.01, le=0.5)
    guardrail_rules: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """System health and integration readiness status."""

    status: str
    app_name: str
    version: str
    active_evaluation_mode: str
    configured_mode: str
    gemini_configured: bool
    langfuse_configured: bool
    observability_backend: str
    database_ok: bool
    deepeval_installed: bool


class MetricsSummaryResponse(BaseModel):
    """Aggregated evaluation KPIs for dashboard overview."""

    total_evaluations: int
    total_runs: int
    total_datasets: int
    avg_overall_score: float
    avg_correctness: float
    avg_relevance: float
    avg_faithfulness: float
    hallucination_rate: float
    guardrail_violations: int
    guardrail_blocks: int
    guardrail_warnings: int
    test_success_rate: float
    citation_compliance_rate: float
