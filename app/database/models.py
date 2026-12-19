"""SQLAlchemy ORM models for TRUST-AI."""

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Dataset(Base):
    """Stores metadata about an evaluation dataset."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(150), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    filename: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    dataset_type: Mapped[str] = mapped_column(String(50), default="general", nullable=False)
    item_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    test_cases: Mapped[list["TestCase"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    runs: Mapped[list["EvaluationRun"]] = relationship(back_populates="dataset")


class TestCase(Base):
    """Individual evaluation test case belonging to a dataset."""

    __tablename__ = "test_cases"
    __table_args__ = (UniqueConstraint("dataset_id", "test_id", name="uq_dataset_test_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    test_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str] = mapped_column(Text, default="", nullable=False)
    generated_answer: Mapped[str] = mapped_column(Text, default="", nullable=False)
    retrieved_context: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    source_citations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    expected_outcome: Mapped[str] = mapped_column(String(50), default="PASS", nullable=False)
    category: Mapped[str] = mapped_column(String(80), default="general", nullable=False, index=True)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    dataset: Mapped["Dataset"] = relationship(back_populates="test_cases")


class ModelConfiguration(Base):
    """Stores named model/prompt configurations for reproducible comparisons."""

    __tablename__ = "model_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String(60), default="deterministic", nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), default="heuristic-v1", nullable=False)
    evaluation_mode: Mapped[str] = mapped_column(String(40), default="deterministic", nullable=False)
    temperature: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    system_prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    parameters_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class GuardrailConfiguration(Base):
    """Persisted configurable guardrail rules and thresholds."""

    __tablename__ = "guardrail_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    rules_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class EvaluationRun(Base):
    """Batch evaluation suite execution summary."""

    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    dataset_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True
    )
    dataset_name: Mapped[str] = mapped_column(String(150), default="", nullable=False)
    model_config_name: Mapped[str] = mapped_column(String(120), default="default", nullable=False)
    evaluation_mode: Mapped[str] = mapped_column(String(40), default="deterministic", nullable=False)
    total_tests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    passed_tests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_tests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_overall_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_correctness: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_relevance: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_faithfulness: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    hallucination_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    guardrail_block_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    citation_compliance_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    execution_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    dataset: Mapped["Dataset | None"] = relationship(back_populates="runs")
    results: Mapped[list["EvaluationResult"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class EvaluationResult(Base):
    """Stores a single evaluation outcome (standalone or part of an EvaluationRun)."""

    __tablename__ = "evaluation_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evaluation_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    run_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=True, index=True
    )
    test_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    category: Mapped[str] = mapped_column(String(80), default="ad-hoc", nullable=False, index=True)
    model_config_name: Mapped[str] = mapped_column(String(120), default="default", nullable=False)
    evaluation_mode: Mapped[str] = mapped_column(String(40), default="deterministic", nullable=False)

    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str] = mapped_column(Text, default="", nullable=False)
    generated_answer: Mapped[str] = mapped_column(Text, default="", nullable=False)
    retrieved_context: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    source_citations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    expected_outcome: Mapped[str] = mapped_column(String(50), default="", nullable=False)

    overall_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    overall_status: Mapped[str] = mapped_column(String(30), default="PASS", nullable=False, index=True)
    passed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)

    correctness_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    faithfulness_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    context_relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    citation_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    completeness_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    hallucination_risk: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    hallucination_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    guardrail_status: Mapped[str] = mapped_column(String(30), default="PASS", nullable=False, index=True)
    guardrail_violations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    hallucination_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    guardrail_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    judge_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    citation_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    execution_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    run: Mapped["EvaluationRun | None"] = relationship(back_populates="results")
