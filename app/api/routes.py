"""Core health, guardrails, metrics, and regression API routes."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.citation_checker import normalize_context_docs, validate_citations
from app.core.evaluator import evaluate_batch
from app.core.guardrails import merge_guardrail_rules, run_guardrails
from app.core.hallucination import detect_hallucinations
from app.core.judge import check_deepeval_available
from app.core.metrics import compute_relevance
from app.core.regression import compare_runs
from app.database.database import get_db
from app.database.repository import (
    get_active_guardrail_config,
    get_dataset_by_name_or_id,
    get_dataset_test_cases,
    get_evaluation_run,
    get_metrics_summary,
    save_evaluation_run,
    save_guardrail_config,
)
from app.integrations.langfuse_client import get_tracker
from app.schemas.evaluation import (
    GuardrailCheckRequest,
    GuardrailConfigUpdateRequest,
    HealthResponse,
    MetricsSummaryResponse,
    RegressionRunRequest,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Return service health, active evaluation mode, and integration statuses."""
    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    tracker = get_tracker()
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        active_evaluation_mode=settings.effective_evaluation_mode,
        configured_mode=settings.evaluation_mode,
        gemini_configured=settings.gemini_configured,
        langfuse_configured=settings.langfuse_configured,
        observability_backend=tracker.backend,
        database_ok=db_ok,
        deepeval_installed=check_deepeval_available(),
    )


@router.get("/api/metrics/summary", response_model=MetricsSummaryResponse, tags=["Metrics"])
def metrics_summary(db: Session = Depends(get_db)) -> MetricsSummaryResponse:
    """Return aggregated KPIs computed directly from persisted SQLite evaluation records."""
    return MetricsSummaryResponse(**get_metrics_summary(db))


@router.get("/api/guardrails/config", tags=["Guardrails"])
def get_guardrail_configuration(db: Session = Depends(get_db)) -> dict:
    """Return the active guardrail rules merged with platform defaults."""
    cfg = get_active_guardrail_config(db)
    if cfg:
        return {
            "name": cfg.name,
            "is_active": cfg.is_active,
            "rules": merge_guardrail_rules(cfg.rules_json),
            "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else None,
        }
    return {"name": "default", "is_active": True, "rules": merge_guardrail_rules(None)}


@router.put("/api/guardrails/config", tags=["Guardrails"])
def update_guardrail_configuration(
    payload: GuardrailConfigUpdateRequest, db: Session = Depends(get_db)
) -> dict:
    """Persist and activate updated guardrail rules."""
    merged = merge_guardrail_rules(payload.rules)
    cfg = save_guardrail_config(db, name=payload.name, rules=merged, set_active=True)
    return {
        "name": cfg.name,
        "is_active": cfg.is_active,
        "rules": cfg.rules_json,
        "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else None,
    }


@router.post("/api/guardrails/check", tags=["Guardrails"])
def check_guardrails(payload: GuardrailCheckRequest, db: Session = Depends(get_db)) -> dict:
    """Execute configurable guardrails against a question/response pair."""
    ctx_docs = normalize_context_docs(
        [d.model_dump() if hasattr(d, "model_dump") else d for d in payload.retrieved_context]
    )
    rel = compute_relevance(payload.question, payload.generated_answer)
    halluc = detect_hallucinations(payload.generated_answer, ctx_docs)
    cit = validate_citations(
        payload.generated_answer,
        ctx_docs,
        source_citations=payload.source_citations,
        require_citations=bool(ctx_docs),
    )

    if payload.custom_rules is not None:
        rules = payload.custom_rules
    else:
        active = get_active_guardrail_config(db)
        rules = active.rules_json if active else None

    guardrail_result = run_guardrails(
        question=payload.question,
        generated_answer=payload.generated_answer,
        retrieved_context=ctx_docs,
        relevance_score=rel["score"],
        hallucination_report=halluc,
        citation_report=cit,
        custom_rules=rules,
        expected_format=payload.expected_format,
    )
    return {
        **guardrail_result,
        "relevance_score": rel["score"],
        "hallucination_risk_score": halluc["hallucination_risk_score"],
        "citation_score": cit["score"],
    }


@router.post("/api/regression/run", tags=["Regression"])
def run_regression(payload: RegressionRunRequest, db: Session = Depends(get_db)) -> dict:
    """Compare a baseline run against a candidate run (existing or newly executed)."""
    baseline = get_evaluation_run(db, payload.baseline_run_id)
    if baseline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Baseline run '{payload.baseline_run_id}' not found.",
        )

    base_summary = baseline.summary_json or {
        "run_id": baseline.run_uid,
        "name": baseline.name,
        "avg_overall_score": baseline.avg_overall_score,
        "avg_correctness": baseline.avg_correctness,
        "avg_relevance": baseline.avg_relevance,
        "avg_faithfulness": baseline.avg_faithfulness,
        "hallucination_rate": baseline.hallucination_rate,
        "guardrail_block_rate": baseline.guardrail_block_rate,
        "citation_compliance_rate": baseline.citation_compliance_rate,
        "execution_time_ms": baseline.execution_time_ms,
    }
    base_results = [
        {
            "test_id": r.test_id,
            "passed": r.passed,
            "overall_score": r.overall_score,
            "hallucination_detected": r.hallucination_detected,
            "guardrail_status": r.guardrail_status,
        }
        for r in baseline.results
    ]

    if payload.candidate_run_id is not None:
        candidate = get_evaluation_run(db, payload.candidate_run_id)
        if candidate is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Candidate run '{payload.candidate_run_id}' not found.",
            )
        cand_summary = candidate.summary_json or {
            "run_id": candidate.run_uid,
            "name": candidate.name,
            "avg_overall_score": candidate.avg_overall_score,
            "avg_correctness": candidate.avg_correctness,
            "avg_relevance": candidate.avg_relevance,
            "avg_faithfulness": candidate.avg_faithfulness,
            "hallucination_rate": candidate.hallucination_rate,
            "guardrail_block_rate": candidate.guardrail_block_rate,
            "citation_compliance_rate": candidate.citation_compliance_rate,
            "execution_time_ms": candidate.execution_time_ms,
        }
        cand_results = [
            {
                "test_id": r.test_id,
                "passed": r.passed,
                "overall_score": r.overall_score,
                "hallucination_detected": r.hallucination_detected,
                "guardrail_status": r.guardrail_status,
            }
            for r in candidate.results
        ]
    else:
        ds_identifier = payload.dataset_name or baseline.dataset_name
        if not ds_identifier:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide either candidate_run_id or dataset_name.",
            )
        ds = get_dataset_by_name_or_id(db, ds_identifier)
        if ds is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset '{ds_identifier}' not found.",
            )
        cases = get_dataset_test_cases(db, ds.id)
        items = [
            {
                "test_id": c.test_id,
                "question": c.question,
                "expected_answer": c.expected_answer,
                "generated_answer": c.generated_answer,
                "retrieved_context": c.retrieved_context,
                "source_citations": c.source_citations,
                "expected_outcome": c.expected_outcome,
                "category": c.category,
                "metadata": c.metadata_json,
            }
            for c in cases
        ]
        active_cfg = get_active_guardrail_config(db)
        rules = payload.guardrail_rules or (active_cfg.rules_json if active_cfg else None)
        cand_summary, cand_results_full = evaluate_batch(
            items=items,
            run_name=f"Regression vs {baseline.name}",
            dataset_name=ds.name,
            evaluation_mode=payload.candidate_evaluation_mode,
            model_config_name=payload.candidate_model_config,
            guardrail_rules=rules,
        )
        save_evaluation_run(db, cand_summary, cand_results_full, dataset_id=ds.id)
        cand_results = [
            {
                "test_id": r["test_id"],
                "passed": r["passed"],
                "overall_score": r["overall_score"],
                "hallucination_detected": r["hallucination"]["hallucination_detected"],
                "guardrail_status": r["guardrails"]["status"],
            }
            for r in cand_results_full
        ]

    return compare_runs(
        baseline_summary=base_summary,
        baseline_results=base_results,
        candidate_summary=cand_summary,
        candidate_results=cand_results,
        score_drop_threshold=payload.score_drop_threshold,
    )
