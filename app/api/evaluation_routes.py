"""Evaluation, batch runner, and result history API endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.evaluator import evaluate_batch, evaluate_response
from app.database.database import get_db
from app.database.models import EvaluationResult
from app.database.repository import (
    get_active_guardrail_config,
    get_dataset_by_name_or_id,
    get_dataset_test_cases,
    get_evaluation_result,
    get_evaluation_run,
    list_evaluation_results,
    list_evaluation_runs,
    save_evaluation_result,
    save_evaluation_run,
)
from app.schemas.evaluation import BatchEvaluateRequest, EvaluateRequest

router = APIRouter(prefix="/api", tags=["Evaluation"])


def _serialize_result(row: EvaluationResult, include_details: bool = True) -> dict[str, Any]:
    base = {
        "id": row.id,
        "evaluation_id": row.evaluation_uid,
        "run_id": row.run_id,
        "test_id": row.test_id,
        "category": row.category,
        "model_config_name": row.model_config_name,
        "evaluation_mode": row.evaluation_mode,
        "question": row.question,
        "expected_answer": row.expected_answer,
        "generated_answer": row.generated_answer,
        "overall_score": row.overall_score,
        "overall_status": row.overall_status,
        "passed": row.passed,
        "correctness_score": row.correctness_score,
        "relevance_score": row.relevance_score,
        "faithfulness_score": row.faithfulness_score,
        "context_relevance_score": row.context_relevance_score,
        "citation_score": row.citation_score,
        "completeness_score": row.completeness_score,
        "hallucination_risk": row.hallucination_risk,
        "hallucination_detected": row.hallucination_detected,
        "guardrail_status": row.guardrail_status,
        "guardrail_violations": row.guardrail_violations,
        "execution_time_ms": row.execution_time_ms,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
    if include_details:
        base.update(
            {
                "retrieved_context": row.retrieved_context,
                "source_citations": row.source_citations,
                "expected_outcome": row.expected_outcome,
                "metrics": row.metrics_json,
                "hallucination": row.hallucination_json,
                "guardrails": row.guardrail_json,
                "citation_validation": row.citation_json,
                "llm_judge": row.judge_json,
            }
        )
    return base


@router.post("/evaluate", status_code=status.HTTP_200_OK)
def evaluate_single(payload: EvaluateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Evaluate a single AI response across quality, RAG grounding, citations, hallucination, and guardrails."""
    rules = payload.guardrail_rules
    if rules is None:
        active_cfg = get_active_guardrail_config(db)
        rules = active_cfg.rules_json if active_cfg else None

    ctx = [d.model_dump() if hasattr(d, "model_dump") else d for d in payload.retrieved_context]
    result = evaluate_response(
        question=payload.question,
        generated_answer=payload.generated_answer,
        expected_answer=payload.expected_answer,
        retrieved_context=ctx,
        source_citations=payload.source_citations,
        test_id=payload.test_id,
        category=payload.category,
        expected_outcome=payload.expected_outcome,
        evaluation_mode=payload.evaluation_mode,
        model_config_name=payload.model_config_name,
        guardrail_rules=rules,
        expected_format=payload.expected_format,
    )
    if payload.persist:
        row = save_evaluation_result(db, result)
        result["db_id"] = row.id
    return result


@router.post("/evaluate/batch", status_code=status.HTTP_200_OK)
def evaluate_batch_endpoint(
    payload: BatchEvaluateRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    """Run an automated evaluation suite over a stored dataset or inline list of test cases."""
    dataset_id: int | None = None
    dataset_name = payload.dataset_name or ""

    if payload.items is not None:
        items = [
            {
                **it.model_dump(),
                "retrieved_context": [
                    d.model_dump() if hasattr(d, "model_dump") else d for d in it.retrieved_context
                ],
            }
            for it in payload.items
        ]
    elif payload.dataset_name:
        ds = get_dataset_by_name_or_id(db, payload.dataset_name)
        if ds is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset '{payload.dataset_name}' not found.",
            )
        dataset_id = ds.id
        dataset_name = ds.name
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
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either 'dataset_name' or 'items' must be supplied.",
        )

    if not items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Evaluation batch contains zero test cases.",
        )

    rules = payload.guardrail_rules
    if rules is None:
        active_cfg = get_active_guardrail_config(db)
        rules = active_cfg.rules_json if active_cfg else None

    summary, results = evaluate_batch(
        items=items,
        run_name=payload.run_name,
        dataset_name=dataset_name,
        evaluation_mode=payload.evaluation_mode,
        model_config_name=payload.model_config_name,
        guardrail_rules=rules,
    )

    if payload.persist:
        run_row = save_evaluation_run(db, summary, results, dataset_id=dataset_id)
        summary["db_id"] = run_row.id

    return {"summary": summary, "results": results}


@router.get("/results")
def get_results(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    run_id: int | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    guardrail_status: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List persisted evaluation results with optional filtering."""
    rows = list_evaluation_results(
        db,
        limit=limit,
        offset=offset,
        run_id=run_id,
        status=status_filter,
        guardrail_status=guardrail_status,
    )
    return {
        "count": len(rows),
        "results": [_serialize_result(r, include_details=False) for r in rows],
    }


@router.get("/results/{result_id}")
def get_result_detail(result_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Retrieve complete evaluation report by numeric DB ID or evaluation_uid."""
    row = get_evaluation_result(db, result_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation result '{result_id}' not found.",
        )
    return _serialize_result(row, include_details=True)


@router.get("/runs")
def get_runs(
    limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)
) -> dict[str, Any]:
    """List historical batch evaluation runs."""
    runs = list_evaluation_runs(db, limit=limit)
    return {
        "count": len(runs),
        "runs": [
            {
                "id": r.id,
                "run_id": r.run_uid,
                "name": r.name,
                "dataset_name": r.dataset_name,
                "model_config_name": r.model_config_name,
                "evaluation_mode": r.evaluation_mode,
                "total_tests": r.total_tests,
                "passed_tests": r.passed_tests,
                "failed_tests": r.failed_tests,
                "avg_overall_score": r.avg_overall_score,
                "avg_correctness": r.avg_correctness,
                "avg_relevance": r.avg_relevance,
                "avg_faithfulness": r.avg_faithfulness,
                "hallucination_rate": r.hallucination_rate,
                "guardrail_block_rate": r.guardrail_block_rate,
                "citation_compliance_rate": r.citation_compliance_rate,
                "execution_time_ms": r.execution_time_ms,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in runs
        ],
    }


@router.get("/runs/{run_id}")
def get_run_detail(run_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Retrieve a batch run summary and all associated results."""
    run = get_evaluation_run(db, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation run '{run_id}' not found.",
        )
    return {
        "summary": run.summary_json,
        "results": [_serialize_result(r, include_details=True) for r in run.results],
    }
