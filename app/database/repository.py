"""Repository functions encapsulating SQLAlchemy CRUD and aggregation queries."""

from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.database.models import (
    Dataset,
    EvaluationResult,
    EvaluationRun,
    GuardrailConfiguration,
    ModelConfiguration,
    TestCase,
)


def create_or_update_dataset(
    db: Session,
    name: str,
    description: str = "",
    filename: str = "",
    dataset_type: str = "general",
    items: list[dict[str, Any]] | None = None,
    replace_items: bool = True,
) -> Dataset:
    """Upsert a dataset and optionally replace its test cases without duplicates."""
    dataset = db.execute(select(Dataset).where(Dataset.name == name)).scalar_one_or_none()
    if dataset is None:
        dataset = Dataset(
            name=name,
            description=description,
            filename=filename,
            dataset_type=dataset_type,
        )
        db.add(dataset)
        db.flush()
    else:
        if description:
            dataset.description = description
        if filename:
            dataset.filename = filename
        if dataset_type:
            dataset.dataset_type = dataset_type

    if items is not None:
        if replace_items:
            db.query(TestCase).filter(TestCase.dataset_id == dataset.id).delete()
            db.flush()
        existing_ids = {
            row[0]
            for row in db.execute(
                select(TestCase.test_id).where(TestCase.dataset_id == dataset.id)
            ).all()
        }
        for item in items:
            tid = str(item.get("test_id", "")).strip()
            if not tid:
                continue
            if tid in existing_ids:
                existing = db.execute(
                    select(TestCase).where(
                        TestCase.dataset_id == dataset.id, TestCase.test_id == tid
                    )
                ).scalar_one_or_none()
                if existing:
                    existing.question = item.get("question", "")
                    existing.expected_answer = item.get("expected_answer", "")
                    existing.generated_answer = item.get("generated_answer", "")
                    existing.retrieved_context = item.get("retrieved_context", [])
                    existing.source_citations = item.get("source_citations", [])
                    existing.expected_outcome = item.get("expected_outcome", "PASS")
                    existing.category = item.get("category", "general")
                    existing.metadata_json = item.get("metadata", {})
            else:
                db.add(
                    TestCase(
                        dataset_id=dataset.id,
                        test_id=tid,
                        question=item.get("question", ""),
                        expected_answer=item.get("expected_answer", ""),
                        generated_answer=item.get("generated_answer", ""),
                        retrieved_context=item.get("retrieved_context", []),
                        source_citations=item.get("source_citations", []),
                        expected_outcome=item.get("expected_outcome", "PASS"),
                        category=item.get("category", "general"),
                        metadata_json=item.get("metadata", {}),
                    )
                )
                existing_ids.add(tid)
        db.flush()
        dataset.item_count = (
            db.execute(
                select(func.count(TestCase.id)).where(TestCase.dataset_id == dataset.id)
            ).scalar_one()
        )
    db.commit()
    db.refresh(dataset)
    return dataset


def list_datasets(db: Session) -> list[Dataset]:
    return list(db.execute(select(Dataset).order_by(Dataset.name)).scalars().all())


def get_dataset_by_name_or_id(db: Session, identifier: str | int) -> Dataset | None:
    if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
        ds = db.get(Dataset, int(identifier))
        if ds is not None:
            return ds
    return db.execute(select(Dataset).where(Dataset.name == str(identifier))).scalar_one_or_none()


def get_dataset_test_cases(db: Session, dataset_id: int) -> list[TestCase]:
    return list(
        db.execute(
            select(TestCase).where(TestCase.dataset_id == dataset_id).order_by(TestCase.id)
        )
        .scalars()
        .all()
    )


def add_or_update_test_case(db: Session, dataset_id: int, item: dict[str, Any]) -> TestCase:
    tid = str(item["test_id"]).strip()
    existing = db.execute(
        select(TestCase).where(TestCase.dataset_id == dataset_id, TestCase.test_id == tid)
    ).scalar_one_or_none()
    if existing:
        existing.question = item.get("question", "")
        existing.expected_answer = item.get("expected_answer", "")
        existing.generated_answer = item.get("generated_answer", "")
        existing.retrieved_context = item.get("retrieved_context", [])
        existing.source_citations = item.get("source_citations", [])
        existing.expected_outcome = item.get("expected_outcome", "PASS")
        existing.category = item.get("category", "general")
        existing.metadata_json = item.get("metadata", {})
        tc = existing
    else:
        tc = TestCase(
            dataset_id=dataset_id,
            test_id=tid,
            question=item.get("question", ""),
            expected_answer=item.get("expected_answer", ""),
            generated_answer=item.get("generated_answer", ""),
            retrieved_context=item.get("retrieved_context", []),
            source_citations=item.get("source_citations", []),
            expected_outcome=item.get("expected_outcome", "PASS"),
            category=item.get("category", "general"),
            metadata_json=item.get("metadata", {}),
        )
        db.add(tc)
    db.flush()
    ds = db.get(Dataset, dataset_id)
    if ds:
        ds.item_count = (
            db.execute(
                select(func.count(TestCase.id)).where(TestCase.dataset_id == dataset_id)
            ).scalar_one()
        )
    db.commit()
    db.refresh(tc)
    return tc


def delete_test_case(db: Session, dataset_id: int, test_id: str) -> bool:
    tc = db.execute(
        select(TestCase).where(TestCase.dataset_id == dataset_id, TestCase.test_id == test_id)
    ).scalar_one_or_none()
    if not tc:
        return False
    db.delete(tc)
    db.flush()
    ds = db.get(Dataset, dataset_id)
    if ds:
        ds.item_count = (
            db.execute(
                select(func.count(TestCase.id)).where(TestCase.dataset_id == dataset_id)
            ).scalar_one()
        )
    db.commit()
    return True


def delete_dataset(db: Session, dataset_id: int) -> bool:
    ds = db.get(Dataset, dataset_id)
    if not ds:
        return False
    db.delete(ds)
    db.commit()
    return True


def save_evaluation_result(db: Session, payload: dict[str, Any], run_id: int | None = None) -> EvaluationResult:
    """Persist a single evaluation result dictionary."""
    metrics = payload.get("metrics", {})
    hallucination = payload.get("hallucination", {})
    guardrails = payload.get("guardrails", {})
    citation = payload.get("citation_validation", {})

    record = EvaluationResult(
        evaluation_uid=payload["evaluation_id"],
        run_id=run_id,
        test_id=payload.get("test_id"),
        category=payload.get("category", "ad-hoc"),
        model_config_name=payload.get("model_config_name", "default"),
        evaluation_mode=payload.get("evaluation_mode", "deterministic"),
        question=payload.get("question", ""),
        expected_answer=payload.get("expected_answer", ""),
        generated_answer=payload.get("generated_answer", ""),
        retrieved_context=payload.get("retrieved_context", []),
        source_citations=payload.get("source_citations", []),
        expected_outcome=payload.get("expected_outcome", ""),
        overall_score=float(payload.get("overall_score", 0.0)),
        overall_status=payload.get("overall_status", "PASS"),
        passed=bool(payload.get("passed", False)),
        correctness_score=float(metrics.get("answer_correctness", {}).get("score", 0.0)),
        relevance_score=float(metrics.get("relevance", {}).get("score", 0.0)),
        faithfulness_score=float(metrics.get("faithfulness", {}).get("score", 0.0)),
        context_relevance_score=float(metrics.get("context_relevance", {}).get("score", 0.0)),
        citation_score=float(metrics.get("citation_validation", {}).get("score", 0.0)),
        completeness_score=float(metrics.get("response_completeness", {}).get("score", 0.0)),
        hallucination_risk=float(hallucination.get("hallucination_risk_score", 0.0)),
        hallucination_detected=bool(hallucination.get("hallucination_detected", False)),
        guardrail_status=guardrails.get("status", "PASS"),
        guardrail_violations=guardrails.get("triggered_rules", []),
        metrics_json=metrics,
        hallucination_json=hallucination,
        guardrail_json=guardrails,
        judge_json=payload.get("llm_judge", {}),
        citation_json=citation,
        execution_time_ms=float(payload.get("execution_time_ms", 0.0)),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def save_evaluation_run(
    db: Session,
    run_summary: dict[str, Any],
    results_payloads: list[dict[str, Any]],
    dataset_id: int | None = None,
) -> EvaluationRun:
    """Persist a batch EvaluationRun together with all individual EvaluationResult rows."""
    run = EvaluationRun(
        run_uid=run_summary["run_id"],
        name=run_summary["name"],
        dataset_id=dataset_id,
        dataset_name=run_summary.get("dataset_name", ""),
        model_config_name=run_summary.get("model_config_name", "default"),
        evaluation_mode=run_summary.get("evaluation_mode", "deterministic"),
        total_tests=int(run_summary["total_tests"]),
        passed_tests=int(run_summary["passed_tests"]),
        failed_tests=int(run_summary["failed_tests"]),
        avg_overall_score=float(run_summary["avg_overall_score"]),
        avg_correctness=float(run_summary["avg_correctness"]),
        avg_relevance=float(run_summary["avg_relevance"]),
        avg_faithfulness=float(run_summary["avg_faithfulness"]),
        hallucination_rate=float(run_summary["hallucination_rate"]),
        guardrail_block_rate=float(run_summary["guardrail_block_rate"]),
        citation_compliance_rate=float(run_summary["citation_compliance_rate"]),
        execution_time_ms=float(run_summary["execution_time_ms"]),
        summary_json=run_summary,
    )
    db.add(run)
    db.flush()

    for payload in results_payloads:
        metrics = payload.get("metrics", {})
        hallucination = payload.get("hallucination", {})
        guardrails = payload.get("guardrails", {})
        citation = payload.get("citation_validation", {})
        db.add(
            EvaluationResult(
                evaluation_uid=payload["evaluation_id"],
                run_id=run.id,
                test_id=payload.get("test_id"),
                category=payload.get("category", "batch"),
                model_config_name=payload.get("model_config_name", run.model_config_name),
                evaluation_mode=payload.get("evaluation_mode", run.evaluation_mode),
                question=payload.get("question", ""),
                expected_answer=payload.get("expected_answer", ""),
                generated_answer=payload.get("generated_answer", ""),
                retrieved_context=payload.get("retrieved_context", []),
                source_citations=payload.get("source_citations", []),
                expected_outcome=payload.get("expected_outcome", ""),
                overall_score=float(payload.get("overall_score", 0.0)),
                overall_status=payload.get("overall_status", "PASS"),
                passed=bool(payload.get("passed", False)),
                correctness_score=float(metrics.get("answer_correctness", {}).get("score", 0.0)),
                relevance_score=float(metrics.get("relevance", {}).get("score", 0.0)),
                faithfulness_score=float(metrics.get("faithfulness", {}).get("score", 0.0)),
                context_relevance_score=float(metrics.get("context_relevance", {}).get("score", 0.0)),
                citation_score=float(metrics.get("citation_validation", {}).get("score", 0.0)),
                completeness_score=float(metrics.get("response_completeness", {}).get("score", 0.0)),
                hallucination_risk=float(hallucination.get("hallucination_risk_score", 0.0)),
                hallucination_detected=bool(hallucination.get("hallucination_detected", False)),
                guardrail_status=guardrails.get("status", "PASS"),
                guardrail_violations=guardrails.get("triggered_rules", []),
                metrics_json=metrics,
                hallucination_json=hallucination,
                guardrail_json=guardrails,
                judge_json=payload.get("llm_judge", {}),
                citation_json=citation,
                execution_time_ms=float(payload.get("execution_time_ms", 0.0)),
            )
        )
    db.commit()
    db.refresh(run)
    return run


def list_evaluation_results(
    db: Session,
    limit: int = 100,
    offset: int = 0,
    run_id: int | None = None,
    status: str | None = None,
    guardrail_status: str | None = None,
) -> list[EvaluationResult]:
    stmt = select(EvaluationResult).order_by(desc(EvaluationResult.id))
    if run_id is not None:
        stmt = stmt.where(EvaluationResult.run_id == run_id)
    if status:
        stmt = stmt.where(EvaluationResult.overall_status == status.upper())
    if guardrail_status:
        stmt = stmt.where(EvaluationResult.guardrail_status == guardrail_status.upper())
    stmt = stmt.offset(offset).limit(limit)
    return list(db.execute(stmt).scalars().all())


def get_evaluation_result(db: Session, result_id: str | int) -> EvaluationResult | None:
    if isinstance(result_id, int) or (isinstance(result_id, str) and result_id.isdigit()):
        row = db.get(EvaluationResult, int(result_id))
        if row:
            return row
    return db.execute(
        select(EvaluationResult).where(EvaluationResult.evaluation_uid == str(result_id))
    ).scalar_one_or_none()


def list_evaluation_runs(db: Session, limit: int = 50) -> list[EvaluationRun]:
    return list(
        db.execute(select(EvaluationRun).order_by(desc(EvaluationRun.id)).limit(limit))
        .scalars()
        .all()
    )


def get_evaluation_run(db: Session, run_identifier: str | int) -> EvaluationRun | None:
    if isinstance(run_identifier, int) or (
        isinstance(run_identifier, str) and run_identifier.isdigit()
    ):
        row = db.get(EvaluationRun, int(run_identifier))
        if row:
            return row
    return db.execute(
        select(EvaluationRun).where(EvaluationRun.run_uid == str(run_identifier))
    ).scalar_one_or_none()


def get_metrics_summary(db: Session) -> dict[str, Any]:
    """Compute aggregate dashboard KPIs directly from persisted SQLite rows."""
    total = db.execute(select(func.count(EvaluationResult.id))).scalar_one()
    if total == 0:
        return {
            "total_evaluations": 0,
            "total_runs": db.execute(select(func.count(EvaluationRun.id))).scalar_one(),
            "total_datasets": db.execute(select(func.count(Dataset.id))).scalar_one(),
            "avg_overall_score": 0.0,
            "avg_correctness": 0.0,
            "avg_relevance": 0.0,
            "avg_faithfulness": 0.0,
            "hallucination_rate": 0.0,
            "guardrail_violations": 0,
            "guardrail_blocks": 0,
            "guardrail_warnings": 0,
            "test_success_rate": 0.0,
            "citation_compliance_rate": 0.0,
        }

    row = db.execute(
        select(
            func.avg(EvaluationResult.overall_score),
            func.avg(EvaluationResult.correctness_score),
            func.avg(EvaluationResult.relevance_score),
            func.avg(EvaluationResult.faithfulness_score),
            func.avg(EvaluationResult.citation_score),
        )
    ).one()
    passed_count = db.execute(
        select(func.count(EvaluationResult.id)).where(EvaluationResult.passed.is_(True))
    ).scalar_one()
    halluc_count = db.execute(
        select(func.count(EvaluationResult.id)).where(
            EvaluationResult.hallucination_detected.is_(True)
        )
    ).scalar_one()
    block_count = db.execute(
        select(func.count(EvaluationResult.id)).where(EvaluationResult.guardrail_status == "BLOCK")
    ).scalar_one()
    warn_count = db.execute(
        select(func.count(EvaluationResult.id)).where(EvaluationResult.guardrail_status == "WARNING")
    ).scalar_one()

    return {
        "total_evaluations": total,
        "total_runs": db.execute(select(func.count(EvaluationRun.id))).scalar_one(),
        "total_datasets": db.execute(select(func.count(Dataset.id))).scalar_one(),
        "avg_overall_score": round(float(row[0] or 0.0), 4),
        "avg_correctness": round(float(row[1] or 0.0), 4),
        "avg_relevance": round(float(row[2] or 0.0), 4),
        "avg_faithfulness": round(float(row[3] or 0.0), 4),
        "hallucination_rate": round(halluc_count / total, 4),
        "guardrail_violations": block_count + warn_count,
        "guardrail_blocks": block_count,
        "guardrail_warnings": warn_count,
        "test_success_rate": round(passed_count / total, 4),
        "citation_compliance_rate": round(float(row[4] or 0.0), 4),
    }


def get_active_guardrail_config(db: Session) -> GuardrailConfiguration | None:
    return db.execute(
        select(GuardrailConfiguration).where(GuardrailConfiguration.is_active.is_(True))
        .order_by(desc(GuardrailConfiguration.id))
    ).scalars().first()


def save_guardrail_config(
    db: Session, name: str, rules: dict[str, Any], set_active: bool = True
) -> GuardrailConfiguration:
    if set_active:
        db.query(GuardrailConfiguration).update({GuardrailConfiguration.is_active: False})
    existing = db.execute(
        select(GuardrailConfiguration).where(GuardrailConfiguration.name == name)
    ).scalar_one_or_none()
    if existing:
        existing.rules_json = rules
        existing.is_active = set_active
        cfg = existing
    else:
        cfg = GuardrailConfiguration(name=name, rules_json=rules, is_active=set_active)
        db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def upsert_model_config(db: Session, data: dict[str, Any]) -> ModelConfiguration:
    name = data["name"]
    existing = db.execute(
        select(ModelConfiguration).where(ModelConfiguration.name == name)
    ).scalar_one_or_none()
    if existing:
        existing.provider = data.get("provider", existing.provider)
        existing.model_name = data.get("model_name", existing.model_name)
        existing.evaluation_mode = data.get("evaluation_mode", existing.evaluation_mode)
        existing.temperature = float(data.get("temperature", existing.temperature))
        existing.system_prompt = data.get("system_prompt", existing.system_prompt)
        existing.parameters_json = data.get("parameters_json", existing.parameters_json)
        mc = existing
    else:
        mc = ModelConfiguration(
            name=name,
            provider=data.get("provider", "deterministic"),
            model_name=data.get("model_name", "heuristic-v1"),
            evaluation_mode=data.get("evaluation_mode", "deterministic"),
            temperature=float(data.get("temperature", 0.0)),
            system_prompt=data.get("system_prompt", ""),
            parameters_json=data.get("parameters_json", {}),
        )
        db.add(mc)
    db.commit()
    db.refresh(mc)
    return mc


def list_model_configs(db: Session) -> list[ModelConfiguration]:
    return list(
        db.execute(select(ModelConfiguration).order_by(ModelConfiguration.name)).scalars().all()
    )
