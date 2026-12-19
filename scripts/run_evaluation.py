"""CLI runner to execute an evaluation suite and export JSON & CSV reports."""

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.dataset_routes import validate_dataset_payload
from app.config import get_settings
from app.core.evaluator import evaluate_batch
from app.core.guardrails import DEFAULT_GUARDRAIL_RULES
from app.database.database import init_db, session_scope
from app.database.repository import get_dataset_by_name_or_id, save_evaluation_run


def export_csv(path: Path, results: list[dict]) -> None:
    fieldnames = [
        "evaluation_id",
        "test_id",
        "category",
        "expected_outcome",
        "overall_status",
        "passed",
        "overall_score",
        "correctness_score",
        "relevance_score",
        "faithfulness_score",
        "citation_score",
        "hallucination_risk",
        "hallucination_detected",
        "guardrail_status",
        "guardrail_violations",
        "execution_time_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            m = r["metrics"]
            writer.writerow(
                {
                    "evaluation_id": r["evaluation_id"],
                    "test_id": r.get("test_id", ""),
                    "category": r.get("category", ""),
                    "expected_outcome": r.get("expected_outcome", ""),
                    "overall_status": r["overall_status"],
                    "passed": r["passed"],
                    "overall_score": r["overall_score"],
                    "correctness_score": m["answer_correctness"]["score"],
                    "relevance_score": m["relevance"]["score"],
                    "faithfulness_score": m["faithfulness"]["score"],
                    "citation_score": m["citation_validation"]["score"],
                    "hallucination_risk": r["hallucination"]["hallucination_risk_score"],
                    "hallucination_detected": r["hallucination"]["hallucination_detected"],
                    "guardrail_status": r["guardrails"]["status"],
                    "guardrail_violations": "; ".join(r["guardrails"]["triggered_rules"]),
                    "execution_time_ms": r["execution_time_ms"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a TRUST-AI evaluation suite from CLI.")
    parser.add_argument(
        "--dataset",
        default="datasets/sample_evaluation_dataset.json",
        help="Path to JSON dataset file relative to project root.",
    )
    parser.add_argument("--mode", default="deterministic", choices=["deterministic", "gemini", "auto"])
    parser.add_argument("--name", default="CLI Evaluation Run")
    parser.add_argument("--output-prefix", default="sample_evaluation_report")
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_directories()
    init_db()

    dataset_path = (PROJECT_ROOT / args.dataset).resolve()
    if not dataset_path.exists():
        raise SystemExit(f"Dataset file not found: {dataset_path}")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    items = validate_dataset_payload(raw, max_items=settings.max_dataset_items)
    ds_name = raw.get("name", dataset_path.stem) if isinstance(raw, dict) else dataset_path.stem

    summary, results = evaluate_batch(
        items=items,
        run_name=args.name,
        dataset_name=ds_name,
        evaluation_mode=args.mode,
        model_config_name=f"cli-{args.mode}",
        guardrail_rules=DEFAULT_GUARDRAIL_RULES,
    )

    if not args.no_persist:
        with session_scope() as db:
            ds_row = get_dataset_by_name_or_id(db, ds_name)
            save_evaluation_run(db, summary, results, dataset_id=ds_row.id if ds_row else None)

    json_out = settings.reports_dir / f"{args.output_prefix}.json"
    csv_out = settings.reports_dir / f"{args.output_prefix}.csv"

    json_out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "platform": "TRUST-AI",
                "version": settings.app_version,
                "summary": summary,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    export_csv(csv_out, results)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved reports:\n  - {json_out}\n  - {csv_out}")


if __name__ == "__main__":
    main()
