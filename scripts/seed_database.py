"""Initialize SQLite schema, seed built-in datasets, default guardrail policy, and baseline runs."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.dataset_routes import validate_dataset_payload
from app.config import get_settings
from app.core.evaluator import evaluate_batch
from app.core.guardrails import DEFAULT_GUARDRAIL_RULES
from app.database.database import init_db, session_scope
from app.database.repository import (
    create_or_update_dataset,
    list_evaluation_runs,
    save_evaluation_run,
    save_guardrail_config,
    upsert_model_config,
)

BUILTIN_DATASETS = [
    ("sample_evaluation_dataset.json", "Sample Evaluation Dataset", "general"),
    ("rag_test_dataset.json", "RAG Test Dataset", "rag"),
    ("guardrail_test_dataset.json", "Guardrail Test Dataset", "guardrail"),
]


def seed_all(run_baselines: bool = True) -> dict[str, int]:
    settings = get_settings()
    settings.ensure_directories()
    init_db()

    seeded_datasets = 0
    total_cases = 0
    seeded_runs = 0

    with session_scope() as db:
        # 1. Default guardrail profile
        save_guardrail_config(db, name="default", rules=DEFAULT_GUARDRAIL_RULES, set_active=True)

        # 2. Default model configurations
        upsert_model_config(
            db,
            {
                "name": "deterministic-v1",
                "provider": "deterministic",
                "model_name": "heuristic-v1",
                "evaluation_mode": "deterministic",
                "temperature": 0.0,
                "system_prompt": "Deterministic offline evaluation mode.",
            },
        )
        upsert_model_config(
            db,
            {
                "name": "gemini-judge-optional",
                "provider": "google-genai",
                "model_name": settings.gemini_model,
                "evaluation_mode": "gemini",
                "temperature": 0.0,
                "system_prompt": "Impartial AI evaluation judge using structured JSON output.",
            },
        )

        existing_run_names = {r.name for r in list_evaluation_runs(db, limit=100)}

        # 3. Seed datasets from datasets/ folder
        for filename, fallback_name, ds_type in BUILTIN_DATASETS:
            path = settings.datasets_dir / filename
            if not path.exists():
                print(f"[SKIP] Missing dataset file: {path}")
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            validated = validate_dataset_payload(raw, max_items=settings.max_dataset_items)
            ds_name = raw.get("name", fallback_name) if isinstance(raw, dict) else fallback_name
            desc = raw.get("description", "") if isinstance(raw, dict) else ""

            ds = create_or_update_dataset(
                db=db,
                name=ds_name,
                description=desc,
                filename=filename,
                dataset_type=ds_type,
                items=validated,
                replace_items=True,
            )
            seeded_datasets += 1
            total_cases += ds.item_count
            print(f"[OK] Seeded dataset '{ds.name}' ({ds.item_count} test cases)")

            baseline_name = f"Baseline — {ds.name}"
            if run_baselines and baseline_name not in existing_run_names:
                summary, results = evaluate_batch(
                    items=validated,
                    run_name=baseline_name,
                    dataset_name=ds.name,
                    evaluation_mode="deterministic",
                    model_config_name="deterministic-v1",
                    guardrail_rules=DEFAULT_GUARDRAIL_RULES,
                )
                save_evaluation_run(db, summary, results, dataset_id=ds.id)
                seeded_runs += 1
                print(
                    f"     -> Baseline run complete: passed={summary['passed_tests']}/{summary['total_tests']}, "
                    f"avg_score={summary['avg_overall_score']:.3f}, halluc_rate={summary['hallucination_rate']:.3f}, "
                    f"block_rate={summary['guardrail_block_rate']:.3f}, time={summary['execution_time_ms']:.1f}ms"
                )

    return {
        "datasets": seeded_datasets,
        "test_cases": total_cases,
        "baseline_runs": seeded_runs,
    }


if __name__ == "__main__":
    stats = seed_all(run_baselines=True)
    print(f"\nSeeding finished: {stats}")
