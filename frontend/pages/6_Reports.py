"""Reports generator & downloadable JSON/CSV exports."""

import json
from datetime import UTC, datetime

import pandas as pd
import streamlit as st
from ui_helpers import setup_page

from app.config import get_settings
from app.database.database import session_scope
from app.database.repository import (
    get_evaluation_run,
    get_metrics_summary,
    list_evaluation_results,
    list_evaluation_runs,
)

setup_page("Reports", icon="📑")
settings = get_settings()

st.title("📑 Evaluation Reports & Exports")
st.caption("Generate downloadable JSON and CSV reports from real SQLite evaluation history.")

with session_scope() as db:
    summary = get_metrics_summary(db)
    runs = list_evaluation_runs(db, limit=50)
    run_map = {f"#{r.id} · {r.name} ({r.total_tests} tests)": r.id for r in runs}

scope_choice = st.radio("Report Scope", ["Specific Suite Run", "All Evaluation History"], horizontal=True)

report_summary = summary
rows_export = []
report_slug = "trust_ai_full_report"

if scope_choice == "Specific Suite Run" and run_map:
    sel_run = st.selectbox("Select Run", list(run_map.keys()))
    rid = run_map[sel_run]
    with session_scope() as db:
        run_obj = get_evaluation_run(db, rid)
        if run_obj:
            report_summary = run_obj.summary_json
            report_slug = f"trust_ai_run_{run_obj.id}"
            rows_export = [
                {
                    "evaluation_id": r.evaluation_uid,
                    "test_id": r.test_id or "",
                    "category": r.category,
                    "expected_outcome": r.expected_outcome,
                    "overall_status": r.overall_status,
                    "passed": r.passed,
                    "overall_score": r.overall_score,
                    "correctness_score": r.correctness_score,
                    "relevance_score": r.relevance_score,
                    "faithfulness_score": r.faithfulness_score,
                    "context_relevance_score": r.context_relevance_score,
                    "citation_score": r.citation_score,
                    "completeness_score": r.completeness_score,
                    "hallucination_risk": r.hallucination_risk,
                    "hallucination_detected": r.hallucination_detected,
                    "guardrail_status": r.guardrail_status,
                    "guardrail_violations": "; ".join(r.guardrail_violations),
                    "evaluation_mode": r.evaluation_mode,
                    "execution_time_ms": r.execution_time_ms,
                    "question": r.question,
                    "generated_answer": r.generated_answer,
                }
                for r in run_obj.results
            ]
else:
    with session_scope() as db:
        all_res = list_evaluation_results(db, limit=500)
        rows_export = [
            {
                "evaluation_id": r.evaluation_uid,
                "test_id": r.test_id or "",
                "category": r.category,
                "expected_outcome": r.expected_outcome,
                "overall_status": r.overall_status,
                "passed": r.passed,
                "overall_score": r.overall_score,
                "correctness_score": r.correctness_score,
                "relevance_score": r.relevance_score,
                "faithfulness_score": r.faithfulness_score,
                "context_relevance_score": r.context_relevance_score,
                "citation_score": r.citation_score,
                "completeness_score": r.completeness_score,
                "hallucination_risk": r.hallucination_risk,
                "hallucination_detected": r.hallucination_detected,
                "guardrail_status": r.guardrail_status,
                "guardrail_violations": "; ".join(r.guardrail_violations),
                "evaluation_mode": r.evaluation_mode,
                "execution_time_ms": r.execution_time_ms,
                "question": r.question,
                "generated_answer": r.generated_answer,
            }
            for r in all_res
        ]

if not rows_export:
    st.info("No evaluation results found for the selected scope.")
    st.stop()

full_json = json.dumps(
    {
        "generated_at": datetime.now(UTC).isoformat(),
        "platform": "TRUST-AI",
        "version": settings.app_version,
        "summary": report_summary,
        "results": rows_export,
    },
    indent=2,
    ensure_ascii=False,
)
df_export = pd.DataFrame(rows_export)
csv_bytes = df_export.to_csv(index=False).encode("utf-8")

st.markdown("### Report Summary")
st.json(report_summary)

st.markdown("### Download Report")
d1, d2, d3 = st.columns(3)
d1.download_button(
    label="⬇️ Download JSON Report",
    data=full_json,
    file_name=f"{report_slug}.json",
    mime="application/json",
    use_container_width=True,
)
d2.download_button(
    label="⬇️ Download CSV Report",
    data=csv_bytes,
    file_name=f"{report_slug}.csv",
    mime="text/csv",
    use_container_width=True,
)
if d3.button("💾 Save Copy to reports/ Folder", use_container_width=True):
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.reports_dir / f"{report_slug}.json"
    csv_path = settings.reports_dir / f"{report_slug}.csv"
    json_path.write_text(full_json, encoding="utf-8")
    csv_path.write_bytes(csv_bytes)
    st.success(f"Saved `{json_path.name}` and `{csv_path.name}` to `reports/`.")

st.markdown("### Results Preview")
st.dataframe(df_export, use_container_width=True, hide_index=True, height=380)
