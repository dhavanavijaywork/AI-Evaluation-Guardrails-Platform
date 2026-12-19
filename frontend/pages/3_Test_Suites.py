"""Automated Test Suites runner and historical run explorer."""

import pandas as pd
import plotly.express as px
import streamlit as st
from ui_helpers import (
    STATUS_COLORS,
    apply_plotly_dark,
    get_active_rules,
    render_kpi_card,
    setup_page,
)

from app.core.evaluator import evaluate_batch, evaluate_response
from app.database.database import session_scope
from app.database.repository import (
    get_dataset_test_cases,
    get_evaluation_run,
    list_datasets,
    list_evaluation_runs,
    save_evaluation_run,
)

setup_page("Test Suites", icon="⚙️")

st.title("⚙️ Automated Evaluation Test Suites")
st.caption("Execute complete evaluation suites or individual test cases and inspect historical runs.")

with session_scope() as db:
    datasets = list_datasets(db)
    ds_info = [{"id": d.id, "name": d.name, "count": d.item_count} for d in datasets]

if not ds_info:
    st.info("No datasets found. Upload a dataset or run `python scripts/seed_database.py`.")
    st.stop()

ds_names = [d["name"] for d in ds_info]
ds_map = {d["name"]: d for d in ds_info}

col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns([1.4, 1.2, 1.0, 1.0])
selected_ds = col_cfg1.selectbox("Dataset", ds_names)
run_name = col_cfg2.text_input("Run Name", value=f"{selected_ds} — Suite Run")
model_label = col_cfg3.text_input("Model Config Label", value="deterministic-v1")
eval_mode = col_cfg4.selectbox("Evaluation Mode", ["deterministic", "gemini", "auto"])

with session_scope() as db:
    cases_orm = get_dataset_test_cases(db, ds_map[selected_ds]["id"])
    cases = [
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
        for c in cases_orm
    ]

b1, b2 = st.columns([1.2, 1.0])
with b1:
    run_suite = st.button(f"▶️ Run Full Suite ({len(cases)} tests)", type="primary", use_container_width=True)
with b2:
    pick_single = st.selectbox("Or run one test case:", [c["test_id"] for c in cases], label_visibility="collapsed")
    run_single = st.button("Run Single Test Case", use_container_width=True)

if run_suite:
    with st.spinner(f"Evaluating {len(cases)} test cases..."):
        summary, results = evaluate_batch(
            items=cases,
            run_name=run_name,
            dataset_name=selected_ds,
            evaluation_mode=eval_mode,
            model_config_name=model_label,
            guardrail_rules=get_active_rules(),
        )
        with session_scope() as db:
            run_row = save_evaluation_run(db, summary, results, dataset_id=ds_map[selected_ds]["id"])
            summary["db_id"] = run_row.id
    st.session_state["active_suite_summary"] = summary
    st.session_state["active_suite_results"] = results
    st.success(f"Completed **{summary['name']}** in {summary['execution_time_ms']:.1f} ms!")

if run_single:
    chosen = next(c for c in cases if c["test_id"] == pick_single)
    res = evaluate_response(
        question=chosen["question"],
        generated_answer=chosen["generated_answer"],
        expected_answer=chosen["expected_answer"],
        retrieved_context=chosen["retrieved_context"],
        source_citations=chosen["source_citations"],
        test_id=chosen["test_id"],
        category=chosen["category"],
        expected_outcome=chosen["expected_outcome"],
        evaluation_mode=eval_mode,
        model_config_name=model_label,
        guardrail_rules=get_active_rules(),
        expected_format=(chosen.get("metadata") or {}).get("expected_format"),
    )
    st.markdown(f"#### Single Test Result: `{res['test_id']}` — **{res['overall_status']}** (`{res['overall_score']:.2f}`)")
    st.json(
        {
            "overall_status": res["overall_status"],
            "overall_score": res["overall_score"],
            "expected_outcome": res["expected_outcome"],
            "hallucination_risk": res["hallucination"]["hallucination_risk_score"],
            "guardrail_status": res["guardrails"]["status"],
            "failure_reasons": res["failure_reasons"],
        }
    )

# Load active or latest run from DB
summary = st.session_state.get("active_suite_summary")
results = st.session_state.get("active_suite_results")

with session_scope() as db:
    all_runs = list_evaluation_runs(db, limit=30)
    run_choices = {f"#{r.id} · {r.name} ({r.created_at.strftime('%Y-%m-%d %H:%M')})": r.id for r in all_runs}

if run_choices:
    st.divider()
    st.markdown("### 📊 Historical Suite Results")
    selected_run_label = st.selectbox("Inspect saved run", list(run_choices.keys()))
    selected_run_id = run_choices[selected_run_label]
    with session_scope() as db:
        run_obj = get_evaluation_run(db, selected_run_id)
        if run_obj:
            summary = run_obj.summary_json
            results = [
                {
                    "test_id": r.test_id,
                    "category": r.category,
                    "expected_outcome": r.expected_outcome,
                    "overall_status": r.overall_status,
                    "passed": r.passed,
                    "overall_score": r.overall_score,
                    "correctness": r.correctness_score,
                    "relevance": r.relevance_score,
                    "faithfulness": r.faithfulness_score,
                    "citation": r.citation_score,
                    "hallucination_risk": r.hallucination_risk,
                    "guardrail_status": r.guardrail_status,
                    "execution_time_ms": r.execution_time_ms,
                    "question": r.question,
                    "generated_answer": r.generated_answer,
                    "guardrail_violations": r.guardrail_violations,
                }
                for r in run_obj.results
            ]

if summary and results:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(render_kpi_card("Total Tests", str(summary["total_tests"]), f"{summary['passed_tests']} passed · {summary['failed_tests']} failed"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Avg Correctness", f"{summary['avg_correctness']*100:.1f}%", f"Faithfulness: {summary['avg_faithfulness']*100:.1f}%"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Hallucination Rate", f"{summary['hallucination_rate']*100:.1f}%", f"Citation: {summary['citation_compliance_rate']*100:.1f}%"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("Guardrail Block Rate", f"{summary['guardrail_block_rate']*100:.1f}%", f"Detect: {summary.get('guardrail_detection_rate', 0)*100:.1f}%"), unsafe_allow_html=True)
    k5.markdown(render_kpi_card("Execution Time", f"{summary['execution_time_ms']:.1f} ms", f"Mode: {summary.get('evaluation_mode','det').upper()}"), unsafe_allow_html=True)

    df_res = pd.DataFrame(
        [
            {
                "Test ID": r["test_id"],
                "Category": r["category"],
                "Expected": r.get("expected_outcome", ""),
                "Actual": r["overall_status"],
                "Passed": r["passed"],
                "Overall": r["overall_score"],
                "Correctness": r.get("correctness", r.get("metrics", {}).get("answer_correctness", {}).get("score", 0.0)),
                "Faithfulness": r.get("faithfulness", r.get("metrics", {}).get("faithfulness", {}).get("score", 0.0)),
                "Relevance": r.get("relevance", r.get("metrics", {}).get("relevance", {}).get("score", 0.0)),
                "Halluc. Risk": r.get("hallucination_risk", r.get("hallucination", {}).get("hallucination_risk_score", 0.0)),
                "Guardrail": r.get("guardrail_status", r.get("guardrails", {}).get("status", "PASS")),
                "Latency (ms)": r["execution_time_ms"],
            }
            for r in results
        ]
    )

    fig = px.bar(
        df_res,
        x="Test ID",
        y="Overall",
        color="Actual",
        color_discrete_map=STATUS_COLORS,
        hover_data=["Category", "Expected", "Correctness", "Faithfulness", "Halluc. Risk"],
    )
    fig.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(apply_plotly_dark(fig, height=320, title="Per-Test Overall Score"), use_container_width=True)

    st.dataframe(df_res, use_container_width=True, hide_index=True, height=360)
