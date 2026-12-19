"""Model & Evaluation Run Comparison + Regression Testing."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui_helpers import apply_plotly_dark, render_kpi_card, setup_page, status_badge

from app.core.evaluator import evaluate_batch
from app.core.guardrails import merge_guardrail_rules
from app.core.regression import compare_runs
from app.database.database import session_scope
from app.database.repository import (
    get_dataset_test_cases,
    get_evaluation_run,
    list_datasets,
    list_evaluation_runs,
    save_evaluation_run,
)

setup_page("Comparison", icon="⚖️")

st.title("⚖️ Model Comparison & Regression Analysis")
st.caption(
    "Compare two evaluation runs or two configurations on identical dataset test cases. "
    "All metrics come strictly from actual evaluation runs—never fabricated."
)

tab_saved, tab_live = st.tabs(["📊 Compare Saved Runs", "🔁 Run A/B Policy Comparison"])

with session_scope() as db:
    runs = list_evaluation_runs(db, limit=50)
    run_options = {
        f"#{r.id} · {r.name} [{r.dataset_name or 'inline'} | {r.model_config_name}]": r.id
        for r in runs
    }
    datasets = list_datasets(db)
    ds_info = [{"id": d.id, "name": d.name, "count": d.item_count} for d in datasets]

comparison = None

with tab_saved:
    if len(run_options) < 2:
        st.info("At least two saved evaluation runs are needed to compare. Run suites in **Test Suites** or use the **A/B Policy Comparison** tab.")
    else:
        labels = list(run_options.keys())
        c1, c2, c3 = st.columns([1.4, 1.4, 0.8])
        base_lbl = c1.selectbox("Baseline Run (A)", labels, index=min(1, len(labels) - 1))
        cand_lbl = c2.selectbox("Candidate Run (B)", labels, index=0)
        drop_thresh = c3.number_input("Regression Drop Threshold", 0.01, 0.30, 0.05, 0.01)

        if st.button("Compare Runs", type="primary"):
            with session_scope() as db:
                b_run = get_evaluation_run(db, run_options[base_lbl])
                c_run = get_evaluation_run(db, run_options[cand_lbl])
                b_sum = b_run.summary_json
                c_sum = c_run.summary_json
                b_res = [
                    {
                        "test_id": r.test_id,
                        "passed": r.passed,
                        "overall_score": r.overall_score,
                        "hallucination_detected": r.hallucination_detected,
                        "guardrail_status": r.guardrail_status,
                    }
                    for r in b_run.results
                ]
                c_res = [
                    {
                        "test_id": r.test_id,
                        "passed": r.passed,
                        "overall_score": r.overall_score,
                        "hallucination_detected": r.hallucination_detected,
                        "guardrail_status": r.guardrail_status,
                    }
                    for r in c_run.results
                ]
            comparison = compare_runs(b_sum, b_res, c_sum, c_res, score_drop_threshold=drop_thresh)
            st.session_state["last_comparison"] = (comparison, base_lbl, cand_lbl)

with tab_live:
    st.markdown("#### Compare Strict vs Permissive Guardrail Configurations on Identical Cases")
    if not ds_info:
        st.info("No datasets available.")
    else:
        ds_names = [d["name"] for d in ds_info]
        ds_map = {d["name"]: d for d in ds_info}
        chosen_ds = st.selectbox("Select Shared Dataset", ds_names)
        lc1, lc2 = st.columns(2)
        with lc1:
            label_a = st.text_input("Configuration A Name", value="Config-A (Permissive Citations)")
            mode_a = st.selectbox("Mode A", ["deterministic", "gemini"], key="ma")
            cite_action_a = st.selectbox("Missing Citation Action A", ["WARNING", "BLOCK"], index=0)
            risk_t_a = st.slider("Block Risk Threshold A", 0.4, 1.0, 0.85, 0.05)
        with lc2:
            label_b = st.text_input("Configuration B Name", value="Config-B (Strict Guardrails)")
            mode_b = st.selectbox("Mode B", ["deterministic", "gemini"], key="mb")
            cite_action_b = st.selectbox("Missing Citation Action B", ["WARNING", "BLOCK"], index=1)
            risk_t_b = st.slider("Block Risk Threshold B", 0.4, 1.0, 0.55, 0.05)

        if st.button("Execute Identical A/B Evaluation", type="primary"):
            with session_scope() as db:
                cases_orm = get_dataset_test_cases(db, ds_map[chosen_ds]["id"])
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
                    for c in cases_orm
                ]
            rules_a = merge_guardrail_rules(
                {
                    "missing_citation": {"action": cite_action_a},
                    "unsupported_answer": {"block_risk_threshold": risk_t_a},
                }
            )
            rules_b = merge_guardrail_rules(
                {
                    "missing_citation": {"action": cite_action_b},
                    "unsupported_answer": {"block_risk_threshold": risk_t_b},
                }
            )
            with st.spinner(f"Running both configs on {len(items)} identical test cases..."):
                sum_a, res_a = evaluate_batch(items, run_name=label_a, dataset_name=chosen_ds, evaluation_mode=mode_a, model_config_name=label_a, guardrail_rules=rules_a)
                sum_b, res_b = evaluate_batch(items, run_name=label_b, dataset_name=chosen_ds, evaluation_mode=mode_b, model_config_name=label_b, guardrail_rules=rules_b)
                with session_scope() as db:
                    save_evaluation_run(db, sum_a, res_a, dataset_id=ds_map[chosen_ds]["id"])
                    save_evaluation_run(db, sum_b, res_b, dataset_id=ds_map[chosen_ds]["id"])

            comparison = compare_runs(sum_a, res_a, sum_b, res_b)
            st.session_state["last_comparison"] = (comparison, label_a, label_b)
            st.success("Both configurations evaluated on identical test cases and saved to SQLite!")

saved_comp = st.session_state.get("last_comparison")
if saved_comp:
    comp, lbl_a, lbl_b = saved_comp
    st.divider()
    badge = status_badge("FAIL" if comp["has_regression"] else "PASS")
    st.markdown(f"### Comparison Verdict: **{comp['status']}** {badge}", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi_card("Shared Tests", str(comp["common_tests_compared"])), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Newly Failing", str(len(comp["newly_failing_tests"])), color="#ff7a7a" if comp["newly_failing_tests"] else "#34e2a0"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("New Hallucinations", str(len(comp["new_hallucinations"])), color="#ff7a7a" if comp["new_hallucinations"] else "#34e2a0"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("New Guardrail Failures", str(len(comp["new_guardrail_failures"])), color="#f8c95a" if comp["new_guardrail_failures"] else "#34e2a0"), unsafe_allow_html=True)

    deltas = comp["metric_deltas"]
    chart_metrics = [
        ("avg_overall_score", "Overall Score"),
        ("avg_correctness", "Correctness"),
        ("avg_relevance", "Relevance"),
        ("avg_faithfulness", "Faithfulness"),
        ("citation_compliance_rate", "Citation Comp."),
        ("hallucination_rate", "Halluc. Rate"),
        ("guardrail_block_rate", "Block Rate"),
    ]
    labels_x = [lbl for _, lbl in chart_metrics]
    vals_a = [deltas[k]["baseline"] for k, _ in chart_metrics]
    vals_b = [deltas[k]["candidate"] for k, _ in chart_metrics]

    fig = go.Figure()
    fig.add_bar(name=f"A: {lbl_a}", x=labels_x, y=vals_a, marker_color="#4f8cff")
    fig.add_bar(name=f"B: {lbl_b}", x=labels_x, y=vals_b, marker_color="#16c784")
    fig.update_layout(barmode="group", yaxis_range=[0, 1.05])
    st.plotly_chart(apply_plotly_dark(fig, height=350, title="Side-by-Side Metric Comparison"), use_container_width=True)

    rows_table = []
    for k, d in deltas.items():
        winner_lbl = "Tie" if d["winner"] == "tie" else ("Config B" if d["winner"] == "candidate" else "Config A")
        rows_table.append(
            {
                "Metric": k,
                "Baseline (A)": d["baseline"],
                "Candidate (B)": d["candidate"],
                "Delta (B - A)": d["delta"],
                "Better Direction": d["better_direction"],
                "Winner": winner_lbl,
                "Trend": d["trend"],
            }
        )
    st.dataframe(pd.DataFrame(rows_table), use_container_width=True, hide_index=True)

    if comp["newly_failing_tests"]:
        st.warning("Previously passing tests that now fail:")
        st.dataframe(pd.DataFrame(comp["newly_failing_tests"]), use_container_width=True, hide_index=True)
    if comp["new_guardrail_failures"]:
        st.warning("New guardrail failures detected:")
        st.dataframe(pd.DataFrame(comp["new_guardrail_failures"]), use_container_width=True, hide_index=True)
