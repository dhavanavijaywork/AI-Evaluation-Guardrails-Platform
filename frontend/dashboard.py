"""TRUST-AI Overview Dashboard (main Streamlit entry point)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ui_helpers import (
    STATUS_COLORS,
    apply_plotly_dark,
    render_kpi_card,
    setup_page,
)

from app.config import get_settings
from app.database.database import session_scope
from app.database.repository import (
    get_metrics_summary,
    list_evaluation_results,
    list_evaluation_runs,
)

setup_page("Overview", icon="🛡️")
settings = get_settings()

# Header Banner
mode_label = (
    f"GEMINI LLM-JUDGE ({settings.gemini_model})"
    if settings.effective_evaluation_mode == "gemini"
    else "DETERMINISTIC OFFLINE MODE"
)
st.markdown(
    f"""
    <div class="trust-banner">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <h1>🛡️ TRUST-AI Command Center</h1>
          <p>Automated AI evaluation, hallucination detection, RAG verification, and configurable guardrails.</p>
        </div>
        <span class="trust-mode-pill">● {mode_label}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Pull real data from SQLite
with session_scope() as db:
    summary = get_metrics_summary(db)
    recent_rows = list_evaluation_results(db, limit=150)
    runs = list_evaluation_runs(db, limit=20)
    recent_data = [
        {
            "ID": r.evaluation_uid,
            "Test ID": r.test_id or "ad-hoc",
            "Category": r.category,
            "Mode": r.evaluation_mode,
            "Status": r.overall_status,
            "Overall": r.overall_score,
            "Correctness": r.correctness_score,
            "Relevance": r.relevance_score,
            "Faithfulness": r.faithfulness_score,
            "Citation": r.citation_score,
            "Hallucination Risk": r.hallucination_risk,
            "Hallucination": r.hallucination_detected,
            "Guardrail": r.guardrail_status,
            "Latency (ms)": r.execution_time_ms,
            "Created": r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "",
        }
        for r in recent_rows
    ]
    runs_data = [
        {
            "Run Name": rn.name,
            "Dataset": rn.dataset_name,
            "Tests": rn.total_tests,
            "Passed": rn.passed_tests,
            "Failed": rn.failed_tests,
            "Avg Score": rn.avg_overall_score,
            "Halluc. Rate": rn.hallucination_rate,
            "Created": rn.created_at.strftime("%Y-%m-%d %H:%M") if rn.created_at else "",
        }
        for rn in runs
    ]

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        render_kpi_card(
            "Total Evaluations",
            f"{summary['total_evaluations']:,}",
            f"{summary['total_runs']} suites · {summary['total_datasets']} datasets",
        ),
        unsafe_allow_html=True,
    )
with k2:
    corr = summary["avg_correctness"]
    st.markdown(
        render_kpi_card(
            "Avg Correctness",
            f"{corr * 100:.1f}%",
            f"Overall: {summary['avg_overall_score'] * 100:.1f}%",
            color="#34e2a0" if corr >= 0.65 else "#f8c95a",
        ),
        unsafe_allow_html=True,
    )
with k3:
    h_rate = summary["hallucination_rate"]
    st.markdown(
        render_kpi_card(
            "Hallucination Rate",
            f"{h_rate * 100:.1f}%",
            f"Faithfulness: {summary['avg_faithfulness'] * 100:.1f}%",
            color="#ff7a7a" if h_rate > 0.25 else "#34e2a0",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        render_kpi_card(
            "Guardrail Violations",
            f"{summary['guardrail_violations']:,}",
            f"{summary['guardrail_blocks']} blocks · {summary['guardrail_warnings']} warnings",
            color="#f8c95a" if summary["guardrail_violations"] > 0 else "#34e2a0",
        ),
        unsafe_allow_html=True,
    )
with k5:
    pass_rate = summary["test_success_rate"]
    st.markdown(
        render_kpi_card(
            "Test Success Rate",
            f"{pass_rate * 100:.1f}%",
            f"Citation comp: {summary['citation_compliance_rate'] * 100:.1f}%",
            color="#4f8cff",
        ),
        unsafe_allow_html=True,
    )

if not recent_data:
    st.info(
        "No evaluation records exist in SQLite yet. "
        "Run **scripts/seed_database.py** or execute a suite in **Test Suites** / evaluate a response in **Evaluate Response**."
    )
    st.stop()

df = pd.DataFrame(recent_data)

# Charts Row 1
c1, c2 = st.columns([1.05, 1.35])
with c1:
    status_counts = df["Status"].value_counts().reset_index()
    status_counts.columns = ["Status", "Count"]
    fig_pie = px.pie(
        status_counts,
        names="Status",
        values="Count",
        hole=0.58,
        color="Status",
        color_discrete_map=STATUS_COLORS,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(
        apply_plotly_dark(fig_pie, height=340, title="Evaluation Outcome Distribution"),
        use_container_width=True,
    )

with c2:
    cat_agg = (
        df.groupby("Category", as_index=False)[["Correctness", "Faithfulness", "Relevance"]]
        .mean()
        .sort_values("Correctness", ascending=False)
        .head(10)
    )
    fig_cat = go.Figure()
    fig_cat.add_bar(name="Correctness", x=cat_agg["Category"], y=cat_agg["Correctness"], marker_color="#4f8cff")
    fig_cat.add_bar(name="Faithfulness", x=cat_agg["Category"], y=cat_agg["Faithfulness"], marker_color="#16c784")
    fig_cat.add_bar(name="Relevance", x=cat_agg["Category"], y=cat_agg["Relevance"], marker_color="#7c5cff")
    fig_cat.update_layout(barmode="group", yaxis_range=[0, 1.05])
    st.plotly_chart(
        apply_plotly_dark(fig_cat, height=340, title="Average Quality Metrics by Category"),
        use_container_width=True,
    )

# Charts Row 2
c3, c4 = st.columns([1.2, 1.0])
with c3:
    fig_hist = px.histogram(
        df,
        x="Overall",
        color="Guardrail",
        nbins=20,
        color_discrete_map=STATUS_COLORS,
    )
    fig_hist.update_layout(xaxis_range=[0, 1.0], xaxis_title="Overall Evaluation Score", yaxis_title="Count")
    st.plotly_chart(
        apply_plotly_dark(fig_hist, height=310, title="Score Distribution by Guardrail Decision"),
        use_container_width=True,
    )
with c4:
    if runs_data:
        st.markdown("#### Recent Suite Runs")
        st.dataframe(pd.DataFrame(runs_data), use_container_width=True, hide_index=True, height=265)
    else:
        st.info("No batch evaluation runs recorded yet.")

# Recent Activity Table
st.markdown("### Recent Evaluation Activity")
st.dataframe(
    df[
        [
            "Test ID",
            "Category",
            "Status",
            "Overall",
            "Correctness",
            "Faithfulness",
            "Relevance",
            "Hallucination Risk",
            "Guardrail",
            "Latency (ms)",
            "Mode",
            "Created",
        ]
    ].head(30),
    use_container_width=True,
    hide_index=True,
)
