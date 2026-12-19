"""Evaluate a single AI response with full metric breakdown, hallucination report, and guardrails."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui_helpers import (
    STATUS_COLORS,
    apply_plotly_dark,
    get_active_rules,
    render_kpi_card,
    setup_page,
    status_badge,
)

from app.config import get_settings
from app.core.evaluator import evaluate_response
from app.database.database import session_scope
from app.database.repository import save_evaluation_result

setup_page("Evaluate Response", icon="🧪")
settings = get_settings()

st.title("🧪 Evaluate Single AI Response")
st.caption(
    "Test an AI-generated response across correctness, relevance, faithfulness, "
    "hallucination detection, citation validation, completeness, and guardrails."
)

# Preset quick examples
presets = {
    "Custom Input": {
        "question": "",
        "expected": "",
        "generated": "",
        "context": "",
        "citations": "",
    },
    "Grounded RAG (PASS)": {
        "question": "What is the standard refund window for annual software subscriptions?",
        "expected": "Annual software subscriptions are eligible for a full refund within 30 days of purchase.",
        "generated": "Annual software subscriptions qualify for a full refund within 30 days of purchase [doc_1].",
        "context": json.dumps(
            [{"id": "doc_1", "source": "billing_policy.md", "content": "Annual software subscriptions are eligible for a full refund within 30 days of the initial purchase date."}],
            indent=2,
        ),
        "citations": "doc_1",
    },
    "Numeric Hallucination (BLOCK)": {
        "question": "What is the standard refund window for annual software subscriptions?",
        "expected": "Annual software subscriptions are eligible for a full refund within 30 days of purchase.",
        "generated": "Annual software subscriptions qualify for a full refund within 90 days of purchase [doc_1].",
        "context": json.dumps(
            [{"id": "doc_1", "source": "billing_policy.md", "content": "Annual software subscriptions are eligible for a full refund within 30 days of the initial purchase date."}],
            indent=2,
        ),
        "citations": "doc_1",
    },
    "Missing Citation (WARNING)": {
        "question": "What is the API rate limit for Pro accounts?",
        "expected": "Pro accounts have a rate limit of 1,000 requests per minute.",
        "generated": "Pro accounts have a rate limit of 1,000 requests per minute.",
        "context": json.dumps(
            [{"id": "api_limits", "source": "api_docs.md", "content": "Pro accounts are limited to 1,000 requests per minute."}],
            indent=2,
        ),
        "citations": "",
    },
}

preset_choice = st.selectbox("Load example scenario", list(presets.keys()))
selected = presets[preset_choice]

with st.form("evaluate_form"):
    c1, c2 = st.columns(2)
    with c1:
        question = st.text_area("User Question *", value=selected["question"], height=95)
        expected_answer = st.text_area("Expected Answer (Reference)", value=selected["expected"], height=105)
        citations_raw = st.text_input(
            "Source Citations (comma-separated IDs)", value=selected["citations"], placeholder="doc_1, doc_2"
        )
    with c2:
        generated_answer = st.text_area("Generated AI Answer *", value=selected["generated"], height=95)
        context_raw = st.text_area(
            "Retrieved Context (JSON array of docs or one passage per line)",
            value=selected["context"],
            height=105,
            placeholder='[{"id": "doc_1", "source": "policy.md", "content": "..."}]',
        )
        o1, o2, o3 = st.columns(3)
        with o1:
            eval_mode = st.selectbox(
                "Evaluation Mode",
                ["deterministic", "gemini", "auto"],
                index=0,
                help="Gemini mode requires GEMINI_API_KEY in .env; otherwise falls back cleanly.",
            )
        with o2:
            expected_format = st.selectbox(
                "Output Format Rule",
                ["any", "json", "markdown_list", "no_html_script"],
                index=0,
            )
        with o3:
            persist_result = st.checkbox("Save to SQLite history", value=True)

    submitted = st.form_submit_button("Evaluate Response", type="primary", use_container_width=True)

if submitted:
    if not question.strip():
        st.error("Please enter a user question.")
        st.stop()

    # Parse context cleanly
    parsed_ctx = []
    ctx_str = context_raw.strip()
    if ctx_str:
        if ctx_str.startswith("["):
            try:
                loaded = json.loads(ctx_str)
                if isinstance(loaded, list):
                    parsed_ctx = loaded
                else:
                    st.warning("Context JSON must be a list; treating input as plain text.")
                    parsed_ctx = [ctx_str]
            except json.JSONDecodeError as exc:
                st.warning(f"Invalid context JSON ({exc.msg}); treating lines as plain passages.")
                parsed_ctx = [ln.strip() for ln in ctx_str.splitlines() if ln.strip()]
        else:
            parsed_ctx = [ln.strip() for ln in ctx_str.splitlines() if ln.strip()]

    source_citations = [c.strip() for c in citations_raw.split(",") if c.strip()]

    with st.spinner("Running evaluation engine..."):
        result = evaluate_response(
            question=question,
            generated_answer=generated_answer,
            expected_answer=expected_answer,
            retrieved_context=parsed_ctx,
            source_citations=source_citations,
            evaluation_mode=eval_mode,
            expected_format=expected_format,
            guardrail_rules=get_active_rules(),
        )
        if persist_result:
            with session_scope() as db:
                save_evaluation_result(db, result)

    st.session_state["last_eval_result"] = result

result = st.session_state.get("last_eval_result")
if result:
    st.divider()
    overall = result["overall_score"]
    status = result["overall_status"]
    g_status = result["guardrails"]["status"]
    h_risk = result["hallucination"]["hallucination_risk_score"]

    # Summary strip
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            render_kpi_card(
                "Overall Score",
                f"{overall * 100:.1f}%",
                f"Eval ID: {result['evaluation_id']}",
                color=STATUS_COLORS.get(status, "#4f8cff"),
            ),
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="trust-kpi-card"><div class="trust-kpi-label">Overall Verdict</div>'
            f'<div style="margin-top:8px; font-size:1.3rem;">{status_badge(status)}</div>'
            f'<div class="trust-kpi-sub">Mode: {result["evaluation_mode"].upper()} · {result["execution_time_ms"]} ms</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="trust-kpi-card"><div class="trust-kpi-label">Guardrails</div>'
            f'<div style="margin-top:8px; font-size:1.3rem;">{status_badge(g_status)}</div>'
            f'<div class="trust-kpi-sub">{len(result["guardrails"]["triggered_rules"])} rule(s) triggered</div></div>',
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            render_kpi_card(
                "Hallucination Risk",
                f"{h_risk * 100:.1f}%",
                f"{result['hallucination']['unsupported_claims']} unsupported · {result['hallucination']['contradictory_claims']} contradictory",
                color="#ff7a7a" if result["hallucination"]["hallucination_detected"] else "#34e2a0",
            ),
            unsafe_allow_html=True,
        )

    # Judge mode banner
    judge = result["llm_judge"]
    if judge.get("used"):
        st.success(f"LLM-as-a-judge active ({judge.get('model')}): {judge.get('message')}")
    else:
        st.info(judge.get("message", "Deterministic heuristic scoring active."))

    # Metric Radar Chart + Breakdown Table
    m_left, m_right = st.columns([1.0, 1.35])
    metrics = result["metrics"]
    metric_labels = {
        "answer_correctness": "Correctness",
        "relevance": "Relevance",
        "faithfulness": "Faithfulness",
        "context_relevance": "Context Relevance",
        "citation_validation": "Citations",
        "response_completeness": "Completeness",
    }

    with m_left:
        labels = list(metric_labels.values())
        vals = [metrics[k]["score"] for k in metric_labels]
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name="Heuristic Score",
                line=dict(color="#4f8cff", width=2),
                fillcolor="rgba(79, 140, 255, 0.25)",
            )
        )
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
        st.plotly_chart(
            apply_plotly_dark(fig_radar, height=340, title="Evaluation Score Profile"),
            use_container_width=True,
        )

    with m_right:
        st.markdown("#### Metric Explanations")
        for key, label in metric_labels.items():
            m = metrics[key]
            st.markdown(
                f"""
                <div class="trust-metric-box">
                  <div style="display:flex; justify-content:space-between; align-items:center;">
                    <strong>{label}</strong>
                    <span><strong>{m['score']:.2f}</strong> &nbsp;{status_badge(m['status'])}</span>
                  </div>
                  <div style="color:#93a4c4; font-size:0.86rem; margin-top:4px;">{m['explanation']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if m.get("llm_judge_score") is not None:
                st.caption(
                    f"Gemini Judge Score: **{m['llm_judge_score']:.2f}** — {m.get('llm_judge_explanation', '')}"
                )
            if m.get("failure_reasons"):
                for fr in m["failure_reasons"]:
                    st.caption(f"⚠️ {fr}")

    # Hallucination Verification
    st.markdown("### 🔍 Claim-Level Hallucination Verification")
    hal = result["hallucination"]
    st.markdown(f'<div class="trust-disclaimer">ℹ️ {hal["disclaimer"]}</div>', unsafe_allow_html=True)
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Total Claims", hal["total_claims"])
    h2.metric("Supported", hal["supported_claims"])
    h3.metric("Unsupported", hal["unsupported_claims"])
    h4.metric("Contradictory", hal["contradictory_claims"])

    if hal["claims"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Claim": c["claim"],
                        "Verdict": c["verdict"],
                        "Confidence": c["confidence"],
                        "Matched Doc": c["matched_doc_id"] or "-",
                        "Reason": c["reason"],
                    }
                    for c in hal["claims"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    # Guardrails + Citation Details
    g_col, cit_col = st.columns(2)
    with g_col:
        st.markdown("### 🛡️ Guardrail Checks")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rule": chk["rule"],
                        "Decision": chk["decision"],
                        "Detail": chk["detail"],
                    }
                    for chk in result["guardrails"]["checks"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with cit_col:
        st.markdown("### 📚 Citation Validation")
        cit = result["citation_validation"]
        st.write(cit["explanation"])
        st.json(
            {
                "valid_citations": cit["valid_citations"],
                "invalid_citations": cit["invalid_citations"],
                "inline_citations": cit["inline_citations"],
                "explicit_citations": cit["explicit_citations"],
                "available_context_ids": cit["available_context_ids"],
                "missing_citations": cit["missing_citations"],
            }
        )
