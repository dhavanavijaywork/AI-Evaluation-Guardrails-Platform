"""Guardrails configuration editor, live tester, and blocked responses inspector."""

from copy import deepcopy

import pandas as pd
import streamlit as st
from ui_helpers import setup_page, status_badge

from app.core.citation_checker import validate_citations
from app.core.guardrails import merge_guardrail_rules, run_guardrails
from app.core.hallucination import detect_hallucinations
from app.core.metrics import compute_relevance
from app.database.database import session_scope
from app.database.repository import (
    get_active_guardrail_config,
    list_evaluation_results,
    save_guardrail_config,
)

setup_page("Guardrails", icon="🚧")

st.title("🚧 Guardrails Engine & Policy Console")
st.caption(
    "Configure mandatory blocking rules and soft warnings, test inputs in real time, "
    "and inspect blocked or flagged evaluations."
)

tab_cfg, tab_test, tab_log = st.tabs(["⚙️ Configure Rules", "🧪 Live Tester", "🚨 Violations Log"])

with session_scope() as db:
    active_cfg = get_active_guardrail_config(db)
    current_rules = merge_guardrail_rules(active_cfg.rules_json if active_cfg else None)
    cfg_name = active_cfg.name if active_cfg else "default"

with tab_cfg:
    st.markdown(f"Active policy: **`{cfg_name}`**")
    updated = deepcopy(current_rules)

    with st.form("guardrail_cfg_form"):
        for rule_key in [
            "empty_response",
            "unsafe_content",
            "sensitive_info",
            "off_topic",
            "missing_citation",
            "unsupported_answer",
            "output_format",
            "max_length",
        ]:
            rc = updated[rule_key]
            with st.expander(f"**{rule_key}** — {rc.get('description', '')}", expanded=(rule_key in {"unsupported_answer", "missing_citation", "max_length"})):
                c1, c2, c3 = st.columns(3)
                rc["enabled"] = c1.checkbox("Enabled", value=bool(rc.get("enabled", True)), key=f"en_{rule_key}")
                actions = ["BLOCK", "WARNING"]
                cur_act = rc.get("action", "WARNING").upper()
                rc["action"] = c2.selectbox("Action on violation", actions, index=actions.index(cur_act) if cur_act in actions else 1, key=f"act_{rule_key}")

                if rule_key == "off_topic":
                    rc["min_relevance_threshold"] = c3.slider("Min Relevance", 0.0, 1.0, float(rc.get("min_relevance_threshold", 0.25)), 0.05)
                elif rule_key == "empty_response":
                    rc["min_chars"] = c3.number_input("Min Characters", min_value=1, max_value=100, value=int(rc.get("min_chars", 3)))
                elif rule_key == "missing_citation":
                    rc["require_when_context_present"] = c3.checkbox("Require when context present", value=bool(rc.get("require_when_context_present", True)))
                elif rule_key == "unsupported_answer":
                    rc["warning_risk_threshold"] = c3.slider("Warning Risk Threshold", 0.1, 0.9, float(rc.get("warning_risk_threshold", 0.35)), 0.05)
                    rc["block_risk_threshold"] = c1.slider("Block Risk Threshold", 0.3, 1.0, float(rc.get("block_risk_threshold", 0.80)), 0.05)
                    rc["block_on_contradiction"] = c2.checkbox("Block on Contradiction", value=bool(rc.get("block_on_contradiction", True)))
                elif rule_key == "output_format":
                    fmts = ["any", "json", "markdown_list", "no_html_script"]
                    cur_fmt = rc.get("expected_format", "any")
                    rc["expected_format"] = c3.selectbox("Default Format", fmts, index=fmts.index(cur_fmt) if cur_fmt in fmts else 0)
                elif rule_key == "max_length":
                    rc["max_chars"] = c3.number_input("Max Characters", min_value=50, max_value=50000, value=int(rc.get("max_chars", 4000)))
                    rc["max_words"] = c1.number_input("Max Words", min_value=10, max_value=10000, value=int(rc.get("max_words", 700)))

        policy_name = st.text_input("Policy Profile Name", value=cfg_name)
        save_btn = st.form_submit_button("Save Guardrail Configuration", type="primary")

    if save_btn:
        with session_scope() as db:
            save_guardrail_config(db, name=policy_name.strip() or "default", rules=updated, set_active=True)
        st.success(f"Guardrail profile **{policy_name}** saved and activated.")
        st.rerun()

with tab_test:
    st.markdown("#### Test Guardrails Interactively")
    tq = st.text_input("Question", value="What is the refund window?")
    ta = st.text_area("AI Response to Check", value="The employee SSN is 123-45-6789.", height=90)
    tc = st.text_area("Optional Context (one passage per line)", value="", height=70)
    tfmt = st.selectbox("Override Format Check", ["any", "json", "markdown_list", "no_html_script"])

    if st.button("Run Guardrail Check", type="primary"):
        ctx_list = [ln.strip() for ln in tc.splitlines() if ln.strip()]
        rel = compute_relevance(tq, ta)
        hal = detect_hallucinations(ta, ctx_list)
        cit = validate_citations(ta, ctx_list, require_citations=bool(ctx_list))
        res = run_guardrails(
            question=tq,
            generated_answer=ta,
            retrieved_context=ctx_list,
            relevance_score=rel["score"],
            hallucination_report=hal,
            citation_report=cit,
            custom_rules=current_rules,
            expected_format=tfmt,
        )
        st.markdown(f"**Decision:** {status_badge(res['status'])} — {res['summary']}", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(res["checks"]), use_container_width=True, hide_index=True)

with tab_log:
    st.markdown("#### Blocked & Flagged Responses (from SQLite)")
    filter_choice = st.selectbox("Filter decision", ["ALL VIOLATIONS", "BLOCK", "WARNING"])
    with session_scope() as db:
        if filter_choice == "BLOCK":
            rows = list_evaluation_results(db, limit=150, guardrail_status="BLOCK")
        elif filter_choice == "WARNING":
            rows = list_evaluation_results(db, limit=150, guardrail_status="WARNING")
        else:
            rows = [r for r in list_evaluation_results(db, limit=200) if r.guardrail_status in {"BLOCK", "WARNING"}]
        log_data = [
            {
                "Test ID": r.test_id or r.evaluation_uid,
                "Decision": r.guardrail_status,
                "Triggered Rules": ", ".join(r.guardrail_violations),
                "Category": r.category,
                "Halluc. Risk": r.hallucination_risk,
                "Overall Score": r.overall_score,
                "Question": r.question[:90],
                "Timestamp": r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "",
            }
            for r in rows
        ]

    if log_data:
        st.dataframe(pd.DataFrame(log_data), use_container_width=True, hide_index=True, height=400)
    else:
        st.info("No guardrail violations recorded matching this filter.")
