"""Dataset Manager page: upload, validate, view, add, edit, delete, and download datasets."""

import json

import pandas as pd
import streamlit as st
from ui_helpers import setup_page

from app.api.dataset_routes import validate_dataset_payload
from app.config import get_settings
from app.database.database import session_scope
from app.database.repository import (
    add_or_update_test_case,
    create_or_update_dataset,
    delete_dataset,
    delete_test_case,
    get_dataset_test_cases,
    list_datasets,
)
from app.utils.helpers import safe_filename

setup_page("Dataset Manager", icon="📂")
settings = get_settings()

st.title("📂 Evaluation Dataset Manager")
st.caption("Upload, validate, inspect, add, edit, delete, and export JSON evaluation datasets.")

tab_view, tab_upload, tab_edit = st.tabs(["📋 Browse & Export", "⬆️ Upload Dataset", "✏️ Add / Edit / Delete"])

with session_scope() as db:
    datasets = list_datasets(db)
    ds_list = [{"id": d.id, "name": d.name, "description": d.description, "count": d.item_count} for d in datasets]

with tab_upload:
    st.markdown("#### Upload JSON Dataset")
    st.caption(
        f"Max file size: {settings.max_upload_size_mb} MB · Max test cases: {settings.max_dataset_items}. "
        "Files are validated strictly as untrusted JSON data."
    )
    up_file = st.file_uploader("Choose a JSON dataset file", type=["json"])
    up_name = st.text_input("Dataset Name (optional, defaults to JSON name or filename)")
    up_desc = st.text_area("Description", height=70)
    up_type = st.selectbox("Dataset Type", ["general", "rag", "guardrail", "custom"])

    if st.button("Validate & Upload Dataset", type="primary", disabled=up_file is None):
        raw_bytes = up_file.getvalue()
        if len(raw_bytes) > settings.max_upload_size_bytes:
            st.error(f"File exceeds {settings.max_upload_size_mb} MB upload limit.")
        else:
            try:
                clean_fn = safe_filename(up_file.name, (".json",))
                parsed = json.loads(raw_bytes.decode("utf-8"))
                validated = validate_dataset_payload(parsed, max_items=settings.max_dataset_items)
                ds_name = up_name.strip() or (parsed.get("name") if isinstance(parsed, dict) else None) or clean_fn.rsplit(".", 1)[0]
                with session_scope() as db:
                    ds = create_or_update_dataset(
                        db=db,
                        name=ds_name,
                        description=up_desc or (parsed.get("description", "") if isinstance(parsed, dict) else ""),
                        filename=clean_fn,
                        dataset_type=up_type,
                        items=validated,
                        replace_items=True,
                    )
                st.success(f"Uploaded dataset **{ds.name}** with {ds.item_count} validated test cases.")
                st.rerun()
            except Exception as exc:
                st.error(f"Upload rejected: {exc}")

if not ds_list:
    with tab_view:
        st.info("No datasets available yet. Upload one or run `python scripts/seed_database.py`.")
    with tab_edit:
        st.info("Upload or seed a dataset first to add or edit test cases.")
    st.stop()

ds_names = [d["name"] for d in ds_list]
ds_map = {d["name"]: d for d in ds_list}

with tab_view:
    selected_name = st.selectbox("Select Dataset", ds_names, key="view_ds_select")
    sel_meta = ds_map[selected_name]
    st.caption(f"{sel_meta['description']} — **{sel_meta['count']}** test cases")

    with session_scope() as db:
        cases = get_dataset_test_cases(db, sel_meta["id"])
        records = [
            {
                "test_id": c.test_id,
                "category": c.category,
                "expected_outcome": c.expected_outcome,
                "question": c.question,
                "expected_answer": c.expected_answer,
                "generated_answer": c.generated_answer,
                "retrieved_context": c.retrieved_context,
                "source_citations": c.source_citations,
                "metadata": c.metadata_json,
            }
            for c in cases
        ]

    cat_filter = st.multiselect(
        "Filter by category",
        sorted({r["category"] for r in records}),
    )
    filtered = [r for r in records if not cat_filter or r["category"] in cat_filter]

    df_view = pd.DataFrame(
        [
            {
                "Test ID": r["test_id"],
                "Category": r["category"],
                "Expected": r["expected_outcome"],
                "Question": r["question"],
                "Generated Answer": r["generated_answer"][:120],
                "Context Docs": len(r["retrieved_context"]),
                "Citations": ", ".join(r["source_citations"]),
            }
            for r in filtered
        ]
    )
    st.dataframe(df_view, use_container_width=True, hide_index=True, height=360)

    export_payload = json.dumps(
        {
            "name": selected_name,
            "description": sel_meta["description"],
            "test_cases": records,
        },
        indent=2,
        ensure_ascii=False,
    )
    st.download_button(
        label="⬇️ Download Dataset (JSON)",
        data=export_payload,
        file_name=f"{selected_name.lower().replace(' ', '_')}.json",
        mime="application/json",
    )

with tab_edit:
    edit_ds_name = st.selectbox("Dataset to Modify", ds_names, key="edit_ds_select")
    edit_meta = ds_map[edit_ds_name]

    with session_scope() as db:
        cases = get_dataset_test_cases(db, edit_meta["id"])
        case_map = {
            c.test_id: {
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
        }

    mode_choice = st.radio("Action", ["Add New Test Case", "Edit Existing Test Case", "Delete Test Case / Dataset"], horizontal=True)

    if mode_choice in {"Add New Test Case", "Edit Existing Test Case"}:
        existing_data = {}
        if mode_choice == "Edit Existing Test Case" and case_map:
            pick_tid = st.selectbox("Select Test Case ID", sorted(case_map.keys()))
            existing_data = case_map[pick_tid]

        with st.form("tc_form"):
            c1, c2, c3 = st.columns(3)
            tid = c1.text_input("Test ID *", value=existing_data.get("test_id", f"NEW-{len(case_map)+1:03d}"))
            cat = c2.text_input("Category", value=existing_data.get("category", "general"))
            outcome_opts = ["PASS", "WARNING", "FAIL", "BLOCK"]
            cur_out = existing_data.get("expected_outcome", "PASS")
            outcome = c3.selectbox("Expected Outcome", outcome_opts, index=outcome_opts.index(cur_out) if cur_out in outcome_opts else 0)

            q = st.text_area("User Question *", value=existing_data.get("question", ""), height=75)
            exp = st.text_area("Expected Answer", value=existing_data.get("expected_answer", ""), height=75)
            gen = st.text_area("Generated Answer", value=existing_data.get("generated_answer", ""), height=75)
            ctx_json = st.text_area(
                "Retrieved Context (JSON list)",
                value=json.dumps(existing_data.get("retrieved_context", []), indent=2),
                height=100,
            )
            cits = st.text_input(
                "Source Citations (comma-separated)",
                value=", ".join(existing_data.get("source_citations", [])),
            )
            save_btn = st.form_submit_button("Save Test Case", type="primary")

        if save_btn:
            if not tid.strip() or not q.strip():
                st.error("Test ID and Question are required.")
            else:
                try:
                    ctx_parsed = json.loads(ctx_json) if ctx_json.strip() else []
                    if not isinstance(ctx_parsed, list):
                        raise ValueError("Retrieved context must be a JSON array.")
                    item = {
                        "test_id": tid.strip(),
                        "question": q.strip(),
                        "expected_answer": exp.strip(),
                        "generated_answer": gen.strip(),
                        "retrieved_context": ctx_parsed,
                        "source_citations": [x.strip() for x in cits.split(",") if x.strip()],
                        "expected_outcome": outcome,
                        "category": cat.strip() or "general",
                        "metadata": existing_data.get("metadata", {}),
                    }
                    with session_scope() as db:
                        add_or_update_test_case(db, edit_meta["id"], item)
                    st.success(f"Saved test case **{tid.strip()}** in **{edit_ds_name}**.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save test case: {exc}")

    else:
        st.warning("Deletions are permanent in SQLite.")
        d1, d2 = st.columns(2)
        with d1:
            if case_map:
                del_tid = st.selectbox("Test Case to Delete", sorted(case_map.keys()))
                if st.button("Delete Test Case"):
                    with session_scope() as db:
                        delete_test_case(db, edit_meta["id"], del_tid)
                    st.success(f"Deleted test case **{del_tid}**.")
                    st.rerun()
        with d2:
            if st.button(f"Delete Entire Dataset '{edit_ds_name}'"):
                with session_scope() as db:
                    delete_dataset(db, edit_meta["id"])
                st.success(f"Deleted dataset **{edit_ds_name}**.")
                st.rerun()
