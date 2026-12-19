"""Shared styling, database initialization, and visualization helpers for Streamlit pages."""

import sys
from pathlib import Path
from typing import Any

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.database.database import init_db, session_scope
from app.database.repository import get_active_guardrail_config

CSS_PATH = Path(__file__).resolve().parent / "styles" / "custom.css"

STATUS_COLORS = {
    "PASS": "#16c784",
    "WARNING": "#f5b731",
    "FAIL": "#ff5c72",
    "BLOCK": "#ef4444",
    "SUPPORTED": "#16c784",
    "UNSUPPORTED": "#f5b731",
    "CONTRADICTORY": "#ef4444",
}


def setup_page(title: str, icon: str = "🛡️") -> None:
    """Apply consistent page configuration, dark theme CSS, DB init, and sidebar status."""
    st.set_page_config(
        page_title=f"{title} · TRUST-AI",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_db()
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    render_sidebar_status()


def check_api_health() -> dict[str, Any] | None:
    settings = get_settings()
    try:
        resp = requests.get(f"{settings.api_base_url}/health", timeout=0.6)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def render_sidebar_status() -> None:
    settings = get_settings()
    with st.sidebar:
        st.markdown("### 🛡️ TRUST-AI")
        st.caption("AI Evaluation, Observability & Guardrails Platform")
        st.divider()

        mode = settings.effective_evaluation_mode.upper()
        if mode == "GEMINI":
            st.success(f"Mode: GEMINI ({settings.gemini_model})")
        else:
            st.info("Mode: DETERMINISTIC (Offline)")
            st.caption("No API key required. Heuristic scoring active.")

        if settings.langfuse_configured:
            st.caption("Observability: **Langfuse + Local Logs**")
        else:
            st.caption("Observability: **Local Structured Logs**")

        api_info = check_api_health()
        if api_info:
            st.caption(f"FastAPI Backend: 🟢 Online (`{settings.api_port}`)")
        else:
            st.caption("FastAPI Backend: ⚪ Standalone Mode (Direct DB)")
        st.divider()
        st.caption(f"Version `{settings.app_version}` · SQLite Ready")


def render_kpi_card(label: str, value: str, subtitle: str = "", color: str | None = None) -> str:
    style = f' style="color:{color};"' if color else ""
    sub_html = f'<div class="trust-kpi-sub">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="trust-kpi-card">'
        f'<div class="trust-kpi-label">{label}</div>'
        f'<div class="trust-kpi-value"{style}>{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def status_badge(status: str) -> str:
    s = (status or "UNKNOWN").upper()
    cls = {
        "PASS": "badge-pass",
        "SUPPORTED": "badge-pass",
        "WARNING": "badge-warning",
        "UNSUPPORTED": "badge-warning",
        "FAIL": "badge-fail",
        "BLOCK": "badge-block",
        "CONTRADICTORY": "badge-block",
    }.get(s, "badge-warning")
    return f'<span class="badge {cls}">{s}</span>'


def apply_plotly_dark(fig, height: int = 340, title: str | None = None):
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(19, 27, 46, 0.0)",
        plot_bgcolor="rgba(19, 27, 46, 0.35)",
        font=dict(color="#e8eefc", family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=30, r=20, t=48 if title else 24, b=36),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(size=15, color="#e8eefc"), x=0.02)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="rgba(147, 164, 196, 0.12)")
    fig.update_yaxes(gridcolor="rgba(147, 164, 196, 0.12)")
    return fig


def get_active_rules() -> dict[str, Any] | None:
    with session_scope() as db:
        cfg = get_active_guardrail_config(db)
        return cfg.rules_json if cfg else None
