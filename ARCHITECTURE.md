# TRUST-AI Architecture

## Overview

TRUST-AI is designed as a modular, offline-first AI evaluation, observability, and guardrails platform with clean separation between presentation, HTTP API, core evaluation logic, optional external AI/observability integrations, and SQLite persistence.

## High-Level Data Flow

```mermaid
flowchart LR
    UI["Streamlit Dashboard\n(6 Pages + Dark Theme)"] --> DB[(SQLite DB\nSQLAlchemy ORM)]
    UI --> Core["Core Evaluation Engine"]
    Client["External Apps / CI"] --> API["FastAPI REST API\n(Swagger /docs)"]
    API --> Core
    API --> DB
    Core --> Metrics["Deterministic Metrics\n(Correctness, Relevance, Completeness, Context Rel.)"]
    Core --> Halluc["Hallucination Detector\n(Claim Split + Evidence Match + Polarity/Numbers)"]
    Core --> Cite["Citation Validator\n(Inline + Explicit vs Context IDs)"]
    Core --> Guard["Guardrails Engine\n(8 Rules: PASS / WARNING / BLOCK)"]
    Core --> Judge["Optional LLM-as-a-Judge\n(Google GenAI SDK)"]
    Core --> Reg["Regression Engine\n(Baseline vs Candidate Delta)"]
    Core --> Obs["Observability Tracker\n(Langfuse Optional + JSON Logs)"]
    Judge -.->|"graceful fallback if no key"| Metrics
```

## Module Responsibilities

| Layer | Directory | Responsibility |
| --- | --- | --- |
| Configuration | `app/config.py` | Pydantic Settings loading `.env`, enforcing upload limits, normalizing SQLite paths, resolving `effective_evaluation_mode`. |
| API Layer | `app/api/` | FastAPI routers for health, single/batch evaluation, datasets CRUD & upload validation, guardrails config/check, regression runs, and KPI summaries. |
| Core Engine | `app/core/` | Pure Python deterministic evaluation metrics, claim-level hallucination detection, citation checker, configurable guardrails, regression comparison, and optional LLM-judge orchestration. |
| Integrations | `app/integrations/` | Official `google-genai` SDK wrapper with structured JSON schema output and error handling; optional `langfuse` trace exporter with redacted local JSON log fallback. |
| Persistence | `app/database/` | SQLAlchemy 2.0 models (`Dataset`, `TestCase`, `EvaluationRun`, `EvaluationResult`, `GuardrailConfiguration`, `ModelConfiguration`), SQLite FK enforcement, and repository query helpers. |
| Schemas | `app/schemas/` | Pydantic v2 validation models ensuring safe untrusted-input handling and OpenAPI documentation. |
| Frontend | `frontend/` | Dark-mode Streamlit dashboard using Plotly charts, custom CSS, and real SQLite data across Overview, Evaluate Response, Dataset Manager, Test Suites, Guardrails, Comparison, and Reports. |
| Automation | `scripts/`, `.github/` | Database seeder, CLI suite runner exporting JSON/CSV reports, GitHub Actions CI running `ruff` + `pytest` without paid keys. |

## Security & Reliability Design

- **Untrusted Input Handling**: Uploaded JSON datasets and retrieved context documents are parsed strictly as data—never executed as code.
- **Path Traversal Protection**: `safe_filename()` and `resolve_safe_path()` prevent arbitrary filesystem writes.
- **Upload Limits**: Enforces `MAX_UPLOAD_SIZE_MB` (default 5 MB) and `MAX_DATASET_ITEMS` (default 500).
- **Secret Redaction**: `StructuredJsonFormatter` masks API keys and token-like patterns before writing logs.
- **Graceful Degradation**: Missing/invalid Gemini or Langfuse credentials never crash the API or dashboard; deterministic evaluation remains 100% functional offline.
