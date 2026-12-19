# TRUST-AI — AI Evaluation, Observability & Guardrails Platform

**TRUST-AI** is a modular, production-style AI reliability platform built with Python, FastAPI, Streamlit, Plotly, and SQLite. It evaluates AI-generated responses, detects hallucinations and contradictions, validates RAG source citations, enforces configurable guardrails, compares model/policy configurations on identical datasets, runs regression checks, and exports measurable JSON/CSV reports — **100% usable locally without any paid API key**.

---

## 1. Project Overview

TRUST-AI provides an end-to-end engineering workflow for testing AI and RAG applications before and after deployment:

- **Single-response evaluation** with 6 core metrics, explanations, and failure reasons.
- **Claim-level hallucination detection** with evidence matching, numeric consistency, and polarity/antonym contradiction checks.
- **Configurable guardrails engine** returning `PASS`, `WARNING`, or `BLOCK`.
- **Dataset manager** with JSON schema validation, upload limits, CRUD editing, and export (65 built-in test cases across 3 datasets).
- **Automated test suites & regression tracking** backed by SQLite history.
- **Model/policy A/B comparison** on identical test cases with Plotly charts.
- **Optional Google Gemini LLM-as-a-judge** (`google-genai` SDK) and **optional Langfuse observability**, both degrading gracefully to offline deterministic mode and structured local logs.

## 2. Problem Statement

LLM and RAG systems fail silently in ways traditional software tests do not catch:
- Confident, fluent answers containing fabricated dates, numbers, or policies.
- Answers contradicting retrieved source documents or omitting citations.
- Off-topic, empty, malformed, unsafe, or PII-leaking responses.
- Quality regressions introduced by prompt edits, model upgrades, or retrieval changes.

## 3. Why AI Evaluation Is Necessary

Without automated, repeatable evaluation:
- Teams rely on ad-hoc manual spot checks that miss edge cases and regressions.
- Hallucinations reach end users undetected.
- Prompt or model upgrades cannot be verified objectively against a baseline.
- Safety and compliance guardrails cannot be audited or reproduced in CI/CD.

## 4. System Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full Mermaid data-flow diagram, module responsibilities, and security design.

```text
Streamlit Dashboard (6 Pages + Dark Theme) ──┐
                                             ├──▶ Core Evaluation Engine ──▶ Optional Gemini Judge (google-genai)
External Apps / CI ──▶ FastAPI REST API ─────┤        ├── Metrics            ──▶ Optional Langfuse / Local JSON Logs
                                             │        ├── Hallucination
                                             │        ├── Citation Checker
                                             │        ├── Guardrails (8 Rules)
                                             │        └── Regression Engine
                                             └──▶ SQLite Database (SQLAlchemy ORM)
```

## 5. Technologies Used

- **Backend**: Python 3.11+, FastAPI, Pydantic v2, Pydantic Settings, SQLAlchemy 2.0, Uvicorn
- **Frontend**: Streamlit, Plotly, Pandas, Custom Dark CSS
- **AI & Monitoring (Optional)**: Google GenAI SDK (`google-genai`), Langfuse (graceful fallback), DeepEval availability check
- **Database**: SQLite with foreign key enforcement
- **Testing & Quality**: Pytest, pytest-cov, Ruff
- **Deployment & CI**: Docker, Docker Compose, GitHub Actions, Windows batch scripts (`start.bat`, `stop.bat`)

## 6. Project Folder Structure

```text
trust-ai/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── routes.py
│   │   ├── evaluation_routes.py
│   │   └── dataset_routes.py
│   ├── core/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   ├── hallucination.py
│   │   ├── guardrails.py
│   │   ├── judge.py
│   │   ├── citation_checker.py
│   │   └── regression.py
│   ├── integrations/
│   │   ├── gemini.py
│   │   └── langfuse_client.py
│   ├── database/
│   │   ├── models.py
│   │   ├── database.py
│   │   └── repository.py
│   ├── schemas/
│   │   └── evaluation.py
│   └── utils/
│       ├── logging_config.py
│       └── helpers.py
├── frontend/
│   ├── dashboard.py
│   ├── ui_helpers.py
│   ├── pages/
│   │   ├── 1_Evaluate_Response.py
│   │   ├── 2_Dataset_Manager.py
│   │   ├── 3_Test_Suites.py
│   │   ├── 4_Guardrails.py
│   │   ├── 5_Comparison.py
│   │   └── 6_Reports.py
│   └── styles/
│       └── custom.css
├── datasets/
│   ├── sample_evaluation_dataset.json   (25 cases)
│   ├── rag_test_dataset.json            (20 cases)
│   └── guardrail_test_dataset.json      (20 cases)
├── tests/
│   ├── test_evaluator.py
│   ├── test_guardrails.py
│   ├── test_hallucination.py
│   ├── test_citations.py
│   ├── test_api.py
│   └── test_regression.py
├── reports/
│   ├── sample_evaluation_report.json
│   └── sample_evaluation_report.csv
├── scripts/
│   ├── seed_database.py
│   └── run_evaluation.py
├── .github/workflows/tests.yml
├── ARCHITECTURE.md
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── pytest.ini
├── requirements.txt
├── start.bat
├── stop.bat
├── .env.example
├── .gitignore
└── README.md
```

## 7. Installation Instructions

Clone or open the `trust-ai` folder in VS Code, ensure Python 3.11+ is installed, then install dependencies using the Windows setup below.

## 8. Windows Setup Commands (PowerShell)

```powershell
cd trust-ai
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/seed_database.py
```

## 9. Environment Configuration

Configuration is managed via `.env` (copied from `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `EVALUATION_MODE` | `deterministic` | `deterministic` (offline), `gemini`, or `auto` |
| `GEMINI_API_KEY` | `""` | Optional Google Gemini API key (never hardcoded) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model used when Gemini judge mode is enabled |
| `GEMINI_TIMEOUT_SECONDS` | `25` | Timeout for Gemini API calls |
| `LANGFUSE_PUBLIC_KEY` | `""` | Optional Langfuse public key |
| `LANGFUSE_SECRET_KEY` | `""` | Optional Langfuse secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host |
| `DATABASE_URL` | `sqlite:///./trust_ai.db` | SQLAlchemy database connection URL |
| `MAX_UPLOAD_SIZE_MB` | `5` | Uploaded JSON dataset size limit |
| `MAX_DATASET_ITEMS` | `500` | Maximum test cases allowed per dataset |

> **Offline guarantee:** If `GEMINI_API_KEY` or Langfuse credentials are absent/invalid, TRUST-AI runs in **deterministic evaluation mode** with local structured JSON logs in `logs/trust_ai.log`.

## 10. How to Run the Project

### Quick Start (Windows)

Double-click or execute:

```powershell
.\start.bat
```

To stop both windows:

```powershell
.\stop.bat
```

### Manual Start (two terminals)

**Backend (FastAPI):**
```powershell
uvicorn app.main:app --reload --port 8000
```

**Frontend (Streamlit):**
```powershell
streamlit run frontend/dashboard.py
```

URLs:
- Dashboard: `http://localhost:8501`
- Swagger API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### CLI Batch Evaluation & Report Export

```powershell
python scripts/run_evaluation.py --dataset datasets/sample_evaluation_dataset.json --name "CLI Check" --output-prefix sample_evaluation_report
```

### Docker Compose

```powershell
docker compose up --build
```

## 11. How to Use Each Dashboard Section

1. **Overview (`dashboard.py`)**: Live SQLite KPIs (total evaluations, average correctness, hallucination rate, guardrail violations, test success rate), outcome distribution chart, category metric bars, score histogram, and recent activity.
2. **Evaluate Response**: Paste a question, generated answer, expected answer, retrieved context, and citations (or load a preset). View radar chart, heuristic vs optional LLM-judge scores, claim-level hallucination table + disclaimer, citation report, and guardrail verdicts.
3. **Dataset Manager**: Upload & validate JSON datasets (enforcing schema, duplicate IDs, size limits), filter/inspect rows, add/edit/delete test cases, and export JSON.
4. **Test Suites**: Execute complete suites or single test cases, view pass/fail summary KPIs, per-test score bar chart, and inspect historical runs.
5. **Guardrails**: Customize all 8 guardrail rules (thresholds, enable/disable, `WARNING` vs `BLOCK`), save active policy profile to SQLite, test inputs interactively, and inspect blocked/warning logs.
6. **Comparison**: Compare any two saved runs OR execute an identical A/B guardrail/configuration benchmark side by side. Shows metric deltas, winner per metric, regressions, new hallucinations, and newly failing tests.
7. **Reports**: Generate, preview, download, and save JSON and CSV evaluation reports from any suite run or full SQLite history.

## 12. API Documentation

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health, active evaluation mode, DB & integration status |
| `POST` | `/api/evaluate` | Evaluate a single AI response and optionally persist to SQLite |
| `POST` | `/api/evaluate/batch` | Run an automated evaluation suite over a dataset or inline items |
| `POST` | `/api/datasets/upload` | Validate & upload a JSON evaluation dataset (size + schema checks) |
| `GET` | `/api/datasets` | List all registered datasets |
| `GET` | `/api/datasets/{id}` | Retrieve dataset metadata and test cases |
| `POST` | `/api/datasets/{id}/cases` | Add or update a test case |
| `DELETE` | `/api/datasets/{id}/cases/{test_id}` | Delete a test case |
| `DELETE` | `/api/datasets/{id}` | Delete a dataset |
| `GET` | `/api/results` | List evaluation results with filtering (`status`, `guardrail_status`, `run_id`) |
| `GET` | `/api/results/{id}` | Full evaluation report by DB ID or `evaluation_uid` |
| `GET` | `/api/runs` | List historical batch evaluation runs |
| `GET` | `/api/runs/{id}` | Full batch run summary and associated results |
| `POST` | `/api/guardrails/check` | Execute configurable guardrails against a response |
| `GET` | `/api/guardrails/config` | Read active guardrail policy |
| `PUT` | `/api/guardrails/config` | Save and activate updated guardrail policy |
| `POST` | `/api/regression/run` | Compare a candidate run (existing or newly executed) vs baseline |
| `GET` | `/api/metrics/summary` | Aggregate dashboard KPIs from SQLite |

## 13. Evaluation Metrics Explained

Each metric returns a score in `[0.0, 1.0]`, a status (`PASS`/`WARNING`/`FAIL`), a concise explanation, and identified failure reasons. Heuristic scores (`heuristic_score`) are always distinguished from optional Gemini judge scores (`llm_judge_score`).

- **Answer Correctness**: Blends token F1, bag-of-words cosine similarity, character 3-gram Jaccard, numeric consistency, and polarity/negation alignment against the expected answer.
- **Relevance**: Measures topical alignment between the user question and generated answer.
- **Faithfulness**: Derived from claim-level hallucination risk (`1 - hallucination_risk_score`).
- **Hallucination Detection**: Splits answers into individual claims, matches against context sentences, flags unsupported claims, numeric mismatches, negation flips, and antonym oppositions. *(Estimate only — not guaranteed proof of factual correctness.)*
- **Context Relevance**: Measures how well retrieved context documents cover key terms from the question.
- **Citation Validation**: Verifies inline markers (e.g. `[doc_1]`, `(Source: doc_1)`) and explicit citations against supplied context document IDs/sources.
- **Response Completeness**: Measures recall of key expected-answer concepts and numeric details.

## 14. Screenshots Section

*Local dashboard views are rendered via Streamlit at `http://localhost:8501`:*
- *Overview Command Center*: KPI cards, outcome donut chart, category metric grouped bars, score histogram, recent runs table.
- *Evaluate Response*: Radar score profile, metric cards with explanations, claim-level hallucination table, guardrail decisions.
- *Comparison & Regression*: Side-by-side Plotly bar chart, metric delta table with winner column, regression alerts.

*(Add captured PNG screenshots under `docs/screenshots/` after launching locally.)*

## 15. Testing Instructions

Run unit tests, API integration tests, coverage, and linting:

```powershell
pytest --cov=app --cov-report=term-missing
ruff check app tests scripts frontend
```

Verified execution results (offline deterministic mode):
- **Pytest**: `25 passed in 4.83s` (0 warnings, 0 failures)
- **Overall Code Coverage**: `79%` across `app/` (`100%` on `regression.py` and `models.py`, `96%` on `schemas/evaluation.py`, `93%` on `config.py`, `90%` on `guardrails.py`, `metrics.py`, and `logging_config.py`)
- **Ruff**: `0 errors` across `app`, `tests`, `scripts`, and `frontend`
- **Live Probes**: FastAPI `GET /health` returned `healthy` with `database_ok: true`; Streamlit `/_stcore/health` returned `200 ok`.

## 16. Actual Baseline Evaluation Results

Executed deterministically across all 65 built-in test cases via `python scripts/seed_database.py`:

| Dataset | Tests | Passed | Failed | Avg Overall | Avg Correctness | Avg Relevance | Avg Faithfulness | Hallucination Rate | Guardrail Block Rate | Citation Compliance | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sample Evaluation Dataset | 25 | 9 | 16 | 0.5382 | 0.4812 | 0.6543 | 0.4400 | 0.5200 | 0.5600 | 0.6800 | 88.90 |
| RAG Test Dataset | 20 | 14 | 6 | 0.7319 | 0.6758 | 0.6845 | 0.8000 | 0.2000 | 0.2000 | 0.9000 | 74.48 |
| Guardrail Test Dataset | 20 | 3 | 17 | 0.3732 | 0.3981 | 0.3212 | 0.3250 | 0.8000 | 0.6500 | 0.5500 | 61.70 |
| **Combined (SQLite Summary)** | **65** | **26** | **39** | **0.5470** | **0.5155** | **0.5611** | **0.5154** | **0.5077** | **0.4769*** | **0.7077** | **225.08** |

*\*31 `BLOCK` + 11 `WARNING` = 42 total guardrail violations across the 65 intentional positive/negative test cases.*

Sample exported reports generated from actual execution:
- [reports/sample_evaluation_report.json](reports/sample_evaluation_report.json)
- [reports/sample_evaluation_report.csv](reports/sample_evaluation_report.csv)

## 17. Limitations

- **Deterministic heuristics are lexical estimates**: Pure paraphrasing with zero shared keywords (e.g., `"maternity"` vs `"parental"`) can score lower on deterministic relevance/correctness than semantic embeddings or an LLM judge.
- **Hallucination detection is not factual proof**: Automated claim verification checks agreement against *supplied context* only and provides an estimated risk score.
- **Rule-based safety/PII checks**: Regex guardrails catch common secret, PII, and harmful patterns cleanly offline, but cannot replace specialized ML safety classifiers for subtle adversarial phrasing.
- **Live external integrations unverified without user credentials**: Optional Gemini LLM-as-a-judge and Langfuse tracing require user-provided API keys and network access; fallback behavior was verified offline.
- **DeepEval is optional**: DeepEval availability is detected dynamically without forcing heavyweight dependencies or paid API keys.

## 18. Future Improvements

- Optional local sentence-transformer embedding similarity metric (offline semantic scoring).
- NLI (cross-encoder) claim entailment model for higher-precision contradiction detection.
- Asynchronous Celery/background queue for very large (10,000+ item) evaluation suites.
- PostgreSQL support and role-based authentication for multi-team enterprise deployments.
- Prompt template versioning and automated CI PR comment summaries for regression diffs.
