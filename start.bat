@echo off
setlocal enabledelayedexpansion

title TRUST-AI Launcher
echo ==================================================
echo   TRUST-AI: AI Evaluation, Observability ^& Guardrails
echo ==================================================
echo.

cd /d "%~dp0"

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [INFO] Created .env from .env.example ^(deterministic mode active^).
    )
)

if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment...
    call "venv\Scripts\activate.bat"
) else (
    echo [WARN] No venv directory found; using system Python on PATH.
)

echo [INFO] Checking core dependencies...
python -c "import fastapi, uvicorn, sqlalchemy, streamlit, plotly, pandas, pydantic" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Missing dependencies. Run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo [INFO] Initializing SQLite database and seeding sample datasets...
python scripts\seed_database.py
if errorlevel 1 (
    echo [ERROR] Database seeding failed.
    pause
    exit /b 1
)

echo [INFO] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "TRUST-AI Backend (FastAPI)" cmd /k "cd /d %~dp0 && if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat && uvicorn app.main:app --reload --port 8000"

timeout /t 2 /nobreak >nul

echo [INFO] Starting Streamlit dashboard on http://localhost:8501 ...
start "TRUST-AI Frontend (Streamlit)" cmd /k "cd /d %~dp0 && if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat && streamlit run frontend/dashboard.py"

echo.
echo ==================================================
echo   TRUST-AI is starting!
echo   - Dashboard:    http://localhost:8501
echo   - API Docs:     http://127.0.0.1:8000/docs
echo   - Health Check: http://127.0.0.1:8000/health
echo   To stop both services, run stop.bat
echo ==================================================
pause
