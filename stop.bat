@echo off
title TRUST-AI Shutdown
echo Stopping TRUST-AI backend and frontend windows...

taskkill /FI "WINDOWTITLE eq TRUST-AI Backend (FastAPI)*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq TRUST-AI Frontend (Streamlit)*" /T /F >nul 2>&1

echo TRUST-AI processes stopped.
pause
