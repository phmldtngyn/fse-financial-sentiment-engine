@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo ============================================================
echo   FSE Financial Sentiment Engine - Local Web-App (Port 8000)
echo ============================================================
"%PY%" webapp\server.py
pause
