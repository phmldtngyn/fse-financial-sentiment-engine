@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

where cloudflared >nul 2>nul
if errorlevel 1 (
    echo [CANH BAO] Chua cai cloudflared!
    echo Cai nhanh trong 1 lenh PowerShell: winget install --id Cloudflare.cloudflared
    echo Dang mo Web-App cuc bo tai http://127.0.0.1:8000 ...
    "%PY%" webapp\server.py
    pause
    exit /b 1
)

echo ============================================================
echo   Dang khoi dong may chu FSE cuc bo (Port 8000)...
echo ============================================================
start "FSE Local Server" /min "%PY%" webapp\server.py --no-browser
timeout /t 2 /nobreak >nul

echo ============================================================
echo   Dang mo duong ham HTTPS cong khai (Cloudflare Tunnel)...
echo   Copy link https://...trycloudflare.com ben duoi de gui thay!
echo ============================================================
cloudflared tunnel --url http://127.0.0.1:8000
pause
