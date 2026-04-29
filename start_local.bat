@echo off
title Sales Forecasting System — Local Launcher
color 0A

echo ============================================================
echo   SALES FORECASTING SYSTEM — LOCAL DEMO LAUNCHER
echo ============================================================
echo.

REM ── Detect venv ─────────────────────────────────────────────
if exist ".venv312\Scripts\activate.bat" (
    echo [1/4] Activating virtual environment (.venv312)...
    call .venv312\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    echo [1/4] Activating virtual environment (.venv)...
    call .venv\Scripts\activate.bat
) else (
    echo [1/4] No venv found — using system Python
    echo       Tip: create one with:  python -m venv .venv312
)
echo.

REM ── Check if models are trained ─────────────────────────────
if not exist "artifacts\registry" (
    echo [!] No trained models found.
    echo     Run first:  python train_quick.py --demo
    echo.
    pause
    exit /b 1
)

REM ── Start FastAPI backend ────────────────────────────────────
echo [2/4] Starting FastAPI backend on http://localhost:8000 ...
start "Sales Forecast API" cmd /k "uvicorn sales_forecast.api.app:app --host 0.0.0.0 --port 8000 --log-level info"
echo       API started in a new window.
echo.

REM ── Wait for API to be ready ─────────────────────────────────
echo [3/4] Waiting for API to initialize (8 seconds)...
timeout /t 8 /nobreak >nul
echo.

REM ── Start Streamlit dashboard ─────────────────────────────────
echo [4/4] Starting Streamlit dashboard on http://localhost:8501 ...
set API_URL=http://localhost:8000
start "Sales Forecast Dashboard" cmd /k "set API_URL=http://localhost:8000 && streamlit run app.py --server.port 8501 --server.address localhost --browser.gatherUsageStats false"
echo       Dashboard started in a new window.
echo.

REM ── Open browser ─────────────────────────────────────────────
echo Opening browser...
timeout /t 4 /nobreak >nul
start http://localhost:8501

echo ============================================================
echo   READY!
echo   Dashboard : http://localhost:8501
echo   API Docs  : http://localhost:8000/docs
echo   API Health: http://localhost:8000/health
echo ============================================================
echo.
echo Press any key to close this launcher window.
echo (The API and Dashboard windows will keep running)
pause >nul
