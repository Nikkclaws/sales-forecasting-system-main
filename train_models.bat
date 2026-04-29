@echo off
title Training Sales Forecasting Models
color 0B

echo ============================================================
echo   SALES FORECASTING SYSTEM — MODEL TRAINING
echo ============================================================
echo.
echo   This will train all models for a DEMO (fast mode).
echo   Models: ARIMA, Prophet, XGBoost, LSTM
echo   (SARIMA skipped in demo mode for speed)
echo.
echo   Estimated time: 10-30 minutes depending on your machine
echo.
echo   Press CTRL+C at any time to cancel.
echo ============================================================
echo.

REM ── Activate venv ───────────────────────────────────────────
if exist ".venv312\Scripts\activate.bat" (
    call .venv312\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

REM ── Check training mode ──────────────────────────────────────
set /p CHOICE="Train all states? (y=all, n=demo with top 3 states) [n]: "
if /i "%CHOICE%"=="y" (
    echo.
    echo Training ALL states...
    python train_quick.py
) else (
    echo.
    echo Training top 3 states in DEMO mode (fast)...
    python train_quick.py --demo
)

echo.
echo ============================================================
echo Training complete! Run start_local.bat to launch the app.
echo ============================================================
pause
