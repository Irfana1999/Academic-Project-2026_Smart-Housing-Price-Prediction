@echo off
title ValuationAI - Property Analytics Platform
color 0A
echo =========================================
echo    VALUATIONAI - PROPERTY ANALYTICS
echo =========================================
echo.
echo [INFO] Installing dependencies...
pip install -r requirements.txt
echo.
echo [INFO] Training AI model...
python train_model.py
echo.
echo [INFO] Starting ValuationAI server...
echo.
echo =========================================
echo    Server running at: http://localhost:5000
echo    Press CTRL+C to stop the server
echo =========================================
echo.
python app.py
pause
