@echo off
echo ========================================================
echo   Multimodal Medical Diagnosis System - Setup & Run
echo ========================================================

echo.
echo [Step 1/4] Installing dependencies...
pip install -r Simplified_Multimodal_Medical_Diagnosis/requirements.txt
if %errorlevel% neq 0 (
    echo Error installing requirements. Please check your internet connection or python installation.
    pause
    exit /b %errorlevel%
)

echo.
echo [Step 2/4] Generating synthetic data...
python generate_data.py
if %errorlevel% neq 0 (
    echo Error generating data.
    pause
    exit /b %errorlevel%
)

echo.
echo [Step 3/4] Training models...
python train_models.py
if %errorlevel% neq 0 (
    echo Error training models.
    pause
    exit /b %errorlevel%
)

echo.
echo [Step 4/4] Launching Application...
echo The app will open in your default browser.
echo Press Ctrl+C in this window to stop the server.
streamlit run Simplified_Multimodal_Medical_Diagnosis/app.py

pause
