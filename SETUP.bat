@echo off
REM Quick setup script for Windows users

echo.
echo ========================================
echo  Legal Case Similarity System - Setup
echo ========================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo Please install Python 3.8+ from python.org
    pause
    exit /b 1
)

echo [1/4] Installing dependencies...
pip install -r requirements.txt -q
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo OK

echo [2/4] Downloading spaCy model...
python -m spacy download en_core_web_sm -q
if errorlevel 1 (
    echo WARNING: spaCy download failed (may have been skipped)
)
echo OK

echo [3/4] Creating dataset (200 legal cases)...
python download_kaggle_data.py
if errorlevel 1 (
    echo ERROR: Failed to create dataset
    pause
    exit /b 1
)
echo OK

echo [4/4] Building FAISS index (this takes 3-10 minutes)...
python build_faiss_index.py
if errorlevel 1 (
    echo ERROR: Failed to build FAISS index
    pause
    exit /b 1
)
echo OK

echo.
echo ========================================
echo  ✅ SETUP COMPLETE!
echo ========================================
echo.
echo To start the application, run:
echo   streamlit run app.py
echo.
echo Then open your browser to: http://localhost:8501
echo.
pause
