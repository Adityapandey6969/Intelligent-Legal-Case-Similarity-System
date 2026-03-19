#!/bin/bash
# Quick setup script for Mac/Linux users

echo ""
echo "========================================"
echo " Legal Case Similarity System - Setup"
echo "========================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 not found!"
    echo "Please install Python 3.8+ from python.org"
    exit 1
fi

echo "[1/4] Installing dependencies..."
pip3 install -r requirements.txt -q
echo "OK"

echo "[2/4] Downloading spaCy model..."
python3 -m spacy download en_core_web_sm -q 2>/dev/null || echo "WARNING: spaCy download may have failed"
echo "OK"

echo "[3/4] Creating dataset (200 legal cases)..."
python3 download_kaggle_data.py
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to create dataset"
    exit 1
fi
echo "OK"

echo "[4/4] Building FAISS index (this takes 3-10 minutes)..."
python3 build_faiss_index.py
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to build FAISS index"
    exit 1
fi
echo "OK"

echo ""
echo "========================================"
echo " ✅ SETUP COMPLETE!"
echo "========================================"
echo ""
echo "To start the application, run:"
echo "  streamlit run app.py"
echo ""
echo "Then open your browser to: http://localhost:8501"
echo ""
