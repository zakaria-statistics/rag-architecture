#!/bin/bash
# ============================================
# RAG Mastery - Full Pipeline Demo
# Runs the end-to-end RAG pipeline example
# ============================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

VENV_DIR="$PROJECT_DIR/.venv"
if [ -d "$VENV_DIR" ]; then
    source "$VENV_DIR/bin/activate"
fi

echo "Running full RAG pipeline..."
python3 "$PROJECT_DIR/examples/full_pipeline.py"
