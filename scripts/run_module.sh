#!/bin/bash
# ============================================
# RAG Mastery - Module Runner
# Usage: ./scripts/run_module.sh <module_number>
# Example: ./scripts/run_module.sh 01
# ============================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if [ -z "$1" ]; then
    echo "Usage: $0 <module_number>"
    echo ""
    echo "Available modules:"
    echo "  01 - Foundations (document loading)"
    echo "  02 - Chunking strategies"
    echo "  03 - Embeddings (sparse vs dense)"
    echo "  04 - Vector stores (FAISS)"
    echo "  05 - Retrieval methods (TF-IDF, BM25, dense, hybrid)"
    echo "  06 - Augmentation (prompt construction)"
    echo "  07 - Generation (LLM integration)"
    echo "  08 - Evaluation (quality metrics)"
    echo "  09 - Advanced (re-ranking, RAG Fusion, CRAG)"
    echo "  all - Run all modules sequentially"
    exit 1
fi

# Activate venv if it exists
VENV_DIR="$PROJECT_DIR/.venv"
if [ -d "$VENV_DIR" ]; then
    source "$VENV_DIR/bin/activate"
fi

# Map module numbers to scripts
declare -A MODULE_MAP
MODULE_MAP[01]="modules/01_foundations/document_loader.py"
MODULE_MAP[02]="modules/02_chunking/chunking_strategies.py"
MODULE_MAP[03]="modules/03_embeddings/embedding_demo.py"
MODULE_MAP[04]="modules/04_vector_stores/vector_store_demo.py"
MODULE_MAP[05]="modules/05_retrieval/retrieval_methods.py"
MODULE_MAP[06]="modules/06_augmentation/prompt_builder.py"
MODULE_MAP[07]="modules/07_generation/generation_demo.py"
MODULE_MAP[08]="modules/08_evaluation/eval_metrics.py"
MODULE_MAP[09]="modules/09_advanced/advanced_rag.py"

run_module() {
    local num=$1
    local script="${MODULE_MAP[$num]}"

    if [ -z "$script" ]; then
        echo "ERROR: Unknown module '$num'"
        exit 1
    fi

    echo ""
    echo "Running Module $num: $script"
    echo ""
    python3 "$PROJECT_DIR/$script"
    echo ""
    echo "--------------------------------------------"
}

if [ "$1" = "all" ]; then
    echo "Running all modules sequentially..."
    for num in 01 02 03 04 05 06 07 08 09; do
        run_module "$num"
        echo ""
    done
    echo "All modules completed!"
else
    run_module "$1"
fi
