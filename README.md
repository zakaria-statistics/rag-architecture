# RAG Mastery: A Complete Breakdown

A modular, hands-on project to understand **Retrieval-Augmented Generation (RAG)** from first principles to production patterns.

## What is RAG?

RAG is an architecture pattern that enhances LLM responses by retrieving relevant context from external knowledge bases before generating an answer. Instead of relying solely on what the model "memorized" during training, RAG grounds responses in your actual data.

```
User Query
    |
    v
+-------------------+
| 1. RETRIEVE       |  Search your knowledge base for relevant documents
+-------------------+
    |
    v
+-------------------+
| 2. AUGMENT        |  Combine retrieved docs with the original query into a prompt
+-------------------+
    |
    v
+-------------------+
| 3. GENERATE       |  Send augmented prompt to the LLM for a grounded answer
+-------------------+
```

## Why RAG?

| Problem with plain LLMs       | How RAG solves it            |
|-------------------------------|------------------------------|
| Knowledge cutoff date          | Retrieves live/updated data  |
| Hallucinations                 | Grounds answers in real docs |
| No access to private data      | Searches your own corpus     |
| Can't cite sources             | Returns source documents     |
| Expensive fine-tuning          | No retraining needed         |

## Project Structure

```
rag-mastery/
|-- docs/                          # Architecture and concept deep-dives
|   |-- 00_architecture.md         # Full RAG architecture overview
|   |-- 01_retrieval_methods.md    # TF-IDF, BM25, dense, hybrid
|   |-- 02_chunking_strategies.md  # How to split documents
|   |-- 03_embedding_models.md     # Turning text into vectors
|   |-- 04_vector_databases.md     # Storing and querying vectors
|   +-- 05_evaluation.md           # Measuring RAG quality
|
|-- modules/                       # Hands-on Python modules (run sequentially)
|   |-- 01_foundations/            # Document loading and text processing
|   |-- 02_chunking/              # Splitting strategies
|   |-- 03_embeddings/            # Vector representations
|   |-- 04_vector_stores/         # FAISS and ChromaDB
|   |-- 05_retrieval/             # TF-IDF, BM25, dense, hybrid
|   |-- 06_augmentation/          # Prompt construction
|   |-- 07_generation/            # LLM integration
|   |-- 08_evaluation/            # Quality metrics
|   +-- 09_advanced/              # Re-ranking, query expansion, RAG Fusion
|
|-- scripts/                       # Setup and runner scripts
|-- data/sample_docs/              # Sample documents for testing
|-- examples/                      # End-to-end pipeline examples
+-- requirements.txt
```

## Quick Start

```bash
# 1. Setup
./scripts/setup.sh

# 2. Run modules in order
./scripts/run_module.sh 01  # Foundations
./scripts/run_module.sh 02  # Chunking
# ... etc

# 3. Run full pipeline example
python examples/full_pipeline.py
```

## Module Progression

| Module | Topic | Key Concepts |
|--------|-------|-------------|
| 01 | Foundations | Document loading, text preprocessing, tokenization |
| 02 | Chunking | Fixed-size, sentence, recursive, semantic splitting |
| 03 | Embeddings | Sparse vs dense vectors, sentence-transformers |
| 04 | Vector Stores | FAISS indexing, similarity search, persistence |
| 05 | Retrieval | TF-IDF, BM25, dense retrieval, hybrid search |
| 06 | Augmentation | Prompt templates, context formatting, token budgets |
| 07 | Generation | LLM integration, streaming, structured output |
| 08 | Evaluation | Relevance, faithfulness, answer quality metrics |
| 09 | Advanced | Re-ranking, query expansion, RAG Fusion, CRAG |

## Prerequisites

- Python 3.10+
- Basic understanding of NLP concepts
- (Optional) An API key for an LLM provider for modules 07+
