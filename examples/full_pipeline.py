#!/usr/bin/env python3
"""
Full RAG Pipeline Example
============================
This brings together all modules into a single end-to-end pipeline:

  Load docs -> Chunk -> Embed -> Index -> Retrieve -> Augment -> Generate

Run with: python examples/full_pipeline.py
"""

import sys
from pathlib import Path

# Add module paths
project_root = Path(__file__).resolve().parent.parent
for mod in ["01_foundations", "02_chunking", "05_retrieval", "06_augmentation", "07_generation"]:
    sys.path.insert(0, str(project_root / "modules" / mod))

from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive
from retrieval_methods import HybridRetriever
from prompt_builder import build_prompt


def run_pipeline(query: str, data_dir: str, verbose: bool = True):
    """Execute the full RAG pipeline for a given query.

    Returns:
        dict with keys: query, chunks, sources, prompt, answer
    """
    # ---- STEP 1: Load Documents ----
    docs = load_directory(data_dir)
    if verbose:
        print(f"[1/5 LOAD]     {len(docs)} documents loaded")

    # ---- STEP 2: Chunk ----
    all_chunks = []
    chunk_sources = []
    for doc in docs:
        text = clean_text(doc["content"])
        chunks = chunk_recursive(text, chunk_size=500, overlap=100)
        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_sources.append(doc["metadata"]["filename"])

    if verbose:
        print(f"[2/5 CHUNK]    {len(all_chunks)} chunks created (500 chars, 100 overlap)")

    # ---- STEP 3: Retrieve ----
    retriever = HybridRetriever(all_chunks)
    results = retriever.search(query, k=3)
    retrieved_chunks = [all_chunks[idx] for idx, _ in results]
    retrieved_sources = [chunk_sources[idx] for idx, _ in results]

    if verbose:
        print(f"[3/5 RETRIEVE] Top {len(results)} chunks found (hybrid: BM25 + dense)")
        for rank, (idx, score) in enumerate(results, 1):
            print(f"               {rank}. [{chunk_sources[idx]}] score={score:.4f}")

    # ---- STEP 4: Augment ----
    prompt = build_prompt(
        query=query,
        chunks=retrieved_chunks,
        sources=retrieved_sources,
        template="cited",
        max_context_tokens=2000,
    )

    if verbose:
        print(f"[4/5 AUGMENT]  Prompt built ({len(prompt)} chars, ~{len(prompt)//4} tokens)")

    # ---- STEP 5: Generate ----
    if verbose:
        print(f"[5/5 GENERATE] Sending to LLM...")

    try:
        from generation_demo import generate
        answer = generate(prompt, temperature=0.0)
    except Exception:
        answer = "(Generation skipped -- no LLM API key configured)"

    return {
        "query": query,
        "chunks_retrieved": len(results),
        "sources": retrieved_sources,
        "prompt_length": len(prompt),
        "answer": answer,
    }


# --- Main ---
if __name__ == "__main__":
    print("=" * 60)
    print("  RAG MASTERY: Full Pipeline Demo")
    print("=" * 60)

    data_dir = str(project_root / "data" / "sample_docs")

    queries = [
        "How many days per week can employees work remotely?",
        "What authentication does the NovaFlow API use?",
        "What should I do if I discover a security incident?",
        "How does the performance review process work?",
    ]

    for query in queries:
        print(f"\n{'=' * 60}")
        print(f"QUERY: {query}")
        print(f"{'=' * 60}\n")

        result = run_pipeline(query, data_dir)

        print(f"\nANSWER: {result['answer']}")
        print(f"\nSources used: {result['sources']}")

    print(f"\n{'=' * 60}")
    print("Pipeline complete. This is the full RAG flow:")
    print("  Load -> Chunk -> Retrieve -> Augment -> Generate")
    print()
    print("To improve results, experiment with:")
    print("  - Chunk size (module 02)")
    print("  - Embedding model (module 03)")
    print("  - Retrieval method (module 05)")
    print("  - Prompt template (module 06)")
    print("  - Advanced techniques (module 09)")
    print("=" * 60)
