#!/usr/bin/env python3
"""
Module 09: Advanced RAG Techniques
=====================================
Beyond basic RAG, there are techniques to significantly improve quality.
This module demonstrates the most impactful advanced patterns.

Concepts covered:
- Query expansion (generating multiple search queries)
- Contextual compression (extracting only relevant sentences)
- Re-ranking with cross-encoders
- RAG Fusion (multi-query + RRF)
- Corrective RAG (CRAG) pattern
"""

import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_chunking"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05_retrieval"))
from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive
from retrieval_methods import BM25Retriever, DenseRetriever, reciprocal_rank_fusion


# ---------- Technique 1: Query Expansion ----------

def expand_query(query: str) -> list[str]:
    """Generate multiple search queries from a single user question.

    In production, you'd use an LLM to generate these variations.
    Here we demonstrate the concept with rule-based expansion.
    """
    expansions = [query]  # Always include original

    # Simple synonym/rephrase rules (LLM would do this much better)
    replacements = {
        "how many": ["what number of", "how much"],
        "can i": ["am i allowed to", "is it possible to"],
        "what is": ["describe", "explain"],
        "work from home": ["remote work", "wfh", "work remotely"],
        "security": ["cybersecurity", "infosec", "data protection"],
        "api": ["endpoint", "interface", "service"],
    }

    query_lower = query.lower()
    for pattern, alternatives in replacements.items():
        if pattern in query_lower:
            for alt in alternatives:
                expanded = query_lower.replace(pattern, alt)
                expansions.append(expanded)

    return expansions[:4]  # Limit to 4 queries


# ---------- Technique 2: Contextual Compression ----------

def compress_context(chunk: str, query: str) -> str:
    """Extract only the sentences from a chunk that are relevant to the query.

    This reduces noise in the context sent to the LLM.
    In production, use an LLM or cross-encoder for this.
    """
    query_terms = set(query.lower().split())
    sentences = re.split(r"(?<=[.!?])\s+", chunk)

    relevant_sentences = []
    for sentence in sentences:
        sentence_terms = set(sentence.lower().split())
        overlap = query_terms & sentence_terms
        if len(overlap) >= 2 or len(overlap) / max(len(query_terms), 1) > 0.3:
            relevant_sentences.append(sentence)

    if not relevant_sentences:
        # If no sentence matched, return the first two as fallback
        return " ".join(sentences[:2])

    return " ".join(relevant_sentences)


# ---------- Technique 3: RAG Fusion ----------

def rag_fusion_search(
    query: str,
    retriever_bm25: BM25Retriever,
    retriever_dense: DenseRetriever,
    k: int = 5,
) -> list[tuple[int, float]]:
    """RAG Fusion: expand query into multiple variants, retrieve for each, then fuse.

    Steps:
    1. Generate multiple query variations
    2. Run each query against multiple retrievers
    3. Combine all results using Reciprocal Rank Fusion
    """
    expanded_queries = expand_query(query)
    all_result_lists = []

    for eq in expanded_queries:
        bm25_results = retriever_bm25.search(eq, k=k)
        dense_results = retriever_dense.search(eq, k=k)
        all_result_lists.append(bm25_results)
        all_result_lists.append(dense_results)

    fused = reciprocal_rank_fusion(all_result_lists)
    return fused[:k]


# ---------- Technique 4: Corrective RAG (CRAG) Pattern ----------

def crag_check_relevance(chunk: str, query: str, threshold: float = 0.3) -> str:
    """Classify a retrieved chunk as CORRECT, AMBIGUOUS, or INCORRECT.

    CRAG paper insight: not all retrieved documents are helpful.
    If retrieval quality is low, it's better to acknowledge uncertainty
    than to generate from irrelevant context.

    Returns: "CORRECT", "AMBIGUOUS", or "INCORRECT"
    """
    query_terms = set(re.sub(r"[^a-zA-Z\s]", "", query.lower()).split())
    chunk_terms = set(re.sub(r"[^a-zA-Z\s]", "", chunk.lower()).split())

    if not query_terms:
        return "INCORRECT"

    overlap_ratio = len(query_terms & chunk_terms) / len(query_terms)

    if overlap_ratio > 0.5:
        return "CORRECT"
    elif overlap_ratio > threshold:
        return "AMBIGUOUS"
    else:
        return "INCORRECT"


def crag_pipeline(query: str, chunks: list[str], sources: list[str]) -> dict:
    """Full CRAG pipeline: retrieve, assess, decide action.

    Actions based on relevance:
    - All CORRECT: use retrieved context as-is
    - Mixed: use only CORRECT chunks, compress AMBIGUOUS ones
    - All INCORRECT: flag as low-confidence, suggest reformulation
    """
    assessments = []
    for chunk in chunks:
        relevance = crag_check_relevance(chunk, query)
        assessments.append(relevance)

    correct_chunks = [c for c, a in zip(chunks, assessments) if a == "CORRECT"]
    ambiguous_chunks = [c for c, a in zip(chunks, assessments) if a == "AMBIGUOUS"]
    incorrect_count = assessments.count("INCORRECT")

    if correct_chunks:
        action = "USE_CONTEXT"
        context = correct_chunks
        # Add compressed ambiguous chunks
        for ac in ambiguous_chunks:
            context.append(compress_context(ac, query))
    elif ambiguous_chunks:
        action = "USE_COMPRESSED"
        context = [compress_context(ac, query) for ac in ambiguous_chunks]
    else:
        action = "LOW_CONFIDENCE"
        context = []

    return {
        "action": action,
        "assessments": dict(zip(["chunk_" + str(i) for i in range(len(assessments))], assessments)),
        "usable_context": context,
        "confidence": (len(correct_chunks) + 0.5 * len(ambiguous_chunks)) / max(len(chunks), 1),
    }


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 09: Advanced RAG Techniques")
    print("=" * 60)

    # Setup
    data_dir = Path(__file__).resolve().parent.parent.parent / "data" / "sample_docs"
    docs = load_directory(str(data_dir))

    all_chunks = []
    chunk_sources = []
    for doc in docs:
        text = clean_text(doc["content"])
        chunks = chunk_recursive(text, chunk_size=500, overlap=100)
        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_sources.append(doc["metadata"]["filename"])

    bm25_ret = BM25Retriever(all_chunks)
    dense_ret = DenseRetriever(all_chunks)

    # --- Demo 1: Query Expansion ---
    print("\n" + "=" * 60)
    print("TECHNIQUE 1: Query Expansion")
    print("=" * 60)

    query = "How many days can I work from home?"
    expanded = expand_query(query)
    print(f"\nOriginal query: \"{query}\"")
    print(f"Expanded to {len(expanded)} variants:")
    for i, eq in enumerate(expanded, 1):
        print(f"  {i}. \"{eq}\"")

    # --- Demo 2: Contextual Compression ---
    print("\n" + "=" * 60)
    print("TECHNIQUE 2: Contextual Compression")
    print("=" * 60)

    results = bm25_ret.search(query, k=1)
    if results:
        chunk = all_chunks[results[0][0]]
        compressed = compress_context(chunk, query)
        print(f"\nQuery: \"{query}\"")
        print(f"\nFull chunk ({len(chunk)} chars):")
        print(f"  \"{chunk[:200]}...\"")
        print(f"\nCompressed ({len(compressed)} chars):")
        print(f"  \"{compressed[:200]}\"")

    # --- Demo 3: RAG Fusion ---
    print("\n" + "=" * 60)
    print("TECHNIQUE 3: RAG Fusion")
    print("=" * 60)

    print(f"\nQuery: \"{query}\"")

    # Standard single-query retrieval
    standard_results = bm25_ret.search(query, k=3)
    print("\nStandard BM25 (single query):")
    for rank, (idx, score) in enumerate(standard_results, 1):
        print(f"  {rank}. [{chunk_sources[idx]}] {score:.4f}")

    # RAG Fusion
    fusion_results = rag_fusion_search(query, bm25_ret, dense_ret, k=3)
    print("\nRAG Fusion (multi-query + multi-retriever + RRF):")
    for rank, (idx, score) in enumerate(fusion_results, 1):
        print(f"  {rank}. [{chunk_sources[idx]}] {score:.4f}")

    # --- Demo 4: CRAG ---
    print("\n" + "=" * 60)
    print("TECHNIQUE 4: Corrective RAG (CRAG)")
    print("=" * 60)

    for test_query in [
        "What is the remote work policy?",  # Should find relevant chunks
        "What is the company's stance on quantum computing?",  # Unlikely to find relevant chunks
    ]:
        results = bm25_ret.search(test_query, k=3)
        retrieved_chunks = [all_chunks[idx] for idx, _ in results]
        retrieved_sources = [chunk_sources[idx] for idx, _ in results]

        crag_result = crag_pipeline(test_query, retrieved_chunks, retrieved_sources)

        print(f"\nQuery: \"{test_query}\"")
        print(f"  Action: {crag_result['action']}")
        print(f"  Confidence: {crag_result['confidence']:.2f}")
        print(f"  Assessments: {crag_result['assessments']}")

    print("\n" + "=" * 60)
    print("[CONCEPT] Advanced techniques address common RAG failure modes:")
    print("  - Query expansion: catches more relevant docs")
    print("  - Compression: reduces noise in context")
    print("  - RAG Fusion: robust retrieval from multiple angles")
    print("  - CRAG: knows when to say 'I don't know'")
