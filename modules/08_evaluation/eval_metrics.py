#!/usr/bin/env python3
"""
Module 08: RAG Evaluation
============================
How do you know if your RAG system is working well? This module implements
retrieval and generation quality metrics.

Concepts covered:
- Precision@k and Recall@k
- Mean Reciprocal Rank (MRR)
- Context relevance scoring
- Answer faithfulness checking
- ROUGE score for answer quality
"""

import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_chunking"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05_retrieval"))
from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive
from retrieval_methods import TFIDFRetriever, BM25Retriever, HybridRetriever


# ---------- Retrieval Metrics ----------

def precision_at_k(retrieved_indices: list[int], relevant_indices: set[int], k: int) -> float:
    """Of the top-k retrieved documents, what fraction is relevant?"""
    top_k = retrieved_indices[:k]
    relevant_in_top_k = sum(1 for idx in top_k if idx in relevant_indices)
    return relevant_in_top_k / k


def recall_at_k(retrieved_indices: list[int], relevant_indices: set[int], k: int) -> float:
    """Of all relevant documents, what fraction appears in top-k?"""
    if not relevant_indices:
        return 0.0
    top_k = retrieved_indices[:k]
    relevant_in_top_k = sum(1 for idx in top_k if idx in relevant_indices)
    return relevant_in_top_k / len(relevant_indices)


def mean_reciprocal_rank(retrieved_indices: list[int], relevant_indices: set[int]) -> float:
    """What is the rank of the first relevant result? (1/rank)"""
    for rank, idx in enumerate(retrieved_indices, 1):
        if idx in relevant_indices:
            return 1.0 / rank
    return 0.0


# ---------- Generation Metrics ----------

def rouge_1_f1(reference: str, generated: str) -> float:
    """Compute ROUGE-1 F1 score (unigram overlap)."""
    ref_tokens = set(reference.lower().split())
    gen_tokens = set(generated.lower().split())

    if not ref_tokens or not gen_tokens:
        return 0.0

    overlap = ref_tokens & gen_tokens
    precision = len(overlap) / len(gen_tokens)
    recall = len(overlap) / len(ref_tokens)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def faithfulness_check(answer: str, context: str) -> dict:
    """Simple faithfulness check: what fraction of answer claims appear in context?

    This is a simplified version. Production systems use LLM-as-judge.
    """
    # Extract key phrases from answer (simple: 2-3 word ngrams)
    answer_words = answer.lower().split()
    context_lower = context.lower()

    total_ngrams = 0
    supported_ngrams = 0

    for n in [2, 3]:
        for i in range(len(answer_words) - n + 1):
            ngram = " ".join(answer_words[i : i + n])
            total_ngrams += 1
            if ngram in context_lower:
                supported_ngrams += 1

    support_ratio = supported_ngrams / total_ngrams if total_ngrams > 0 else 0.0

    return {
        "total_ngrams": total_ngrams,
        "supported_ngrams": supported_ngrams,
        "support_ratio": support_ratio,
    }


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 08: RAG Evaluation")
    print("=" * 60)

    # Load and chunk documents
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

    print(f"\nIndexed {len(all_chunks)} chunks\n")

    # Define test cases with known relevant chunks
    # (In practice, you'd have human-labeled relevance judgments)
    test_cases = [
        {
            "query": "How many days can I work remotely?",
            "relevant_keywords": ["remote", "3 days", "hybrid"],
            "reference_answer": "Employees may work remotely up to 3 days per week with manager approval.",
        },
        {
            "query": "What are the API rate limits?",
            "relevant_keywords": ["rate limit", "requests", "hour"],
            "reference_answer": "Free tier allows 100 requests/hour, Pro tier 10,000, Enterprise unlimited.",
        },
    ]

    # Find "relevant" chunks by keyword matching (proxy for human labels)
    for tc in test_cases:
        relevant_indices = set()
        for i, chunk in enumerate(all_chunks):
            if any(kw in chunk.lower() for kw in tc["relevant_keywords"]):
                relevant_indices.add(i)
        tc["relevant_indices"] = relevant_indices

    # Evaluate retrievers
    retrievers = {
        "TF-IDF": TFIDFRetriever(all_chunks),
        "BM25": BM25Retriever(all_chunks),
        "Hybrid": HybridRetriever(all_chunks),
    }

    print("PART 1: Retrieval Quality Metrics")
    print("-" * 40)

    for tc in test_cases:
        print(f"\nQuery: \"{tc['query']}\"")
        print(f"Known relevant chunks: {len(tc['relevant_indices'])}")

        for name, retriever in retrievers.items():
            results = retriever.search(tc["query"], k=5)
            retrieved_indices = [idx for idx, _ in results]

            p_at_3 = precision_at_k(retrieved_indices, tc["relevant_indices"], k=3)
            r_at_5 = recall_at_k(retrieved_indices, tc["relevant_indices"], k=5)
            mrr = mean_reciprocal_rank(retrieved_indices, tc["relevant_indices"])

            print(f"  {name:12s} | P@3={p_at_3:.2f}  R@5={r_at_5:.2f}  MRR={mrr:.2f}")

    # Evaluate generation quality
    print(f"\n\nPART 2: Generation Quality Metrics")
    print("-" * 40)

    simulated_answers = [
        "Employees can work remotely up to 3 days per week with manager approval under the hybrid work model.",
        "The API rate limits are 100 requests per hour for free tier, 10,000 for Pro, and unlimited for Enterprise.",
    ]

    for tc, answer in zip(test_cases, simulated_answers):
        print(f"\nQuery: \"{tc['query']}\"")
        print(f"Reference: \"{tc['reference_answer']}\"")
        print(f"Generated: \"{answer}\"")

        # ROUGE-1
        rouge = rouge_1_f1(tc["reference_answer"], answer)
        print(f"  ROUGE-1 F1: {rouge:.4f}")

        # Faithfulness
        context = "\n".join(all_chunks[i] for i in tc["relevant_indices"])
        faith = faithfulness_check(answer, context)
        print(f"  Faithfulness: {faith['support_ratio']:.2f} ({faith['supported_ngrams']}/{faith['total_ngrams']} ngrams supported)")

    print("\n" + "=" * 60)
    print("[CONCEPT] Evaluation tells you if your RAG is actually working.")
    print("  - Retrieval: P@k, R@k, MRR measure if you find the right chunks")
    print("  - Generation: ROUGE, faithfulness measure answer quality")
    print("  - Production: use LLM-as-judge for nuanced evaluation")
    print("\nNext: Module 09 (Advanced) -- re-ranking, query expansion, RAG Fusion.")
