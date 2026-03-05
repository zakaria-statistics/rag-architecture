#!/usr/bin/env python3
"""
Module 05: Retrieval Methods
===============================
Retrieval is the core of RAG -- finding the most relevant chunks for a query.
This module implements and compares all major retrieval strategies.

Concepts covered:
- TF-IDF retrieval (sparse, keyword-based)
- BM25 retrieval (improved sparse)
- Dense retrieval (semantic, embedding-based)
- Hybrid retrieval (combining sparse + dense)
- Reciprocal Rank Fusion (RRF)
"""

import re
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_chunking"))
from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive


class TFIDFRetriever:
    """Sparse retrieval using TF-IDF + cosine similarity."""

    def __init__(self, documents: list[str]):
        self.documents = documents
        self.vectorizer = TfidfVectorizer()
        self.doc_matrix = self.vectorizer.fit_transform(documents)

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_k = scores.argsort()[-k:][::-1]
        return [(idx, scores[idx]) for idx in top_k]


class BM25Retriever:
    """Sparse retrieval using BM25 (Okapi variant)."""

    def __init__(self, documents: list[str]):
        self.documents = documents
        tokenized = [self._tokenize(doc) for doc in documents]
        self.bm25 = BM25Okapi(tokenized)

    def _tokenize(self, text: str) -> list[str]:
        return re.sub(r"[^a-zA-Z\s]", "", text.lower()).split()

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_k = scores.argsort()[-k:][::-1]
        return [(idx, scores[idx]) for idx in top_k]


class DenseRetriever:
    """Dense retrieval using sentence-transformers embeddings."""

    def __init__(self, documents: list[str], model_name: str = "all-MiniLM-L6-v2"):
        self.documents = documents
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
            self.doc_embeddings = self.model.encode(documents, show_progress_bar=False)
        except ImportError:
            print("  [!] sentence-transformers not available, falling back to TF-IDF")
            self.model = None
            self._fallback_vec = TfidfVectorizer(max_features=384)
            self.doc_embeddings = self._fallback_vec.fit_transform(documents).toarray()

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        if self.model:
            query_emb = self.model.encode([query])
        else:
            query_emb = self._fallback_vec.transform([query]).toarray()

        scores = cosine_similarity(query_emb, self.doc_embeddings).flatten()
        top_k = scores.argsort()[-k:][::-1]
        return [(idx, scores[idx]) for idx in top_k]


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[int, float]]], k: int = 60
) -> list[tuple[int, float]]:
    """Combine multiple ranked result lists using RRF.

    RRF_score(d) = sum(1 / (k + rank_i(d))) for each retriever i

    This is a robust way to merge results from different retrieval methods
    without needing to normalize their scores.
    """
    rrf_scores = {}
    for results in result_lists:
        for rank, (doc_idx, _score) in enumerate(results):
            if doc_idx not in rrf_scores:
                rrf_scores[doc_idx] = 0.0
            rrf_scores[doc_idx] += 1.0 / (k + rank + 1)

    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_results


class HybridRetriever:
    """Hybrid retrieval combining BM25 + Dense using RRF."""

    def __init__(self, documents: list[str]):
        self.documents = documents
        self.bm25 = BM25Retriever(documents)
        self.dense = DenseRetriever(documents)

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        bm25_results = self.bm25.search(query, k=k * 2)
        dense_results = self.dense.search(query, k=k * 2)
        fused = reciprocal_rank_fusion([bm25_results, dense_results])
        return fused[:k]


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 05: Retrieval Methods")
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

    print(f"\nIndexed {len(all_chunks)} chunks from {len(docs)} documents\n")

    # Build retrievers
    tfidf_ret = TFIDFRetriever(all_chunks)
    bm25_ret = BM25Retriever(all_chunks)
    dense_ret = DenseRetriever(all_chunks)
    hybrid_ret = HybridRetriever(all_chunks)

    queries = [
        "How many days can I work from home?",
        "What are the API rate limits?",
        "How do I report a security breach?",
    ]

    for query in queries:
        print(f"{'=' * 60}")
        print(f"Query: \"{query}\"")
        print(f"{'=' * 60}")

        for name, retriever in [
            ("TF-IDF", tfidf_ret),
            ("BM25", bm25_ret),
            ("Dense", dense_ret),
            ("Hybrid (BM25+Dense, RRF)", hybrid_ret),
        ]:
            results = retriever.search(query, k=3)
            print(f"\n  {name}:")
            for rank, (idx, score) in enumerate(results, 1):
                src = chunk_sources[idx]
                preview = all_chunks[idx][:80].replace("\n", " ")
                print(f"    {rank}. [{src}] {score:.4f} -- \"{preview}...\"")

        print()

    print("[CONCEPT] Different retrievers have different strengths:")
    print("  - BM25: great for keyword-heavy queries")
    print("  - Dense: great for semantic/paraphrased queries")
    print("  - Hybrid: robust across both -- recommended default")
    print("\nNext: Module 06 (Augmentation) -- building the LLM prompt.")
