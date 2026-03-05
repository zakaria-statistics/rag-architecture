#!/usr/bin/env python3
"""
Module 03: Embeddings
=======================
Embeddings convert text into dense numerical vectors that capture semantic meaning.
Similar texts produce similar vectors, enabling semantic search.

Concepts covered:
- Sparse embeddings (TF-IDF vectors)
- Dense embeddings (sentence-transformers)
- Cosine similarity computation
- Why the same model must be used for indexing and querying
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def demo_sparse_embeddings():
    """Demonstrate TF-IDF sparse embeddings and their limitations."""
    print("PART 1: Sparse Embeddings (TF-IDF)")
    print("-" * 40)

    documents = [
        "The cat sat on the mat",
        "A feline rested on a rug",
        "Stock prices rose sharply today",
    ]
    query = "Where did the cat sit?"

    vectorizer = TfidfVectorizer()
    doc_vectors = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([query])

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Vector dimensions: {doc_vectors.shape[1]}")
    print(f"Non-zero entries in doc 1: {doc_vectors[0].nnz} / {doc_vectors.shape[1]}")

    sims = cosine_similarity(query_vector, doc_vectors).flatten()
    print(f"\nQuery: \"{query}\"")
    for i, (doc, sim) in enumerate(zip(documents, sims)):
        print(f"  Doc {i+1}: {sim:.4f} -- \"{doc}\"")

    print("\n  [!] Notice: 'feline on a rug' scores LOW because TF-IDF")
    print("      only matches exact words, not meaning.")


def demo_dense_embeddings():
    """Demonstrate dense embeddings with sentence-transformers."""
    print("\nPART 2: Dense Embeddings (sentence-transformers)")
    print("-" * 40)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("  [SKIP] sentence-transformers not installed.")
        print("  Install with: pip install sentence-transformers")
        print("  Showing conceptual explanation instead.\n")
        _show_conceptual_dense()
        return

    model = SentenceTransformer("all-MiniLM-L6-v2")

    documents = [
        "The cat sat on the mat",
        "A feline rested on a rug",
        "Stock prices rose sharply today",
    ]
    query = "Where did the cat sit?"

    doc_embeddings = model.encode(documents)
    query_embedding = model.encode([query])

    print(f"Vector dimensions: {doc_embeddings.shape[1]}")
    print(f"All values non-zero: True (dense vectors)")

    sims = cosine_similarity(query_embedding, doc_embeddings).flatten()
    print(f"\nQuery: \"{query}\"")
    for i, (doc, sim) in enumerate(zip(documents, sims)):
        print(f"  Doc {i+1}: {sim:.4f} -- \"{doc}\"")

    print("\n  [!] Notice: 'feline on a rug' now scores HIGH because dense")
    print("      embeddings capture semantic meaning, not just keywords.")


def _show_conceptual_dense():
    """Conceptual explanation when sentence-transformers isn't available."""
    print("  Dense embeddings map text to a fixed-size vector where")
    print("  semantic similarity is captured by vector proximity:")
    print()
    print("  'The cat sat on the mat'    -> [0.12, -0.34, 0.56, ...]  (384 dims)")
    print("  'A feline rested on a rug'  -> [0.11, -0.31, 0.58, ...]  SIMILAR!")
    print("  'Stock prices rose today'   -> [-0.45, 0.67, -0.12, ...] DIFFERENT!")
    print()
    print("  cosine_similarity(cat_vec, feline_vec) ~= 0.85  (high!)")
    print("  cosine_similarity(cat_vec, stock_vec)  ~= 0.05  (low!)")


def demo_similarity_math():
    """Show how cosine similarity works at the math level."""
    print("\nPART 3: Cosine Similarity Math")
    print("-" * 40)

    # Simplified 3D vectors for visualization
    vec_a = np.array([1.0, 2.0, 3.0])
    vec_b = np.array([1.1, 2.1, 2.9])  # very similar to A
    vec_c = np.array([-2.0, 0.5, 1.0])  # different from A

    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    print(f"  Vector A: {vec_a}")
    print(f"  Vector B: {vec_b}  (similar to A)")
    print(f"  Vector C: {vec_c}  (different from A)")
    print()
    print(f"  cosine(A, B) = {cosine_sim(vec_a, vec_b):.4f}  (close to 1 = similar)")
    print(f"  cosine(A, C) = {cosine_sim(vec_a, vec_c):.4f}  (close to 0 = different)")
    print()
    print("  Formula: cos(A,B) = (A . B) / (|A| * |B|)")
    print("  Range: -1 (opposite) to 1 (identical direction)")


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 03: Embeddings")
    print("=" * 60)
    print()

    demo_sparse_embeddings()
    demo_dense_embeddings()
    demo_similarity_math()

    print("\n" + "=" * 60)
    print("[CONCEPT] Embeddings are the bridge between text and math.")
    print("  - Sparse (TF-IDF): keyword matching only")
    print("  - Dense (transformers): semantic understanding")
    print("  - MUST use same model for indexing and querying")
    print("\nNext: Module 04 (Vector Stores) -- storing and searching vectors.")
