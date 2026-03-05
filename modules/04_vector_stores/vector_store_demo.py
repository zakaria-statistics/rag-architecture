#!/usr/bin/env python3
"""
Module 04: Vector Stores
==========================
Vector stores are databases optimized for similarity search over embeddings.
This module demonstrates building and querying vector indices with FAISS.

Concepts covered:
- Building a FAISS index from document embeddings
- Different index types (Flat, IVF)
- Similarity search (top-k nearest neighbors)
- Persisting and loading indices
"""

import numpy as np
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_chunking"))
from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive


def demo_faiss_basics():
    """Demonstrate core FAISS operations."""
    print("PART 1: FAISS Basics")
    print("-" * 40)

    try:
        import faiss
    except ImportError:
        print("  [SKIP] faiss-cpu not installed. Install with: pip install faiss-cpu")
        _show_conceptual_faiss()
        return False

    # Create random vectors to simulate embeddings
    np.random.seed(42)
    d = 384  # dimension (like all-MiniLM-L6-v2)
    n_docs = 1000  # number of document vectors

    # Simulate document embeddings (in practice these come from an embedding model)
    doc_vectors = np.random.randn(n_docs, d).astype("float32")
    # Normalize (required for cosine similarity with IndexFlatIP)
    faiss.normalize_L2(doc_vectors)

    # --- Flat Index (brute force, exact) ---
    print("\n  1. Flat Index (exact search):")
    index_flat = faiss.IndexFlatIP(d)  # Inner Product (= cosine for normalized vecs)
    index_flat.add(doc_vectors)
    print(f"     Vectors indexed: {index_flat.ntotal}")

    # Search
    query = np.random.randn(1, d).astype("float32")
    faiss.normalize_L2(query)

    start = time.time()
    distances, indices = index_flat.search(query, k=5)
    flat_time = time.time() - start

    print(f"     Top 5 indices: {indices[0]}")
    print(f"     Top 5 scores:  {distances[0].round(4)}")
    print(f"     Search time:   {flat_time*1000:.2f}ms")

    # --- IVF Index (approximate, faster for large datasets) ---
    print("\n  2. IVF Index (approximate search):")
    nlist = 10  # number of clusters
    quantizer = faiss.IndexFlatIP(d)
    index_ivf = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)

    # IVF requires training
    index_ivf.train(doc_vectors)
    index_ivf.add(doc_vectors)
    index_ivf.nprobe = 3  # search 3 nearest clusters

    start = time.time()
    distances_ivf, indices_ivf = index_ivf.search(query, k=5)
    ivf_time = time.time() - start

    print(f"     Vectors indexed: {index_ivf.ntotal}")
    print(f"     Top 5 indices: {indices_ivf[0]}")
    print(f"     Top 5 scores:  {distances_ivf[0].round(4)}")
    print(f"     Search time:   {ivf_time*1000:.2f}ms")

    # Compare results
    overlap = len(set(indices[0]) & set(indices_ivf[0]))
    print(f"\n  Result overlap (flat vs IVF): {overlap}/5")
    print("  IVF trades slight accuracy for speed (matters at millions of vectors)")

    return True


def demo_with_real_documents():
    """Build a vector store from actual sample documents."""
    print("\nPART 2: Vector Store with Real Documents")
    print("-" * 40)

    try:
        import faiss
    except ImportError:
        return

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

    print(f"  Documents loaded: {len(docs)}")
    print(f"  Total chunks: {len(all_chunks)}")

    # Create embeddings (using TF-IDF as fallback if sentence-transformers unavailable)
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(all_chunks, show_progress_bar=False)
        print(f"  Embedding model: all-MiniLM-L6-v2 (dense, 384d)")
    except ImportError:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(max_features=384)
        embeddings = vectorizer.fit_transform(all_chunks).toarray().astype("float32")
        print(f"  Embedding model: TF-IDF (sparse, {embeddings.shape[1]}d)")

    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    # Build index
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)

    # Search
    queries = [
        "What is the remote work policy?",
        "How does authentication work in the API?",
        "What happens during a security incident?",
    ]

    for query_text in queries:
        try:
            query_vec = model.encode([query_text]).astype("float32")
        except NameError:
            query_vec = vectorizer.transform([query_text]).toarray().astype("float32")

        faiss.normalize_L2(query_vec)
        distances, indices = index.search(query_vec, k=3)

        print(f"\n  Query: \"{query_text}\"")
        for rank, (idx, score) in enumerate(zip(indices[0], distances[0]), 1):
            source = chunk_sources[idx]
            preview = all_chunks[idx][:100].replace("\n", " ")
            print(f"    {rank}. [{source}] score={score:.4f} -- \"{preview}...\"")


def _show_conceptual_faiss():
    """Show conceptual explanation when FAISS isn't available."""
    print("\n  FAISS is a library by Meta for efficient similarity search.")
    print("  Core operations:")
    print("    index = faiss.IndexFlatL2(384)  # Create index for 384-dim vectors")
    print("    index.add(embeddings)            # Add document vectors")
    print("    D, I = index.search(query, k=5)  # Find 5 nearest neighbors")
    print()
    print("  Index types:")
    print("    Flat   -- exact search, checks all vectors. Best for <50k docs.")
    print("    IVF    -- clusters vectors, searches nearby clusters only. Faster.")
    print("    HNSW   -- graph-based. Very fast search, high memory usage.")


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 04: Vector Stores")
    print("=" * 60)
    print()

    has_faiss = demo_faiss_basics()
    if has_faiss:
        demo_with_real_documents()

    print("\n" + "=" * 60)
    print("[CONCEPT] Vector stores enable fast similarity search at scale.")
    print("  - Flat index: exact but slow for large datasets")
    print("  - IVF/HNSW: approximate but much faster")
    print("  - Always normalize vectors for cosine similarity")
    print("\nNext: Module 05 (Retrieval) -- TF-IDF, BM25, dense, and hybrid.")
