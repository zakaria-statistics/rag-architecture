# Vector Databases

## Why Not a Regular Database?

Traditional databases use exact matching (SQL WHERE clauses). Vector databases use **approximate nearest neighbor (ANN)** search to find the k most similar vectors efficiently.

Brute-force comparison against 1 million 768-dim vectors:
- Exact: ~1 second (checks all vectors)
- ANN (HNSW): ~5 milliseconds (checks ~100 vectors)

## Index Types

### Flat (Brute Force)
- Checks every vector. Exact results.
- Good for: < 50k vectors, when accuracy is critical.

### IVF (Inverted File Index)
- Clusters vectors into groups. Only searches nearby clusters.
- Trade-off: faster search, slightly less accurate.

### HNSW (Hierarchical Navigable Small World)
- Graph-based. Navigates through a multi-layer graph to find neighbors.
- Trade-off: fast search, high memory usage.

### PQ (Product Quantization)
- Compresses vectors to reduce memory. Lossy.
- Trade-off: much less memory, lower accuracy.

## Popular Vector Stores

| Store | Type | Best For |
|-------|------|----------|
| **FAISS** | Library (in-process) | Local dev, research, high performance |
| **ChromaDB** | Embedded DB | Prototyping, small-medium apps |
| **Pinecone** | Managed cloud service | Production, zero-ops |
| **Weaviate** | Self-hosted / cloud | Hybrid search, GraphQL API |
| **Qdrant** | Self-hosted / cloud | Filtering + vector search |
| **pgvector** | PostgreSQL extension | Already using Postgres |

## FAISS Quick Reference

```python
import faiss
import numpy as np

d = 384                          # vector dimension
index = faiss.IndexFlatL2(d)     # brute-force L2 index
index.add(vectors)               # add vectors (numpy array)
D, I = index.search(query, k=5) # search: D=distances, I=indices
```

## ChromaDB Quick Reference

```python
import chromadb

client = chromadb.Client()
collection = client.create_collection("my_docs")
collection.add(documents=texts, ids=ids, metadatas=metas)
results = collection.query(query_texts=["my question"], n_results=5)
```
