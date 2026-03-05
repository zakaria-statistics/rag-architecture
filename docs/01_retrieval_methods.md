# Retrieval Methods Deep Dive

## Overview

Retrieval is the "R" in RAG. The quality of your retrieval directly determines the quality of your generated answers. Bad retrieval = bad answers, no matter how good the LLM is.

## Method Comparison

```
Retrieval Methods
|
|-- Sparse (keyword-based)
|   |-- TF-IDF: Term frequency weighted by rarity
|   |-- BM25: TF-IDF improved with document length normalization
|   +-- Exact match (grep): Simple substring matching
|
|-- Dense (semantic)
|   |-- Bi-encoder: Separate embeddings for query and docs, cosine similarity
|   +-- Cross-encoder: Joint encoding of query+doc pairs (slower, more accurate)
|
+-- Hybrid
    +-- Combines sparse + dense scores (e.g., RRF or weighted sum)
```

## Sparse Retrieval

### TF-IDF (Term Frequency - Inverse Document Frequency)

**Intuition**: A word is important to a document if it appears frequently in that document but rarely across all documents.

```
TF(t, d) = count(t in d) / total_words(d)
IDF(t) = log(total_docs / docs_containing(t))
TF-IDF(t, d) = TF(t, d) * IDF(t)
```

- Strengths: Simple, fast, no training needed
- Weaknesses: No semantic understanding ("car" won't match "automobile")

### BM25 (Best Matching 25)

**Intuition**: Like TF-IDF but with diminishing returns for term frequency and document length normalization.

```
BM25(t, d) = IDF(t) * (TF(t,d) * (k1 + 1)) / (TF(t,d) + k1 * (1 - b + b * |d|/avgdl))

k1 = 1.5 (term frequency saturation)
b  = 0.75 (document length normalization)
```

- Strengths: Better than TF-IDF for most tasks, handles document length well
- Weaknesses: Still keyword-based, no semantic understanding

## Dense Retrieval

### Bi-Encoder

Embeds query and documents separately, then compares with cosine similarity.

```
query_vec  = embed("What is the remote work policy?")    # [0.12, -0.34, 0.56, ...]
doc_vec    = embed("Employees may work remotely 3 days") # [0.11, -0.31, 0.58, ...]
similarity = cosine(query_vec, doc_vec)                   # 0.94
```

- Strengths: Understands semantics, handles synonyms and paraphrases
- Weaknesses: Requires a good embedding model, more compute

### Cross-Encoder

Processes query and document together through a single model. Much more accurate but too slow for searching all documents -- used as a **re-ranker** on top-k results.

```
score = cross_encoder("What is the remote work policy?", "Employees may work remotely 3 days")
# 0.97
```

## Hybrid Retrieval

Combines sparse and dense results. Common fusion strategies:

### Reciprocal Rank Fusion (RRF)
```
RRF_score(d) = sum(1 / (k + rank_i(d))) for each retriever i
k = 60 (constant)
```

### Weighted Sum
```
hybrid_score = alpha * sparse_score + (1 - alpha) * dense_score
```

## When to Use What

| Scenario | Recommended Method |
|----------|-------------------|
| Exact keyword lookup | BM25 |
| Semantic similarity | Dense (bi-encoder) |
| Best overall quality | Hybrid (BM25 + dense) |
| Re-ranking top results | Cross-encoder |
| Limited compute budget | BM25 alone |
