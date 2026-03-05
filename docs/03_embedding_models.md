# Embedding Models

## What Are Embeddings?

An embedding converts text into a dense numerical vector that captures semantic meaning. Similar texts have similar vectors.

```
"The cat sat on the mat"    --> [0.12, -0.34, 0.56, 0.78, ...]  (384 dimensions)
"A feline rested on a rug"  --> [0.11, -0.31, 0.58, 0.76, ...]  (very similar!)
"Stock prices rose today"   --> [-0.45, 0.67, -0.12, 0.23, ...] (very different!)
```

## Sparse vs Dense

| Type | Example | Dimensions | Values |
|------|---------|-----------|--------|
| Sparse (TF-IDF) | `[0, 0, 0, 2.3, 0, 0, 1.1, 0, ...]` | vocab size (~50k) | mostly zeros |
| Dense | `[0.12, -0.34, 0.56, ...]` | 384-1536 | all non-zero |

Dense embeddings capture semantic relationships that sparse vectors miss.

## Popular Embedding Models

| Model | Dimensions | Speed | Quality | Use Case |
|-------|-----------|-------|---------|----------|
| all-MiniLM-L6-v2 | 384 | Fast | Good | Development, small datasets |
| all-mpnet-base-v2 | 768 | Medium | Better | Production, general purpose |
| BGE-large-en | 1024 | Slow | Best (open) | High-accuracy retrieval |
| text-embedding-3-small (OpenAI) | 1536 | API call | Excellent | Cloud-first deployments |

## Key Rule: Same Model for Indexing and Querying

The embedding model used to encode your documents MUST be the same one used to encode queries. Vectors from different models live in different "spaces" and cannot be compared.

## Distance Metrics

| Metric | Formula | Range | When to Use |
|--------|---------|-------|-------------|
| Cosine Similarity | dot(A,B) / (norm(A) * norm(B)) | [-1, 1] | Default choice, normalized |
| Euclidean (L2) | sqrt(sum((A-B)^2)) | [0, inf) | When magnitude matters |
| Dot Product | sum(A*B) | (-inf, inf) | When vectors are pre-normalized |

Most embedding models are trained with cosine similarity -- use it as your default.
