# RAG Architecture: The Complete Picture

## The Problem RAG Solves

Large Language Models (LLMs) have two fundamental limitations:

1. **Static knowledge**: Training data has a cutoff date. The model doesn't know what happened yesterday.
2. **No access to your data**: The model never saw your internal docs, databases, or proprietary information.

RAG fixes both by **retrieving relevant information at query time** and injecting it into the prompt.

## End-to-End Architecture

```
                        INDEXING PIPELINE (offline, runs once or periodically)
                        ====================================================

 +-------------+     +------------+     +-------------+     +--------------+
 | Raw Docs    | --> | Chunking   | --> | Embedding   | --> | Vector Store |
 | (PDF, MD,   |     | Split into |     | Convert to  |     | (FAISS,      |
 |  HTML, etc) |     | passages   |     | vectors     |     |  ChromaDB,   |
 +-------------+     +------------+     +-------------+     |  Pinecone)   |
                                                            +--------------+
                                                                   |
                                                                   | indexed & stored
                                                                   v

                        QUERY PIPELINE (online, runs per user query)
                        =============================================

 +------------+     +-------------+     +--------------+     +-----------+
 | User Query | --> | Query       | --> | Retrieval    | --> | Re-Rank   |
 |            |     | Embedding   |     | (top-k       |     | (optional)|
 +------------+     +-------------+     |  nearest     |     +-----------+
                                        |  neighbors)  |          |
                                        +--------------+          |
                                                                  v
                    +-------------+     +--------------+     +-----------+
                    | LLM Answer  | <-- | Augmented    | <-- | Retrieved |
                    | (grounded   |     | Prompt       |     | Chunks    |
                    |  in context)|     | (query +     |     |           |
                    +-------------+     |  context)    |     +-----------+
                                        +--------------+
```

## The Two Pipelines

### 1. Indexing Pipeline (Offline)

Runs once when you load your knowledge base, then incrementally as documents change.

| Step | What Happens | Key Decisions |
|------|-------------|---------------|
| **Load** | Read raw documents (PDF, MD, HTML, DB) | Which sources to include |
| **Chunk** | Split into smaller passages | Chunk size, overlap, strategy |
| **Embed** | Convert text chunks to vectors | Which embedding model |
| **Store** | Save vectors + metadata in a vector DB | Which vector store, index type |

### 2. Query Pipeline (Online)

Runs every time a user asks a question.

| Step | What Happens | Key Decisions |
|------|-------------|---------------|
| **Embed Query** | Convert user question to a vector | Same model as indexing |
| **Retrieve** | Find top-k most similar chunks | k value, similarity metric |
| **Re-rank** (optional) | Re-score results with a cross-encoder | Speed vs accuracy tradeoff |
| **Augment** | Build prompt: system + context + query | Prompt template, token budget |
| **Generate** | Send to LLM, get answer | Model choice, temperature |

## Key Concepts Glossary

- **Chunk**: A segment of a document small enough to be useful as context (typically 200-1000 tokens).
- **Embedding**: A dense vector (e.g., 384 or 768 dimensions) that captures the semantic meaning of text.
- **Vector Store**: A database optimized for similarity search over high-dimensional vectors.
- **Top-k Retrieval**: Fetching the k most similar documents to the query.
- **Cosine Similarity**: A measure of how similar two vectors are (1.0 = identical direction, 0 = orthogonal).
- **Cross-Encoder Re-ranker**: A model that scores query-document pairs together for better relevance ranking.
- **Context Window**: The maximum number of tokens an LLM can process in a single request.
- **Hallucination**: When an LLM generates plausible but factually incorrect information.

## RAG vs Fine-Tuning vs Prompt Engineering

| Approach | When to Use | Pros | Cons |
|----------|------------|------|------|
| **Prompt Engineering** | Simple tasks, small context | Fast, no infra needed | Limited by context window |
| **RAG** | Large/changing knowledge bases | No retraining, cites sources | Retrieval quality matters |
| **Fine-Tuning** | Specific style/format needed | Deep behavior change | Expensive, needs data |
| **RAG + Fine-Tuning** | Production systems | Best of both worlds | Most complex to build |
