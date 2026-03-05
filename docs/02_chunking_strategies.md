# Chunking Strategies

## Why Chunking Matters

LLMs have limited context windows. You can't feed entire documents -- you need to split them into smaller, meaningful pieces. Chunking strategy directly impacts retrieval quality:

- **Too large**: Chunks contain irrelevant info that dilutes the answer
- **Too small**: Chunks lose context needed to understand the passage
- **Bad boundaries**: Chunks split mid-sentence or mid-concept

## Strategy Overview

### 1. Fixed-Size Chunking
Split every N characters/tokens with optional overlap.

```
Chunk 1: [chars 0-500]
Chunk 2: [chars 400-900]  (100 char overlap)
Chunk 3: [chars 800-1300]
```

- Pros: Simple, predictable chunk sizes
- Cons: Splits mid-sentence, ignores document structure

### 2. Sentence-Based Chunking
Split on sentence boundaries, group sentences until size limit.

- Pros: Respects sentence boundaries
- Cons: Sentences vary in length, may split paragraphs awkwardly

### 3. Recursive Character Splitting
Try splitting by paragraphs first, then sentences, then characters. LangChain's default.

```
Separators: ["\n\n", "\n", ". ", " ", ""]
```

- Pros: Respects document hierarchy (paragraphs > sentences > words)
- Cons: Still character-based at the lowest level

### 4. Semantic Chunking
Group sentences by semantic similarity -- start a new chunk when the topic shifts.

- Pros: Topic-coherent chunks
- Cons: Slower, requires embedding computation

### 5. Document-Structure-Aware
Split by markdown headers, HTML tags, or other structural markers.

- Pros: Preserves document organization
- Cons: Requires structured input

## Recommended Defaults

| Parameter | Recommended Value | Why |
|-----------|------------------|-----|
| Chunk size | 500-1000 tokens | Balances context and precision |
| Overlap | 10-20% of chunk size | Preserves context at boundaries |
| Strategy | Recursive character | Good default for most docs |

## Overlap Explained

```
Document: "The cat sat on the mat. The dog chased the cat. The bird watched from above."

Without overlap (size=40):
  Chunk 1: "The cat sat on the mat. The dog chased"
  Chunk 2: "the cat. The bird watched from above."

With overlap (size=40, overlap=15):
  Chunk 1: "The cat sat on the mat. The dog chased"
  Chunk 2: "The dog chased the cat. The bird watched"
  Chunk 3: "The bird watched from above."
```

Overlap ensures that information near chunk boundaries isn't lost.
