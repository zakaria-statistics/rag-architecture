# Evaluating RAG Systems

## Two Things to Evaluate

1. **Retrieval Quality**: Did we fetch the right documents?
2. **Generation Quality**: Did the LLM produce a correct, grounded answer?

## Retrieval Metrics

### Precision@k
Of the k documents retrieved, how many are actually relevant?

```
Precision@5 = relevant_in_top_5 / 5
```

### Recall@k
Of all relevant documents that exist, how many did we retrieve?

```
Recall@5 = relevant_in_top_5 / total_relevant
```

### Mean Reciprocal Rank (MRR)
How high is the first relevant result?

```
MRR = 1 / rank_of_first_relevant_result
```

### Normalized Discounted Cumulative Gain (nDCG)
Measures ranking quality -- higher scores for relevant docs ranked higher.

## Generation Metrics

### Faithfulness
Does the answer only contain information from the retrieved context? (No hallucination)

### Answer Relevance
Does the answer actually address the user's question?

### ROUGE Score
Overlap between generated answer and reference answer.

```
ROUGE-1: unigram overlap
ROUGE-L: longest common subsequence
```

## Evaluation Without Ground Truth

When you don't have labeled data, use **LLM-as-judge**:

```
Prompt: "Given this context and question, rate the answer on:
1. Relevance (1-5): Does it answer the question?
2. Faithfulness (1-5): Is it supported by the context?
3. Completeness (1-5): Does it cover all aspects?"
```

## Common RAG Failure Modes

| Failure | Symptom | Fix |
|---------|---------|-----|
| Wrong chunks retrieved | Answer about wrong topic | Better embeddings, re-ranking |
| Relevant chunk not in top-k | Partial or missing answer | Increase k, hybrid search |
| LLM ignores context | Answer contradicts retrieved docs | Better prompt template |
| LLM hallucinates beyond context | Extra "facts" not in docs | Add "only use provided context" |
| Chunk too large | Diluted, vague answer | Smaller chunk size |
| Chunk too small | Missing context | Larger chunks or overlap |
