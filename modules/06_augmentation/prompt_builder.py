#!/usr/bin/env python3
"""
Module 06: Augmentation (Prompt Construction)
================================================
After retrieval, we need to combine the retrieved chunks with the user's query
into a well-structured prompt for the LLM. This is the "A" in RAG.

Concepts covered:
- Prompt template design
- Context formatting and ordering
- Token budget management
- Source attribution in prompts
- Different augmentation strategies
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_chunking"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05_retrieval"))
from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive
from retrieval_methods import HybridRetriever


# ---------- Prompt Templates ----------

BASIC_TEMPLATE = """Answer the question based on the provided context.

Context:
{context}

Question: {question}

Answer:"""


STRICT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the information provided in the context below. If the context does not contain enough information to answer, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""


CITED_TEMPLATE = """You are a helpful assistant that provides accurate answers with source citations. Use ONLY the information from the provided context. Cite sources using [Source N] notation.

Context:
{context}

Question: {question}

Provide a clear answer with citations to the relevant sources."""


def format_context_basic(chunks: list[str]) -> str:
    """Simple concatenation of chunks with separators."""
    return "\n---\n".join(chunks)


def format_context_numbered(chunks: list[str], sources: list[str]) -> str:
    """Number each chunk and include source attribution."""
    parts = []
    for i, (chunk, source) in enumerate(zip(chunks, sources), 1):
        parts.append(f"[Source {i}: {source}]\n{chunk}")
    return "\n\n---\n\n".join(parts)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (1 token ~ 4 characters for English text)."""
    return len(text) // 4


def build_prompt(
    query: str,
    chunks: list[str],
    sources: list[str] = None,
    template: str = "strict",
    max_context_tokens: int = 2000,
) -> str:
    """Build an augmented prompt from query and retrieved chunks.

    Args:
        query: The user's question
        chunks: Retrieved text chunks
        sources: Source filenames for each chunk (optional)
        template: Which template to use ("basic", "strict", "cited")
        max_context_tokens: Maximum tokens to allocate for context
    """
    # Select template
    templates = {
        "basic": BASIC_TEMPLATE,
        "strict": STRICT_TEMPLATE,
        "cited": CITED_TEMPLATE,
    }
    tmpl = templates.get(template, STRICT_TEMPLATE)

    # Budget: fit as many chunks as possible within token limit
    selected_chunks = []
    selected_sources = []
    total_tokens = 0

    for i, chunk in enumerate(chunks):
        chunk_tokens = estimate_tokens(chunk)
        if total_tokens + chunk_tokens > max_context_tokens:
            break
        selected_chunks.append(chunk)
        if sources:
            selected_sources.append(sources[i])
        total_tokens += chunk_tokens

    # Format context
    if template == "cited" and sources:
        context = format_context_numbered(selected_chunks, selected_sources)
    else:
        context = format_context_basic(selected_chunks)

    # Fill template
    prompt = tmpl.format(context=context, question=query)

    return prompt


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 06: Augmentation (Prompt Construction)")
    print("=" * 60)

    # Load, chunk, and index documents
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

    # Build retriever and search
    retriever = HybridRetriever(all_chunks)
    query = "What is the remote work policy and how many days can I work from home?"

    results = retriever.search(query, k=5)
    retrieved_chunks = [all_chunks[idx] for idx, _ in results]
    retrieved_sources = [chunk_sources[idx] for idx, _ in results]

    # Show different prompt templates
    for template_name in ["basic", "strict", "cited"]:
        print(f"\n{'=' * 60}")
        print(f"Template: {template_name.upper()}")
        print(f"{'=' * 60}")

        prompt = build_prompt(
            query=query,
            chunks=retrieved_chunks,
            sources=retrieved_sources,
            template=template_name,
            max_context_tokens=1500,
        )

        token_est = estimate_tokens(prompt)
        print(f"Estimated tokens: ~{token_est}")
        print(f"\n{prompt[:800]}...")
        if len(prompt) > 800:
            print(f"\n  ... ({len(prompt) - 800} more characters)")

    print("\n" + "=" * 60)
    print("[CONCEPT] Augmentation bridges retrieval and generation.")
    print("  - Template choice affects answer style and faithfulness")
    print("  - Token budgets prevent exceeding the LLM's context window")
    print("  - Source citations enable verifiable answers")
    print("\nNext: Module 07 (Generation) -- sending the prompt to an LLM.")
