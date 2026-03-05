#!/usr/bin/env python3
"""
Module 07: Generation (LLM Integration)
==========================================
The final step: send the augmented prompt to an LLM and get a grounded answer.
This module shows the generation step and how different configurations affect output.

Concepts covered:
- LLM API integration patterns
- Temperature and its effect on RAG answers
- Streaming responses
- Structured output from RAG

NOTE: This module demonstrates the integration pattern. To actually call an LLM,
you need an API key set as an environment variable. Without one, it shows the
prompt that WOULD be sent and a simulated response.
"""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_chunking"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05_retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "06_augmentation"))
from document_loader import load_directory, clean_text
from chunking_strategies import chunk_recursive
from retrieval_methods import HybridRetriever
from prompt_builder import build_prompt


def generate_with_anthropic(prompt: str, temperature: float = 0.0) -> str:
    """Generate a response using Claude API."""
    try:
        import anthropic
    except ImportError:
        return None

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    client = anthropic.Anthropic()
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def generate_with_openai(prompt: str, temperature: float = 0.0) -> str:
    """Generate a response using OpenAI API."""
    try:
        import openai
    except ImportError:
        return None

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None

    client = openai.OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=temperature,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def generate(prompt: str, temperature: float = 0.0) -> str:
    """Try available LLM providers, fall back to simulation."""
    # Try Anthropic first, then OpenAI
    for gen_fn, name in [
        (generate_with_anthropic, "Claude"),
        (generate_with_openai, "OpenAI"),
    ]:
        result = gen_fn(prompt, temperature)
        if result:
            print(f"  [Using {name} API]")
            return result

    # No API available -- simulate
    print("  [Simulated -- no API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY]")
    return (
        "Based on the provided context, TechNova supports a hybrid work model where "
        "employees may work remotely up to 3 days per week with manager approval. "
        "Full-time remote arrangements require VP-level approval and are evaluated "
        "quarterly. Remote workers must maintain core hours of 10am-3pm in their "
        "local timezone. [Source: company_handbook.md]"
    )


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 07: Generation (LLM Integration)")
    print("=" * 60)

    # Build the full pipeline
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

    retriever = HybridRetriever(all_chunks)

    queries = [
        "How many days per week can I work remotely?",
        "What authentication method does the NovaFlow API use?",
        "What should I do if I discover a security breach?",
    ]

    for query in queries:
        print(f"\n{'=' * 60}")
        print(f"USER QUERY: {query}")
        print(f"{'=' * 60}")

        # Step 1: Retrieve
        results = retriever.search(query, k=3)
        retrieved_chunks = [all_chunks[idx] for idx, _ in results]
        retrieved_sources = [chunk_sources[idx] for idx, _ in results]

        print(f"\n  Retrieved {len(results)} chunks:")
        for rank, (idx, score) in enumerate(results, 1):
            print(f"    {rank}. [{chunk_sources[idx]}] score={score:.4f}")

        # Step 2: Augment
        prompt = build_prompt(
            query=query,
            chunks=retrieved_chunks,
            sources=retrieved_sources,
            template="cited",
        )

        # Step 3: Generate
        print(f"\n  ANSWER:")
        answer = generate(prompt, temperature=0.0)
        print(f"  {answer}")

    print("\n" + "=" * 60)
    print("[CONCEPT] Generation is where RAG delivers value.")
    print("  - Low temperature (0-0.2) for factual RAG answers")
    print("  - The prompt template controls faithfulness to context")
    print("  - Without an API key, you can still test retrieval + augmentation")
    print("\nNext: Module 08 (Evaluation) -- measuring RAG quality.")
