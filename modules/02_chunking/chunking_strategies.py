#!/usr/bin/env python3
"""
Module 02: Chunking Strategies
================================
Documents are too large to use as-is for retrieval. We need to split them
into smaller, meaningful chunks. This module demonstrates different strategies.

Concepts covered:
- Fixed-size chunking (with and without overlap)
- Sentence-based chunking
- Recursive character splitting (LangChain-style)
- Markdown-aware splitting
- How chunk size affects retrieval quality
"""

import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_foundations"))
from document_loader import load_directory, clean_text


# ---------- Strategy 1: Fixed-Size Chunking ----------

def chunk_fixed_size(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into fixed-size character chunks with overlap.

    This is the simplest approach. Fast but may break mid-sentence.

    Args:
        text: Input text to chunk
        chunk_size: Maximum characters per chunk
        overlap: Number of overlapping characters between consecutive chunks
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


# ---------- Strategy 2: Sentence-Based Chunking ----------

def split_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_by_sentences(text: str, max_chunk_size: int = 500) -> list[str]:
    """Group sentences into chunks that don't exceed max_chunk_size characters.

    Respects sentence boundaries -- never splits mid-sentence.
    """
    sentences = split_sentences(text)
    chunks = []
    current_chunk = []
    current_size = 0

    for sentence in sentences:
        if current_size + len(sentence) > max_chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_size = 0
        current_chunk.append(sentence)
        current_size += len(sentence) + 1  # +1 for space

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ---------- Strategy 3: Recursive Character Splitting ----------

def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
    separators: list[str] = None,
) -> list[str]:
    """Split text recursively using a hierarchy of separators.

    Tries the most meaningful separator first (paragraph break), then
    falls back to less meaningful ones (sentence, word, character).
    This is the strategy LangChain uses by default.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Find the best separator that actually splits the text
    chosen_sep = ""
    for sep in separators:
        if sep in text:
            chosen_sep = sep
            break

    if not chosen_sep:
        # Last resort: hard split
        return chunk_fixed_size(text, chunk_size, overlap)

    splits = text.split(chosen_sep)
    chunks = []
    current_chunk = []
    current_size = 0

    for split in splits:
        piece = split + chosen_sep if chosen_sep else split
        if current_size + len(piece) > chunk_size and current_chunk:
            chunk_text = "".join(current_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # Keep overlap by retaining the last portion
            overlap_text = "".join(current_chunk)
            if len(overlap_text) > overlap:
                # Start new chunk with overlap from the end of previous
                current_chunk = [overlap_text[-overlap:]]
                current_size = overlap
            else:
                current_chunk = []
                current_size = 0

        current_chunk.append(piece)
        current_size += len(piece)

    if current_chunk:
        chunk_text = "".join(current_chunk).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


# ---------- Strategy 4: Markdown-Aware Splitting ----------

def chunk_by_markdown_sections(text: str) -> list[str]:
    """Split markdown by headers, keeping each section as a chunk.

    Preserves the header with its content for context.
    """
    # Split on markdown headers (## or ###)
    sections = re.split(r"(?=^#{1,3}\s)", text, flags=re.MULTILINE)
    return [s.strip() for s in sections if s.strip()]


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 02: Chunking Strategies")
    print("=" * 60)

    # Load a sample document
    data_dir = Path(__file__).resolve().parent.parent.parent / "data" / "sample_docs"
    docs = load_directory(str(data_dir))

    if not docs:
        print("ERROR: No documents found")
        exit(1)

    sample_text = clean_text(docs[0]["content"])
    print(f"\nSource document: {docs[0]['metadata']['filename']}")
    print(f"Total characters: {len(sample_text)}")

    strategies = [
        ("Fixed-Size (500 chars, 100 overlap)", chunk_fixed_size(sample_text, 500, 100)),
        ("Sentence-Based (500 chars max)", chunk_by_sentences(sample_text, 500)),
        ("Recursive (500 chars, 100 overlap)", chunk_recursive(sample_text, 500, 100)),
        ("Markdown Sections", chunk_by_markdown_sections(docs[0]["content"])),
    ]

    for name, chunks in strategies:
        print(f"\n{'=' * 60}")
        print(f"Strategy: {name}")
        print(f"Number of chunks: {len(chunks)}")
        sizes = [len(c) for c in chunks]
        print(f"Chunk sizes: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)//len(sizes)}")
        print(f"\nFirst chunk preview (200 chars):")
        print(f"  \"{chunks[0][:200]}...\"")

    print("\n" + "=" * 60)
    print("[CONCEPT] Chunking determines the granularity of retrieval.")
    print("  - Smaller chunks = more precise but may lose context")
    print("  - Larger chunks = more context but may dilute relevance")
    print("  - Overlap helps preserve information at boundaries")
    print("\nNext: Module 03 (Embeddings) -- converting chunks to vectors.")
