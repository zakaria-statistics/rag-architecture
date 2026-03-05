#!/usr/bin/env python3
"""
Module 01: Document Loading Foundations
=======================================
The first step in any RAG pipeline is loading your raw documents.
This module demonstrates loading from different sources and basic text preprocessing.

Concepts covered:
- Reading documents from files (Markdown, plain text)
- Extracting metadata (filename, section headers, doc type)
- Basic text cleaning and normalization
"""

import os
import re
from pathlib import Path


def load_markdown_file(file_path: str) -> dict:
    """Load a single markdown file and extract metadata.

    Returns a dict with:
      - content: the raw text
      - metadata: filename, path, word count, sections found
    """
    path = Path(file_path)
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Extract section headers
    headers = re.findall(r"^#{1,3}\s+(.+)$", content, re.MULTILINE)

    return {
        "content": content,
        "metadata": {
            "source": str(path),
            "filename": path.name,
            "word_count": len(content.split()),
            "char_count": len(content),
            "sections": headers,
        },
    }


def load_directory(dir_path: str, extensions: list[str] = None) -> list[dict]:
    """Load all documents from a directory.

    Args:
        dir_path: Path to directory containing documents
        extensions: File extensions to include (default: [".md", ".txt"])

    Returns:
        List of document dicts with content and metadata
    """
    if extensions is None:
        extensions = [".md", ".txt"]

    documents = []
    dir_path = Path(dir_path)

    for ext in extensions:
        for file_path in sorted(dir_path.rglob(f"*{ext}")):
            doc = load_markdown_file(str(file_path))
            documents.append(doc)

    return documents


def clean_text(text: str) -> str:
    """Basic text cleaning for downstream processing.

    - Removes markdown formatting (headers, bold, links)
    - Normalizes whitespace
    - Strips code blocks (keeps the code content)
    """
    # Remove markdown headers syntax (keep the text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic markers
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
    # Remove markdown links, keep text
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    # Remove code block markers (keep content)
    text = re.sub(r"```\w*\n?", "", text)
    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


# --- Demo ---
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 01: Document Loading Foundations")
    print("=" * 60)

    # Locate sample docs
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parent.parent / "data" / "sample_docs"

    if not data_dir.exists():
        print(f"ERROR: Sample docs not found at {data_dir}")
        exit(1)

    # Load all documents
    docs = load_directory(str(data_dir))
    print(f"\nLoaded {len(docs)} documents:\n")

    for i, doc in enumerate(docs, 1):
        meta = doc["metadata"]
        print(f"  {i}. {meta['filename']}")
        print(f"     Words: {meta['word_count']}, Characters: {meta['char_count']}")
        print(f"     Sections: {meta['sections'][:5]}")
        print()

    # Show cleaning example
    print("-" * 60)
    print("Text Cleaning Example:")
    print("-" * 60)
    sample = docs[0]["content"][:300]
    print(f"\nBEFORE:\n{sample}\n")
    print(f"AFTER:\n{clean_text(sample)}")

    print("\n[CONCEPT] Document loading is step 1 of the indexing pipeline.")
    print("Next: Module 02 (Chunking) -- splitting these docs into passages.")
