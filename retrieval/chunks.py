"""Load the chunk file from Stage 1 and format chunks for indexing and display."""

from __future__ import annotations

import json
from pathlib import Path

Chunk = dict  # one row of data/chunks.jsonl


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m ingest.build_chunks")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def source_label(chunk: Chunk) -> str:
    """Short citation, e.g. 'FSM-N05, para 7' or 'TRM Guidelines, para 8.2.2'."""
    if chunk["doc_type"] == "faq":
        name = chunk["title"].replace("Frequently Asked Questions: ", "FAQ on ")
        return f"{name}, {chunk['paragraph']}"
    name = chunk["notice_number"] or chunk["title"]
    if chunk["paragraph"] is None:
        return f"{name}, {chunk['section'] or 'opening text'}"
    return f"{name}, para {chunk['paragraph']}"


def index_text(chunk: Chunk) -> str:
    """Text that gets embedded and keyword-indexed.

    The 24 sector notices are nearly identical, so the clause text alone cannot tell
    a bank's notice from an insurer's. Prefixing the notice number, title and
    "Notice to ..." line lets a query that names an institution type find its notice.
    """
    header = [chunk["notice_number"], chunk["title"], chunk["applies_to"], chunk["section"]]
    return " | ".join(h for h in header if h) + "\n" + chunk["text"]
