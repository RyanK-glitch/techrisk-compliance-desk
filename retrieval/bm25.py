"""Keyword search with BM25 (rank_bm25). Built in memory at start-up; 555 chunks take well under a second."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from retrieval.chunks import Chunk, index_text

# Keeps identifiers whole: "fsm-n05", "4.2.1", "multi-factor".
TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "as", "at",
    "is", "are", "be", "it", "its", "this", "that", "which", "what", "how", "do", "does",
    "should", "from", "any", "such", "there", "if", "not", "can",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.ids = [c["chunk_id"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(index_text(c)) for c in chunks])

    def search(self, query: str, n: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.ids[i] for i in ranked[:n] if scores[i] > 0]  # no keyword overlap = no match
