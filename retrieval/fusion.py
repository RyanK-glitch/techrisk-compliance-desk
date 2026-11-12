"""Reciprocal rank fusion (RRF).

Combines several ranked lists into one using only positions, not scores:

    score(doc) = sum over lists of  1 / (k + rank of doc in that list)      (rank starts at 1)

Why ranks and not scores: BM25 scores (unbounded) and cosine similarities (-1..1)
are on different scales, so adding them directly is meaningless. Ranks are
comparable. A document missing from a list simply gets nothing from that list.
"""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    # Highest score first; ties broken by id so results are deterministic.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
