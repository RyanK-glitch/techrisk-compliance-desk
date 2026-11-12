"""Cross-encoder re-ranking.

A bi-encoder (the embedding model) encodes query and chunk separately, which is fast
but coarse. A cross-encoder reads the query and the chunk together and scores how
well they match, which is more accurate but too slow to run over the whole corpus.
So we run it only on the ~20 candidates that hybrid search returns.
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from retrieval.chunks import Chunk, index_text


class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[tuple[Chunk, float]]:
        ranked = self.model.rank(query, [index_text(c) for c in chunks], top_k=top_k)
        return [(chunks[r["corpus_id"]], r["score"]) for r in ranked]
