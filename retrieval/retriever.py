"""The three retrieval setups behind one search() call.

    vector         embedding search only
    hybrid         embedding search + BM25, merged with reciprocal rank fusion
    hybrid_rerank  hybrid, then a cross-encoder re-orders the fused candidates

Models are loaded only when a mode needs them.
"""

from __future__ import annotations

from dataclasses import dataclass

from retrieval.bm25 import BM25Index
from retrieval.chunks import Chunk, load_chunks
from retrieval.config import MODES, Settings
from retrieval.fusion import reciprocal_rank_fusion


@dataclass
class Result:
    chunk: Chunk
    score: float  # meaning depends on the mode: rank position, RRF score or cross-encoder score


class Retriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.chunks = {c["chunk_id"]: c for c in load_chunks(self.settings.chunks_path)}
        self._vector = self._bm25 = self._reranker = None

    # Lazily created components -------------------------------------------------
    @property
    def vector(self):
        if self._vector is None:
            from retrieval.vector_store import VectorIndex
            self._vector = VectorIndex(self.settings)
        return self._vector

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(list(self.chunks.values()))
        return self._bm25

    @property
    def reranker(self):
        if self._reranker is None:
            from retrieval.reranker import Reranker
            self._reranker = Reranker(self.settings.reranker_model)
        return self._reranker

    # Search ----------------------------------------------------------------------
    def search(self, query: str, mode: str | None = None, top_k: int | None = None) -> list[Result]:
        mode = mode or self.settings.mode
        top_k = top_k or self.settings.top_k
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        n = self.settings.candidates

        if mode == "vector":
            ids = self.vector.search(query, top_k)
            return [Result(self.chunks[i], 1.0 / rank) for rank, i in enumerate(ids, start=1)]

        fused = reciprocal_rank_fusion(
            [self.vector.search(query, n), self.bm25.search(query, n)], k=self.settings.rrf_k
        )
        if mode == "hybrid":
            return [Result(self.chunks[i], score) for i, score in fused[:top_k]]

        candidates = [self.chunks[i] for i, _ in fused[:n]]
        return [Result(c, s) for c, s in self.reranker.rerank(query, candidates, top_k)]
