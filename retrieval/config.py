"""Retrieval settings, read from environment variables with sensible defaults.

    RETRIEVAL_MODE    vector | hybrid | hybrid_rerank   (default: hybrid_rerank)
    EMBEDDING_MODEL   sentence-transformers model id     (default: BAAI/bge-large-en-v1.5)
    RERANKER_MODEL    cross-encoder model id             (default: cross-encoder/ms-marco-MiniLM-L6-v2)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

MODES = ("vector", "hybrid", "hybrid_rerank")

# From the BAAI/bge model card: queries (not documents) get this instruction prefix.
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    mode: str = field(default_factory=lambda: _env("RETRIEVAL_MODE", "hybrid_rerank"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    chunks_path: Path = field(default_factory=lambda: Path(_env("CHUNKS_PATH", "data/chunks.jsonl")))
    chroma_path: Path = field(default_factory=lambda: Path(_env("CHROMA_PATH", "data/chroma")))

    top_k: int = 5            # results returned to the caller
    candidates: int = 20      # results each retriever contributes before fusion / re-ranking
    rrf_k: int = 60           # RRF constant; 60 is the value from the original RRF paper

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {MODES}, got {self.mode!r}")

    @property
    def query_prompt(self) -> str:
        return BGE_QUERY_PROMPT if "bge" in self.embedding_model.lower() else ""

    @property
    def collection_name(self) -> str:
        # One collection per embedding model, so vectors from different models never mix.
        slug = self.embedding_model.split("/")[-1].replace("_", "-").lower()
        return f"mas-chunks-{slug}"
