"""Embed every chunk and store the vectors in Chroma.

Usage:
    python -m retrieval.build_index
"""

from __future__ import annotations

import time

from retrieval.chunks import load_chunks
from retrieval.config import Settings
from retrieval.vector_store import VectorIndex


def main() -> None:
    settings = Settings()
    chunks = load_chunks(settings.chunks_path)
    print(f"Embedding {len(chunks)} chunks with {settings.embedding_model} ...")
    start = time.perf_counter()
    VectorIndex(settings).build(chunks)
    print(f"Saved collection '{settings.collection_name}' to {settings.chroma_path} "
          f"in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
