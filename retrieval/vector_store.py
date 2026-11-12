"""Vector search: sentence-transformers embeddings stored in a persistent Chroma collection.

We compute embeddings ourselves (embedding_function=None) so the same model object
embeds both documents and queries, and Chroma only stores and searches vectors.
Chroma holds ids + vectors; the chunk text and metadata stay in data/chunks.jsonl.
"""

from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer

from retrieval.chunks import Chunk, index_text
from retrieval.config import Settings


class VectorIndex:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = SentenceTransformer(settings.embedding_model)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_path))

    def build(self, chunks: list[Chunk]) -> None:
        """(Re)create the collection from scratch."""
        name = self.settings.collection_name
        if name in [c.name for c in self.client.list_collections()]:
            self.client.delete_collection(name)
        collection = self.client.create_collection(
            name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": self.settings.embedding_model},
        )
        vectors = self.model.encode(
            [index_text(c) for c in chunks], batch_size=16, normalize_embeddings=True, show_progress_bar=True
        )
        collection.add(ids=[c["chunk_id"] for c in chunks], embeddings=vectors.tolist())

    def search(self, query: str, n: int) -> list[str]:
        try:
            collection = self.client.get_collection(self.settings.collection_name)
        except Exception:
            raise SystemExit("Vector index not found. Run: python -m retrieval.build_index") from None
        vector = self.model.encode_query(query, prompt=self.settings.query_prompt, normalize_embeddings=True)
        result = collection.query(query_embeddings=[vector.tolist()], n_results=n)
        return result["ids"][0]
