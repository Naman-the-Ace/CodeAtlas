"""Unified CodeIndex: vector store + BM25 combined."""
from __future__ import annotations
from pathlib import Path
from coderag.schema import Chunk
from coderag.embed.embedder import Embedder
from coderag.index.vector_store import VectorStore
from coderag.index.bm25_index import BM25Index
import logging

logger = logging.getLogger(__name__)


class CodeIndex:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder()
        self.vector_store = VectorStore()
        self.bm25 = BM25Index()
        self._chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 256):
        if not chunks:
            return
        texts = [c.embed_text for c in chunks]
        vecs = []
        for i in range(0, len(texts), batch_size):
            vecs_batch = self.embedder.embed_docs(texts[i:i+batch_size])
            vecs.extend(vecs_batch)
        import numpy as np
        self.vector_store.add(chunks, np.array(vecs))
        self._chunks.extend(chunks)
        logger.info("Indexed %d chunks (total: %d)", len(chunks), len(self._chunks))

    def build_bm25(self):
        self.bm25.build(self._chunks)

    def save(self, dir_path: Path):
        dir_path.mkdir(parents=True, exist_ok=True)
        self.vector_store.save(dir_path / "vectors.pkl")
        self.bm25.save(dir_path / "bm25.pkl")

    def load(self, dir_path: Path):
        self.vector_store.load(dir_path / "vectors.pkl")
        self.bm25.load(dir_path / "bm25.pkl")
        self._chunks = self.vector_store._chunks