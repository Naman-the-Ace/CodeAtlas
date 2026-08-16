"""Exact brute-force vector store (cosine similarity via matmul on normalised vectors)."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
from coderag.schema import Chunk


class VectorStore:
    def __init__(self):
        self._vectors: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray):
        if self._vectors is None:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])
        self._chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[Chunk, float]]:
        if self._vectors is None or len(self._chunks) == 0:
            return []
        scores = self._vectors @ query_vec
        top_idx = np.argsort(-scores)[:k]
        return [(self._chunks[i], float(scores[i])) for i in top_idx]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"vectors": self._vectors, "chunks": self._chunks}, f)

    def load(self, path: Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._vectors = data["vectors"]
        self._chunks = data["chunks"]

    def __len__(self):
        return len(self._chunks)