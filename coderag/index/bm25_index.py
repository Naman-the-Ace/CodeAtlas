"""BM25 lexical index backed by rank-bm25."""
from __future__ import annotations
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from coderag.schema import Chunk
from coderag.tokenization import tokenize_code


class BM25Index:
    def __init__(self):
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]):
        self._chunks = chunks
        corpus = [tokenize_code(c.embed_text) for c in chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []
        qtoks = tokenize_code(query)
        scores = self._bm25.get_scores(qtoks)
        top_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self._chunks[i], float(scores[i])) for i in top_idx]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"bm25": self._bm25, "chunks": self._chunks}, f)

    def load(self, path: Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._bm25 = data["bm25"]
        self._chunks = data["chunks"]