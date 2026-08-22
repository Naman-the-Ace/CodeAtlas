"""Hybrid retriever: dense + BM25 fused by Reciprocal Rank Fusion."""
from __future__ import annotations
from coderag.schema import Chunk
from coderag.index.store import CodeIndex
import logging

logger = logging.getLogger(__name__)
RRF_K = 60  # standard RRF constant


def _rrf_score(rank: int) -> float:
    return 1.0 / (RRF_K + rank + 1)


def rrf_fuse(
    dense_results: list[tuple[Chunk, float]],
    bm25_results: list[tuple[Chunk, float]],
    alpha: float = 0.7,
) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion of dense and BM25 results."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for rank, (chunk, _) in enumerate(dense_results):
        scores[chunk.id] = scores.get(chunk.id, 0) + alpha * _rrf_score(rank)
        chunks[chunk.id] = chunk
    for rank, (chunk, _) in enumerate(bm25_results):
        scores[chunk.id] = scores.get(chunk.id, 0) + (1 - alpha) * _rrf_score(rank)
        chunks[chunk.id] = chunk
    ranked = sorted(scores.keys(), key=lambda i: -scores[i])
    return [(chunks[i], scores[i]) for i in ranked]


class HybridRetriever:
    def __init__(self, index: CodeIndex, alpha: float = 0.7):
        self.index = index
        self.alpha = alpha

    def retrieve(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        q_vec = self.index.embedder.embed_query(query)
        dense = self.index.vector_store.search(q_vec, k=k * 2)
        bm25 = self.index.bm25.search(query, k=k * 2)
        fused = rrf_fuse(dense, bm25, alpha=self.alpha)
        return fused[:k]