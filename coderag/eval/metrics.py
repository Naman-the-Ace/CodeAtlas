"""Retrieval metrics: Recall@k, Precision@k, MRR, NDCG."""
import math


def recall_at_k(retrieved: list, relevant: set, k: int) -> float:
    top = set(str(r) for r in retrieved[:k])
    rel = set(str(r) for r in relevant)
    return len(top & rel) / len(rel) if rel else 0.0


def precision_at_k(retrieved: list, relevant: set, k: int) -> float:
    top = [str(r) for r in retrieved[:k]]
    rel = set(str(r) for r in relevant)
    return sum(c in rel for c in top) / len(top) if top else 0.0


def reciprocal_rank(retrieved: list, relevant: set) -> float:
    rel = set(str(r) for r in relevant)
    for i, c in enumerate(retrieved, 1):
        if str(c) in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list, relevant: set, k: int) -> float:
    rel = set(str(r) for r in relevant)
    dcg = sum(
        (str(c) in rel) / math.log2(i + 1)
        for i, c in enumerate(retrieved[:k], 1)
    )
    ideal = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg if idcg else 0.0