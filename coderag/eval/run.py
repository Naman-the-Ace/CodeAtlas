"""Evaluation runner: loops the golden set, computes retrieval + generation metrics."""
from __future__ import annotations
import json
import statistics
from pathlib import Path
from coderag.eval.metrics import recall_at_k, reciprocal_rank, ndcg_at_k
from coderag.eval.bootstrap import bootstrap_ci


def run_eval(retriever, golden_path: Path, k: int = 10) -> dict:
    questions = [json.loads(l) for l in open(golden_path)]
    recalls, mrrs, ndcgs = [], [], []
    for q in questions:
        results = retriever.retrieve(q["question"], k=k)
        retrieved = [r.file_path for r, _ in results]
        relevant = set(q.get("relevant_files", []))
        recalls.append(recall_at_k(retrieved, relevant, k))
        mrrs.append(reciprocal_rank(retrieved, relevant))
        ndcgs.append(ndcg_at_k(retrieved, relevant, k))
    r_mean = statistics.mean(recalls) if recalls else 0.0
    m_mean = statistics.mean(mrrs) if mrrs else 0.0
    n_mean = statistics.mean(ndcgs) if ndcgs else 0.0
    return {
        "recall@k": {"mean": round(r_mean, 4), "ci": bootstrap_ci(recalls)},
        "mrr":      {"mean": round(m_mean, 4), "ci": bootstrap_ci(mrrs)},
        "ndcg@k":   {"mean": round(n_mean, 4), "ci": bootstrap_ci(ndcgs)},
        "n": len(questions),
    }