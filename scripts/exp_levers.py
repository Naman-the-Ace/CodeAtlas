#!/usr/bin/env python3
"""Ablation experiment: measure impact of each retrieval lever."""
import argparse, json, sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Retrieval lever ablation experiment")
    parser.add_argument("--golden", required=True, help="Path to golden_questions.jsonl")
    parser.add_argument("--index", default=".coderag_index", help="Index directory")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    from coderag.embed.embedder import Embedder
    from coderag.index.store import CodeIndex
    from coderag.retrieve.retriever import HybridRetriever
    from coderag.eval.run import run_eval

    idx = CodeIndex(embedder=Embedder())
    idx.load(Path(args.index))

    for alpha in [0.0, 0.3, 0.5, 0.7, 1.0]:
        ret = HybridRetriever(idx, alpha=alpha)
        result = run_eval(ret, Path(args.golden), k=args.k)
        print(f"alpha={alpha:.1f}  recall@{args.k}={result['recall@k']['mean']:.4f}  mrr={result['mrr']['mean']:.4f}  ndcg@{args.k}={result['ndcg@k']['mean']:.4f}")

if __name__ == "__main__":
    main()