"""CodeAtlas CLI: index / query / chat / search / eval / graph-viz / update."""
from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("codeatlas")


def cmd_index(args):
    from coderag.ingest.discovery import discover_files
    from coderag.ingest.chunker import chunk_file
    from coderag.embed.embedder import Embedder
    from coderag.index.store import CodeIndex
    from coderag import config
    repo = Path(args.path).resolve()
    idx = CodeIndex(embedder=Embedder(model_name=config.EMBED_MODEL))
    all_chunks = []
    for fp, lang in discover_files(repo):
        chunks = chunk_file(fp, repo, lang, repo=str(repo))
        all_chunks.extend(chunks)
    idx.add_chunks(all_chunks)
    idx.build_bm25()
    idx_dir = Path(config.INDEX_DIR)
    idx.save(idx_dir)
    print(f"Indexed {len(all_chunks)} chunks from {repo} ? {idx_dir}")


def cmd_query(args):
    from coderag.embed.embedder import Embedder
    from coderag.index.store import CodeIndex
    from coderag.retrieve.retriever import HybridRetriever
    from coderag.generate.generator import Generator
    from coderag.llm.deps import build_llm
    from coderag import config
    idx = CodeIndex(embedder=Embedder())
    idx.load(Path(config.INDEX_DIR))
    ret = HybridRetriever(idx)
    llm = build_llm()
    gen = Generator(llm)
    chunks = [c for c, _ in ret.retrieve(args.query, k=args.k)]
    result = gen.generate(args.query, chunks)
    print(result["answer"])


def cmd_search(args):
    from coderag.embed.embedder import Embedder
    from coderag.index.store import CodeIndex
    from coderag.retrieve.retriever import HybridRetriever
    from coderag import config
    idx = CodeIndex(embedder=Embedder())
    idx.load(Path(config.INDEX_DIR))
    ret = HybridRetriever(idx)
    for chunk, score in ret.retrieve(args.query, k=args.k):
        print(f"[{score:.3f}] {chunk.file_path}:{chunk.start_line}-{chunk.end_line}")
        if args.verbose:
            print(chunk.code[:200])
            print()


def main():
    parser = argparse.ArgumentParser(prog="coderag", description="CodeAtlas: Graph-Enhanced Codebase RAG")
    sub = parser.add_subparsers(dest="cmd")
    # index
    p = sub.add_parser("index", help="Index a repository")
    p.add_argument("path", help="Path to the repository")
    # query
    p = sub.add_parser("query", help="Ask a question about the indexed codebase")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    # search
    p = sub.add_parser("search", help="Retrieve chunks without generation")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.cmd == "index":
        cmd_index(args)
    elif args.cmd == "query":
        cmd_query(args)
    elif args.cmd == "search":
        cmd_search(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()