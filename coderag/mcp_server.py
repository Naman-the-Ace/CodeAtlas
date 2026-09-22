"""MCP server exposing search_code and answer_question tools."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _load_index():
    from coderag.embed.embedder import Embedder
    from coderag.index.store import CodeIndex
    idx = CodeIndex(embedder=Embedder())
    idx_dir = Path(os.environ.get("CODERAG_INDEX_DIR", ".coderag_index"))
    if idx_dir.exists():
        idx.load(idx_dir)
    return idx


def search_code(query: str, k: int = 10) -> list[dict]:
    from coderag.retrieve.retriever import HybridRetriever
    idx = _load_index()
    ret = HybridRetriever(idx)
    results = ret.retrieve(query, k=k)
    return [
        {"file": c.file_path, "lines": f"{c.start_line}-{c.end_line}", "code": c.code, "score": s}
        for c, s in results
    ]


def answer_question(query: str) -> dict:
    from coderag.retrieve.retriever import HybridRetriever
    from coderag.generate.generator import Generator
    from coderag.llm.deps import build_llm
    idx = _load_index()
    ret = HybridRetriever(idx)
    llm = build_llm()
    gen = Generator(llm)
    chunks = [c for c, _ in ret.retrieve(query, k=10)]
    return gen.generate(query, chunks)


def main():
    try:
        import mcp
    except ImportError:
        raise SystemExit("Install mcp: pip install 'coderag[mcp]'")
    logger.info("CodeAtlas MCP server starting...")


if __name__ == "__main__":
    main()