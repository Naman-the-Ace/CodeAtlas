"""Tests for vector store and BM25 index."""
import numpy as np
import pytest
from coderag.index.vector_store import VectorStore
from coderag.index.bm25_index import BM25Index
from coderag.schema import Chunk


def _make_chunk(i):
    return Chunk(
        id=f"c{i}", repo="r", file_path=f"f{i}.py", language="python",
        symbol_name=f"fn{i}", symbol_type="function", start_line=1, end_line=5,
        code=f"def fn{i}(): return {i}", context_header=f"fn{i}",
        embed_text=f"fn{i} returns {i}",
    )


def test_vector_store_search(stub_embedder):
    vs = VectorStore()
    chunks = [_make_chunk(i) for i in range(5)]
    vecs = stub_embedder.embed_docs([c.embed_text for c in chunks])
    vs.add(chunks, vecs)
    q = stub_embedder.embed_query("fn0")
    results = vs.search(q, k=3)
    assert len(results) == 3
    assert all(isinstance(r[1], float) for r in results)


def test_bm25_search():
    bm25 = BM25Index()
    chunks = [_make_chunk(i) for i in range(5)]
    bm25.build(chunks)
    results = bm25.search("fn3 returns", k=3)
    assert len(results) > 0
    top_chunk = results[0][0]
    assert "fn3" in top_chunk.embed_text