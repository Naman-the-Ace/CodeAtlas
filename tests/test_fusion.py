"""Tests for Reciprocal Rank Fusion."""
from coderag.retrieve.retriever import rrf_fuse
from coderag.schema import Chunk


def _c(cid):
    return Chunk(id=cid, repo="r", file_path=f"{cid}.py", language="python",
                 symbol_name=None, symbol_type="function", start_line=1, end_line=1,
                 code="", context_header="", embed_text="")


def test_rrf_combines_results():
    dense = [(_c("a"), 0.9), (_c("b"), 0.7), (_c("c"), 0.5)]
    bm25  = [(_c("c"), 10.0), (_c("a"), 8.0), (_c("d"), 6.0)]
    fused = rrf_fuse(dense, bm25)
    ids = [c.id for c, _ in fused]
    assert "a" in ids and "c" in ids
    # a appears in both ï¿½ should rank high
    assert ids.index("a") < ids.index("d")


def test_rrf_no_overlap():
    dense = [(_c("a"), 1.0)]
    bm25  = [(_c("b"), 1.0)]
    fused = rrf_fuse(dense, bm25)
    assert len(fused) == 2