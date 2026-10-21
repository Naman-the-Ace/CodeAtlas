"""Tests for the exact vector store."""
import tempfile
import numpy as np
from pathlib import Path
from coderag.index.vector_store import VectorStore
from coderag.schema import Chunk


def _chunk(i):
    return Chunk(id=f"c{i}", repo="r", file_path=f"f{i}.py", language="python",
                 symbol_name=None, symbol_type="function", start_line=1, end_line=1,
                 code="", context_header="", embed_text="")


def test_save_load_roundtrip():
    vs = VectorStore()
    chunks = [_chunk(i) for i in range(3)]
    rng = np.random.default_rng(0)
    vecs = rng.random((3, 16)).astype(np.float32)
    vs.add(chunks, vecs)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "vs.pkl"
        vs.save(p)
        vs2 = VectorStore()
        vs2.load(p)
        assert len(vs2) == 3