"""Shared test fixtures for CodeAtlas."""
import pytest
import numpy as np
from coderag.schema import Chunk
from coderag.embed.embedder import Embedder


class StubEmbedder(Embedder):
    """Deterministic stub embedder ï¿½ no torch/model required."""
    def __init__(self):
        super().__init__(model_name="stub")

    def embed_docs(self, texts):
        rng = np.random.default_rng(42)
        vecs = rng.random((len(texts), 32)).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-8)

    def embed_query(self, text):
        rng = np.random.default_rng(hash(text) % 2**32)
        v = rng.random(32).astype(np.float32)
        return v / max(np.linalg.norm(v), 1e-8)

    def _load(self): pass


@pytest.fixture
def stub_embedder():
    return StubEmbedder()


@pytest.fixture
def sample_chunk():
    return Chunk(
        id="abc123", repo="test", file_path="src/foo.py", language="python",
        symbol_name="foo", symbol_type="function", start_line=1, end_line=10,
        code="def foo():\n    return 42", context_header="File: src/foo.py | Function: foo",
        embed_text="File: src/foo.py | Function: foo\n\ndef foo():\n    return 42",
    )