"""Tests for the AST-boundary chunker."""
import pytest
from pathlib import Path
import tempfile, textwrap
from coderag.ingest.chunker import _window_chunks, chunk_file


def test_window_chunks_basic():
    code = "\n".join(f"line {i}" for i in range(100))
    chunks = _window_chunks(code, "test.py", "text", "repo")
    assert len(chunks) > 1
    assert all(c.file_path == "test.py" for c in chunks)


def test_window_chunks_overlap():
    code = "\n".join(f"line {i}" for i in range(10))
    chunks = _window_chunks(code, "test.py", "text", "repo", window=5, overlap=2)
    assert chunks[0].start_line == 1
    assert chunks[1].start_line == 4  # window=5, overlap=2 ? step=3


def test_chunk_file_missing():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        result = chunk_file(root / "nonexistent.py", root, "python")
        assert result == []


def test_chunk_embed_text_has_header():
    code = "\n".join(f"line {i}" for i in range(5))
    chunks = _window_chunks(code, "pkg/mod.py", "text", "repo")
    for c in chunks:
        assert c.context_header in c.embed_text
        assert c.code in c.embed_text