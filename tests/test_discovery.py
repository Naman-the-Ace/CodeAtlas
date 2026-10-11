"""Tests for file discovery."""
import tempfile
from pathlib import Path
from coderag.ingest.discovery import discover_files


def test_discovers_python_files():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "main.py").write_text("print('hello')")
        (root / "util.py").write_text("def f(): pass")
        (root / "README.md").write_text("# docs")
        files = list(discover_files(root))
        paths = [str(f.name) for f, _ in files]
        assert "main.py" in paths
        assert "util.py" in paths


def test_respects_gitignore():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / ".gitignore").write_text("ignored.py\n")
        (root / "ignored.py").write_text("pass")
        (root / "kept.py").write_text("pass")
        files = [f for f, _ in discover_files(root)]
        names = [f.name for f in files]
        assert "kept.py" in names
        assert "ignored.py" not in names