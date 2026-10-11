"""Tests for the code dependency graph."""
from coderag.graph.code_graph import CodeGraph, _extract_imports


def test_add_nodes_edges():
    g = CodeGraph()
    g.add_edge("a.py", "b.py", "import")
    assert "a.py" in g.nodes
    assert "b.py" in g.nodes
    assert len(g.edges) == 1


def test_ppr_returns_scores():
    g = CodeGraph()
    g.add_edge("a.py", "b.py")
    g.add_edge("b.py", "c.py")
    scores = g.personalized_pagerank(["a.py"])
    assert "a.py" in scores
    assert all(isinstance(v, float) for v in scores.values())


def test_extract_python_imports():
    code = "import os\nfrom pathlib import Path\nimport numpy as np"
    imports = _extract_imports(code, "python")
    assert "os" in imports
    assert "pathlib" in imports