"""Code dependency graph: imports / calls / containment with Personalized PageRank."""
from __future__ import annotations
import re
import logging
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger(__name__)


class CodeGraph:
    def __init__(self):
        self.nodes: set[str] = set()     # file paths
        self.edges: list[tuple[str, str, str]] = []  # (src, dst, edge_type)

    def add_file(self, file_path: str):
        self.nodes.add(file_path)

    def add_edge(self, src: str, dst: str, edge_type: str = "import"):
        self.nodes.add(src)
        self.nodes.add(dst)
        self.edges.append((src, dst, edge_type))

    def build_from_chunks(self, chunks, repo_root: str = ""):
        """Build graph by analysing import statements in chunk code."""
        file_set = {c.file_path for c in chunks}
        for chunk in chunks:
            if chunk.symbol_type != "module":
                continue
            imports = _extract_imports(chunk.code, chunk.language)
            for imp in imports:
                resolved = _resolve_import(imp, chunk.file_path, file_set)
                if resolved:
                    self.add_edge(chunk.file_path, resolved, "import")
        for fp in file_set:
            self.add_file(fp)

    def personalized_pagerank(self, seeds: list[str], alpha: float = 0.85, iters: int = 20) -> dict[str, float]:
        """PPR from seed nodes ï¿½ surfaces structurally connected context."""
        if not self.nodes:
            return {}
        adj: dict[str, list[str]] = defaultdict(list)
        for src, dst, _ in self.edges:
            adj[src].append(dst)
        nodes = list(self.nodes)
        n = len(nodes)
        idx = {v: i for i, v in enumerate(nodes)}
        seed_set = set(seeds)
        personalize = {v: (1.0 / len(seed_set) if v in seed_set else 0.0) for v in nodes}
        pr = {v: 1.0 / n for v in nodes}
        for _ in range(iters):
            new_pr: dict[str, float] = {}
            for v in nodes:
                incoming = sum(pr[u] / max(len(adj[u]), 1) for u in nodes if v in adj[u])
                new_pr[v] = (1 - alpha) * personalize[v] + alpha * incoming
            pr = new_pr
        return pr


def _extract_imports(code: str, language: str) -> list[str]:
    imports = []
    if language == "python":
        for m in re.finditer(r"(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", code):
            imports.append(m.group(1) or m.group(2))
    elif language in ("javascript", "typescript"):
        for m in re.finditer(r"(?:import|require)\s*[\({'\"]([./][^'\")\s]+)", code):
            imports.append(m.group(1))
    return imports


def _resolve_import(imp: str, current_file: str, file_set: set[str]) -> str | None:
    # Python: convert module path to file path
    candidate = imp.replace(".", "/") + ".py"
    if candidate in file_set:
        return candidate
    return None