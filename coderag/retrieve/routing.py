"""Query routing: detect query type and route to appropriate retrieval mode."""
from __future__ import annotations
import re

IDENTIFIER_RE = re.compile(r"\b[A-Z][a-z0-9]+[A-Z][a-zA-Z0-9_]*\b|\b[a-z]+_[a-z0-9_]+\b|\x60[^\x60]+\x60")


def classify_query(query: str) -> str:
    """Classify a query as 'lookup', 'semantic', or 'hybrid'."""
    if IDENTIFIER_RE.search(query):
        return "lookup"   # Has specific identifiers ? BM25 more important
    words = len(query.split())
    if words < 4:
        return "lookup"
    return "hybrid"


def repair_query(query: str) -> str:
    """Light query repair: strip leading/trailing noise."""
    q = query.strip().rstrip("?").strip()
    return q if q else query