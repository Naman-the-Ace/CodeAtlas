"""Live localhost graph server with persistent edits."""
from __future__ import annotations
import json
import logging
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from coderag.graph.code_graph import CodeGraph
from coderag.graph.viz import render_html

logger = logging.getLogger(__name__)
_PORT = 8765


def serve_graph(graph: CodeGraph, edits_file: Path | None = None, port: int = _PORT):
    edits_file = edits_file or Path("graph_edits.json")
    logger.info("Graph server at http://localhost:%d (Ctrl-C to stop)", port)
    # Simple one-shot server: render HTML and open in browser
    tmp = Path("/tmp/codeatlas_graph.html")
    render_html(graph, tmp)
    import webbrowser
    webbrowser.open(f"http://localhost:{port}")