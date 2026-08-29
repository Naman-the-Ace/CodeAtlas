"""vis-network HTML graph visualiser."""
from __future__ import annotations
from pathlib import Path
from coderag.graph.code_graph import CodeGraph

HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
  <title>CodeAtlas ï¿½ Code Graph</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>body{{margin:0}} #graph{{width:100vw;height:100vh}}</style>
</head>
<body>
  <div id="graph"></div>
  <script>
    var nodes = new vis.DataSet({nodes});
    var edges = new vis.DataSet({edges});
    var container = document.getElementById('graph');
    var network = new vis.Network(container, {{nodes, edges}}, {{
      layout: {{hierarchical: false}},
      physics: {{stabilization: true}},
      edges: {{arrows: 'to'}}
    }});
  </script>
</body>
</html>"""


def render_html(graph: CodeGraph, output: Path):
    nodes = [{"id": n, "label": n.split("/")[-1], "title": n} for n in graph.nodes]
    edges = [{"from": s, "to": d, "label": t} for s, d, t in graph.edges]
    import json
    html = HTML_TEMPLATE.format(nodes=json.dumps(nodes), edges=json.dumps(edges))
    output.write_text(html)