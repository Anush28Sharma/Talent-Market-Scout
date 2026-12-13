"""Export the compiled graph as Mermaid text (docs/graph.mmd) and a PNG (docs/graph.png).

The PNG is rendered locally with pyppeteer if it is installed; otherwise it falls back to the public
mermaid.ink service, which receives only the graph structure (node names and edges), nothing else.
Run: python scripts/export_graph.py. A test fails if docs/graph.mmd is out of date.
"""
import sys
from pathlib import Path

from scout.graph import build_graph

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUT = DOCS / "graph.mmd"
PNG = DOCS / "graph.png"


def mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()


def render_png() -> str:
    """Write docs/graph.png. Returns how it was drawn: 'local' or 'mermaid.ink'."""
    from langchain_core.runnables.graph import MermaidDrawMethod
    graph = build_graph().get_graph()
    try:
        data, how = graph.draw_mermaid_png(draw_method=MermaidDrawMethod.PYPPETEER), "local (pyppeteer)"
    except Exception as local_error:  # noqa: BLE001 - pyppeteer missing or no browser: use the remote renderer
        print(f"local rendering failed ({type(local_error).__name__}); falling back to mermaid.ink", file=sys.stderr)
        data, how = graph.draw_mermaid_png(draw_method=MermaidDrawMethod.API), "mermaid.ink"
    PNG.write_bytes(data)
    return how


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    OUT.write_text(mermaid(), encoding="utf-8")
    print(f"wrote {OUT}")
    if "--no-png" not in sys.argv:
        print(f"wrote {PNG} via {render_png()}")
