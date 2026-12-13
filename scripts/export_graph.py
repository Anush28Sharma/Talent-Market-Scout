"""Write the graph as Mermaid to docs/graph.mmd (no network, no PNG rendering).

Run: python scripts/export_graph.py. A test fails if the committed file is out of date.
"""
from pathlib import Path

from scout.graph import build_graph

OUT = Path(__file__).resolve().parents[1] / "docs" / "graph.mmd"


def mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(mermaid(), encoding="utf-8")
    print(f"wrote {OUT}")
