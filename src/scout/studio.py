"""Entry point for `langgraph dev` (LangGraph Studio): the same graph, without our own checkpointer or store,
because the Studio server provides persistence itself. See langgraph.json."""
from scout.graph import build_graph

graph = build_graph(for_studio=True)
