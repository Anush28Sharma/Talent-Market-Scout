"""Graph wiring: clarify loop -> plan -> (review) -> search loop -> collect/broaden -> stats -> outlook -> stub brief."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout import schemas
from scout.nodes.analyse import compute_stats, decide_outlook
from scout.nodes.brief import write_brief
from scout.nodes.clarify import apply_answers, ask_user, assess_clarity
from scout.nodes.intake import intake
from scout.nodes.memory import load_prefs
from scout.nodes.plan import plan_search, review_plan
from scout.nodes.search import broaden, collect, count_tool_calls, search_agent, tools
from scout.routers import (
    route_after_agent, route_after_clarity, route_after_collect, route_after_plan, route_after_tools,
)
from scout.state import AgentState


def default_checkpointer() -> InMemorySaver:
    """InMemorySaver that explicitly allows our Pydantic models in checkpoints."""
    models = [(schemas.__name__, name) for name, obj in vars(schemas).items()
              if isinstance(obj, type) and issubclass(obj, schemas.BaseModel) and obj is not schemas.BaseModel]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=models))


def build_graph(checkpointer=None, store=None):
    g = StateGraph(AgentState)
    for name, fn in [
        ("load_prefs", load_prefs), ("intake", intake), ("assess_clarity", assess_clarity),
        ("ask_user", ask_user), ("apply_answers", apply_answers),
        ("plan_search", plan_search), ("review_plan", review_plan),
        ("search_agent", search_agent), ("tools", tools), ("count_tool_calls", count_tool_calls),
        ("collect", collect), ("broaden", broaden),
        ("compute_stats", compute_stats), ("decide_outlook", decide_outlook),
        ("write_brief", write_brief),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "load_prefs")
    g.add_edge("load_prefs", "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", route_after_clarity, ["ask_user", "plan_search"])
    g.add_edge("ask_user", "apply_answers")
    g.add_edge("apply_answers", "assess_clarity")

    g.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "search_agent"])
    g.add_edge("review_plan", "search_agent")

    g.add_conditional_edges("search_agent", route_after_agent, ["tools", "collect"])
    g.add_edge("tools", "count_tool_calls")
    g.add_conditional_edges("count_tool_calls", route_after_tools, ["search_agent", "collect"])

    g.add_conditional_edges("collect", route_after_collect, ["broaden", "compute_stats"])
    g.add_edge("broaden", "search_agent")

    g.add_edge("compute_stats", "decide_outlook")
    g.add_edge("decide_outlook", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or default_checkpointer(), store=store)
