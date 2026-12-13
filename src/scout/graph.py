"""Graph wiring: clarify -> plan -> (review) -> search loop -> extract (Send) -> stats -> outlook -> brief -> render -> prefs."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout import schemas
from scout.nodes.analyse import compute_stats, decide_outlook
from scout.nodes.brief import render_brief, validate_brief, write_brief
from scout.nodes.extract import extract_batch, merge_skills
from scout.nodes.clarify import apply_answers, ask_user, assess_clarity
from scout.nodes.intake import intake
from scout.nodes.memory import load_prefs, save_prefs
from scout.nodes.plan import plan_search, review_plan
from scout.nodes.unsupported import market_not_covered
from scout.nodes.search import broaden, collect, count_tool_calls, search_agent, tools
from scout.routers import (
    route_after_agent, route_after_clarity, route_after_collect, route_after_plan, route_after_tools,
    route_after_validate,
)
from scout.state import AgentState


def default_checkpointer() -> InMemorySaver:
    """InMemorySaver that explicitly allows our Pydantic models in checkpoints."""
    models = [(schemas.__name__, name) for name, obj in vars(schemas).items()
              if isinstance(obj, type) and issubclass(obj, schemas.BaseModel) and obj is not schemas.BaseModel]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=models))


def build_graph(checkpointer=None, store=None, *, for_studio: bool = False):
    g = StateGraph(AgentState)
    for name, fn in [
        ("load_prefs", load_prefs), ("intake", intake), ("assess_clarity", assess_clarity),
        ("ask_user", ask_user), ("apply_answers", apply_answers),
        ("plan_search", plan_search), ("review_plan", review_plan),
        ("search_agent", search_agent), ("tools", tools), ("count_tool_calls", count_tool_calls),
        ("collect", collect), ("broaden", broaden), ("extract_batch", extract_batch), ("merge_skills", merge_skills),
        ("compute_stats", compute_stats), ("decide_outlook", decide_outlook),
        ("write_brief", write_brief), ("validate_brief", validate_brief), ("render", render_brief),
        ("save_prefs", save_prefs), ("market_not_covered", market_not_covered),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "load_prefs")
    g.add_edge("load_prefs", "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", route_after_clarity, ["ask_user", "plan_search", "market_not_covered"])
    g.add_edge("market_not_covered", "render")
    g.add_edge("ask_user", "apply_answers")
    g.add_edge("apply_answers", "assess_clarity")

    g.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "search_agent"])
    g.add_edge("review_plan", "search_agent")

    g.add_conditional_edges("search_agent", route_after_agent, ["tools", "collect"])
    g.add_edge("tools", "count_tool_calls")
    g.add_conditional_edges("count_tool_calls", route_after_tools, ["search_agent", "collect"])

    g.add_conditional_edges("collect", route_after_collect, ["broaden", "compute_stats", "extract_batch"])
    g.add_edge("broaden", "search_agent")
    g.add_edge("extract_batch", "merge_skills")   # runs once, after every Send branch has finished
    g.add_edge("merge_skills", "compute_stats")

    g.add_edge("compute_stats", "decide_outlook")
    g.add_edge("decide_outlook", "write_brief")
    g.add_edge("write_brief", "validate_brief")
    g.add_conditional_edges("validate_brief", route_after_validate, ["write_brief", "render"])
    g.add_edge("render", "save_prefs")
    g.add_edge("save_prefs", END)
    if for_studio:   # `langgraph dev` supplies its own checkpointer and store; compiling with ours is rejected
        return g.compile()
    return g.compile(checkpointer=checkpointer or default_checkpointer(), store=store)
