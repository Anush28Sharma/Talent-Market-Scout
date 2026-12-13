"""Graph wiring. Only the clarify part exists so far; `done_clarify` is a temporary end node."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout import llm, schemas
from scout.nodes.clarify import apply_answers, ask_user, assess_clarity
from scout.nodes.intake import intake
from scout.nodes.memory import load_prefs
from scout.routers import route_after_clarity
from scout.state import AgentState


def default_checkpointer() -> InMemorySaver:
    """InMemorySaver that explicitly allows our Pydantic models in checkpoints."""
    models = [(schemas.__name__, name) for name, obj in vars(schemas).items()
              if isinstance(obj, type) and issubclass(obj, schemas.BaseModel) and obj is not schemas.BaseModel]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=models))


def done_clarify(state):
    """Temporary: show what the clarify loop produced. Replaced by plan_search later."""
    print("\n--- Final ParsedRequest ---")
    print(state["request"].model_dump_json(indent=2))
    if state.get("assumptions"):
        print("Assumptions:")
        for a in state["assumptions"]:
            print(f"  - {a}")
    return {"llm_models": llm.models_summary()}


def build_graph(checkpointer=None, store=None):
    g = StateGraph(AgentState)
    g.add_node("load_prefs", load_prefs)
    g.add_node("intake", intake)
    g.add_node("assess_clarity", assess_clarity)
    g.add_node("ask_user", ask_user)
    g.add_node("apply_answers", apply_answers)
    g.add_node("done_clarify", done_clarify)

    g.add_edge(START, "load_prefs")
    g.add_edge("load_prefs", "intake")
    g.add_edge("intake", "assess_clarity")
    # The router keeps its final name "plan_search"; for now that path ends at done_clarify.
    g.add_conditional_edges(
        "assess_clarity", route_after_clarity,
        {"ask_user": "ask_user", "plan_search": "done_clarify"},
    )
    g.add_edge("ask_user", "apply_answers")
    g.add_edge("apply_answers", "assess_clarity")
    g.add_edge("done_clarify", END)
    return g.compile(checkpointer=checkpointer or default_checkpointer(), store=store)
