"""Long-term preferences via the LangGraph Store. Both nodes are no-ops when no store is set."""
from langgraph.runtime import Runtime

NAMESPACE = "users"


def _user(state) -> str:
    return state.get("user_id") or "default"


def load_prefs(state, runtime: Runtime):
    store = runtime.store
    if store is None:
        return {"prefs": {}}
    item = store.get((NAMESPACE, _user(state)), "prefs")
    return {"prefs": dict(item.value) if item else {}}


def save_prefs(state, runtime: Runtime):
    store = runtime.store
    request = state.get("request")
    if store is None or request is None:
        return {}
    prefs = {k: v for k, v in {"currency": request.currency, "pay_period": request.pay_period}.items() if v}
    if prefs:
        store.put((NAMESPACE, _user(state)), "prefs", prefs)
    return {}
