"""CLI: python -m scout "Engineer, Texas". Runs the graph and answers pauses from the keyboard."""
import argparse
import json
import os
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from scout import adzuna, llm
from scout.graph import build_graph
from scout.outputs import write_run_outputs


PREFS_DB = Path(__file__).resolve().parents[2] / ".cache" / "prefs.sqlite"   # gitignored


def preflight(offline: bool) -> list[str]:
    """Problems that would make a run pointless, found before any work starts. Empty list = go."""
    problems = []
    if not llm.available_models():
        problems.append("No language-model API key is set. Add GOOGLE_API_KEY and/or GROQ_API_KEY to .env (both are free).")
    if not offline and not (os.environ.get("ADZUNA_APP_ID") and os.environ.get("ADZUNA_APP_KEY")):
        problems.append("Adzuna credentials are missing. Add ADZUNA_APP_ID and ADZUNA_APP_KEY to .env (free), "
                        "or run with --offline to use only cached responses.")
    return problems


def print_timings(total_seconds: float, out=print) -> None:
    """LLM calls: one line each, then calls per model. Wall clock includes time spent typing."""
    out("\n--- LLM calls ---")
    for c in llm.CALLS:
        out(f"  {c.node:<15} {c.model or ('(unknown)' if c.ok else '(all failed)'):<22} {c.seconds:5.1f}s  {'ok' if c.ok else 'FAILED'}")
    per_model = Counter(c.model or ("(unknown)" if c.ok else "(all failed)") for c in llm.CALLS)
    out("  Calls per model: " + (", ".join(f"{m} x{n}" for m, n in per_model.most_common()) or "none"))
    out(f"  Total: {len(llm.CALLS)} calls, LLM time {sum(c.seconds for c in llm.CALLS):.1f}s, "
        f"wall clock {total_seconds:.1f}s")


def collect_answer(payload: dict, ask, out):
    """Turn one interrupt payload into the value to resume with."""
    kind = payload.get("type")
    if kind == "clarify":
        out("\nThe agent needs more information:")
        answers = []
        for i, q in enumerate(payload["questions"], 1):
            out(f"  Q{i}. {q}")
            answers.append(ask("  > "))
        return answers
    if kind == "plan_review":
        out("\nSearch plan:")
        out(json.dumps(payload["plan"], indent=2))
        text = ask("  Press Enter to approve, or paste an edited plan as JSON > ").strip()
        if not text:
            return {"approve": True}
        try:
            return {"approve": True, "plan": json.loads(text)}
        except ValueError:
            return {"approve": True, "plan": text}  # review_plan rejects it and keeps the original
    raise ValueError(f"unknown interrupt type: {kind!r}")


def run(graph, text: str, user_id: str = "default", ask=input, out=print, thread_id: str | None = None,
        auto_approve: bool = False):
    """Stream the graph; on each pause collect an answer and resume on the SAME thread_id."""
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    llm.reset_timings()
    adzuna.reset_budget()
    started = time.perf_counter()
    graph_input = {"raw_request": text, "user_id": user_id, "auto_approve": auto_approve}
    while True:
        interrupts = []
        for chunk in graph.stream(graph_input, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupts.extend(update)
                else:
                    out(f"[node] {node}")
        if not interrupts:
            print_timings(time.perf_counter() - started, out)
            return graph.get_state(config).values
        graph_input = Command(resume=collect_answer(interrupts[0].value, ask, out))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Talent market scout")
    parser.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--user-id", default="default")
    parser.add_argument("--auto-approve", action="store_true", help="skip the search-plan review pause")
    parser.add_argument("--offline", action="store_true", help="serve Adzuna only from the cache (no API calls)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # money like the rupee sign must not crash a cp1252 pipe
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.offline:
        os.environ["ADZUNA_OFFLINE"] = "1"
    problems = preflight(args.offline)
    if problems:
        for line in problems:
            print(f"error: {line}", file=sys.stderr)
        return 2

    # Preferences (currency, pay period) live in a SQLite store so they survive between CLI runs.
    PREFS_DB.parent.mkdir(parents=True, exist_ok=True)
    with SqliteStore.from_conn_string(str(PREFS_DB)) as store:
        store.setup()
        state = run(build_graph(store=store), args.request, user_id=args.user_id, auto_approve=args.auto_approve)

    folder = write_run_outputs(state, datetime.now())
    print("\n" + state.get("brief_markdown", "(no brief)"))
    print(f"Saved: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
