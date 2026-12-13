"""CLI: python -m scout "Engineer, Texas". Runs the graph and answers pauses from the keyboard."""
import argparse
import sys
import time
import uuid
from collections import Counter

from langgraph.types import Command

from scout import llm
from scout.graph import build_graph


def print_timings(total_seconds: float, out=print) -> None:
    """LLM calls: one line each, then calls per model. Wall clock includes time spent typing."""
    out("\n--- LLM calls ---")
    for c in llm.CALLS:
        out(f"  {c.node:<15} {c.model or '(all failed)':<22} {c.seconds:5.1f}s  {'ok' if c.ok else 'FAILED'}")
    per_model = Counter(c.model or "(all failed)" for c in llm.CALLS)
    out("  Calls per model: " + (", ".join(f"{m} x{n}" for m, n in per_model.most_common()) or "none"))
    out(f"  Total: {len(llm.CALLS)} calls, LLM time {sum(c.seconds for c in llm.CALLS):.1f}s, "
        f"wall clock {total_seconds:.1f}s")


def run(graph, text: str, user_id: str = "default", ask=input, out=print, thread_id: str | None = None):
    """Stream the graph; on each pause collect answers and resume on the SAME thread_id."""
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    llm.reset_timings()
    started = time.perf_counter()
    graph_input = {"raw_request": text, "user_id": user_id}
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
        payload = interrupts[0].value  # {"type": "clarify", "questions": [...]}
        out("\nThe agent needs more information:")
        answers = []
        for i, q in enumerate(payload["questions"], 1):
            out(f"  Q{i}. {q}")
            answers.append(ask("  > "))
        graph_input = Command(resume=answers)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Talent market scout")
    parser.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--user-id", default="default")
    args = parser.parse_args(argv)
    run(build_graph(), args.request, user_id=args.user_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
