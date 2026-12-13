"""Files a finished run leaves behind: runs/<timestamp>-<slug>/{brief.json, brief.md, transcript.md, postings.json}."""
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def slugify(text: str, limit: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "run"


def transcript_markdown(state) -> str:
    lines = ["# Run transcript", "", f"**Request:** {state.get('raw_request', '')}", ""]
    qa = state.get("qa_log", [])
    if qa:
        lines += ["## Clarifying questions", ""]
        for i, x in enumerate(qa, 1):
            lines += [f"{i}. **Q:** {x.q}", f"   **A:** {x.a}"]
        lines.append("")
    else:
        lines += ["## Clarifying questions", "", "None needed.", ""]
    request, plan = state.get("request"), state.get("plan")
    if request:
        lines += ["## Understood request", "", "```json", request.model_dump_json(indent=2), "```", ""]
    if plan:
        approved = "approved by the user" if state.get("plan_approved") else "not reviewed"
        lines += [f"## Search plan ({approved})", "", "```json", plan.model_dump_json(indent=2), "```", ""]
    if state.get("assumptions"):
        lines += ["## Assumptions", ""] + [f"- {a}" for a in state["assumptions"]] + [""]
    return "\n".join(lines).rstrip() + "\n"


def _top(titles: list[str], limit: int = 10) -> list[dict]:
    groups: dict[str, Counter] = {}
    for title in titles:
        groups.setdefault(" ".join(title.lower().split()), Counter())[title.strip()] += 1
    rows = [{"title": c.most_common(1)[0][0], "count": sum(c.values())} for c in groups.values()]
    return sorted(rows, key=lambda r: (-r["count"], r["title"].lower()))[:limit]


def postings_document(state) -> dict:
    """postings.json: the postings behind the numbers, plus an audit of what the relevance filters removed,
    so anyone can check whether real roles were thrown away."""
    verdict = {e.posting_id: e.is_relevant for e in state.get("extractions", [])}
    llm_dropped = [p.title for p in state.get("postings", []) if verdict.get(p.id, True) is False]
    title_dropped = list(state.get("dropped_titles", []))
    return {
        "postings": postings_json(state),
        "dropped_by_title_filter": {"count": len(title_dropped), "top_titles": _top(title_dropped)},
        "dropped_by_llm_check": {"count": len(llm_dropped), "top_titles": _top(llm_dropped)},
    }


def postings_json(state) -> list[dict]:
    """The postings behind the numbers, with what was extracted from each, so any figure can be checked."""
    extractions = {e.posting_id: e for e in state.get("extractions", [])}
    counted: dict[str, list[str]] = {}
    for skill, ids in state.get("skill_counts", {}).items():       # the skills actually counted (LLM + matcher)
        for pid in ids:
            counted.setdefault(pid, []).append(skill)
    out = []
    for p in state.get("postings", []):
        e = extractions.get(p.id)
        row = p.model_dump()
        row["skills_counted"] = counted.get(p.id, [])
        row["pay_stated"] = p.salary_disclosed
        row["extraction"] = e.model_dump() if e else None
        row["analysed"] = e.is_relevant if e else True
        out.append(row)
    return out


def write_run_outputs(state, now: datetime, runs_dir: Path | None = None) -> Path:
    request = state.get("request")
    slug = slugify(f"{request.role if request else ''} {request.location if request else ''}")
    folder = (runs_dir or RUNS_DIR) / f"{now.strftime('%Y%m%d-%H%M%S')}-{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(state["brief_json"], indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    (folder / "transcript.md").write_text(transcript_markdown(state), encoding="utf-8")
    (folder / "postings.json").write_text(json.dumps(postings_document(state), indent=2, ensure_ascii=False), encoding="utf-8")
    return folder
