"""Talent Market Scout: Streamlit app.   Run: streamlit run app/streamlit_app.py

One place runs the graph (`advance`). A pause (clarifying questions, plan review) stores its payload
and the form resumes the SAME thread; the graph itself decides what to ask and when.
"""
import json
import os
import time
from contextlib import nullcontext

import streamlit as st
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

import components as ui
from scout import adzuna, config, demo, llm
from scout.graph import build_graph, default_checkpointer
from scout.ui_helpers import (
    STAGE_NAMES, describe_update, employer_rows, facts_by_label, kpi_cards, parse_options, posting_rows, skill_rows,
    stage_of,
)
from theme import CSS

st.set_page_config(page_title="Talent Market Scout", page_icon="\U0001F9ED", layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

DEMO, LIVE = "Demo (offline sample data)", "Live (Gemini + Adzuna)"
PACE = float(os.environ.get("SCOUT_DEMO_PACE", "0.28"))      # seconds between visible steps in demo mode
LIVE_EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Nurse, Melbourne", "Rust Developer, Pune"]

DEFAULTS = dict(phase="idle", thread_id=None, payload=None, log=[], stage=0, result=None, error=None, pending=None,
                pause_no=0, elapsed=0.0, ran_demo=True, notice=None, llm_calls=[])
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
ss = st.session_state


@st.cache_resource
def get_graph():
    return build_graph(default_checkpointer(), InMemoryStore())


def live_missing() -> list[str]:
    missing = []
    if not llm.available_models():
        missing.append("GOOGLE_API_KEY or GROQ_API_KEY")
    if not (os.environ.get("ADZUNA_APP_ID") and os.environ.get("ADZUNA_APP_KEY")):
        missing.append("ADZUNA_APP_ID and ADZUNA_APP_KEY")
    return missing


def reset():
    for key, value in DEFAULTS.items():
        ss[key] = [] if key in ("log", "llm_calls") else value


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown(f'<div class="brand" style="margin-bottom:.6rem">{ui.LOGO}<span>Talent Market Scout</span></div>', unsafe_allow_html=True)
    mode = st.radio("Mode", [DEMO, LIVE], key="mode", help="Demo runs the real pipeline on recorded data with no keys or quota.")
    is_demo = mode == DEMO
    skip_review = st.toggle("Skip plan review", value=False, help="Approve the search plan automatically.")
    if is_demo:
        st.caption("Sample requests with recorded data: " + "; ".join(demo.EXAMPLES))
    else:
        missing = live_missing()
        if missing:
            st.markdown(ui.notice("Live mode needs: " + ", ".join(missing) + ". Add them to .env."), unsafe_allow_html=True)
        else:
            st.caption("Keys found. Live runs use free-tier quota: roughly 1 search plan, a few Adzuna calls, "
                       f"1 extraction call per {config.BATCH_SIZE} postings and 1 brief call.")
        st.caption("Models, in fallback order: " + " → ".join(m.split(":")[1] for m in config.MODEL_CHAIN))
    st.divider()
    st.markdown("**How it works**")
    st.caption("1. Understand the request, ask only what changes the search.  \n2. Plan the search and let you review it.  \n"
               "3. An agent searches Adzuna, broadening if results are thin.  \n4. Python computes every number; "
               "the language model only writes words.  \n5. A validator rejects any figure that is not a computed fact.")
    if ss.phase != "idle" and st.button("Start over", width="stretch"):
        reset()
        st.rerun()

# ---------------------------------------------------------------- hero + input

busy = ss.phase != "idle" or ss.pending is not None
st.markdown(ui.hero("Demo mode" if is_demo else "Live", live=not is_demo, compact=busy), unsafe_allow_html=True)
if is_demo:
    st.markdown(ui.demo_banner(), unsafe_allow_html=True)


def use_example(text: str):
    ss.request_text = text


with st.form("request", border=False):
    left, right = st.columns([6, 1.3], vertical_alignment="bottom")
    request_text = left.text_input("Hiring request", key="request_text", placeholder="Role, City   e.g. Data Analyst, Bangalore",
                                   label_visibility="collapsed")
    submitted = right.form_submit_button("Analyse →", type="primary", width="stretch")

if not busy:
    examples = demo.EXAMPLES if is_demo else LIVE_EXAMPLES
    cols = st.columns([0.55] + [1] * len(examples))
    cols[0].markdown('<div style="color:var(--mut);padding-top:.5rem;font-size:.9rem">Try</div>', unsafe_allow_html=True)
    for col, example in zip(cols[1:], examples):
        col.button(example, key=f"ex_{example}", on_click=use_example, args=(example,), width="stretch")

if submitted:
    text = request_text.strip()
    if not text:
        ss.notice = "Type a role and a place, for example: Data Analyst, Bangalore."
    elif is_demo and not demo.supports(text):
        ss.notice = ("Demo mode only has recorded data for: " + "; ".join(demo.EXAMPLES)
                     + ". Pick one above, or switch to Live in the sidebar.")
    elif not is_demo and live_missing():
        ss.notice = "Live mode needs API keys: " + ", ".join(live_missing()) + "."
    else:
        reset()
        ss.thread_id = f"run-{time.time_ns()}"
        ss.ran_demo = is_demo
        ss.pending = {"raw_request": text, "user_id": "demo-user", "auto_approve": skip_review}
        ss.started = time.perf_counter()
        st.rerun()
if ss.notice:
    st.markdown(ui.notice(ss.notice), unsafe_allow_html=True)
    ss.notice = None


# ---------------------------------------------------------------- the one place that runs the graph

def advance(graph_input):
    graph, cfg = get_graph(), {"configurable": {"thread_id": ss.thread_id}}
    if isinstance(graph_input, dict):                       # a fresh run, not a resume
        llm.reset_timings()
        adzuna.reset_budget()
    stepper_slot = st.empty()
    interrupts = []
    with st.status("Analysing the market", expanded=True) as status:
        log_slot = st.empty()

        def paint(pending=True):
            stepper_slot.markdown(ui.stepper(ss.stage), unsafe_allow_html=True)
            log_slot.markdown(ui.activity_log(ss.log, pending), unsafe_allow_html=True)

        paint()
        try:
            with (demo.demo_mode() if ss.ran_demo else nullcontext()):
                for chunk in graph.stream(graph_input, cfg, stream_mode="updates"):
                    for node, update in chunk.items():
                        if node == "__interrupt__":
                            interrupts.extend(update)
                            continue
                        idx = stage_of(node)
                        if idx is not None:
                            ss.stage = max(ss.stage, idx)
                        line = describe_update(node, update)
                        if line and (not ss.log or ss.log[-1] != line):
                            ss.log.append(line)
                            paint()
                            if ss.ran_demo and PACE:
                                time.sleep(PACE)
            ss.llm_calls = [(c.node, c.model or ("unknown" if c.ok else "failed"), round(c.seconds, 1), c.ok) for c in llm.CALLS]
            if interrupts:
                ss.phase, ss.payload = "paused", interrupts[0].value
                ss.pause_no += 1
                status.update(label="Waiting for your input", state="complete", expanded=False)
            else:
                ss.result = graph.get_state(cfg).values
                ss.phase, ss.stage = "done", len(STAGE_NAMES)
                ss.elapsed = time.perf_counter() - ss.started
                status.update(label="Brief ready", state="complete", expanded=False)
        except Exception as exc:  # noqa: BLE001 - show it, never a stack trace
            ss.phase, ss.error = "error", f"{type(exc).__name__}: {str(exc)[:300]}"
            status.update(label="Something went wrong", state="error", expanded=False)
    paint(pending=False)


# ---------------------------------------------------------------- pauses

def clarify_form(payload):
    st.markdown(ui.card("A few details are missing",
                        "Only questions that would change the search. Pick a suggestion or type your own answer."),
                unsafe_allow_html=True)
    if ss.ran_demo:
        st.caption("Demo tip: answer “Software Engineer” and “Austin” to use the recorded data.")
    answers = []
    for i, question in enumerate(payload["questions"]):
        st.markdown(f"**{i + 1}. {question}**")
        options = parse_options(question)
        pick = st.pills("Suggestions", options, key=f"pill_{ss.pause_no}_{i}", label_visibility="collapsed") if options else None
        typed = st.text_input("Your answer", key=f"ans_{ss.pause_no}_{i}", placeholder="Or type your own answer",
                              label_visibility="collapsed")
        answers.append(typed.strip() or pick or "")
    if st.button("Continue →", type="primary", key=f"go_{ss.pause_no}"):
        ss.pending = Command(resume=answers)
        st.rerun()


def plan_form(payload):
    plan = payload["plan"]
    st.markdown(ui.card("Review the search plan", "This is exactly what the agent will search. Edit it, or approve as is."),
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    variants = c1.text_area("Job titles to search (one per line)", "\n".join(plan["title_variants"]), key=f"v_{ss.pause_no}", height=130)
    location = c2.text_input("Location", plan["location"], key=f"l_{ss.pause_no}")
    c3, c4, c5 = c2.columns(3)
    country = c3.text_input("Country", plan["country_code"], key=f"c_{ss.pause_no}", max_chars=2)
    days = c4.number_input("Max age (days)", 1, 90, int(plan["max_days_old"]), key=f"d_{ss.pause_no}")
    exclude = c5.text_input("Exclude words", ", ".join(plan["exclusions"]), key=f"x_{ss.pause_no}")
    b1, b2 = st.columns([1.4, 4])
    if b1.button("Approve & search →", type="primary", key=f"ok_{ss.pause_no}"):
        edited = {**plan, "title_variants": [v.strip() for v in variants.splitlines() if v.strip()], "location": location.strip(),
                  "country_code": country.strip().lower(), "max_days_old": int(days),
                  "exclusions": [x.strip() for x in exclude.split(",") if x.strip()]}
        ss.pending = Command(resume={"approve": True, **({"plan": edited} if edited != plan else {})})
        st.rerun()


# ---------------------------------------------------------------- results

def money_chip_row(items):
    return "".join(ui.chip(x, "skill") for x in items)


def results(state):
    brief, stats, f = state["brief"], state["stats"], facts_by_label(state)
    st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:flex-end;margin:.4rem 0 .2rem">'
                f'<div><div class="eyebrow">Hiring market brief</div>'
                f'<div style="font-size:2rem;font-weight:800;letter-spacing:-.03em">{brief.role} '
                f'<span style="color:var(--mut);font-weight:600">in {brief.location}</span></div></div>'
                f'<div class="chips">{ui.chip(("Demo data" if ss.ran_demo else "Live data"), "demo" if ss.ran_demo else "live")}'
                f'{ui.chip(f"{ss.elapsed:.1f}s")}</div></div>', unsafe_allow_html=True)
    d1, d2, d3, _ = st.columns([1.35, 1.75, 1.3, 3.2])
    d1.download_button("Download JSON", json.dumps(state["brief_json"], indent=2, ensure_ascii=False), "brief.json", "application/json")
    d2.download_button("Download Markdown", state["brief_markdown"], "brief.md", "text/markdown")
    if d3.button("New analysis"):
        reset()
        st.rerun()

    if state.get("market_covered") is False:
        st.markdown(ui.notice("Market not covered. No search was run."), unsafe_allow_html=True)
        st.markdown(ui.card("Summary", "", f'<div style="font-size:1.08rem;line-height:1.65">{brief.summary}</div>'), unsafe_allow_html=True)
        st.markdown(ui.card("What you can do", "", f'<div style="line-height:1.7">{brief.recommendations.rationale}</div>'), unsafe_allow_html=True)
        return

    tabs = st.tabs(["Overview", "Pay & demand", "Skills", "Evidence", "Run notes"])

    with tabs[0]:
        st.markdown(ui.card("Summary", "", f'<div style="font-size:1.08rem;line-height:1.65">{brief.summary}</div>'), unsafe_allow_html=True)
        st.markdown(ui.kpis(kpi_cards(state)), unsafe_allow_html=True)
        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        o = brief.hiring_outlook
        st.markdown(ui.outlook_card(o.rating, o.confidence, o.reason, no_data=stats.n_analysed == 0), unsafe_allow_html=True)
        st.markdown(ui.section("Insights", "Each sentence cites the facts behind it; confidence reflects sample size and consistency."),
                    unsafe_allow_html=True)
        left, right = st.columns([3, 2], gap="large")
        left.markdown(ui.insights(brief.insights), unsafe_allow_html=True)
        right.markdown(ui.recommendations(brief.recommendations), unsafe_allow_html=True)

    with tabs[1]:
        a, b = st.columns(2, gap="large")
        a.markdown(ui.pay_card(stats), unsafe_allow_html=True)
        emp = employer_rows(state)
        b.markdown(ui.card("Who is hiring", f"{stats.distinct_employers} distinct employers among {stats.n_analysed} postings",
                           ui.bars([(r["name"], r["count"], f'{r["count"]}') for r in emp],
                                   amber_idx={i for i, r in enumerate(emp) if r["staffing"]})
                           + ('<div style="color:var(--dim);font-size:.8rem;margin-top:.6rem">Amber = looks like a staffing agency or consultancy.</div>'
                              if any(r["staffing"] for r in emp) else "")), unsafe_allow_html=True)
        st.markdown(ui.section("Market shape"), unsafe_allow_html=True)
        chips = []
        if "share_posted_7d" in f:
            chips.append(f"Posted in the last 7 days: {f['share_posted_7d'].display} (whole market fetched)")
        if "top5_employer_share" in f:
            chips.append(f"Top 5 employers: {f['top5_employer_share'].display} of postings")
        chips += [f"{k.replace('_', ' ')}: {v}" for k, v in stats.contract_mix.items() if k != "unknown"]
        if "senior_share" in f:
            chips.append(f"Senior roles: {f['senior_share'].display} (where seniority is stated)")
        st.markdown(ui.card("", "", f'<div class="chips">{money_chip_row(chips) or "No further breakdown available."}</div>'
                            '<div style="color:var(--dim);font-size:.8rem;margin-top:.8rem">Postings are fetched newest first, '
                            'so posting-age figures are upper bounds on how fresh the market is.</div>'), unsafe_allow_html=True)

    with tabs[2]:
        rows = skill_rows(state)
        body = ui.bars([(r["skill"] + (" (directional)" if r["directional"] else ""), r["share"],
                         f'{round(r["share"] * 100)}% · {r["postings"]}') for r in rows], max_value=1.0) if rows else             ui.empty("No skill appears in two or more postings, so no lead skills are named. "
                     "The short excerpts name few tools: see the coverage note in Run notes.")
        st.markdown(ui.card("Lead skills", f"Top skills by postings among the {stats.n_analysed} analysed. 'Directional' means fewer than "
                            "3 postings or under 10%: a hint, not a trend. Skills come from the title and a ~500-character excerpt, "
                            "so niche skills are undercounted.", body), unsafe_allow_html=True)

    with tabs[3]:
        st.markdown(ui.section("Postings behind the numbers", f"{stats.n_analysed} relevant postings. Any figure above can be checked here."),
                    unsafe_allow_html=True)
        st.dataframe(posting_rows(state), hide_index=True, width="stretch",
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
        with st.expander("Fact registry: every number the brief may cite"):
            st.dataframe([{"id": x.id, "fact": x.label, "value": x.display, "n": x.n, "confidence": x.confidence,
                           "postings cited": len(x.evidence_ids)} for x in state["facts"]], hide_index=True, width="stretch")

    with tabs[4]:
        n = brief.run_notes
        c1, c2 = st.columns(2, gap="large")
        funnel = [("Fetched", n.postings_fetched), ("After dedupe", n.postings_deduped), ("Relevant title", n.postings_relevant),
                  ("Analysed", n.postings_analysed)]
        c1.markdown(ui.card("Postings funnel", "", ui.bars([(k, v, str(v)) for k, v in funnel])), unsafe_allow_html=True)
        searches = "".join(f'<div style="padding:.3rem 0;color:var(--mut)">“{s.query}” in {s.where or "the whole country"}, '
                           f'last {s.max_days_old} days: <b style="color:var(--txt)">{s.error or str(s.returned) + " results"}</b></div>'
                           for s in n.searches) or ui.empty("No searches ran.")
        c2.markdown(ui.card("Searches", f"{len(n.searches)} run, {n.retries_used} broadening rounds", searches), unsafe_allow_html=True)
        for title, items in (("Clarifying questions", [f"{x.q} → {x.a}" for x in n.questions_and_answers]),
                             ("Assumptions", n.assumptions), ("Data caveats", n.data_caveats), ("API errors", n.api_errors)):
            if items:
                st.markdown(f"**{title}**")
                for item in items:
                    st.markdown(f"- {item}")
        if ss.llm_calls:
            st.markdown("**Language-model calls**")
            st.dataframe([{"step": a, "model": b, "seconds": c, "ok": d} for a, b, c, d in ss.llm_calls], hide_index=True, width="stretch")


# ---------------------------------------------------------------- render by phase

INTRO = [("Asks only what matters", "If a role or place is ambiguous, you get one or two targeted questions, never a form."),
         ("Searches like an analyst", "An agent picks queries, checks what came back, and broadens when results are thin."),
         ("Every number is traceable", "Python computes the figures; the model writes words only. A validator rejects anything else.")]


def render_phase(just_ran: bool):
    if ss.phase == "idle":
        for col, (title, sub) in zip(st.columns(3, gap="large"), INTRO):
            col.markdown(ui.card(title, sub), unsafe_allow_html=True)
        return
    if not just_ran:   # advance() already drew the stepper in this run; on a plain rerun draw it here
        st.markdown(ui.stepper(ss.stage, finished=ss.phase == "done", paused=ss.phase == "paused"), unsafe_allow_html=True)
    if ss.phase == "paused":
        (clarify_form if ss.payload["type"] == "clarify" else plan_form)(ss.payload)
    elif ss.phase == "error":
        st.markdown(ui.notice(f"The run stopped: {ss.error}. Your request was not lost; try again or switch mode."), unsafe_allow_html=True)
    elif ss.phase == "done":
        results(ss.result)


# Everything below the input lives in ONE slot. Creating the container replaces the previous run's
# elements at once, so a stale form never lingers (greyed out) while the next step is running.
body = st.empty()
with body.container():
    ran = False
    if ss.pending is not None:
        pending, ss.pending = ss.pending, None
        advance(pending)
        ran = True
    render_phase(just_ran=ran)

st.markdown('<div style="text-align:center;color:var(--dim);font-size:.8rem;margin-top:3rem">Numbers are computed in Python from '
            'job postings. The language model writes words only. Hiring outlook is a demand-side proxy.</div>', unsafe_allow_html=True)
