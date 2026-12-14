"""Demo mode, UI helpers, HTML components and the Streamlit app itself (headless, via AppTest).
No live LLM or Adzuna call is made anywhere in this file."""
import os

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import components as ui
from scout import adzuna, cli, config, demo, llm
from scout.graph import build_graph
from scout.schemas import MarketBrief, ParsedRequest, SearchPlan
from scout.ui_helpers import (
    STAGE_NAMES, STAGES, describe_update, employer_rows, kpi_cards, parse_options, posting_rows, skill_rows, stage_of,
)
from tests.conftest import tool_call

from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run_demo(text, answers=(), auto_approve=True):
    it = iter(answers)
    with demo.demo_mode():
        return cli.run(build_graph(), text, auto_approve=auto_approve, ask=lambda p: next(it, ""), out=lambda *_: None)


# ---------------------------------------------------------------- demo mode

@pytest.mark.parametrize("scenario", demo.SCENARIOS, ids=lambda s: s.request)
def test_every_demo_scenario_ends_in_a_valid_brief_from_recorded_data(scenario):
    state = run_demo(scenario.request)
    brief = MarketBrief.model_validate(state["brief_json"])
    assert (brief.role, brief.location) == (scenario.role, scenario.location)
    assert state["stats"].n_analysed >= 1 and "{F" not in state["brief_markdown"]
    assert brief.run_notes.models["write_brief"] == "demo-scripted x1"
    assert len(brief.run_notes.searches) >= 1 and not brief.run_notes.api_errors


def test_the_texas_walkthrough_asks_two_questions_then_resolves_to_austin():
    asked = []
    with demo.demo_mode():
        state = cli.run(build_graph(), demo.CLARIFY_EXAMPLE, auto_approve=True,
                        ask=lambda p: asked.append(p) or ["Software Engineer", "Austin"][len(asked) - 1], out=lambda *_: None)
    assert len(asked) == 2 and state["request"].role == "Software Engineer" and state["request"].location == "Austin"
    assert state["stats"].n_analysed == 29 and state["stats"].currency == "USD"


def test_demo_numbers_are_real_computed_facts():
    state = run_demo("Software Engineer, Austin")
    f = {x.label: x for x in state["facts"]}
    assert f["pay_median_annual"].display == "$169,050" and f["pay_predicted_excluded"].value == 17
    assert state["brief"].recommendations.salary_band.currency == "USD"


def test_demo_mode_restores_everything_it_patched(monkeypatch):
    monkeypatch.delenv("ADZUNA_OFFLINE", raising=False)
    before = (llm.structured, llm.agent, adzuna.CACHE_DIR, adzuna._TRANSPORT)
    with demo.demo_mode():
        assert os.environ["ADZUNA_OFFLINE"] == "1" and llm.structured is not before[0]
    assert (llm.structured, llm.agent, adzuna.CACHE_DIR, adzuna._TRANSPORT) == before
    assert "ADZUNA_OFFLINE" not in os.environ


def test_demo_mode_restores_state_even_if_the_run_fails():
    before = llm.structured
    with pytest.raises(RuntimeError):
        with demo.demo_mode():
            raise RuntimeError("boom")
    assert llm.structured is before


def test_demo_mode_never_touches_the_network(monkeypatch):
    import httpx

    def no_network(*a, **k):
        raise AssertionError("demo mode must not open a connection")

    monkeypatch.setattr(httpx, "Client", no_network)
    assert run_demo("Rust Developer, Pune")["brief"].run_notes.postings_analysed == 1


def test_supports_only_the_recorded_requests():
    assert all(demo.supports(x) for x in demo.EXAMPLES)
    assert demo.supports("data analyst,  BENGALURU") and demo.supports("engineer, texas")
    assert not demo.supports("Data Analyst, Mumbai") and not demo.supports("Nurse, Leeds") and not demo.supports("")


def test_an_unmatched_demo_request_still_ends_in_a_valid_brief():
    state = run_demo("Data Analyst, Mumbai")                      # no recorded data: nothing found, no crash
    assert MarketBrief.model_validate(state["brief_json"]).run_notes.postings_analysed == 0


# ---------------------------------------------------------------- helpers

def test_every_graph_node_belongs_to_exactly_one_stage():
    nodes = set(build_graph().get_graph().nodes) - {"__start__", "__end__"}
    staged = [n for _, ns in STAGES for n in ns]
    assert nodes == set(staged) and len(staged) == len(set(staged))
    assert [stage_of(n) for n in ("intake", "plan_search", "tools", "extract_batch", "render")] == [0, 1, 2, 3, 4]
    assert stage_of("nonsense") is None and len(STAGE_NAMES) == 5


def test_describe_update_lines():
    req = ParsedRequest(role="Nurse", location="Leeds")
    assert describe_update("intake", {"request": req}) == "Understood the request: Nurse in Leeds"
    plan = SearchPlan(title_variants=["Nurse", "Staff Nurse"], location="Leeds", country_code="gb")
    assert describe_update("plan_search", {"plan": plan}) == "Search plan ready: Nurse, Staff Nurse"
    msg = AIMessage(content="", tool_calls=[tool_call("nurse", "Leeds", "gb"), tool_call("staff nurse", "Leeds", "gb")])
    assert describe_update("search_agent", {"messages": [msg]}) == "Searching Adzuna for “nurse” in Leeds (+1 more)"
    assert describe_update("search_agent", {"messages": [AIMessage(content="DONE")]}) is None
    assert describe_update("collect", {"n_fetched": 50, "n_deduped": 47, "postings": [1] * 16}) == \
        "50 postings fetched, 47 unique, 16 match the role"
    assert describe_update("validate_brief", {"brief": object()}).startswith("Brief checked")
    assert describe_update("validate_brief", {"validation_errors": ["x"]}).startswith("Draft rejected")
    assert describe_update("save_prefs", {}) is None and describe_update("tools", None) is None


@pytest.mark.parametrize("question,options", [
    ("Which kind of engineer? (Software / Mechanical / Civil / Electrical)", ["Software", "Mechanical", "Civil", "Electrical"]),
    ("Which one? Please name it (for example: Software Engineer, Mechanical Engineer, Civil Engineer).",
     ["Software Engineer", "Mechanical Engineer", "Civil Engineer"]),
    ("Which city inside Texas should we search?", []),
    ("Pick (A / A / B)?", ["A", "B"]),                                    # de-duplicated
    ("Pick one (" + " / ".join(f"Option{i}" for i in range(10)) + ")", [f"Option{i}" for i in range(6)]),   # capped at 6
])
def test_parse_options(question, options):
    assert parse_options(question) == options


@pytest.fixture(scope="module")
def austin_state():
    return run_demo("Software Engineer, Austin")


def test_kpi_cards_come_from_facts(austin_state):
    cards = {c["label"]: c for c in kpi_cards(austin_state)}
    assert cards["Relevant postings"]["value"] == "29" and cards["Relevant postings"]["sub"] == "of 50 fetched"
    assert cards["Market size"]["value"] == "1,028" and cards["Median pay (annual)"]["value"] == "$169,050"
    assert cards["Pay transparency"]["value"] == "41%" and cards["Employers"]["value"] == "15"
    assert "Oracle" in cards["Employers"]["sub"]


def test_kpi_pay_card_for_a_single_salary_and_for_none():
    single = run_demo("Data Analyst, Bangalore")
    pay = next(c for c in kpi_cards(single) if c["label"] == "Stated pay")
    assert pay["value"].startswith("₹") and "too few for a median" in pay["sub"]
    none = run_demo("Rust Developer, Pune")
    pay = next(c for c in kpi_cards(none) if "pay" in c["label"].lower() and c["label"] != "Pay transparency")
    assert pay["value"] == "Not enough data"


def test_skill_and_employer_rows(austin_state):
    skills = skill_rows(austin_state)
    assert all(0 < r["share"] <= 1 for r in skills) and skills == sorted(skills, key=lambda r: -r["share"])
    names = [r["name"] for r in employer_rows(austin_state)]
    assert names[0] == "Oracle" and "IBM" in names or "Ibm" not in names        # original spelling, not title-cased


def test_employer_names_keep_their_original_spelling():
    state = run_demo("Software Engineer, Austin")
    assert "Ibm" not in [r["name"] for r in employer_rows(state)]
    f = {x.label: x for x in state["facts"]}
    assert f["top_employer_name"].display == "Oracle" and f["top_employer_postings"].display == "9"


def test_posting_rows_label_pay_honestly(austin_state):
    rows = posting_rows(austin_state)
    assert len(rows) == 29 and {r["Pay stated"] for r in rows} == {"yes", "estimate only"}
    assert sum(r["Pay stated"] == "yes" for r in rows) == 12 and all(r["Link"].startswith("http") for r in rows)


# ---------------------------------------------------------------- components

def test_components_escape_everything_dynamic():
    evil = '<script>alert(1)</script>'
    html = (ui.chip(evil) + ui.card(evil, evil, "") + ui.activity_log([evil]) + ui.notice(evil)
            + ui.kpis([{"label": evil, "value": evil, "sub": evil}]) + ui.bars([(evil, 1, evil)])
            + ui.outlook_card(evil, evil, evil))
    assert "<script>" not in html and html.count("&lt;script&gt;") >= 10


def test_stepper_states():
    assert ui.stepper(0).count('class="step active"') == 1
    done = ui.stepper(0, finished=True)
    assert done.count('class="step done"') == 5 and "active" not in done
    paused = ui.stepper(1, paused=True)
    assert 'step paused' in paused and paused.count('step done') == 1
    assert ui.stepper(2).count("✓") == 2                          # two completed stages show a tick


def test_pay_card_branches(austin_state):
    band = ui.pay_card(austin_state["stats"])
    assert "$155,250 to $187,500" in band and "median $169,050" in band and 'class="med"' in band and "17 Adzuna-estimated" in band
    single = ui.pay_card(run_demo("Data Analyst, Bangalore")["stats"])
    assert "Too few for a median" in single and 'class="med"' not in single
    none = ui.pay_card(run_demo("Rust Developer, Pune")["stats"])
    assert "No usable employer-stated salaries" in none


def test_bars_scale_and_handle_empty():
    html = ui.bars([("a", 10, "10"), ("b", 5, "5")])
    assert "width:100.0%" in html and "width:50.0%" in html
    assert "width:25.0%" in ui.bars([("a", 0.25, "25%")], max_value=1.0)
    assert "Nothing to show" in ui.bars([]) and "fi amber" in ui.bars([("a", 1, "1")], amber_idx={0})


def test_outlook_card_colours_by_rating():
    assert "o-fav" in ui.outlook_card("Favourable", "High", "r") and "o-hard" in ui.outlook_card("Hard to fill", "Low", "r")
    assert "o-comp" in ui.outlook_card("Competitive", "Medium", "r") and "Demand-side proxy" in ui.outlook_card("Favourable", "High", "r")


def test_recommendations_without_a_salary_band(austin_state):
    rec = run_demo("Data Analyst, Bangalore")["brief"].recommendations
    assert "Not enough stated salaries" in ui.recommendations(rec)
    assert "$155,250 to $187,500" in ui.recommendations(austin_state["brief"].recommendations)


# ---------------------------------------------------------------- the Streamlit app, headless

@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("SCOUT_DEMO_PACE", "0")
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def click(at, label_start):
    next(b for b in at.button if b.label.startswith(label_start)).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def submit(at, text):
    at.text_input(key="request_text").set_value(text)
    click(at, "Analyse")


def html(at):
    return "".join(m.value for m in at.markdown)


def test_the_app_opens_in_demo_mode_with_examples(app):
    assert app.session_state.phase == "idle" and "Know the hiring market" in html(app)
    labels = [b.label for b in app.button]
    assert all(example in labels for example in demo.EXAMPLES) and "Demo mode" in html(app)


def test_clicking_an_example_fills_the_box(app):
    click(app, "Rust Developer, Pune")
    assert app.text_input(key="request_text").value == "Rust Developer, Pune"


def test_a_full_demo_run_pauses_for_plan_review_then_shows_results(app):
    submit(app, "Data Analyst, Bangalore")
    assert app.session_state.phase == "paused" and "Review the search plan" in html(app)
    assert html(app).count('class="stepper"') == 1                        # one stepper, never two
    click(app, "Approve")
    assert app.session_state.phase == "done"
    page = html(app)
    assert page.count('class="stepper"') == 1
    assert "Hiring outlook" in page and "16" in page and "201" in page and "Favourable" in page
    assert len(app.tabs) == 5 and not app.exception
    assert MarketBrief.model_validate(app.session_state.result["brief_json"]).role == "Data Analyst"


def test_the_plan_can_be_edited_before_searching(app):
    submit(app, "Data Analyst, Bangalore")
    app.text_area[0].set_value("Data Analyst")                            # drop the second title variant
    click(app, "Approve")
    assert app.session_state.result["plan"].title_variants == ["Data Analyst"]
    assert any("edited by the user" in a for a in app.session_state.result["assumptions"])


def test_texas_asks_questions_then_plan_review_then_results(app):
    submit(app, "Engineer, Texas")
    assert app.session_state.phase == "paused" and "A few details are missing" in html(app)
    answers = [t for t in app.text_input if t.key and t.key.startswith("ans_")]
    assert len(answers) == 2
    answers[0].set_value("Software Engineer")
    answers[1].set_value("Austin")
    click(app, "Continue")
    assert "Review the search plan" in html(app)
    click(app, "Approve")
    state = app.session_state.result
    assert app.session_state.phase == "done" and state["request"].location == "Austin" and state["stats"].n_analysed == 29


def test_skip_plan_review_goes_straight_to_results(app):
    app.toggle[0].set_value(True)
    submit(app, "Software Engineer, Austin")
    assert app.session_state.phase == "done" and "Review the search plan" not in html(app)


def test_demo_mode_rejects_a_request_it_has_no_data_for(app):
    submit(app, "Nurse, Leeds")
    assert app.session_state.phase == "idle" and "only has recorded data" in html(app)


def test_an_empty_request_gets_a_hint_not_an_error(app):
    submit(app, "   ")
    assert app.session_state.phase == "idle" and "Type a role and a place" in html(app)


def test_new_analysis_and_start_over_reset_the_app(app):
    app.toggle[0].set_value(True)
    submit(app, "Rust Developer, Pune")
    assert app.session_state.phase == "done"
    click(app, "New analysis")
    assert app.session_state.phase == "idle" and app.session_state.result is None


def test_live_mode_without_keys_explains_what_is_missing(app, monkeypatch):
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(key, raising=False)
    app.radio(key="mode").set_value(config_live := "Live (Gemini + Adzuna)")
    app.run()
    assert "Live mode needs" in html(app)
    submit(app, "Data Analyst, Bangalore")
    assert app.session_state.phase == "idle" and "needs API keys" in html(app)


def test_a_graph_failure_shows_a_friendly_message_not_a_traceback(app, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr("scout.nodes.intake.llm.run", boom)               # intake falls back; break something fatal instead
    monkeypatch.setattr("scout.nodes.plan.default_plan", boom)
    monkeypatch.setattr("scout.nodes.plan.llm.run", boom)
    submit(app, "Data Analyst, Bangalore")
    assert app.session_state.phase == "error" and "The run stopped" in html(app) and not app.exception


def test_a_market_not_covered_run_shows_an_explicit_explanation_not_empty_tabs(app, fake):
    """Demo mode cannot produce this (it only has recorded data), so inject a finished run from the real graph."""
    fake.script(ParsedRequest, ParsedRequest(role="Nurse", location="Dubai", country_code="ae"))
    state = cli.run(build_graph(), "Nurse, Dubai", auto_approve=True, ask=lambda p: "idk", out=lambda *_: None)
    assert state["market_covered"] is False
    app.session_state["phase"], app.session_state["result"], app.session_state["elapsed"], app.session_state["stage"] = "done", state, 1.0, 5
    app.run()
    assert not app.exception
    page = html(app)
    assert "Market not covered" in page and "the United Arab Emirates is not covered" in page and "India (in)" in page
    assert len(app.tabs) == 0                                       # no empty Overview / Pay / Skills tabs for a market with no data


def test_theme_keeps_the_button_that_reopens_the_sidebar():
    theme = (Path(__file__).resolve().parents[1] / "app" / "theme.py").read_text(encoding="utf-8")
    hidden = [ln for ln in theme.splitlines() if "visibility:hidden" in ln or "display:none" in ln]
    assert not any('"stToolbar"' in ln or "stExpandSidebarButton" in ln for ln in hidden)


def test_outlook_card_with_no_postings_is_grey_and_says_not_enough_data():
    card = ui.outlook_card("Favourable", "Low", "r", no_data=True)
    assert "Not enough data" in card and "o-none" in card and "o-fav" not in card
    assert "default rating, Favourable" in card          # the saved brief still carries one of the three ratings


def test_headline_and_examples_hide_during_a_run_and_return_afterwards(app):
    submit(app, "Data Analyst, Bangalore")
    assert "Know the hiring market" not in html(app)
    assert not any(b.label in demo.EXAMPLES for b in app.button)
    click(app, "Approve")
    assert "Know the hiring market" not in html(app) and "Talent Market Scout" in html(app)
    click(app, "New analysis")
    assert "Know the hiring market" in html(app)
    assert all(example in [b.label for b in app.button] for example in demo.EXAMPLES)
