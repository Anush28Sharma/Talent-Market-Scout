"""Unsupported-market routing, LangGraph Studio config, the graph image and the docs' basic promises."""
import json
import re
from pathlib import Path

import pytest

from scout import config
from scout.nodes.intake import intake
from scout.nodes.unsupported import market_not_covered
from scout.routers import route_after_clarity, unsupported_market
from scout.schemas import ClarityAssessment, MarketBrief, ParsedRequest
from scout.studio import graph as studio_graph

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- unsupported market

def state(code, rounds, clear=False):
    return {"clarity": ClarityAssessment(is_clear=clear), "clarify_rounds": rounds,
            "request": ParsedRequest(role="Nurse", location="x", country_code=code)}


@pytest.mark.parametrize("code,rounds,expected", [
    ("ae", 0, "ask_user"), ("ae", 1, "ask_user"),                       # still has questions left: ask
    ("ae", 2, "market_not_covered"), ("AE", 3, "market_not_covered"),   # out of rounds and unsupported: explicit end
    ("in", 2, "plan_search"), (None, 2, "plan_search"), ("", 2, "plan_search"),   # supported or unknown: carry on
])
def test_route_after_clarity_ends_unsupported_markets(code, rounds, expected):
    assert route_after_clarity(state(code, rounds)) == expected


def test_a_clear_request_never_routes_to_not_covered():
    assert route_after_clarity(state("in", 0, clear=True)) == "plan_search"


def test_unsupported_market_helper_tolerates_a_missing_request():
    assert unsupported_market({}) is False


@pytest.mark.parametrize("location,code", [("Dubai", "ae"), ("lagos", "ng"), ("Tokyo, Japan", "jp"), ("Abu Dhabi", "ae"), ("Doha", "qa")])
def test_intake_recognises_well_known_unsupported_places(fake, location, code):
    fake.script(ParsedRequest, ParsedRequest(role="Engineer", location=location))
    assert intake({"raw_request": f"Engineer, {location}"})["request"].country_code == code


def test_intake_does_not_override_a_country_the_model_gave(fake):
    fake.script(ParsedRequest, ParsedRequest(role="Engineer", location="Dubai", country_code="in"))
    assert intake({"raw_request": "x"})["request"].country_code == "in"


def test_there_are_19_supported_markets_each_with_a_name():
    assert len(config.SUPPORTED_COUNTRIES) == 19 and all(c in config.COUNTRY_NAMES for c in config.SUPPORTED_COUNTRIES)
    text = config.supported_markets_text()
    assert text.count("(") == 19 and text.startswith("Australia (au)") and text.endswith("United States (us)")
    assert config.country_name("ae") == "the United Arab Emirates" and config.country_name("zz") == "ZZ"


def test_market_not_covered_builds_a_valid_explicit_brief_without_calling_anything():
    out = market_not_covered({"request": ParsedRequest(role="data analyst", location="Lagos", country_code="ng"),
                              "qa_log": [], "assumptions": ["Nigeria is not covered by Adzuna, so no postings can be fetched"]})
    brief = MarketBrief.model_validate(out["brief"].model_dump())
    assert out["market_covered"] is False and brief.role == "Data Analyst" and brief.location == "Lagos"
    assert brief.hiring_outlook.rating == "Not assessed" and brief.hiring_outlook.confidence == "Low"
    assert "Nigeria is not covered" in brief.summary and "India (in)" in brief.recommendations.rationale
    assert len(brief.insights) == 3 and all(i.fact_ids for i in brief.insights)
    assert out["stats"].n_fetched == 0 and [f.id for f in out["facts"]] == ["F1", "F2"]


# ---------------------------------------------------------------- Studio and the graph image

def test_langgraph_json_points_at_a_real_graph():
    cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    path, attr = cfg["graphs"]["scout"].split(":")
    assert (ROOT / path).is_file() and attr == "graph" and cfg["dependencies"] == ["."] and cfg["env"] == ".env"
    assert cfg["python_version"] == "3.12"


def test_the_studio_graph_has_no_checkpointer_of_its_own_and_the_same_nodes():
    from scout.graph import build_graph
    assert studio_graph.checkpointer is None
    assert set(studio_graph.get_graph().nodes) == set(build_graph().get_graph().nodes)
    assert "market_not_covered" in studio_graph.get_graph().nodes


def test_the_graph_image_is_a_png():
    png = (ROOT / "docs" / "graph.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20_000


def test_the_graph_exporter_prefers_local_rendering_and_says_when_it_falls_back():
    src = (ROOT / "scripts" / "export_graph.py").read_text(encoding="utf-8")
    assert "PYPPETEER" in src and "falling back to mermaid.ink" in src and src.index("PYPPETEER") < src.index("MermaidDrawMethod.API")


# ---------------------------------------------------------------- docs

README = (ROOT / "README.md").read_text(encoding="utf-8")
WRITEUP = (ROOT / "docs" / "writeup.md").read_text(encoding="utf-8")


def test_python_version_is_consistent_everywhere():
    assert 'requires-python = ">=3.12"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Python 3.12 or newer" in README


@pytest.mark.parametrize("needle", [
    "Demo mode is not live data", "recorded", "scripted", "docs/graph.png", "GOOGLE_API_KEY", "GROQ_API_KEY",
    "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "python -m scout", "streamlit run app/streamlit_app.py", "langgraph dev",
    "--offline", "--auto-approve", "market not covered", "Known limitations", "Project layout", "How to read a brief",
    ".venv\\Scripts\\Activate.ps1", "source .venv/bin/activate", "pip install -e",
])
def test_readme_covers_what_it_promises(needle):
    assert needle in README


def test_readme_mentions_the_known_limitations():
    for topic in ("excerpts", "upper bound", "demand-side", "relevance override", "Currency", "spelled out", "quotas"):
        assert topic.lower() in README.lower(), topic


def test_readme_images_and_links_exist():
    for target in re.findall(r"\]\((docs/[^)]+)\)", README):
        assert (ROOT / target).is_file(), target


def test_the_writeup_fits_one_page_and_keeps_placeholders_for_the_final_numbers():
    words = len(re.sub(r"[#*`|-]", " ", WRITEUP).split())
    assert words <= 500, words
    for h in ("## Architecture", "## Human in the loop", "## Failure modes", "## What's next"):
        assert h in WRITEUP
    assert set(re.findall(r"\{\{(\w+)\}\}", WRITEUP)) == {"N_SAMPLE_RUNS", "N_POSTINGS", "MEDIAN_PAY", "CALLS_PER_RUN", "RUNTIME_S", "SKILLS_COVERAGE"}
    for honest in ("Relevance override", "Removed signal", "Trade-off"):
        assert honest in WRITEUP


def test_docs_do_not_copy_from_the_private_notes():
    private = ROOT / "notes" / "PLAN.md"
    if private.exists():
        text = private.read_text(encoding="utf-8")
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 60]
        for doc in (README, WRITEUP):
            assert not [ln for ln in lines if ln in doc]
    assert "notes/" not in README and "Joveo" not in README + WRITEUP
