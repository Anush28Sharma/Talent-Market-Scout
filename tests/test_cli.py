import os

import pytest

from scout import cli


def test_collect_answer_for_a_clarify_pause_asks_every_question():
    asked = iter(["Mechanical", "Austin"])
    out = []
    answers = cli.collect_answer({"type": "clarify", "questions": ["Which?", "Where?"]}, lambda p: next(asked), out.append)
    assert answers == ["Mechanical", "Austin"] and any("Q1. Which?" in line for line in out)


def test_collect_answer_for_plan_review_enter_approves():
    out = []
    plan = {"title_variants": ["x"], "location": "Pune", "country_code": "in"}
    assert cli.collect_answer({"type": "plan_review", "plan": plan}, lambda p: "", out.append) == {"approve": True}
    assert any('"Pune"' in line for line in out)


def test_collect_answer_for_plan_review_edit_is_passed_through_as_json_or_text():
    payload = {"type": "plan_review", "plan": {}}
    assert cli.collect_answer(payload, lambda p: '{"target": 5}', lambda *_: None) == {"approve": True, "plan": {"target": 5}}
    assert cli.collect_answer(payload, lambda p: "oops", lambda *_: None) == {"approve": True, "plan": "oops"}


def test_collect_answer_rejects_an_unknown_pause_type():
    with pytest.raises(ValueError, match="unknown interrupt type"):
        cli.collect_answer({"type": "mystery"}, lambda p: "", lambda *_: None)


@pytest.fixture
def main_env(monkeypatch, tmp_path):
    """main() with the graph, the run and the output writer replaced; the prefs DB points at a temp file."""
    seen = {}
    monkeypatch.setattr(cli, "PREFS_DB", tmp_path / "prefs.sqlite")
    monkeypatch.setattr(cli, "build_graph", lambda store=None: seen.setdefault("store", store) or object())
    monkeypatch.setattr(cli, "write_run_outputs", lambda state, now: tmp_path / "runs" / "x")
    monkeypatch.delenv("ADZUNA_OFFLINE", raising=False)
    return seen


def test_main_passes_flags_to_run_and_prints_the_brief(monkeypatch, capsys, main_env):
    def fake_run(graph, text, **kw):
        main_env.update(text=text, **kw)
        return {"brief_markdown": "# the brief"}

    monkeypatch.setattr(cli, "run", fake_run)
    assert cli.main(["Data Analyst, Bangalore", "--auto-approve", "--offline"]) == 0

    assert main_env["auto_approve"] is True and main_env["text"] == "Data Analyst, Bangalore"
    assert os.environ["ADZUNA_OFFLINE"] == "1"
    out = capsys.readouterr().out
    assert "# the brief" in out and "Saved:" in out
    monkeypatch.delenv("ADZUNA_OFFLINE")


def test_main_defaults_are_online_and_not_auto_approved(monkeypatch, main_env):
    monkeypatch.setattr(cli, "run", lambda graph, text, **kw: main_env.update(kw) or {})
    cli.main(["x"])
    assert main_env["auto_approve"] is False and "ADZUNA_OFFLINE" not in os.environ


def test_main_uses_a_persistent_sqlite_store_for_preferences(monkeypatch, main_env, tmp_path):
    monkeypatch.setattr(cli, "run", lambda graph, text, **kw: {})
    cli.main(["x"])
    assert main_env["store"] is not None and (tmp_path / "prefs.sqlite").exists()
