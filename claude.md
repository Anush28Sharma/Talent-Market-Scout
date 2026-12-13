# Talent Market Scout Agent

LangGraph + LangChain agent: hiring request → clarifying pause (if needed) → Adzuna job search → evidence-backed market brief (JSON + Markdown).

**Full spec: `notes/PLAN.md`.** Read the relevant section before starting a milestone. `notes/` is gitignored and must never be committed, quoted into code comments, or copied into README/docs.

## Stack
- Python 3.11+, LangGraph 1.x `StateGraph`, `init_chat_model`, Pydantic v2, httpx, tenacity, rapidfuzz, pytest, Streamlit
- Models (set in `config.py`, always via `init_chat_model`): `google_genai:gemini-3.8-flash` (main), `google_genai:gemini-3.5-flash-lite` (extraction + fallback). Chosen for the free tier; switching back to Anthropic is a two-line change in `config.py`. Tests use fake LLMs, never real tokens.
- Dev machine is Windows: use PowerShell-compatible commands, `.venv\Scripts\activate`

## Hard rules
- Nodes that call `interrupt()` contain nothing else: no LLM or API calls, one `interrupt()` per run, never inside try/except, JSON-serialisable payloads only.
- Routing decisions live in conditional edges (`routers.py`), not inside nodes.
- All numbers are computed in `src/scout/processing/` (pure Python, unit-tested). LLMs never output numbers.
- LLM prose uses `{F#}` fact placeholders only; `validate_brief` rejects raw digits.
- Adzuna salaries with `salary_is_predicted == "1"` are never used in pay stats.
- Every Adzuna call goes through `src/scout/adzuna.py` (cache + retry + call budget). Never call httpx elsewhere. Never call the histogram or salary-history endpoints.
- Tool errors return as messages, never raise. A run must always end with a valid brief.
- Never read, print or commit `.env`. Secrets only via `.env` / `.env.example` placeholders.

## Working style
- One milestone per task. Small, meaningful commits (`feat(graph): ...`, `fix(salary): ...`).
- Write or update tests with every change to `processing/`; run `pytest -q` before finishing.
- After each milestone, summarise what changed and why in plain words, so the author can explain every line.
- If the installed library API differs from the plan, follow the installed version and note the difference.

## Commands
- Run: `python -m scout "Data Analyst, Bangalore"` (`--auto-approve`, `--offline`)
- UI: `streamlit run app/streamlit_app.py`
- Tests: `pytest -q`
- Graph studio: `langgraph dev`