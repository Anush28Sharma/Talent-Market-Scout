# Talent Market Scout Agent

LangGraph + LangChain agent: hiring request → clarifying pause (if needed) → Adzuna job search → evidence-backed market brief (JSON + Markdown).

**Full spec: `notes/PLAN.md`.** Read the relevant section before starting a milestone. `notes/` is gitignored and must never be committed, quoted into code comments, or copied into README/docs.

## Stack
- Python 3.11+, LangGraph 1.x `StateGraph`, `init_chat_model`, Pydantic v2, httpx, tenacity, rapidfuzz, pytest, Streamlit
- LLMs: **free tiers only, no paid APIs.** Fallback chain in `config.MODEL_CHAIN` (built in `llm.py` with `init_chat_model` + `with_fallbacks`): `gemini-3.5-flash-lite` → `gemini-3.7-flash` → `gemini-3.6-flash` → Groq `openai/gpt-oss-120b`. Any error (429 included) moves to the next model at once; models without an API key are skipped. Free daily quotas are small (Gemini Flash: 20 requests/day), so keep LLM calls per run low. `LLM_CACHE=1` caches responses in `.cache/llm.sqlite` for development. Tests use fake LLMs, never real calls.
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
- UI: `streamlit run app/streamlit_app.py` (opens in Demo mode: recorded data + scripted model, no keys or quota; switch to Live in the sidebar)
- Tests: `pytest -q`
- Graph studio: `langgraph dev`