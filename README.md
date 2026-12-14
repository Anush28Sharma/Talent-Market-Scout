# Talent Market Scout

Describe a role and a place ("Data Analyst, Bangalore"). An agent searches live job postings on
[Adzuna](https://developer.adzuna.com/), asks only the questions that would change the search, and returns an
**evidence-backed hiring-market brief**: demand, pay, the skills employers ask for, and a hiring outlook, as JSON and
Markdown. Every number in the brief is computed in Python from the postings and traces back to them.

Built with LangGraph (a `StateGraph`), LangChain chat models and structured output, Pydantic v2, and Streamlit.
It runs entirely on free tiers (Gemini, Groq, Adzuna).

**Live app:** https://talent-market-scout-12.streamlit.app/ (Demo mode works without keys; Live mode needs your own, locally).

> **Demo mode is not live data.** The Streamlit app opens in *Demo mode*: it runs the real pipeline on **recorded
> Adzuna postings** with a **scripted stand-in for the language model**. It needs no keys and uses no quota, and it
> only knows four sample requests. Switch to *Live* in the sidebar (or use the CLI) for fresh postings and real model output.

## What happens when you run it

1. **Understand.** The request is parsed. Cheap rule checks (a bare "Engineer", a whole state as the location, an
   unsupported country) run first; the model judges anything subtler. If something would change the search, the run
   **pauses** and asks (at most two rounds, then it proceeds with defaults it writes down as assumptions).
2. **Plan.** A search plan is drawn up (title variants, place, how many postings). You can approve or edit it (second pause).
3. **Search.** A tool-calling agent decides which Adzuna queries to run. If too few relevant postings come back, a
   router (not the model) decides to broaden, and the agent decides how.
4. **Analyse.** Postings are deduplicated and sorted by title into keep, drop or uncertain (role families such as Java Developer count for Software Engineer); the model decides only the uncertain ones. It reads them in batches of 25 for skills and seniority;
   Python computes pay (employer-stated only), employers, skills, confidence tags, and a rule-based outlook.
5. **Write.** A model writes prose using `{F3}`-style placeholders for numbers. A validator rejects any raw number or
   unknown fact and sends the draft back with the errors; after repeated failures a deterministic template is used.
   A run always ends with a valid brief.

If the requested country is not covered by Adzuna and the user does not choose another, the run ends with an explicit
**"market not covered"** brief instead of searching.

## Architecture

![The compiled graph](docs/graph.png)

The graph is a fixed backbone with model decisions at chosen points: clarity, planning, query choice, extraction, prose.
Routing is done by conditional edges in `routers.py`, never inside a node.

| Stage | Nodes | Notes |
|---|---|---|
| Understand | `load_prefs`, `intake`, `assess_clarity`, `ask_user`, `apply_answers` | `ask_user` contains only `interrupt()`; on resume LangGraph re-runs it from the first line |
| Plan | `plan_search`, `review_plan` | `review_plan` is the second pause, skipped with `--auto-approve` |
| Search | `search_agent`, `tools`, `count_tool_calls`, `collect`, `broaden` | max 2 tool calls per round; a deterministic ladder covers an agent that makes no call |
| Analyse | `extract_batch` (parallel via `Send`), `merge_skills`, `compute_stats`, `decide_outlook` | all arithmetic is in `src/scout/processing/` (pure, unit-tested) |
| Write | `write_brief`, `validate_brief`, `render`, `save_prefs` | retry with errors, then next model, then template |
| Edge | `market_not_covered` | unsupported country: no search, explicit brief |

Principles: **the model writes words, Python computes numbers**; every number is a `Fact` with an id, a confidence tag and
the posting ids behind it; Adzuna's own salary estimates are never used; every Adzuna call goes through one client with
a cache, retries and a per-run call budget.

## Setup

You need **Python 3.12 or newer**.

**Windows (PowerShell)**

```powershell
git clone https://github.com/Anush28Sharma/Talent-Market-Scout.git; cd Talent-Market-Scout
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

**macOS / Linux**

```bash
git clone https://github.com/Anush28Sharma/Talent-Market-Scout.git && cd Talent-Market-Scout
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

`pip install -e .` installs what the app needs; `".[dev]"` adds `pytest` and the LangGraph CLI for Studio.

### API keys (all free)

Edit `.env`. Never commit it (it is git-ignored).

| Variable | Where to get it | Needed for |
|---|---|---|
| `GOOGLE_API_KEY` | Google AI Studio (aistudio.google.com) | Gemini models (first in the chain) |
| `GROQ_API_KEY` | Groq console (console.groq.com) | `gpt-oss-120b` fallback |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | developer.adzuna.com | job postings |

At least one of the two model keys is required; having both gives a fallback when one hits its quota. Models are tried in
order (`config.MODEL_CHAIN`): `gemini-3.5-flash-lite`, `gemini-3.6-flash`, then Groq; a model without a key is skipped.
Free tiers are small (some Gemini models allowed only about 20 requests a day when this was written; Adzuna allows 250 calls a day), so a run is
designed to use few calls. Optional settings in `.env.example`: `ADZUNA_MAX_CALLS_PER_RUN`, `ADZUNA_OFFLINE=1`
(serve only cached Adzuna responses), `LLM_CACHE=1` (cache model responses in `.cache/llm.sqlite` while developing).

## Run it

**Command line**

```bash
python -m scout "Data Analyst, Bangalore"
python -m scout "Engineer, Texas"              # pauses to ask, then to review the plan
python -m scout "Data Analyst, Bangalore" --auto-approve     # skip the plan review
python -m scout "Data Analyst, Bangalore" --offline          # cached Adzuna responses only
```

It prints progress, the brief, and a table of model calls, and writes `runs/<timestamp>-<role-place>/` containing
`brief.json`, `brief.md`, `transcript.md` (questions and answers, plan, assumptions) and `postings.json` (the postings
behind the numbers, with an audit of what the relevance filters removed). Preferences such as currency persist in a local
SQLite store between runs. With missing keys it stops immediately with a message saying which to add.

**Sample output.** Two real runs are saved in `samples/`: [`01-data-analyst-bangalore`](samples/01-data-analyst-bangalore/brief.md) and [`02-engineer-texas`](samples/02-engineer-texas/brief.md) (the Texas run asked two clarifying questions first). Each folder has the brief (`brief.md`, `brief.json`), the questions and plan (`transcript.md`) and the postings behind every number (`postings.json`).

**Streamlit app**

```bash
streamlit run app/streamlit_app.py
```

A live stepper and activity log, the clarifying questions with one-click suggestions, an editable plan review, and the
brief in tabs (overview, pay and demand, skills, evidence, run notes) with JSON and Markdown downloads.
It starts in **Demo mode** (recorded data, scripted model, four sample requests: Data Analyst in Bangalore,
Software Engineer in Austin, Rust Developer in Pune, and "Engineer, Texas" which walks through the questions).
Choose **Live** in the sidebar to use your keys.

**LangGraph Studio**

```bash
langgraph dev
```

serves the graph (`langgraph.json` points at `src/scout/studio.py`) so you can watch it run node by node.

**Tests** (no keys, no network: fake models and recorded Adzuna responses)

```bash
pytest -q
```

## How to read a brief

- **Summary and insights** are prose written around facts. Each insight lists the facts it uses and carries a
  confidence tag and the number of postings behind it.
- **Confidence** is `High` with at least 30 observations that are consistent (for pay, the interquartile range is no more
  than 0.6 of the median; for a skill, at least 25% share), `Medium` from 10, otherwise `Low`. Small samples never read as High.
- **Pay** uses only employer-stated salaries, annualised from the period detected in the text (or the size of the number), with
  implausible values dropped and counted. A band (the middle half of salaries) needs at least four values; fewer gives a
  range at most. Adzuna's estimated salaries are excluded and counted.
- **Lead skills** are the top five by postings among skills named in at least 2 postings, each with a confidence tag. Below
  3 postings or 10% of those analysed they are labelled *directional*. Only if no skill reaches 2 postings does the brief say
  none were identified. Generic abilities (communication, data quality...) are never counted.
- **Employers.** If one employer has at least 25% of a real sample (10 or more postings), the brief calls that out; if
  employers are nearly all different it says hiring is spread.
- **Hiring outlook** (`Favourable`, `Competitive`, `Hard to fill`) is a fixed rule over demand signals: total matches, distinct
  employers, and the senior share when at least 10 levels are known covering half the postings. It measures posting demand, **not** how many candidates exist.
- **Run notes** show how many postings were fetched, deduplicated, kept by title and by the model's check (with the most common
  dropped titles), the searches run, the questions asked, assumptions, data caveats, API errors, and which model answered each step.
  The caveats list what to distrust.
- **`{F#}` in the JSON.** `facts` ids appear in each insight's `fact_ids`; `evidence_ids` are the postings behind them,
  all present in `postings.json`.

## Known limitations

- **Skills come from short excerpts.** Adzuna returns about 500 characters of each description, often company boilerplate, so
  only a minority of postings name any skill and niche skills are undercounted. Skills are not scraped from the full ad.
- **Posting age is an upper bound.** Searches fetch the newest postings first and cap the number, so "share posted this week"
  is high everywhere. It is reported with that caveat and is not used in the outlook.
- **The outlook is demand-side only.** There is no supply data, and "Competitive" needs many distinct employers, which a
  small sample rarely has.
- **A relevance override.** The model's per-posting relevance check cannot reject a posting whose title matches the
  requested role itself (it wrongly dropped real "Data Analyst" variants in testing). The cost: a few borderline titles
  (for example a GIS or technical business analyst) are kept. Every override is noted in the run notes.
- **Currency.** Pay is shown in the country's currency; there is no conversion (a different requested currency is logged,
  not converted).
- **Number words.** The validator rejects digits in model prose but cannot catch a number spelled out as a word.
- **Coverage and quotas.** Adzuna covers 19 markets. Free model quotas can run out mid-day; with only one model key
  there is no fallback.
- **Pay periods are detected heuristically** from text cues and the size of the figure, and can be wrong for unusual formats.
- Adzuna is an aggregator: duplicates can survive deduplication, and coverage differs by country.

## Project layout

```
langgraph.json            Studio entry (langgraph dev)
pyproject.toml  .env.example
app/                      Streamlit app: streamlit_app.py, components.py, theme.py
docs/                     graph.png, graph.mmd, writeup.md
scripts/                  export_graph.py, record_fixtures.py, check_models.py
src/scout/
  adzuna.py               the only Adzuna client: cache, retry, call budget, the search_jobs tool
  graph.py  routers.py    wiring and all routing decisions
  state.py  schemas.py    graph state and every Pydantic model
  nodes/                  intake, clarify, plan, search, extract, analyse, brief, memory, unsupported
  processing/             pure Python: dedupe, relevance, salary, skills, stats, confidence, outlook, facts
  llm.py  prompts.py      model chain with fallback, timing; all prompts
  briefing.py  render.py  validation, template fallback, brief assembly; placeholder substitution and Markdown
  demo.py                 Demo mode (scripted model + recorded data)
  cli.py  outputs.py      command line and the files written per run
tests/                    pytest suite and recorded Adzuna fixtures
runs/                     your run outputs (git-ignored)
```
