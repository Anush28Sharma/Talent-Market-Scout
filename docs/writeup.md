# Talent Market Scout: write-up

**Results (fill after the final sample runs):** {{N_SAMPLE_RUNS}} runs, {{N_POSTINGS}} postings analysed, median stated pay {{MEDIAN_PAY}}, {{CALLS_PER_RUN}} model calls and {{RUNTIME_S}} s per run.

## Architecture
A LangGraph `StateGraph` with a fixed backbone and model decisions at five chosen points: clarity, planning, query choice, extraction, prose. Routing lives in conditional edges, never in nodes. Reducers merge the parallel extraction batches and the accumulating run notes. The core rule: **the model writes words, Python computes numbers.** Every figure is a `Fact` with an id, a confidence tag and the posting ids behind it. The model writes `{F3}` placeholders; a validator rejects raw digits, unknown ids, repeated or uncited facts, and sends the draft back; after repeated failures a deterministic template is used, so a run always ends with a valid brief. It runs on free tiers through a model chain (Gemini, then Groq); every Adzuna call goes through one cached, retried, budgeted client.

## Human in the loop
Two pauses use `interrupt()`: clarifying questions and search-plan review. `ask_user` contains only the interrupt, because on resume the node re-runs from its first line and any model call before it would run twice. Rule checks (a bare "Engineer", "Texas", an unsupported country) run before the model, and only questions that change the search are asked. Clarifying is capped at two rounds; a vague answer ("idk") triggers one sharper question, then defaults are applied and logged. An unsupported country gets a single question naming the supported markets, then an explicit "market not covered" brief.

## Failure modes
- **Skills are thin.** Adzuna gives about 500 characters per ad, mostly boilerplate: in {{SKILLS_COVERAGE}} of postings any skill is named. A skill counts as in demand only with 3+ postings and 10% share; otherwise the brief says none stands out.
- **Relevance override.** The model's check wrongly rejected real "Data Analyst" variants, so it can no longer reject a title that matches the requested role. Trade-off: a few borderline titles stay. Each override is logged.
- **Removed signal.** Posting recency was dropped from the outlook: fetches are newest-first and capped, so it is near 100% everywhere and made "Hard to fill" fire wrongly.
- **Outlook is demand-side.** No supply data; "Competitive" needs many distinct employers, rare in small samples.
- **Heuristics and gaps:** pay period is inferred from text and magnitude; the digit check misses spelled-out numbers; no currency conversion; employer concentration is only reported for samples of 10+ postings.
- **Free quotas** (some models about 20 requests a day) can end a day's runs; the chain softens this only if a second key exists.

## What's next
A Postgres checkpointer; a candidate-supply signal such as apply data; a second job source to cross-check and widen coverage; full descriptions from a licensed source; live FX; an evaluation set of about 20 requests; async fetching.
