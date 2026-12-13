# Talent Market Scout: write-up

**Results (the two sample runs in `samples/`):** 2 runs, 200 postings analysed (71 and 129), median stated pay ₹19.5 L (Bangalore) and $169,050 (Austin), 12 and 14 model calls and 64 s and 39 s wall clock per run.

## Architecture
A LangGraph `StateGraph` with a fixed backbone and model decisions at five chosen points: clarity, planning, query choice, extraction, prose. Routing lives in conditional edges, never in nodes. Reducers merge the parallel extraction batches and the accumulating run notes. The core rule: **the model writes words, Python computes numbers.** Every figure is a `Fact` with an id, a confidence tag and the posting ids behind it. The model writes `{F3}` placeholders; a validator rejects raw digits, unknown ids, repeated or uncited facts, and sends the draft back; after repeated failures a deterministic template is used, so a run always ends with a valid brief. It runs on free tiers through a model chain (Gemini, then Groq); every Adzuna call goes through one cached, retried, budgeted client.

## Human in the loop
Two pauses use `interrupt()`: clarifying questions and search-plan review. `ask_user` contains only the interrupt, because on resume the node re-runs from its first line and any model call before it would run twice. Rule checks (a bare "Engineer", "Texas", an unsupported country) run before the model, and only questions that change the search are asked. Clarifying is capped at two rounds; a vague answer ("idk") triggers one sharper question, then defaults are applied and logged. An unsupported country gets a single question naming the supported markets, then an explicit "market not covered" brief.

## Failure modes
- **Skills are thin.** Adzuna gives about 500 characters per ad, mostly boilerplate: only 35% (Bangalore) and 41% (Austin) of postings name any skill. A skill is a trend only with 3+ postings and 10% share; below that, the top five skills with at least 2 postings are shown but labelled directional, and the brief says none identified only if no skill reaches 2.
- **Relevance.** A plain title filter wrongly dropped real roles (Java Developer, Salesforce Developer). Titles are now sorted three ways: keep (the role or a family member such as a language developer), drop (clearly another function) and uncertain, where only the model decides. It can never reject a keep. Trade-off: a few borderline titles stay. Counts and top dropped titles are in the run notes.
- **Removed signal.** Posting recency was dropped from the outlook: fetches are newest-first and capped, so it is near 100% everywhere and made "Hard to fill" fire wrongly.
- **Outlook is demand-side.** No supply data; "Competitive" needs many distinct employers, rare in small samples.
- **Heuristics and gaps:** pay period is inferred from text and magnitude; the digit check misses spelled-out numbers; no currency conversion; employer concentration is only reported for samples of 10+ postings.
- **Free quotas** (some models about 20 requests a day) can end a day's runs; the chain softens this only if a second key exists.

## What's next
A Postgres checkpointer; a candidate-supply signal such as apply data; a second job source to cross-check and widen coverage; full descriptions from a licensed source; live FX; an evaluation set of about 20 requests; async fetching.
