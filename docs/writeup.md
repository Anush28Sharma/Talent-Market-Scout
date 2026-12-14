# Talent Market Scout: write-up

**Results (the two runs in `samples/`):** 200 postings analysed (71 and 129), median stated pay ₹19.5 L (Bangalore) and $169,050 (Austin), 12 and 14 model calls, 64 s and 39 s per run.

## Architecture
A LangGraph `StateGraph` with a fixed backbone and model decisions at five points: clarity, planning, query choice, extraction, prose. Routing lives in conditional edges, never in nodes. The typed state is grouped as request, search, analysis and output; reducers merge parallel extraction batches and accumulate run notes. The core rule: **the model writes words, Python computes numbers.** Every figure is a `Fact` with an id, a confidence tag and the posting ids behind it. The model writes `{F3}` placeholders; a validator rejects raw digits and unknown, repeated or uncited facts, and returns the draft. After repeated failures a template is used, so a run always ends with a valid brief. Models are a free-tier chain (Gemini, then Groq); every Adzuna call goes through one cached, retried, budgeted client.

## Human in the loop
Two pauses use `interrupt()`: clarifying questions and search-plan review, resumed with `Command(resume=...)` on the same checkpointed thread. `ask_user` contains only the interrupt, because on resume the node re-runs from its first line and any model call before it would run twice. Rule checks (a bare "Engineer", "Texas", an unsupported country) run before the model. Clarifying is capped at two rounds; a vague answer ("idk") triggers one sharper question, then defaults are applied and logged. An unsupported country gets one question, then a "market not covered" brief.

## Failure modes
- **Skills are thin.** Adzuna gives about 500 characters per ad, mostly boilerplate: only 35% (Bangalore) and 41% (Austin) of postings name any skill. A trend needs 3+ postings and 10% share; below that, skills named in 2+ postings are labelled directional.
- **Relevance.** A plain title filter dropped real roles (Java Developer for Software Engineer). Titles are now keep, drop or uncertain, and only uncertain ones go to the model. Relevance override: the model cannot reject a title matching the role. Trade-off: a few borderline titles stay; run notes show the counts.
- **Removed signal.** Posting recency left the outlook: fetches are newest-first and capped, so it sat near 100% and wrongly triggered "Hard to fill".
- **Outlook is demand-side.** There is no supply data, and "Competitive" needs many distinct employers, rare in small samples.
- **Heuristics:** pay period is inferred from text and size; the digit check misses spelled-out numbers; no currency conversion.
- **Free quotas** (some models about 20 requests a day) can end a day's runs without a second key.

## What's next
A Postgres checkpointer; a candidate-supply signal; a second job source; full descriptions from a licensed source; live FX; an evaluation set of about 20 requests; async fetching.
