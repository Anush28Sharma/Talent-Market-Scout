"""The graph state (PLAN section 3). Read this before touching any node.

Reducers: fields marked Annotated[..., operator.add] accumulate across loops (run notes) or
across parallel Send branches (`extractions`: without a reducer N branches writing in the same
step raise InvalidUpdateError). Plain fields are overwritten by the last writer.
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import (
    QA,
    BriefDraft,
    ClarityAssessment,
    Fact,
    MarketBrief,
    MarketStats,
    OutlookDecision,
    ParsedRequest,
    Posting,
    PostingExtraction,
    SearchPlan,
    SearchRecord,
)


class AgentState(TypedDict, total=False):
    # Input
    raw_request: str                    # what the user typed
    auto_approve: bool                  # skip the plan-review pause (CLI --auto-approve)
    user_id: str                        # Store namespace key
    prefs: dict                         # loaded from Store (currency, pay_period)

    # Understanding the request
    request: ParsedRequest
    clarity: ClarityAssessment
    clarify_rounds: int                 # caps the clarify loop
    qa_log: Annotated[list[QA], operator.add]          # every question and answer, for run notes
    assumptions: Annotated[list[str], operator.add]    # defaults the agent chose, for run notes

    # Search
    plan: SearchPlan
    plan_approved: bool
    messages: Annotated[list[AnyMessage], add_messages]  # search agent's tool loop only
    search_round: int                   # 0 = first search; 1-2 = broaden retries
    tool_calls_this_round: int          # quota guard
    searches_run: Annotated[list[SearchRecord], operator.add]
    market_count: int | None            # Adzuna's total 'count' for the primary query (demand signal)
    postings: list[Posting]             # deduped, title-relevant (overwritten by each collect)
    n_fetched: int                      # raw postings across all searches (before dedupe)
    n_deduped: int                      # after dedupe, before the relevance filter
    dropped_titles: list[str]           # titles the title filter removed (audit trail)
    uncertain_ids: list[str]            # postings the title filter could not decide: the model rules on these
    n_title_keep: int                   # postings whose title is the role or in its family
    api_errors: Annotated[list[str], operator.add]

    # Analysis
    extractions: Annotated[list[PostingExtraction], operator.add]  # fan-in target for Send
    skill_counts: dict[str, list[str]]  # canonical skill -> posting ids (count = len)
    stats: MarketStats
    facts: list[Fact]
    outlook: OutlookDecision

    llm_models: dict                    # node -> model(s) that answered; copied into RunNotes.models

    market_covered: bool                # False when the request ended in 'market not covered'

    # Output
    brief_draft: BriefDraft | None      # the LLM's latest draft (words and {F#} placeholders only)
    brief_attempts: int                 # LLM attempts at the draft so far
    validation_errors: list[str]
    brief: MarketBrief
    brief_json: dict
    brief_markdown: str
