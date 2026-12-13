"""All Pydantic models (PLAN sections 3, 4, 8).

Models the LLM fills in carry `Field(description=...)`: the model sees those strings.
Numbers in the brief never come from the LLM; Python fills them after validation.
"""
from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]


# ---------------------------------------------------------------- Adzuna data

class Posting(BaseModel):
    """One Adzuna search result, flattened. `description` is Adzuna's truncated excerpt."""

    id: str
    title: str
    company: str = ""
    location: str = ""
    description: str = ""
    created: str | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    # Adzuna sends "0"/"1" (sometimes an int). Kept as a string; "1" means Adzuna's own estimate.
    salary_is_predicted: str | None = None
    contract_type: str | None = None
    contract_time: str | None = None
    category: str | None = None

    @property
    def salary_disclosed(self) -> bool:
        """True only for employer-stated pay. Predicted salaries never count."""
        if self.salary_is_predicted == "1":
            return False
        return self.salary_min is not None or self.salary_max is not None


class SearchRecord(BaseModel):
    """One search_jobs call, for the run notes."""

    query: str
    where: str
    country: str
    max_days_old: int
    returned: int = 0
    error: str | None = None


# ---------------------------------------------------------------- understanding the request

class ParsedRequest(BaseModel):
    """The hiring request, structured. Unknown fields stay null: never guess."""

    role: str | None = Field(None, description="Job title being hired, e.g. 'Data Analyst'. Null if not stated.")
    location: str | None = Field(None, description="City or region as stated. Null if not stated.")
    country_code: str | None = Field(None, description="2-letter lowercase country code of the location, e.g. 'in'. Null if unsure.")
    seniority: str | None = Field(None, description="junior, mid or senior, only if the user said so.")
    work_mode: Literal["onsite", "hybrid", "remote"] | None = Field(None, description="Only if the user said so.")
    currency: str | None = Field(None, description="3-letter currency code only if the user asked for one, e.g. 'USD'.")
    pay_period: Literal["annual", "monthly"] | None = Field(None, description="Only if the user asked for one.")


class DefaultChoice(BaseModel):
    field: str = Field(description="ParsedRequest field name this default applies to, e.g. 'role'.")
    value: str = Field(description="Value to assume if the user does not answer.")


class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if the search can run as is. Ask only about things that change the search.")
    issues: list[str] = Field(default_factory=list, description="Short issue labels, e.g. 'role field ambiguous'.")
    questions: list[str] = Field(default_factory=list, max_length=3, description="At most 3 targeted questions, each offering options.")
    # A list of pairs rather than dict[str, str]: Gemini structured output handles it more reliably.
    default_if_unanswered: list[DefaultChoice] = Field(default_factory=list, description="Defaults used once clarify rounds run out.")


class QA(BaseModel):
    q: str
    a: str


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=4, description="2-4 job title phrasings to search, most direct first.")
    location: str = Field(description="City or region to search.")
    country_code: str = Field(description="2-letter lowercase Adzuna country code.")
    distance_km: int | None = Field(None, description="Search radius around the location, if useful.")
    max_days_old: int = Field(30, description="Only postings newer than this many days.")
    target: int = Field(150, description="How many postings to fetch (150 to 250). Never below 100.")
    exclusions: list[str] = Field(default_factory=list, description="Words to exclude, e.g. 'intern'.")


# ---------------------------------------------------------------- analysis

class PostingExtraction(BaseModel):
    posting_id: str = Field(description="The id of the posting exactly as given.")
    is_relevant: bool = Field(description="True if the posting is really for the requested role.")
    skills: list[str] = Field(default_factory=list, description="Tools, technologies and named competencies stated in the text. Do not infer skills that are not written.")
    seniority: Literal["junior", "mid", "senior", "unknown"] = "unknown"
    remote: bool | None = Field(None, description="True/False only if the text says so; else null.")


class ExtractionBatch(BaseModel):
    extractions: list[PostingExtraction]


class Fact(BaseModel):
    """A number computed by Python. The brief can reference only these, as {F#}."""

    id: str                                  # "F3"
    label: str                               # "median_annual_pay"
    value: float | int | str | None = None
    display: str                             # "₹12.5 L"
    n: int | None = None                     # observations behind it
    confidence: Confidence | None = None
    evidence_ids: list[str] = Field(default_factory=list)  # posting ids
    directional: bool = False                # a skill below the 'in demand' bar, shown but labelled directional


class EmployerCount(BaseModel):
    name: str                     # normalised employer name (lower-case key)
    label: str = ""               # the most common original spelling ('IBM'), for display
    count: int
    staffing: bool = False        # looks like a staffing agency / consultancy


class MarketStats(BaseModel):
    """Counts and aggregates computed by processing/. Every brief number traces to one of these."""

    # funnel
    n_fetched: int = 0
    n_deduped: int = 0
    n_relevant: int = 0           # passed the title filter
    n_analysed: int = 0           # relevant AND not rejected by the LLM extraction check
    market_count: int | None = None   # Adzuna's total matches for the primary query (loose matching)
    # pay (employer-stated only; predicted salaries never count)
    currency: str = ""
    pay_disclosed: int = 0        # analysed postings with employer-stated pay
    pay_disclosure: float | None = None   # pay_disclosed / n_analysed
    pay_predicted_excluded: int = 0
    pay_outliers_dropped: int = 0
    pay_n: int = 0                # postings actually used in the pay statistics
    pay_median: float | None = None
    pay_q1: float | None = None
    pay_q3: float | None = None
    pay_min: float | None = None
    pay_max: float | None = None
    # demand
    n_dated: int = 0              # analysed postings with a usable posted date
    velocity_7d: float | None = None      # share posted within 7 days
    share_14d: float | None = None
    median_age_days: float | None = None
    distinct_employers: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    top5_concentration: float | None = None
    staffing_share: float | None = None
    top_employer_name: str | None = None          # original spelling
    top_employer_count: int = 0
    top_employer_share: float | None = None       # top employer's postings / ALL analysed postings
    employer_spread: float | None = None          # distinct employers / postings with an employer
    # skills
    n_with_skills: int = 0                        # analysed postings with at least one identified skill
    skills_coverage: float | None = None
    # audit: what the two relevance filters removed
    n_title_keep: int = 0                         # title is the role or in its family (no model veto)
    n_title_uncertain: int = 0                    # the model decided these
    n_dropped_title: int = 0
    n_dropped_llm: int = 0                        # uncertain postings the model rejected
    whole_market_fetched: bool = False            # every posting Adzuna lists for the query was fetched
    top_dropped_titles: list[str] = Field(default_factory=list)   # "Title xN (stage)", top 10
    # mix (from extractions when present; otherwise counted as unknown)
    seniority_mix: dict[str, int] = Field(default_factory=dict)
    n_seniority_known: int = 0
    senior_share: float | None = None     # among postings with a known seniority
    n_remote_known: int = 0
    remote_share: float | None = None     # among postings where remote is stated
    contract_mix: dict[str, int] = Field(default_factory=dict)


class OutlookDecision(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    signals: dict[str, float | int | None] = Field(default_factory=dict)
    reason_fact_ids: list[str] = Field(default_factory=list)   # facts the one-line reason may cite
    confidence: Confidence = "Low"


# ---------------------------------------------------------------- the brief

class InsightDraft(BaseModel):
    """What the LLM writes."""

    dimension: Literal["demand", "compensation", "skills", "other"]
    statement: str = Field(description="One sentence. Numbers ONLY as {F#} placeholders. Never write digits.")
    fact_ids: list[str] = Field(min_length=1, description="Ids of the facts this sentence uses, e.g. ['F3'].")


class Insight(InsightDraft):
    """Draft plus fields Python fills after validation, never the LLM."""

    confidence: Confidence | None = None
    postings_count: int | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class BriefDraft(BaseModel):
    """The only thing the LLM produces for the brief."""

    summary: str = Field(description="2-3 sentences. Numbers ONLY as {F#} placeholders.")
    insights: list[InsightDraft] = Field(min_length=3, max_length=8)
    rationale: str = Field(description="Why this job title and these lead skills. No digits; use {F#}.")
    outlook_reason: str = Field(description="One line explaining the hiring outlook. No digits; use {F#}.")


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["annual", "monthly"]
    basis: str                                # "IQR of 41 disclosed postings"
    confidence: Confidence | None = None      # how far to trust the band (sample size and spread)
    n: int = 0                                # postings with usable stated pay behind it


class LeadSkill(BaseModel):
    name: str
    postings: int                             # analysed postings that name it
    share: float
    confidence: Confidence
    directional: bool = False                 # below the "in demand" bar (3 postings and 10%): a hint, not a trend


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None = None     # None, with a reason in rationale, when n < 4
    lead_skills: list[str] = Field(default_factory=list, max_length=6)       # names, strongest first
    lead_skill_details: list[LeadSkill] = Field(default_factory=list, max_length=6)
    rationale: str


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill", "Not assessed"]   # "Not assessed": market not covered
    reason: str
    confidence: Confidence


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    searches: list[SearchRecord] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_deduped: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    postings_title_keep: int = 0
    postings_title_uncertain: int = 0
    postings_uncertain_kept: int = 0
    postings_dropped_title_filter: int = 0
    postings_dropped_llm_check: int = 0
    top_dropped_titles: list[str] = Field(default_factory=list)
    pay_disclosed: int = 0
    pay_predicted_excluded: int = 0
    retries_used: int = 0
    api_errors: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_caveats: list[str] = Field(default_factory=list)
    models: dict[str, str] = Field(default_factory=dict)
    generated_at: str = ""


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight] = Field(min_length=3, max_length=8)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
