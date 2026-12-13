"""The clarify loop: assess_clarity -> ask_user -> apply_answers -> assess_clarity.

assess_clarity: cheap deterministic rule checks first, then the LLM judges ambiguity and writes
questions. ask_user contains ONLY interrupt(): on resume LangGraph re-runs a node from its first
line, so any LLM/API call placed before interrupt() would run twice.
"""
import re
from dataclasses import dataclass

from langgraph.types import interrupt

from scout import config, llm, prompts
from scout.schemas import QA, ClarityAssessment, DefaultChoice, ParsedRequest

MAX_QUESTIONS = 3
CLARITY_TIER = "cheap"  # switch to "main" if Flash-Lite questions turn out worse


# ---------------------------------------------------------------- rule checks (pure)

@dataclass
class RuleIssue:
    code: str       # role_missing | role_generic | location_missing | location_broad | location_multi | country_unsupported
    text: str
    question: str
    default: DefaultChoice | None = None  # what to assume if the user never answers
    assumption: str = ""                  # logged when no default value exists


def _role_core(role: str) -> list[str]:
    words = re.findall(r"[a-z]+", role.lower())
    return [w for w in words if w not in config.SENIORITY_WORDS]


def rule_issues(req: ParsedRequest) -> list[RuleIssue]:
    issues: list[RuleIssue] = []

    role = (req.role or "").strip()
    if not role:
        issues.append(RuleIssue(
            "role_missing", "role is missing",
            "Which job title are you hiring for? (for example: Data Analyst, Software Engineer, Nurse)",
            assumption="No role was given, so the search may be too broad",
        ))
    else:
        core = _role_core(role)
        if core and all(w in config.GENERIC_ROLE_DEFAULTS for w in core):
            default = config.GENERIC_ROLE_DEFAULTS[core[-1]]
            issues.append(RuleIssue(
                "role_generic", f"role '{role}' is too generic",
                f"Which kind of '{role}' are you hiring? Please name the specific job title "
                f"(for example: {default}, Mechanical Engineer, Civil Engineer).",
                default=DefaultChoice(field="role", value=default),
            ))

    loc = (req.location or "").strip()
    key = loc.lower()
    if not loc:
        issues.append(RuleIssue(
            "location_missing", "location is missing",
            "Which city should we search in?",
            assumption="No location was given, so the search covers the whole country",
        ))
    elif "," not in loc and key in config.BROAD_LOCATIONS:
        issues.append(RuleIssue(
            "location_broad", f"location '{loc}' is a country or large region",
            f"'{loc}' is large. Which city or metro area inside it should we search?",
            assumption=f"No city was chosen, so the search covers all of {loc}",
        ))
    elif "," not in loc and key in config.MULTI_COUNTRY_CITIES:
        issues.append(RuleIssue(
            "location_multi", f"location '{loc}' exists in several countries",
            f"There is more than one '{loc}'. Which country (or state) do you mean?",
            assumption=f"'{loc}' was used as written; the country was not confirmed",
        ))

    code = (req.country_code or "").strip().lower()
    if code and code not in config.SUPPORTED_COUNTRIES:
        name = config.country_name(code)
        issues.append(RuleIssue(
            "country_unsupported", f"country '{code}' is not supported by Adzuna",
            f"We don't cover {name}; pick a supported market: {config.supported_markets_text()}",
            assumption=f"{name} is not covered by Adzuna, so no postings can be fetched",
        ))
    return issues


# ---------------------------------------------------------------- node: assess_clarity

def _apply_defaults(req: ParsedRequest, clarity: ClarityAssessment, issues: list[RuleIssue]):
    """Rounds are used up: fill unresolved fields with defaults and log each as an assumption."""
    defaults: dict[str, str] = {}
    for d in clarity.default_if_unanswered:
        if d.field in ParsedRequest.model_fields and d.value.strip():
            defaults[d.field] = d.value.strip()
    for i in issues:  # the rule default wins for fields a rule flagged
        if i.default is not None:
            defaults[i.default.field] = i.default.value

    assumptions: list[str] = []
    for field, value in defaults.items():
        assumptions.append(f"Assumed {field} '{value}' because it was not specified")
    for i in issues:
        field = i.code.split("_")[0]  # role_generic -> role, location_broad -> location
        if i.default is None and i.assumption and field not in defaults:  # no contradicting note
            assumptions.append(i.assumption)
    return req.model_copy(update=defaults), assumptions


def assess_clarity(state):
    req: ParsedRequest = state["request"]
    rounds = state.get("clarify_rounds", 0)
    issues = rule_issues(req)
    rule_questions = [i.question for i in issues]
    only_hard = any(i.code == "country_unsupported" for i in issues)

    llm_out: ClarityAssessment | None = None
    llm_note = ""
    if not only_hard:  # an unsupported country needs no LLM judgement
        qa = [(x.q, x.a) for x in state.get("qa_log", [])]
        try:
            llm_out = llm.run(ClarityAssessment, prompts.clarity_messages(
                req.model_dump_json(), [i.text for i in issues], qa),
                node="assess_clarity", tier=CLARITY_TIER)
        except Exception as e:  # noqa: BLE001 - fall back to the rules alone, but say so
            llm_out = None
            llm_note = f"LLM failed at assess_clarity ({type(e).__name__}: {str(e)[:150]}); used rule checks only"

    is_clear = not issues and (llm_out is None or llm_out.is_clear)
    if is_clear:
        out = {"clarity": ClarityAssessment(is_clear=True)}
        if llm_note:  # the LLM failed but the rules found nothing wrong: still say so
            out["assumptions"] = [llm_note]
        return out

    questions = [] if only_hard else list(llm_out.questions if llm_out else [])
    if issues and not questions:
        questions = rule_questions
    if only_hard:   # an unsupported market makes every other question moot: ask about the market alone
        questions = [i.question for i in issues if i.code == "country_unsupported"]
    questions = questions[:MAX_QUESTIONS] or ["Could you describe the role and the city you want to hire in?"]
    clarity = ClarityAssessment(
        is_clear=False,
        issues=[i.text for i in issues] + (llm_out.issues if llm_out else []),
        questions=questions,
        default_if_unanswered=llm_out.default_if_unanswered if llm_out else [],
    )

    out: dict = {"clarity": clarity}
    if llm_note:
        out["assumptions"] = [llm_note]
    if rounds >= config.MAX_CLARIFY_ROUNDS:
        new_req, assumptions = _apply_defaults(req, clarity, issues)
        out["request"] = new_req
        out["assumptions"] = out.get("assumptions", []) + assumptions
    return out


# ---------------------------------------------------------------- node: ask_user

def normalise_answers(raw, questions: list[str]) -> list[str]:
    """Resume value -> one answer string per question. Pure; accepts list, dict or str."""
    if isinstance(raw, dict):
        answers = [str(raw.get(q, "")) for q in questions]
    elif isinstance(raw, (list, tuple)):
        answers = [str(a) for a in raw]
    elif raw is None:
        answers = []
    else:
        answers = [str(raw)]
    answers += [""] * (len(questions) - len(answers))
    return answers[: len(questions)]


def ask_user(state):
    questions = list(state["clarity"].questions)
    answers = interrupt({"type": "clarify", "questions": questions})
    return {
        "qa_log": [QA(q=q, a=a) for q, a in zip(questions, normalise_answers(answers, questions))],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }


# ---------------------------------------------------------------- node: apply_answers

def is_vague(answer: str) -> bool:
    return re.sub(r"[^a-z0-9' ?/]", "", answer.lower()).strip() in config.VAGUE_ANSWERS


def apply_answers(state):
    n = len(state["clarity"].questions)
    latest = state.get("qa_log", [])[-n:]
    useful = [(x.q, x.a) for x in latest if not is_vague(x.a)]
    if not useful:
        return {}  # nothing usable: the request stays as it was and assess_clarity asks again
    req: ParsedRequest = state["request"]
    try:
        merged = llm.run(ParsedRequest, prompts.apply_answers_messages(req.model_dump_json(), useful),
                         node="apply_answers", tier="cheap")
    except Exception as e:  # noqa: BLE001
        return {"assumptions": [f"Could not merge the answers ({type(e).__name__}: {str(e)[:150]}); request left unchanged"]}
    if merged.country_code:
        merged = merged.model_copy(update={"country_code": merged.country_code.strip().lower()})
    return {"request": merged}
