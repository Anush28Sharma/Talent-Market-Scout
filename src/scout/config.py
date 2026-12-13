"""Constants shared across the package, plus one-time loading of .env."""
from pathlib import Path

from dotenv import load_dotenv

from scout.skill_catalog import SKILL_CATALOG

# Load .env from the project root (not from the caller's folder, which is what a bare
# load_dotenv() searches). Values are never printed. Existing environment variables win.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# Adzuna's 19 supported markets (PLAN section 4).
SUPPORTED_COUNTRIES = frozenset(
    "gb us at au be br ca ch de es fr in it mx nl nz pl sg za".split()
)

COUNTRY_NAMES = {
    "gb": "United Kingdom", "us": "United States", "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil",
    "ca": "Canada", "ch": "Switzerland", "de": "Germany", "es": "Spain", "fr": "France", "in": "India", "it": "Italy",
    "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland", "sg": "Singapore", "za": "South Africa",
    # common markets Adzuna does not cover, so a request for one can be named properly
    "ae": "the United Arab Emirates", "ng": "Nigeria", "sa": "Saudi Arabia", "jp": "Japan", "cn": "China", "ke": "Kenya",
    "pk": "Pakistan", "bd": "Bangladesh", "ph": "the Philippines", "id": "Indonesia", "my": "Malaysia", "th": "Thailand",
    "vn": "Vietnam", "eg": "Egypt", "tr": "Turkey", "ru": "Russia", "kr": "South Korea", "il": "Israel", "qa": "Qatar",
}
# Cities and countries (lower-case) outside Adzuna's coverage, used when the model leaves the country blank.
KNOWN_UNSUPPORTED_PLACES = {
    "dubai": "ae", "abu dhabi": "ae", "sharjah": "ae", "uae": "ae", "united arab emirates": "ae",
    "lagos": "ng", "abuja": "ng", "nigeria": "ng", "riyadh": "sa", "jeddah": "sa", "saudi arabia": "sa",
    "tokyo": "jp", "osaka": "jp", "japan": "jp", "beijing": "cn", "shanghai": "cn", "china": "cn",
    "nairobi": "ke", "kenya": "ke", "karachi": "pk", "lahore": "pk", "islamabad": "pk", "pakistan": "pk",
    "dhaka": "bd", "bangladesh": "bd", "manila": "ph", "philippines": "ph", "jakarta": "id", "indonesia": "id",
    "kuala lumpur": "my", "malaysia": "my", "bangkok": "th", "thailand": "th", "hanoi": "vn", "ho chi minh city": "vn",
    "vietnam": "vn", "cairo": "eg", "egypt": "eg", "istanbul": "tr", "turkey": "tr", "moscow": "ru", "russia": "ru",
    "seoul": "kr", "south korea": "kr", "tel aviv": "il", "israel": "il", "doha": "qa", "qatar": "qa",
}


def country_name(code: str) -> str:
    return COUNTRY_NAMES.get((code or "").lower(), (code or "").upper())


def supported_markets_text() -> str:
    """'Australia (au), Austria (at), ...' for the 19 supported markets, alphabetical by name."""
    return ", ".join(f"{COUNTRY_NAMES[c]} ({c})" for c in sorted(SUPPORTED_COUNTRIES, key=lambda c: COUNTRY_NAMES[c]))


ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_PAGE_SIZE = 50          # results per page requested from the API
ADZUNA_MAX_PAGES = 5           # one tool call returns at most 250 postings
ADZUNA_MAX_RESULTS = ADZUNA_PAGE_SIZE * ADZUNA_MAX_PAGES

ADZUNA_CACHE_TTL_SECONDS = 24 * 60 * 60
ADZUNA_HTTP_TIMEOUT_SECONDS = 10.0
ADZUNA_RETRY_ATTEMPTS = 3      # waits of 1 s, 2 s between attempts
ADZUNA_DEFAULT_MAX_CALLS_PER_RUN = 20   # fetching 150-250 postings takes 3-5 calls per query

# LLMs: free tiers only. Everything goes through init_chat_model("provider:model"), so changing
# a model or provider is a change here. Each model has its own free quota; on 429 or any other
# error the chain moves straight to the next one. Models whose API key is not set are skipped.
MODEL_CHAIN = [
    "google_genai:gemini-3.5-flash-lite",
    "google_genai:gemini-3.6-flash",
    "groq:openai/gpt-oss-120b",
]
# Tier argument kept so some nodes can get a stronger chain later; both are the same for now.
TIER_CHAIN = {"cheap": MODEL_CHAIN, "main": MODEL_CHAIN}
PROVIDER_KEY_ENV = {"google_genai": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}
# A stalled API request must fail fast and move to the next model, never hang the run.
LLM_TIMEOUT_SECONDS = 20
# A 503 (overloaded) or a per-minute 429 is retried on the SAME model after these waits before falling back.
# A daily-quota 429 is never retried: waiting cannot help.
LLM_TRANSIENT_BACKOFF_SECONDS = (3, 8)
LLM_CACHE_PATH = Path(__file__).resolve().parents[2] / ".cache" / "llm.sqlite"  # used only if LLM_CACHE=1

# Graph limits (PLAN section 2).
MAX_CLARIFY_ROUNDS = 2
MAX_BROADEN_RETRIES = 2
MAX_TOOL_CALLS_PER_ROUND = 2  # fewer rounds = fewer LLM calls on the free tier
MIN_RELEVANT_POSTINGS = 30
BATCH_SIZE = 25  # postings per extract_batch call on Gemini
GROQ_EXTRACT_CHUNK = 12      # Groq has tight per-request token limits: smaller chunks...
GROQ_EXCERPT_CHARS = 400     # ...and shorter excerpts

# Clarity rule checks (PLAN section 4). Matching is on lowercase text.
SENIORITY_WORDS = frozenset({"senior", "junior", "lead", "principal", "staff", "sr", "jr", "entry", "level"})
# A role made only of these words (after dropping seniority words) is too generic to search.
# Maps to the default we assume when the user never gives a usable answer.
GENERIC_ROLE_DEFAULTS = {
    "engineer": "Software Engineer",
    "developer": "Software Developer",
    "analyst": "Data Analyst",
    "manager": "Project Manager",
    "consultant": "Business Consultant",
    "specialist": "Software Engineer",
    "executive": "Sales Executive",
    "associate": "Software Engineer",
    "officer": "Software Engineer",
    "administrator": "System Administrator",
}
# Countries and large regions: too broad to search as a "location".
BROAD_LOCATIONS = frozenset({
    "india", "usa", "us", "united states", "uk", "united kingdom", "england", "canada",
    "australia", "germany", "france", "texas", "california", "florida", "new york state",
    "maharashtra", "karnataka", "tamil nadu", "telangana", "delhi ncr", "ontario",
    "victoria", "new south wales", "queensland", "bavaria",
})
# City names that exist in several countries: ambiguous unless the user adds a country/state.
MULTI_COUNTRY_CITIES = frozenset({
    "hyderabad", "cambridge", "birmingham", "portland", "springfield", "london", "manchester",
    "melbourne", "perth", "richmond", "columbus", "aurora", "georgetown", "victoria", "kingston",
})
# Country names -> Adzuna code, so "Engineer, India" resolves even if the LLM leaves country null.
COUNTRY_NAME_TO_CODE = {
    "india": "in", "usa": "us", "us": "us", "united states": "us", "uk": "gb",
    "united kingdom": "gb", "england": "gb", "canada": "ca", "australia": "au",
    "germany": "de", "france": "fr", "singapore": "sg", "netherlands": "nl",
}
# Answers that mean "I don't know": the field stays unresolved and the loop moves on.
VAGUE_ANSWERS = frozenset({
    "", "idk", "i dont know", "i don't know", "dont know", "don't know", "not sure", "unsure",
    "whatever", "any", "anything", "either", "no idea", "dunno", "skip", "n/a", "na", "?",
})

# Skill canonicalisation uses an alias table + rapidfuzz only (no LLM call): fewer calls per run.
SKILL_FUZZY_THRESHOLD = 92

# Title relevance filter: a title containing one of these is dropped unless the role itself asks for it.
DEFAULT_TITLE_EXCLUSIONS = frozenset({"intern", "internship", "trainee", "apprentice"})
# What plan_search may exclude by default. Seniority words are never excluded unless the user asked.
DEFAULT_PLAN_EXCLUSIONS = ("intern", "trainee", "apprentice")
SENIORITY_EXCLUSION_WORDS = frozenset({"senior", "sr", "junior", "jr", "lead", "principal", "staff", "entry", "mid", "head"})

# ---------------------------------------------------------------- pay normalisation (PLAN section 6)
# Adzuna reports pay in the country's own currency.
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "nz": "NZD", "sg": "SGD",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR",
    "ch": "CHF", "pl": "PLN", "br": "BRL", "mx": "MXN", "za": "ZAR",
}
# Hours/days/weeks/months to a year.
PERIOD_FACTORS = {"hourly": 2080, "daily": 260, "weekly": 52, "monthly": 12, "annual": 1}
# Plausible ANNUAL pay per currency (low, high). Outside this the posting is dropped as an outlier
# and counted. Rough bounds chosen to catch period mistakes, not to judge salaries.
PLAUSIBLE_ANNUAL_PAY = {
    "INR": (100_000, 50_000_000), "USD": (15_000, 1_500_000), "GBP": (10_000, 1_000_000),
    "EUR": (10_000, 1_000_000), "AUD": (20_000, 1_000_000), "CAD": (20_000, 1_000_000),
    "NZD": (20_000, 800_000), "SGD": (15_000, 1_000_000), "CHF": (30_000, 1_500_000),
    "PLN": (20_000, 1_500_000), "BRL": (10_000, 2_000_000), "MXN": (30_000, 5_000_000),
    "ZAR": (30_000, 5_000_000),
}
# When the text gives no period cue, guess from the magnitude: a figure BELOW the threshold is
# read as that period. Heuristic and listed as an assumption (a monthly figure above its
# threshold would be misread as annual). Currencies not listed are assumed annual.
PERIOD_MAGNITUDE_RULES = {
    "USD": ("hourly", 200), "GBP": ("hourly", 150), "EUR": ("hourly", 150), "AUD": ("hourly", 200),
    "CAD": ("hourly", 200), "NZD": ("hourly", 200),
    "INR": ("monthly", 150_000), "ZAR": ("monthly", 100_000), "MXN": ("monthly", 100_000),
    "BRL": ("monthly", 30_000), "PLN": ("monthly", 40_000),
}
CURRENCY_SYMBOLS = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€"}

# ---------------------------------------------------------------- confidence + outlook (PLAN section 7)
CONF_HIGH_N = 30            # n at which a sample median is reasonably stable
CONF_MEDIUM_N = 10          # below this, one or two postings swing the result
PAY_IQR_RATIO_MAX = 0.6     # IQR / median above this = pay is all over the place
SKILL_SHARE_MIN = 0.25      # a skill share below this is noise, not a pattern
TOP_EMPLOYER_MIN_POSTINGS = 3
PAY_MIN_N_FOR_BAND = 4      # statistics.quantiles needs 4+ values; fewer = range only

OUTLOOK_HARD_SENIOR_SHARE = 0.5
OUTLOOK_HARD_MARKET_COUNT = 50
# Recency is NOT a rating signal: searches fetch the newest postings first, so posting age is biased.
# Seniority only counts when enough postings have a known seniority.
OUTLOOK_MIN_SENIORITY_KNOWN = 10   # also gates the seniority fact and insight
OUTLOOK_MIN_SENIORITY_COVERAGE = 0.5   # known / analysed
OUTLOOK_COMPETITIVE_MARKET_COUNT = 200
OUTLOOK_COMPETITIVE_EMPLOYERS = 20

# ---------------------------------------------------------------- demand stats
# Employer-name fragments that suggest a staffing agency or consultancy, so one recruiter posting
# 15 ads does not look like one big employer. 'consult' also catches IT consultancies: it is a flag, not a verdict.
STAFFING_KEYWORDS = ("consult", "staffing", "recruit", "solutions pvt", "manpower", "placement", "headhunt")
TOP_EMPLOYERS_SHOWN = 5

# ---------------------------------------------------------------- skills (alias table + rapidfuzz, no LLM)
# Lowercase alias -> canonical display name, derived from skill_catalog.SKILL_CATALOG (one source of truth).
SKILL_ALIASES = {
    alias.lstrip("=").lower(): canonical
    for canonical, aliases in SKILL_CATALOG.items() for alias in (canonical, *aliases)
}
SKILL_MIN_FUZZY_LEN = 5          # shorter names are only merged by the alias table (too easy to mismatch)
MAX_SKILLS_PER_POSTING = 15
MAX_SKILL_NAME_LEN = 40
TOP_SKILL_FACTS = 8              # skills that become facts the brief can cite
MAX_LEAD_SKILLS = 5

# ---------------------------------------------------------------- brief writing + validation
BRIEF_PRIMARY_ATTEMPTS = 2       # tries on the main model, errors fed back each time
BRIEF_FALLBACK_ATTEMPTS = 1      # then one try on the next model in the chain, then the template
SUMMARY_MIN_SENTENCES = 2
SUMMARY_MAX_SENTENCES = 3

# ---------------------------------------------------------------- skills: what counts as "in demand"
LEAD_SKILL_DIRECTIONAL_MIN = 2   # below the bar but in this many postings: shown, labelled 'directional'
LEAD_SKILL_MIN_POSTINGS = 3      # a skill must appear in at least this many analysed postings...
LEAD_SKILL_MIN_SHARE = 0.10      # ...and in at least this share of them, else it is not a trend

# ---------------------------------------------------------------- employer concentration / spread
CONCENTRATION_THRESHOLD = 0.25   # one employer with this share of analysed postings gets an insight + caveat
CONCENTRATION_MIN_POSTINGS = 10  # ...but only in a sample this big,
CONCENTRATION_MIN_TOP = 3        # ...and only if that employer posted at least this many
SPREAD_RATIO = 0.8               # distinct employers / postings at or above this = "spread across many employers"
SPREAD_MIN_POSTINGS = 10

# ---------------------------------------------------------------- relevance
# Three-way title filter: KEEP (the title is the role or one of its family: no model veto), DROP (nothing in
# common) and UNCERTAIN (shares the role's job noun but not its words: the model decides).
# A role is matched to a family only when the request IS that role ('software engineer'), never for a specialised
# one ('rust developer'). Patterns are regexes run case-insensitively on the title.
_LANG = (r"java|python|\.net|dotnet|c#|c\+\+|javascript|typescript|react|angular|vue|node(?:\.js)?|golang|ruby|php|kotlin|scala|rust"
         r"|salesforce|saleforce|apex|android|ios|mobile|web|application|mern|mean|api|cloud|platform")
ROLE_FAMILIES = [
    {
        "name": "software engineer",
        "roles": ["software engineer", "software developer", "software development engineer", "sde", "swe",
                  "backend engineer", "backend developer", "back end engineer", "back end developer",
                  "frontend engineer", "frontend developer", "front end engineer", "front end developer",
                  "full stack engineer", "full stack developer", "fullstack engineer", "fullstack developer",
                  "web developer", "application developer"],
        "patterns": [
            r"software (?:development |dev )?(?:engineer|developer)\b",
            r"(?:back ?end|front ?end|full ?stack)\s+(?:software\s+)?(?:engineer|developer)\b",
            r"\bsde\b|\bswe\b",
            rf"(?<![a-z0-9])(?:{_LANG})\s+(?:software\s+)?(?:engineer|developer)\b",
            r"engineering lead|tech(?:nical)? lead|technical leader|lead (?:software )?engineer\b"
            r"|(?:principal|staff) (?:software )?engineer\b",
        ],
        "not": r"manager|director|\bvp\b|vice president|head of|recruit",     # management titles are not the hire
        "heads": ["engineer", "developer", "programmer"],
    },
    {
        "name": "data analyst",
        "roles": ["data analyst", "business data analyst", "analytics analyst", "bi analyst", "reporting analyst",
                  "business intelligence analyst", "data operations analyst"],
        "patterns": [
            r"data analyst",
            r"(?:business data|data operations?|analytics?|bi|business intelligence|reporting|insights?)\s+analyst",
            r"analyst,?\s+(?:data|analytics|reporting|bi)\b",
            r"\bdata\b.*\banalyst\b|\banalyst\b.*\bdata\b",
        ],
        "not": r"scientist|manager|director|\bvp\b|vice president|head of",
        "heads": ["analyst"],
    },
]

# ---------------------------------------------------------------- fetch volume
PLAN_TARGET_DEFAULT = 150        # postings to fetch per query set (the plan's target)
PLAN_TARGET_MIN = 100            # plan_search may never ask for less

# Soft skills and generic phrases: never reported as skills, whether the matcher or the model produced them.
GENERIC_SKILL_STOPLIST = frozenset({
    "communication", "communication skills", "problem solving", "problem solving skills", "teamwork", "team work",
    "collaboration", "leadership", "critical thinking", "time management", "attention to detail", "analytical skills",
    "analytical thinking", "interpersonal skills", "stakeholder management", "stakeholder engagement",
    "requirements gathering", "project management", "data quality", "data governance", "data analysis",
    "data analytics", "reporting", "business intelligence", "problem-solving", "decision making", "adaptability",
    "creativity", "work ethic", "customer service", "presentation skills", "documentation", "research",
    "ai", "artificial intelligence", "analytics", "data", "technology", "software",
})
