"""Constants shared across the package, plus one-time loading of .env."""
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (not from the caller's folder, which is what a bare
# load_dotenv() searches). Values are never printed. Existing environment variables win.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# Adzuna's 19 supported markets (PLAN section 4).
SUPPORTED_COUNTRIES = frozenset(
    "gb us at au be br ca ch de es fr in it mx nl nz pl sg za".split()
)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_PAGE_SIZE = 50          # results per page requested from the API
ADZUNA_MAX_PAGES = 5           # one tool call returns at most 250 postings
ADZUNA_MAX_RESULTS = ADZUNA_PAGE_SIZE * ADZUNA_MAX_PAGES

ADZUNA_CACHE_TTL_SECONDS = 24 * 60 * 60
ADZUNA_HTTP_TIMEOUT_SECONDS = 10.0
ADZUNA_RETRY_ATTEMPTS = 3      # waits of 1 s, 2 s between attempts
ADZUNA_DEFAULT_MAX_CALLS_PER_RUN = 12

# LLMs. Everything goes through init_chat_model("provider:model"), so switching provider is
# a change to these two lines (e.g. "anthropic:claude-sonnet-5-5" / "anthropic:claude-haiku-5-5").
# Names come from the installed langchain-google-genai package; confirm they exist for your key.
# A stalled API request must fail fast (then retry, then fall back), never hang the run.
LLM_TIMEOUT_SECONDS = 20
MAIN_MODEL = "google_genai:gemini-3.8-flash"
# Cheap tier: intake, assess_clarity, apply_answers, extraction (fallback = MAIN_MODEL).
# Main tier: plan_search, search_agent, write_brief (fallback = CHEAP_MODEL).
CHEAP_MODEL = "google_genai:gemini-3.5-flash-lite"

# Graph limits (PLAN section 2).
MAX_CLARIFY_ROUNDS = 2
MAX_BROADEN_RETRIES = 2
MAX_TOOL_CALLS_PER_ROUND = 4
MIN_RELEVANT_POSTINGS = 30
BATCH_SIZE = 25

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
