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

# LLMs: free tiers only. Everything goes through init_chat_model("provider:model"), so changing
# a model or provider is a change here. Each model has its own free quota; on 429 or any other
# error the chain moves straight to the next one. Models whose API key is not set are skipped.
MODEL_CHAIN = [
    "google_genai:gemini-3.5-flash-lite",
    "google_genai:gemini-3.7-flash",
    "google_genai:gemini-3.6-flash",
    "groq:openai/gpt-oss-120b",
]
# Tier argument kept so some nodes can get a stronger chain later; both are the same for now.
TIER_CHAIN = {"cheap": MODEL_CHAIN, "main": MODEL_CHAIN}
PROVIDER_KEY_ENV = {"google_genai": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}
# A stalled API request must fail fast and move to the next model, never hang the run.
LLM_TIMEOUT_SECONDS = 20
LLM_CACHE_PATH = Path(__file__).resolve().parents[2] / ".cache" / "llm.sqlite"  # used only if LLM_CACHE=1

# Graph limits (PLAN section 2).
MAX_CLARIFY_ROUNDS = 2
MAX_BROADEN_RETRIES = 2
MAX_TOOL_CALLS_PER_ROUND = 2  # fewer rounds = fewer LLM calls on the free tier
MIN_RELEVANT_POSTINGS = 30
BATCH_SIZE = 50  # postings per extract_batch call; fewer, bigger calls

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
DEFAULT_TITLE_EXCLUSIONS = frozenset({
    "intern", "internship", "trainee", "trainer", "apprentice", "sales", "telecaller", "recruiter",
})
