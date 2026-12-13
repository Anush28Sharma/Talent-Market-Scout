"""Constants shared across the package. Only the Adzuna-related ones exist so far."""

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
MAIN_MODEL = "google_genai:gemini-3.8-flash"
CHEAP_MODEL = "google_genai:gemini-3.5-flash-lite"  # extraction + fallback
