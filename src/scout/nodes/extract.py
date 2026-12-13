"""extract_batch (runs once per Send batch, in parallel) and merge_skills (fan-in)."""
from scout import config, llm, prompts
from scout.processing.skills import build_skill_counts, clean_extractions
from scout.processing.stats import analysed_postings
from scout.schemas import ExtractionBatch

# (providers, postings per call, excerpt length). Gemini first with whole batches; if every Gemini model fails,
# Groq gets small chunks with trimmed excerpts because its per-request token limits are tight.
PROVIDER_PLANS = [
    (("google_genai",), config.BATCH_SIZE, None),
    (("groq",), config.GROQ_EXTRACT_CHUNK, config.GROQ_EXCERPT_CHARS),
]


def _chunks(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def _extract(batch: list, role: str):
    """All extractions for `batch`, trying each provider plan in turn. Raises the last error if none works."""
    last: Exception | None = None
    for providers, size, max_chars in PROVIDER_PLANS:
        try:
            out = []
            for chunk in _chunks(batch, size):
                out += llm.run(ExtractionBatch, prompts.extract_messages(role, chunk, max_chars), node="extract_batch",
                               tier="cheap", providers=providers).extractions
            return out
        except Exception as e:  # noqa: BLE001 - no key for this provider, or every model of it failed: try the next plan
            last = e
    raise last or RuntimeError("no extraction model available")


def extract_batch(payload):
    """payload comes from Send: {"batch": [Posting...], "role": str, "keep_ids": [ids the title filter already KEPT]}.

    The model's relevance verdict only counts for postings the title filter was UNCERTAIN about; a posting whose
    title is the role (or in its family) cannot be vetoed. The reducers on `extractions` and `assumptions` merge
    what the parallel branches return. If the LLM fails, the batch simply has no extractions: those postings stay
    in the analysis (title filter only) without skills, and a note says so. Never raises."""
    batch, role = payload["batch"], payload["role"]
    keep_ids = set(payload.get("keep_ids", []))
    try:
        returned = _extract(batch, role)
    except Exception as e:  # noqa: BLE001 - a run must continue even if the LLM is down
        return {"extractions": [],
                "assumptions": [f"LLM failed at extract_batch ({type(e).__name__}: {str(e)[:150]}); "
                                f"{len(batch)} postings analysed without skills"]}
    cleaned, notes = clean_extractions(returned, batch, keep_ids)
    return {"extractions": cleaned, "assumptions": notes}


def merge_skills(state):
    """Canonicalise (alias table + rapidfuzz) and count skills once per posting; only postings
    that are relevant in BOTH filters (title filter and the LLM's check) are counted."""
    postings = state.get("postings", [])
    extractions = state.get("extractions", [])
    analysed_ids = {p.id for p in analysed_postings(postings, extractions)}
    return {"skill_counts": build_skill_counts(extractions, postings, analysed_ids)}
