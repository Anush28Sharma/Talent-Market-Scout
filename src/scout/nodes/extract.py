"""extract_batch (runs once per Send batch, in parallel) and merge_skills (fan-in)."""
from scout import llm, prompts
from scout.processing.skills import build_skill_counts, clean_extractions
from scout.processing.stats import analysed_postings
from scout.schemas import ExtractionBatch


def extract_batch(payload):
    """payload comes from Send: {"batch": [Posting...], "role": str}. Cheap-tier structured extraction.

    The reducers on `extractions` and `assumptions` merge what the parallel branches return.
    If the LLM fails, the batch simply has no extractions: those postings stay in the analysis
    (title filter only) without skills, and a note says so. Never raises."""
    batch, role, exclusions = payload["batch"], payload["role"], payload.get("exclusions", [])
    try:
        result = llm.run(ExtractionBatch, prompts.extract_messages(role, batch), node="extract_batch", tier="cheap")
    except Exception as e:  # noqa: BLE001 - a run must continue even if the LLM is down
        return {"extractions": [],
                "assumptions": [f"LLM failed at extract_batch ({type(e).__name__}: {str(e)[:150]}); "
                                f"{len(batch)} postings analysed without skills"]}
    cleaned, notes = clean_extractions(result.extractions, batch, role, exclusions)
    return {"extractions": cleaned, "assumptions": notes}


def merge_skills(state):
    """Canonicalise (alias table + rapidfuzz) and count skills once per posting; only postings
    that are relevant in BOTH filters (title filter and the LLM's check) are counted."""
    postings = state.get("postings", [])
    extractions = state.get("extractions", [])
    analysed_ids = {p.id for p in analysed_postings(postings, extractions)}
    return {"skill_counts": build_skill_counts(extractions, postings, analysed_ids)}
