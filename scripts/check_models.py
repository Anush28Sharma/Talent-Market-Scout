"""Check which models in config.MODEL_CHAIN support structured output and tool calling.

Costs 2 small free-tier requests per model. Models whose API key is missing are skipped.
Run: python scripts/check_models.py
"""
import re
import time

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

from scout import config, llm
from scout.schemas import ParsedRequest


@tool
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30) -> str:
    """Search live job postings. what: title keywords. where: city. country: 2-letter code."""
    return "ok"


def check(name: str) -> dict[str, str]:
    res = {}
    model = init_chat_model(name, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
    probes = {
        "structured": lambda: model.with_structured_output(ParsedRequest).invoke("Parse: Data Analyst, Bangalore"),
        "tools": lambda: model.bind_tools([search_jobs]).invoke(
            "Find data analyst jobs in Bangalore, India (country code in), last 30 days. Use the tool."),
    }
    for label, probe in probes.items():
        start = time.perf_counter()
        try:
            out = probe()
            ok = bool(out.role) if label == "structured" else bool(out.tool_calls)
            res[label] = ("OK" if ok else "NO RESULT") + f" ({time.perf_counter() - start:.1f}s)"
        except Exception as e:  # noqa: BLE001
            limit = re.search(r"limit: (\d+)", str(e))
            res[label] = f"FAIL {type(e).__name__}" + (f" (free quota {limit.group(1)}/day)" if limit else f": {str(e)[:80]}")
    return res


if __name__ == "__main__":
    usable = set(llm.available_models())
    for name in config.MODEL_CHAIN:
        if name not in usable:
            print(f"{name}: skipped (API key not set)")
            continue
        print(name)
        for k, v in check(name).items():
            print(f"   {k:<11} {v}")
