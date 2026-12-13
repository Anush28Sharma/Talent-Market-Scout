"""Confidence tags (PLAN section 7). Thresholds live in config.py.

Around 30 observations a sample median is reasonably stable; below 10, one or two postings swing
it. The `consistent` flag stops a large but mixed sample (junior and senior pay pooled together)
from being called High.
"""
from typing import Literal

from scout import config

Confidence = Literal["High", "Medium", "Low"]


def confidence(n: int, consistent: bool = True) -> Confidence:
    if n >= config.CONF_HIGH_N and consistent:
        return "High"
    if n >= config.CONF_MEDIUM_N:
        return "Medium"
    return "Low"


def pay_consistent(q1: float | None, median: float | None, q3: float | None) -> bool:
    """IQR / median <= 0.6: the pay is not all over the place. No band (n < 4) means not consistent."""
    if q1 is None or q3 is None or not median or median <= 0:
        return False
    return (q3 - q1) / median <= config.PAY_IQR_RATIO_MAX


def skill_consistent(share: float) -> bool:
    """A share below 25% is noise, not a real pattern."""
    return share >= config.SKILL_SHARE_MIN


def employer_consistent(top_employer_postings: int) -> bool:
    return top_employer_postings >= config.TOP_EMPLOYER_MIN_POSTINGS
