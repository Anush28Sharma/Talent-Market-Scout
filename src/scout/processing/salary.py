"""Pay normalisation and statistics (PLAN section 6). Pure Python.

Only employer-stated pay is used. Adzuna's own estimates (salary_is_predicted == "1") are never
used, and never count as "disclosed". Each excluded posting comes back with a reason so the run
notes can say how many were dropped and why.
"""
import re
import statistics
from dataclasses import dataclass, field
from typing import Literal

from scout import config
from scout.schemas import Posting

Period = Literal["hourly", "daily", "weekly", "monthly", "annual"]
Reason = Literal["predicted", "missing", "outlier_low", "outlier_high"]

# Text cues, checked in this order (an explicit annual cue beats a stray "monthly bonus").
_CUES: list[tuple[Period, re.Pattern]] = [
    ("annual", re.compile(
        r"(\bper annum\b|\bper year\b|\byearly\b|\blpa\b|\bannually\b|/\s?(yr|year)\b|(?<!\w)p\.a\."
        r"|\bannual (salary|pay|package|ctc|compensation)\b)", re.I)),
    ("hourly", re.compile(r"(\bper hour\b|\ban hour\b|\bhourly\b|/\s?(hr|hour)\b)", re.I)),
    ("daily", re.compile(r"(\bper day\b|\ba day\b|\bdaily\b|/\s?day\b)", re.I)),
    ("weekly", re.compile(r"(\bper week\b|\ba week\b|\bweekly\b|/\s?(wk|week)\b)", re.I)),
    ("monthly", re.compile(r"(\bper month\b|\ba month\b|\bmonthly\b|/\s?(mo|month)\b)", re.I)),
]


@dataclass
class Pay:
    annual: float
    period_detected: Period
    how: Literal["text cue", "magnitude", "default"]


@dataclass
class PayResult:
    posting_id: str
    pay: Pay | None = None
    reason: Reason | None = None   # why it was excluded (None when pay is set)


def detect_period(text: str, mid: float, currency: str) -> tuple[Period, str]:
    """Period from text cues first; else from the size of the figure for this currency; else annual."""
    for period, pattern in _CUES:
        if pattern.search(text or ""):
            return period, "text cue"
    rule = config.PERIOD_MAGNITUDE_RULES.get(currency)
    if rule and mid < rule[1]:
        return rule[0], "magnitude"
    return "annual", "default"


def normalise_pay(p: Posting, currency: str) -> PayResult:
    values = [v for v in (p.salary_min, p.salary_max) if v is not None]
    if not values:
        return PayResult(p.id, reason="missing")
    if p.salary_is_predicted == "1":          # Adzuna's own estimate: never used, never "disclosed"
        return PayResult(p.id, reason="predicted")
    mid = sum(values) / len(values)
    period, how = detect_period(f"{p.title} {p.description}", mid, currency)
    annual = mid * config.PERIOD_FACTORS[period]
    bounds = config.PLAUSIBLE_ANNUAL_PAY.get(currency)
    if bounds and annual < bounds[0]:
        return PayResult(p.id, reason="outlier_low")
    if bounds and annual > bounds[1]:
        return PayResult(p.id, reason="outlier_high")
    return PayResult(p.id, pay=Pay(annual, period, how))


@dataclass
class PayStats:
    n: int
    median: float | None = None
    q1: float | None = None
    q3: float | None = None
    low: float | None = None
    high: float | None = None

    @property
    def has_band(self) -> bool:
        return self.q1 is not None


def pay_stats(values: list[float]) -> PayStats:
    """Median + IQR when there are at least 4 values (statistics.quantiles needs 4); fewer values
    give the range only, which the confidence rules then tag Low.
    'inclusive' quartiles stay inside the observed min/max, which matters for small samples."""
    n = len(values)
    if n == 0:
        return PayStats(0)
    low, high = min(values), max(values)
    if n < config.PAY_MIN_N_FOR_BAND:
        return PayStats(n, low=low, high=high)
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return PayStats(n, median=statistics.median(values), q1=q1, q3=q3, low=low, high=high)


@dataclass
class PaySummary:
    currency: str
    n_postings: int                                  # postings considered
    stated: int = 0                                  # employer-stated pay (not predicted), before outlier checks
    predicted_excluded: int = 0
    missing: int = 0
    outliers_dropped: int = 0
    used_ids: list[str] = field(default_factory=list)
    stated_ids: list[str] = field(default_factory=list)      # employer-stated pay (incl. outliers)
    predicted_ids: list[str] = field(default_factory=list)
    outlier_ids: list[str] = field(default_factory=list)
    annual_values: list[float] = field(default_factory=list)
    stats: PayStats = field(default_factory=lambda: PayStats(0))

    @property
    def disclosure_share(self) -> float | None:
        """Employer-stated pay / postings. Predicted pay counts as NOT disclosed."""
        return self.stated / self.n_postings if self.n_postings else None


def summarise_pay(postings: list[Posting], currency: str) -> PaySummary:
    s = PaySummary(currency=currency, n_postings=len(postings))
    for p in postings:
        r = normalise_pay(p, currency)
        if r.reason == "predicted":
            s.predicted_excluded += 1
            s.predicted_ids.append(p.id)
        elif r.reason == "missing":
            s.missing += 1
        elif r.reason in ("outlier_low", "outlier_high"):
            s.stated += 1
            s.stated_ids.append(p.id)
            s.outliers_dropped += 1
            s.outlier_ids.append(p.id)
        else:
            s.stated += 1
            s.stated_ids.append(p.id)
            s.used_ids.append(p.id)
            s.annual_values.append(r.pay.annual)
    s.stats = pay_stats(s.annual_values)
    return s
