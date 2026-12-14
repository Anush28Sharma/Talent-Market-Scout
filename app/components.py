"""HTML builders for the app. Pure functions returning strings; every dynamic value is escaped.

Markdown treats blank lines and 4-space indents specially, so every builder returns one compact string.
"""
from html import escape as e

from scout.processing.facts import format_money
from scout.ui_helpers import STAGE_NAMES

LOGO = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none"><defs><linearGradient id="g" x1="0" y1="0" x2="32" y2="32">'
    '<stop stop-color="#8b6cff"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs>'
    '<circle cx="16" cy="16" r="14" stroke="url(#g)" stroke-width="2"/>'
    '<path d="M16 6l3.2 7.6L26 16l-6.8 2.4L16 26l-3.2-7.6L6 16l6.8-2.4L16 6z" fill="url(#g)"/></svg>')


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {e(kind)}">{e(text)}</span>'


def conf_chip(conf: str | None) -> str:
    if not conf:
        return chip("n/a")
    return f'<span class="chip {e(conf.lower())}"><span class="dot"></span>{e(conf)} confidence</span>'


def hero(mode_label: str, live: bool, compact: bool = False) -> str:
    """compact: brand row only, so a run and its brief start near the top of the page."""
    brand = (
        f'<div class="brand">{LOGO}<span>Talent Market Scout</span>'
        f'<span class="chip {"live" if live else "demo"} mode">{e(mode_label)}</span></div>')
    if compact:
        return f'<div class="hero">{brand}</div>'
    return (
        f'<div class="hero">{brand}'
        '<h1>Know the hiring market <span class="grad">before you hire.</span></h1>'
        '<p>Describe a role and a place. An agent searches live job postings, asks only what it must, and returns an '
        'evidence-backed brief: demand, pay, in-demand skills and a hiring outlook. Every number is computed from the '
        'postings and traceable to them.</p></div>')


def stepper(active: int, finished: bool = False, paused: bool = False) -> str:
    parts = []
    for i, name in enumerate(STAGE_NAMES):
        state = "done" if (finished or i < active) else ("active" if i == active else "")
        if paused and i == active:
            state = "paused"
        mark = "✓" if state == "done" else str(i + 1)
        parts.append(f'<div class="step {state}"><div class="orb">{mark}</div><div class="lbl">{e(name)}</div></div>')
        if i < len(STAGE_NAMES) - 1:
            parts.append(f'<div class="bar {"done" if (finished or i < active) else ""}"></div>')
    return f'<div class="stepper">{"".join(parts)}</div>'


def activity_log(lines: list[str], pending: bool = True) -> str:
    rows = []
    for i, line in enumerate(lines):
        last = i == len(lines) - 1
        tick = "•" if (last and pending) else "✓"
        rows.append(f'<div class="row"><span class="tick">{tick}</span><span>{e(line)}</span></div>')
    return f'<div class="log">{"".join(rows)}</div>'


def card(title: str, sub: str = "", body: str = "") -> str:
    head = f"<h3>{e(title)}</h3>" if title else ""
    sub_html = f'<p class="sub">{e(sub)}</p>' if sub else ""
    return f'<div class="card">{head}{sub_html}{body}</div>'


def section(title: str, sub: str = "") -> str:
    return f'<div class="section">{e(title)}</div>' + (f'<div class="section-sub">{e(sub)}</div>' if sub else "")


def kpis(cards: list[dict]) -> str:
    items = []
    for c in cards:
        small = " small" if len(str(c["value"])) > 12 else ""
        items.append(f'<div class="kpi"><div class="l">{e(c["label"])}</div>'
                     f'<div class="v{small}">{e(str(c["value"]))}</div><div class="s">{e(c["sub"])}</div></div>')
    return f'<div class="kpis">{"".join(items)}</div>'


_OUTLOOK = {"Favourable": "o-fav", "Competitive": "o-comp", "Hard to fill": "o-hard"}


def outlook_card(rating: str, confidence: str, reason: str, no_data: bool = False) -> str:
    """no_data: nothing was analysed, so the default rating must not look like a finding."""
    style, headline = ("o-none", "Not enough data") if no_data else (_OUTLOOK.get(rating, ""), rating)
    if no_data:
        reason = f"{reason} The saved brief records the default rating, {rating}."
    return (
        f'<div class="outlook {style}"><div style="flex:1">'
        f'<div class="eyebrow">Hiring outlook</div><div class="big">{e(headline)}</div>'
        f'<div class="why">{e(reason)}</div>'
        f'<div class="chips">{conf_chip(confidence)}{chip("Demand-side proxy", "")}</div>'
        '<div class="note" style="margin-top:.55rem">Based on posting demand only. The data has no candidate supply '
        'information, so this does not measure how many people are available.</div></div></div>')


_DIMS = {"demand": "Demand", "compensation": "Pay", "skills": "Skills", "other": "Context"}


def insights(items) -> str:
    rows = []
    for i in items:
        n = f"based on {i.postings_count} posting{'s' if i.postings_count != 1 else ''}" if i.postings_count is not None else ""
        rows.append(f'<div class="insight"><div class="tag">{_DIMS.get(i.dimension, "Context")}</div><div class="body">'
                    f'{e(i.statement)}<div class="meta">{conf_chip(i.confidence)}<span>{e(n)}</span></div></div></div>')
    return f'<div class="card tight">{"".join(rows)}</div>'


def recommendations(rec) -> str:
    band, band_meta = "Not enough stated salaries for a band", ""
    if rec.salary_band:
        b = rec.salary_band
        band = f"{format_money(b.low, b.currency)} to {format_money(b.high, b.currency)}"
        band_meta = f'<div class="chips" style="margin:.1rem 0 1rem">{conf_chip(b.confidence)}{chip(f"n={b.n}")}</div>'
    skills = "".join(
        f'<span class="chip skill" title="{e(str(s.postings))} postings">{e(s.name)} '
        f'<span style="color:var(--mut);font-weight:500">{"directional · " if s.directional else ""}{e(s.confidence)}</span></span>'
        for s in rec.lead_skill_details
    ) or '<span style="color:var(--mut)">None identified: no skill appears in two or more postings</span>'
    return (
        '<div class="card"><div class="eyebrow">Recommended job title</div>'
        f'<div style="font-size:1.35rem;font-weight:750;margin-bottom:1rem">{e(rec.job_title)}</div>'
        f'<div class="eyebrow">Salary band (annual)</div><div style="font-size:1.15rem;font-weight:700;margin-bottom:.4rem">{e(band)}</div>{band_meta or "<div style=margin-bottom:1rem></div>"}'
        f'<div class="eyebrow">Lead with these skills</div><div class="chips" style="margin-bottom:1rem">{skills}</div>'
        f'<div style="color:var(--mut);font-size:.9rem;line-height:1.55">{e(rec.rationale)}</div></div>')


def pay_card(stats) -> str:
    """Where the stated salaries sit: a track from the lowest to the highest, the middle half highlighted."""
    cur = stats.currency
    if stats.pay_n == 0 or stats.pay_min is None:
        return card("Stated annual pay", "", '<div class="empty">No usable employer-stated salaries in this sample.<br>'
                    f'{stats.pay_disclosed} of {stats.n_analysed} postings state pay'
                    + (f"; {stats.pay_predicted_excluded} Adzuna estimates were excluded" if stats.pay_predicted_excluded else "") + ".</div>")
    lo, hi = stats.pay_min, stats.pay_max
    span = (hi - lo) or 1.0

    def pct(v):
        return max(0.0, min(100.0, (v - lo) / span * 100))

    if stats.pay_q1 is not None:
        left, width = pct(stats.pay_q1), max(pct(stats.pay_q3) - pct(stats.pay_q1), 2)
        marker = (f'<div class="med" style="left:{pct(stats.pay_median):.1f}%"></div>'
                  f'<div class="medlbl" style="left:{pct(stats.pay_median):.1f}%">median {e(format_money(stats.pay_median, cur))}</div>')
        headline = f'{format_money(stats.pay_q1, cur)} to {format_money(stats.pay_q3, cur)}'
        sub = f"The middle half of {stats.pay_n} stated salaries. Highlighted band = middle half; white mark = median."
    else:
        left, width, marker = 0.0, 100.0, ""
        headline = (format_money(lo, cur) if lo == hi else f"{format_money(lo, cur)} to {format_money(hi, cur)}")
        sub = f"Range of {stats.pay_n} stated salar{'y' if stats.pay_n == 1 else 'ies'}. Too few for a median or a band."
    note = ""
    if stats.pay_predicted_excluded:
        note = (f'<div class="note" style="color:var(--dim);font-size:.82rem;margin-top:.8rem">{stats.pay_predicted_excluded} '
                'Adzuna-estimated salaries were excluded: only employer-stated pay is used.</div>')
    return card("Stated annual pay", "", (
        f'<div class="pay-big grad">{e(headline)}</div><div class="sub" style="margin:.2rem 0 0">{e(sub)}</div>'
        f'<div class="track"><div class="band" style="left:{left:.1f}%;width:{width:.1f}%"></div>{marker}</div>'
        f'<div class="scale"><span>{e(format_money(lo, cur))}</span><span>{e(format_money(hi, cur))}</span></div>{note}'))


def bars(rows: list[tuple[str, float, str]], amber_idx: set[int] | None = None, max_value: float | None = None) -> str:
    """rows: (label, value, display). Bar length is value relative to max_value (default: largest value)."""
    if not rows:
        return '<div class="empty">Nothing to show for this sample.</div>'
    top = max_value or max(v for _, v, _ in rows) or 1
    out = []
    for i, (label, value, shown) in enumerate(rows):
        cls = "fi amber" if amber_idx and i in amber_idx else "fi"
        out.append(f'<div class="hbar"><div class="nm" title="{e(label)}">{e(label)}</div>'
                   f'<div class="tr"><div class="{cls}" style="width:{min(value / top, 1) * 100:.1f}%"></div></div>'
                   f'<div class="vl">{e(shown)}</div></div>')
    return "".join(out)


def notice(text: str) -> str:
    return f'<div class="notice">{e(text)}</div>'


def demo_banner() -> str:
    return ('<div class="demo-banner"><b>Demo mode.</b> Runs the real pipeline offline: recorded Adzuna postings and a '
            'scripted language model. No API keys or quota used. Switch to Live in the sidebar for fresh data.</div>')


def empty(text: str) -> str:
    return f'<div class="empty">{text}</div>'
