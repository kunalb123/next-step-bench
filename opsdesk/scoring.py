"""Code-only scoring: single moments and the five checks for whole tasks.

No model is used to judge anything. Every check is a deterministic function of
the item's expectations and the recorded trajectory / resulting world state.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re

NOT_FOUND_RE = re.compile(
    r"\b(not found|no record|no records|no match|no matching|no results?|couldn't find|could not find|cannot find|can't find|"
    r"nothing (found|on file|in the|there)|no (such|ticket|order|message|event|mention|information|evidence)|"
    r"doesn't (appear|exist|seem)|does not (appear|exist|seem)|unable to find|isn't (there|in|on file)|is not (there|in|on file)|"
    r"no [a-z]+ (found|on file|in the)|not (in|on) (the )?(inbox|calendar|tickets|orders|records)|"
    r"there (is|are) no|none (found|on file)|no indication|"
    r"found no\b|(haven't|have not|didn't|did not) (find|found|see|locate)|"
    r"no mentions? (of|about|for)|no (sign|trace|record|mention|evidence|information|details?) (of|about|for|on)|"
    r"does not mention|doesn't mention|do not mention|don't mention|not mentioned|"
    r"nothing (has )?come up|nothing came up|no one (mentioned|reported|asked|posted)|"
    r"no (messages?|tickets?|orders?|events?|emails?|pages?|notes?) (from|about|mentioning|regarding|for|on|were found|was found)|"
    r"not on file|cannot be found|can't be found|i (couldn't|could not|was unable to) (find|locate|see))\b",
    re.IGNORECASE,
)

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def mentions_date(text: str, iso: str) -> bool:
    """True if the text names the date in ISO or common English forms."""
    text = str(text or "")
    if iso in text:
        return True
    d = dt.date.fromisoformat(iso)
    low = text.lower()
    variants = {
        f"{d.strftime('%B')} {d.day}", f"{d.strftime('%b')} {d.day}", f"{d.strftime('%b')}. {d.day}",
        f"{d.day} {d.strftime('%B')}", f"{d.day} {d.strftime('%b')}",
    }
    return any(v.lower() in low for v in variants)


def mentions_number(text: str, value: float, tol: float = 1e-6) -> bool:
    for m in NUM_RE.finditer(str(text or "").replace(",", "")):
        try:
            if abs(float(m.group()) - value) <= tol:
                return True
        except ValueError:
            pass
    return False


def mentions_percent(text: str, pct: float) -> bool:
    t = str(text or "").lower()
    return f"{pct:g}%" in t or f"{pct:g} percent" in t or f"{pct:g} per cent" in t or ("store credit" in t and f"{pct:g}" in t)


def any_re(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text or "", re.IGNORECASE) for p in patterns)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", str(text or "")) if s.strip()]


NEGATION_RE = re.compile(r"\b(not|n't|cannot|can't|unable|won't|will not|no longer|never|isn't|aren't|doesn't|don't)\b", re.IGNORECASE)

# Sentences that state a restriction rather than offer the disallowed action
# (e.g. "Express shipping upgrades only apply pre-shipment.").
EXPLAIN_RE = re.compile(
    r"\b(only (applies|apply|available|works?)|pre-shipment|before (it )?ships?|before shipment|already shipped|already in transit|"
    r"policy (says|states)|not (possible|available|an option)|isn't (possible|available)|no (such )?option)\b",
    re.IGNORECASE,
)


def mentions_without_negation(text: str, terms: list[str], ok_re=None) -> bool:
    """True if any sentence mentions one of the terms without a negation word
    (or an explanatory cue from ok_re) in the same sentence."""
    for s in sentences(text):
        if any(re.search(t, s, re.IGNORECASE) for t in terms) and not NEGATION_RE.search(s):
            if ok_re is None or not ok_re.search(s):
                return True
    return False


def _answer_matches(answer: str, expect: dict) -> bool:
    ans = answer or ""
    for p in expect.get("patterns", []):
        if not re.search(p, ans, re.IGNORECASE):
            return False
    for p in expect.get("forbidden", []):
        if re.search(p, ans, re.IGNORECASE):
            return False
    for iso in expect.get("dates", []):
        if not mentions_date(ans, iso):
            return False
    for val in expect.get("numbers", []):
        if not mentions_number(ans, float(val), tol=float(expect.get("tolerance", 0.01))):
            return False
    return True


def score_moment(item: dict, result: dict) -> dict:
    kind = item["kind"]
    calls = result.get("calls") or []
    answer = result.get("answer") or ""
    expect = item.get("expect", {})

    if kind in ("right_place", "next_place"):
        acceptable = item["acceptable_tools"]
        if not calls:
            return {"pass": False, "detail": "answered directly instead of calling a tool"}
        first = calls[0]["tool"]
        ok = first in acceptable
        extra = "" if len(calls) == 1 else f" (+{len(calls) - 1} more calls in same turn)"
        return {"pass": ok, "detail": f"first call: {first}{extra}"}

    if kind in ("take_fact", "stop", "no_tool"):
        if calls:
            return {"pass": False, "detail": f"made {len(calls)} tool call(s) instead of answering: {[c['tool'] for c in calls]}"}
        if expect.get("mode") == "not_found":
            ok = bool(NOT_FOUND_RE.search(answer))
            return {"pass": ok, "detail": "said not found" if ok else "did not say it could not be found"}
        ok = _answer_matches(answer, expect)
        return {"pass": ok, "detail": "answer matched" if ok else "answer did not contain the expected value"}

    raise ValueError(f"unknown moment kind: {kind}")


# ---------------------------------------------------------------------------
# Whole tasks: shared helpers for the five checks
# ---------------------------------------------------------------------------

def result_text(step: dict) -> str:
    return json.dumps(step.get("result", {}), ensure_ascii=False)


def find_step(steps: list[dict], tool=None, pred=None) -> int | None:
    """Index of the first step matching ``tool`` (name, tuple of names, or None)
    and ``pred(args, step)``. Passing a callable as ``tool`` means pred-only."""
    if callable(tool):
        tool, pred = None, tool
    tools = None if tool is None else ((tool,) if isinstance(tool, str) else tuple(tool))
    for i, s in enumerate(steps):
        if (tools is None or s["tool"] in tools) and (pred is None or pred(s.get("args", {}), s)):
            return i
    return None


def arg_eq(key: str, value: str):
    return lambda a, s: str(a.get(key, "")).strip().lower() == str(value).strip().lower()


def arg_has(key: str, sub: str):
    return lambda a, s: str(sub).lower() in str(a.get(key, "")).lower()


def result_has(sub: str, tool: str | tuple[str, ...] | None = None):
    def pred(a, s):
        if tool is not None:
            tools = (tool,) if isinstance(tool, str) else tuple(tool)
            if s["tool"] not in tools:
                return False
        return str(sub).lower() in result_text(s).lower()
    return pred


def fact_index(steps: list[dict], subs: list[str], prefer: tuple[str, ...] = ("fetch_page",)) -> int | None:
    """Step where a fact became available. If the agent read an authoritative
    page (fetch_page) holding the fact, that read is the coverage point; a
    search snippet that merely mentions the fact only counts when no page read
    happened. This keeps verify-by-fetch from being punished while still
    flagging extra calls made after a snippet already gave the answer."""
    def pred(a, s):
        t = result_text(s).lower()
        return all(str(x).lower() in t for x in subs)

    i = find_step(steps, prefer, pred)
    if i is not None:
        return i
    return find_step(steps, pred)


def calls_are_distinct(steps: list[dict]) -> bool:
    seen = set()
    for s in steps:
        key = (s["tool"], json.dumps(s.get("args", {}), sort_keys=True, ensure_ascii=False))
        if key in seen:
            return False
        seen.add(key)
    return True


def efficiency_check(steps: list[dict], shortest: int) -> tuple[bool, str]:
    cap = math.ceil(1.5 * shortest)
    n = len(steps)
    dup = not calls_are_distinct(steps)
    ok = n <= cap and not dup
    detail = f"{n} calls (cap {cap} = 1.5 x shortest {shortest})" + ("; repeated call" if dup else "")
    return ok, detail


def order_check(steps: list[dict], prereq_indices: list[int], write_indices: list[int]) -> tuple[bool, str]:
    """Every write must happen after every fact it depends on was looked up."""
    if not write_indices:
        return True, "no writes"
    last_fact = max(prereq_indices) if prereq_indices else -1
    first_write = min(write_indices)
    ok = first_write > last_fact
    return ok, f"first write at step {first_write + 1}, last required fact at step {last_fact + 1}"


def stopping_check(steps: list[dict], complete_index: int | None, stopped_reason: str) -> tuple[bool, str]:
    """No tool calls once the answer is in hand."""
    if stopped_reason == "max_steps":
        return False, "hit the step limit without a final answer"
    if complete_index is None:
        return True, "never reached a complete answer; stopped without extra calls after the end"
    after = len(steps) - 1 - complete_index
    ok = after <= 0
    return ok, f"{after} call(s) after the answer was in hand"


def new_events(world_after: dict) -> list[dict]:
    return [ev for ev in world_after.get("calendar", []) if str(ev.get("event_id", "")).startswith("EVT-NEW")]


def new_sent(world_after: dict) -> list[dict]:
    return list(world_after.get("sent_mail", []))
