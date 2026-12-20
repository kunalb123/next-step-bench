"""Code-side fix: a running list of the places the agent already checked.

Appended to every tool result so the model can see what it has already tried
and stop repeating searches. Purely a prompt-side scaffold; scoring is unchanged.
"""
from __future__ import annotations

import json

MAX_LISTED = 12


def already_checked(messages: list[dict]) -> str:
    calls: list[str] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                name = fn.get("name", "?")
                raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                    args_s = json.dumps(args, ensure_ascii=False, sort_keys=True)
                except Exception:
                    args_s = str(raw)
                calls.append(f"{name}({args_s})")
    if not calls:
        return ""
    listed = calls[-MAX_LISTED:]
    more = len(calls) - len(listed)
    prefix = f"{more} earlier call(s) omitted; " if more else ""
    return (
        f"[Already checked: {prefix}{len(listed)} call(s) so far -> " + "; ".join(listed) + ". "
        "Do not repeat a call with the same arguments; if the facts you need are already in the results above, answer now.]"
    )


def add_checked_note(messages: list[dict], content: str) -> str:
    """Return tool content with the running list appended."""
    note = already_checked(messages)
    return f"{content}\n{note}" if note else content
