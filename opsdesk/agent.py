"""Agent loop: run a model over an item's messages with the ops-desk tools.

Backends:
  * ``ChatBackend``   — Fireworks serverless chat completions (OpenAI-compatible).
  * ``SamplerBackend``— a LoRA checkpoint sampled through the serverless training
                        service (used for the trained GLM 5.3 Flash adapter).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from .world import OPENAI_TOOLS, WorldState, json_result
from .worlds import system_prompt

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

# USD per 1M tokens: (input, cached_input, output). From https://fireworks.ai/pricing (standard tier).
PRICES = {
    "accounts/fireworks/models/glm-5p3-flash": (0.15, 0.03, 0.50),
    "accounts/fireworks/models/glm-5p3": (1.40, 0.26, 4.40),
    "accounts/fireworks/models/kimi-k3p1-pro": (2.00, 0.20, 10.00),
}


def cost_usd(model: str, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    p_in, p_cached, p_out = PRICES.get(model, (0.0, 0.0, 0.0))
    uncached = max(prompt_tokens - cached_tokens, 0)
    return (uncached * p_in + cached_tokens * p_cached + completion_tokens * p_out) / 1_000_000


@dataclass
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    cost: float = 0.0

    def add(self, prompt_tokens: int, cached_tokens: int, completion_tokens: int, cost: float) -> None:
        self.prompt_tokens += prompt_tokens
        self.cached_tokens += cached_tokens
        self.completion_tokens += completion_tokens
        self.calls += 1
        self.cost += cost

    def as_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "calls": self.calls,
            "cost_usd": round(self.cost, 6),
        }


class ChatBackend:
    """Fireworks serverless chat completions via the OpenAI-compatible client."""

    kind = "chat"

    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 2048, extra_body: dict | None = None):
        import httpx
        from openai import OpenAI

        self.model = model
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        # Explicit httpx client: the SDK's default client fails TLS verification
        # under the sandbox proxy (SSLCertVerificationError), plain httpx works.
        self._http = httpx.Client(timeout=180)
        self.client = OpenAI(
            base_url=FIREWORKS_BASE_URL,
            api_key=api_key or os.environ.get("NEXUS_API_KEY") or os.environ["FIREWORKS_API_KEY"],
            timeout=180,
            max_retries=4,
            http_client=self._http,
        )

    def complete(self, messages: list[dict], temperature: float = 0.0) -> tuple[dict, Usage]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=OPENAI_TOOLS,
            tool_choice="auto",
            temperature=temperature,
            max_tokens=self.max_tokens,
            **self.extra_body,
        )
        msg = resp.choices[0].message
        out = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id or f"call_{i}",
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for i, tc in enumerate(msg.tool_calls)
            ]
        u = getattr(resp, "usage", None)
        pt = int(getattr(u, "prompt_tokens", 0) or 0)
        ct = int(getattr(u, "completion_tokens", 0) or 0)
        cached = 0
        details = getattr(u, "prompt_tokens_details", None)
        if details is not None:
            cached = int(getattr(details, "cached_tokens", 0) or 0)
        usage = Usage()
        usage.add(pt, cached, ct, cost_usd(self.model, pt, cached, ct))
        return out, usage


def parse_args(raw: str) -> dict:
    try:
        val = json.loads(raw) if raw else {}
        return val if isinstance(val, dict) else {"_raw": raw}
    except Exception:
        return {"_raw": raw}


def decide(backend, messages: list[dict], temperature: float = 0.0) -> tuple[dict, Usage]:
    """One assistant decision given the conversation so far."""
    return backend.complete(messages, temperature=temperature)


def run_task(world: dict, item: dict, backend, temperature: float = 0.0, max_steps: int = 14, checked_hint: bool = False) -> dict:
    """Run a full multi-step task. Returns a trajectory dict."""
    state = WorldState(world)
    messages = [
        {"role": "system", "content": system_prompt(world)},
        {"role": "user", "content": item["user_message"]},
    ]
    usage = Usage()
    steps: list[dict] = []
    final_answer = None
    stopped_reason = "max_steps"
    t0 = time.time()
    for _ in range(max_steps):
        msg, u = decide(backend, messages, temperature)
        usage.add(u.prompt_tokens, u.cached_tokens, u.completion_tokens, u.cost)
        messages.append(msg)
        if not msg.get("tool_calls"):
            final_answer = msg.get("content") or ""
            stopped_reason = "final_answer"
            break
        for tc in msg["tool_calls"]:
            name = tc["function"]["name"]
            args = parse_args(tc["function"].get("arguments", "{}"))
            result = state.call(name, args)
            steps.append({"tool": name, "args": args, "result": result, "ok": "error" not in result})
            content = json_result(result)
            if checked_hint:
                from .checked import add_checked_note

                content = add_checked_note(messages, content)
            messages.append({"role": "tool", "tool_call_id": tc.get("id"), "name": name, "content": content})
    return {
        "item_id": item["id"],
        "world_id": world["world_id"],
        "messages": messages,
        "steps": steps,
        "final_answer": final_answer,
        "stopped_reason": stopped_reason,
        "usage": usage.as_dict(),
        "latency_s": round(time.time() - t0, 2),
        "world_after": state.data,
    }


def run_moment(world: dict, item: dict, backend, temperature: float = 0.0, checked_hint: bool = False) -> dict:
    """Run one decision step for a single-moment item."""
    messages = [{"role": "system", "content": system_prompt(world)}] + [dict(m) for m in item["prefix"]]
    if checked_hint:
        from .checked import add_checked_note

        for m in reversed(messages):
            if m.get("role") == "tool":
                m["content"] = add_checked_note(messages, m.get("content") or "")
                break
    t0 = time.time()
    msg, u = decide(backend, messages, temperature)
    calls = []
    for tc in msg.get("tool_calls") or []:
        calls.append({"tool": tc["function"]["name"], "args": parse_args(tc["function"].get("arguments", "{}"))})
    return {
        "item_id": item["id"],
        "world_id": world["world_id"],
        "kind": item["kind"],
        "assistant": msg,
        "calls": calls,
        "answer": msg.get("content") or "",
        "usage": u.as_dict(),
        "latency_s": round(time.time() - t0, 2),
    }


class UsageLogger:
    """Append every model call's usage to a JSONL file and keep a running total."""

    def __init__(self, path: str | None):
        self.path = path
        self.total = Usage()
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps({"event": "run_start", "ts": time.time() if hasattr(time, "time") else None}) + "\n")

    def log(self, model: str, item_id: str, usage: dict) -> None:
        self.total.prompt_tokens += usage.get("prompt_tokens", 0)
        self.total.cached_tokens += usage.get("cached_tokens", 0)
        self.total.completion_tokens += usage.get("completion_tokens", 0)
        self.total.calls += usage.get("calls", 1)
        self.total.cost += usage.get("cost_usd", 0.0)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps({"event": "usage", "model": model, "item_id": item_id, **usage}) + "\n")
