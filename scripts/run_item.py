#!/usr/bin/env python3
"""Run ONE locked-test item live and print the transcript and its code score.

For demos and debugging (writes no files, does not touch runs/):
  python scripts/run_item.py moment_stop_test_w02_01
  python scripts/run_item.py task_inbox_to_ticket_test_w03_0
  python scripts/run_item.py <item_id> --tries 3 --model accounts/fireworks/models/glm-5p3
  python scripts/run_item.py <item_id> --backend sampler --model kunalb123/<run_id>/step-50

Defaults: untrained GLM 5.3 Flash via the chat API, 1 try, temperature 0.7,
max 2048 tokens — the same settings as scripts/05_eval.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from opsdesk.agent import ChatBackend, run_moment, run_task  # noqa: E402
from opsdesk.datasets import canonical_sha  # noqa: E402
from opsdesk.scoring import score_moment  # noqa: E402
from opsdesk.tasks import check_task  # noqa: E402

CHECKS = ("outcome", "coverage", "order", "efficiency", "stopping")


def load_env() -> None:
    """Load KEY=VALUE lines from .env in the repo root (keeps existing env vars)."""
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_test() -> dict:
    test = json.load(open(os.path.join(ROOT, "data", "locked_test.json")))
    want = open(os.path.join(ROOT, "data", "locked_test.sha256")).read().strip()
    got = canonical_sha({k: test[k] for k in ("worlds", "moments", "tasks")})
    if got != want:
        raise SystemExit(f"locked test fingerprint mismatch: {got} != {want}")
    return test


def short(obj, n=140) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def brief_result(res: dict) -> str:
    """One-line summary of a tool result."""
    if not isinstance(res, dict):
        return short(res)
    if "error" in res:
        return "error: " + short(res["error"], 100)
    for k in ("count", "updated", "created", "sent"):
        if k in res:
            extra = ""
            if k == "count" and isinstance(res.get("messages"), list) and res["messages"]:
                extra = " — " + "; ".join(short(m.get("subject", ""), 60) for m in res["messages"][:3])
            if k == "count" and isinstance(res.get("tickets"), list) and res["tickets"]:
                extra = " — " + "; ".join(short(t.get("subject", ""), 60) for t in res["tickets"][:3])
            if k == "count" and isinstance(res.get("orders"), list) and res["orders"]:
                extra = " — " + "; ".join(short(o.get("order_id", ""), 60) for o in res["orders"][:3])
            return f"{k}={res[k]}{extra}"
    return short(res)


def show_moment(item: dict, world: dict, res: dict, score: dict) -> None:
    print(f"  item: {item['id']}  (single decision, kind={item['kind']}, variant={item.get('variant')})")
    print("  conversation so far:")
    for m in item["prefix"]:
        if m["role"] == "user":
            print(f"    user: {short(m['content'], 200)}")
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                print(f"    earlier call: {tc['function']['name']}({short(tc['function'].get('arguments', ''), 100)})")
        elif m["role"] == "tool":
            print(f"    -> result: {short(m.get('content', ''), 150)}")
    print("  model's next step:")
    if res["calls"]:
        for c in res["calls"]:
            print(f"    CALLS {c['tool']}({short(c['args'], 120)})")
    if res["answer"]:
        print(f"    ANSWERS: {short(res['answer'], 240)}")
    if not res["calls"] and not res["answer"]:
        print("    (empty response)")
    print(f"  score: {'PASS' if score['pass'] else 'FAIL'} — {score['detail']}")


def show_task(item: dict, world: dict, res: dict, score: dict) -> None:
    print(f"  item: {item['id']}  (multi-step task, template={item['template']})")
    print(f"  user: {item['user_message']}")
    print("  what the model did:")
    for i, s in enumerate(res["steps"], 1):
        print(f"    {i}. {s['tool']}({short(s['args'], 120)}) -> {brief_result(s['result'])}")
    print(f"  final answer: {short(res.get('final_answer') or '(none)', 260)}")
    print(f"  score: {score['score']:.1f} / 1.0")
    for c in CHECKS:
        print(f"    {'PASS' if score[c]['pass'] else 'FAIL'}  {c:10} {score[c]['detail']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("item_id")
    ap.add_argument("--backend", choices=["chat", "sampler"], default="chat")
    ap.add_argument("--model", default="accounts/fireworks/models/glm-5p3-flash")
    ap.add_argument("--tries", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--hint", action="store_true", help="enable the checked-list code-side fix")
    args = ap.parse_args()

    load_env()
    test = load_test()
    worlds = {w["world_id"]: w for w in test["worlds"]}
    moment = next((m for m in test["moments"] if m["id"] == args.item_id), None)
    task = next((t for t in test["tasks"] if t["id"] == args.item_id), None)
    if not moment and not task:
        raise SystemExit(f"no locked-test item with id {args.item_id}")

    if args.backend == "chat":
        backend = ChatBackend(args.model, max_tokens=args.max_tokens)
    else:
        from opsdesk.sampler import SamplerBackend

        backend = SamplerBackend(args.model, max_tokens=args.max_tokens)

    print(f"model: {args.model} ({args.backend}) · temperature {args.temperature} · {args.tries} tr{'y' if args.tries == 1 else 'ies'}")
    for k in range(args.tries):
        print(f"\n--- try {k + 1}/{args.tries} ---")
        if moment:
            w = worlds[moment["world_id"]]
            res = run_moment(w, moment, backend, temperature=args.temperature, checked_hint=args.hint)
            show_moment(moment, w, res, score_moment(moment, res))
        else:
            w = worlds[task["world_id"]]
            res = run_task(w, task, backend, temperature=args.temperature, checked_hint=args.hint)
            show_task(task, w, res, check_task(task, res))
        u = res["usage"]
        print(f"  usage: {u.get('prompt_tokens', 0)} prompt ({u.get('cached_tokens', 0)} cached), {u.get('completion_tokens', 0)} completion, list ${u.get('cost_usd', 0):.4f}")
    close = getattr(backend, "close", None)
    if close:
        close()


if __name__ == "__main__":
    main()
