#!/usr/bin/env python3
"""Score the locked test with one model: 3 tries per item, same settings.

Backends:
  --backend chat     --model accounts/fireworks/models/glm-5p3-flash   (untrained / ceiling via chat API)
  --backend sampler  --model <account>/<run_id>/<label>               (trained LoRA checkpoint, free while run open)

Every trace is saved under runs/eval/<label>/traces/ and can be rescored offline.
Resumable: existing traces are skipped.

Usage:
  python scripts/05_eval.py --label untrained_flash --backend chat --model accounts/fireworks/models/glm-5p3-flash
  python scripts/05_eval.py --label trained_sft --backend sampler --model kunalb123/run-.../sft-final
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from opsdesk.agent import ChatBackend, UsageLogger, run_moment, run_task  # noqa: E402
from opsdesk.datasets import canonical_sha  # noqa: E402
from opsdesk.scoring import score_moment  # noqa: E402
from opsdesk.tasks import check_task  # noqa: E402

CHECKS = ("outcome", "coverage", "order", "efficiency", "stopping")


def verify_locked_test() -> dict:
    path = os.path.join(ROOT, "data", "locked_test.json")
    test = json.load(open(path))
    want = open(os.path.join(ROOT, "data", "locked_test.sha256")).read().strip()
    got = canonical_sha({k: test[k] for k in ("worlds", "moments", "tasks")})
    if got != want or test.get("fingerprint_sha256") != want:
        raise SystemExit(f"locked test fingerprint mismatch: {got} != {want}")
    return test


def make_backend(kind: str, model: str, max_tokens: int):
    if kind == "chat":
        return ChatBackend(model, max_tokens=max_tokens)
    if kind == "sampler":
        from opsdesk.sampler import SamplerBackend

        return SamplerBackend(model, max_tokens=max_tokens)
    raise SystemExit(f"unknown backend {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--backend", choices=["chat", "sampler"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="0 = all items (smoke tests only)")
    ap.add_argument("--hint", action="store_true", help="enable the checked-list code-side fix")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "runs", "eval"))
    args = ap.parse_args()

    test = verify_locked_test()
    worlds = {w["world_id"]: w for w in test["worlds"]}
    run_dir = os.path.join(args.out_root, args.label)
    trace_dir = os.path.join(run_dir, "traces")
    os.makedirs(trace_dir, exist_ok=True)
    usage_logger = UsageLogger(os.path.join(run_dir, "usage.jsonl"))
    lock = threading.Lock()

    items = [("moment", it) for it in test["moments"]] + [("task", it) for it in test["tasks"]]
    if args.limit:
        items = items[: args.limit]
    jobs = [(kind, item, k) for kind, item in items for k in range(args.tries)]

    def tpath(kind, item, k):
        return os.path.join(trace_dir, f"{item['id']}__try{k}.json")

    pending = [j for j in jobs if not os.path.exists(tpath(*j))]
    print(f"locked test {test.get('fingerprint', '')[:16]} | items {len(items)} | attempts {len(jobs)} | pending {len(pending)}", flush=True)
    if pending:
        backend = make_backend(args.backend, args.model, args.max_tokens)
        t0 = time.time()
        done = 0

        def work(job):
            kind, item, k = job
            w = worlds[item["world_id"]]
            try:
                if kind == "moment":
                    res = run_moment(w, item, backend, temperature=args.temperature, checked_hint=args.hint)
                    score = score_moment(item, res)
                    rec = {"kind": "moment", "item_id": item["id"], "moment_kind": item["kind"], "variant": item.get("variant"), "world_id": item["world_id"], "try": k, "result": res, "score": score, "passed": bool(score["pass"])}
                else:
                    res = run_task(w, item, backend, temperature=args.temperature, checked_hint=args.hint)
                    score = check_task(item, res)
                    rec = {"kind": "task", "item_id": item["id"], "template": item["template"], "world_id": item["world_id"], "try": k, "result": res, "score": score, "passed": score["score"] == 1.0}
            except Exception as exc:  # noqa: BLE001
                return f"ERROR {item['id']} try{k}: {type(exc).__name__}: {exc}"
            with open(tpath(kind, item, k), "w") as f:
                json.dump(rec, f, ensure_ascii=False)
            with lock:
                usage_logger.log(args.model, item["id"], res["usage"])
            return None

        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for out in ex.map(work, pending):
                done += 1
                if out:
                    print(out, flush=True)
                if done % 25 == 0 or done == len(pending):
                    print(f"[{done}/{len(pending)}] {time.time() - t0:.0f}s", flush=True)
        close = getattr(backend, "close", None)
        if close:
            close()

    summary = summarize(trace_dir, args, test)
    summary["run"] = {"label": args.label, "backend": args.backend, "model": args.model, "tries": args.tries, "temperature": args.temperature, "max_tokens": args.max_tokens, "checked_hint": args.hint, "locked_sha256": open(os.path.join(ROOT, "data", "locked_test.sha256")).read().strip(), "usage": usage_logger.total.as_dict()}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_item"}, indent=1))


def summarize(trace_dir: str, args, test: dict) -> dict:
    recs = []
    for fn in sorted(os.listdir(trace_dir)):
        if fn.endswith(".json"):
            recs.append(json.load(open(os.path.join(trace_dir, fn))))
    by_item = defaultdict(dict)  # item_id -> {try: score01}
    meta = {}
    per_kind = defaultdict(list)
    per_template = defaultdict(list)
    per_check = defaultdict(list)
    per_try = defaultdict(lambda: {"moment": [], "task": []})
    for r in recs:
        if r["kind"] == "moment":
            s = 1.0 if r["passed"] else 0.0
            by_item[r["item_id"]][r["try"]] = s
            meta[r["item_id"]] = ("moment", r["moment_kind"])
            per_kind[r["moment_kind"]].append(s)
            per_try[r["try"]]["moment"].append(s)
        else:
            s = r["score"]["score"]
            by_item[r["item_id"]][r["try"]] = s
            meta[r["item_id"]] = ("task", r["template"])
            per_template[r["template"]].append(s)
            per_try[r["try"]]["task"].append(s)
            for c in CHECKS:
                per_check[c].append(1.0 if r["score"][c]["pass"] else 0.0)

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    moment_ids = [i for i, (k, _) in meta.items() if k == "moment"]
    task_ids = [i for i, (k, _) in meta.items() if k == "task"]

    def item_means(ids):
        return [sum(by_item[i].values()) / len(by_item[i]) for i in ids if by_item[i]]

    def spreads(ids):
        return [max(by_item[i].values()) - min(by_item[i].values()) for i in ids if len(by_item[i]) > 1]

    # per-try overall scores: average over items of that try's score
    tries = sorted({t for d in by_item.values() for t in d})
    try_scores = {}
    for t in tries:
        m = [by_item[i][t] for i in moment_ids if t in by_item[i]]
        k = [by_item[i][t] for i in task_ids if t in by_item[i]]
        try_scores[f"try{t}"] = {"moment_pass_rate": mean(m), "task_mean_score": mean(k), "combined": mean(m + k)}

    out = {
        "attempts": len(recs),
        "items": len(by_item),
        "moments": {"items": len(moment_ids), "pass_rate": mean([s for v in per_kind.values() for s in v]), "per_kind": {k: {"n": len(v), "pass_rate": mean(v)} for k, v in sorted(per_kind.items())}},
        "tasks": {"items": len(task_ids), "mean_score": mean([s for v in per_template.values() for s in v]), "full_pass_rate": mean([1.0 if by_item[i].get(t, 0) == 1.0 else 0.0 for i in task_ids for t in by_item[i]]), "per_check_pass_rate": {c: mean(v) for c, v in per_check.items()}, "per_template": {k: {"n": len(v), "mean_score": mean(v)} for k, v in sorted(per_template.items())}},
        "per_try": try_scores,
        "spread": {"moment_mean_within_item_range": mean(spreads(moment_ids)), "task_mean_within_item_range": mean(spreads(task_ids))},
    }
    if try_scores:
        for key in ("moment_pass_rate", "task_mean_score", "combined"):
            vals = [v[key] for v in try_scores.values() if v[key] is not None]
            if vals:
                out.setdefault("across_tries", {})[key] = {"mean": mean(vals), "min": min(vals), "max": max(vals), "range": round(max(vals) - min(vals), 4)}
    return out


if __name__ == "__main__":
    main()
