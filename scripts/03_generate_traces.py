#!/usr/bin/env python3
"""Step 4: teacher model (GLM 5.3 on Fireworks) solves the training items.

Each training item gets --tries attempts at temperature --temperature. Every
attempt is scored by code; traces are saved to runs/teacher/traces/ and usage
is appended to runs/teacher/usage.jsonl. Resumable: existing traces are skipped.

Usage:
  python scripts/03_generate_traces.py --tries 3 --concurrency 12 --max-cost 12
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from opsdesk.agent import ChatBackend, UsageLogger, run_moment, run_task  # noqa: E402
from opsdesk.scoring import score_moment  # noqa: E402
from opsdesk.tasks import check_task  # noqa: E402

TEACHER_MODEL = "accounts/fireworks/models/glm-5p3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=TEACHER_MODEL)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-cost", type=float, default=12.0)
    ap.add_argument("--max-moments", type=int, default=0, help="0 = all")
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all")
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "teacher"))
    ap.add_argument("--include-moments", action="store_true", default=True)
    args = ap.parse_args()

    train = json.load(open(os.path.join(ROOT, "data", "train_items.json")))
    worlds = {w["world_id"]: w for w in train["worlds"]}
    trace_dir = os.path.join(args.run_dir, "traces")
    os.makedirs(trace_dir, exist_ok=True)
    usage_logger = UsageLogger(os.path.join(args.run_dir, "usage.jsonl"))
    lock = threading.Lock()
    stop = threading.Event()

    moments = train["moments"][: args.max_moments] if args.max_moments else train["moments"]
    tasks = train["tasks"][: args.max_tasks] if args.max_tasks else train["tasks"]
    jobs = []
    for item in moments:
        for k in range(args.tries):
            jobs.append(("moment", item, k))
    for item in tasks:
        for k in range(args.tries):
            jobs.append(("task", item, k))

    def trace_path(kind, item, k):
        return os.path.join(trace_dir, f"{item['id']}__try{k}.json")

    pending = [(kind, item, k) for kind, item, k in jobs if not os.path.exists(trace_path(kind, item, k))]
    print(f"total attempts: {len(jobs)}, already done: {len(jobs) - len(pending)}, pending: {len(pending)}", flush=True)

    backend = ChatBackend(args.model, max_tokens=2048)
    results = []
    t0 = time.time()

    def work(job):
        kind, item, k = job
        if stop.is_set():
            return None
        w = worlds[item["world_id"]]
        try:
            if kind == "moment":
                res = run_moment(w, item, backend, temperature=args.temperature)
                score = score_moment(item, res)
                record = {"kind": "moment", "item_id": item["id"], "moment_kind": item["kind"], "variant": item.get("variant"), "world_id": item["world_id"], "try": k, "result": res, "score": score, "passed": score["pass"]}
            else:
                res = run_task(w, item, backend, temperature=args.temperature)
                checks = check_task(item, res)
                record = {"kind": "task", "item_id": item["id"], "template": item["template"], "world_id": item["world_id"], "try": k, "result": res, "score": checks, "passed": checks["score"] == 1.0}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{item['id']} try{k}: {exc}"}
        path = trace_path(kind, item, k)
        with open(path, "w") as f:
            json.dump(record, f, ensure_ascii=False)
        with lock:
            usage_logger.log(args.model, item["id"], res["usage"])
            if usage_logger.total.cost > args.max_cost and not stop.is_set():
                stop.set()
                print(f"COST GUARD: spent ${usage_logger.total.cost:.2f} > ${args.max_cost:.2f}; stopping new work", flush=True)
        return {"passed": record["passed"], "kind": kind, "sub": item.get("kind") or item.get("template"), "cost": res["usage"]["cost_usd"]}

    done = 0
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(work, j) for j in pending]
        for fut in cf.as_completed(futs):
            out = fut.result()
            done += 1
            if out is None:
                continue
            if "error" in out:
                print("ERROR", out["error"], flush=True)
                continue
            results.append(out)
            if done % 25 == 0 or done == len(pending):
                el = time.time() - t0
                print(f"[{done}/{len(pending)}] {el:.0f}s spent=${usage_logger.total.cost:.3f} passed={sum(r['passed'] for r in results)}/{len(results)}", flush=True)

    # summary over all traces on disk
    summary = summarize(trace_dir, args.model)
    summary["run"] = {"model": args.model, "tries": args.tries, "temperature": args.temperature, "seconds": round(time.time() - t0, 1), "usage": usage_logger.total.as_dict()}
    with open(os.path.join(args.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def summarize(trace_dir: str, model: str) -> dict:
    from collections import Counter

    totals = Counter()
    passed = Counter()
    task_check_pass = Counter()
    task_full = 0
    task_n = 0
    for fn in sorted(os.listdir(trace_dir)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(trace_dir, fn)))
        if rec["kind"] == "moment":
            key = "moment:" + rec["moment_kind"]
            totals[key] += 1
            passed[key] += int(rec["passed"])
        else:
            key = "task:" + rec["template"]
            totals[key] += 1
            passed[key] += int(rec["passed"])
            task_n += 1
            task_full += int(rec["passed"])
            for c, v in rec["score"].items():
                if isinstance(v, dict) and v["pass"]:
                    task_check_pass[c] += 1
    out = {"per_item_type": {}}
    for key in sorted(totals):
        out["per_item_type"][key] = {"attempts": totals[key], "passed": passed[key], "pass_rate": round(passed[key] / totals[key], 4)}
    out["task_attempts"] = task_n
    out["task_full_pass"] = task_full
    out["task_check_pass_rate"] = {c: round(task_check_pass[c] / task_n, 4) for c in ("outcome", "coverage", "order", "efficiency", "stopping")} if task_n else {}
    out["total_attempts"] = sum(totals.values())
    out["total_passed"] = sum(passed.values())
    return out


if __name__ == "__main__":
    main()
