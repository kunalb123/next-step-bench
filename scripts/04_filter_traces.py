#!/usr/bin/env python3
"""Step 5: score every teacher trace with code and keep only fully-passing runs.

Writes:
  data/sft_train.jsonl        one {"messages": [...], "tools": [...]} row per kept trace
  runs/teacher/filter_report.json  counts of attempts/kept per item type and template

Usage:
  python scripts/04_filter_traces.py [--run-dir runs/teacher] [--max-per-item 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from opsdesk.scoring import score_moment  # noqa: E402
from opsdesk.tasks import check_task  # noqa: E402
from opsdesk.world import OPENAI_TOOLS  # noqa: E402
from opsdesk.worlds import system_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "teacher"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sft_train.jsonl"))
    ap.add_argument("--report", default=os.path.join(ROOT, "runs", "teacher", "filter_report.json"))
    ap.add_argument("--max-per-item", type=int, default=3)
    args = ap.parse_args()

    train = json.load(open(os.path.join(ROOT, "data", "train_items.json")))
    worlds = {w["world_id"]: w for w in train["worlds"]}
    items = {it["id"]: ("moment", it) for it in train["moments"]}
    items.update({it["id"]: ("task", it) for it in train["tasks"]})

    trace_dir = os.path.join(args.run_dir, "traces")
    attempts = Counter()
    passed = Counter()
    kept = Counter()
    kept_per_item = defaultdict(list)
    check_pass = Counter()
    task_attempts = 0
    rescored = []
    for fn in sorted(os.listdir(trace_dir)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(trace_dir, fn)))
        kind, item = items[rec["item_id"]]
        res = rec["result"]
        if kind == "moment":
            score = score_moment(item, res)
            ok = bool(score["pass"])
            key = "moment:" + item["kind"]
        else:
            score = check_task(item, res)
            ok = score["score"] == 1.0
            key = "task:" + item["template"]
            task_attempts += 1
            for c, v in score.items():
                if isinstance(v, dict) and v["pass"]:
                    check_pass[c] += 1
        attempts[key] += 1
        passed[key] += int(ok)
        rescored.append({"file": fn, "item_id": rec["item_id"], "kind": kind, "passed": ok, "score": score})
        if ok and len(kept_per_item[rec["item_id"]]) < args.max_per_item:
            kept_per_item[rec["item_id"]].append((fn, kind, item, res))
            kept[key] += 1

    rows = 0
    with open(args.out, "w") as f:
        for item_id in sorted(kept_per_item):
            for fn, kind, item, res in kept_per_item[item_id]:
                world = worlds[item["world_id"]]
                if kind == "moment":
                    messages = [{"role": "system", "content": system_prompt(world)}] + list(item["prefix"]) + [res["assistant"]]
                else:
                    messages = res["messages"]
                f.write(json.dumps({"messages": messages, "tools": OPENAI_TOOLS, "meta": {"item_id": item_id, "source": fn}}, ensure_ascii=False) + "\n")
                rows += 1

    report = {
        "run_dir": args.run_dir,
        "total_attempts": sum(attempts.values()),
        "total_passed": sum(passed.values()),
        "sft_rows": rows,
        "items_total": len(items),
        "items_with_a_passing_trace": len(kept_per_item),
        "per_type": {k: {"attempts": attempts[k], "passed": passed[k], "kept": kept[k], "pass_rate": round(passed[k] / attempts[k], 4)} for k in sorted(attempts)},
        "task_check_pass_rate": {c: round(check_pass[c] / task_attempts, 4) for c in ("outcome", "coverage", "order", "efficiency", "stopping")} if task_attempts else {},
    }
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    json.dump(report, open(args.report, "w"), indent=1)
    json.dump(rescored, open(os.path.join(args.run_dir, "rescored.json"), "w"), indent=0)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
