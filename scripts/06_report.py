#!/usr/bin/env python3
"""Build results/breakdown.md from the saved eval run files (no model calls).

Reads runs/eval/<label>/summary.json and aggregates usage from
runs/eval/<label>/usage.jsonl. Every number in the results section of the
README comes from this output.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "runs", "eval")
LABELS = [
    ("untrained_flash", "GLM 5.3 Flash (untrained)"),
    ("untrained_flash_hint", "GLM 5.3 Flash + already-checked hint"),
    ("trained_sft", "GLM 5.3 Flash + SFT LoRA (free tier)"),
    ("ceiling_glm53", "GLM 5.3 (teacher, ceiling)"),
    ("ceiling_kimi", "Kimi K3.1 Pro (ceiling)"),
]
KINDS = ["right_place", "next_place", "take_fact", "stop", "no_tool"]
CHECKS = ["outcome", "coverage", "order", "efficiency", "stopping"]


def usage_total(label: str) -> dict:
    tot = {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    path = os.path.join(EVAL, label, "usage.jsonl")
    if not os.path.exists(path):
        return tot
    for line in open(path):
        u = json.loads(line)
        if u.get("event") != "usage":
            continue
        tot["calls"] += int(u.get("calls", 1) or 1)
        tot["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
        tot["cached_tokens"] += int(u.get("cached_tokens", 0) or 0)
        tot["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)
        tot["cost_usd"] += float(u.get("cost_usd", 0) or 0)
    tot["cost_usd"] = round(tot["cost_usd"], 4)
    return tot


def fmt(x, nd=4):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    out = ["# Next-Step Bench — results breakdown (generated from runs/eval/*/summary.json by scripts/06_report.py)", ""]
    rows, kind_rows, check_rows, tmpl_rows, usage_rows = [], [], [], [], []
    for label, name in LABELS:
        p = os.path.join(EVAL, label, "summary.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        at = s.get("across_tries", {})
        comb = at.get("combined", {})
        rows.append(
            f"| {name} | {s['attempts']} | {fmt(s['moments']['pass_rate'])} | {fmt(s['tasks']['mean_score'])} | "
            f"{fmt(s['tasks']['full_pass_rate'])} | {fmt(comb.get('mean'))} [{fmt(comb.get('min'))}–{fmt(comb.get('max'))}] | "
            f"{fmt(comb.get('range'))} | {fmt(s['spread']['moment_mean_within_item_range'], 3)} / {fmt(s['spread']['task_mean_within_item_range'], 3)} |"
        )
        kind_rows.append("| " + name + " | " + " | ".join(fmt(s["moments"]["per_kind"].get(k, {}).get("pass_rate")) for k in KINDS) + " |")
        check_rows.append("| " + name + " | " + " | ".join(fmt(s["tasks"]["per_check_pass_rate"].get(c)) for c in CHECKS) + " |")
        u = usage_total(label)
        usage_rows.append(
            f"| {label} | {s['run']['model']} | {u['calls']} | {u['prompt_tokens']:,} | {u['cached_tokens']:,} | {u['completion_tokens']:,} | ${u['cost_usd']:.4f} |"
        )
        for t, v in s["tasks"]["per_template"].items():
            tmpl_rows.append((t, name, v["mean_score"], v["n"]))

    out += ["## Overall", "",
            "| model | attempts | moments pass | tasks mean | tasks full pass | combined across tries [min–max] | across-try range | within-item mean range (moments / tasks) |",
            "|---|---|---|---|---|---|---|---|---|", *rows, ""]
    out += ["## Moments by kind", "", "| model | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS), *kind_rows, ""]
    out += ["## Task checks", "", "| model | " + " | ".join(CHECKS) + " |", "|---|" + "---|" * len(CHECKS), *check_rows, ""]
    out += ["## Task score by template", "", "| template | model | mean score | attempts |", "|---|---|---|---|"]
    for t, name, ms, n in sorted(tmpl_rows):
        out.append(f"| {t} | {name} | {fmt(ms)} | {n} |")
    out += ["", "## Usage (list price, from usage.jsonl)", "",
            "| run | model | calls | prompt tokens | cached | completion | list price |", "|---|---|---|---|---|---|---|", *usage_rows, ""]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    dst = os.path.join(ROOT, "results", "breakdown.md")
    open(dst, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
