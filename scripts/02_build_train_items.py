#!/usr/bin/env python3
"""Build the training items (separate worlds, names and wording) and check overlap
against the frozen locked test."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opsdesk.datasets import DATA, build_train_items, overlap_report, save_json  # noqa: E402
from collections import Counter  # noqa: E402

if __name__ == "__main__":
    locked_path = os.path.join(DATA, "locked_test.json")
    locked = json.load(open(locked_path))
    with open(os.path.join(DATA, "locked_test.sha256")) as f:
        expected = f.read().strip()
    from opsdesk.datasets import canonical_sha

    actual = canonical_sha({k: locked[k] for k in ("worlds", "moments", "tasks")})
    if actual != expected:
        raise SystemExit("locked_test.json fingerprint mismatch — the locked test was modified!")

    train = build_train_items()
    report = overlap_report(locked, train)
    train["overlap_report"] = report
    save_json(os.path.join(DATA, "train_items.json"), train)
    print("moments by kind:", Counter(m["kind"] for m in train["moments"]))
    print("tasks by template:", Counter(t["template"] for t in train["tasks"]))
    print("total train items:", len(train["moments"]) + len(train["tasks"]))
    print("overlap report:", json.dumps(report, indent=1))
    if not report["ok"]:
        raise SystemExit("overlap check failed")
