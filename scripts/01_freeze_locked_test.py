#!/usr/bin/env python3
"""Step 3 (first): freeze the locked test BEFORE any training data is made.

Writes data/locked_test.json (worlds + 50 moments + 15 tasks) and a sha256
fingerprint. Later scripts refuse to run if the file's fingerprint changed.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opsdesk.datasets import DATA, build_locked_test, canonical_sha, save_json  # noqa: E402

if __name__ == "__main__":
    path = os.path.join(DATA, "locked_test.json")
    if os.path.exists(path) and "--force" not in sys.argv:
        raise SystemExit(f"{path} already exists and is frozen. Refusing to overwrite (use --force only before any run).")
    locked = build_locked_test()
    locked["fingerprint_sha256"] = canonical_sha({k: locked[k] for k in ("worlds", "moments", "tasks")})
    save_json(path, locked)
    print(f"wrote {path}")
    print(f"  worlds: {len(locked['worlds'])}, moments: {len(locked['moments'])}, tasks: {len(locked['tasks'])}")
    print(f"  fingerprint_sha256: {locked['fingerprint_sha256']}")
    with open(os.path.join(DATA, "locked_test.sha256"), "w") as f:
        f.write(locked["fingerprint_sha256"] + "\n")
