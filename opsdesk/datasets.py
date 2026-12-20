"""Build the locked test and the training items; check them for overlap."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re

from .moments import KINDS, build_moments
from .tasks import TASK_NAMES, build_task
from .worlds import make_worlds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

TEST_SEED_BASE = 90000
TRAIN_SEED_BASE = 10000

N_TEST_WORLDS = 4
N_TEST_MOMENTS_PER_KIND = 10   # 50 moments
N_TEST_TASKS = 15

N_TRAIN_WORLDS = 8
N_TRAIN_MOMENTS_PER_KIND = 6   # 30 per world -> 240
N_TRAIN_TASK_WORLDS = 6        # 10 templates x 6 worlds -> 60


def _test_worlds() -> list[dict]:
    return make_worlds("test", N_TEST_WORLDS, TEST_SEED_BASE)


def _train_worlds() -> list[dict]:
    return make_worlds("train", N_TRAIN_WORLDS, TRAIN_SEED_BASE)


def build_locked_test() -> dict:
    worlds = _test_worlds()
    moments = []
    for w_i, w in enumerate(worlds):
        ms = build_moments(w, "test", per_kind=6, offset=w_i * 2)
        by_kind = {k: [m for m in ms if m["kind"] == k] for k in KINDS}
        # 3, 3, 2, 2 moments of each kind from worlds 1..4 -> 10 per kind
        take = [3, 3, 2, 2][w_i]
        for k in KINDS:
            moments.extend(by_kind[k][:take])
    assert len(moments) == N_TEST_MOMENTS_PER_KIND * len(KINDS), len(moments)

    tasks = []
    # 5 templates get two instances (different worlds, different phrasing); 5 get one.
    double = set(TASK_NAMES[:5])
    w_idx = 0
    for t_i, name in enumerate(TASK_NAMES):
        n_inst = 2 if name in double else 1
        for j in range(n_inst):
            w = worlds[w_idx % len(worlds)]
            w_idx += 1
            tasks.append(build_task(w, name, phrasing_idx=j, split="test"))
    assert len(tasks) == N_TEST_TASKS, len(tasks)
    return {
        "name": "locked_test",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "worlds": worlds,
        "moments": moments,
        "tasks": tasks,
    }


def build_train_items() -> dict:
    worlds = _train_worlds()
    moments = []
    for w_i, w in enumerate(worlds):
        moments.extend(build_moments(w, "train", per_kind=N_TRAIN_MOMENTS_PER_KIND, offset=w_i * 3))
    tasks = []
    for t_i, name in enumerate(TASK_NAMES):
        for j in range(N_TRAIN_TASK_WORLDS):
            w = worlds[(t_i + j) % len(worlds)]
            tasks.append(build_task(w, name, phrasing_idx=j, split="train"))
    return {
        "name": "train_items",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "worlds": worlds,
        "moments": moments,
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# Overlap checks
# ---------------------------------------------------------------------------

def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def _item_text(item: dict) -> str:
    if item["kind"] == "task":
        return item["user_message"]
    return " ".join(m.get("content", "") for m in item["prefix"] if m["role"] == "user")


def overlap_report(locked: dict, train: dict) -> dict:
    test_ids = {m["id"] for m in locked["moments"]} | {t["id"] for t in locked["tasks"]}
    train_ids = {m["id"] for m in train["moments"]} | {t["id"] for t in train["tasks"]}
    test_worlds = {w["world_id"] for w in locked["worlds"]}
    train_worlds = {w["world_id"] for w in train["worlds"]}
    test_companies = {w["company"] for w in locked["worlds"]}
    train_companies = {w["company"] for w in train["worlds"]}

    # n-gram overlap on the user-facing text
    train_grams = [_ngrams(_item_text(i)) for i in train["moments"] + train["tasks"]]
    max_jacc, n_high = 0.0, 0
    for item in locked["moments"] + locked["tasks"]:
        g = _ngrams(_item_text(item))
        if not g:
            continue
        for tg in train_grams:
            if not tg:
                continue
            j = len(g & tg) / len(g | tg)
            if j > max_jacc:
                max_jacc = j
            if j >= 0.5:
                n_high += 1
    return {
        "shared_item_ids": sorted(test_ids & train_ids),
        "shared_world_ids": sorted(test_worlds & train_worlds),
        "shared_companies": sorted(test_companies & train_companies),
        "max_8gram_jaccard_user_text": round(max_jacc, 4),
        "pairs_with_jaccard_ge_0.5": n_high,
        "ok": not (test_ids & train_ids) and not (test_worlds & train_worlds) and not (test_companies & train_companies) and n_high == 0,
    }


def canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
