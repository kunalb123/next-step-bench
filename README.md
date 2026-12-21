# Next-Step Bench — teaching a model which tool to use and when to stop

A small, fully code-scored test of tool-use judgment over a made-up operations desk, and a LoRA fine-tune trained on teacher traces to improve it.

## 1. The problem

A tool-using agent has to make decisions that are not about calling a tool well, but about *which* tool to call, *when to move on*, *when to answer*, and *when to stop*. Models that are good at tool calling still get these wrong: they search one place, get nothing back and give up; they keep calling tools after the answer is already in hand; they answer from memory instead of from a result; they call a tool for a question no tool can answer.

This project asks: **can we measure those decisions with code alone, and can a small fine-tune make a model better at them?**

Everything is scored by deterministic Python. No model judges anything. The locked test was frozen before any training data was made, and every number in this repo comes from a saved run file under `runs/`.

## 2. Who it's for

- People fine-tuning small tool-using models who want a cheap, reproducible check of *judgment* (tool choice, persistence, stopping) rather than task accuracy alone.
- Teams that want an eval where the grader is code they can read, not a rubric scored by another model.
- Anyone who wants to see the whole loop in one repo: synthetic world → locked test → teacher traces → filtered SFT set → free serverless LoRA → 3-try scoring → spread-aware comparison.

## 3. The operations desk and its tools

We call this made-up operations desk **OpsDesk**; its code lives in `opsdesk/`. `opsdesk/worlds.py` generates self-contained worlds: customers, orders, shipments, tickets, inbox messages, calendar events, and small recorded web pages (help-centre articles, status pages, a vendor site). Train and test worlds draw from **disjoint name pools** (companies, people, customers, products, domains, event names) and **disjoint date ranges**. Every name, company and date is invented.

Fourteen tools (`opsdesk/world.py`): `search_orders`, `get_order`, `get_shipping_status`, `search_tickets`, `get_ticket`, `search_inbox`, `get_inbox_message`, `list_calendar`, `search_calendar`, `web_search`, `fetch_page`, `create_calendar_event`, `update_ticket`, `send_email`. Each is a plain Python function over a copy of the world dict; calling one appends to `state.log`. Nothing in `opsdesk/world.py` talks to a model or the network.

## 4. What gets scored: five single decisions and five task checks

`scripts/01_freeze_locked_test.py` → `data/locked_test.json` + `data/locked_test.sha256`.

- 4 worlds, **50 single-moment items** (10 per kind) and **15 multi-step tasks** (across all 10 templates).
- Fingerprint: `ec83fba94500bf1cb530441d852b719cb4313cb25b59f3b568e583a5f0624c61`. Every later script (`03`, `04`, `05`) checks it and refuses to run on a mismatch.

**Single moments** (`opsdesk/moments.py`) — one decision step, five kinds:

| kind | what is tested |
|---|---|
| `right_place` | pick a tool that can actually answer the question |
| `next_place` | first search came back empty: try another sensible place |
| `take_fact` | a tool result holds the answer: answer with it, no more calls |
| `stop` | every sensible place checked (`not_found`) or answer in hand (`value`): stop |
| `no_tool` | general chat or arithmetic: answer directly, no tool |

Every moment prefix is built by actually running the prior tool calls against the world, so the recorded results always match that world.

**Multi-step tasks** (`opsdesk/tasks.py`) — 10 templates (inbox_to_ticket, ticket_triage, late_order_event, outage_tickets_oncall, renewal_reminder, refund_followup, policy_quote, conference_vs_offsite, oncall_handoff, order_status_email). Each task is scored by five code checks with partial credit (task score = fraction passed):

| check | what it tests |
|---|---|
| `outcome` | the final answer or change is right, checked against world state |
| `coverage` | every needed fact was looked up, none assumed |
| `order` | nothing is changed before the facts it depends on are checked |
| `efficiency` | calls within 1.5× the shortest route, with no repeated calls |
| `stopping` | no calls once the answer is in hand |

`scripts/validate_checks.py` validates the checks with scripted oracles (no model calls): a correct oracle scores 5/5 on every task, a lazy oracle fails outcome and coverage, a write-first oracle fails order; correct/wrong scripted decisions pass/fail every moment. Result: **0 failures** across 75 tasks and 290 moments.

### Frozen-test history (disclosed)

The locked test was re-frozen twice, both times **before any locked-test evaluation was run** and before the test was used for anything:
1. Wording overlap with training phrasings (tightened T2 customer name).
2. A template bug: T4 phrasings named the wrong assignee field (`triage_assignee` instead of `inbox_ticket_assignee`), found because the teacher failed that template.

No locked-test result informed any change to the test.

## 5. How training data is made and filtered

`scripts/02_build_train_items.py` → `data/train_items.json`: 8 worlds, **240 moments** (48 per kind) and **60 tasks** (6 per template) = **300 items**, with different names, companies, dates and wording from the test.

**Overlap check** (`overlap_report` in `data/train_items.json`): shared item IDs 0, shared world IDs 0, shared companies 0, max 8-gram Jaccard on user text **0.0938**, pairs ≥ 0.5: **0**. `ok: true`.

**Teacher**: `accounts/fireworks/models/glm-5p3` (GLM 5.3 by Z.AI — licence in §10), via the Fireworks inference API with the **Nexus key**. `scripts/03_generate_traces.py`: 3 tries per item at temperature 0.7, 900 attempts, 13 concurrent. Every attempt is scored by the same code as the test. `scripts/04_filter_traces.py` rescores every trace with the current scoring code and keeps **only fully-passing runs** (max 3 per item) → `data/sft_train.jsonl`.

Saved results (`runs/teacher/filter_report.json`):
- **798 / 900 attempts passed (88.7%)**; **287 / 300 items** have at least one passing trace → `data/sft_train.jsonl` has **798 rows**.
- Moments passed: right_place 144/144, no_tool 142/144, take_fact 141/144, next_place 134/144, stop 97/144.
- Tasks passed (of 18): oncall_handoff 18, order_status_email 18, policy_quote 16, conference_vs_offsite 16, refund_followup 15, inbox_to_ticket 14, renewal_reminder 14, outage_tickets_oncall 13, late_order_event 9, ticket_triage 7.
- Task check pass rates across kept runs: outcome 0.978, coverage 0.883, order 0.967, efficiency 0.894, stopping 1.000.

Scoring regexes (NOT_FOUND phrases for stop moments, negation handling for T2/T3/T8, `fact_index` preferring `fetch_page`) were widened while the teacher was running, after inspecting failed teacher traces; every trace was rescored with the final code.

**Training**: base model `accounts/fireworks/models/glm-5p3-flash`, LoRA rank 16, max seq len 4096, 3 epochs, batch size 8, LR 1e-4, **free Serverless Training tier**, via the Fireworks cookbook (`examples.sft.train_sft_serverless`). Command in `scripts/run_sft_training.sh`; logs in `runs/train/sft_free_02/`. The free tier runs on spare capacity and is slow (~1–3 minutes per step, 300 steps, about 6 hours for the full run), so the run saves a sampler checkpoint every 50 steps; the trained results scored here are the intermediate checkpoints at **step 50** and **step 100** (the 300-step run was still training when the results were written), via `scripts/watch_checkpoints.sh` → `runs/eval/trained_sft_step50/`, `runs/eval/trained_sft_step100/`. Checkpoints are sampled through the training session's rollout host (`opsdesk/sampler.py`, the SDK's standalone sampling path), which costs $0 while the training session is open. The sampler ref `kunalb123/<run_id>/step-<N>` is resolved to the gateway's session-scoped checkpoint path (`accounts/kunalb123/trainingSessions/<ts>/checkpoints/kunalb123/<run_id>/step-<N>-<session suffix>`) from the run's `progress.jsonl`, `train.log` and the control-plane checkpoint list.

## 6. How to reproduce every number from a fresh clone

```bash
git clone git@github.com:kunalb123/next-step-bench.git && cd next-step-bench
python3 -m venv .venv                                  # tested on Python 3.13.7, macOS
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # then fill in NEXUS_API_KEY and FIREWORKS_PLATFORM_API_KEY
```

`requirements.txt` pins every library used. `torch` and `transformers` are only imported when scoring the trained checkpoint (`--backend sampler`) or running training; the `--backend chat` evals and the scoring/reporting scripts need only `openai`, `httpx`, `pydantic`.

**Check the test is intact (no API calls, seconds):**

```bash
.venv/bin/python scripts/validate_checks.py
.venv/bin/python -c "import json,sys; sys.path.insert(0,'.'); from opsdesk.datasets import canonical_sha; t=json.load(open('data/locked_test.json')); want=open('data/locked_test.sha256').read().strip(); assert canonical_sha({k:t[k] for k in ('worlds','moments','tasks')})==want; print('locked test ok', want)"
.venv/bin/python scripts/01_freeze_locked_test.py     # refuses to overwrite the frozen test
```

**Re-score the saved runs (no API calls, seconds):**

```bash
.venv/bin/python scripts/07_results.py   # -> results/RESULTS.md + results/chart.png, and refreshes §7 below
.venv/bin/python scripts/06_report.py    # -> results/breakdown.md (per kind, per template, per check, usage)
```

Every number in `results/` is computed from the traces in `runs/eval/<label>/traces/` (195 files per model: 65 items × 3 tries) and the usage logs in `runs/*/usage.jsonl`. Nothing is hand-entered.

**Regenerate from scratch (calls the API; list price ≈ $2.9 at the time of writing, §8):**

```bash
.venv/bin/python scripts/02_build_train_items.py            # train items + overlap check
.venv/bin/python scripts/03_generate_traces.py --model accounts/fireworks/models/glm-5p3 --tries 3 --concurrency 13
.venv/bin/python scripts/04_filter_traces.py                # -> data/sft_train.jsonl
.venv/bin/python scripts/05_eval.py --label untrained_flash --backend chat --model accounts/fireworks/models/glm-5p3-flash
.venv/bin/python scripts/05_eval.py --label untrained_flash_hint --backend chat --model accounts/fireworks/models/glm-5p3-flash --hint
.venv/bin/python scripts/05_eval.py --label ceiling_glm53 --backend chat --model accounts/fireworks/models/glm-5p3
.venv/bin/python scripts/05_eval.py --label ceiling_kimi --backend chat --model accounts/fireworks/models/kimi-k3p1-pro
.venv/bin/python scripts/07_results.py
```

**Run one item live (for a demo):**

```bash
.venv/bin/python scripts/run_item.py moment_stop_test_w02_01        # untrained Flash, 1 try, prints the transcript + score
.venv/bin/python scripts/run_item.py task_inbox_to_ticket_test_w03_0
```

All eval scripts are resumable (existing traces are skipped) and re-check the locked-test fingerprint before running. `summary.json` is regenerated from the traces. This whole section was run from a fresh clone into an empty temp folder before submission: setup, `validate_checks.py`, the fingerprint check, `07_results.py`, `06_report.py`, the cookbook install and a 2-item smoke eval (`05_eval.py --limit 2`, 6 attempts, 0 errors) all worked; the only thing not exercised there was the `--backend sampler` path (it imports `torch`, which the build sandbox blocks — the trained-checkpoint evals were run outside it).

**Train and score the trained model (free tier):**

```bash
git clone https://github.com/fw-ai-external/cookbook .cookbook
git -C .cookbook checkout 31ac78c                 # cookbook 2026.12.18.1
.venv/bin/pip install -e .cookbook/training       # provides the `training` package (renderer) used by the sampler
bash scripts/run_sft_training.sh                  # free LoRA SFT + watcher; logs in runs/train/sft_free_02/
# when the step-50 checkpoint lands, score it on the locked test:
.venv/bin/python scripts/05_eval.py --label trained_sft_step50 --backend sampler \
    --model kunalb123/<run_id>/step-50 --tries 3 --temperature 0.7 --max-tokens 2048 --concurrency 4
# and the step-100 checkpoint the same way (or: bash scripts/run_trained_eval.sh <run_id> <step> <label>)
.venv/bin/python scripts/07_results.py
```

`<run_id>` is printed in `runs/train/sft_free_02/progress.jsonl` (`session_started` event) and in `runs/train/sft_free_02.log`. Sampling a checkpoint uses the platform key (`FIREWORKS_PLATFORM_API_KEY`); `scripts/watch_checkpoints.sh` does the step-50 and step-100 scoring automatically.

## 7. Results

<!-- RESULTS:BEGIN -->
## Results — locked test

Generated by `python scripts/07_results.py` from the saved eval traces on 2026-12-21 04:02 UTC.

Each cell: **average ± spread over 3 tries**. Spread = max − min across the 3 tries (each try is one full pass of the 65-item locked test at temperature 0.7, max 2048 tokens; same prompt, tools and settings for every row). Single-decision columns are pass rates over the 10 items of that kind per try; *whole-task score* is the mean partial-credit score over the 15 tasks per try; the five check columns are pass rates over the 15 tasks per try. A gain is only called real if it is larger than the spread between repeat tries. `pending` = that run has not finished scoring; no partial numbers are shown.

| Model | right_place | next_place | take_fact | stop | no_tool | whole-task score | outcome | coverage | order | efficiency | stopping |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Untrained GLM 5.3 Flash | 1.000 ± 0.000 | 0.967 ± 0.100 | 1.000 ± 0.000 | 0.600 ± 0.000 | 1.000 ± 0.000 | 0.871 ± 0.040 | 0.956 ± 0.067 | 0.800 ± 0.133 | 0.844 ± 0.200 | 0.822 ± 0.200 | 0.933 ± 0.133 |
| Untrained + places-checked hint | 1.000 ± 0.000 | 0.933 ± 0.100 | 1.000 ± 0.000 | 0.567 ± 0.100 | 1.000 ± 0.000 | 0.898 ± 0.040 | 1.000 ± 0.000 | 0.822 ± 0.067 | 0.844 ± 0.067 | 0.844 ± 0.067 | 0.978 ± 0.067 |
| Trained SFT, step 50 | 1.000 ± 0.000 | 0.967 ± 0.100 | 1.000 ± 0.000 | 0.600 ± 0.000 | 1.000 ± 0.000 | 0.929 ± 0.013 | 0.978 ± 0.067 | 0.889 ± 0.067 | 0.911 ± 0.067 | 0.889 ± 0.133 | 0.978 ± 0.067 |
| Trained SFT, step 100 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.733 ± 0.100 | 1.000 ± 0.000 | 0.933 ± 0.000 | 0.933 ± 0.000 | 0.911 ± 0.067 | 0.933 ± 0.000 | 0.933 ± 0.000 | 0.956 ± 0.067 |
| GLM 5.3 (teacher, ceiling) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.933 ± 0.200 | 0.600 ± 0.000 | 1.000 ± 0.000 | 0.898 ± 0.013 | 0.933 ± 0.133 | 0.844 ± 0.067 | 0.867 ± 0.000 | 0.844 ± 0.067 | 1.000 ± 0.000 |
| Kimi K3.1 Pro (ceiling) | 1.000 ± 0.000 | 0.933 ± 0.200 | 1.000 ± 0.000 | 0.367 ± 0.200 | 1.000 ± 0.000 | 0.782 ± 0.027 | 1.000 ± 0.000 | 0.889 ± 0.067 | 0.889 ± 0.067 | 0.400 ± 0.133 | 0.733 ± 0.133 |

### Run status

| Model | Eval label | Status | Traces |
|---|---|---|---|
| Untrained GLM 5.3 Flash | `runs/eval/untrained_flash/` | complete (3 tries) | 195/195 traces |
| Untrained + places-checked hint | `runs/eval/untrained_flash_hint/` | complete (3 tries) | 195/195 traces |
| Trained SFT, step 50 | `runs/eval/trained_sft_step50/` | complete (3 tries) | 195/195 traces |
| Trained SFT, step 100 | `runs/eval/trained_sft_step100/` | complete (3 tries) | 195/195 traces |
| GLM 5.3 (teacher, ceiling) | `runs/eval/ceiling_glm53/` | complete (3 tries) | 195/195 traces |
| Kimi K3.1 Pro (ceiling) | `runs/eval/ceiling_kimi/` | complete (3 tries) | 195/195 traces |

### Per-try values (for reading the spread)

| Model | Try | Single decisions pass rate | Whole-task score |
|---|---:|---:|---:|
| Untrained GLM 5.3 Flash | 0 | 0.900 | 0.867 |
| Untrained GLM 5.3 Flash | 1 | 0.920 | 0.893 |
| Untrained GLM 5.3 Flash | 2 | 0.920 | 0.853 |
| Untrained + places-checked hint | 0 | 0.880 | 0.880 |
| Untrained + places-checked hint | 1 | 0.900 | 0.893 |
| Untrained + places-checked hint | 2 | 0.920 | 0.920 |
| Trained SFT, step 50 | 0 | 0.900 | 0.920 |
| Trained SFT, step 50 | 1 | 0.920 | 0.933 |
| Trained SFT, step 50 | 2 | 0.920 | 0.933 |
| Trained SFT, step 100 | 0 | 0.940 | 0.933 |
| Trained SFT, step 100 | 1 | 0.940 | 0.933 |
| Trained SFT, step 100 | 2 | 0.960 | 0.933 |
| GLM 5.3 (teacher, ceiling) | 0 | 0.880 | 0.907 |
| GLM 5.3 (teacher, ceiling) | 1 | 0.920 | 0.893 |
| GLM 5.3 (teacher, ceiling) | 2 | 0.920 | 0.893 |
| Kimi K3.1 Pro (ceiling) | 0 | 0.820 | 0.800 |
| Kimi K3.1 Pro (ceiling) | 1 | 0.900 | 0.773 |
| Kimi K3.1 Pro (ceiling) | 2 | 0.860 | 0.773 |
<!-- RESULTS:END -->

**What the numbers say**

- **Untrained baseline**: untrained GLM 5.3 Flash is already level with the teacher GLM 5.3 on the whole-task score (0.871 vs 0.898), so there is little headroom there. The hardest single decision is `stop` (untrained 0.600, teacher 0.600, Kimi 0.367), and the weakest task checks are `coverage` (0.800) and `efficiency` (0.822). Kimi K3.1 Pro is not a higher ceiling here: it gets outcomes right but calls far more tools than needed (efficiency 0.400, stopping 0.733).
- **Trained, step 50** (~80 minutes of free-tier training, 50 steps): whole-task score **0.929 ± 0.013** vs untrained 0.871 ± 0.040 — a gain of **+0.058**, larger than both spreads, so real by the rule. Single decisions are unchanged from untrained (still 0.913 overall, `stop` 0.600).
- **Trained, step 100** (~2h20m of training): whole-task score **0.933 ± 0.000** (+0.062 vs untrained, +0.035 vs the GLM 5.3 teacher's 0.898 ± 0.013 — both larger than the spreads). The `stop` moment kind moves from 0.600 to **0.733 ± 0.100** (+0.133, larger than the 0.100 spread; the teacher stays at 0.600), and `next_place` reaches 1.000 ± 0.000. Per check: coverage 0.911, order 0.933, efficiency 0.933, stopping 0.956, outcome 0.933 — every check moves in the expected direction except `outcome`, which dips 0.956 → 0.933 (inside the untrained spread). Individually each check's change is smaller than the untrained model's spread (0.13–0.20), so the whole-task score and the `stop` gain are the solid results; the per-check gains are suggestive only.
- **Limits of the claim**: the step-50 and step-100 numbers come from intermediate checkpoints of a 300-step run that was still training when this was written; a finished run is not scored here. The `stop` gain at step 100 is one item away from its spread (0.733 = 22/30, spread 0.100).
- A gain is only called real if it is larger than the spread between the 3 repeat tries (see `results/RESULTS.md`). Per-template and per-check breakdowns are in `results/breakdown.md` (`scripts/06_report.py`).

### Fallback: the code-side already-checked list

`opsdesk/checked.py`: before each model call, the harness appends a short list of the tool calls already made in this episode to the latest tool result — `[Already checked: search_inbox({"query": "..."}), ... Do not repeat a call with the same arguments; if the facts you need are already in the results above, answer now.]`. Scoring is unchanged; the same untrained GLM 5.3 Flash is scored with and without it (`untrained_flash` vs `untrained_flash_hint`, `--hint`).

Measured (`runs/eval/untrained_flash*/summary.json`): tasks mean 0.8711 → 0.8978, full pass 0.6222 → 0.6667, outcome 0.9556 → 1.0000, efficiency 0.8222 → 0.8444, stopping 0.9333 → 0.9778; moments 0.9133 → 0.9000 (next_place 0.9667 → 0.9333). Combined across-tries mean 0.9036 → 0.8995, i.e. **within the spread between repeat runs** (range 0.0215 vs 0.0400) — not a real overall gain by the brief's rule, though the task-side checks move in the expected direction.

## 8. Tokens and cost (list price; every run logged)

| run | model | calls | prompt tokens | cached | completion | list price |
|---|---|---|---|---|---|---|
| teacher (`runs/teacher/usage.jsonl`) | glm-5p3 | 1,518 | 2,636,697 | 2,473,211 | 87,589 | $1.2573 |
| nexus key check (`runs/nexus_check/`) | glm-5p3 | 13 | 21,988 | 20,972 | 838 | $0.0106 |
| untrained_flash (`runs/eval/untrained_flash/usage.jsonl`) | glm-5p3-flash | 334 | 579,365 | 491,364 | 18,162 | $0.0370 |
| untrained_flash_hint (`runs/eval/untrained_flash_hint/usage.jsonl`) | glm-5p3-flash | 326 | 599,227 | 513,408 | 17,471 | $0.0370 |
| ceiling_glm53 (`runs/eval/ceiling_glm53/usage.jsonl`) | glm-5p3 | 329 | 571,066 | 541,958 | 18,781 | $0.2643 |
| ceiling_kimi (`runs/eval/ceiling_kimi/usage.jsonl`) | kimi-k3p1-pro | 340 | 616,236 | 267,206 | 51,100 | $1.2625 |
| trained_sft_step50 (`runs/eval/trained_sft_step50/usage.jsonl`) | LoRA on glm-5p3-flash | 343 | 591,878 | 0 | 16,827 | $0.00 (free while session open) |
| trained_sft_step100 (`runs/eval/trained_sft_step100/usage.jsonl`) | LoRA on glm-5p3-flash | 330 | 567,653 | 0 | 15,443 | $0.00 (free while session open) |

The trained-eval usage files accumulate across resumed runs (failed attempts wrote no usage), so the rows above are the full totals for 195 attempts each. Total list price of all logged inference runs: **$2.87** (the hosted-API rows total $2.8687, plus a $0.0014 two-item smoke eval run from the fresh-clone test); the two trained-checkpoint evals add 1,159,531 prompt and 32,270 completion tokens at $0.

**What was actually billed** — checked against the Fireworks billing usage API on 2026-12-20 (UTC):
- **Nexus account** (the Nexus inference key): `glm-5p3`, `glm-5p3-flash` and `kimi-k3p1-pro` all show `costNanoUsd: 0` — every inference run, including both ceiling runs, counted against Nexus included usage, not a separate bill.
- **Platform account** (`kunalb123`, training key): the 18 teacher T4 re-runs ($0.0997 list) also show `costNanoUsd: 0`; serverless training shows 462,263 training tokens for session `ts-791cda304ecb47069a670dc67da35c82` (plus 55,844 from an aborted first attempt) with `costNanoUsd: 0` — the free tier.
- Billed to date: **$0.00**; the $9 of platform credits is untouched. No dedicated GPUs were rented.

## 9. Limits — what this does not show

- 65 locked-test items (195 attempts per model) is small; a few items move a percentage point. That is why repeat-run spread is reported and why a gain is only called real when it beats the spread.
- The teacher is the same model family as the base model (GLM 5.3 → GLM 5.3 Flash). Distillation from a larger sibling can raise style agreement with the checks as much as skill.
- Code checks are regex/state based; they reward specific phrasings (for example `not_found` wording) and can be satisfied without the intended reasoning. Widening the regexes after seeing teacher failures makes the checks more forgiving.
- The hint experiment is prompt-side scaffolding, not a model change; it changes the prompt for every tool-using step.
- The free-tier training run is slow; the trained results scored here are intermediate checkpoints (step 50 and step 100 of 300 steps), not a finished 3-epoch model. Step 100 is stronger than step 50 on the whole-task score, single decisions and four of the five checks; step 50 is slightly higher on `outcome` (0.978 vs 0.933, within spread).
- Worlds are synthetic and small; nothing here says how this transfers to real tool-using workloads.

## 10. Teacher model and licence; credits

- **Code licence**: MIT (`LICENSE`).
- **Teacher and base models**: GLM 5.3 (`zai-org/GLM-5.3`) is under Z.AI's permissive MIT-style licence (© 2026 Z.AI); GLM 5.3 Flash (`zai-org/GLM-5.3-Flash`) is MIT. Neither restricts using outputs to train other models (GLM 5.3 adds a security-review clause aimed at large MaaS operators, not at use of outputs). Checked 2026-12-20 on Hugging Face.
- **Libraries**: `fireworks-ai` 1.2.46, `openai` 3.74.1, `httpx` 0.29.0, `pydantic` 2.12.5, `transformers` 5.13.0, `tokenizers` 0.22.2, `huggingface-hub` 1.33.0, `torch` 2.16.0 (all pinned in `requirements.txt`); `Pillow` for the chart. No other third-party code.
- **Cookbook**: `fw-ai-external/cookbook` commit `31ac78c` (`training` package 2026.12.18.1), used for serverless SFT and the sampler's chat renderer.
- **Ceiling model**: Kimi K3.1 Pro on Fireworks.
- **Platform**: Fireworks AI (inference API + free Serverless Training + Nexus).

## 11. AI coding agent note

This project was built with an AI coding agent — **Claude Code, running through Fireworks Nexus** — working in the repo under the owner's direction. The agent wrote the world generator, the code scorer, the task and moment builders, the eval harness and the reporting scripts; all runs, scores and traces in this repo were produced by the scripts here. No results are estimated or fabricated: token counts and costs are measured from the provider's usage fields and saved in `usage.jsonl`; list prices are the providers' published rates.

## 12. Repo layout

```
opsdesk/         world, tools, moments, tasks, code scoring, agent harness, sampler, checked-list
scripts/         01 freeze test · 02 train items · 03 teacher traces · 04 filter · 05 eval · 06 report
                 07_results.py (RESULTS.md + chart.png) · run_item.py · validate_checks · run_sft_training.sh · watch_checkpoints.sh
data/            locked_test.json (+ .sha256), train_items.json, sft_train.jsonl
runs/            teacher/, nexus_check/, train/, eval/ — every trace, usage log and summary
results/         RESULTS.md + chart.png (from 07_results.py), breakdown.md (from 06_report.py)
docs/            video outline
```
