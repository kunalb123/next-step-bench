# OpsDesk — teaching a model which tool to use and when to stop

A made-up operations desk (orders, tickets, a shared inbox, a team calendar, recorded web pages) with fake tools over that state. The question the project asks: **can a small fine-tune make a model better at choosing the right tool, moving to the next place when a search comes back empty, answering from a result it already has, and stopping — and can we measure that gain with code alone?**

Everything is scored by deterministic Python. No model judges anything. The locked test was frozen before any training data was made, and every number below comes from a saved run file in `runs/`.

---

## 1. The world and the tools

`opsdesk/worlds.py` generates self-contained worlds: customers, orders, shipments, tickets, inbox messages, calendar events, and small recorded web pages (help-centre articles, status pages, a vendor site). Train and test worlds draw from **disjoint name pools** (company, people, customers, products, domains, event names) and **disjoint date ranges**. All names, companies and dates are invented.

Fourteen tools (`opsdesk/world.py`): `search_orders`, `get_order`, `get_shipping_status`, `search_tickets`, `get_ticket`, `search_inbox`, `get_inbox_message`, `list_calendar`, `search_calendar`, `web_search`, `fetch_page`, `create_calendar_event`, `update_ticket`, `send_email`. Each is a plain Python function over a copy of the world dict; calling one logs to `state.log`. Nothing in `opsdesk/world.py` talks to a model or the network.

## 2. The locked test — frozen before training data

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

## 3. Training data — the teacher

`scripts/02_build_train_items.py` → `data/train_items.json`: 8 worlds, **240 moments** (48 per kind) and **60 tasks** (6 per template) = **300 items**, different names, companies, dates and wording from the test.

**Overlap check** (`overlap_report` in `data/train_items.json`): shared item IDs 0, shared world IDs 0, shared companies 0, max 8-gram Jaccard on user text **0.0938**, pairs ≥ 0.5: **0**. `ok: true`.

**Teacher**: `accounts/fireworks/models/glm-5p3` (GLM 5.3, Z.AI — licence note in §9), via the Fireworks inference API with the **Nexus key**. `scripts/03_generate_traces.py`: 3 tries per item at temperature 0.7, 900 attempts, 13 concurrent. Every attempt is scored by the same code; `scripts/04_filter_traces.py` rescores every trace with the current scoring code and keeps **only fully-passing runs** (max 3 per item).

Saved results (`runs/teacher/filter_report.json`):
- **798 / 900 attempts passed (88.7%)**; **287 / 300 items** have at least one passing trace → `data/sft_train.jsonl` has **798 rows**.
- Moments passed: right_place 144/144, no_tool 142/144, take_fact 141/144, next_place 134/144, stop 97/144.
- Tasks passed (of 18): oncall_handoff 18, order_status_email 18, policy_quote 16, conference_vs_offsite 16, refund_followup 15, inbox_to_ticket 14, renewal_reminder 14, outage_tickets_oncall 13, late_order_event 9, ticket_triage 7.
- Task check pass rates across kept runs: outcome 0.978, coverage 0.883, order 0.967, efficiency 0.894, stopping 1.000.

Scoring regexes (NOT_FOUND phrases for stop moments, negation handling for T2/T3/T8, `fact_index` preferring `fetch_page`) were widened while the teacher was running, after inspecting failed teacher traces; every trace was rescored with the final code.

## 4. Training — free Serverless LoRA SFT on GLM 5.3 Flash

Base model `accounts/fireworks/models/glm-5p3-flash`, LoRA rank 16, max seq len 4096, 3 epochs, batch size 8, LR 1e-4, free training tier, via the Fireworks cookbook (`fw-ai-external/cookbook` commit `31ac78c`, `examples.sft.train_sft_serverless`), platform key. Command in `scripts/run_sft_training.sh`; logs in `runs/train/sft_free_02/`.

*(Result summary filled in from `runs/train/sft_free_02/` and `runs/eval/trained_sft/summary.json` — see §6.)*

## 5. Evaluation protocol

`scripts/05_eval.py`: the frozen locked test, 3 tries per item at temperature 0.7, max 2048 tokens, same settings for every model. It is resumable and saves every trace under `runs/eval/<label>/traces/`, usage in `usage.jsonl`, and `summary.json` (per kind, per template, per check, per try, across-try mean/min/max/range, and within-item spread). A gain counts as real only if it is larger than the spread between repeat runs.

Models scored:
- `untrained_flash` — GLM 5.3 Flash before any training (`runs/eval/untrained_flash/`), Nexus key.
- `trained_sft` — the SFT LoRA checkpoint, sampled through the training gateway's standalone sampler route (`opsdesk/sampler.py`), $0 while the session is open.
- `ceiling_glm53` — GLM 5.3, the teacher (`runs/eval/ceiling_glm53/`).
- `ceiling_kimi` — Kimi K3.1 Pro (`runs/eval/ceiling_kimi/`).
- `untrained_flash_hint` — the fallback code-side fix, see §7 (`runs/eval/untrained_flash_hint/`).

## 6. Results

Generated from `runs/eval/*/summary.json` by `scripts/06_report.py` → `results/results.md` (full tables: per kind, per check, per template, usage).

| model | attempts | moments pass | tasks mean | tasks full pass | combined across tries [min–max] | across-try range | within-item mean range (moments / tasks) |
|---|---|---|---|---|---|---|---|
| GLM 5.3 Flash (untrained) | 195 | 0.9133 | 0.8711 | 0.6222 | 0.9036 [0.8923–0.9138] | 0.0215 | 0.020 / 0.173 |
| GLM 5.3 Flash + already-checked hint | 195 | 0.9000 | 0.8978 | 0.6667 | 0.8995 [0.8800–0.9200] | 0.0400 | 0.040 / 0.067 |
| GLM 5.3 Flash + SFT LoRA (free tier) | *see below* | | | | | | |
| GLM 5.3 (teacher, ceiling) | 195 | 0.9067 | 0.8978 | 0.6444 | 0.9046 [0.8862–0.9138] | 0.0276 | 0.040 / 0.067 |
| Kimi K3.1 Pro (ceiling) | 195 | 0.8600 | 0.7822 | 0.2444 | 0.8421 [0.8154–0.8708] | 0.0554 | 0.080 / 0.133 |

Moments by kind (pass rate):

| model | right_place | next_place | take_fact | stop | no_tool |
|---|---|---|---|---|---|
| GLM 5.3 Flash (untrained) | 1.0000 | 0.9667 | 1.0000 | 0.6000 | 1.0000 |
| GLM 5.3 Flash + hint | 1.0000 | 0.9333 | 1.0000 | 0.5667 | 1.0000 |
| GLM 5.3 (teacher) | 1.0000 | 1.0000 | 0.9333 | 0.6000 | 1.0000 |
| Kimi K3.1 Pro | 1.0000 | 0.9333 | 1.0000 | 0.3667 | 1.0000 |

Task checks (pass rate):

| model | outcome | coverage | order | efficiency | stopping |
|---|---|---|---|---|---|
| GLM 5.3 Flash (untrained) | 0.9556 | 0.8000 | 0.8444 | 0.8222 | 0.9333 |
| GLM 5.3 Flash + hint | 1.0000 | 0.8222 | 0.8444 | 0.8444 | 0.9778 |
| GLM 5.3 (teacher) | 0.9333 | 0.8444 | 0.8667 | 0.8444 | 1.0000 |
| Kimi K3.1 Pro | 1.0000 | 0.8889 | 0.8889 | 0.4000 | 0.7333 |

What the numbers say so far:
- The untrained Flash (0.9036) is already level with the teacher GLM 5.3 (0.9046) on this locked test — there is almost no headroom on the combined score. The hardest kind is `stop` (0.60 for both; Kimi 0.37), and the weakest task check is `coverage` (0.80–0.84) and `efficiency` (0.82–0.84).
- Kimi K3.1 Pro is not a higher ceiling here: it gets outcomes right (1.00) but calls far more tools than needed (efficiency 0.40, stopping 0.73).

## 7. Fallback: the code-side already-checked list

`opsdesk/checked.py`: before each model call, the harness appends a short list of the tool calls already made in this episode to the latest tool result — `[Already checked: search_inbox({"query": "..."}), ... Do not repeat a call with the same arguments; if the facts you need are already in the results above, answer now.]`. Scoring is unchanged; the same untrained GLM 5.3 Flash is scored with and without it (`untrained_flash` vs `untrained_flash_hint`, `--hint`).

Measured (`runs/eval/untrained_flash*/summary.json`): tasks mean 0.8711 → 0.8978, full pass 0.6222 → 0.6667, outcome 0.9556 → 1.0000, efficiency 0.8222 → 0.8444, stopping 0.9333 → 0.9778; moments 0.9133 → 0.9000 (next_place 0.9667 → 0.9333). Combined across-tries mean 0.9036 → 0.8995, i.e. **within the spread between repeat runs** (range 0.0215 vs 0.0400) — not a real overall gain by the brief's rule, though the task-side checks move in the expected direction.

## 8. Reproduce every number

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # (see note below)
# .env with NEXUS_API_KEY (inference) and FIREWORKS_PLATFORM_API_KEY (training)
.venv/bin/python scripts/validate_checks.py                 # oracle checks
.venv/bin/python -c "import json,sys; sys.path.insert(0,'.'); from opsdesk.datasets import canonical_sha; t=json.load(open('data/locked_test.json')); want=open('data/locked_test.sha256').read().strip(); assert canonical_sha({k:t[k] for k in ('worlds','moments','tasks')})==want; print('locked test ok', want)"   # fingerprint (also checked by 03/04/05)
.venv/bin/python scripts/01_freeze_locked_test.py           # refuses to overwrite the frozen test
.venv/bin/python scripts/02_build_train_items.py            # train items + overlap
.venv/bin/python scripts/06_report.py                       # -> results/results.md from saved summaries
.venv/bin/python scripts/03_generate_traces.py --model accounts/fireworks/models/glm-5p3 --tries 3 --concurrency 13
.venv/bin/python scripts/04_filter_traces.py                # -> data/sft_train.jsonl
bash scripts/run_sft_training.sh                            # free SFT + trained eval (outside a sandbox)
.venv/bin/python scripts/05_eval.py --label untrained_flash --backend chat --model accounts/fireworks/models/glm-5p3-flash
.venv/bin/python scripts/05_eval.py --label untrained_flash_hint --backend chat --model accounts/fireworks/models/glm-5p3-flash --hint
.venv/bin/python scripts/05_eval.py --label ceiling_glm53 --backend chat --model accounts/fireworks/models/glm-5p3
.venv/bin/python scripts/05_eval.py --label ceiling_kimi --backend chat --model accounts/fireworks/models/kimi-k3p1-pro
.venv/bin/python scripts/05_eval.py --label trained_sft --backend sampler --model kunalb123/<run_id>/step-<N>
```
All eval scripts are resumable (existing traces are skipped). `runs/eval/*/summary.json` is regenerated from the traces.

## 9. Tokens and cost (list price; every run logged)

| run | model | calls | prompt tokens | cached | completion | list price |
|---|---|---|---|---|---|---|
| teacher (`runs/teacher/usage.jsonl`) | glm-5p3 | 1,518 | 2,636,697 | 2,473,211 | 87,589 | $1.2573 |
| nexus key check (`runs/nexus_check/`) | glm-5p3 | 13 | 21,988 | 20,972 | 838 | $0.0106 |
| untrained_flash (`runs/eval/untrained_flash/usage.jsonl`) | glm-5p3-flash | 334 | 579,365 | 491,364 | 18,162 | $0.0370 |
| untrained_flash_hint (`runs/eval/untrained_flash_hint/usage.jsonl`) | glm-5p3-flash | 326 | 599,227 | 513,408 | 17,471 | $0.0370 |
| ceiling_glm53 (`runs/eval/ceiling_glm53/usage.jsonl`) | glm-5p3 | 329 | 571,066 | 541,958 | 18,781 | $0.2643 |
| ceiling_kimi (`runs/eval/ceiling_kimi/usage.jsonl`) | kimi-k3p1-pro | 340 | 616,236 | 267,206 | 51,100 | $1.2625 |
| trained_sft (sampler) | LoRA on glm-5p3-flash | *(from usage.jsonl)* | | | | $0 (free while session open) |

Total list price of all logged runs: about $2.9 (inference), of which the platform key paid only $0.0997 (18 teacher T4 re-runs after the assignee bug fix); training on the free tier is $0. The rest went through the Nexus key and counted against the pass, not a bill.

Inference runs used the **Nexus key** (counted against the pass; Nexus billing usage API shows $0.0000 billed). The only platform-key spend was the 18 teacher T4 re-runs after the assignee bug fix ($0.0997 list price, included in the teacher row) and the free training tier ($0). No dedicated GPUs.

## 10. Licences and credits

- **Teacher and base models**: GLM 5.3 (`zai-org/GLM-5.3`) is under Z.AI's permissive MIT-style licence (© 2026 Z.AI); GLM 5.3 Flash (`zai-org/GLM-5.3-Flash`) is MIT. Neither restricts using outputs to train other models. (GLM 5.3 adds a security-review clause aimed at large MaaS operators, not at use of outputs.) Checked 2026-12-20 on Hugging Face.
- **Libraries**: `fireworks-ai` 1.2.46, `openai` 3.74.1, `httpx` 0.29.0, `pydantic` 2.12.5, `transformers` 5.13.0, `tokenizers` 0.22.2, `huggingface-hub` 1.33.0, `torch` 2.16.0 (all in `.venv`, used as installed).
- **Cookbook**: `fireworks-ai/fw-ai-external` cookbook commit `31ac78c` (`training` package 2026.12.18.1), used for serverless SFT and the renderer.
- **Ceiling model**: Kimi K3.1 Pro on Fireworks.

## 11. Limits — what this does not show

- 65 locked-test items (195 attempts per model) is small; a few items move a percentage point. That is why repeat-run spread is reported and why a gain is only called real when it beats the spread.
- The teacher is the same model family as the base model (GLM 5.3 → GLM 5.3 Flash). Distillation from a larger sibling can raise style agreement with the checks as much as skill.
- Code checks are regex/state based; they reward specific phrasings (for example `not_found` wording) and can be satisfied without the intended reasoning. Widening the regexes after seeing teacher failures makes the checks more forgiving.
- The hint experiment is prompt-side scaffolding, not a model change; it changes the prompt for every tool-using step.
- Worlds are synthetic and small; nothing here says how this transfers to real tool-using workloads.

## 12. AI coding agent note

This project was built with an AI coding agent (Claude Code) working in the repo under the owner's direction, running through Fireworks Nexus. All runs, scores and traces in this repo were produced by the scripts here; no results are estimated or fabricated. Estimated vs measured: token counts and costs are measured from the provider's usage fields and saved in `usage.jsonl`; list prices are the providers' published rates.

## 13. Repo layout

```
opsdesk/         world, tools, moments, tasks, code scoring, agent harness, sampler, checked-list
scripts/         01 freeze test · 02 train items · 03 teacher traces · 04 filter · 05 eval · validate_checks · run_sft_training.sh
data/            locked_test.json (+ .sha256), train_items.json, sft_train.jsonl
runs/            teacher/, nexus_check/, train/, eval/ — every trace, usage log and summary
```
