# Submission fields

Everything here is copy-paste ready; numbers match `README.md` §7 and `results/RESULTS.md` (generated from `runs/eval/*/summary.json`).

## 180-character overview (162 characters)

A code-scored benchmark of tool-use judgment on a fake ops desk. Free LoRA SFT lifts GLM 5.3 Flash's task score 0.871→0.933, past its own GLM 5.3 teacher (0.898).

## Repository

`https://github.com/kunalb123/next-step-bench` — **private until the owner says public.**

## Technologies used

- **Fireworks AI** — inference API (`glm-5p3` teacher and ceiling, `glm-5p3-flash` base, `kimi-k3p1-pro` ceiling), free Serverless Training (LoRA SFT, rank 16, 3 epochs), training-session sampler for checkpoint eval, Nexus.
- **Python 3.12/3.13** — harness, world simulator, code scorers, eval and report scripts.
- **fw-ai-external/cookbook** (`training` package, commit `31ac78c`) — serverless SFT entry point, GLM 5.3 Flash chat renderer and sampling client.
- **Libraries** (pinned in `requirements.txt`): `fireworks-ai`, `openai`, `httpx`, `pydantic`, `transformers`, `tokenizers`, `huggingface-hub`, `torch` (sampler/training only), `Pillow` (chart).
- **No** dedicated GPUs, no vector DB, no AI judge.

## Nexus

- Nexus inference key: all hosted model calls ran through it. (The Nexus account ID goes only in the private submission form, not in the repo.)
- Screenshots to attach: Nexus **Usage** page (shows the runs against included usage) and **Savings** page. (Owner to capture — cannot be generated from the repo.)

## Social profiles

- Owner to fill in from the submission form (not stored in the repo).

## Measured headline (locked test, 3 tries per item, average ± spread)

| | Untrained GLM 5.3 Flash | Trained step 50 | Trained step 100 | GLM 5.3 teacher | Kimi K3.1 Pro |
|---|---:|---:|---:|---:|---:|
| whole-task score | 0.871 ± 0.040 | 0.929 ± 0.013 | **0.933 ± 0.000** | 0.898 ± 0.013 | 0.782 ± 0.027 |
| stop (single decision) | 0.600 ± 0.000 | 0.600 ± 0.000 | **0.733 ± 0.100** | 0.600 ± 0.000 | 0.367 ± 0.200 |

Billed cost: **$0.00** (inference on Nexus included usage; training and checkpoint sampling on the free Serverless tier). List price of the hosted runs: $2.87.
