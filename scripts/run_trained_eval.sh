#!/bin/bash
# Score a trained sampler checkpoint on the locked test (3 tries per item).
# Must run OUTSIDE the Claude Code sandbox (sampling imports torch -> Xbyak JIT):
#   ! bash scripts/run_trained_eval.sh <run_id> <step> [label]
# e.g. ! bash scripts/run_trained_eval.sh run-cecf96ea92a048c1a5db1f5582de4425 50 trained_sft_step50
# Writes runs/eval/<label>/{traces,usage.jsonl,summary.json} and runs/eval/<label>.log.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "no .venv in repo root; run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2; exit 1; }
RUN_ID="${1:?usage: run_trained_eval.sh <run_id> <step> [label]}"
STEP="${2:?usage: run_trained_eval.sh <run_id> <step> [label]}"
LABEL="${3:-trained_sft}"
MODEL="kunalb123/${RUN_ID}/step-${STEP}"
cd "$ROOT"
set -a; source .env; set +a
mkdir -p "runs/eval/$LABEL"
echo "[$(date '+%H:%M:%S')] scoring $MODEL on the locked test -> runs/eval/$LABEL"
"$PY" scripts/05_eval.py \
  --label "$LABEL" --backend sampler --model "$MODEL" \
  --tries 3 --temperature 0.7 --max-tokens 2048 --concurrency 4 \
  > "runs/eval/$LABEL.log" 2>&1
echo "[$(date '+%H:%M:%S')] done — see runs/eval/$LABEL/summary.json"
