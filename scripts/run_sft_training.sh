#!/bin/bash
# Launch the free-tier serverless LoRA SFT run OUTSIDE the Claude Code sandbox,
# then (when it finishes) score the final checkpoint on the locked test.
#
# The sandbox blocks PyTorch's oneDNN JIT (Xbyak err=11 at `import torch`), so
# this script must be run by the user:   ! bash scripts/run_sft_training.sh
# Everything it starts is detached with nohup and survives session restarts.
#
#   runs/train/sft_free_02.log              training log
#   runs/train/sft_free_02/progress.jsonl   progress events
#   runs/train/sft_free_02.watch.log        watcher log
#   runs/eval/trained_sft.log               locked-test eval of final checkpoint
#   runs/eval/trained_sft/summary.json      eval summary
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COOKBOOK="${COOKBOOK:-$ROOT/.cookbook/training}"   # git clone https://github.com/fw-ai-external/cookbook .cookbook && git -C .cookbook checkout 31ac78c && .venv/bin/pip install -e .cookbook/training
RUN_NAME=sft_free_02
LOGDIR="$ROOT/runs/train/$RUN_NAME"

if [ "${1:-}" = "fg" ]; then
  # Training process (detached child).
  cd "$ROOT"
  set -a; source .env; set +a
  export FIREWORKS_API_KEY="${FIREWORKS_PLATFORM_API_KEY:?FIREWORKS_PLATFORM_API_KEY missing in .env}"
  export FIREWORKS_TRAINING_TIER=free
  mkdir -p "$LOGDIR"
  cd "$COOKBOOK"
  exec "$ROOT/.venv/bin/python" -m examples.sft.train_sft_serverless \
    --dataset "$ROOT/data/sft_train.jsonl" \
    --base-model accounts/fireworks/models/glm-5p3-flash \
    --tokenizer-model zai-org/GLM-5.3-Flash \
    --renderer-name glm53_flash \
    --training-tier free \
    --lora-rank 16 --max-seq-len 4096 --epochs 3 \
    --batch-size 8 --learning-rate 1e-4 \
    --sampler-save-interval 50 \
    --log-path "$LOGDIR" \
    >> "$ROOT/runs/train/$RUN_NAME.log" 2>&1
fi

if [ "${1:-}" = "watch" ]; then
  # Watcher (detached child): wait for training to finish, then run the locked-test eval.
  TRAIN_PID="$2"
  PROG="$LOGDIR/progress.jsonl"
  echo "[$(date '+%H:%M:%S')] watcher started, training pid $TRAIN_PID"
  while true; do
    if [ -f "$PROG" ] && grep -q '"event": "run_finished"' "$PROG"; then echo "[$(date '+%H:%M:%S')] run_finished"; break; fi
    if [ -f "$PROG" ] && grep -q '"event": "error"' "$PROG"; then echo "[$(date '+%H:%M:%S')] error event — stopping watcher"; exit 1; fi
    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then echo "[$(date '+%H:%M:%S')] training process exited"; break; fi
    sleep 10
  done
  cd "$ROOT"
  set -a; source .env; set +a
  read -r RUN_ID STEP <<< "$("$ROOT/.venv/bin/python" - "$PROG" <<'PY'
import json, sys
run_id, step = "", 0
for line in open(sys.argv[1]):
    try: e = json.loads(line)
    except Exception: continue
    if e.get("event") in ("run_started", "session_started") and e.get("run") and not run_id:
        run_id = str(e["run"]).rsplit("/", 1)[-1]
    if e.get("event") == "run_finished" and e.get("steps"):
        step = int(e["steps"])
    if e.get("event") == "checkpoint_saved" and e.get("step"):
        step = max(step, int(e["step"]))
print(run_id, step)
PY
)"
  if [ -z "${RUN_ID:-}" ] || [ "${STEP:-0}" -eq 0 ]; then echo "[$(date '+%H:%M:%S')] no run/step found in progress.jsonl — skipping eval"; exit 1; fi
  MODEL="kunalb123/${RUN_ID}/step-${STEP}"
  echo "[$(date '+%H:%M:%S')] scoring final checkpoint $MODEL on the locked test"
  "$ROOT/.venv/bin/python" scripts/05_eval.py \
    --label trained_sft --backend sampler --model "$MODEL" \
    --tries 3 --temperature 0.7 --max-tokens 2048 --concurrency 4 \
    > "$ROOT/runs/eval/trained_sft.log" 2>&1 || true
  echo "[$(date '+%H:%M:%S')] eval finished — see runs/eval/trained_sft/summary.json"
  exit 0
fi

# ---- launcher ----
cd "$ROOT"
set -a; source .env; set +a
export FIREWORKS_API_KEY="${FIREWORKS_PLATFORM_API_KEY:?FIREWORKS_PLATFORM_API_KEY missing in .env}"
# Best effort: free the one free-tier slot the killed run left open (it holds no checkpoints).
"$ROOT/.venv/bin/python" - <<'PY' || echo "note: could not delete old session (it may already be gone)"
import os
from fireworks.training.sdk import FireworksClient
c = FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"])
try:
    c.delete_training_session("accounts/kunalb123/trainingSessions/ts-791d76bebd2d4af09a13aaf8f0878e3d")
    print("deleted old session ts-791d76bebd2d4af09a13aaf8f0878e3d")
finally:
    c.close()
PY
mkdir -p "$LOGDIR"
nohup bash "$0" fg >/dev/null 2>&1 &
TRAIN_PID=$!
disown "$TRAIN_PID" 2>/dev/null || true
echo "training launched detached (pid $TRAIN_PID) — log: runs/train/$RUN_NAME.log"
nohup bash "$0" watch "$TRAIN_PID" >> "$ROOT/runs/train/$RUN_NAME.watch.log" 2>&1 &
disown $! 2>/dev/null || true
echo "watcher launched — it will score the final checkpoint on the locked test when training finishes"
