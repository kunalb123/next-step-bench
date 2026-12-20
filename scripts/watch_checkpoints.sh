#!/bin/bash
# Watch the free SFT run and score each sampler checkpoint as it lands:
#   step 50  -> runs/eval/trained_sft_step50/   (the main "after" result)
#   step 100 -> runs/eval/trained_sft_step100/  (if it lands before the cutoff)
# Also picks up a checkpoint that was already saved before the watcher started.
#
# Must run OUTSIDE the Claude Code sandbox (sampling imports torch -> Xbyak JIT):
#   ! bash scripts/watch_checkpoints.sh
# Detaches itself with nohup; log: runs/train/watch_checkpoints.log
#
# Cutoff: no eval is started after 18:30 local time, and an eval still running
# at 18:30 is stopped. The watcher also exits when the training run finishes,
# errors, or its process is gone.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_NAME="${RUN_NAME:-sft_free_02}"
CUTOFF="${CUTOFF:-18:30}"
STEPS="${STEPS:-50 100}"
OLD_ROOT="/Users/kunalbhandarkar/projects/fireworks-hackathon"
WATCH_LOG="$ROOT/runs/train/watch_checkpoints.log"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$OLD_ROOT/.venv/bin/python"

if [ "${1:-}" != "fg" ]; then
  mkdir -p "$ROOT/runs/train"
  nohup bash "$0" fg >> "$WATCH_LOG" 2>&1 &
  echo "watcher launched detached (pid $!) — log: runs/train/watch_checkpoints.log"
  echo "will score checkpoints at steps: $STEPS; cutoff $CUTOFF local"
  exit 0
fi

log() { echo "[$(date '+%H:%M:%S')] $*"; }
past_cutoff() { [ "$(date '+%H:%M')" \> "$CUTOFF" ] || [ "$(date '+%H:%M')" = "$CUTOFF" ]; }

cd "$ROOT"
set -a; source .env; set +a

# The live training process writes into the directory it was launched from.
PROG="$ROOT/runs/train/$RUN_NAME/progress.jsonl"
LIVE="$OLD_ROOT/runs/train/$RUN_NAME/progress.jsonl"
if [ -f "$LIVE" ] && { [ ! -f "$PROG" ] || [ "$LIVE" -nt "$PROG" ]; }; then PROG="$LIVE"; fi
log "watcher started; progress file: $PROG"

# pe <event> [step] -> exit 0 if the event (optionally for that step) is in the progress file
pe() {
  "$PY" - "$PROG" "$@" <<'PY'
import json, sys
path, event = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else None
try:
    lines = open(path).read().splitlines()
except OSError:
    sys.exit(1)
for line in lines:
    try: e = json.loads(line)
    except Exception: continue
    if e.get("event") == event and (step is None or e.get("step") == step):
        sys.exit(0)
sys.exit(1)
PY
}

run_id() {
  "$PY" - "$PROG" <<'PY'
import json, sys
rid = ""
for line in open(sys.argv[1]):
    try: e = json.loads(line)
    except Exception: continue
    if e.get("event") in ("run_started", "session_started") and e.get("run"):
        rid = str(e["run"]).rsplit("/", 1)[-1]
print(rid)
PY
}

eval_step() {  # $1 = step
  local step="$1" label="trained_sft_step${1}" model pid rc
  model="kunalb123/$(run_id)/step-${step}"
  log "scoring $model -> runs/eval/$label (cutoff $CUTOFF)"
  "$PY" scripts/05_eval.py \
    --label "$label" --backend sampler --model "$model" \
    --tries 3 --temperature 0.7 --max-tokens 2048 --concurrency 4 \
    >> "runs/eval/$label.log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if past_cutoff; then
      log "cutoff $CUTOFF reached while scoring step $step — stopping eval (pid $pid)"
      kill -TERM "$pid" 2>/dev/null; sleep 2; kill -KILL "$pid" 2>/dev/null
      return 130
    fi
    sleep 5
  done
  wait "$pid"; rc=$?
  log "eval for step $step finished (exit $rc)"
  return $rc
}

DONE_STEPS=" "
while true; do
  for step in $STEPS; do
    case "$DONE_STEPS" in *" $step "*) continue ;; esac
    if pe checkpoint_saved "$step"; then
      if past_cutoff; then log "step $step checkpoint found but cutoff $CUTOFF has passed — not starting"; DONE_STEPS="$DONE_STEPS$step "; continue; fi
      eval_step "$step"; DONE_STEPS="$DONE_STEPS$step "
    fi
  done
  if pe run_finished; then log "run_finished seen — exiting"; break; fi
  if pe error; then log "error event seen — exiting"; break; fi
  if past_cutoff; then log "cutoff $CUTOFF reached — exiting"; break; fi
  sleep 10
done
log "watcher done"
