#!/usr/bin/env bash
# Supervises the test76 held-out resume. The grader (heldout_eval.py) is
# idempotent — it skips (candidate, seed) rows already in the JSONL — so this
# just re-invokes it until all 18 candidate-seed rows exist. Detached via
# setsid at launch, so it survives the launching session ending (the failure
# that killed the original 00:17 run). require_lock() is re-checked on every
# (re)launch; if the tree drifts and it fails, that surfaces in the log.
set -u
cd "$(dirname "$0")/../.." || exit 1  # repo root
PY=${GIGAEVO_PYTHON:-python3}
JSONL=study/expC_spherical/results/heldout_test76.jsonl
LOG=study/expC_spherical/results/heldout_test76.log
TOTAL=18

rows() { [ -f "$JSONL" ] && wc -l < "$JSONL" | tr -d ' ' || echo 0; }

while true; do
  n=$(rows)
  if [ "$n" -ge "$TOTAL" ]; then
    echo "$(date -Is) watchdog: $n/$TOTAL rows — complete, exiting" >> "$LOG"
    break
  fi
  echo "$(date -Is) watchdog: $n/$TOTAL rows — (re)launching grader" >> "$LOG"
  ALLOW_HELDOUT=1 "$PY" -m study.expC_spherical.heldout_eval --split test76 >> "$LOG" 2>&1
  n=$(rows)
  if [ "$n" -ge "$TOTAL" ]; then
    echo "$(date -Is) watchdog: $n/$TOTAL rows — complete, exiting" >> "$LOG"
    break
  fi
  echo "$(date -Is) watchdog: grader exited early ($n/$TOTAL) — retry in 30s" >> "$LOG"
  sleep 30
done
