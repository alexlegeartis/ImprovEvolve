#!/usr/bin/env bash
# D1 — expA_aci per-candidate budget calibration (see D1_budget_calibration_prereg.md).
# Grades the 6 pre-declared (arm, seconds) cells at N=50000 SEQUENTIALLY (clean timing on
# an unloaded box), one process per cell. No LLM, no network: local candidate execution +
# FFT scoring only. Appends one machine-readable JSON line per cell to results.jsonl and
# tees every cell's raw stdout/stderr to its own log.
#
# USAGE: ./calibrate_budget.sh
set -Eeuo pipefail

REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY=${GIGAEVO_PYTHON:-python3}
cd "$REPO" || exit 1

export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"
export HF_HUB_OFFLINE=1                        # no seed touches HF, guard anyway
export GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"

TS="$(date +%Y%m%d_%H%M%S)"
OUT="$REPO/study/expA_aci/calibration/run_${TS}"
mkdir -p "$OUT"
RESULTS="$OUT/results.jsonl"
DRIVER="$OUT/driver.log"

{
  echo "=== D1 budget calibration ==="
  echo "ts=$TS"
  echo "repo=$REPO"
  echo "commit=$GIT_COMMIT"
  echo "branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
  echo "dirty=$(git status --porcelain 2>/dev/null | wc -l) tracked-change(s)"
  echo "python=$PY"
  "$PY" -c "import study.benchmarks.aci_grading as g; print('aci_grading=' + g.__file__); print('ACI_N=' + str(g.ACI_N))"
  echo "output=$OUT"
} 2>&1 | tee -a "$DRIVER"

# arm seconds events?   (cold arms: no per-call events; strong: sweep with events)
CELLS=(
  "basic 600 no"
  "improve 600 no"
  "mixed 600 no"
  "strong 120 yes"
  "strong 300 yes"
  "strong 600 yes"
)

for cell in "${CELLS[@]}"; do
  read -r arm seconds want_events <<< "$cell"
  cell_log="$OUT/cell_${arm}_${seconds}.log"
  events_arg=()
  if [ "$want_events" = "yes" ]; then
    events_arg=(--events "$OUT/events_${arm}_${seconds}.jsonl")
  fi
  echo "=== $(date -Is) CELL arm=$arm seconds=$seconds ===" | tee -a "$DRIVER"
  rc=0
  "$PY" -u study/expA_aci/calibrate_budget.py \
    --arm "$arm" --seconds "$seconds" "${events_arg[@]}" \
    > >(tee -a "$cell_log") 2> >(tee -a "$cell_log" >&2) || rc=$?
  # The JSON record is the LAST stdout line of the cell log.
  tail -n 1 "$cell_log" >> "$RESULTS"
  echo "=== $(date -Is) CELL DONE arm=$arm seconds=$seconds exit=$rc ===" | tee -a "$DRIVER"
done

echo "=== $(date -Is) ALL CELLS DONE -> $RESULTS ===" | tee -a "$DRIVER"
echo "$RESULTS"
