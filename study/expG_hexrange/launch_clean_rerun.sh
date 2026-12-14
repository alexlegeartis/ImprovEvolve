#!/bin/bash
# Detached via nohup. Sequence: wait for the box to drain (main/ext sweeps +
# alg1) -> Generic-BH calibration on the idle box (frozen grader, train sizes
# only) -> verify generic_bh_hex.yaml froze calibrated: true -> launch the
# core-pinned, arm-interleaved 4-arm clean sweep on a fresh ledger.
#
# Frozen per-arm protocol (harness defaults; pool parity per champ/size):
#   basic  3 champs x 1500 seeds x ~21 s self-cap  (~31.5 ks/champ)
#   basicu 3 champs x  112 seeds x ~280 s deadline (~31.4 ks/champ)
#   improve 3 champs x 34 x 600 s + 4 deep x 1800 s (27.6 ks/champ)
#   bh     1 config x 102 x 600 s + 12 deep x 1800 s (82.8 ks = improve
#          3-champ aggregate: one tuned config vs three champions)
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
EXPG="$REPO/study/expG_hexrange"
PY="${GIGAEVO_PYTHON:-python3}"
LOG="$EXPG/results/clean_rerun_$(date +%Y%m%d_%H%M%S).log"

report_status() { printf '%s\n' "$1" >> "$LOG"; }

echo "$(date) waiter started" >>"$LOG"
polls=0
while pgrep -f 'sweep_bigbudget\.py' >/dev/null 2>&1 ||
  pgrep -f 'paper_protocol_runs\.py' >/dev/null 2>&1; do
  polls=$((polls + 1))
  if [ "$polls" -eq 72 ]; then
    report_status "Exp G clean rerun waiter: still waiting for the box to drain after 6 h — check the ext/alg1 sweeps."
  fi
  sleep 300
done
until awk '{exit !($1 < 12.0)}' /proc/loadavg; do sleep 60; done
report_status "Exp G clean rerun: box drained (load $(cut -d' ' -f1 /proc/loadavg)). Starting Generic-BH calibration (9 variants, train sizes only, frozen grader, idle box, ~30-40 min)."

cd "$EXPG" || {
  report_status "Exp G clean rerun ABORTED: cd $EXPG failed."
  exit 1
}
"$PY" calibrate_generic_bh_hex.py >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ] || ! grep -q 'calibrated: true' "$EXPG/generic_bh_hex.yaml"; then
  report_status "Exp G clean rerun ABORTED: calibration failed (rc=$rc) or YAML did not freeze calibrated: true — see $LOG"
  exit 1
fi
report_status "Generic-BH calibrated + frozen: $(sed -n 2p "$EXPG/generic_bh_hex.yaml"). Launching the clean sweep now: 4 arms interleaved + core-pinned, sizes 11 16 25 26 27 28, fresh ledger results/sweep_clean.jsonl, ~600 CPU-h on 88 workers (~7 h wall)."

"$PY" sweep_bigbudget.py --champions-dir rerun_champions \
  --sizes 11 16 25 26 27 28 --workers 88 \
  --ledger results/sweep_clean.jsonl \
  --summary results/sweep_clean_summary.json >>"$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  report_status "Exp G clean sweep COMPLETE. Fresh ledger results/sweep_clean.jsonl + summary written. Morning agenda: budget curves, compare-to-bars and holdout grading on the clean data."
else
  report_status "Exp G clean sweep EXITED rc=$rc — check $LOG"
fi
echo "$(date) waiter done rc=$rc" >>"$LOG"
