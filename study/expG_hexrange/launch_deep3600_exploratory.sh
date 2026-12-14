#!/bin/bash
# Waits for the Option-A CLEAN sweep to COMPLETE (its summary file is the
# completion marker, written after the pool closes), then:
#   1. regenerates the budget-curves figure from the CLEAN ledger and
#   2. runs sweep_deep3600.py: improve champions only, n in {16, 27},
#      6 fresh seeds x 3600 s each (36 chains, ~36 CPU-h, ~1 h wall on
#      36 pinned workers).
# Never touches the clean ledger or the frozen protocol. Aborts (with a
# summary — exploratory work never runs on top of a broken clean run.
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
EXPG="$REPO/study/expG_hexrange"
PY="${GIGAEVO_PYTHON:-python3}"
LOG="$EXPG/results/deep3600_$(date +%Y%m%d_%H%M%S).log"
SUMMARY="$EXPG/results/sweep_clean_summary.json"

report_status() { printf '%s\n' "$1" >> "$LOG"; }

echo "$(date) deep3600 waiter started" >>"$LOG"
while [ ! -f "$SUMMARY" ]; do
  if ! pgrep -f 'launch_clean_rerun\.sh' >/dev/null 2>&1 &&
    ! pgrep -f 'sweep_bigbudget\.py' >/dev/null 2>&1; then
    report_status "Exploratory deep3600 waiter ABORTED: the clean-rerun waiter is gone but sweep_clean_summary.json never appeared, so the clean sweep failed or was aborted. Not launching the 3600 s tier."
    exit 1
  fi
  sleep 300
done
until awk '{exit !($1 < 12.0)}' /proc/loadavg; do sleep 60; done

cd "$EXPG" || {
  report_status "Exploratory deep3600 ABORTED: cd $EXPG failed."
  exit 1
}

"$PY" budget_curves.py results/sweep_clean.jsonl >>"$LOG" 2>&1
if [ $? -eq 0 ]; then
  report_status "Wrote results/plots/budget_curves.png"
else
  report_status "Clean-ledger budget_curves.py FAILED - check $LOG. Continuing to the exploratory 3600 s tier anyway."
fi

report_status "Exploratory deep tier starting: 36 improve chains x 3600 s (n=16 and n=27 only - the sizes where the k x t sweep hit the 1800 s boundary), seeds 30000+, separate ledger results/sweep_deep3600.jsonl, ~1 h wall. Clean ledger untouched."
"$PY" sweep_deep3600.py --workers 36 >>"$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  report_status "Exploratory deep3600 tier COMPLETE: results/sweep_deep3600.jsonl written. Morning: merge into an EXTENDED budget-curves variant (CHAIN_T + 3600 s, longer T grid). The paper figure stays clean-ledger-only unless you sign off on the extended one."
else
  report_status "Exploratory deep3600 EXITED rc=$rc - check $LOG"
fi
echo "$(date) deep3600 waiter done rc=$rc" >>"$LOG"
