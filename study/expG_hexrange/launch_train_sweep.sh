#!/bin/bash
# queue it. more data the better"). Third stage of the overnight queue:
# clean sweep (miss sizes) -> exploratory deep3600 -> THIS. Runs the
# frozen Option-A protocol harness unchanged on the four remaining train
# sizes {12, 15, 17, 23} (n=11 is already in the clean sweep), all 4
# arms interleaved + core-pinned, separate ledger results/sweep_train.jsonl
# (~394 CPU-h, ~4.5 h wall on 88 workers). On success regenerates the
# COMBINED 10-panel budget-curves figure (clean + train ledgers, same
# Caveat recorded here and in the journal: Generic-BH is calibrated ON
# the train sizes, so its curves at {12, 15, 17, 23} are in-sample.
# Fires only after the deep3600 waiter fully exits; aborts (with a
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
EXPG="$REPO/study/expG_hexrange"
PY="${GIGAEVO_PYTHON:-python3}"
LOG="$EXPG/results/train_sweep_$(date +%Y%m%d_%H%M%S).log"
SUMMARY="$EXPG/results/sweep_clean_summary.json"

report_status() { printf '%s\n' "$1" >> "$LOG"; }

echo "$(date) train-sweep waiter started" >>"$LOG"
while :; do
  if [ -f "$SUMMARY" ] &&
    ! pgrep -f 'launch_deep3600_exploratory\.sh' >/dev/null 2>&1 &&
    ! pgrep -f 'sweep_deep3600\.py' >/dev/null 2>&1 &&
    ! pgrep -f 'sweep_bigbudget\.py' >/dev/null 2>&1; then
    break
  fi
  if [ ! -f "$SUMMARY" ] &&
    ! pgrep -f 'launch_clean_rerun\.sh' >/dev/null 2>&1 &&
    ! pgrep -f 'sweep_bigbudget\.py' >/dev/null 2>&1; then
    report_status "Train-size sweep waiter ABORTED: the clean-rerun pipeline died without writing sweep_clean_summary.json. Not launching the train-size sweep."
    exit 1
  fi
  sleep 300
done
until awk '{exit !($1 < 12.0)}' /proc/loadavg; do sleep 60; done
report_status "Train-size big-budget sweep starting: frozen protocol, all 4 arms, sizes 12 15 17 23 (n=11 already in the clean sweep), fresh ledger results/sweep_train.jsonl, ~394 CPU-h on 88 workers (~4.5 h wall). Note: Generic-BH was calibrated on these sizes, so its train-size curves are in-sample."

cd "$EXPG" || {
  report_status "Train-size sweep ABORTED: cd $EXPG failed."
  exit 1
}
"$PY" sweep_bigbudget.py --champions-dir rerun_champions \
  --sizes 12 15 17 23 --workers 88 \
  --ledger results/sweep_train.jsonl \
  --summary results/sweep_train_summary.json >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  report_status "Train-size sweep EXITED rc=$rc - check $LOG"
  echo "$(date) train-sweep waiter done rc=$rc" >>"$LOG"
  exit $rc
fi

"$PY" budget_curves.py results/sweep_clean.jsonl results/sweep_train.jsonl >>"$LOG" 2>&1
if [ $? -eq 0 ]; then
  report_status "Wrote results/plots/budget_curves.png"
else
  report_status "Combined budget_curves.py FAILED after the train sweep - check $LOG"
fi
report_status "Train-size sweep COMPLETE: results/sweep_train.jsonl + summary written. Overnight queue finished - clean sweep, exploratory deep3600 and train sizes are all in. Morning agenda: paper-figure regen (clean only), extended variants, compare-to-bars, holdout grading."
echo "$(date) train-sweep waiter done rc=$rc" >>"$LOG"
