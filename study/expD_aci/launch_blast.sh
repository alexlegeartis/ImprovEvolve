#!/usr/bin/env bash
# Exp D blast: 13 runs — 10 heavy 1.6M runs on dedicated 8-core slices plus the
# 3 cheap verbatim_automatic runs sequential on one slice. Slices start at core
# 88 so test76's floating one-core workers keep the low cores. Production mode:
# every invocation verifies the protocol lock at startup.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${GIGAEVO_PYTHON:-python3}
ITERS=500
CAP=160000
LOG_DIR=study/expD_aci/results/logs
mkdir -p "$LOG_DIR"

lo=88
launch() {
  local cond=$1 seed=$2
  local hi=$((lo + 7))
  PYTHONPATH=. nohup setsid taskset -c "$lo-$hi" "$PY" -m study.expD_aci.mechanism_control \
    --condition "$cond" --seed "$seed" --iters-per-stage "$ITERS" --wall-cap-seconds "$CAP" \
    > "$LOG_DIR/${cond}_${seed}.log" 2>&1 &
  echo "$cond seed=$seed pid $! cores $lo-$hi"
  lo=$((hi + 1))
}

launch polish_only 811
for seed in 811 822 833; do launch generic_perturb "$seed"; done
for seed in 811 822 833; do launch evolved_perturb "$seed"; done
for seed in 811 822 833; do launch full_adapted_loop "$seed"; done

hi=$((lo + 7))
PYTHONPATH=. nohup setsid taskset -c "$lo-$hi" bash -c "
  for seed in 811 822 833; do
    \"$PY\" -m study.expD_aci.mechanism_control --condition verbatim_automatic --seed \"\$seed\" --wall-cap-seconds $CAP
  done" > "$LOG_DIR/verbatim_automatic.log" 2>&1 &
echo "verbatim_automatic seeds 811/822/833 sequential pid $! cores $lo-$hi"
