#!/bin/bash
# Experiment E oracle arm (manifest oracle_hint_id: HEX-ORACLE-01,
# run_oracle_only_after_primary: true — primary completed 2026-07-17).
# Exploratory UPPER BOUND ONLY (hint bank allowed_use: upper_bound_only):
# the hint carries patch-level details of the known successful manual edit.
# Never counted toward the human-guided-discovery claim.
#
# 8 runs = {sample,evolve}_oracle x s711/722/733/744, identical to the primary
# hint cells except the levers file. Same problem, seed, LLM, budgets.
#
# USAGE
#   ./launch_expE_oracle.sh [CONC] [START] [END]   (1-based inclusive)
#     full: ./launch_expE_oracle.sh 2 1 8

set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}
LEVERS="$REPO/study/hints/levers_hex-oracle-01.md"

HINT_OVERRIDES=(
  pipeline=memory_guided
  memory=static
  "memory.provider.levers_file=$LEVERS"
  memory.provider.expected_blocks=1
  pipeline_builder.no_card_control_probability=0.0
)
SAMPLE_OVERRIDES=(
  primary_resolution=1
  archive_selector=never_replace
)

# One replica of each condition per group of two: batches treat conditions
# symmetrically under machine load.
CELLS=( sample_oracle evolve_oracle )
SEEDS=( 711 722 733 744 )
RUNS=()
for seed in "${SEEDS[@]}"; do
  for cell in "${CELLS[@]}"; do
    RUNS+=( "$cell $seed" )
  done
done

CONC="${1:-2}"
START="${2:-1}"
END="${3:-8}"

OUT="$REPO/study/expE/runs"
mkdir -p "$OUT"
DRIVER="$OUT/driver_oracle_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

run_one() {
  local cell="$1" seed="$2"
  local rundir="$REPO/outputs/expE/${cell}_s${seed}"
  local log="$OUT/${cell}_s${seed}.log"
  local overrides=( "${HINT_OVERRIDES[@]}" )
  [[ "$cell" == sample_* ]] && overrides+=( "${SAMPLE_OVERRIDES[@]}" )
  echo "=== $(date -Is) LAUNCH ${cell} s${seed} -> outputs/expE/${cell}_s${seed}" | tee -a "$DRIVER"
  $PY run.py \
    problem.name=hex26_adapt \
    llm=gemini3_flash \
    num_parents=1 \
    max_mutants=30 \
    max_tokens=32000 \
    "${overrides[@]}" \
    hydra.run.dir="${rundir}" \
    > "$log" 2>&1
  echo "=== $(date -Is) DONE   ${cell} s${seed} exit=$?" | tee -a "$DRIVER"
}

i=$START
while [ "$i" -le "$END" ]; do
  pids=()
  for ((k=0; k<CONC && i<=END; k++, i++)); do
    read -r cell seed <<< "${RUNS[$((i-1))]}"
    run_one "$cell" "$seed" &
    pids+=($!)
  done
  echo "=== $(date -Is) WAIT batch pids=${pids[*]}" | tee -a "$DRIVER"
  wait "${pids[@]}"
  echo "=== $(date -Is) BATCH COMPLETE" | tee -a "$DRIVER"
done
echo "=== $(date -Is) ALL DONE (oracle runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
