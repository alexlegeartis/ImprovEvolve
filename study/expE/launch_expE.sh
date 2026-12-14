#!/bin/bash
# Experiment E (expert-hint adaptation, manifest expert_hint block):
# 16 runs = 4 conditions x 4 replicas on problems/hex26_adapt (n=26, 600s
# candidate budget), all adapting the frozen automatic champion p0. Retargeted
# from n=23 after the 2026-07-16 +E-necessity audit (study/expE/JOURNAL.md).
#
# DESIGN (2x2, hint x lineage) — every cell shares problem, seed program, LLM,
# num_parents=1, max_mutants=30; cells differ ONLY in:
#   hint     : pipeline=memory_guided + memory=static serving the frozen
#              HEX-TASK-01 lever (reader on, writer off — NullPostRunHook);
#              unhinted cells run the default pipeline=guided + memory=none.
#              no_card_control_probability=0.0 so the hint is never withheld.
#   lineage  : "sample" pins the parent pool to {p0} via primary_resolution=1
#              (single archive cell) + archive_selector=never_replace — children
#              are graded but can never become parents (manifest invariant
#              sample_children_can_become_parents: false). "evolve" keeps the
#              default 150-bin archive + point selector.
#
# REPLICAS: labels s711/s722/s733/s744 match the manifest adaptation_seeds.
# They are replica LABELS, not RNG seeds — gigaevo exposes no global RNG seed
# and Exp A v2 ran unseeded the same way; pairing across conditions is nominal.
#
# USAGE
#   ./launch_expE.sh [CONC] [START] [END]   (1-based inclusive run indices)
#     smoke probe : ./launch_expE.sh 2 1 2
#     full        : ./launch_expE.sh 2 1 16
#   Default: CONC=2 START=1 END=16.

set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}
LEVERS="$REPO/study/hints/levers_hex-task-01.md"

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

# Ordered run list: one replica of each condition per group of four, so every
# batch treats conditions symmetrically under machine load.
CELLS=( sample_no_hint sample_hint evolve_no_hint evolve_hint )
SEEDS=( 711 722 733 744 )
RUNS=()
for seed in "${SEEDS[@]}"; do
  for cell in "${CELLS[@]}"; do
    RUNS+=( "$cell $seed" )
  done
done

CONC="${1:-2}"
START="${2:-1}"
END="${3:-16}"

OUT="$REPO/study/expE/runs"
mkdir -p "$OUT"
DRIVER="$OUT/driver_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

run_one() {
  local cell="$1" seed="$2"
  local rundir="$REPO/outputs/expE/${cell}_s${seed}"
  local log="$OUT/${cell}_s${seed}.log"
  local overrides=()
  [[ "$cell" == *hint && "$cell" != *no_hint ]] && overrides+=( "${HINT_OVERRIDES[@]}" )
  [[ "$cell" == sample_* ]] && overrides+=( "${SAMPLE_OVERRIDES[@]}" )
  echo "=== $(date -Is) LAUNCH ${cell} s${seed} -> outputs/expE/${cell}_s${seed}" | tee -a "$DRIVER"
  $PY run.py \
    problem.name=hex26_adapt \
    llm=gemini3_flash \
    num_parents=1 \
    max_mutants=30 \
    max_tokens=32000 \
    ${overrides[@]+"${overrides[@]}"} \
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
echo "=== $(date -Is) ALL DONE (runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
