#!/bin/bash
# Exp G — hexagon range-generalization re-evolution, 2 arms x 3 replicas.
# Train sizes {11,12,15,17,23} graded per-size at equal wall clock by
# study/benchmarks/hex_range_grading.py; holdout {13,14,16} (+18-22) is
# post-hoc only. Preregistration: plans/2026-07-18-expG-hexagon-range-
# generalization.md. CLI mirrors launch_expA_hex23.sh — only the problem
# names, arms and replica seeds differ.
#
# 6 runs = seeds {101,202,303} x arms {basic,improve}, seed-major so every
# batch interleaves arms. Seeds are replica LABELS (gigaevo has no global RNG
# seed knob); grading determinism comes from the frozen grading_seed.
#
# USAGE
#   ./launch_expG.sh [CONC] [START] [END]   (1-based inclusive)
#     all six: ./launch_expG.sh 3 1 6
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}

ARMS=( basic improve )
SEEDS=( 101 202 303 )
RUNS=()
for seed in "${SEEDS[@]}"; do
  for arm in "${ARMS[@]}"; do
    RUNS+=( "$arm $seed" )
  done
done

CONC="${1:-3}"
START="${2:-1}"
END="${3:-6}"

OUT="$REPO/study/expG_hexrange/runs"
mkdir -p "$OUT"
DRIVER="$OUT/driver_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

run_one() {
  local arm="$1" seed="$2"
  local rundir="$REPO/outputs/expG_hexrange/${arm}_s${seed}"
  local log="$OUT/${arm}_s${seed}.log"
  echo "=== $(date -Is) LAUNCH ${arm} s${seed} -> outputs/expG_hexrange/${arm}_s${seed}" | tee -a "$DRIVER"
  # pipeline/memory/num_parents pinned for the same reason as Exp A hex23 (see
  # launch_expA_hex23.sh): the matched studies ran GuidedMutationPipelineBuilder
  # + NullMemoryProvider + num_parents 2 as defaults; memory v2 is the default
  # runtime now, and relying on defaults would hand both arms a memory system
  # the matched protocol never had. stage/dag timeouts: an evaluation is five
  # ~30 s slices + five worker spawns + run_direct's post-budget scoring pass
  # per size — 3600/7200 leaves that room without masking hangs.
  $PY run.py \
    problem.name="hex_range_${arm}" \
    llm=gemini3_flash \
    pipeline=guided \
    memory=none \
    num_parents=2 \
    max_mutants=500 \
    max_tokens=32000 \
    stage_timeout=3600 \
    dag_timeout=7200 \
    hydra.run.dir="${rundir}" \
    > "$log" 2>&1
  echo "=== $(date -Is) DONE   ${arm} s${seed} exit=$?" | tee -a "$DRIVER"
}

i=$START
while [ "$i" -le "$END" ]; do
  pids=()
  for ((k=0; k<CONC && i<=END; k++, i++)); do
    read -r arm seed <<< "${RUNS[$((i-1))]}"
    run_one "$arm" "$seed" &
    pids+=($!)
  done
  echo "=== $(date -Is) WAIT batch pids=${pids[*]}" | tee -a "$DRIVER"
  wait "${pids[@]}"
  echo "=== $(date -Is) BATCH COMPLETE" | tee -a "$DRIVER"
done
echo "=== $(date -Is) ALL DONE (expG_hexrange runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
