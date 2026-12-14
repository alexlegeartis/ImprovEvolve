#!/bin/bash
# Experiment A on HEX n=23 — 3-arm interface ablation (manifest benchmarks.hex:
# evolution_instances [23], runs_per_representation 5, staged 2+3).
#
# 15 runs = seeds {101,202,303,404,505} x arms {basic,improve,mixed}, seed-major
# so every CONC=2 batch interleaves arms (manifest interleave_methods: true).
# Stage 1 = runs 1-6 (seeds 101,202) — INFRASTRUCTURE checkpoint only: inspect
# crash rate / invalid fraction / cost, never who is winning; stage 2 = runs 7-15
# and runs regardless of relative performance (staging_is_infrastructure_only).
# Seeds are replica LABELS: gigaevo has no global RNG seed knob (Exp A v2 ran the
# same way); grading determinism comes from the frozen grading_seed inside the
# harness, not from these.
#
# USAGE
#   ./launch_expA_hex23.sh [CONC] [START] [END]   (1-based inclusive)
#     stage 1: ./launch_expA_hex23.sh 2 1 6
#     stage 2: ./launch_expA_hex23.sh 2 7 15
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}

ARMS=( basic improve mixed )
SEEDS=( 101 202 303 404 505 )
RUNS=()
for seed in "${SEEDS[@]}"; do
  for arm in "${ARMS[@]}"; do
    RUNS+=( "$arm $seed" )
  done
done

CONC="${1:-2}"
START="${2:-1}"
END="${3:-6}"

OUT="$REPO/study/expA_hex23/runs"
mkdir -p "$OUT"
DRIVER="$OUT/driver_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

run_one() {
  local arm="$1" seed="$2"
  local rundir="$REPO/outputs/expA_hex23/${arm}_s${seed}"
  local log="$OUT/${arm}_s${seed}.log"
  echo "=== $(date -Is) LAUNCH ${arm} s${seed} -> outputs/expA_hex23/${arm}_s${seed}" | tee -a "$DRIVER"
  # pipeline/memory/num_parents pinned to what Exp A v2 spherical composed to
  # (outputs/expA_v2/*/.hydra/config.yaml: GuidedMutationPipelineBuilder +
  # NullMemoryProvider + num_parents 2). They were DEFAULTS then; 490bde4d made
  # memory v2 the default runtime, so relying on defaults now would hand every
  # arm a memory system the matched spherical study never had.
  # stage_timeout/dag_timeout raised from 3600/7200: run_direct scores its
  # collected results AFTER the 600 s budget (controller.py run_direct), and a
  # fast proposer like the trivial seed (~480 calls/s -> ~287k results at
  # ~11 ms each) needs ~55 min of post-pass — the default killed the basic
  # seed at exactly 3600 s (smoke2, 2026-07-17). Harness-only: the grading
  # budget and acceptance rule are untouched; pinned on all arms for symmetry.
  $PY run.py \
    problem.name="hex23_${arm}" \
    llm=gemini3_flash \
    pipeline=guided \
    memory=none \
    num_parents=2 \
    max_mutants=500 \
    max_tokens=32000 \
    stage_timeout=10800 \
    dag_timeout=14400 \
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
echo "=== $(date -Is) ALL DONE (expA_hex23 runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
