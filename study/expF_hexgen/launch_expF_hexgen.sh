#!/bin/bash
# Exp F — generalizable GigaEvo hexagon baseline for the paper comparison table
# (plans/2026-07-17-hexgen-baseline-table-fix.md). 3 replicas of the direct
# single-call task problems/hexagon_pack_general (hexagon_pack semantics +
# generality-demanding prompt + 5 seeds transferred from ImprovEvolve's
# hexagon_improver initials).
#
# Replica labels 101/202/303 follow the Exp A convention: gigaevo has no global
# RNG seed knob, so these only name the run dirs; per-eval determinism comes
# from entrypoint(seed=0) inside the harness.
#
# USAGE
#   ./launch_expF_hexgen.sh [CONC] [START] [END]   (1-based inclusive)
#     all three: ./launch_expF_hexgen.sh 3 1 3
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}

LABELS=( 101 202 303 )

CONC="${1:-3}"
START="${2:-1}"
END="${3:-3}"

OUT="$REPO/study/expF_hexgen/runs"
mkdir -p "$OUT"
DRIVER="$OUT/driver_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

run_one() {
  local label="$1"
  local rundir="$REPO/outputs/expF_hexgen/r${label}"
  local log="$OUT/r${label}.log"
  echo "=== $(date -Is) LAUNCH r${label} -> outputs/expF_hexgen/r${label}" | tee -a "$DRIVER"
  # pipeline/memory/num_parents pinned to what the paper-era runs composed to
  # (memory v2 + num_parents=1 became defaults later via 490bde4d and must not
  # leak into a baseline the paper compares against).
  # stage_timeout=300 mirrors the paper's documented 5-minute evaluation limit
  # (tab:hyperparameters); the transferred seeds self-limit at 240 s inside
  # entrypoint(). dag_timeout=1800 is slack for LLM stages, not evaluation.
  $PY run.py \
    problem.name=hexagon_pack_general \
    llm=gemini3_flash \
    pipeline=guided \
    memory=none \
    num_parents=2 \
    max_mutants=500 \
    max_tokens=32000 \
    stage_timeout=300 \
    dag_timeout=1800 \
    hydra.run.dir="${rundir}" \
    > "$log" 2>&1
  echo "=== $(date -Is) DONE   r${label} exit=$?" | tee -a "$DRIVER"
}

i=$START
while [ "$i" -le "$END" ]; do
  pids=()
  for ((k=0; k<CONC && i<=END; k++, i++)); do
    run_one "${LABELS[$((i-1))]}" &
    pids+=($!)
  done
  echo "=== $(date -Is) WAIT batch pids=${pids[*]}" | tee -a "$DRIVER"
  wait "${pids[@]}"
  echo "=== $(date -Is) BATCH COMPLETE" | tee -a "$DRIVER"
done
echo "=== $(date -Is) ALL DONE (expF_hexgen runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
