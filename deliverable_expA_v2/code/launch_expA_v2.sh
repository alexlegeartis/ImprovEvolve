#!/bin/bash
# Experiment A, v2 (trivial-equal seeds): 15 runs = 3 arms x 5 replicas.
#
# WHAT CHANGED FROM v1
#   Every arm is now seeded with ONE trivial identity program that returns the Cohn
#   warm start unchanged, so every seed scores fitness == 0.000 EXACTLY on every config
#   (smoke-verified: mu_proposed == mu_cohn to full float64 precision, all three arms).
#   This removes the v1 seed-start confound (basic ~0.057 vs mixed/improve ~0.15): all
#   15 runs now begin from a provably identical, exactly-zero start, so every difference
#   in final fitness is attributable to the interface + the evolutionary search.
#
# CONCURRENCY (batches of two, monitored)
#   v1 ran strictly sequentially: one run = max_in_flight(8) x 14 configs = 112 grading
#   workers, and the 120s startup ceiling was validated at exactly that load (worst
#   worker ready 52.8s). Two concurrent runs = 224 workers on 192 cores; 52.8s projects
#   to ~105s, still under the ceiling, and most of a run is LLM-latency-bound so grading
#   bursts stagger. That is PLAUSIBLE, not proven, so batch 1 is a monitored probe: if it
#   shows startup-ceiling breaches or invalid_fraction well above v1's ~26% baseline (or
#   elevated LLM failures from doubled OpenRouter QPS), fall back to sequential.
#
#   Distinct hydra.run.dir per run (outputs/expA_v2/<arm>_r<rep>) makes concurrent runs
#   fully isolated (storage/memory/llm_io all land under the run dir) -- no timestamp
#   collision, no stagger needed. Output location cannot affect fitness, so the search is
#   byte-identical to v1's verbatim command otherwise.
#
# USAGE
#   ./launch_expA_v2.sh [CONC] [START] [END]   (1-based inclusive run indices)
#     batch-1 probe : ./launch_expA_v2.sh 2 1 2
#     proceed       : ./launch_expA_v2.sh 2 3 15
#     fallback      : ./launch_expA_v2.sh 1 3 15
#   Default: CONC=2 START=1 END=15 (full campaign, batches of two).

set -u
REPO=${GIGAEVO_REPO:-/path/to/gigaevo}
cd "$REPO"

set -a
source .env
set +a

export OPENAI_API_KEY="$OPENROUTER_API_KEY"   # llm/gemini3_flash.yaml reads this name
export HTTPS_PROXY="$SQUID_PROXY"             # OpenRouter egress
export HTTP_PROXY="$SQUID_PROXY"
export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}

# Ordered run list. Pairs (1,2)(3,4)... mix arms so every batch's load treatment is
# symmetric across arms; each arm appears exactly 5 times.
RUNS=( "basic 1" "mixed 1" "improve 1" "basic 2" "mixed 2" "improve 2" \
       "basic 3" "mixed 3" "improve 3" "basic 4" "mixed 4" "improve 4" \
       "basic 5" "mixed 5" "improve 5" )

CONC="${1:-2}"
START="${2:-1}"
END="${3:-15}"

OUT="$REPO/ImprovEvolve/runs_v2"
mkdir -p "$OUT"
DRIVER="$OUT/driver_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

run_one() {
  local arm="$1" rep="$2"
  local rundir="$REPO/outputs/expA_v2/${arm}_r${rep}"
  local log="$OUT/${arm}_r${rep}.log"
  echo "=== $(date -Is) LAUNCH ${arm} r${rep} -> outputs/expA_v2/${arm}_r${rep}" | tee -a "$DRIVER"
  $PY run.py \
    problem.name="spherical_${arm}" \
    llm=gemini3_flash \
    max_mutants=500 \
    max_tokens=32000 \
    hydra.run.dir="${rundir}" \
    > "$log" 2>&1
  echo "=== $(date -Is) DONE   ${arm} r${rep} exit=$?" | tee -a "$DRIVER"
}

i=$START
while [ "$i" -le "$END" ]; do
  pids=()
  for ((k=0; k<CONC && i<=END; k++, i++)); do
    read -r arm rep <<< "${RUNS[$((i-1))]}"
    run_one "$arm" "$rep" &
    pids+=($!)
  done
  echo "=== $(date -Is) WAIT batch pids=${pids[*]}" | tee -a "$DRIVER"
  wait "${pids[@]}"
  echo "=== $(date -Is) BATCH COMPLETE" | tee -a "$DRIVER"
done
echo "=== $(date -Is) ALL DONE (runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
