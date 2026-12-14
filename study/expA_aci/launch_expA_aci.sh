#!/bin/bash
# Experiment A on ACI (second autocorrelation inequality), N=50000 — 3-arm
# interface ablation (manifest benchmarks.aci: evolution_instances [50000], cold).
#
# 9 runs = seeds {101,202,303} x arms {basic,improve,mixed}, seed-major so every
# CONC=3 batch runs one replicate's 3 arms together at equal machine load
# (interleave_methods): under a wall-clock budget, co-scheduling makes load symmetric
# across arms instead of part of the treatment. 3 seeds, not the protocol's precommitted
# 5: this is the owner-scoped ACI slice ("3 seeds x 3 arms = 9, similar to spherical") —
# a smaller replicate count than hex/spherical, recorded as such in JOURNAL.md. The 3
# runs per arm are INDEPENDENT replicates (temp 0.6 unseeded, no shared RNG seed), not
# within-seed pairs — underpowered by design; the read is effect direction + trajectory
# across replicates, not a significance test. Stage 1 = runs 1-6 (seeds 101,202)
# INFRASTRUCTURE checkpoint only (crash
# rate / invalid fraction / cost, never who is winning); stage 2 = runs 7-9 (seed
# 303) and runs regardless of relative performance (staging_is_infrastructure_only).
# Seeds are replica LABELS: gigaevo has no global RNG seed knob; grading determinism
# comes from the frozen grading_seed inside the harness, not from these.
#
# COLD, like hex23: each arm builds f from scratch (generate_config / propose(None) /
# solve), no warm start. Fitness = best C reached from the ones() floor (2/3).
#
# USAGE
#   ./launch_expA_aci.sh [CONC] [START] [END]   (1-based inclusive)
#     stage 1: ./launch_expA_aci.sh 3 1 6
#     stage 2: ./launch_expA_aci.sh 3 7 9
set -Eeuo pipefail
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

PY=${GIGAEVO_PYTHON:-python3}

# Stagger successive arm startups a few seconds so 9 heavy run.py imports + proxy handshakes
# don't spike as one burst (courtesy, not load-bearing). All arms still run concurrently —
# "in parallel" is preserved. Default 8s; set STAGGER=0 to spawn simultaneously.
STAGGER="${STAGGER:-8}"

ARMS=( basic improve mixed )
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
[[ "$CONC" =~ ^[1-9][0-9]*$ ]] || { echo "ABORT: CONC='$CONC' must be a positive integer"; exit 1; }
[[ "$START" =~ ^[1-9][0-9]*$ ]] || { echo "ABORT: START='$START' must be a positive integer"; exit 1; }
[[ "$END" =~ ^[1-9][0-9]*$ ]] && [ "$END" -ge "$START" ] && [ "$END" -le "${#RUNS[@]}" ] || { echo "ABORT: END='$END' must be an integer in [$START, ${#RUNS[@]}]"; exit 1; }

OUT="$REPO/study/expA_aci/runs"
mkdir -p "$OUT"
DRIVER="$OUT/driver_$(date +%Y%m%d_%H%M%S)_c${CONC}_${START}-${END}.log"

# Lineage, recorded once per driver invocation (feedback_always_check_code_lineage).
{
  echo "=== lineage ==="
  echo "repo=$REPO"
  echo "commit=$(git rev-parse HEAD 2>/dev/null)"
  echo "branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
  echo "dirty=$(git status --porcelain 2>/dev/null | wc -l) tracked-change(s)"
  echo "output_root=$OUT"
  echo "mutation_model=google/gemini-3-flash-preview (llm=gemini3_flash, OpenRouter)"
  echo "memory=none  pipeline=guided  num_parents=2  (matched to the spherical/hex ablation)"
  "$PY" -c "import gigaevo, problems.aci_improve.validate as v; print('gigaevo=' + gigaevo.__file__); print('aci_improve.validate=' + v.__file__)"
} 2>&1 | tee -a "$DRIVER"

run_one() {
  local arm="$1" seed="$2"
  local rundir="$REPO/outputs/expA_aci/${arm}_s${seed}"
  local log="$OUT/${arm}_s${seed}.log"
  if [ -e "$rundir" ]; then
    echo "=== $(date -Is) SKIP ${arm} s${seed}: $rundir already exists (refuse to reuse)" | tee -a "$DRIVER"
    return 2
  fi
  echo "=== $(date -Is) LAUNCH ${arm} s${seed} -> outputs/expA_aci/${arm}_s${seed}" | tee -a "$DRIVER"
  # pipeline/memory/num_parents pinned to what the matched spherical/hex Exp A
  # composed to (GuidedMutationPipelineBuilder + NullMemoryProvider + num_parents 2).
  # experiment=base now defaults to memory v2 + memory_guided + num_parents 1, so
  # relying on defaults would hand every ablation arm a memory system the matched
  # study never had. The 10th run (launch_expA_aci_strong.sh) is the one that keeps
  # memory v2 on, deliberately, and is NOT part of this matched comparison.
  # stage_timeout/dag_timeout raised from 3600/7200: run_direct scores its collected
  # results AFTER the 600s budget (controller.py run_direct), and a fast cold seed
  # (~ms per FFT grade) accumulates a large backlog whose post-pass scoring needs
  # tens of minutes — the default killed hex23's basic seed at exactly 3600s.
  # Harness-only: the 600s grading budget and the accept rule are untouched; pinned
  # on all arms for symmetry.
  # No max_tokens override: gemini3_flash pins the model cap at 32768 internally, and
  # the root max_tokens knob does not reach it (nothing in this compose reads
  # ${max_tokens}). hex23/spherical ran the identical preset, so 32768 is the parity
  # value on every arm; passing max_tokens=32000 only looked effective.
  local rc=0
  $PY run.py \
    problem.name="aci_${arm}" \
    llm=gemini3_flash \
    pipeline=guided \
    memory=none \
    num_parents=2 \
    max_mutants=200 \
    stage_timeout=10800 \
    dag_timeout=14400 \
    hydra.run.dir="${rundir}" \
    > "$log" 2>&1 || rc=$?
  echo "=== $(date -Is) DONE   ${arm} s${seed} exit=${rc}" | tee -a "$DRIVER"
  return $rc
}

FAILED=0
i=$START
while [ "$i" -le "$END" ]; do
  pids=()
  labels=()
  for ((k=0; k<CONC && i<=END; k++, i++)); do
    read -r arm seed <<< "${RUNS[$((i-1))]}"
    run_one "$arm" "$seed" &
    pids+=($!)
    labels+=("${arm}_s${seed}")
    [ "$i" -lt "$END" ] && sleep "$STAGGER"   # spread heavy startups (courtesy, not load-bearing)
  done
  echo "=== $(date -Is) WAIT batch pids=${pids[*]}" | tee -a "$DRIVER"
  for idx in "${!pids[@]}"; do
    rc=0
    wait "${pids[$idx]}" || rc=$?
    if [ "$rc" -ne 0 ]; then
      FAILED=1
      echo "=== $(date -Is) FAIL ${labels[$idx]} (pid ${pids[$idx]}) exit=${rc}" | tee -a "$DRIVER"
    fi
  done
  echo "=== $(date -Is) BATCH COMPLETE" | tee -a "$DRIVER"
done
if [ "$FAILED" -ne 0 ]; then
  echo "=== $(date -Is) ABORT: one or more expA_aci runs failed or were skipped (see FAIL lines)" | tee -a "$DRIVER"
  exit 1
fi
echo "=== $(date -Is) ALL DONE (expA_aci runs ${START}-${END}, conc=${CONC})" | tee -a "$DRIVER"
