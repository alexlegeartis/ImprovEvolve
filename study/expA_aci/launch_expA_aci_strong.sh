#!/usr/bin/env bash
# Experiment A on ACI — the 10th, best-effort run: ImprovEvolve with Memory V2 on,
# a longer horizon, and a WARM-STARTED archive. NOT part of the matched 9-run
# ablation (that one disables memory and starts cold for parity with the
# spherical/hex study). This run answers a different question: how far does the
# improve arm get when it keeps the memory system, is given more iterations, AND
# is seeded from strong pre-existing programs instead of the ones() floor.
#
# It is a COMPOUND "memory-v2 stack", not a clean memory ablation: it differs from the
# ablation improve arm in several deliberate ways at once, so any gain here CANNOT be
# attributed to memory alone. The deltas:
#   1. problem.name=aci_improve_warm — the archive is seeded with 5 adapted
#      ImprovEvolve improver initial programs (C 0.71..0.88 at N=50000) instead of
#      the cold ones() seed (C=2/3). Grading is byte-identical to aci_improve
#      (same grade_controller / ModularAdapter); ONLY initial_programs differs.
#   2. memory v2 ON (rides experiment=base defaults; the ablation forces it off).
#   3. max_mutants=500 vs 200 (the longer horizon).
#   4. pipeline=memory_guided (vs guided) AND num_parents=1 (vs 2) — also from the
#      experiment=base defaults this run rides (see the compose note below). These are
#      part of the stack, not incidental; that is why no gain is attributable to memory
#      in isolation.
# N stays fixed at 50000 (the manifest's evolution instance); every warm seed emits
# exactly n and no arm cranks resolution.
#
# Mutation model: Gemini 3 Flash via OpenRouter (OPENAI_API_KEY, egress via Squid).
# Memory model:   Qwen/Qwen3-235B-A22B-Instruct-2507 via the local LiteLLM proxy
#                 (LOCAL_LLM_PROXY, bypasses Squid via NO_PROXY).
# Recipe lifted from experiments/dag_tab_envelope_s4_20260722/launch_*_memory_v2.sh:
# experiment=base already defaults to memory=v2 + pipeline=memory_guided +
# num_parents=1, so this run rides those defaults and only pins memory/llm +
# memory.run_seed on top. Do NOT add memory=none / pipeline=guided here.
#
# USAGE
#   ./launch_expA_aci_strong.sh [LABEL] [MAX_MUTANTS]   (defaults: 501 1000)
set -Eeuo pipefail

REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${GIGAEVO_PYTHON:-python3}"
cd "$REPO" || exit 1

# Use credentials from the launching environment.
export OPENAI_API_KEY="${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY for evolution}"
: "${LITELLM_MASTER_KEY:?Set LITELLM_MASTER_KEY}"
: "${LOCAL_LLM_PROXY:?Set LOCAL_LLM_PROXY}"
PROXY_HOST="${LOCAL_LLM_PROXY#*://}"; PROXY_HOST="${PROXY_HOST%%:*}"
NO_PROXY_HOSTS="$PROXY_HOST,localhost,127.0.0.1"
export NO_PROXY="$NO_PROXY_HOSTS${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY_HOSTS${no_proxy:+,$no_proxy}"

# The card embedder is cached locally; offline mode stops an already-cached load
# from becoming a network dependency through the egress proxy. Do NOT set
# SENTENCE_TRANSFORMERS_HOME (it changes the cache root).
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
unset TRANSFORMERS_CACHE SENTENCE_TRANSFORMERS_HOME || true
export HF_HUB_OFFLINE=1

export CUDA_VISIBLE_DEVICES=""                # require_cpu_only_grading_process
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$REPO"

LABEL="${1:-501}"
MAX_MUTANTS="${2:-500}"

# Preflight both endpoints before spending a long run on a dead proxy.
curl --connect-timeout 8 --max-time 30 -fsS -o /dev/null \
  -H "Authorization: Bearer $OPENAI_API_KEY" https://openrouter.ai/api/v1/models
curl --noproxy "$PROXY_HOST" --connect-timeout 5 --max-time 20 -fsS -o /dev/null \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" "$LOCAL_LLM_PROXY/models"

OUT="$REPO/study/expA_aci/runs"
mkdir -p "$OUT"
rundir="$REPO/outputs/expA_aci/strong_memv2_s${LABEL}"
log="$OUT/strong_memv2_s${LABEL}.log"
DRIVER="$OUT/driver_strong_$(date +%Y%m%d_%H%M%S).log"

if [ -e "$rundir" ]; then
  echo "ERROR: refusing to reuse existing run directory $rundir" | tee -a "$DRIVER"
  exit 2
fi

{
  echo "=== lineage ==="
  echo "repo=$REPO"
  echo "commit=$(git rev-parse HEAD)"
  echo "branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "dirty=$(git status --porcelain | wc -l) tracked-change(s)"
  echo "output_root=$rundir"
  echo "mutation_model=google/gemini-3-flash-preview (llm=gemini3_flash, OpenRouter)"
  echo "memory_model=Qwen/Qwen3-235B-A22B-Instruct-2507 (memory/llm=qwen_instruct)"
  echo "memory_proxy=$LOCAL_LLM_PROXY  no_proxy=$NO_PROXY"
  echo "memory=v2 (experiment=base default)  num_parents=1  max_mutants=$MAX_MUTANTS  run_seed=$LABEL"
  echo "warm_start=aci_improve_warm/initial_programs (warm_gemini1..5, adapted; C 0.71..0.88 @ N=50000)"
  "$PY" -c "import gigaevo, problems.aci_improve_warm.validate as v, glob; print('gigaevo=' + gigaevo.__file__); print('aci_improve_warm.validate=' + v.__file__); print('warm_seeds=' + str(sorted(glob.glob('problems/aci_improve_warm/initial_programs/*.py'))))"
} 2>&1 | tee -a "$DRIVER"

echo "=== $(date -Is) LAUNCH strong_memv2 s${LABEL} -> $rundir" | tee -a "$DRIVER"
# No max_tokens override: gemini3_flash pins the model cap at 32768 internally and the
# root max_tokens knob does not reach it; the ablation arms run the same 32768 (parity).
if "$PY" -u run.py \
    problem.name=aci_improve_warm \
    llm=gemini3_flash \
    memory/llm=qwen_instruct \
    memory.run_seed="$LABEL" \
    max_mutants="$MAX_MUTANTS" \
    stage_timeout=10800 \
    dag_timeout=14400 \
    hydra.run.dir="$rundir" \
    > "$log" 2>&1; then
  rc=0
else
  rc=$?
fi
echo "=== $(date -Is) DONE strong_memv2 s${LABEL} exit=$rc" | tee -a "$DRIVER"
exit "$rc"
