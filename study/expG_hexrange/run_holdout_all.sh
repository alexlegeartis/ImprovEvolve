#!/usr/bin/env bash
# Grade all 6 Exp G champions on the full post-hoc grid {13,14,16,18-22,24-30}.
set -u
REPO="${GIGAEVO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY=${GIGAEVO_PYTHON:-python3}
cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p study/expG_hexrange/results study/expG_hexrange/runs

pids=()
for run in improve_s101 improve_s202 improve_s303 basic_s101 basic_s202 basic_s303; do
  arm="${run%_s*}"
  prog=$(ls study/expG_hexrange/champions/"$run"/top_1_*.py | head -1)
  "$PY" study/expG_hexrange/grade_holdout.py "$prog" --arm "$arm" \
    --out "study/expG_hexrange/results/holdout_${run}.json" \
    > "study/expG_hexrange/runs/holdout_${run}.log" 2>&1 &
  pids+=($!)
  echo "launched $run ($arm) pid ${pids[-1]} prog=$prog"
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "ALL HOLDOUT JOBS DONE fail=$fail"
