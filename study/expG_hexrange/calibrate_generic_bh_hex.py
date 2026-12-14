"""Generic-BH hex calibration grid: train sizes ONLY, frozen grader, 30 s/size.

Hex analogue of study/expC_spherical/calibrate_generic_bh.py. Dev-side by
construction — every variant is graded by grade_range_controller on N_TRAIN
{11, 12, 15, 17, 23} at the grader's own PER_N_SECONDS and frozen grading
seed: the exact objective, budget, controller, sandbox and seed that selected
the evolved champions. The held-out/paper sizes are never touched here. The
winner (highest fitness, ties to n_valid then accepted) is frozen into
generic_bh_hex.yaml and committed before any held-out run.

Grades are wall-clock slices and therefore NOT load-invariant: run on an
otherwise idle box, and rank only rows produced under the same conditions.

Idempotent: variants already in the output JSONL are skipped on relaunch.
In full (non-smoke) mode the winner is frozen into generic_bh_hex.yaml
(calibrated: true + provenance) automatically once all variants are graded.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from study.benchmarks.hex_range_grading import (  # noqa: E402
    N_TRAIN,
    grade_range_controller,
)
from study.common.adapters import ModularAdapter  # noqa: E402


def _load_generic_bh():
    """Spec-load without sys.modules registration, exactly how grade_holdout
    loads champions: cloudpickle then ships the class to the sandbox worker by
    value instead of by an import the worker cannot resolve."""
    path = HERE / "generic_bh_hex.py"
    spec = importlib.util.spec_from_file_location("generic_bh_hex_cal", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One axis at a time around the textbook defaults: kick size, angle stiffness,
# continuation shape, and how the fixed per-call effort is split.
GRID: dict[str, dict] = {
    "default": {},
    "kick_small": {"step_scale": 0.3},
    "kick_large": {"step_scale": 1.6},
    "angles_stiff": {"angle_step_ratio": 0.2},
    "angles_loose": {"angle_step_ratio": 1.0},
    "beta_sharp": {"beta_start": 60.0, "beta_growth": 4.0},
    "stages_many_short": {"stages": 6, "maxiter_per_stage": 150},
    "cheap_calls": {"stages": 3, "maxiter_per_stage": 120},
    "penalty_stiff": {"penalty_start": 200.0},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="run one grid variant by name")
    parser.add_argument("--smoke", action="store_true", help="2 sizes x 15s")
    args = parser.parse_args()

    grid = GRID
    if args.only:
        if args.only not in GRID:
            raise SystemExit(f"no variant named {args.only!r}; have {sorted(GRID)}")
        grid = {args.only: GRID[args.only]}

    gbh = _load_generic_bh()
    instances = N_TRAIN[:2] if args.smoke else N_TRAIN
    seconds = 15.0 if args.smoke else None
    out = (
        HERE
        / "results"
        / ("calibrate_smoke.jsonl" if args.smoke else "calibrate_generic_bh_hex.jsonl")
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(line)["variant"])

    todo = {name: overrides for name, overrides in grid.items() if name not in done}
    print(
        f"{len(todo)}/{len(grid)} variants to grade: "
        f"sizes {instances} x {seconds or 'grader-default'}s -> {out.name}",
        flush=True,
    )

    for name, overrides in todo.items():
        params = {**gbh.load_params(), **overrides}
        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        metrics = grade_range_controller(
            ModularAdapter, gbh.tuned(params), instances=instances, seconds=seconds
        )
        row = {
            "variant": name,
            "params": params,
            "split": "train_smoke" if args.smoke else "train",
            "instances": list(instances),
            "seconds": seconds,
            "started_at": started,
            "duration_s": round(time.monotonic() - t0, 1),
            "metrics": metrics,
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"{name}: fitness={metrics['fitness']:.6f} "
            f"n_valid={metrics['n_valid']}/{len(instances)} "
            f"accepted={metrics['accepted']}/{metrics['proposals']} "
            f"({row['duration_s']:.0f}s)",
            flush=True,
        )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    rows.sort(
        key=lambda r: (
            r["metrics"]["fitness"],
            r["metrics"]["n_valid"],
            r["metrics"]["accepted"],
        ),
        reverse=True,
    )
    print("\nranking:", flush=True)
    for r in rows:
        print(
            f"  {r['variant']}: fitness={r['metrics']['fitness']:.6f} "
            f"n_valid={r['metrics']['n_valid']} accepted={r['metrics']['accepted']}",
            flush=True,
        )

    if not args.smoke and {r["variant"] for r in rows} >= set(GRID):
        winner = rows[0]
        frozen = {**winner["params"], "calibrated": True}
        header = (
            "# frozen by calibrate_generic_bh_hex.py "
            f"{datetime.now(UTC).isoformat(timespec='seconds')}\n"
            f"# winner: {winner['variant']} "
            f"fitness={winner['metrics']['fitness']:.6f} "
            f"n_valid={winner['metrics']['n_valid']} (train sizes only)\n"
        )
        (HERE / "generic_bh_hex.yaml").write_text(
            header + yaml.safe_dump(frozen, sort_keys=False)
        , encoding="utf-8", newline="\n")
        print(f"froze winner {winner['variant']!r} into generic_bh_hex.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
