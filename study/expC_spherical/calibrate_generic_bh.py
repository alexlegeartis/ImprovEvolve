"""Generic-BH calibration grid (runbook Task 08): dev14 ONLY, grading seed, 600 s.

Dev-side by construction — the grid never touches control/held-out splits and runs
at the frozen grading seed 101; the held-out execution seeds stay reserved. The
winner (highest fitness, ties to configs_improved) is frozen into generic_bh.yaml
and committed before any held-out grading.

Run AFTER the Control18 screening finishes: screening's wall-clock grades assume an
otherwise idle box (preregistered load-invariance by construction), and this grid is
14 more one-core workers per variant.

Idempotent: variants already in the output JSONL are skipped on relaunch.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from study.common.adapters import UnifiedAdapter
from study.expC_spherical.eval_lib import grade_split, read_split
from study.expC_spherical.generic_bh import load_params, tuned
from study.protocol.settings import grading_seed, manifest

HERE = Path(__file__).parent
REPO = HERE.parents[1]

DEV14 = read_split(REPO / manifest()["benchmarks"]["spherical"]["development_split"])
CALIBRATION_SECONDS = float(manifest()["budgets"]["spherical"]["screening_seconds"])

# One axis at a time around the textbook defaults: kick size, continuation shape,
# and how the fixed per-stage effort is split. 8 variants x ~10 min each.
GRID: dict[str, dict] = {
    "default": {},
    "kick_small": {"step_scale": 0.2},
    "kick_large": {"step_scale": 1.0},
    "beta_shallow": {"beta_start": 50.0, "beta_growth": 3.0},
    "beta_sharp": {"beta_start": 200.0, "beta_growth": 8.0},
    "stages_many_short": {"beta_stages": 8, "maxiter_per_stage": 90},
    "stages_few_long": {"beta_stages": 3, "maxiter_per_stage": 250},
    "cheap_calls": {"beta_stages": 4, "maxiter_per_stage": 60},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="run one grid variant by name")
    parser.add_argument("--smoke", action="store_true", help="2 configs x 45s")
    args = parser.parse_args()

    grid = GRID
    if args.only:
        if args.only not in GRID:
            raise SystemExit(f"no variant named {args.only!r}; have {sorted(GRID)}")
        grid = {args.only: GRID[args.only]}

    configs = DEV14[:2] if args.smoke else DEV14
    seconds = 45.0 if args.smoke else CALIBRATION_SECONDS
    seed = grading_seed()
    out = (
        HERE
        / "results"
        / ("calibrate_smoke.jsonl" if args.smoke else "calibrate_generic_bh.jsonl")
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(line)["variant"])

    todo = {name: overrides for name, overrides in grid.items() if name not in done}
    print(
        f"{len(todo)}/{len(grid)} variants to grade: "
        f"{len(configs)} configs x {seconds:.0f}s, seed {seed} -> {out.name}",
        flush=True,
    )

    for name, overrides in todo.items():
        params = {**load_params(), **overrides}
        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        metrics, per_config = grade_split(
            UnifiedAdapter, tuned(params), configs, seconds, seed
        )
        row = {
            "variant": name,
            "params": params,
            "split": "dev14_smoke" if args.smoke else "dev14",
            "seconds": seconds,
            "seed": seed,
            "started_at": started,
            "duration_s": round(time.monotonic() - t0, 1),
            "metrics": metrics,
            "per_config": per_config,
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"{name}: fitness={metrics.get('fitness'):.6f} "
            f"improved={metrics.get('configs_improved')}/{len(configs)} "
            f"({row['duration_s']:.0f}s)",
            flush=True,
        )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    rows.sort(
        key=lambda r: (r["metrics"]["fitness"], r["metrics"]["configs_improved"]),
        reverse=True,
    )
    print("\nranking:", flush=True)
    for r in rows:
        print(
            f"  {r['variant']}: fitness={r['metrics']['fitness']:.6f} "
            f"improved={r['metrics']['configs_improved']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
