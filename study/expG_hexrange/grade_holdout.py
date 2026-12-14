"""Post-hoc held-out grading for Exp G champions and baselines.

Grades a program file on the holdout sizes {13, 14, 16}, the post-hoc report
sizes {18, 19, 20, 21, 22} and beyond-range extrapolation {24..30} with the
SAME per-size protocol evolution used (hex_range_grading, equal 30 s slices,
frozen Exp A sandbox/verifier/acceptance). Never run before the runs
complete — holdout stays holdout.

Grading is ONE pass over all requested sizes (identical physics to the
frozen grader); the report then splits per-size results into separate
holdout / post_hoc / beyond_range blocks so aggregates never mix tiers.
n=16 was later also contacted by the big-budget sweep: it is reported as
exploratory; {13, 14} stay confirmatory.

Arms map to grading interfaces: improve, bh and improve_alg1 drive the
controller loop; basic calls solve() directly. basicu is deliberately NOT
gradable here — its ~280 s internal deadline cannot fit the frozen 30 s
slices and would grade invalid. For --arm bh pass generic_bh_hex.py itself,
NOT the baselines/bh_s0 shim: the shim's top-level import registers the
module in sys.modules, which makes cloudpickle ship the class by reference
that the sandbox worker cannot resolve.

Usage:
  python grade_holdout.py PROGRAM.py --arm improve|basic|bh|improve_alg1
      [--instances 13 14 16] [--seconds 30] [--out results/holdout_X.json]
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from study.benchmarks.hex_range_grading import (  # noqa: E402
    INVALID_FITNESS,
    INVALID_PENALTY,
    N_HOLDOUT,
    PER_N_SECONDS,
    grade_range_controller,
    grade_range_direct,
)
from study.common.adapters import ModularAdapter  # noqa: E402

POST_HOC = (18, 19, 20, 21, 22)
BEYOND_RANGE = (24, 25, 26, 27, 28, 29, 30)
CONTROLLER_ARMS = ("improve", "bh", "improve_alg1")


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"holdout_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def block_metrics(metrics: dict, block_sizes: tuple[int, ...]) -> dict | None:
    """Re-aggregate the frozen grader's per-n fitness over one size tier,
    mirroring hex_range_grading._aggregate exactly."""
    per_n = {
        n: metrics[f"fitness_{n}"] for n in block_sizes if f"fitness_{n}" in metrics
    }
    if not per_n:
        return None
    ratios = [-f / math.sqrt(n) for n, f in per_n.items() if f != INVALID_FITNESS]
    n_invalid = len(per_n) - len(ratios)
    fitness = (
        -(sum(ratios) / len(ratios) + INVALID_PENALTY * n_invalid)
        if ratios
        else INVALID_FITNESS
    )
    return {
        "instances": sorted(per_n),
        "fitness": fitness,
        "n_valid": len(ratios),
        "n_invalid": n_invalid,
        "per_n_fitness": {str(n): per_n[n] for n in sorted(per_n)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--arm", choices=[*CONTROLLER_ARMS, "basic"], required=True)
    parser.add_argument(
        "--instances",
        type=int,
        nargs="+",
        default=list(N_HOLDOUT + POST_HOC + BEYOND_RANGE),
    )
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.arm == "bh" and args.program.name != "generic_bh_hex.py":
        raise SystemExit(
            "--arm bh must grade generic_bh_hex.py directly, not a shim "
            "(a shim's import poisons cloudpickle by-value shipping)"
        )
    mod = load_module(args.program)
    if args.arm == "bh" and not mod.load_params().get("calibrated", False):
        raise SystemExit(
            "generic_bh_hex.yaml has calibrated: false — run "
            "calibrate_generic_bh_hex.py to freeze a winner before holdout grading"
        )
    cls = mod.entrypoint()

    out = args.out or (
        Path(__file__).parent
        / "results"
        / f"holdout_{args.arm}_{args.program.stem}.json"
    )
    if out.exists():
        raise SystemExit(
            f"{out} exists — refusing to overwrite a grading record; pass --out"
        )

    instances = tuple(args.instances)
    seconds = PER_N_SECONDS if args.seconds is None else args.seconds
    t0 = time.monotonic()
    if args.arm in CONTROLLER_ARMS:
        metrics = grade_range_controller(
            ModularAdapter, cls, instances=instances, seconds=seconds
        )
    else:
        metrics = grade_range_direct(cls, instances=instances, seconds=seconds)

    tiers = set(N_HOLDOUT) | set(POST_HOC) | set(BEYOND_RANGE)
    blocks = {
        "holdout": block_metrics(metrics, N_HOLDOUT),
        "post_hoc": block_metrics(metrics, POST_HOC),
        "beyond_range": block_metrics(metrics, BEYOND_RANGE),
        "other": block_metrics(metrics, tuple(sorted(set(instances) - tiers))),
    }
    row = {
        "program": str(args.program),
        "arm": args.arm,
        "interface": "controller" if args.arm in CONTROLLER_ARMS else "direct",
        "instances": list(instances),
        "seconds_per_n": seconds,
        "wall_s": round(time.monotonic() - t0, 1),
        "metrics": metrics,
        "blocks": {name: b for name, b in blocks.items() if b is not None},
    }
    if 16 in instances:
        row["notes"] = (
            "n=16 contacted by the big-budget sweep before grading decisions "
            "froze -> exploratory; {13, 14} confirmatory"
        )
    print(json.dumps(row, indent=2))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
