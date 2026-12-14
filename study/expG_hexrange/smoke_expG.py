"""Smoke the Exp G range graders on seed programs before launch.

Loads seed files by path, extracts the class via entrypoint(), and grades it
with the arm's own range grader — same code path evolution will run, with an
optional per-size seconds override so plumbing can be checked in minutes and
the real slice checked once before launch.

Usage:
  python smoke_expG.py [--seconds 6] [--seed-indices 1] [--arms improve basic]
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from study.benchmarks.hex_range_grading import (  # noqa: E402
    grade_range_controller,
    grade_range_direct,
)
from study.common.adapters import ModularAdapter  # noqa: E402

SEEDS = {
    "improve": REPO / "problems/hex_range_improve/initial_programs",
    "basic": REPO / "problems/hex_range_basic/initial_programs",
}


def load_class(path: Path):
    spec = importlib.util.spec_from_file_location(f"smoke_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.entrypoint()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--seed-indices", type=int, nargs="+", default=[1])
    parser.add_argument("--arms", nargs="+", default=["improve", "basic"])
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "results" / "smoke.json"
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for arm in args.arms:
        for i in args.seed_indices:
            path = SEEDS[arm] / (
                f"gemini{i}.py" if arm == "improve" else f"gemini{i}_direct.py"
            )
            cls = load_class(path)
            t0 = time.monotonic()
            if arm == "improve":
                metrics = grade_range_controller(
                    ModularAdapter, cls, seconds=args.seconds
                )
            else:
                metrics = grade_range_direct(cls, seconds=args.seconds)
            row = {
                "arm": arm,
                "seed_file": path.name,
                "seconds_per_n": args.seconds,
                "wall_s": round(time.monotonic() - t0, 1),
                "metrics": metrics,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
