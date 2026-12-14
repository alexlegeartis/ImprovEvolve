"""Exp E transfer load control — re-grade p0 on the claim-bearing instances.

The transfer table's gains live on n=15/16/17; whether +0.01 is signal depends
on the grade-to-grade spread of the identical program on the identical
instance. Same call path as transfer_check.py (grade_controller /
ModularAdapter / frozen seed schedule), sharded the same way, so the control
differs from the sweep only in when it ran.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import time

from study.benchmarks.hex_grading import grade_controller
from study.common.adapters import ModularAdapter
from study.expE.transfer_check import PROGRAMS
from study.protocol.settings import manifest
from study.seeds.arms import load

HERE = Path(__file__).parent
INSTANCES = [15, 16, 17]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    seconds = float(
        manifest()["budgets"]["hex"]["transfer_seconds_per_program_instance"]
    )
    out = HERE / "results" / "transfer_p0_loadcontrol.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    mine = INSTANCES[args.offset :: args.stride]
    print(f"{len(mine)}/{len(INSTANCES)} instances, {seconds:.0f}s each -> {out}", flush=True)

    for n in mine:
        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        metrics = grade_controller(ModularAdapter, load(PROGRAMS["p0"]), n, seconds)
        row = {
            "program": "p0_control",
            "n": n,
            "seconds": seconds,
            "started_at": started,
            "duration_s": round(time.monotonic() - t0, 1),
            **metrics,
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        L = -metrics["fitness"] if metrics["is_valid"] else None
        print(f"p0_control n={n}  L={L}  valid={metrics['is_valid']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
