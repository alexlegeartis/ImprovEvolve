"""Exp E transfer check — decision-gate clause: no material transfer degradation.

Grades each cell's best adapted program, plus the frozen champion p0 as the
reference, on the preregistered transfer instances
(expert_hint_adaptation.hex.transfer_instances) at the study-wide transfer
budget (budgets.hex.transfer_seconds_per_program_instance). Grading is the
study's own path — grade_controller / ModularAdapter / frozen seed schedule —
so a transfer number and an adaptation number never disagree on harness.

One JSONL row per program-instance pair, appended as it lands (crash-safe).
Shard for wall-clock:  --offset 0 --stride 2  and  --offset 1 --stride 2.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import time

from study.benchmarks.hex_grading import grade_controller
from study.common.adapters import ModularAdapter
from study.prompts.render import REPO
from study.protocol.settings import manifest
from study.seeds.arms import load

HERE = Path(__file__).parent
PROGRAMS = {
    "p0": REPO / "problems/hex26_adapt/initial_programs/p0_improver.py",
    "sample_no_hint": HERE / "transfer/programs/sample_no_hint.py",
    "sample_hint": HERE / "transfer/programs/sample_hint.py",
    "evolve_no_hint": HERE / "transfer/programs/evolve_no_hint.py",
    "evolve_hint": HERE / "transfer/programs/evolve_hint.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    instances = manifest()["expert_hint_adaptation"]["hex"]["transfer_instances"]
    seconds = args.seconds or float(
        manifest()["budgets"]["hex"]["transfer_seconds_per_program_instance"]
    )
    out = args.out or HERE / "results" / f"transfer_o{args.offset}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    pairs = [(name, n) for name in PROGRAMS for n in instances]
    mine = pairs[args.offset :: args.stride]
    print(f"{len(mine)}/{len(pairs)} pairs, {seconds:.0f}s each -> {out}", flush=True)

    for name, n in mine:
        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        metrics = grade_controller(ModularAdapter, load(PROGRAMS[name]), n, seconds)
        row = {
            "program": name,
            "n": n,
            "seconds": seconds,
            "started_at": started,
            "duration_s": round(time.monotonic() - t0, 1),
            **metrics,
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        L = -metrics["fitness"] if metrics["is_valid"] else None
        print(f"{name:>15} n={n}  L={L}  valid={metrics['is_valid']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
