"""D1 budget calibration for expA_aci — grade ONE (arm, seconds) cell at N=50000.

One cell per process so `getrusage(RUSAGE_CHILDREN).ru_maxrss` isolates the spawned
worker's peak resident set — the exact quantity the 8 GiB cap is enforced on. The
grading path is the FROZEN one (`_caged` + `run`/`run_direct` from
`study.benchmarks.aci_grading`) reused verbatim, so the calibration measures the
same harness the runs will use; the only addition is an optional `EventLogger` for
per-call timing on the expensive strong cells. No LLM, no network: grading is local
candidate execution + FFT scoring only.

Emits one JSON line to stdout — the machine-readable calibration record for the cell.
See `D1_budget_calibration_prereg.md` for the grid and the committed decision rule.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import resource
import time

from study.benchmarks.aci import ACIBenchmark
from study.benchmarks.aci_grading import ACI_N, _caged
from study.common.adapters import DirectEvaluator, ModularAdapter, UnifiedAdapter
from study.common.controller import SeedSchedule, run, run_direct
from study.common.events import EventLogger, Provenance, read_events
from study.protocol.settings import (
    controller_config,
    direct_minimum_launch_seconds,
    grading_seed,
)

# arm -> (problem package, default seed module, adapter for the two-stage controller).
# `basic` runs run_direct and has no adapter; `strong` shares the improve interface.
ARMS = {
    "basic": ("aci_basic", "seed1", None),
    "improve": ("aci_improve", "seed1", ModularAdapter),
    "mixed": ("aci_mixed", "seed1", UnifiedAdapter),
    "strong": ("aci_improve_warm", "warm_gemini5", ModularAdapter),
}


def load_class(package: str, seed_module: str):
    """Import by dotted path (NOT spec_from_file_location) so the class keeps its real
    ``__module__`` and pickles by reference into the spawned worker."""
    module = importlib.import_module(
        f"problems.{package}.initial_programs.{seed_module}"
    )
    return module.entrypoint()


def _run_arm(arm, adapter, program, budget, supervise, logger):
    if arm == "basic":
        outcome = run_direct(
            DirectEvaluator(
                program=program,
                instance=ACI_N,
                minimum_launch_budget_s=direct_minimum_launch_seconds("aci"),
            ),
            ACIBenchmark(items=ACI_N),
            budget,
            SeedSchedule(grading_seed()),
            supervise,
            logger,
        )
        return outcome, outcome.calls
    outcome = run(
        adapter(program),
        ACIBenchmark(items=ACI_N),
        controller_config("aci"),
        budget,
        SeedSchedule(grading_seed()),
        supervise,
        logger,
    )
    return outcome, outcome.proposals


def grade_cell(arm: str, seconds: float, seed_module: str, events_path: str | None):
    package, _default_seed, adapter = ARMS[arm]
    program_class = load_class(package, seed_module)
    provenance = Provenance(
        git_commit=os.environ.get("GIT_COMMIT", "unknown"),
        protocol_lock_sha256="d1-calibration",
        code_sha256="d1-calibration",
    )

    started = time.monotonic()
    with _caged(program_class, ACI_N, seconds) as (program, budget, supervise):
        if events_path:
            with EventLogger(events_path, provenance) as logger:
                outcome, proposals = _run_arm(
                    arm, adapter, program, budget, supervise, logger
                )
        else:
            outcome, proposals = _run_arm(
                arm, adapter, program, budget, supervise, None
            )
    wall = time.monotonic() - started

    # RUSAGE_CHILDREN.ru_maxrss is the peak resident of the largest reaped child (the
    # worker); one cell per process keeps it clean. Linux reports KiB.
    peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024

    record = {
        "arm": arm,
        "seconds": seconds,
        "items": ACI_N,
        "seed_module": f"problems.{package}.initial_programs.{seed_module}",
        "wall_elapsed_s": round(wall, 3),
        "proposals": proposals,
        "accepted": outcome.accepted,
        "valid_rate": round(outcome.valid_rate, 4),
        "best_c": outcome.objective,
        "best_valid_c": outcome.best_valid,
        "peak_rss_bytes": peak_rss,
        "peak_rss_gib": round(peak_rss / 2**30, 3),
    }

    if events_path:
        elapsed = [
            event["elapsed_s"]
            for event in read_events(events_path)
            if event.get("elapsed_s") is not None
        ]
        if elapsed:
            ordered = sorted(elapsed)
            record["percall_n"] = len(ordered)
            record["percall_p50_s"] = round(_percentile(ordered, 50), 4)
            record["percall_p95_s"] = round(_percentile(ordered, 95), 4)
            record["percall_max_s"] = round(ordered[-1], 4)

    return record


def _percentile(ordered: list[float], pct: float) -> float:
    """Linear-interpolated percentile of a pre-sorted list (numpy-'linear' convention)."""
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    frac = rank - low
    if low + 1 >= len(ordered):
        return ordered[-1]
    return ordered[low] + frac * (ordered[low + 1] - ordered[low])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--seconds", required=True, type=float)
    parser.add_argument(
        "--seed",
        default=None,
        help="seed module basename; defaults to the arm's canonical seed",
    )
    parser.add_argument(
        "--events",
        default=None,
        help="if set, write per-call events here and report p50/p95/max",
    )
    args = parser.parse_args()
    seed_module = args.seed or ARMS[args.arm][1]

    try:
        record = grade_cell(args.arm, args.seconds, seed_module, args.events)
    except Exception as err:  # a dead cell must not abort the sweep
        record = {
            "arm": args.arm,
            "seconds": args.seconds,
            "seed_module": seed_module,
            "error_type": type(err).__name__,
            "error_message": str(err),
        }

    print(json.dumps(record))


if __name__ == "__main__":
    main()
