"""Grade a frozen program on an arbitrary split, seed, and budget — per-config outcomes kept.

This is study.benchmarks.spherical_grading._grade_config with two deliberate changes,
and nothing else:

  1. the execution seed is a PARAMETER instead of the manifest's grading_seed(), because
     the held-out protocol runs three frozen seeds (manifest heldout_execution_seeds)
     where evolution ran one;
  2. the per-config ConfigOutcome rows are RETURNED instead of aggregated away, because
     the held-out report owes results by dimension and N, and all failures.

The controller, budget, sandbox, warm start, accept rule and metrics aggregation are
imported from the frozen modules, not copied. Screening calls this with seed=101 (the
study's frozen grading seed) so the dev-side path is identical to evolution's.

New file rather than an edit: the hex23 Exp A runs on the shared NFS tree import
study.benchmarks live — nothing they import may change mid-run.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from study.benchmarks.spherical import SphericalBenchmark
from study.benchmarks.spherical_grading import ConfigOutcome, _metrics
from study.common.adapters import DirectEvaluator, ModularAdapter, UnifiedAdapter
from study.common.budget import WallClockBudget
from study.common.controller import SeedSchedule, run, run_direct
from study.common.sandbox import (
    CandidateWorker,
    RemoteProgram,
    SandboxSupervisor,
    require_cpu_only_grading_process,
)
from study.protocol.catalogue import floored, gain, warm_start
from study.protocol.settings import (
    controller_config,
    direct_minimum_launch_seconds,
    sandbox_limits,
    startup_seconds,
)

WORST_MU = 1.0

ADAPTERS = {"basic": None, "improve": ModularAdapter, "mixed": UnifiedAdapter}


def _grade_config_at_seed(
    adapter_of: Any | None,
    program_class: Any,
    dimension: int,
    count: int,
    seconds: float,
    seed: int,
) -> ConfigOutcome:
    cohn = warm_start(dimension, count)
    benchmark = SphericalBenchmark(dimension=dimension, count=count)

    limits = sandbox_limits(seconds)
    require_cpu_only_grading_process(limits)
    worker = CandidateWorker(
        program_class=program_class,
        kwargs={"n": count, "d": dimension, "seed": seed},
        limits=limits,
    )
    try:
        worker.start(startup_seconds("spherical"))
        budget = WallClockBudget(total_s=seconds)
        program = RemoteProgram(worker)
        supervise = SandboxSupervisor(worker, budget)

        if adapter_of is None:
            outcome = run_direct(
                DirectEvaluator(
                    program=program,
                    instance=cohn.points,
                    minimum_launch_budget_s=direct_minimum_launch_seconds("spherical"),
                ),
                benchmark,
                budget,
                SeedSchedule(seed),
                supervise,
                warm_start=cohn.points,
            )
            proposals = outcome.calls
        else:
            outcome = run(
                adapter_of(program, cohn.points),
                benchmark,
                controller_config("spherical"),
                budget,
                SeedSchedule(seed),
                supervise,
                warm_start=cohn.points,
            )
            proposals = outcome.proposals
    finally:
        worker.close()

    mu_best = cohn.mu_cohn if outcome.objective is None else outcome.objective
    scored = WORST_MU if outcome.best_valid is None else outcome.best_valid

    return ConfigOutcome(
        dimension=dimension,
        count=count,
        mu_cohn=cohn.mu_cohn,
        mu_best=mu_best,
        mu_proposed=outcome.best_valid,
        gain=gain(scored, cohn.mu_cohn),
        gain_floored=floored(gain(mu_best, cohn.mu_cohn)),
        proposals=proposals,
        accepted=outcome.accepted,
        valid_rate=outcome.valid_rate,
    )


def grade_split(
    adapter_of: Any | None,
    program_class: Any,
    configs: tuple[tuple[int, int], ...],
    seconds: float,
    seed: int,
    max_workers: int | None = None,
) -> tuple[dict, list[dict]]:
    """(aggregate metrics, per-config rows). Configs graded concurrently, one worker
    each with cpu_limit 1, exactly as the frozen grader runs the development panel."""
    with ThreadPoolExecutor(max_workers=max_workers or len(configs)) as pool:
        outcomes = list(
            pool.map(
                lambda config: _grade_config_at_seed(
                    adapter_of, program_class, config[0], config[1], seconds, seed
                ),
                configs,
            )
        )
    return _metrics(outcomes), [asdict(o) for o in outcomes]


def read_split(path) -> tuple[tuple[int, int], ...]:
    import csv

    rows = csv.DictReader(open(path, encoding="utf-8").read().splitlines())
    return tuple((int(r["dimension"]), int(r["count"])) for r in rows)
