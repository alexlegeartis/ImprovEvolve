"""Grade a frozen ACI program at an arbitrary seed and wall budget — the spherical
held-out eval (study/expC_spherical/eval_lib.py), retargeted to ACI.

This is study.benchmarks.aci_grading.grade_{controller,direct} with exactly one
deliberate change, and nothing else: the execution seed is a PARAMETER instead of the
manifest's grading_seed(). The spherical protocol runs several frozen seeds where
evolution ran one, because the seed feeds BOTH the candidate's own init
(CandidateWorker kwargs) AND the controller's proposal stream (SeedSchedule), so
distinct seeds are genuinely independent runs. The test-time compute-scaling curve
needs exactly that: K independent runs per champion, so best-of-K is a real quantity
and a total budget can be spent as T x K (T seconds per seed, K seeds).

ACI is COLD (warm_start=None) on a single instance N (no config split) — the two
structural differences from spherical, and the whole of them. The controller, budget,
sandbox, accept rule and metrics come from the frozen modules, never copied; a second
copy of any of them would turn the interface study into a study of graders.

New file rather than an edit to aci_grading: the live Exp A runs on the shared NFS tree
import study.benchmarks live — nothing they import may change mid-run.
"""

from __future__ import annotations

from typing import Any

from study.benchmarks.aci import ACIBenchmark
from study.benchmarks.aci_grading import ACI_N, _metrics
from study.common.adapters import DirectEvaluator, ModularAdapter, UnifiedAdapter
from study.common.budget import WallClockBudget
from study.common.controller import SeedSchedule, run, run_direct
from study.common.sandbox import (
    CandidateWorker,
    RemoteProgram,
    SandboxSupervisor,
    require_cpu_only_grading_process,
)
from study.protocol.settings import (
    controller_config,
    direct_minimum_launch_seconds,
    sandbox_limits,
    startup_seconds,
)

# The arm's interface is the adapter handed to the controller: None runs the direct
# baseline, ModularAdapter the improve arm, UnifiedAdapter the mixed arm — the one line
# the three problems/aci_* packages differ in, and the only thing that varies here.
ADAPTERS = {"basic": None, "improve": ModularAdapter, "mixed": UnifiedAdapter}


def grade_at_seed(
    arm: str,
    program_class: Any,
    seconds: float,
    seed: int,
    items: int = ACI_N,
) -> dict:
    """One frozen champion, one seed, one wall budget → the frozen grader's metrics.

    Byte-identical to aci_grading.grade_{controller,direct} except `seed` replaces the
    manifest grading_seed() in both the worker kwargs and the SeedSchedule.
    """
    adapter_of = ADAPTERS[arm]
    benchmark = ACIBenchmark(items=items)

    limits = sandbox_limits(seconds)
    require_cpu_only_grading_process(limits)
    worker = CandidateWorker(
        program_class=program_class,
        kwargs={"n": items, "seed": seed},
        limits=limits,
    )
    try:
        worker.start(startup_seconds("aci"))
        budget = WallClockBudget(total_s=seconds)
        program = RemoteProgram(worker)
        supervise = SandboxSupervisor(worker, budget)

        if adapter_of is None:
            outcome = run_direct(
                DirectEvaluator(
                    program=program,
                    instance=items,
                    minimum_launch_budget_s=direct_minimum_launch_seconds("aci"),
                ),
                benchmark,
                budget,
                SeedSchedule(seed),
                supervise,
            )
            proposals = outcome.calls
        else:
            outcome = run(
                adapter_of(program),
                benchmark,
                controller_config("aci"),
                budget,
                SeedSchedule(seed),
                supervise,
            )
            proposals = outcome.proposals
    finally:
        worker.close()

    return _metrics(outcome.objective, proposals, outcome.accepted, outcome.valid_rate)
