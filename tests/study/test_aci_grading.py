"""The ACI interface-study grader: the metric maximizes C, the sign is not flipped,
and every arm's cold seed grades valid at the from-scratch floor.

The one confound this apparatus removes is "the arms differ in something other than
their interface". So the load-bearing checks are: the objective is the calibrated C
(reproducing the published anchor), it is MAXIMIZED (fitness is the raw C, not the
negated L hex stores), an infeasible f is None rather than a fabricated number, and
the three cold seeds all reach the same 2/3 floor through the same frozen controller.

Grading logic is exercised in-process against the real controller and the real seed
files, the way test_direct_evolve does it -- the sandbox worker path is covered by
test_sandbox and by the gated smoke, not re-spawned here.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from study.benchmarks.aci import ACCEPTANCE_ABS_TOLERANCE, ACIBenchmark, compute_c
from study.benchmarks.aci_grading import ACI_N, INVALID_FITNESS, _metrics
from study.common.adapters import (
    DirectEvaluator,
    ModularAdapter,
    UnifiedAdapter,
    attempt,
)
from study.common.budget import WallClockBudget
from study.common.controller import SeedSchedule, run, run_direct
from study.expD_aci.verifier import MIN_RESOLUTION
from study.protocol.settings import (
    best_known,
    controller_config,
    evolution_instance,
)

REPO = Path(__file__).resolve().parents[2]
ANCHOR = REPO / "study/expD_aci/artifacts/alphaevolve_start.json"

# The published AlphaEvolve record, measured through this exact convention 2026-07-23.
ANCHOR_C = 0.9610210777840239
# The analytic cold floor. The FFT reproduces 2/3 to ~1 ULP, so the tolerance is fp
# noise, not slack in the claim.
FLOOR_C = 2.0 / 3.0

SMALL_N = 200  # >= MIN_RESOLUTION, small enough that a full controller run is instant.


def _anchor_f() -> np.ndarray:
    return np.asarray(json.loads(ANCHOR.read_text(encoding="utf-8"))["f"], dtype=np.float64)


def _seed_program(arm: str):
    """The actual shipped cold seed for an arm, loaded from its problem package."""
    path = REPO / f"problems/aci_{arm}/initial_programs/seed1.py"
    spec = importlib.util.spec_from_file_location(f"aci_{arm}_seed1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.entrypoint()(n=SMALL_N, seed=0)


def _fake_clock(total_s: float):
    """A WallClockBudget plus a supervise() that bills 1s per call, so the run is
    bounded by call count and never touches a real clock."""
    now = [0.0]
    budget = WallClockBudget(total_s=total_s, clock=lambda: now[0])

    def supervise(call, label):
        now[0] += 1.0
        return attempt(call, label)

    return budget, supervise


# --- the benchmark: what counts as a valid f, and what its C is ---------------------


def test_the_alphaevolve_anchor_grades_to_the_published_record():
    """If the convention here disagreed with expD's, the arms would be chasing a
    different number than the one the paper reports."""
    c = ACIBenchmark(items=50000).validate(_anchor_f())

    assert c is not None
    assert abs(c - ANCHOR_C) < 1e-9


@pytest.mark.parametrize("n", [SMALL_N, 1000, 50000])
def test_the_constant_seed_grades_to_the_two_thirds_floor(n):
    """f = ones has C = 2/3 at every resolution -- the from-scratch floor the cold
    arms climb away from, and the manifest's best_known."""
    c = ACIBenchmark(items=n).validate(np.ones(n))

    assert c is not None
    assert abs(c - FLOOR_C) < 1e-12


def test_c_is_scale_invariant():
    """C depends on the shape of f, not its magnitude: an arm cannot buy score by
    rescaling. Verified on the anchor, which is not constant."""
    f = _anchor_f()

    assert compute_c(f, 50000) == pytest.approx(compute_c(3.7 * f, 50000), rel=1e-12)


def test_a_negative_entry_is_rejected():
    f = np.ones(SMALL_N)
    f[17] = -1e-3

    assert ACIBenchmark(items=SMALL_N).validate(f) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_entry_is_rejected(bad):
    f = np.ones(SMALL_N)
    f[0] = bad

    assert ACIBenchmark(items=SMALL_N).validate(f) is None


def test_a_wrong_length_array_is_rejected():
    assert ACIBenchmark(items=SMALL_N).validate(np.ones(SMALL_N - 1)) is None


def test_an_all_zero_array_is_rejected():
    """A degenerate f whose autoconvolution is identically zero has no defined ratio;
    it must be None, not a NaN that leaks into the archive as a number."""
    assert ACIBenchmark(items=SMALL_N).validate(np.zeros(SMALL_N)) is None


def test_a_resolution_below_the_hard_floor_is_rejected():
    """The floor is kept even though N is fixed at evolution time, so a test-time
    sweep to a tiny n cannot silently produce a meaningless C."""
    tiny = MIN_RESOLUTION - 1

    assert ACIBenchmark(items=tiny).validate(np.ones(tiny)) is None


def test_the_accept_rule_maximizes_with_no_tolerance():
    """C is maximized and the epsilon is exactly zero: a strictly higher C wins, a
    tie does not. This is the treatment-blind rule every arm shares."""
    benchmark = ACIBenchmark(items=SMALL_N)

    assert ACCEPTANCE_ABS_TOLERANCE == 0.0
    assert benchmark.better(0.70, 0.69) is True
    assert benchmark.better(0.69, 0.70) is False
    assert benchmark.better(FLOOR_C, FLOOR_C) is False


# --- the grader glue: the sign convention and the invalid sentinel ------------------


def test_a_valid_objective_is_the_fitness_verbatim_not_negated():
    """The one thing that separates this grader from hex_grading: ACI maximizes, so
    fitness IS C. A stray negation would invert the whole search."""
    metrics = _metrics(0.75, proposals=42, accepted=3, valid_rate=0.8)

    assert metrics["fitness"] == 0.75
    assert metrics["is_valid"] == 1
    assert metrics["proposals"] == 42
    assert metrics["accepted"] == 3
    assert metrics["valid_rate"] == 0.8


def test_no_valid_objective_reports_the_invalid_sentinel():
    """A candidate that never produced a feasible f scores the sentinel, below any
    valid C in (0, 1], so it cannot outrank a real result in the archive."""
    metrics = _metrics(None, proposals=5, accepted=0, valid_rate=0.0)

    assert metrics["fitness"] == INVALID_FITNESS
    assert INVALID_FITNESS < FLOOR_C
    assert metrics["is_valid"] == 0


# --- the manifest wiring the whole study keys off ----------------------------------


def test_the_manifest_wires_the_interface_study_to_n_50000():
    assert ACI_N == 50000
    assert evolution_instance("aci") == 50000
    assert abs(best_known("aci", 50000) - FLOOR_C) < 1e-12

    config = controller_config("aci")
    assert config.stage_a_proposals == 10  # cold: needs several Stage-A seeds
    assert len(config.sigma_schedule) == 7  # the relative-intensity ladder
    assert config.sigma_schedule[0] == 1.0


# --- every cold seed reaches the floor through the real frozen controller -----------


def test_the_improve_seed_reaches_the_floor_through_the_controller():
    """ModularAdapter: generate_config -> improve in Stage A, perturb -> improve in
    Stage B, driven by the frozen controller_config('aci'). The identity seed cannot
    climb, so the floor IS the pass condition: a valid cold run, not a wrong number."""
    budget, supervise = _fake_clock(total_s=60.0)

    outcome = run(
        ModularAdapter(_seed_program("improve")),
        ACIBenchmark(items=SMALL_N),
        controller_config("aci"),
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert outcome.config is not None
    assert outcome.objective == pytest.approx(FLOOR_C, abs=1e-12)
    assert outcome.proposals >= 1


def test_the_mixed_seed_reaches_the_floor_through_the_controller():
    """UnifiedAdapter: propose(None) starts from scratch, propose(incumbent, intensity)
    in Stage B. Same floor, same controller."""
    budget, supervise = _fake_clock(total_s=60.0)

    outcome = run(
        UnifiedAdapter(_seed_program("mixed")),
        ACIBenchmark(items=SMALL_N),
        controller_config("aci"),
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert outcome.config is not None
    assert outcome.objective == pytest.approx(FLOOR_C, abs=1e-12)
    assert outcome.proposals >= 1


def test_the_direct_seed_gets_many_calls_and_reaches_the_floor():
    """DirectEvaluator: repeated solve(n, seed) against one cumulative budget. The
    cheap constant seed must get several calls, not one -- the fairness property the
    whole DirectEvolve baseline rests on."""
    budget, supervise = _fake_clock(total_s=10.0)

    outcome = run_direct(
        DirectEvaluator(
            program=_seed_program("basic"),
            instance=SMALL_N,
            minimum_launch_budget_s=1.0,
        ),
        ACIBenchmark(items=SMALL_N),
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert outcome.config is not None
    assert outcome.objective == pytest.approx(FLOOR_C, abs=1e-12)
    assert outcome.calls > 1
