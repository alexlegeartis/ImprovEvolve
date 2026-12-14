"""Task 04 acceptance: the four properties the comparison actually rests on."""

from __future__ import annotations

from study.common.adapters import ModularAdapter, UnifiedAdapter, attempt
from study.common.budget import WallClockBudget
from study.common.contracts import ProposalResult, ProposalStatus
from study.common.controller import ControllerConfig, RunOutcome, SeedSchedule, run
from study.protocol.settings import controller_config, manifest

CONFIG = ControllerConfig(stage_a_proposals=3, sigma_schedule=(1.0, 0.1, 0.01))


class Squares:
    """Minimize x**2. Anything negative is infeasible."""

    def validate(self, config):
        return None if config["x"] < 0 else config["x"] ** 2

    def better(self, candidate, incumbent):
        return candidate < incumbent


class Noisy:
    """Proposes wildly, so an unguarded controller would wander off the optimum."""

    def __init__(self, values):
        self._values = list(values)

    def propose(self, input_config, intensity, seed=None):
        return {"x": self._values.pop(0)} if self._values else {"x": 99.0}


def bounded(seconds: float, seconds_per_call: float = 1.0):
    """A wall-clock budget on a clock that only advances when a call is made.

    Stage B has no round count any more — it repeats the ladder until the clock is
    spent — so the clock is now the only thing that can end a run. A test handing it a
    large real-time budget would never finish, and one reading the real clock would
    count a different number of proposals on a different machine.
    """
    now = [0.0]
    budget = WallClockBudget(total_s=float(seconds), clock=lambda: now[0])

    def supervise(call, label):
        now[0] += seconds_per_call
        return attempt(call, label)

    return budget, supervise


# At 1s per call: 3 Stage A + 5 sweeps of the 3-rung ladder — what CONFIG ran under rounds=5.
LADDER_5 = 18


def test_the_incumbent_never_worsens():
    """Monotonicity is the whole point of a controller: any representation that
    proposes garbage must lose the proposal, not the incumbent."""
    adapter = UnifiedAdapter(Noisy([5.0, 2.0, 8.0, 100.0, 0.5, 50.0, 7.0]))
    budget, supervise = bounded(LADDER_5)

    outcome = run(adapter, Squares(), CONFIG, budget, SeedSchedule(101), supervise)

    assert outcome.objective == 0.5**2
    assert outcome.config == {"x": 0.5}


def test_an_invalid_candidate_is_rejected_even_when_it_looks_better():
    """A raw objective of -10 beats everything; the validator says infeasible, so
    it must never touch the incumbent. This is how an overlapping packing gets in."""
    adapter = UnifiedAdapter(Noisy([3.0, -10.0, -10.0, -10.0]))
    budget, supervise = bounded(LADDER_5)

    outcome = run(adapter, Squares(), CONFIG, budget, SeedSchedule(101), supervise)

    assert outcome.config == {"x": 3.0}


def test_failed_proposals_leave_the_incumbent_untouched():
    class Exploding:
        def propose(self, input_config, intensity, seed=None):
            if input_config is None:
                return {"x": 4.0}
            raise RuntimeError("candidate exploded")

    budget, supervise = bounded(LADDER_5)
    outcome = run(
        UnifiedAdapter(Exploding()),
        Squares(),
        CONFIG,
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert outcome.config == {"x": 4.0}
    assert outcome.accepted == 1


def test_unified_and_modular_see_the_same_seed_schedule():
    """The nth proposal of a run gets the same seed whichever representation is
    driving it, or seed luck becomes a confound."""

    def seeds_seen(adapter, seen):
        budget, supervise = bounded(LADDER_5)
        run(adapter, Squares(), CONFIG, budget, SeedSchedule(101), supervise)
        return seen

    unified_seeds: list[int] = []
    modular_seeds: list[int] = []

    class RecordingUnified:
        def propose(self, input_config, intensity, seed=None):
            unified_seeds.append(seed)
            return {"x": 1.0}

    class RecordingModular:
        def generate_config(self, seed):
            modular_seeds.append(seed)
            return {"x": 1.0}

        def perturb(self, input_config, intensity, seed):
            modular_seeds.append(seed)
            return input_config

        def improve(self, input_config, seed):
            return input_config

    seeds_seen(UnifiedAdapter(RecordingUnified()), unified_seeds)
    seeds_seen(ModularAdapter(RecordingModular()), modular_seeds)

    assert unified_seeds == modular_seeds


def test_budget_exhaustion_returns_the_best_incumbent_not_a_failure():
    now = [0.0]
    budget = WallClockBudget(total_s=10.0, clock=lambda: now[0])

    def supervise(call, label):
        now[0] += 3.0
        return attempt(call, label)

    outcome = run(
        UnifiedAdapter(Noisy([9.0, 2.0, 6.0, 1.0, 0.1])),
        Squares(),
        CONFIG,
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert isinstance(outcome, RunOutcome)
    assert outcome.proposals == 4, "10s of budget at 3s per proposal buys four"
    assert outcome.objective == 1.0**2, "the best of the four it got to make"


def test_a_run_that_never_finds_a_feasible_config_returns_nothing_rather_than_lying():
    budget, supervise = bounded(LADDER_5)
    outcome = run(
        UnifiedAdapter(Noisy([-1.0] * 20)),
        Squares(),
        CONFIG,
        budget,
        SeedSchedule(1),
        supervise,
    )

    assert outcome.config is None
    assert outcome.objective is None
    assert outcome.accepted == 0
    assert outcome.proposals == CONFIG.stage_a_proposals, (
        "Stage B has nothing to perturb, so it must not burn the clock pretending to"
    )


def test_a_timed_out_proposal_is_not_an_acceptance():
    """A timeout still costs the clock. It has to: a transition that hangs and is
    killed has consumed real wall time, and if the controller did not charge for it a
    candidate could stall forever for free."""
    now = [0.0]
    budget = WallClockBudget(total_s=float(LADDER_5), clock=lambda: now[0])

    def supervise(call, label):
        now[0] += 1.0
        if label == "transition":
            return ProposalResult(status=ProposalStatus.TIMEOUT, label=label)
        return attempt(call, label)

    outcome = run(
        UnifiedAdapter(Noisy([7.0, 3.0, 5.0])),
        Squares(),
        CONFIG,
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert outcome.config == {"x": 3.0}
    assert outcome.accepted == 2
    assert outcome.proposals == LADDER_5


def test_stage_b_sweeps_the_whole_sigma_ladder_once_per_round():
    """The ladder RESTARTS coarse every round — it is not one annealed pass from
    sigma_start down to sigma_end. That is what the pipeline behind the published
    numbers does (problems/hexagon_improver/validate.py:263), and it is the
    difference between kicking a settled incumbent out of its basin 15 times and
    visiting each intensity exactly once."""
    seen: list[float] = []

    class Recording:
        def propose(self, input_config, intensity, seed=None):
            if input_config is not None:
                seen.append(intensity)
            return {"x": 1.0}

    config = ControllerConfig(stage_a_proposals=1, sigma_schedule=(100.0, 1.0, 0.01))
    budget, supervise = bounded(10)  # 1 Stage A + exactly 3 sweeps of the 3-rung ladder

    outcome = run(
        UnifiedAdapter(Recording()),
        Squares(),
        config,
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert seen == [100.0, 1.0, 0.01] * 3
    assert outcome.proposals == 10


def test_a_cheaper_transition_buys_more_rounds():
    """The property the clock-bound controller exists to create, and the reason the
    fixed round count had to go.

    Two candidates identical in every way except what one call costs must NOT get the
    same number of proposals. Under a round count they did: a candidate that found a
    cheaper move banked nothing for it, it just finished early and idled. Efficiency
    was free, so evolution could not price its own moves — and pricing moves against a
    clock is exactly what the modular interface is supposed to let a search do."""

    def proposals_at(seconds_per_call: float) -> int:
        """Same 60s budget both times. Only the cost of one call differs."""
        budget, supervise = bounded(60.0, seconds_per_call=seconds_per_call)
        return run(
            UnifiedAdapter(Noisy([])),
            Squares(),
            CONFIG,
            budget,
            SeedSchedule(101),
            supervise,
        ).proposals

    assert proposals_at(1.0) == 60, "a cheap transition gets 60 calls out of 60s"
    assert proposals_at(6.0) == 10, "a transition 6x dearer gets 6x fewer"


def test_the_controller_settings_are_the_ones_the_frozen_manifest_declares():
    """Three validators per benchmark build this controller. If any of them carried
    its own literals, the arms could silently be searching under different rules.

    The settings are per-benchmark — hex sweeps sigma in raw coordinates, spherical
    sweeps it as a fraction of a unit sphere — but they are per-BENCHMARK and never
    per-arm, which is the property that keeps the comparison a comparison of
    interfaces.
    """
    hexagon = controller_config("hex")
    assert hexagon.stage_a_proposals == 10
    assert hexagon.sigma_schedule[0] == 100.0 and hexagon.sigma_schedule[-1] == 0.001

    spherical = controller_config("spherical")
    assert spherical.stage_a_proposals == 1
    assert spherical.sigma_schedule[0] == 1.0 and spherical.sigma_schedule[-1] == 0.0001


def test_the_manifest_does_not_pin_a_round_count():
    """The clock is the only bound on Stage B. A `rounds` key reappearing in the
    manifest would silently re-cap the modular arms by call count while DirectEvolve
    kept running on the clock — the exact unequal-compute bug this replaced.

    Checked inside every benchmark's section, not just at the top: the controller
    settings are nested per benchmark, so a top-level-only assertion would pass while
    `controller.spherical.rounds` quietly re-capped one of them.
    """
    controller = manifest()["controller"]
    assert "rounds" not in controller
    for benchmark, settings in controller.items():
        if isinstance(settings, dict):
            assert "rounds" not in settings, f"{benchmark} re-pinned a round count"
