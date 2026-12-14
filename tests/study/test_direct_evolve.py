"""Task 07 acceptance: DirectEvolve gets the whole budget, and the same accept rule.

The reviewer objection this file exists to kill is "your baseline was crippled to a
single artificial attempt". So the load-bearing tests are the ones asserting that a
fast direct program gets *many* calls out of the budget, that the best of them is
the one kept, and that it is held to exactly the acceptance rule the evolved
representations are held to — no laxer, no stricter.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from study.common.adapters import DirectEvaluator, attempt
from study.common.budget import WallClockBudget
from study.common.controller import DirectOutcome, SeedSchedule, run_direct
from study.common.events import EventLogger, Provenance, read_events

PROVENANCE = Provenance(
    git_commit="test", protocol_lock_sha256="test", code_sha256="test"
)


class Squares:
    """Minimize x**2. Anything negative is infeasible."""

    def validate(self, config):
        return None if config["x"] < 0 else config["x"] ** 2

    def better(self, candidate, incumbent):
        return candidate < incumbent


class FakeClock:
    """A budget whose time only moves when a solve call is charged for."""

    def __init__(self, total_s: float) -> None:
        self.now = 0.0
        self.budget = WallClockBudget(total_s=total_s, clock=lambda: self.now)

    def charging(self, cost_s: float):
        """A supervise() that bills `cost_s` of wall clock per call."""

        def supervise(call, label):
            self.now += cost_s
            return attempt(call, label)

        return supervise


def evaluator_for(program, minimum_launch_budget_s=1.0):
    return DirectEvaluator(
        program=program, instance=None, minimum_launch_budget_s=minimum_launch_budget_s
    )


class SlowSolver:
    """One call eats the entire budget."""

    def __init__(self, value):
        self.value = value
        self.calls = 0

    def solve(self, instance, seed):
        self.calls += 1
        return {"x": self.value}


class FastSolver:
    """Cheap calls, so the budget buys many of them. Returns a scripted sequence."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def solve(self, instance, seed):
        self.calls += 1
        return {"x": self.values.pop(0) if self.values else 99.0}


def test_a_slow_one_call_solver_spends_the_budget_on_its_single_attempt():
    """A direct program entitled to one attempt still gets it — and the result is
    kept. The cumulative loop must not punish an expensive-but-good solver."""
    program = SlowSolver(3.0)
    clock = FakeClock(total_s=10.0)

    outcome = run_direct(
        evaluator_for(program),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=10.0),
    )

    assert program.calls == 1
    assert outcome.calls == 1
    assert outcome.config == {"x": 3.0}
    assert outcome.best_call_index == 0
    assert outcome.valid_rate == 1.0


def test_a_fast_solver_gets_many_calls_out_of_the_same_budget():
    """THE fairness test. The same 10s that bought the slow solver one attempt must
    buy a cheap solver several — otherwise DirectEvolve is being crippled to a
    single artificial attempt and the baseline comparison is worthless."""
    program = FastSolver([5.0, 4.0, 2.0, 8.0])
    clock = FakeClock(total_s=10.0)

    outcome = run_direct(
        evaluator_for(program),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert outcome.calls > 1, "a cheap direct program must not be limited to one call"
    assert program.calls == outcome.calls
    assert outcome.config == {"x": 2.0}, "the best call, not the last one"
    assert outcome.best_call_index == 2


def test_the_budget_is_not_exceeded_no_matter_how_cheap_the_calls_are():
    """The other half of fairness: DirectEvolve may use all of the budget and not a
    second more. A leak here would hand the baseline free wall clock."""
    clock = FakeClock(total_s=10.0)

    run_direct(
        evaluator_for(FastSolver([1.0] * 100), minimum_launch_budget_s=1.0),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert clock.now <= 10.0
    assert clock.budget.exhausted()


def test_invalid_calls_yield_nothing_rather_than_a_fabricated_best():
    """Every call infeasible must produce an empty outcome. Returning a config here
    — any config — would put an invalid packing into the results table."""
    clock = FakeClock(total_s=10.0)

    outcome = run_direct(
        evaluator_for(FastSolver([-1.0] * 10)),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert isinstance(outcome, DirectOutcome)
    assert outcome.calls > 0, "it did make calls"
    assert outcome.config is None
    assert outcome.objective is None
    assert outcome.accepted == 0
    assert outcome.best_call_index is None
    assert outcome.valid_rate == 0.0


def test_a_crashing_call_is_a_call_that_happened_not_a_call_that_never_was():
    """An exception must be charged for and counted, not silently retried for free."""

    class Exploding:
        def solve(self, instance, seed):
            raise RuntimeError("solver exploded")

    clock = FakeClock(total_s=10.0)

    outcome = run_direct(
        evaluator_for(Exploding()),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert outcome.calls > 0
    assert outcome.config is None
    assert outcome.valid_rate == 0.0


def test_mixed_valid_and_invalid_calls_keep_the_best_valid_one():
    """An invalid call must never displace a valid incumbent, and the valid-call
    rate must report the mix honestly."""
    clock = FakeClock(total_s=10.0)

    outcome = run_direct(
        evaluator_for(FastSolver([4.0, -1.0, 1.0, -1.0, 7.0])),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert outcome.calls == 5
    assert outcome.config == {"x": 1.0}
    assert outcome.best_call_index == 2
    assert outcome.valid_rate == 3 / 5


def test_direct_is_held_to_the_same_acceptance_rule_as_the_evolved_methods():
    """A negative x scores -inf on any naive comparison and would win every time.
    It loses here for exactly the reason it loses in `run`: the benchmark's own
    validator rejects it. There is no second acceptance rule to get wrong."""
    clock = FakeClock(total_s=10.0)

    outcome = run_direct(
        evaluator_for(FastSolver([2.0, -10.0, -10.0])),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert outcome.config == {"x": 2.0}, "the infeasible 'better' config was rejected"


def test_each_call_is_logged_once_with_its_duration_and_status():
    """The paper's per-call numbers are read off this log, so every call must leave
    exactly one terminal event carrying the time it took and how it ended."""
    clock = FakeClock(total_s=6.0)  # 2s per call, 1s minimum launch -> exactly 3 calls

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        with EventLogger(path, PROVENANCE) as logger:
            outcome = run_direct(
                evaluator_for(FastSolver([4.0, -1.0, 1.0])),
                Squares(),
                clock.budget,
                SeedSchedule(101),
                clock.charging(cost_s=2.0),
                logger,
            )

        events = list(read_events(path))

    assert len(events) == outcome.calls, "one terminal event per call, no more, no less"
    assert all(event["event_type"] == "proposal" for event in events)
    assert all("elapsed_s" in event for event in events)
    assert [event["status"] for event in events] == ["success"] * outcome.calls
    assert [event["accepted"] for event in events] == [True, False, True]
    assert [event["index"] for event in events] == list(range(outcome.calls))


def test_seeds_are_distinct_across_calls_so_retries_are_not_reruns():
    """A direct solver re-called with the same seed would just recompute the same
    answer, turning the cumulative budget into a single attempt with extra steps."""
    seen: list[int] = []

    class Recording:
        def solve(self, instance, seed):
            seen.append(seed)
            return {"x": 1.0}

    clock = FakeClock(total_s=10.0)
    run_direct(
        evaluator_for(Recording()),
        Squares(),
        clock.budget,
        SeedSchedule(101),
        clock.charging(cost_s=2.0),
    )

    assert len(seen) == len(set(seen)), "every call must get a fresh seed"
