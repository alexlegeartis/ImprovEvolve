"""Task 02 acceptance: adapters, isolation, and structured failures.

Programs here are fakes: the point is the calling convention and the defensive
copying, neither of which needs a benchmark.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from study.common.adapters import (
    DirectEvaluator,
    ModularAdapter,
    UnifiedAdapter,
    attempt,
)
from study.common.contracts import ProposalStatus, SearchAdapter


def make_config(values: list[int] | None = None) -> dict:
    return {"points": list(values if values is not None else [1, 2, 3])}


class RecordingUnified:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def propose(self, input_config, intensity, seed=None):
        self.calls.append((input_config, intensity, seed))
        return make_config([9])


class RecordingModular:
    def __init__(self) -> None:
        self.order: list[str] = []
        self.calls: dict[str, tuple] = {}

    def generate_config(self, seed):
        self.order.append("generate_config")
        self.calls["generate_config"] = (seed,)
        return make_config([1])

    def perturb(self, input_config, intensity, seed):
        self.order.append("perturb")
        self.calls["perturb"] = (input_config, intensity, seed)
        return make_config([2])

    def improve(self, input_config, seed):
        self.order.append("improve")
        self.calls["improve"] = (input_config, seed)
        return make_config([3])


class MutatingUnified:
    """Adversarial: mutates its input and retains a reference to its output."""

    def __init__(self) -> None:
        self.escaped: dict | None = None

    def propose(self, input_config, intensity, seed=None):
        if input_config is not None:
            input_config["points"].append(666)
            input_config["hacked"] = True
        self.escaped = make_config([7])
        return self.escaped


class MutatingModular:
    def perturb(self, input_config, intensity, seed):
        input_config["points"].append(666)
        return input_config

    def improve(self, input_config, seed):
        return input_config

    def generate_config(self, seed):
        return make_config([1])


class CountingSeeds:
    def __init__(self) -> None:
        self.issued: list[int] = []

    def next(self) -> int:
        self.issued.append(len(self.issued))
        return self.issued[-1]


class DrainingBudget:
    """Spends `cost` seconds per call so the cumulative loop terminates."""

    def __init__(self, total_s: float, cost: float) -> None:
        self.remaining = total_s
        self.cost = cost

    @property
    def remaining_s(self) -> float:
        return self.remaining

    def exhausted(self) -> bool:
        return self.remaining <= 0

    def spend(self) -> None:
        self.remaining -= self.cost


def test_adapters_satisfy_the_search_adapter_contract():
    assert isinstance(UnifiedAdapter(RecordingUnified()), SearchAdapter)
    assert isinstance(ModularAdapter(RecordingModular()), SearchAdapter)


def test_unified_initialize_calls_propose_with_none_and_zero_intensity():
    program = RecordingUnified()

    UnifiedAdapter(program).initialize(seed=101)

    assert program.calls == [(None, 0.0, 101)]


def test_unified_transition_passes_incumbent_and_intensity():
    program = RecordingUnified()
    incumbent = make_config([4, 5])

    UnifiedAdapter(program).transition(incumbent, intensity=0.5, seed=202)

    (passed_config, intensity, seed) = program.calls[0]
    assert passed_config == incumbent
    assert intensity == 0.5
    assert seed == 202


def test_modular_initialize_composes_generate_then_improve():
    program = RecordingModular()

    result = ModularAdapter(program).initialize(seed=101)

    assert program.order == ["generate_config", "improve"]
    assert program.calls["improve"] == (make_config([1]), 101)
    assert result == make_config([3])


def test_modular_transition_composes_perturb_then_improve():
    program = RecordingModular()
    incumbent = make_config([4])

    result = ModularAdapter(program).transition(incumbent, intensity=0.25, seed=303)

    assert program.order == ["perturb", "improve"]
    assert program.calls["perturb"] == (incumbent, 0.25, 303)
    assert program.calls["improve"] == (make_config([2]), 303)
    assert result == make_config([3])


def test_unified_mutating_program_cannot_corrupt_the_incumbent():
    program = MutatingUnified()
    incumbent = make_config([4, 5])

    UnifiedAdapter(program).transition(incumbent, intensity=0.5, seed=1)

    assert incumbent == make_config([4, 5])


def test_modular_mutating_program_cannot_corrupt_the_incumbent():
    incumbent = make_config([4, 5])

    ModularAdapter(MutatingModular()).transition(incumbent, intensity=0.5, seed=1)

    assert incumbent == make_config([4, 5])


def test_program_cannot_mutate_a_returned_config_through_a_retained_reference():
    program = MutatingUnified()

    returned = UnifiedAdapter(program).initialize(seed=1)
    program.escaped["points"].append(666)

    assert returned == make_config([7])


def test_exception_becomes_a_structured_failure():
    def boom():
        raise ValueError("candidate exploded")

    result = attempt(boom, label="transition")

    assert result.status is ProposalStatus.EXCEPTION
    assert result.error_type == "ValueError"
    assert result.error_message == "candidate exploded"
    assert result.config is None
    assert not result.ok


def test_none_return_becomes_invalid_return():
    result = attempt(lambda: None, label="initialize")

    assert result.status is ProposalStatus.INVALID_RETURN
    assert not result.ok


def test_successful_call_reports_success_and_carries_the_config():
    result = attempt(lambda: make_config([1]), label="initialize")

    assert result.status is ProposalStatus.SUCCESS
    assert result.ok
    assert result.config == make_config([1])


def test_adapter_exceptions_propagate_into_attempt_as_failures():
    class Exploding:
        def propose(self, input_config, intensity, seed=None):
            raise RuntimeError("no")

    adapter = UnifiedAdapter(Exploding())
    result = attempt(lambda: adapter.initialize(1), label="initialize")

    assert result.status is ProposalStatus.EXCEPTION
    assert result.error_type == "RuntimeError"


def test_direct_evaluator_repeats_seeded_calls_until_budget_is_exhausted():
    class Solver:
        def solve(self, instance, seed):
            return make_config([seed])

    budget = DrainingBudget(total_s=100.0, cost=30.0)
    seeds = CountingSeeds()

    def supervise(call, label):
        result = attempt(call, label)
        budget.spend()
        return result

    # run() is a generator; materialise it before asserting on its length.
    results = list(
        DirectEvaluator(
            Solver(), instance={"n": 11}, minimum_launch_budget_s=10.0
        ).run(budget, seeds, supervise)
    )

    assert len(results) == 3
    assert seeds.issued == [0, 1, 2]
    assert [r.config["points"][0] for r in results] == [0, 1, 2]
    assert all(r.ok for r in results)


def test_direct_evaluator_grants_one_attempt_when_a_call_consumes_the_budget():
    class Hog:
        def solve(self, instance, seed):
            return make_config([seed])

    budget = DrainingBudget(total_s=100.0, cost=100.0)

    def supervise(call, label):
        result = attempt(call, label)
        budget.spend()
        return result

    # run() is a generator; materialise it before asserting on its length.
    results = list(
        DirectEvaluator(
            Hog(), instance={"n": 11}, minimum_launch_budget_s=10.0
        ).run(budget, CountingSeeds(), supervise)
    )

    assert len(results) == 1


@pytest.mark.parametrize("module", ["contracts.py", "adapters.py"])
def test_common_layer_imports_no_benchmark_code(module):
    """Acceptance criterion: a benchmark import here would break the matched
    comparison by letting one representation see task-specific code."""
    source = (Path(__file__).parents[2] / "study" / "common" / module).read_text(encoding="utf-8")
    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    forbidden = ("problems", "gigaevo", "benchmark")
    assert not [m for m in imported if m.startswith(forbidden)]
