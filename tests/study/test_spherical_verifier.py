"""Task 05 acceptance: the spherical verifier enforces the feasibility contract.

mu is a one-line formula, so these tests spend their effort where an improver can
actually gain something dishonestly: the shape and unit-norm constraints. The
headline test is `test_shrinking_the_rows_buys_a_better_mu_and_must_be_rejected`
— that is the cheat the norm check exists to stop, and it is the one that would
silently produce a paper-sized "improvement".
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from study.benchmarks.spherical import (
    NORM_ABS_TOLERANCE,
    SphericalBenchmark,
    mu_of,
    verify,
)

REPO = Path(__file__).parents[2]
PROBLEM = REPO / "problems/spherical_codes_improver_general"


def load_problem_module(name: str):
    """Import one of the paper's modules by path — the problem is not a package,
    and validate.py does a bare `import cohn_catalogue`, so its own directory has
    to be on sys.path while it executes."""
    sys.path.insert(0, str(PROBLEM))
    try:
        spec = importlib.util.spec_from_file_location(name, PROBLEM / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(PROBLEM))


CATALOGUE = load_problem_module("cohn_catalogue")
GRADER = load_problem_module("validate")
CASES = [(9, 521), (11, 613), (16, 296)]


@pytest.mark.parametrize(("dimension", "count"), CASES)
def test_a_frozen_cohn_config_verifies_and_reproduces_its_own_mu(dimension, count):
    points, mu_cohn = CATALOGUE.load_frozen(dimension, count)

    report = verify(points, dimension, count)

    assert report.feasible, report.reason
    assert report.mu == pytest.approx(mu_cohn, abs=1e-15)
    assert report.max_norm_error <= NORM_ABS_TOLERANCE


def test_shrinking_the_rows_buys_a_better_mu_and_must_be_rejected():
    """Every inner product scales with the row norms, so deflating the rows lowers
    mu without packing anything. The objective alone cannot see this; only the
    unit-norm constraint can, which is why it is checked before mu is trusted."""
    points, _ = CATALOGUE.load_frozen(9, 521)
    deflated = points * 0.99

    assert mu_of(deflated) < mu_of(points), "the cheat does look like an improvement"
    assert not verify(deflated, 9, 521).feasible
    assert SphericalBenchmark(dimension=9, count=521).validate(deflated) is None


def test_the_norm_check_is_tight_enough_to_catch_a_subtle_deflation():
    points, _ = CATALOGUE.load_frozen(16, 296)

    barely = points * (1.0 - 1e-9)

    assert not verify(barely, 16, 296).feasible


def test_float64_renormalization_lands_inside_the_tolerance():
    """The constraint must not be so tight that an honest improver fails it."""
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(64, 9))
    honest = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    assert verify(honest, dimension=9, count=64).feasible


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        pytest.param(np.zeros((5, 9)), "zero rows", id="zero_rows"),
        pytest.param(np.full((521, 9), np.nan), "nan", id="nan"),
        pytest.param(np.eye(9), "wrong shape", id="wrong_shape"),
        pytest.param("not an array", "unreadable", id="garbage"),
        pytest.param(None, "unreadable", id="none"),
    ],
)
def test_a_malformed_config_is_infeasible_rather_than_an_exception(config, reason):
    report = verify(config, dimension=9, count=521)

    assert not report.feasible
    assert report.reason
    assert SphericalBenchmark(dimension=9, count=521).validate(config) is None


def test_a_transposed_array_is_caught_rather_than_scored():
    """(d, N) instead of (N, d) is the shape mistake an improver actually makes,
    and for a square-ish case it would otherwise produce a plausible mu."""
    points, _ = CATALOGUE.load_frozen(9, 521)

    assert not verify(points.T, dimension=9, count=521).feasible


def test_acceptance_matches_the_graders_non_strict_rule():
    """The paper's grader accepts `mu <= current_mu`, ties included — a lateral
    move on the plateau. If this ever tightens to a strict `<`, the controller
    stops reproducing the protocol the published numbers came from."""
    benchmark = SphericalBenchmark(dimension=9, count=521)

    assert benchmark.better(-0.05, -0.04)
    assert benchmark.better(-0.04, -0.04), "an equal-mu candidate is accepted"
    assert not benchmark.better(-0.03, -0.04)


@pytest.mark.parametrize("seed", range(8))
def test_it_agrees_with_the_existing_grader_on_perturbed_configs(seed):
    """Differential: the grader's own _check must reach the same verdict, and the
    same mu, on configs that are sometimes valid and sometimes not."""
    points, _ = CATALOGUE.load_frozen(9, 521)
    rng = np.random.default_rng(seed)
    candidate = points + rng.normal(scale=0.01, size=points.shape)
    if seed % 2 == 0:  # half the cases are renormalized, half are left off-sphere
        candidate /= np.linalg.norm(candidate, axis=1, keepdims=True)

    theirs_ok, theirs_mu = GRADER._check(candidate, 521, 9, NORM_ABS_TOLERANCE)
    ours = verify(candidate, dimension=9, count=521)

    assert ours.feasible == theirs_ok
    if theirs_ok:
        assert ours.mu == pytest.approx(theirs_mu, abs=1e-15)
