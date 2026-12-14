"""Task 05 acceptance: the HEX verifier is independent AND agrees with reality.

Independence is only useful if it is also correct, so the verifier is pinned two
ways: against the paper's own champion artifact, and differentially against the
existing optimizer-side validator over random configs. Disagreement on either is
a finding, not a flake.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from study.benchmarks.hex import (
    ACCEPTANCE_ABS_TOLERANCE,
    DEFAULT_ITEMS,
    HexBenchmark,
    enclosing_side,
    penetration_depth,
    verify,
    vertices_of,
)
from study.prompts.representations import prompt

REPO = Path(__file__).parents[2]
CHAMPION = REPO / "hexagon_data/best_config_11.json"


def load_existing_validator():
    """The optimizer-side overlap check, imported by path — it is not a package."""
    spec = importlib.util.spec_from_file_location(
        "hex_helper", REPO / "problems/hexagon_improver/helper.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_of(centers, angles) -> tuple:
    """The config format the prompts declare and the shipped validator unpacks.

    This helper used to build a dict, and every test here passed — while every real
    program, including the five that produced the published numbers, graded INVALID,
    because the verifier could not read what they returned. A test double that obeys
    the verifier instead of the contract proves nothing.
    """
    return (centers, angles)


def test_the_papers_champion_survives_an_independent_verifier():
    raw = json.loads(CHAMPION.read_text(encoding="utf-8"))

    report = verify(config_of(raw["centers"], raw["angles"]))

    assert report.feasible
    assert report.max_penetration < 0, "the champion's tightest pair must be separated"
    assert report.outer_side == pytest.approx(raw["enclosing_side"], abs=1e-12)


def test_coincident_hexagons_are_infeasible():
    centers = np.zeros((DEFAULT_ITEMS, 2))
    angles = np.zeros(DEFAULT_ITEMS)

    report = verify(config_of(centers, angles))

    assert not report.feasible
    assert report.max_penetration > 1.0


def test_a_polygon_hidden_inside_another_is_caught():
    """Containment is exactly what an edge-crossing test misses: a shape wholly
    inside another crosses none of its edges. SAT reports the full depth."""
    inner = vertices_of([0.0, 0.0], 0.0) * 0.25
    outer = vertices_of([0.0, 0.0], 0.0)

    assert penetration_depth(inner, outer) > 0


def test_widely_separated_hexagons_are_feasible():
    centers = np.array([[4.0 * i, 0.0] for i in range(DEFAULT_ITEMS)])
    angles = np.zeros(DEFAULT_ITEMS)

    report = verify(config_of(centers, angles))

    assert report.feasible
    assert report.max_penetration < 0


def test_one_unit_hexagon_at_the_origin_needs_an_outer_side_of_one():
    """Closed form: a pointy-top unit hexagon's furthest projection onto a
    flat-top edge normal is sqrt(3)/2, and side = 2 * extent / sqrt(3)."""
    assert enclosing_side(vertices_of([0.0, 0.0], 0.0)) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(12))
def test_it_agrees_with_the_existing_validator_on_random_configs(seed):
    existing = load_existing_validator()
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-2.5, 2.5, size=(DEFAULT_ITEMS, 2))
    angles = rng.uniform(0.0, 2 * np.pi, size=DEFAULT_ITEMS)

    theirs = existing.check_hexagon_overlap_many(centers, angles)
    ours = verify(config_of(centers, angles))

    assert ours.feasible is not theirs
    if not theirs:
        assert ours.outer_side == pytest.approx(
            existing.compute_outer_hex_side_length(centers, angles), abs=1e-12
        )


def test_acceptance_needs_a_real_improvement_not_float_noise():
    benchmark = HexBenchmark()

    assert benchmark.better(3.9, 3.92)
    assert not benchmark.better(3.92 - ACCEPTANCE_ABS_TOLERANCE / 2, 3.92)
    assert not benchmark.better(3.93, 3.92)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(config_of(np.zeros((3, 2)), np.zeros(3)), id="short"),
        pytest.param(
            config_of(np.full((DEFAULT_ITEMS, 2), np.nan), np.zeros(DEFAULT_ITEMS)),
            id="nan",
        ),
        pytest.param(([[0, 0]],), id="angles_missing"),
        pytest.param(
            {
                "centers": np.zeros((DEFAULT_ITEMS, 2)),
                "angles": np.zeros(DEFAULT_ITEMS),
            },
            id="dict_is_not_the_declared_contract",
        ),
    ],
)
def test_a_malformed_config_is_infeasible_rather_than_an_exception(config):
    report = verify(config)

    assert not report.feasible
    assert report.reason
    assert HexBenchmark().validate(config) is None


def test_the_verifier_reads_what_the_prompt_tells_programs_to_return():
    """The bug this pins: the prompts declare `tuple[np.ndarray, np.ndarray]` and the
    shipped validator unpacks exactly that, but this verifier read config["centers"].
    Every program that obeyed its prompt — the five that produced the published
    numbers included — graded INVALID, uniformly, in every arm. A verifier and a
    prompt that disagree about the return type do not fail loudly; they fail as a
    flat zero valid rate that looks like the model simply cannot do the task."""
    centers = np.array([[4.0 * i, 0.0] for i in range(DEFAULT_ITEMS)])
    angles = np.zeros(DEFAULT_ITEMS)

    for representation in ("improve", "mixed", "basic"):
        assert "tuple[np.ndarray, np.ndarray]" in prompt("hex", representation)

    assert verify((centers, angles)).feasible


@pytest.mark.parametrize("items", [12, 14, 17])
def test_the_verifier_follows_the_transfer_sizes(items):
    """Experiment A transfers the evolved program to n = 12..17; a verifier
    pinned to 11 would reject every transfer config as the wrong shape."""
    raw = json.loads(
        (REPO / f"hexagon_data/best_config_{items}.json").read_text(encoding="utf-8")
    )

    report = verify(config_of(raw["centers"], raw["angles"]), items=items)

    assert report.feasible
    assert report.outer_side == pytest.approx(raw["enclosing_side"], abs=1e-12)
    assert HexBenchmark(items=items).validate(config_of(raw["centers"], raw["angles"]))
