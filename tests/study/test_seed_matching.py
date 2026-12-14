"""Matched starts: three pools that begin at the same fitness.

Feasibility alone does not make three pools comparable. If the direct arm's seeds start
at a gain of 0.10 and the modular arm's at 0.28, the arms differ in where they begin as
well as in how they search, and nothing downstream can separate those two explanations.
So the seeds are chosen to sit at one shared target — the median gate fitness of every
arm's feasible candidates POOLED — and these tests are about that choice.

Matching reads the gate's `fitness` and nothing else, so it is blind to the benchmark and
to the sign convention: the rule is "closest to the pooled median", which needs a distance
and not a direction. The candidates below are fabricated with known fitness, which is the
only way to assert the arithmetic without an LLM and without grading.
"""

from __future__ import annotations

import json
from statistics import median

import pytest

from study.seeds import arms as arms_module
from study.seeds import generate
from study.seeds.arms import ARMS
from study.seeds.generate import candidates_dir, select

BENCHMARK = "spherical"

# Deliberately lopsided: `basic` is the arm that authors worse first drafts, which is
# exactly the case the matching exists for. Higher is better here, as it is for the
# spherical gain — the matching never needs to know that.
CANDIDATE_FITNESS = {
    "basic": [0.02, 0.05, 0.09, 0.11, 0.14, 0.18],
    "improve": [0.21, 0.24, 0.27, 0.30, 0.33, 0.36],
    "mixed": [0.22, 0.25, 0.28, 0.31, 0.34, 0.37],
}


def candidate(index: int, fitness: float) -> dict:
    return {
        "source": f"# program {index} at fitness={fitness}\n",
        "sampling_seed": 1_000 + index,
        "program_sha256": f"hash{index}",
        "lines": 1,
        "gate": {
            "seconds": 20,
            "fitness": fitness,
            "proposals": 40,
            "valid_rate": 1.0,
        },
    }


@pytest.fixture
def pools(tmp_path, monkeypatch):
    """A repo with three arms' candidates cached and nothing selected yet.

    Only REPO is redirected: the cache directory and the provenance path are derived
    from it, so patching them separately would let the test pass while the real paths
    pointed somewhere else.
    """
    monkeypatch.setattr(arms_module, "REPO", tmp_path)
    monkeypatch.setattr(generate, "REPO", tmp_path)
    cache = candidates_dir(BENCHMARK)
    cache.mkdir(parents=True)

    for name, scores in CANDIDATE_FITNESS.items():
        ARMS[BENCHMARK][name].initial_programs.mkdir(parents=True)
        (cache / f"{name}.json").write_text(
            json.dumps(
                {
                    "arm": name,
                    "prompt_sha256": f"prompt-{name}",
                    "candidates": [
                        candidate(i, fitness) for i, fitness in enumerate(scores)
                    ],
                    "rejected": [],
                }
            )
        , encoding="utf-8", newline="\n")
    return tmp_path


def selected(provenance: dict, arm: str) -> list[float]:
    return sorted(
        record["gate"]["fitness"]
        for record in provenance["programs"]
        if record["arm"] == arm and record["selected"]
    )


def test_the_target_is_the_pooled_median_not_any_one_arms_median(pools):
    """One target, shared. If each arm matched its OWN median the pools would keep
    exactly the differences the matching is supposed to remove."""
    provenance = select(BENCHMARK)

    everything = [f for scores in CANDIDATE_FITNESS.values() for f in scores]
    assert provenance["matching"]["target_fitness"] == median(everything)


def test_every_arm_keeps_the_candidates_closest_to_that_target(pools):
    provenance = select(BENCHMARK)
    target = provenance["matching"]["target_fitness"]

    for name, scores in CANDIDATE_FITNESS.items():
        expected = sorted(sorted(scores, key=lambda f: abs(f - target))[:5])
        assert selected(provenance, name) == expected


def test_matching_pulls_the_arms_starting_fitness_together(pools):
    """The point of the whole exercise: the spread across arms after matching is
    smaller than the spread across their raw pools would have been."""
    provenance = select(BENCHMARK)

    unmatched = [sum(s) / len(s) for s in CANDIDATE_FITNESS.values()]
    unmatched_spread = max(unmatched) - min(unmatched)

    assert provenance["matching"]["spread_fitness"] < unmatched_spread


def test_an_arm_that_cannot_reach_the_target_reports_its_gap(pools):
    """`basic` authors worse programs, so even its closest five sit below the target.
    Matching must not pretend otherwise — the residual gap is a reported number."""
    provenance = select(BENCHMARK)

    gaps = {
        name: provenance["matching"]["per_arm"][name]["gap_to_target"]
        for name in CANDIDATE_FITNESS
    }
    assert gaps["basic"] < 0.0  # a worse pool, and it says so
    assert abs(gaps["improve"]) < abs(gaps["basic"])
    assert abs(gaps["mixed"]) < abs(gaps["basic"])


def test_the_candidates_the_matching_passed_over_are_kept(pools):
    """The matching deliberately equalizes away 'who writes the better first draft'.
    Every feasible candidate stays in provenance so that result is still recoverable."""
    provenance = select(BENCHMARK)

    for name, scores in CANDIDATE_FITNESS.items():
        recorded = [r for r in provenance["programs"] if r["arm"] == name]
        assert len(recorded) == len(scores)
        assert sum(r["selected"] for r in recorded) == 5
        unselected = [r for r in recorded if not r["selected"]]
        assert all(r["program"] is None for r in unselected)


def test_selecting_twice_does_not_leave_a_stale_seed_behind(pools):
    """Seeds are written by index. A pool that shrank between runs would otherwise keep
    a seed6.py from a previous selection and start the arm from six programs."""
    stale = ARMS[BENCHMARK]["basic"].initial_programs / "seed9.py"
    stale.write_text("# left over from an earlier pool\n", encoding="utf-8", newline="\n")

    select(BENCHMARK)

    assert not stale.exists()
    assert len(ARMS[BENCHMARK]["basic"].seeds()) == 5
