"""Task 05 acceptance: the spherical splits are held out, and provably so.

Experiment C's entire claim is "it generalizes to cases evolution never saw". That
claim is worth exactly as much as the guarantee that dev and test do not overlap,
so the disjointness tests here are the load-bearing ones — a single leaked case
would make the headline number partly a training score.
"""

from __future__ import annotations

import csv

import pytest

from study.protocol.build_splits import (
    PROTOCOL,
    build_splits,
    load_catalogue,
    nearest_to_quantile,
)

CATALOGUE = load_catalogue()
SPLITS = build_splits(CATALOGUE)
DIMENSIONS = range(8, 17)


def read_split(name: str) -> list[tuple[int, int]]:
    path = PROTOCOL / f"splits/spherical_{name}.csv"
    with path.open() as handle:
        return [
            (int(row["dimension"]), int(row["count"])) for row in csv.DictReader(handle)
        ]


def test_dev_and_test_are_disjoint_and_cover_the_benchmark():
    dev, test, all90 = set(SPLITS["dev14"]), set(SPLITS["test76"]), set(SPLITS["all90"])

    assert not dev & test, (
        "a leaked case would make the held-out score a training score"
    )
    assert dev | test == all90
    assert (len(dev), len(test), len(all90)) == (14, 76, 90)


def test_the_development_set_is_exactly_the_panel_evolution_already_saw():
    """dev14 is not a fresh choice — it is the set evolution was actually run on
    (PANEL). Inventing a different dev set here would quietly move cases evolution
    HAD seen into the held-out side."""
    assert SPLITS["dev14"] == sorted(CATALOGUE.PANEL)


@pytest.mark.parametrize("name", ["control18", "full9"])
def test_the_controlled_subsets_stay_held_out(name):
    assert set(SPLITS[name]) <= set(SPLITS["test76"])
    assert not set(SPLITS[name]) & set(SPLITS["dev14"])


def test_control18_takes_two_cases_from_every_dimension():
    by_dimension: dict[int, int] = {}
    for dimension, _ in SPLITS["control18"]:
        by_dimension[dimension] = by_dimension.get(dimension, 0) + 1

    assert len(SPLITS["control18"]) == 18
    assert by_dimension == {dimension: 2 for dimension in DIMENSIONS}


def test_full9_takes_one_case_from_every_dimension():
    assert len(SPLITS["full9"]) == 9
    assert sorted(dimension for dimension, _ in SPLITS["full9"]) == list(DIMENSIONS)


def test_selection_depends_only_on_the_code_size_not_on_any_result():
    """The quantile rule is a pure function of the held-out N. If this ever grew a
    dependence on an observed gain, the control set would be chosen after seeing
    the answer and would stop being a control."""
    sizes = [10, 20, 30, 40, 50, 60]

    assert nearest_to_quantile(sizes, 1 / 3) == 30
    assert nearest_to_quantile(sizes, 2 / 3) == 40
    assert nearest_to_quantile(sizes, 0.5) == 30


def test_ties_resolve_to_the_smaller_size_so_the_rule_is_deterministic():
    """Two sizes equidistant from the quantile must not depend on sort stability."""
    assert nearest_to_quantile([10, 20, 30, 40], 0.5) == 20


def test_the_files_on_disk_match_the_rule():
    """The CSVs are the artifact the protocol lock hashes; if they drift from the
    generator, the lock certifies something nobody can reproduce."""
    for name, cases in SPLITS.items():
        assert read_split(name) == cases, f"{name}.csv disagrees with build_splits()"


def test_every_split_case_is_a_real_benchmark_configuration():
    for name, cases in SPLITS.items():
        assert set(cases) <= set(CATALOGUE.CONFIGS), name


def test_the_catalogue_snapshot_covers_the_whole_benchmark():
    import json

    snapshot = json.loads((PROTOCOL / "catalogue/cohn_snapshot.json").read_text(encoding="utf-8"))
    covered = {(c["dimension"], c["count"]) for c in snapshot["configs"]}

    assert covered == set(SPLITS["all90"])
    assert all(c["mu_cohn"] < 1.0 for c in snapshot["configs"])
    assert all(len(c["packing_sha256"]) == 64 for c in snapshot["configs"])


def test_the_snapshot_pins_a_baseline_for_every_case_we_will_report_a_gain_on():
    """Every held-out case must have a frozen mu_Cohn, or its 'gain' has no
    reference point."""
    import json

    snapshot = json.loads((PROTOCOL / "catalogue/cohn_snapshot.json").read_text(encoding="utf-8"))
    baselines = {
        (c["dimension"], c["count"]): c["mu_cohn"] for c in snapshot["configs"]
    }

    for case in SPLITS["test76"]:
        assert case in baselines
        _, mu_live = CATALOGUE.load_frozen(*case)
        assert baselines[case] == pytest.approx(mu_live, abs=1e-15)
