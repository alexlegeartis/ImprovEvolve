"""The scoring rule: signed, read off the proposal, and not gameable by silence.

Beating Cohn is the hard part of this benchmark, so most of a run happens below the
baseline — and the published score cannot see down there. These tests pin the three
properties that fix that, and the one that keeps the fix from creating a worse problem
than it solved.

The end-to-end tests grade real programs through the real grader on ONE configuration:
the arithmetic is what is under test, and a candidate whose distance from Cohn is known
in advance is the only way to assert it.
"""

from __future__ import annotations

import os

import cloudpickle
import pytest

from study.benchmarks.spherical_grading import (
    INVALID_FITNESS,
    SPHERICAL_CONFIGS,
    WORST_MU,
    grade,
)
from study.common.adapters import UnifiedAdapter
from study.protocol.catalogue import floored, gain, snapshot, warm_start
from tests.study import scoring_programs
from tests.study.scoring_programs import Echo, Silent, Worse

cloudpickle.register_pickle_by_value(scoring_programs)

# One configuration, and just enough budget for the controller to make a few calls. The
# score is the subject here, not the search — and the suite's per-test timeout is 30s,
# which a full-budget grade would blow on its own.
CONFIG = (12, 343)
SECONDS = 6.0

MU_COHN = warm_start(*CONFIG).mu_cohn


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    """Grading is bound by the run's CPU-only rule. Module-scoped, so it also covers the
    module-scoped grades below — a function-scoped monkeypatch would not be in force
    while their fixtures ran."""
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    yield
    if before is None:
        del os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = before


def _graded(program_class) -> dict:
    return grade(UnifiedAdapter, program_class, configs=(CONFIG,), seconds=SECONDS)


# Graded once each: a sandboxed grade costs real seconds, and every assertion below reads
# the same numbers.
@pytest.fixture(scope="module")
def worse() -> dict:
    return _graded(Worse)


@pytest.fixture(scope="module")
def silent() -> dict:
    return _graded(Silent)


@pytest.fixture(scope="module")
def echo() -> dict:
    return _graded(Echo)


def test_the_signed_score_is_the_published_one_wherever_the_published_one_is_positive():
    """It is a continuous EXTENSION, not a different metric. An arm that beats Cohn must
    score exactly what the campaign's grader would have given it, or the resubmission's
    numbers stop being comparable to the published ones."""
    for mu in (MU_COHN * 0.99, MU_COHN * 0.9, MU_COHN - 1e-9):
        assert gain(mu, MU_COHN) == floored(gain(mu, MU_COHN)) > 0.0


def test_below_the_baseline_the_published_score_is_flat_and_the_signed_one_is_not():
    """The whole reason for the change. Floored, an arm that missed by 1e-9 and an arm
    that was never close report the same 0.0 and evolution has nothing to climb."""
    near, far = MU_COHN + 1e-9, MU_COHN * 1.3

    assert floored(gain(near, MU_COHN)) == floored(gain(far, MU_COHN)) == 0.0
    assert gain(near, MU_COHN) > gain(far, MU_COHN)
    assert gain(far, MU_COHN) < 0.0


def test_validating_nothing_scores_worse_than_validating_the_worst_possible_code():
    """The incentive that would otherwise be created. If silence scored 0 (the baseline)
    while a bad-but-valid code scored negative, the cheapest route to a good score would
    be to propose nothing, and the search would find that long before it found a code."""
    worst_valid = gain(WORST_MU - 1e-9, MU_COHN)

    assert gain(WORST_MU, MU_COHN) <= worst_valid


def test_the_invalid_sentinel_is_below_every_score_a_real_program_can_reach():
    """A sentinel ABOVE the worst attainable score ranks a program that produces nothing
    over one that produces something bad. Under the old floored score any negative
    sentinel was safe; under a signed one this has to be checked against the panel."""
    frozen = {
        (int(e["dimension"]), int(e["count"])): float(e["mu_cohn"])
        for e in snapshot()["configs"]
    }
    worst = (
        100.0
        * sum(gain(WORST_MU, frozen[config]) for config in SPHERICAL_CONFIGS)
        / len(SPHERICAL_CONFIGS)
    )

    assert INVALID_FITNESS < worst


def test_an_arm_that_only_proposes_worse_codes_scores_negative_rather_than_zero(worse):
    """The load-bearing one, and the reason removing the floor was not enough on its own.

    `Worse` proposes valid codes that are worse than Cohn, so the controller — whose
    incumbent is pre-seeded with Cohn and promotes only on strictly better — accepts NONE
    of them and finishes sitting exactly on the warm start. Score the incumbent and this
    program is indistinguishable from one that solved the problem perfectly and then
    stopped. Score the best VALIDATED PROPOSAL and it reads as what it is.
    """
    assert worse["is_valid"] == 1
    assert worse["accepted"] == 0, "nothing it proposed was better than the warm start"
    assert worse["mean_mu"] == pytest.approx(MU_COHN), "the incumbent never moved..."
    assert worse["mean_mu_proposed"] > MU_COHN, "...but what it PROPOSED was worse"

    assert worse["fitness"] < 0.0
    assert worse["gain_floored"] == 0.0, "the published score cannot see any of this"


def test_an_arm_that_proposes_nothing_valid_scores_below_one_that_proposes_badly(
    silent, worse
):
    """Silence must not beat a bad attempt. `Silent` returns zero vectors, which the
    verifier rejects, so it validates nothing anywhere and is scored at the worst code
    that would still have been accepted."""
    assert silent["is_valid"] == 0, "it never produced one feasible configuration"
    assert silent["fitness"] == INVALID_FITNESS
    assert silent["fitness"] < worse["fitness"] < 0.0


def test_a_program_that_validates_nothing_still_reports_what_it_did(silent):
    """A sentinelled candidate is still a candidate that RAN, and the counters are how
    anyone tells its failure modes apart: a program whose every call raised reports
    proposals=0, and one that called three hundred times and returned garbage reports
    three hundred. Collapsing both to a bare sentinel makes them indistinguishable — and
    the seed gate's rejection message reads exactly these keys, so a missing one prints
    as a measured zero and the gate looks like it rejected a program that never ran.
    """
    assert silent["is_valid"] == 0
    assert silent["proposals"] > 0, "it was called; it just never returned a valid code"
    assert silent["valid_rate"] == 0.0
    assert silent["accepted"] == 0
    assert silent["configs_graded"] == 1
    assert silent["configs_dead"] == 1


def test_landing_exactly_on_the_baseline_scores_exactly_zero(echo):
    """The seam between the two regimes. `Echo` hands the warm start straight back, so it
    proposes a code that is valid, is not an improvement, and is not worse either — and
    it must score 0.0 under both metrics, or the signed score is not continuous where it
    meets the published one."""
    assert echo["mean_mu_proposed"] == pytest.approx(MU_COHN)
    assert echo["fitness"] == pytest.approx(0.0, abs=1e-9)
    assert echo["gain_floored"] == pytest.approx(0.0, abs=1e-9)
    assert echo["configs_dead"] == 0
