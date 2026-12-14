"""Getting the candidate ready is the harness's cost, not the candidate's.

Spawning an interpreter and importing what the program imports happens before the
program computes anything, and it is dominated by how many other candidates are
starting at the same moment: measured on this box, one worker is ready in 2.2s, and
forty-two starting together take 33-40s each. The candidate's own work does not move —
the same call costs 0.75s alone and 0.75s under that load.

Bill that startup to the search budget and the score stops being a property of the
program. Under a 20s gate, a candidate that passes cleanly on an idle box is sentinelled
on a busy one, having never been called; under the 45s run budget the same program gets
~57 search calls alone and ~9 under load. It also lands hardest on programs that import
heavy libraries, so if one arm's interface makes the model reach for JAX more often, the
harness penalises the ARM — a confound sitting directly on the treatment.

So the clock starts when the candidate is ready to be called, and everything it does
after that — including compiling its own gradients on its first call — is still its own.
"""

from __future__ import annotations

import os

import cloudpickle
import pytest

from study.benchmarks.spherical_grading import grade
from study.common.adapters import UnifiedAdapter
from tests.study import scoring_programs
from tests.study.scoring_programs import BUILD_SECONDS, Echo, SlowToBuild

cloudpickle.register_pickle_by_value(scoring_programs)

CONFIG = (12, 343)

# Deliberately SHORTER than the program's construction. If startup were billed to it,
# this candidate would be dead before its first call and there would be no search at all
# to compare — which is exactly the failure this pins.
SECONDS = 6.0


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    yield
    if before is None:
        del os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = before


@pytest.fixture(scope="module")
def slow() -> dict:
    return grade(UnifiedAdapter, SlowToBuild, configs=(CONFIG,), seconds=SECONDS)


@pytest.fixture(scope="module")
def fast() -> dict:
    return grade(UnifiedAdapter, Echo, configs=(CONFIG,), seconds=SECONDS)


def test_a_worker_that_cannot_even_be_spawned_fails_the_candidate_not_the_grade(
    monkeypatch,
):
    """The box refusing to fork is a bad candidate slot, not a broken run.

    Starting the worker eagerly moved the spawn OUT of the supervised call that used to
    catch everything it raised, and a spawn is exactly what fails when 112 of them go up
    at once against a memory cap: Popen raises OSError, not a candidate exception. If
    that escapes, one unlucky fork takes down the whole grade — and it would do it under
    load, which is when it is hardest to read. It has to score the candidate invalid and
    let the run continue, as it did when startup was lazy.
    """

    def refuse(*args, **kwargs):
        raise OSError(11, "Resource temporarily unavailable")

    monkeypatch.setattr("study.common.sandbox.subprocess.Popen", refuse)

    metrics = grade(UnifiedAdapter, Echo, configs=(CONFIG,), seconds=SECONDS)

    assert metrics["is_valid"] == 0
    assert metrics["configs_dead"] == 1
    assert metrics["proposals"] > 0, (
        "the failure must be attributed to attempts, not hidden"
    )


def test_a_candidate_is_not_charged_for_being_constructed(slow):
    """It takes longer to build than the whole budget, and it still gets to search."""
    assert BUILD_SECONDS > SECONDS, (
        "the fixture only bites if building outlasts the run"
    )

    assert slow["is_valid"] == 1, "it was sentinelled for the harness's startup cost"
    assert slow["proposals"] > 0, "the budget was gone before it was ever called"
    assert slow["configs_dead"] == 0


def test_construction_cost_does_not_shrink_the_search(slow, fast):
    """The real damage is quantitative, and it is what makes the score load-dependent: a
    program that is slow to CONSTRUCT and identical once running must get the same search
    as one that is instant to construct. Both propose the warm start unchanged, so any
    gap in the call count is the harness charging one of them for its own startup."""
    assert slow["proposals"] == pytest.approx(fast["proposals"], rel=0.35), (
        f"slow-to-build got {slow['proposals']} calls against {fast['proposals']} for an "
        "otherwise identical program — construction is being billed to search"
    )
