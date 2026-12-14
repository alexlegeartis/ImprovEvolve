"""Seed admission: a seed is only a seed if it can actually pack.

The first generated pool passed the static contract in all fifteen files and was
worthless anyway. Every program spaced hexagon centers at the flat-topped grid's
COLUMN pitch (1.5) instead of the touching distance (sqrt(3) = 1.7320...), so all
eleven hexagons interpenetrated by exactly sqrt(3) - 1.5 = 0.2321 and all three arms
would have started from a population that produces nothing valid.

The two programs below are that mistake and its fix, and the point of these tests is
that `violations()` cannot tell them apart while the gate can: the method names are
identical, only the geometry differs. The gate is therefore not a stricter contract
check — it is the only check that reads the packing.

Exercised on the hex arms because these two programs are hexagon packers and the near-
miss between them is the whole fixture. The gate itself reads nothing benchmark-specific
— it asks the arm's own grader whether anything came out valid.
"""

from __future__ import annotations

import pytest

from study.common.errors import ProtocolError
from study.seeds.arms import ARMS, violations
from study.seeds.generate import feasibility

# Above the direct arm's 10s minimum launch budget, or DirectEvolve launches nothing
# and every basic seed is rejected for a reason that has nothing to do with the seed.
# The real gate runs at the manifest's 20s.
GATE_S = 15.0

# The sleep stands in for solving. DirectEvolve restarts solve() for as long as the
# budget allows, so a solver that returned instantly would launch tens of thousands of
# restarts in the launch window and leave the verifier a minute of work — an artifact
# of a stub, not of the gate. Every real seed spends longer than this per call.
PACKS = """
import time

import numpy as np


class Packer:
    def __init__(self, hex_num, seed):
        self.hex_num = hex_num

    def solve(self, instance, seed):
        time.sleep(0.2)
        centers = np.array([[2.2 * i, 0.0] for i in range(instance)], dtype=float)
        return centers, np.zeros(instance)


def entrypoint():
    return Packer
"""

# The bug the first pool shipped: 1.5 is the column pitch of the flat-topped hexagonal
# lattice, not the distance at which two unit hexagons touch.
OVERLAPS = """
import time

import numpy as np


class Packer:
    def __init__(self, hex_num, seed):
        self.hex_num = hex_num

    def solve(self, instance, seed):
        time.sleep(0.2)
        pitch = 1.5
        centers = np.array(
            [[pitch * (i % 4), pitch * (i // 4)] for i in range(instance)], dtype=float
        )
        return centers, np.zeros(instance)


def entrypoint():
    return Packer
"""

UNIMPORTABLE = """
raise RuntimeError("this module cannot be imported")


def entrypoint():
    return None
"""

PROPOSES = """
import numpy as np


class Proposer:
    def __init__(self, hex_num, seed):
        self.hex_num = hex_num

    def propose(self, input_config, intensity, seed=None):
        centers = np.array([[2.2 * i, 0.0] for i in range(self.hex_num)], dtype=float)
        return centers, np.zeros(self.hex_num)


def entrypoint():
    return Proposer
"""


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def test_a_program_that_packs_is_admitted():
    metrics, why = feasibility(PACKS, ARMS["hex"]["basic"], GATE_S)

    assert why == ""
    assert metrics["is_valid"] == 1
    assert -metrics["fitness"] > 0.0  # an enclosing hexagon of finite side


def test_a_program_that_overlaps_every_hexagon_is_rejected():
    metrics, why = feasibility(OVERLAPS, ARMS["hex"]["basic"], GATE_S)

    assert "produced nothing valid" in why
    assert metrics["is_valid"] == 0
    assert metrics["valid_rate"] == 0.0
    assert metrics["proposals"] > 0  # it ran; it just never packed anything


def test_the_static_contract_cannot_tell_the_two_apart():
    """Which is why the gate exists. Both define solve(); only one packs."""
    assert violations(PACKS, ARMS["hex"]["basic"]) == []
    assert violations(OVERLAPS, ARMS["hex"]["basic"]) == []


def test_a_program_that_cannot_be_imported_is_rejected_rather_than_crashing():
    metrics, why = feasibility(UNIMPORTABLE, ARMS["hex"]["basic"], GATE_S)

    assert metrics is None
    assert why.startswith("could not be graded: RuntimeError")


def test_the_gate_drives_each_arm_through_its_own_adapter():
    """The mixed arm's grader calls propose(); a program with no solve() must still
    be gradeable, or the gate would only ever admit direct programs."""
    metrics, why = feasibility(PROPOSES, ARMS["hex"]["mixed"], GATE_S)

    assert why == ""
    assert metrics["is_valid"] == 1


def test_a_gate_too_short_for_the_direct_arm_is_a_protocol_error():
    """The failure this test was written from: below direct_minimum_launch_seconds the
    basic arm launches no solve() at all, so a perfectly good direct seed is rejected
    with proposals=0 — which reads exactly like a model that cannot write one."""
    with pytest.raises(ProtocolError, match="minimum launch budget"):
        feasibility(PACKS, ARMS["hex"]["basic"], 6.0)


def test_the_gate_refuses_to_run_with_a_gpu_visible(monkeypatch):
    """Seed authoring grades candidates, so it is bound by the run's CPU-only rule."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with pytest.raises(ProtocolError):
        feasibility(PACKS, ARMS["hex"]["basic"], GATE_S)
