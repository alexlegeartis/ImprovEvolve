"""The ACI strong-run warm seeds grade VALID at a fixed n, not INVALID.

The 10th run (problems/aci_improve_warm) warm-starts the archive with adapted
ImprovEvolve initial programs instead of the cold ones() floor. Each adapted seed
wraps a native improver that chose its own resolution; the adapter must (a) speak the
aci_improve interface the grader calls -- __init__(n, seed), generate_config(seed),
improve(config, seed), perturb(config, intensity, seed) -- and (b) pin every output to
exactly n. If either fails the seed grades INVALID (-1000) and the warm start is worth
nothing, so that is exactly what these tests lock in.

Runs at SMALL_N: the adapter and its length clamp are n-agnostic, and a full N=50000
JAX optimization per seed does not belong in the unit suite (it is covered by the gated
smoke and by the launch's own grading).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from study.benchmarks.aci import compute_c
from study.common.adapters import ModularAdapter

REPO = Path(__file__).resolve().parents[2]
WARM_DIR = REPO / "problems/aci_improve_warm/initial_programs"
WARM_FILES = sorted(WARM_DIR.glob("*.py"))

SMALL_N = 256  # >= MIN_RESOLUTION (100); keeps the JAX seeds' per-call cost negligible.
SEED = 0


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"warm_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.entrypoint()


def _program(path: Path):
    return _load(path)(n=SMALL_N, seed=SEED)  # exactly how the worker instantiates it.


def _assert_valid(f, msg: str):
    arr = np.asarray(f)
    assert arr.shape == (SMALL_N,), f"{msg}: shape {arr.shape} != ({SMALL_N},)"
    assert np.all(np.isfinite(arr)), f"{msg}: non-finite entry"
    assert float(arr.min()) >= 0.0, f"{msg}: negative entry"
    c = compute_c(arr, SMALL_N)
    assert c is not None, f"{msg}: graded INVALID (None)"
    assert 0.0 < c <= 1.0, f"{msg}: C={c} out of (0, 1]"
    return c


def test_there_are_five_warm_seeds():
    assert len(WARM_FILES) == 5, [p.name for p in WARM_FILES]


@pytest.mark.parametrize("path", WARM_FILES, ids=lambda p: p.stem)
def test_entrypoint_and_interface(path: Path):
    cls = _load(path)
    prog = cls(n=SMALL_N, seed=SEED)
    for method in ("generate_config", "improve", "perturb"):
        assert callable(getattr(prog, method)), f"{path.stem}.{method} missing"
    assert prog.n == SMALL_N


@pytest.mark.parametrize("path", WARM_FILES, ids=lambda p: p.stem)
def test_modular_initialize_path_grades_valid(path: Path):
    """generate_config -> improve, the ModularAdapter.initialize path, stays on grid."""
    prog = _program(path)
    cfg = prog.generate_config(SEED)
    _assert_valid(cfg, f"{path.stem}.generate_config")
    imp = prog.improve(cfg, SEED)
    _assert_valid(imp, f"{path.stem}.improve")


@pytest.mark.parametrize("path", WARM_FILES, ids=lambda p: p.stem)
def test_modular_transition_path_grades_valid(path: Path):
    """perturb -> improve, the ModularAdapter.transition path, stays on grid."""
    prog = _program(path)
    cfg = prog.generate_config(SEED)
    for intensity in (0.1, 0.9):  # low = local move, high = structural jump
        pert = prog.perturb(cfg, intensity, SEED)
        _assert_valid(pert, f"{path.stem}.perturb(i={intensity})")
        imp = prog.improve(pert, SEED)
        _assert_valid(imp, f"{path.stem}.improve(perturbed i={intensity})")


@pytest.mark.parametrize("path", WARM_FILES, ids=lambda p: p.stem)
def test_coerces_hostile_inputs_to_valid_grid(path: Path):
    """The prompt requires improve/perturb to accept valid OR invalid inputs. The
    adapter's clamp must turn a wrong-length / negative / non-finite / all-zero array
    into a length-n non-negative finite one rather than propagating the defect."""
    prog = _program(path)
    hostile = [
        np.full(SMALL_N // 3, -5.0),  # wrong length AND negative
        np.zeros(SMALL_N),  # degenerate all-zeros
        np.array([np.nan, np.inf, -np.inf] + [1.0] * (SMALL_N - 3)),  # non-finite
    ]
    for i, bad in enumerate(hostile):
        _assert_valid(prog.improve(bad, SEED), f"{path.stem}.improve(hostile[{i}])")
        _assert_valid(
            prog.perturb(bad, 0.5, SEED), f"{path.stem}.perturb(hostile[{i}])"
        )


def test_grading_matches_aci_improve_wiring():
    """The warm package must delegate to the SAME grader/adapter as the cold improve
    arm -- only initial_programs differs, never the scoring."""
    import problems.aci_improve.validate as cold
    import problems.aci_improve_warm.validate as warm

    assert warm.ModularAdapter is ModularAdapter
    assert warm.grade_controller is cold.grade_controller
