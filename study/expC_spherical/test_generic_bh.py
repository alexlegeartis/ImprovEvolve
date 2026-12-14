"""Task 08 required tests: validity + deterministic seeding, through the public API."""

import numpy as np

from study.expC_spherical.generic_bh import GenericBH, entrypoint, load_params, tuned

FAST = {
    "step_scale": 0.5,
    "beta_start": 50.0,
    "beta_growth": 4.0,
    "beta_stages": 2,
    "maxiter_per_stage": 30,
}


def solver(n: int = 8, d: int = 3) -> GenericBH:
    return GenericBH(n=n, d=d, seed=0, params=FAST)


def random_config(n: int = 8, d: int = 3, seed: int = 11) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def max_cosine(x: np.ndarray) -> float:
    cosines = x @ x.T
    np.fill_diagonal(cosines, -np.inf)
    return float(cosines.max())


def assert_valid(x: np.ndarray, n: int, d: int) -> None:
    assert x.shape == (n, d)
    assert np.all(np.isfinite(x))
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-9)


def test_warm_proposal_is_valid_config():
    assert_valid(solver().propose(random_config(), 0.36, seed=7), 8, 3)


def test_cold_initialize_is_valid_config():
    assert_valid(solver().propose(None, 0.0, seed=3), 8, 3)


def test_same_seed_is_bit_identical():
    x = random_config()
    first = solver().propose(x, 0.36, seed=1)
    second = solver().propose(x, 0.36, seed=1)
    assert np.array_equal(first, second)


def test_different_seed_perturbs_differently():
    x = random_config()
    assert not np.array_equal(
        solver().propose(x, 0.36, seed=1), solver().propose(x, 0.36, seed=2)
    )


def test_zero_intensity_is_seed_independent():
    x = random_config()
    assert np.array_equal(
        solver().propose(x, 0.0, seed=1), solver().propose(x, 0.0, seed=99)
    )


def test_input_config_is_not_mutated():
    x = random_config()
    before = x.copy()
    solver().propose(x, 1.0, seed=5)
    assert np.array_equal(x, before)


def test_local_optimizer_improves_random_start():
    x = random_config()
    assert max_cosine(solver().propose(x, 0.0, seed=5)) < max_cosine(x)


def test_yaml_defaults_construct():
    frozen = load_params()
    assert set(frozen) == set(FAST)
    assert entrypoint() is GenericBH
    assert GenericBH(n=4, d=3, seed=0).params == frozen


def test_tuned_bakes_overrides_in():
    cls = tuned({**FAST, "beta_stages": 1})
    assert cls(n=4, d=3, seed=0).params["beta_stages"] == 1


def test_classes_survive_cloudpickle():
    # CandidateWorker ships program classes to the spawned worker via cloudpickle;
    # tuned() classes are locally defined and must cross by VALUE, params included.
    import cloudpickle

    rebuilt = cloudpickle.loads(cloudpickle.dumps(tuned(FAST)))
    assert rebuilt(n=4, d=3, seed=0).params == FAST
    assert cloudpickle.loads(cloudpickle.dumps(GenericBH)) is GenericBH
    x = random_config(4, 3)
    assert np.array_equal(
        rebuilt(n=4, d=3, seed=0).propose(x, 0.36, seed=1),
        GenericBH(n=4, d=3, seed=0, params=FAST).propose(x, 0.36, seed=1),
    )
