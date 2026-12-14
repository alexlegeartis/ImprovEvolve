"""Generic-BH spherical baseline (runbook Task 08): classical basin-hopping, no LLM.

The frozen controller IS the basin-hopping loop — its sigma ladder supplies the
perturbation intensities and its Incumbent the monotone accept — so this class only
supplies the two moves BH needs: a Gaussian tangent-space geodesic perturbation
scaled by intensity, and a local optimizer (L-BFGS-B on the standard LogSumExp
softening of the max pairwise cosine, sharpened over a fixed continuation ladder).
It implements the UnifiedProgram contract (`propose`), so UnifiedAdapter drives it
through the identical `run()` every arm runs under.

Every tunable lives in generic_bh.yaml. Calibration selects them on the 14
development configurations only (calibrate_generic_bh.py) and the winners are
frozen into the YAML before any held-out grading. No code or constants derive from
evolved programs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import yaml

PARAMS_FILE = Path(__file__).resolve().parent / "generic_bh.yaml"


def load_params() -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))


class GenericBH:
    def __init__(self, n: int, d: int, seed: int = 0, params: dict | None = None):
        self.n = n
        self.d = d
        self.params = dict(load_params() if params is None else params)

    def propose(
        self, input_config: np.ndarray | None, intensity: float, seed: int
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if input_config is None:
            x = _normalize(rng.standard_normal((self.n, self.d)))
        else:
            x = _normalize(np.array(input_config, dtype=np.float64, copy=True))
            if intensity > 0.0:
                x = self._perturb(x, intensity, rng)
        return self._local_optimize(x)

    def _perturb(
        self, x: np.ndarray, intensity: float, rng: np.random.Generator
    ) -> np.ndarray:
        # Geodesic random walk: every point moves by the same angle
        # step_scale * intensity along an independent Gaussian tangent direction.
        theta = float(self.params["step_scale"]) * intensity
        gauss = rng.standard_normal(x.shape)
        tangent = gauss - (gauss * x).sum(axis=1, keepdims=True) * x
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        direction = np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
        return _normalize(np.cos(theta) * x + np.sin(theta) * direction)

    def _local_optimize(self, x: np.ndarray) -> np.ndarray:
        beta = float(self.params["beta_start"])
        for _ in range(int(self.params["beta_stages"])):
            result = minimize(
                self._objective,
                x.ravel(),
                args=(beta,),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.params["maxiter_per_stage"])},
            )
            x = _normalize(result.x.reshape(self.n, self.d))
            beta *= float(self.params["beta_growth"])
        return x

    def _objective(self, flat: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
        x = flat.reshape(self.n, self.d)
        norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-18)
        unit = x / norms
        cosines = unit @ unit.T
        np.fill_diagonal(cosines, -np.inf)
        top = cosines.max()
        weights = np.exp(beta * (cosines - top))
        np.fill_diagonal(weights, 0.0)
        total = weights.sum()
        value = top + np.log(total) / beta
        softmax = weights / total
        grad_unit = 2.0 * (softmax @ unit)
        radial = (grad_unit * unit).sum(axis=1, keepdims=True)
        return value, ((grad_unit - radial * unit) / norms).ravel()


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-18)


def tuned(params: dict) -> type:
    """A GenericBH subclass with the given tunables baked in, for the calibration
    grid: CandidateWorker constructs program_class(n=, d=, seed=) with no room for
    extra kwargs, and a locally defined class crosses to the worker by value."""

    class TunedGenericBH(GenericBH):
        def __init__(self, n: int, d: int, seed: int = 0):
            super().__init__(n, d, seed=seed, params=params)

    return TunedGenericBH


def entrypoint():
    return GenericBH
