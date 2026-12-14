"""Generic-BH hexagon baseline: classical basin hopping, no LLM, no evolved code.

Hex analogue of study/expC_spherical/generic_bh.py. The sweep/protocol
scripts supply the outer BH loop (restarts, sigma ladder, monotone accept), so
this class provides only the standard moves, behind the same interface the
evolved improve champions expose (generate_config / improve / perturb,
constructed as cls(hex_num=n, seed=)):

  generate_config  uniform random centers in a disk + uniform angles
  perturb          Gaussian jitter on centers and angles; the frozen ladder's
                   sigma in [0.001, 1000] maps through the saturating
                   sigma/(1+sigma) so huge sigmas mean "full shake", not blowup
  improve          L-BFGS-B on logsumexp-softened outer side length plus a
                   quadratic all-pairs SAT penetration penalty (JAX autodiff
                   gradients), sharpened over a fixed beta/weight continuation
                   ladder, then the smallest uniform center dilation that
                   clears every residual overlap

No constant is derived from evolved programs; PARAMS below are the tunables.
"""

from __future__ import annotations

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import bisect, minimize
import yaml

jax.config.update("jax_enable_x64", True)

PARAMS_FILE = Path(__file__).resolve().parent / "generic_bh_hex.yaml"


def load_params() -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))


_VERTEX_ANGLES = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
_OUTER_DIRS = np.stack(
    [
        np.cos(np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6),
        np.sin(np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6),
    ],
    axis=-1,
)
_NORMAL_ANGLES = np.pi / 6 + np.array([0.0, np.pi / 3, 2 * np.pi / 3])


def _vertices(centers: np.ndarray, angles: np.ndarray) -> np.ndarray:
    phi = angles[:, None] + _VERTEX_ANGLES[None, :]
    return centers[:, None, :] + np.stack([np.cos(phi), np.sin(phi)], axis=-1)


def _pair_depths(centers: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """SAT penetration depth for every hexagon pair (0 = separated/touching)."""
    n = len(centers)
    verts = _vertices(centers, angles)
    phi = angles[:, None] + _NORMAL_ANGLES[None, :]
    normals = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    ii, jj = np.triu_indices(n, k=1)
    axes = np.concatenate([normals[ii], normals[jj]], axis=1)
    proj_i = np.einsum("pvc,pac->pav", verts[ii], axes)
    proj_j = np.einsum("pvc,pac->pav", verts[jj], axes)
    overlap = np.minimum(proj_i.max(-1), proj_j.max(-1)) - np.maximum(
        proj_i.min(-1), proj_j.min(-1)
    )
    return np.where((overlap <= 0.0).any(axis=1), 0.0, overlap.min(axis=1))


@functools.cache
def _make_value_and_grad(n: int):
    vertex_angles = jnp.asarray(_VERTEX_ANGLES)
    outer_dirs = jnp.asarray(_OUTER_DIRS)
    normal_angles = jnp.asarray(_NORMAL_ANGLES)
    ii, jj = np.triu_indices(n, k=1)

    def energy(x, beta, weight):
        centers = x[: 2 * n].reshape(n, 2)
        angles = x[2 * n :]
        phi = angles[:, None] + vertex_angles[None, :]
        verts = centers[:, None, :] + jnp.stack([jnp.cos(phi), jnp.sin(phi)], -1)
        proj = verts.reshape(-1, 2) @ outer_dirs.T
        side = jax.scipy.special.logsumexp(beta * jnp.abs(proj)) / beta
        nphi = angles[:, None] + normal_angles[None, :]
        normals = jnp.stack([jnp.cos(nphi), jnp.sin(nphi)], -1)
        axes = jnp.concatenate([normals[ii], normals[jj]], axis=1)
        proj_i = jnp.einsum("pvc,pac->pav", verts[ii], axes)
        proj_j = jnp.einsum("pvc,pac->pav", verts[jj], axes)
        hi = jnp.minimum(
            jax.scipy.special.logsumexp(beta * proj_i, axis=-1),
            jax.scipy.special.logsumexp(beta * proj_j, axis=-1),
        )
        lo = jnp.maximum(
            -jax.scipy.special.logsumexp(-beta * proj_i, axis=-1),
            -jax.scipy.special.logsumexp(-beta * proj_j, axis=-1),
        )
        depth = ((hi - lo) / beta).min(axis=1)
        penalty = jnp.sum(jax.nn.relu(depth) ** 2)
        return 2.0 * side / jnp.sqrt(3.0) + weight * penalty

    return jax.jit(jax.value_and_grad(energy))


class GenericBHHex:
    def __init__(self, hex_num: int = 11, seed: int = 0, params: dict | None = None):
        self.n = int(hex_num)
        self.params = dict(load_params() if params is None else params)
        self._value_and_grad = None

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        radius = 1.1 * np.sqrt(self.n)
        r = radius * np.sqrt(rng.uniform(size=self.n))
        theta = rng.uniform(0.0, 2.0 * np.pi, size=self.n)
        centers = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)
        return centers, rng.uniform(0.0, 2.0 * np.pi, size=self.n)

    def perturb(
        self,
        input_config: tuple[np.ndarray, np.ndarray],
        intensity: float,
        seed=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = (np.array(a, dtype=float) for a in input_config)
        rng = np.random.default_rng(seed)
        step = float(self.params["step_scale"]) * intensity / (1.0 + intensity)
        centers = centers + step * rng.standard_normal(centers.shape)
        angles = angles + step * float(self.params["angle_step_ratio"]) * (
            rng.standard_normal(angles.shape)
        )
        return centers, angles

    def improve(
        self, input_config: tuple[np.ndarray, np.ndarray], seed=None
    ) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = (np.array(a, dtype=float) for a in input_config)
        if self._value_and_grad is None:
            self._value_and_grad = _make_value_and_grad(self.n)
        vg = self._value_and_grad

        def fun(x, beta, weight):
            value, grad = vg(x, beta, weight)
            return float(value), np.asarray(grad, dtype=np.float64)

        x = np.concatenate([centers.ravel(), angles])
        beta = float(self.params["beta_start"])
        weight = float(self.params["penalty_start"])
        for _ in range(int(self.params["stages"])):
            x = minimize(
                fun,
                x,
                args=(beta, weight),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.params["maxiter_per_stage"])},
            ).x
            beta *= float(self.params["beta_growth"])
            weight *= float(self.params["penalty_growth"])
        centers = x[: 2 * self.n].reshape(self.n, 2)
        angles = np.mod(x[2 * self.n :], 2.0 * np.pi)
        return self._separate(centers, angles)

    def _separate(
        self, centers: np.ndarray, angles: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        margin = float(self.params["separation_margin"])

        def worst(scale: float) -> float:
            return float(_pair_depths(scale * centers, angles).max(initial=0.0))

        if worst(1.0) <= 0.0:
            return centers, angles
        hi = 1.05
        while worst(hi) > 0.0 and hi < 4.0:
            hi *= 1.05
        scale = bisect(lambda s: worst(s) - margin / 2, 1.0, hi, xtol=1e-9)
        while worst(scale) > 0.0:
            scale += margin
        return scale * centers, angles


def tuned(params: dict) -> type:
    """A GenericBHHex subclass with the given tunables baked in, for the
    calibration grid: graders construct program_class(hex_num=, seed=) with no
    room for extra kwargs."""

    class TunedGenericBHHex(GenericBHHex):
        def __init__(self, hex_num: int = 11, seed: int = 0):
            super().__init__(hex_num, seed=seed, params=params)

    return TunedGenericBHHex


def entrypoint():
    return GenericBHHex
