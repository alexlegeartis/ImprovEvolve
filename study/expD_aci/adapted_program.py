"""Frozen ImprovEvolve+E adapted program (Exp D, runbook §12).

Transcribed from ImprovEvolve/arxiv_article/appendix_autocorr_improver.py
(evolved champion b8dadcb7, gen 11) with the three published human edits
applied exactly as written in the appendix EDIT START/END block:
(i) sqrt clip at 0 instead of 1e-10, (ii) progressive schedule
max(100k..1.6M, len(input_f)) at 10000 iters / beta 20000 per stage,
(iii) more L-BFGS iterations per stage (subsumed by (ii)).

Two additive instrumentation points, no math changes: an optional `schedule`
override (smoke/tests only — production passes None = the frozen +E schedule)
and per-stage L-BFGS iteration counts captured from the solver state.
JAX stays at its default float32 as in the record run; verification is
float64 numpy in verifier.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import jax.numpy as jnp
import jaxopt
import numpy as np

ADAPTED_RESOLUTIONS = (100000, 200000, 400000, 800000, 1600000)
ADAPTED_ITERS = 10000
ADAPTED_BETA = 20000


def adapted_schedule(n_input: int, iters: int = ADAPTED_ITERS) -> tuple[dict, ...]:
    """The +E progressive schedule for a given input length. `iters` below the
    published 10000 is the experiment driver's equalized CPU budget (identical
    across conditions), recorded in the manifest — the program itself is
    unchanged."""
    return tuple(
        {"res": max(r, n_input), "iters": iters, "beta": ADAPTED_BETA}
        for r in ADAPTED_RESOLUTIONS
    )


class AdaptedImprover:
    def __init__(self, seed: int = 0, schedule: tuple[dict, ...] | None = None):
        self.seed = seed
        self.key = jax.random.PRNGKey(seed)
        self.schedule = schedule
        self.last_stage_iters: list[int] = []

    @staticmethod
    @jax.jit
    def calculate_c_loss(w, beta):
        f = jnp.square(w)
        n = f.shape[0]
        n_fft = 2 ** ((2 * n - 1).bit_length())
        f_fft = jnp.fft.rfft(f, n=n_fft)
        g = jnp.fft.irfft(f_fft * f_fft, n=n_fft)[: 2 * n - 1]
        g = jnp.maximum(g, 0.0)

        l2_sq = jnp.sum(jnp.square(g))
        l1 = jnp.sum(g) + 1e-10

        g_max = jnp.max(g)
        linf_proxy = jax.nn.logsumexp(beta * (g / (g_max + 1e-10))) / beta * g_max

        return -(l2_sq / (l1 * linf_proxy + 1e-10))

    def improve(self, input_f: np.ndarray) -> np.ndarray:
        w = jnp.sqrt(jnp.maximum(jnp.array(input_f), 0))
        stages = self.schedule or adapted_schedule(len(input_f))

        self.last_stage_iters = []
        for st in stages:
            if len(w) != st["res"]:
                w = jax.image.resize(w, (st["res"],), method="linear")

            def obj_fn(weights):
                return self.calculate_c_loss(weights, st["beta"])

            lbfgs = jaxopt.LBFGS(fun=obj_fn, maxiter=st["iters"], tol=1e-12)
            result = lbfgs.run(w)
            w = result.params
            self.last_stage_iters.append(int(result.state.iter_num))

        final_f = np.square(np.array(w))
        return final_f / (np.max(final_f) + 1e-15)

    def perturb(self, input_f: np.ndarray, intensity: float) -> np.ndarray:
        self.key, subkey = jax.random.split(self.key)
        n = len(input_f)
        f = jnp.array(input_f)
        if jax.random.uniform(subkey) > 0.5:
            f = jnp.flip(f)

        noise = jax.random.uniform(subkey, (n,)) * intensity * 0.1
        f = jnp.maximum(f + noise, 0.0)
        return np.array(f)


class BaseImprover(AdaptedImprover):
    """Verbatim automatic champion — ZERO human edits (Exp D condition 5,
    user-requested 2026-07-18: can the record survive without +E at all?).
    Differs from AdaptedImprover exactly where the appendix EDIT block does:
    sqrt clip at 1e-10 and the base 4096/16384/32768 schedule."""

    def improve(self, input_f: np.ndarray) -> np.ndarray:
        w = jnp.sqrt(jnp.maximum(jnp.array(input_f), 1e-10))
        stages = self.schedule or (
            {"res": 4096, "beta": 800, "iters": 1000},
            {"res": 16384, "beta": 5000, "iters": 2000},
            {"res": 32768, "beta": 50000, "iters": 3000},
        )

        self.last_stage_iters = []
        for st in stages:
            if len(w) != st["res"]:
                w = jax.image.resize(w, (st["res"],), method="linear")

            def obj_fn(weights):
                return self.calculate_c_loss(weights, st["beta"])

            lbfgs = jaxopt.LBFGS(fun=obj_fn, maxiter=st["iters"], tol=1e-12)
            result = lbfgs.run(w)
            w = result.params
            self.last_stage_iters.append(int(result.state.iter_num))

        final_f = np.square(np.array(w))
        return final_f / (np.max(final_f) + 1e-15)


def generic_perturb(
    input_f: np.ndarray, intensity: float, rng: np.random.Generator
) -> np.ndarray:
    """Textbook control: additive Gaussian with sigma matched to the evolved
    noise's mean amplitude (intensity * 0.05), clip at 0 — no mirror flip,
    no evolved structure."""
    noise = rng.normal(0.0, intensity * 0.05, size=len(input_f))
    return np.maximum(np.asarray(input_f, dtype=np.float64) + noise, 0.0)
