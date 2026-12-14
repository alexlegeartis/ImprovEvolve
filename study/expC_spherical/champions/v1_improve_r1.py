"""
Spherical Codes Optimizer

This module implements an `Improver` class to minimize the maximum pairwise inner product 
of points on a unit sphere. It synthesizes an adaptive L-BFGS-B continuation 
schedule with Riesz-energy relaxation and targeted geodesic perturbations.

- `improve`: Uses an adaptive continuation schedule that increases the sharpness 
  parameter 's' (LogSumExp) gradually from s=10 to s=1e8 for high-precision polishing.
- `perturb`: Employs global QR rotations, targeted geodesic kicks on a selective 
  active set, and stabilized exponential repulsion to escape local minima.
"""

import functools
import numpy as np
import scipy.optimize
import scipy.linalg
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

@jax.jit
def normalize(Y):
    norms = jnp.linalg.norm(Y, axis=1, keepdims=True)
    return Y / jnp.where(norms < 1e-12, 1.0, norms)

@jax.jit
def max_inner_product(Y):
    X = normalize(Y)
    dot = jnp.dot(X, X.T)
    mask = jnp.eye(X.shape[0], dtype=bool)
    dot = jnp.where(mask, -jnp.inf, dot)
    return jnp.max(dot)

@jax.jit
def surrogate_loss(Y, s):
    X = normalize(Y)
    dot = jnp.dot(X, X.T)
    mask = jnp.eye(X.shape[0], dtype=bool)
    dot = jnp.where(mask, -jnp.inf, dot)
    return jax.nn.logsumexp(dot * s) / s

@jax.jit
def riesz_loss(Y, s_riesz):
    X = normalize(Y)
    dot = jnp.dot(X, X.T)
    dist_sq = jnp.maximum(1e-12, 2.0 * (1.0 - dot))
    mask = jnp.eye(X.shape[0], dtype=bool)
    energy = jnp.sum(jnp.where(mask, 0.0, jnp.power(dist_sq, -s_riesz/2.0)))
    return energy

@functools.partial(jax.jit, static_argnums=(1, 2))
def loss_and_grad(Y_flat, n, d, s):
    Y = Y_flat.reshape((n, d))
    loss, grad = jax.value_and_grad(surrogate_loss)(Y, s)
    return loss, grad.ravel()

@functools.partial(jax.jit, static_argnums=(1, 2))
def riesz_loss_and_grad(Y_flat, n, d, s_riesz):
    Y = Y_flat.reshape((n, d))
    loss, grad = jax.value_and_grad(riesz_loss)(Y, s_riesz)
    return loss, grad.ravel()

class Improver:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        
        dummy_Y = self.rng.randn(n, d)
        dummy_Y = self._enforce_unit_norm(dummy_Y)
        loss_and_grad(dummy_Y.ravel(), n, d, 10.0)
        riesz_loss_and_grad(dummy_Y.ravel(), n, d, 2.0)

    def _enforce_unit_norm(self, Y: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(Y, axis=1, keepdims=True)
        Y = Y / np.where(norms < 1e-15, 1.0, norms)
        zero_mask = (norms < 1e-15).flatten()
        if np.any(zero_mask):
            for i in np.where(zero_mask)[0]:
                vec = self.rng.randn(self.d)
                Y[i] = vec / np.linalg.norm(vec)
        return Y

    def generate_config(self, seed=None) -> np.ndarray:
        rng = np.random.RandomState(seed if seed is not None else self.rng.randint(2**32))
        Y = rng.randn(self.n, self.d)
        return self._enforce_unit_norm(Y)

    def improve(self, points: np.ndarray, seed=None) -> np.ndarray:
        Y = np.array(points, dtype=np.float64)
        Y = self._enforce_unit_norm(Y)
        best_Y = Y.copy()
        best_mu = float(max_inner_product(Y))
        
        # Adaptive continuation schedule (Insight 1.1)
        s = 10.0
        while s <= 1e8:
            def obj(y_flat, s_val=s):
                l, g = loss_and_grad(y_flat, self.n, self.d, float(s_val))
                return float(l), np.array(g, dtype=np.float64)
                
            res = scipy.optimize.minimize(
                obj, Y.ravel(), method='L-BFGS-B', jac=True,
                options={'maxiter': 2000, 'ftol': 1e-15, 'gtol': 1e-12}
            )
            Y = self._enforce_unit_norm(res.x.reshape((self.n, self.d)))
            mu = float(max_inner_product(Y))
            if mu < best_mu:
                best_mu = mu
                best_Y = Y.copy()
            
            if s >= 1e8: break
            s = min(1e8, s * 2.0)

        return self._enforce_unit_norm(best_Y)

    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        rng = np.random.RandomState(seed if seed is not None else self.rng.randint(2**32))
        Y = np.array(points, dtype=np.float64)
        n, d = self.n, self.d
        
        # 1. Global Rotation
        if intensity > 0.2:
            Q, _ = scipy.linalg.qr(rng.randn(d, d))
            Y = Y @ Q
            
        # 2. Targeted Geodesic Kicks (Insight 1.4)
        dot = Y @ Y.T
        np.fill_diagonal(dot, -np.inf)
        mu = np.max(dot)
        
        # Reduced num_worst to preserve global structure (Insight 1.4)
        num_worst = max(1, int(n * 0.15 * intensity))
        worst_indices = np.argsort(np.max(dot, axis=1))[-num_worst:]
        
        for idx in worst_indices:
            neighbor_idx = np.argmax(dot[idx])
            direction = Y[idx] - Y[neighbor_idx]
            direction -= np.dot(direction, Y[idx]) * Y[idx]
            d_norm = np.linalg.norm(direction)
            if d_norm > 1e-9:
                direction /= d_norm
                angle = intensity * rng.uniform(0.05, 0.2)
                Y[idx] = Y[idx] * np.cos(angle) + direction * np.sin(angle)
            else:
                kick = rng.randn(d)
                kick -= np.dot(kick, Y[idx]) * Y[idx]
                Y[idx] = self._enforce_unit_norm(Y[idx] + 0.1 * intensity * kick)

        # 3. Exponential Active-Set Repulsion (Insight 1.2)
        repulsion = np.zeros_like(Y)
        threshold = mu - 0.01 * intensity - 1e-6
        for i in range(n):
            active_mask = dot[i] > threshold
            if np.any(active_mask):
                # Sharper temperature scaling for high-intensity escapes
                weights = np.exp(20.0 * (dot[i, active_mask] - mu) / (0.01 + intensity**2))
                repulsion[i] = -np.sum(Y[active_mask] * weights[:, None], axis=0)
        
        Y = Y + repulsion * (0.05 * intensity)
        Y = self._enforce_unit_norm(Y)
        
        # 4. Riesz Energy Relaxation (Insight 1.5)
        s_riesz = 4.0 + 20.0 * (1.0 - intensity)
        def obj_riesz(y_flat):
            l, g = riesz_loss_and_grad(y_flat, n, d, float(s_riesz))
            return float(l), np.array(g, dtype=np.float64)
            
        res = scipy.optimize.minimize(
            obj_riesz, Y.ravel(), method='L-BFGS-B', jac=True,
            options={'maxiter': int(40 + 120 * intensity)}
        )
        
        return self._enforce_unit_norm(res.x.reshape((n, d)))

def entrypoint():
    return Improver