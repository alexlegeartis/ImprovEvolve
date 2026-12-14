"""
Spherical code optimization using a stabilized high-precision LogSumExp continuation 
schedule and geodesic perturbations. This approach utilizes a refined alpha 
schedule (capped at 1e5) to maintain gradient stability and targeted point 
relocation to escape deep local minima.
"""

import numpy as np
from scipy.optimize import minimize
import jax
import jax.numpy as jnp

# Enable float64 for grader-level precision
jax.config.update("jax_enable_x64", True)

class Improver:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.seed = seed

    def generate_config(self, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        x = rng.standard_normal((self.n, self.d))
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def improve(self, points: np.ndarray, seed=None) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        n, d = self.n, self.d
        
        iu = jnp.triu_indices(n, k=1)

        @jax.jit
        def objective_jax(x_flat, alpha):
            pts = x_flat.reshape(n, d)
            # Insight 1.2: Stable projection to ensure manifold constraint
            pts_norm = pts / jnp.sqrt(jnp.sum(pts**2, axis=1, keepdims=True) + 1e-12)
            dots = pts_norm @ pts_norm.T
            relevant_dots = dots[iu]
            
            # Shifted LogSumExp surrogate for numerical stability
            max_dot = jnp.max(relevant_dots)
            return max_dot + jax.nn.logsumexp(alpha * (relevant_dots - max_dot)) / alpha

        grad_jax = jax.jit(jax.grad(objective_jax))

        curr_points = points.flatten()
        # Insight 1.1: Dense schedule capped at 1e5 to avoid L-BFGS-B stall
        alpha_schedule = np.geomspace(50.0, 1e5, 25)
        
        for alpha_val in alpha_schedule:
            res = minimize(
                fun=lambda x: float(objective_jax(x, alpha_val)),
                x0=curr_points,
                jac=lambda x: np.array(grad_jax(x, alpha_val), dtype=np.float64),
                method='L-BFGS-B',
                options={'maxiter': 1000, 'gtol': 1e-14, 'ftol': 1e-14}
            )
            curr_points = res.x

        final = curr_points.reshape(n, d)
        norms = np.linalg.norm(final, axis=1, keepdims=True)
        return final / norms

    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n, d = points.shape
        points = points.copy()
        
        dots = points @ points.T
        np.fill_diagonal(dots, -1.0)
        max_dot = np.max(dots)
        
        # Identify active set for geodesic movement
        active_mask = np.any(dots >= (max_dot - 1e-7), axis=1)
        active_indices = np.where(active_mask)[0]
        
        if len(active_indices) == 0:
            active_indices = rng.choice(n, size=max(2, n // 10), replace=False)

        mu_scale = np.arccos(np.clip(max_dot, -1.0, 1.0))
        
        for idx in active_indices:
            v = rng.standard_normal(d)
            x = points[idx]
            v_tangent = v - np.dot(v, x) * x
            v_norm = np.linalg.norm(v_tangent)
            if v_norm < 1e-15:
                continue
            v_unit = v_tangent / v_norm
            
            if intensity > 0.5:
                angle = intensity * (np.pi / 2.0) * rng.uniform(0.2, 0.8)
            else:
                angle = intensity * mu_scale * rng.uniform(0.1, 0.5)
                
            points[idx] = x * np.cos(angle) + v_unit * np.sin(angle)
            
        # Insight 1.3: Targeted relocation for high-intensity escapes
        if intensity > 0.8:
            worst_idx = np.argmax(np.max(dots, axis=1))
            points[worst_idx] = self.generate_config(seed=seed)[0]
            
        norms = np.linalg.norm(points, axis=1, keepdims=True)
        return points / norms

def entrypoint():
    return Improver