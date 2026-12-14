"""Multi-Stage Annealed L-BFGS-B with Monotonicity Guard:
Synthesizes second-order quasi-Newton optimization with a dimension-aware
geometric beta schedule and best-so-far tracking. Uses a stabilized 
perturbation scale to protect the Cohn warm-start baseline.
"""

import numpy as np
import time
from scipy.optimize import minimize

class Proposer:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def _compute_mu(self, x):
        dots = x @ x.T
        np.fill_diagonal(dots, -1.0)
        return np.max(dots)

    def propose(self, input_config, intensity: float, seed=None) -> np.ndarray:
        start_time = time.time()
        budget = 8.5  # Seconds
        rng = np.random.default_rng(seed) if seed is not None else self.rng

        if input_config is None:
            x = rng.standard_normal((self.n, self.d))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        else:
            x = np.array(input_config, dtype=np.float64, copy=True)
            if intensity > 0:
                # Manifold-aware noise: reduced scale to protect Cohn baseline (Insight 1, Parent 1)
                noise = rng.standard_normal(x.shape)
                noise -= np.sum(noise * x, axis=1, keepdims=True) * x
                x += 0.005 * intensity * noise
                x /= np.linalg.norm(x, axis=1, keepdims=True)

        # Refined annealing schedule with dimension-aware sharpening (Insight 3, Parent 1)
        # and increased final precision (Insight 1, Parent 2)
        beta_start = 20.0
        beta_end = 10000.0 * (self.d * np.log(self.n + 1.0)) / 10.0 # Normalized scaling
        beta_stages = np.geomspace(beta_start, max(beta_start * 2, beta_end), num=10)

        best_x = x.copy()
        best_mu = self._compute_mu(x)
        current_x = x.copy()

        for beta in beta_stages:
            if time.time() - start_time > budget:
                break

            def objective(flat_p):
                pts = flat_p.reshape((self.n, self.d))
                # Normalize inside objective to keep L-BFGS-B on the manifold
                norms = np.linalg.norm(pts, axis=1, keepdims=True)
                pts_norm = pts / np.where(norms > 1e-15, norms, 1.0)
                
                dots = pts_norm @ pts_norm.T
                mask = np.eye(self.n, dtype=bool)
                
                off_diag_dots = dots[~mask]
                max_dot = np.max(off_diag_dots)
                
                # LogSumExp for gradient continuity
                exp_weights = np.exp(beta * (dots - max_dot))
                exp_weights[mask] = 0.0
                
                sum_exp = np.sum(exp_weights)
                if sum_exp < 1e-18:
                    return max_dot, np.zeros_like(flat_p)
                
                lse = max_dot + (1.0 / beta) * np.log(sum_exp)
                
                # Gradient of LSE w.r.t. pts_norm
                weights = exp_weights / sum_exp
                grad = 2.0 * (weights @ pts_norm)
                
                # Riemannian projection to ensure gradient is tangent to the sphere
                dot_grad_x = np.sum(grad * pts_norm, axis=1, keepdims=True)
                grad -= dot_grad_x * pts_norm
                
                return lse, grad.flatten()

            res = minimize(
                fun=objective,
                x0=current_x.flatten(),
                jac=True,
                method='L-BFGS-B',
                options={'maxiter': 200, 'gtol': 1e-12}
            )
            
            if res.success or res.fun < objective(current_x.flatten())[0]:
                current_x = res.x.reshape((self.n, self.d))
                current_x /= np.linalg.norm(current_x, axis=1, keepdims=True)
                
                # Monotonicity Guard
                current_mu = self._compute_mu(current_x)
                if current_mu < best_mu:
                    best_mu = current_mu
                    best_x = current_x.copy()

        return best_x

def entrypoint():
    return Proposer