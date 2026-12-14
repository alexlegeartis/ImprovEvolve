"""
Approach Synthesis: Combines an anytime L-BFGS-B refinement loop with a geometric 
LogSumExp beta-sharpening schedule and targeted active-set perturbations. 
Optimizes on the Riemannian manifold to maintain unit-norm constraints.
"""

import numpy as np
import time
from scipy.optimize import minimize

class Solver:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def solve(self, points: np.ndarray, seed=None) -> np.ndarray:
        start_time = time.time()
        # Use a safe buffer for the grader's per-config budget
        budget = 25.0
        
        rng = np.random.default_rng(seed if seed is not None else self.rng.integers(0, 2**32))
        
        # Ensure float64 and copy
        x = np.array(points, dtype=np.float64, copy=True)
        n, d = self.n, self.d

        def get_mu(pts):
            dots = pts @ pts.T
            np.fill_diagonal(dots, -2.0)
            return np.max(dots)

        best_x = x.copy()
        best_mu = get_mu(x)

        # Geometric beta schedule for minimax approximation
        beta_steps = np.geomspace(50, 20000, 10)

        # Anytime loop: Insight 1.3/1.4
        while (time.time() - start_time) < budget - 2.0:
            # 1. Targeted Perturbation (Insight 1.1)
            # Use larger noise on active points to escape local basins
            dots = x @ x.T
            np.fill_diagonal(dots, -2.0)
            mu_curr = np.max(dots)
            active_mask = np.any(dots > mu_curr - 1e-6, axis=1)
            active_indices = np.where(active_mask)[0]
            
            if len(active_indices) > 0:
                # Perturb active points (Insight 1.1 substitute)
                x[active_indices] += rng.standard_normal((len(active_indices), d)) * 1e-3
                x /= np.linalg.norm(x, axis=1, keepdims=True)

            # 2. Iterative L-BFGS-B Refinement with Sharpening
            for beta in beta_steps:
                if (time.time() - start_time) > budget - 1.0:
                    break

                def objective(flat_x):
                    pts = flat_x.reshape(n, d)
                    norms = np.linalg.norm(pts, axis=1, keepdims=True)
                    pts_norm = pts / norms
                    
                    dots = pts_norm @ pts_norm.T
                    max_d = np.max(dots - 2.0 * np.eye(n))
                    exps = np.exp(beta * (dots - max_d))
                    np.fill_diagonal(exps, 0.0)
                    
                    sum_exps = np.sum(exps)
                    loss = max_d + (1.0/beta) * np.log(np.maximum(sum_exps, 1e-20))
                    
                    # Gradient with Riemannian projection
                    w = exps / np.maximum(sum_exps, 1e-20)
                    grad_pts_norm = 2.0 * w @ pts_norm
                    proj_grad = np.sum(grad_pts_norm * pts_norm, axis=1, keepdims=True)
                    grad_final = (grad_pts_norm - proj_grad * pts_norm) / norms
                    return loss, grad_final.flatten()

                res = minimize(
                    objective, 
                    x.flatten(), 
                    method='L-BFGS-B', 
                    jac=True, 
                    options={'maxiter': 100, 'ftol': 1e-12}
                )
                
                x = res.x.reshape(n, d)
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                
                curr_mu = get_mu(x)
                if curr_mu < best_mu:
                    best_mu = curr_mu
                    best_x = x.copy()

        return best_x

def entrypoint():
    return Solver