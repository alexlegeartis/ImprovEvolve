"""
Guided Innovation: Preserves Parent 2's active-set Riemannian framework but 
replaces the smooth Riesz proxy with a sharper LogSumExp surrogate. 
Incorporates a true geodesic (exponential map) update and a more granular 
backtracking line search to improve minimax convergence.
"""

import numpy as np

class Proposer:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def _get_mu(self, x):
        dots = x @ x.T
        np.fill_diagonal(dots, -2.0)
        return np.max(dots)

    def propose(self, input_config, intensity: float, seed=None) -> np.ndarray:
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = self.rng

        if input_config is None:
            x = rng.standard_normal((self.n, self.d), dtype=np.float64)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        else:
            x = np.array(input_config, dtype=np.float64, copy=True)
            if intensity > 0:
                # Tangent-space noise for exploration
                noise = rng.standard_normal(x.shape)
                noise -= np.sum(noise * x, axis=1, keepdims=True) * x
                x += noise * (intensity * 0.02)
                x /= np.linalg.norm(x, axis=1, keepdims=True)

        # LogSumExp temperature schedule (Insight 2.1)
        # Sharper beta for lower intensity to refine the minimax objective
        beta = 50.0 / (intensity + 0.1)
        iters = 400
        
        for i in range(iters):
            dots = x @ x.T
            dots_masked = dots.copy()
            np.fill_diagonal(dots_masked, -2.0)
            
            max_dot = np.max(dots_masked)
            # Active set: pairs within a small margin (Insight 2.2)
            active_mask = dots_masked > (max_dot - 1e-4)
            
            # LogSumExp weights for the active set
            exp_dots = np.exp(beta * (dots_masked - max_dot)) * active_mask
            sum_exp = np.sum(exp_dots)
            weights = exp_dots / (sum_exp + 1e-16)
            
            # Euclidean gradient for mu proxy
            grad_e = (weights + weights.T) @ x
            
            # Riemannian Projection to Tangent Space
            proj = np.sum(grad_e * x, axis=1, keepdims=True) * x
            grad_t = grad_e - proj
            grad_norm = np.linalg.norm(grad_t)
            
            if grad_norm < 1e-12:
                break
                
            # Backtracking Line Search with Geodesic Steps (Insight 1.2, 2.3)
            best_mu = max_dot
            step = 0.1 / (1.0 + i * 0.01)
            found_improvement = False
            
            for _ in range(8):  # Finer granularity than parent 2
                # Geodesic update: x_new = x*cos(s) + (v/|v|)*sin(s)
                # where v is the descent direction -grad_t
                v = -grad_t
                v_norm = np.linalg.norm(v)
                s = step * v_norm
                
                candidate = x * np.cos(s) + (v / v_norm) * np.sin(s)
                # Re-normalize for numerical stability
                candidate /= np.linalg.norm(candidate, axis=1, keepdims=True)
                
                cand_mu = self._get_mu(candidate)
                if cand_mu < best_mu:
                    x = candidate
                    found_improvement = True
                    break
                step *= 0.5
            
            if not found_improvement:
                # If no improvement in steepest descent, try increasing beta
                beta *= 1.1
                if i > iters // 2: break

        return x.astype(np.float64)

def entrypoint():
    return Proposer