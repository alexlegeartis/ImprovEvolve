import numpy as np
from scipy.optimize import minimize
import time

class Solver:
    """
    Precision Optimization: Refines the L-BFGS-B LogSumExp approach with a 
    continuous exponential annealing schedule, geodesic perturbations, 
    and high-precision convergence settings to maximize improvement on 
    strong warm-starts.
    """
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def solve(self, points: np.ndarray, seed=None) -> np.ndarray:
        start_time = time.time()
        budget = 25.0 
        
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        n, d = self.n, self.d
        
        # Ensure float64 and copy
        x = np.array(points, dtype=np.float64, copy=True)
        
        # Minimal perturbation to break symmetry without losing the warm-start basin
        # Insight 2.1: High noise is harmful to Cohn warm-starts
        x += rng.standard_normal((n, d)) * 1e-9
        x /= np.linalg.norm(x, axis=1, keepdims=True)

        best_x = x.copy()
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        gram = x @ x.T
        min_mu = np.max(gram[mask])
        
        # Parameters for annealing schedule (Insight 1.1)
        beta_start = 50.0
        beta_end = 1e6
        
        stage = 0
        while (time.time() - start_time) < (budget * 0.95):
            elapsed = time.time() - start_time
            ratio = min(elapsed / (budget * 0.9), 1.0)
            # Continuous exponential sharpening
            beta = beta_start * (beta_end / beta_start) ** ratio
            
            def objective_and_grad(flat_x):
                curr_x = flat_x.reshape(n, d)
                norms = np.sqrt(np.sum(curr_x**2, axis=1, keepdims=True))
                curr_x_normed = curr_x / norms
                
                g = curr_x_normed @ curr_x_normed.T
                u_vals = g[mask]
                max_v = np.max(u_vals)
                
                # LogSumExp for minimax stability
                weights_raw = np.exp(np.clip(beta * (u_vals - max_v), -500, 0))
                sum_w = np.sum(weights_raw)
                weights_norm = weights_raw / sum_w
                
                W = np.zeros((n, n))
                W[mask] = weights_norm
                W = W + W.T
                
                val = max_v + np.log(sum_w) / beta
                
                # Gradient of LSE w.r.t points
                grad_x = 2.0 * (W @ curr_x_normed)
                # Manifold projection
                proj_grad = (grad_x - curr_x_normed * np.sum(curr_x_normed * grad_x, axis=1, keepdims=True)) / norms
                
                return val, proj_grad.flatten()

            # Deeper search per stage (Insight 1.4)
            res = minimize(
                objective_and_grad,
                x.flatten(),
                method='L-BFGS-B',
                jac=True,
                options={'maxiter': 150, 'ftol': 1e-15}
            )
            
            x = res.x.reshape(n, d)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            
            current_mu = np.max(np.triu(x @ x.T, k=1))
            if current_mu < min_mu:
                min_mu = current_mu
                best_x = x.copy()
            
            # Geodesic escape if we are stuck or have budget left (Insight 1.3)
            if res.success or stage % 5 == 0:
                # Tangent space perturbation
                tan = rng.standard_normal((n, d))
                tan -= x * np.sum(x * tan, axis=1, keepdims=True)
                tan /= np.linalg.norm(tan, axis=1, keepdims=True)
                dist = 1e-7  # Small step
                x = x * np.cos(dist) + tan * np.sin(dist)
            
            stage += 1
            if stage > 200: break

        return best_x

def entrypoint():
    return Solver