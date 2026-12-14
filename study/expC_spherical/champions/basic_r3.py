import numpy as np
import time
from scipy.optimize import minimize

class Solver:
    """
    Optimizes spherical codes using L-BFGS-B on a continuously sharpened 
    sparsified LogSumExp surrogate. Employs directional repulsion on the 
    active set to escape local minima while preserving warm-start quality.
    """
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def solve(self, points: np.ndarray, seed=None) -> np.ndarray:
        start_time = time.time()
        total_budget = 27.5
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        
        n, d = self.n, self.d
        x_best = np.array(points, dtype=np.float64, copy=True)
        current_x = x_best.copy()
        
        def objective(flat_x, beta):
            x = flat_x.reshape((n, d))
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            x_unit = x / (norms + 1e-18)
            
            S = x_unit @ x_unit.T
            mask = ~np.eye(n, dtype=bool)
            S_off = S[mask]
            
            s_max = np.max(S_off)
            # Dynamic thresholding based on sharpness (Insight 1.2)
            k_beta = 10.0 if beta < 1000 else 20.0
            relevant_mask = S_off > (s_max - k_beta / beta)
            S_rel = S_off[relevant_mask]
            
            exp_s = np.exp(beta * (S_rel - s_max))
            sum_exp = np.sum(exp_s)
            lse = s_max + (1.0 / beta) * np.log(sum_exp)
            
            # Gradient calculation
            weights_full = np.zeros(n * (n - 1))
            weights_full[relevant_mask] = exp_s / sum_exp
            
            exp_S_full = np.zeros((n, n))
            exp_S_full[mask] = weights_full
            
            grad_euc = 2.0 * (exp_S_full @ x_unit)
            
            # Riemannian Projection onto tangent space
            dot_prods = np.sum(grad_euc * x_unit, axis=1, keepdims=True)
            grad_tangent = (grad_euc - dot_prods * x_unit) / (norms + 1e-18)
            
            return lse, grad_tangent.flatten()

        iteration = 0
        while (time.time() - start_time) < total_budget:
            elapsed = time.time() - start_time
            # Continuous beta schedule (Insight 1.1)
            beta = 100.0 * (50000.0 / 100.0)**(min(1.0, elapsed / total_budget))
            
            # Directional Repulsion on Active Set (Insight 1.3)
            if iteration > 0:
                S = current_x @ current_x.T
                s_max = np.max(S[~np.eye(n, dtype=bool)])
                # Identify the pair(s) realizing the maximum
                idx_i, idx_j = np.where(S > (s_max - 1e-7))
                eps = 1e-3 * (1.0 - elapsed / total_budget)
                
                for i, j in zip(idx_i, idx_j):
                    if i < j:
                        # Push points away from each other along the chord
                        diff = current_x[i] - current_x[j]
                        current_x[i] += eps * diff
                        current_x[j] -= eps * diff
                
                # Re-normalize after repulsion
                current_x /= np.linalg.norm(current_x, axis=1, keepdims=True)

            # Deep convergence using L-BFGS-B
            res = minimize(
                fun=objective,
                x0=current_x.flatten(),
                args=(beta,),
                method='L-BFGS-B',
                jac=True,
                options={'maxiter': 200, 'gtol': 1e-12}
            )
            
            current_x = res.x.reshape((n, d))
            current_x /= np.linalg.norm(current_x, axis=1, keepdims=True)
            
            # Update best found
            mu_curr = np.max(current_x @ current_x.T - np.eye(n)*2)
            mu_best = np.max(x_best @ x_best.T - np.eye(n)*2)
            if mu_curr < mu_best:
                x_best = current_x.copy()
            
            iteration += 1
                
        return x_best

def entrypoint():
    return Solver