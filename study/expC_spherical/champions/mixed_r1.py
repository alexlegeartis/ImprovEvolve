"""
Precision-optimized Riemannian L-BFGS-B with LogSumExp surrogate.
Uses pair-targeted tangent perturbations and high-sharpness beta annealing
to minimize the maximum pairwise inner product on the sphere.
"""

import numpy as np
import time
from scipy.optimize import minimize

class Proposer:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.seed = seed

    def _get_lse_grad(self, x_flat, beta):
        x = x_flat.reshape(self.n, self.d)
        # Ensure we stay on the manifold; L-BFGS-B is Euclidean
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x_normed = x / norms
        
        G = x_normed @ x_normed.T
        # Mask diagonal with -inf so self-inner-products never dominate LSE
        np.fill_diagonal(G, -np.inf)
        max_g = np.max(G)
        
        # LogSumExp surrogate for max(inner_product)
        # Shifted for numerical stability
        exp_g = np.exp(beta * (G - max_g))
        sum_exp = np.sum(exp_g)
        lse = max_g + (1.0 / beta) * np.log(sum_exp)
        
        # Gradient of LSE w.r.t x_normed
        # Weights represent the 'soft' active set
        weights = exp_g / sum_exp
        grad_e = 2.0 * (weights @ x_normed)
        
        # Riemannian gradient projection: grad - <grad, x>x
        # This ensures the step direction is tangent to the sphere
        grad_riemannian = grad_e - np.sum(grad_e * x_normed, axis=1, keepdims=True) * x_normed
        return lse, grad_riemannian.flatten()

    def propose(self, input_config, intensity: float, seed=None) -> np.ndarray:
        start_time = time.time()
        run_seed = seed if seed is not None else self.seed
        rng = np.random.default_rng(run_seed)

        if input_config is None:
            x = rng.standard_normal((self.n, self.d))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        else:
            x = np.array(input_config, dtype=np.float64, copy=True)
            
            # Target the active set: push maximal pairs apart
            if intensity > 0.05:
                G = x @ x.T
                np.fill_diagonal(G, -1.0)
                threshold = np.percentile(G, 95)
                ii, jj = np.where(G > threshold)
                
                # Only perturb unique pairs
                mask = ii < jj
                ii, jj = ii[mask], jj[mask]
                
                for i, j in zip(ii, jj):
                    # Define a repulsion vector in the tangent space of i
                    v = x[i] - x[j]
                    v -= np.dot(v, x[i]) * x[i]
                    v_norm = np.linalg.norm(v)
                    if v_norm > 1e-9:
                        angle = intensity * 0.05 * rng.random()
                        x[i] = x[i] * np.cos(angle) + (v / v_norm) * np.sin(angle)
                    
                    # Mirror for j
                    v_j = x[j] - x[i]
                    v_j -= np.dot(v_j, x[j]) * x[j]
                    v_j_norm = np.linalg.norm(v_j)
                    if v_j_norm > 1e-9:
                        x[j] = x[j] * np.cos(angle) + (v_j / v_j_norm) * np.sin(angle)
                
                x /= np.linalg.norm(x, axis=1, keepdims=True)

        # Optimization Parameters
        # Increase beta_max for sharper resolution of the max function
        budget = 25.0 
        beta_min = 100.0
        beta_max = 5000.0 * (1.0 + intensity)
        
        best_x = x.copy()
        best_mu = np.max(x @ x.T - 2.0 * np.eye(self.n))

        # Anytime loop using L-BFGS-B with increasing sharpness
        while time.time() - start_time < budget:
            elapsed = time.time() - start_time
            progress = min(1.0, elapsed / budget)
            curr_beta = beta_min * (beta_max / beta_min) ** progress
            
            res = minimize(
                fun=self._get_lse_grad,
                x0=x.flatten(),
                args=(curr_beta,),
                jac=True,
                method='L-BFGS-B',
                options={'maxiter': 100, 'ftol': 1e-12}
            )
            
            x = res.x.reshape(self.n, self.d)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            
            current_mu = np.max(x @ x.T - 2.0 * np.eye(self.n))
            if current_mu < best_mu:
                best_mu = current_mu
                best_x = x.copy()
            
            # Small escape jitter at high intensity
            if intensity > 0.7 and rng.random() < 0.05:
                x += rng.standard_normal(x.shape) * 1e-4 * intensity
                x /= np.linalg.norm(x, axis=1, keepdims=True)

        return best_x

def entrypoint():
    return Proposer