"""
Approach Synthesis: Staged L-BFGS-B with Hinge-Shifted LogSumExp and Dynamic Budgeting.
Synthesizes the robust L-BFGS-B framework from Parent 1 with the high-pressure 
LogSumExp sharpening and centered gradient refinement from Parent 2. 
Implements a dynamic time-allocation strategy to maximize search depth 
within the 25s budget, targeting the minimax objective via terminal beta=1e5.
"""

import numpy as np
from scipy.optimize import minimize
import time

class Proposer:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def _objective(self, flat_x, beta):
        x = flat_x.reshape((self.n, self.d))
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x_normed = x / (norms + 1e-15)
        
        # Gram matrix
        G = x_normed @ x_normed.T
        diag_idx = np.arange(self.n)
        G_off = np.array(G, copy=True)
        G_off[diag_idx, diag_idx] = -2.0  # Mask diagonal
        
        # Hinge-Shifted LogSumExp (Insight 1.1)
        g_max = np.max(G_off)
        logits = beta * (G_off - g_max)
        exp_w = np.exp(logits)
        sum_exp = np.sum(exp_w)
        loss = np.log(sum_exp) / beta + g_max
        
        # Gradient w.r.t G
        weights = exp_w / sum_exp
        
        # Centered Gradient Refinement (Insight 2.3)
        # dL/dx = 2 * (W @ x - row_sum(W) * x)
        grad = 2.0 * (weights @ x_normed - np.sum(weights, axis=1, keepdims=True) * x_normed)
        
        # Riemannian projection onto tangent space and backprop through norm
        grad_tangent = grad - np.sum(grad * x_normed, axis=1, keepdims=True) * x_normed
        grad_final = grad_tangent / (norms + 1e-15)
        
        return loss, grad_final.flatten()

    def propose(self, input_config, intensity: float, seed=None) -> np.ndarray:
        start_time = time.time()
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        
        if input_config is None:
            x = rng.standard_normal((self.n, self.d), dtype=np.float64)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        else:
            x = np.array(input_config, dtype=np.float64, copy=True)
            if intensity > 0:
                # Surgical perturbation on the active set (Insight 1.4)
                G = x @ x.T
                np.fill_diagonal(G, -2.0)
                worst_pair = np.unravel_index(np.argmax(G), G.shape)
                target_indices = list(worst_pair)
                
                theta = intensity * rng.uniform(0.01, 0.1) * np.pi
                noise = rng.standard_normal((len(target_indices), self.d), dtype=np.float64)
                x_target = x[target_indices]
                noise -= np.sum(noise * x_target, axis=1, keepdims=True) * x_target
                noise /= (np.linalg.norm(noise, axis=1, keepdims=True) + 1e-15)
                x[target_indices] = x_target * np.cos(theta) + noise * np.sin(theta)
                x /= np.linalg.norm(x, axis=1, keepdims=True)

        # High-pressure sharpening schedule (Insight 1.3, 2.2)
        beta_stages = np.geomspace(100, 100000, 8)
        current_x = x.flatten()
        
        for i, beta in enumerate(beta_stages):
            elapsed = time.time() - start_time
            if elapsed > 24.0:
                break
                
            # Dynamic time allocation (Insight 1.2)
            remaining_stages = len(beta_stages) - i
            time_limit = (24.5 - elapsed) / remaining_stages
            
            def callback(xk):
                if time.time() - start_time > (elapsed + time_limit):
                    raise StopIteration
            
            try:
                res = minimize(
                    fun=self._objective,
                    x0=current_x,
                    args=(beta,),
                    jac=True,
                    method='L-BFGS-B',
                    callback=callback,
                    options={'maxiter': 2000, 'gtol': 1e-12, 'ftol': 1e-14}
                )
                current_x = res.x
            except StopIteration:
                pass # Move to next stage if time-limited

        refined_x = current_x.reshape((self.n, self.d))
        refined_x /= np.linalg.norm(refined_x, axis=1, keepdims=True)
        
        return refined_x

def entrypoint():
    return Proposer