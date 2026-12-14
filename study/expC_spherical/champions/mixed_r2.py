import numpy as np
from scipy.optimize import minimize

class Proposer:
    """
    Optimizes spherical codes using a multi-stage LogSumExp (LSE) continuation 
    schedule with geodesic-aware perturbations and manifold-projected L-BFGS-B.
    Synthesizes the efficiency of Parent 1's L-BFGS-B approach with the 
    geometric stability of Parent 2's geodesic operations.
    """
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def _get_mu_and_grad(self, x_flat, beta):
        x = x_flat.reshape((self.n, self.d))
        # Ensure unit norm for gradient stability
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x_normed = x / np.maximum(norms, 1e-14)
        
        inner_prods = x_normed @ x_normed.T
        indices = np.triu_indices(self.n, k=1)
        v = inner_prods[indices]
        
        v_max = np.max(v)
        # Numerical stability: shift by v_max for LogSumExp
        exp_v = np.exp(beta * (v - v_max))
        sum_exp = np.sum(exp_v)
        lse = v_max + (1.0 / beta) * np.log(sum_exp)
        
        # Gradient of LSE w.r.t coordinates
        weights = exp_v / sum_exp
        weights_mat = np.zeros((self.n, self.n))
        weights_mat[indices] = weights
        weights_mat = weights_mat + weights_mat.T
        
        grad_x = 2.0 * (weights_mat @ x_normed)
        # Riemannian projection to tangent space: grad - <grad, x> * x
        grad_tangent = grad_x - np.sum(grad_x * x_normed, axis=1, keepdims=True) * x_normed
        
        return lse, grad_tangent.flatten()

    def propose(self, input_config, intensity: float, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed) if seed is not None else self.rng
            
        if input_config is None:
            x = rng.standard_normal((self.n, self.d))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        else:
            x = np.array(input_config, copy=True, dtype=np.float64)

        # Geodesic Perturbation: Rotation in the tangent space (Insight 1.3, 2.3)
        if intensity > 0:
            dots = x @ x.T
            mu_current = np.max(dots - np.eye(self.n))
            # Adaptive active-set threshold (Insight 1.4)
            active_mask = np.any(dots > (mu_current - (1e-7 / (intensity + 1e-9))), axis=1)
            
            noise = rng.standard_normal(x.shape)
            noise[~active_mask] *= 0.1
            # Project noise to tangent space
            noise -= np.sum(noise * x, axis=1, keepdims=True) * x
            noise_norm = np.linalg.norm(noise, axis=1, keepdims=True)
            noise_unit = noise / np.where(noise_norm < 1e-12, 1.0, noise_norm)
            
            # Geodesic step: x_new = x*cos(angle) + noise_unit*sin(angle)
            angle = intensity * 0.05
            x = x * np.cos(angle) + noise_unit * np.sin(angle)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        
        # Intensity-scaled geometric beta schedule (Insight 1.2, 2.1)
        # Anneal from smooth (50) to very sharp (50,000)
        num_stages = int(4 + 8 * intensity)
        betas = np.geomspace(50.0, 50000.0, num_stages)
        
        best_x = x.copy()
        best_mu = np.max(x @ x.T - np.eye(self.n))
        
        curr_x_flat = x.flatten()
        # Adaptive iteration budget to prevent basin drift (Insight 2.4)
        max_iter = int(100 + 100 * intensity)
        
        for beta in betas:
            res = minimize(
                fun=self._get_mu_and_grad,
                x0=curr_x_flat,
                args=(beta,),
                jac=True,
                method='L-BFGS-B',
                options={'maxiter': max_iter, 'gtol': 1e-12}
            )
            curr_x_flat = res.x
            
            # Re-project and evaluate raw mu
            cand_x = curr_x_flat.reshape((self.n, self.d))
            cand_x /= np.linalg.norm(cand_x, axis=1, keepdims=True)
            cand_mu = np.max(cand_x @ cand_x.T - np.eye(self.n))
            
            if cand_mu <= best_mu:
                best_mu = cand_mu
                best_x = cand_x.copy()
                curr_x_flat = best_x.flatten()

        return best_x / np.linalg.norm(best_x, axis=1, keepdims=True)

def entrypoint():
    return Proposer