"""
Spherical code optimizer using Approach Synthesis: Multi-stage L-BFGS-B optimization 
with symmetrized LogSumExp (LSE) gradients, an extended beta schedule with 
monotonicity guards, and active-pair geodesic rotations for perturbation.
"""

import numpy as np
from scipy.optimize import minimize

class Improver:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def generate_config(self, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        x = rng.standard_normal((self.n, self.d))
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def _get_mu(self, pts: np.ndarray) -> float:
        dots = pts @ pts.T
        np.fill_diagonal(dots, -1.0)
        return np.max(dots)

    def improve(self, points: np.ndarray, seed=None) -> np.ndarray:
        """
        Refine points using an extended beta-continuation schedule and L-BFGS-B.
        Includes symmetrized gradients and a monotonicity guard for the true mu.
        """
        n, d = self.n, self.d
        pts = np.array(points, dtype=np.float64).copy()
        best_mu = self._get_mu(pts)
        
        # Insight 1.1: Extended schedule for deeper refinement
        betas = [50.0, 200.0, 800.0, 3200.0, 12800.0]
        
        for beta in betas:
            def objective_and_grad(x_flat):
                x = x_flat.reshape(n, d)
                norms = np.linalg.norm(x, axis=1, keepdims=True)
                x_unit = x / norms
                
                dots = x_unit @ x_unit.T
                np.fill_diagonal(dots, -1.0)
                
                max_dot = np.max(dots)
                exp_dots = np.exp(beta * (dots - max_dot))
                sum_exp = np.sum(exp_dots)
                
                obj = max_dot + (1.0 / beta) * np.log(sum_exp)
                
                # Insight 1.2: Symmetrized weights for stable pairwise interactions
                weights = (exp_dots + exp_dots.T) / (2.0 * sum_exp)
                grad_unit = 2.0 * (weights @ x_unit)
                
                # Project gradient onto tangent space
                grad_proj = (grad_unit - np.sum(grad_unit * x_unit, axis=1, keepdims=True) * x_unit) / norms
                return obj, grad_proj.flatten()

            res = minimize(
                objective_and_grad,
                pts.flatten(),
                method='L-BFGS-B',
                jac=True,
                options={'maxiter': 1000, 'ftol': 1e-13, 'gtol': 1e-13}
            )
            
            # Insight 1.4: Monotonicity guard
            candidate_pts = res.x.reshape(n, d)
            candidate_pts /= np.linalg.norm(candidate_pts, axis=1, keepdims=True)
            candidate_mu = self._get_mu(candidate_pts)
            
            if candidate_mu <= best_mu + 1e-15:
                pts = candidate_pts
                best_mu = candidate_mu
            else:
                # If the proxy objective diverges from the true mu, stop sharpening
                break
            
        return pts

    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        """
        Structured escape using geodesic rotations on active pairs.
        Targets the specific pairs defining the current bottleneck.
        """
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        pts = np.array(points, dtype=np.float64, copy=True)
        n, d = pts.shape
        
        dots = pts @ pts.T
        np.fill_diagonal(dots, -1.0)
        mu = np.max(dots)
        
        # Insight 1.3: Identify bottleneck pairs for rotation
        threshold = mu - 0.0001 * (1.0 + mu)
        ii, jj = np.where(dots >= threshold)
        
        # Filter to unique pairs
        pairs = []
        for i, j in zip(ii, jj):
            if i < j:
                pairs.append((i, j))
        
        if not pairs:
            # Fallback to random pairs if active set is empty
            idx = rng.choice(n, size=min(n, 10), replace=False)
            pairs = [(idx[k], idx[(k+1)%len(idx)]) for k in range(len(idx))]

        # Apply geodesic rotations in the plane of the pair
        for i, j in pairs:
            # Angle scaled by intensity
            theta = intensity * 0.15 * rng.uniform(0.5, 1.5)
            
            p_i = pts[i].copy()
            p_j = pts[j].copy()
            
            # Gram-Schmidt to find orthonormal basis for the plane
            v = p_j - np.dot(p_j, p_i) * p_i
            v_norm = np.linalg.norm(v)
            if v_norm < 1e-12:
                continue
            v /= v_norm
            
            # Rotate p_i toward v
            pts[i] = p_i * np.cos(theta) + v * np.sin(theta)
            # Rotate p_j in opposite direction to break the pair
            pts[j] = p_j * np.cos(theta) - v * np.sin(theta)
            
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        return pts

def entrypoint():
    return Improver