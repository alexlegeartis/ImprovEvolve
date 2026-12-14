import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit
from scipy.optimize import minimize

class Improver:
    """
    Approach Synthesis: Combines JAX-based autodiff for exact minimax gradients 
    with a high-density log-spaced sharpening schedule (up to 1e6) and 
    active-set manifold perturbations to resolve high-precision spherical packings.
    """
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)
        
        # JAX Objective for exact gradients on the sphere
        @jit
        def jax_objective(x_flat, beta):
            x = x_flat.reshape((n, d))
            # Row-wise normalization to unit sphere
            norms = jnp.linalg.norm(x, axis=1, keepdims=True)
            x_normed = x / (norms + 1e-18)
            
            dots = x_normed @ x_normed.T
            # Mask diagonal with large negative value to isolate pairwise interactions
            # Insight 1.3: -2.0 is too small for high beta LSE stability
            dots = dots - 1e9 * jnp.eye(n)
            
            mu = jnp.max(dots)
            # LogSumExp surrogate for minimax
            exp_terms = jnp.exp(beta * (dots - mu))
            # Subtract the diagonal terms which were shifted by -1e9
            sum_exp = jnp.sum(exp_terms) - jnp.exp(beta * (-1e9 - mu)) * n
            lse = mu + (1.0 / beta) * jnp.log(jnp.maximum(sum_exp, 1e-20))
            return lse

        self._grad_fn = jit(grad(jax_objective))
        self._obj_fn = jax_objective

    def generate_config(self, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        x = rng.standard_normal((self.n, self.d), dtype=np.float64)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def _calculate_mu(self, points: np.ndarray) -> float:
        dots = points @ points.T
        np.fill_diagonal(dots, -1.0)
        return np.max(dots)

    def improve(self, points: np.ndarray, seed=None) -> np.ndarray:
        n, d = self.n, self.d
        current_pts = np.array(points, dtype=np.float64).copy()
        best_pts = current_pts.copy()
        best_mu = self._calculate_mu(best_pts)
        
        # Denser sharpening schedule (Insight 1.2 & Parent 2 donor)
        betas = np.logspace(2, 6, 15)
        
        for beta in betas:
            res = minimize(
                fun=lambda x, b: (float(self._obj_fn(x, b)), np.array(self._grad_fn(x, b), dtype=np.float64)),
                x0=current_pts.flatten(),
                args=(beta,),
                jac=True,
                method='L-BFGS-B',
                options={'maxiter': 200, 'ftol': 1e-14}
            )
            
            current_pts = res.x.reshape(n, d)
            current_pts /= np.linalg.norm(current_pts, axis=1, keepdims=True)
            
            mu = self._calculate_mu(current_pts)
            if mu < best_mu:
                best_mu = mu
                best_pts = current_pts.copy()
            elif mu > best_mu + 1e-10:
                # Early exit if sharpening significantly degrades the true mu
                break
                
        return best_pts

    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        """
        Active-set repulsion (Insight 1.1) combined with random rotations (Insight 1.4).
        """
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        pts = np.array(points, dtype=np.float64, copy=True)
        n, d = pts.shape
        
        dots = pts @ pts.T
        mu = self._calculate_mu(pts)
        np.fill_diagonal(dots, -1.0)
        
        # Identify pairs in the active set (Insight 1.1)
        # Target pairs within a small margin of the maximum
        threshold = mu - (1.0 - intensity) * 0.01
        i_vals, j_vals = np.where(dots > threshold)
        
        # Apply repulsion to active pairs
        step = intensity * 0.2
        for i, j in zip(i_vals, j_vals):
            if i < j: # Process each pair once
                direction = pts[i] - pts[j]
                dist = np.linalg.norm(direction)
                if dist > 1e-8:
                    direction /= dist
                    pts[i] += step * direction
                    pts[j] -= step * direction
        
        # Replace global jitter with random rotation (Insight 1.4)
        # This preserves relative distances better than Gaussian noise
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        # Mix identity and rotation based on intensity
        rot = np.eye(d) + intensity * 0.05 * (q - np.eye(d))
        pts = pts @ rot
        
        # Project back to sphere
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        return pts

def entrypoint():
    return Improver