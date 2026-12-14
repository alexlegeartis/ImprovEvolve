import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

# Ensure high precision for unit-norm constraints (1e-12)
jax.config.update('jax_enable_x64', True)

class Improver:
    """
    Optimizes spherical codes using a continuation method on a LogSumExp surrogate.
    Combines Scipy's stable L-BFGS-B solver with a wide beta schedule and 
    Householder reflections for manifold-aware perturbation.
    """
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d

    def generate_config(self, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((self.n, self.d), dtype=np.float64)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def improve(self, points: np.ndarray, seed=None) -> np.ndarray:
        def objective_fn(p_flat, beta):
            p = p_flat.reshape((self.n, self.d))
            # Normalize to ensure we stay on the sphere during evaluation
            p_normed = p / jnp.linalg.norm(p, axis=1, keepdims=True)
            dots = jnp.matmul(p_normed, p_normed.T)
            # Mask self-dot products
            mask = jnp.eye(self.n) * -2.0
            lse = jax.scipy.special.logsumexp((dots + mask) * beta)
            return lse

        grad_fn = jax.jit(jax.grad(objective_fn))
        obj_jit = jax.jit(objective_fn)

        current_points = points.astype(np.float64)
        
        # Continuation schedule: start smooth, end very sharp to approximate max()
        # Schedule based on improved 'Scipy L-BFGS-B' cluster
        betas = jnp.geomspace(50.0, 50000.0, 6)
        
        for b in betas:
            res = minimize(
                fun=lambda p: float(obj_jit(p, b)),
                x0=current_points.flatten(),
                jac=lambda p: np.array(grad_fn(p, b)),
                method='L-BFGS-B',
                options={'maxiter': 1000, 'ftol': 1e-15, 'gtol': 1e-12}
            )
            current_points = res.x.reshape((self.n, self.d))
            # Project back to manifold after each beta stage
            current_points /= np.linalg.norm(current_points, axis=1, keepdims=True)
        
        return current_points

    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        """
        Applies Householder reflections (geodesic rotations) to escape local optima
        while preserving unit-norm manifold structure.
        """
        rng = np.random.default_rng(seed)
        n, d = points.shape
        
        # Select a subset of points to perturb based on intensity
        num_to_perturb = max(1, int(n * intensity))
        indices = rng.choice(n, size=num_to_perturb, replace=False)
        
        new_points = points.copy().astype(np.float64)
        
        for idx in indices:
            # Generate a random reflection vector
            u = rng.standard_normal(d)
            u /= np.linalg.norm(u)
            
            # Householder reflection matrix: H = I - 2uu^T
            # Reflects the point while preserving its norm
            point = new_points[idx]
            new_points[idx] = point - 2.0 * np.dot(u, point) * u
            
        # Add a small amount of tangent noise for diversity if intensity is high
        if intensity > 0.5:
            noise = rng.standard_normal((n, d)) * (intensity * 0.01)
            # Project noise to tangent space: v_new = v + (noise - <v, noise>v)
            projections = np.sum(noise * new_points, axis=1, keepdims=True)
            new_points += (noise - projections * new_points)
            
        return new_points / np.linalg.norm(new_points, axis=1, keepdims=True)

def entrypoint():
    return Improver