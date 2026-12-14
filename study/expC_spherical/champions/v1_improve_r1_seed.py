"""
Spherical Codes Optimizer

Approach:
1. We use JAX to compile a highly efficient objective function that approximates
   the minimax pairwise inner product using a smooth LogSumExp surrogate.
2. The `improve` method runs multiple L-BFGS-B optimization passes. It explores
   two paths:
   - A direct local polish with very high alpha (sharp max approximation) to 
     tighten the active set of the warm-started configuration.
   - A continuation method (graduated optimization) sweeping alpha from low to 
     high, which allows global reorganization to escape shallow local minima.
3. The `perturb` method provides structured escapes by identifying the "most crowded"
   points (those involved in the highest inner products) and pushing them away 
   from their closest neighbors along the sphere's tangent space, scaled by intensity.
4. Float64 precision is strictly enforced to meet the 1e-12 unit-norm constraint.
"""

import numpy as np
import scipy.optimize
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import jit, value_and_grad
import jax.nn

class Improver:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        
        # Mask for strictly upper triangular part to ignore self-inner products and duplicates
        self.mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
        
        @jit
        def loss_fn(Y_flat, alpha):
            Y = Y_flat.reshape((n, d))
            # Safe norm to avoid NaN gradients at exactly 0
            sq_norms = jnp.sum(Y**2, axis=1, keepdims=True)
            norms = jnp.sqrt(sq_norms + 1e-30)
            X = Y / norms
            
            dots = jnp.dot(X, X.T)
            dots = jnp.where(self.mask, dots, -jnp.inf)
            
            # Smooth approximation of the maximum inner product
            lse = jax.nn.logsumexp(alpha * dots) / alpha
            
            # Gentle penalty to keep the unconstrained variables near the unit sphere
            penalty = 1e-4 * jnp.sum((norms - 1.0)**2)
            return lse + penalty

        self.val_grad_fn = jit(value_and_grad(loss_fn))

    def _normalize(self, Y):
        norms = np.linalg.norm(Y, axis=1, keepdims=True)
        return Y / (norms + 1e-20)

    def _mu(self, X):
        dots = np.dot(X, X.T)
        np.fill_diagonal(dots, -np.inf)
        return np.max(dots)

    def _scipy_obj(self, Y_flat, alpha):
        val, grad = self.val_grad_fn(Y_flat, alpha)
        return float(val), np.asarray(grad, dtype=np.float64)

    def generate_config(self, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((self.n, self.d))
        return self._normalize(X)

    def improve(self, points: np.ndarray, seed=None) -> np.ndarray:
        best_X = self._normalize(points.astype(np.float64))
        best_mu = self._mu(best_X)
        
        # Path 1: Direct polish of the warm-start with sharp max approximation
        Y_flat = best_X.flatten()
        for alpha in [10000.0, 100000.0, 1000000.0, 10000000.0]:
            res = scipy.optimize.minimize(
                fun=self._scipy_obj,
                x0=Y_flat,
                args=(alpha,),
                method='L-BFGS-B',
                jac=True,
                options={'maxiter': 1000, 'ftol': 1e-13, 'gtol': 1e-9}
            )
            Y_reshaped = res.x.reshape((self.n, self.d))
            X_curr = self._normalize(Y_reshaped)
            mu_curr = self._mu(X_curr)
            if mu_curr < best_mu:
                best_mu = mu_curr
                best_X = X_curr
            # Re-normalize to prevent scale drift between optimization stages
            Y_flat = X_curr.flatten()

        # Path 2: Continuation method for global reorganization
        Y_flat = self._normalize(points.astype(np.float64)).flatten()
        for alpha in [100.0, 1000.0, 10000.0, 100000.0, 1000000.0]:
            res = scipy.optimize.minimize(
                fun=self._scipy_obj,
                x0=Y_flat,
                args=(alpha,),
                method='L-BFGS-B',
                jac=True,
                options={'maxiter': 1000, 'ftol': 1e-13, 'gtol': 1e-9}
            )
            Y_reshaped = res.x.reshape((self.n, self.d))
            X_curr = self._normalize(Y_reshaped)
            mu_curr = self._mu(X_curr)
            if mu_curr < best_mu:
                best_mu = mu_curr
                best_X = X_curr
            Y_flat = X_curr.flatten()
            
        return best_X

    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = points.copy().astype(np.float64)
        
        # Determine how many of the "worst" points to perturb
        num_perturb = max(1, int(self.n * 0.3 * intensity))
        
        dots = np.dot(X, X.T)
        np.fill_diagonal(dots, -np.inf)
        max_dots = np.max(dots, axis=1)
        
        bad_indices = np.argsort(max_dots)[::-1]
        targets = bad_indices[:num_perturb]
        
        for idx in targets:
            closest_idx = np.argmax(dots[idx])
            direction = X[idx] - X[closest_idx]
            
            # Project the escape direction onto the tangent space of X[idx]
            direction -= np.dot(direction, X[idx]) * X[idx]
            d_norm = np.linalg.norm(direction)
            
            if d_norm > 1e-8:
                direction /= d_norm
            else:
                # Fallback to a random tangent direction if points are perfectly aligned
                direction = rng.standard_normal(self.d)
                direction -= np.dot(direction, X[idx]) * X[idx]
                direction /= (np.linalg.norm(direction) + 1e-12)
                
            # Move along the great circle
            step = intensity * rng.uniform(0.01, 1.0)
            X[idx] = X[idx] * np.cos(step) + direction * np.sin(step)
            
        # Add a tiny global noise to break exact symmetries that could trap L-BFGS
        global_noise = rng.standard_normal(X.shape) * (1e-4 * intensity)
        X += global_noise
        
        return self._normalize(X)

def entrypoint():
    return Improver