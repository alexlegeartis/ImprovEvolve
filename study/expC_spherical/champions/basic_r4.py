import numpy as np
import time

class Solver:
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.seed = seed

    def solve(self, points: np.ndarray, seed=None) -> np.ndarray:
        start_time = time.time()
        budget = 25.0  # Safety margin for the evaluator
        
        run_seed = seed if seed is not None else self.seed
        rng = np.random.default_rng(run_seed)
        
        # Initialize with the warm-start
        best_pts = np.array(points, dtype=np.float64, copy=True)
        
        def get_mu(p):
            inner = p @ p.T
            np.fill_diagonal(inner, -2.0)
            return np.max(inner)
        
        best_mu = get_mu(best_pts)
        pts = best_pts.copy()
        
        # Insight 1 (Parent 1): Replace global rotation with localized jitter
        # Global rotation preserves mu exactly; jitter breaks local symmetry.
        inner_init = pts @ pts.T
        np.fill_diagonal(inner_init, -2.0)
        active_mask = np.any(inner_init >= best_mu - 1e-5, axis=1)
        pts[active_mask] += rng.normal(0, 1e-7, pts[active_mask].shape)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        
        # Optimization Parameters
        lr_start = 0.02
        lr_end = 0.001
        
        # We use a time-budgeted loop per Insight 2 (Parent 2)
        iter_count = 0
        while (time.time() - start_time) < budget:
            elapsed_ratio = (time.time() - start_time) / budget
            
            # Insight 3 (Parent 1): Adaptive beta based on mu-gap if possible, 
            # otherwise smooth annealing. Here we use an improved annealing.
            beta = 10.0 * (500.0 ** elapsed_ratio)
            
            inner = pts @ pts.T
            np.fill_diagonal(inner, -2.0)
            
            # LogSumExp gradient for max inner product
            max_val = np.max(inner)
            exp_inner = np.exp(beta * (inner - max_val))
            weights = exp_inner + exp_inner.T
            grad = weights @ pts
            
            # Insight 2 (Parent 1): Riemannian Tangent Space Projection
            dot_pts_grad = np.sum(grad * pts, axis=1, keepdims=True)
            grad -= dot_pts_grad * pts
            
            # Learning rate decay
            lr = lr_start * (lr_end / lr_start) ** elapsed_ratio
            pts -= lr * grad
            
            # Re-normalize to ensure hard unit-norm constraint (float64)
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            
            # Anytime protection: Insight 4 (Parent 1) - reduced frequency
            if iter_count % 100 == 0:
                current_mu = get_mu(pts)
                if current_mu < best_mu:
                    best_mu = current_mu
                    best_pts = pts.copy()
            
            iter_count += 1
                
        return best_pts

def entrypoint():
    return Solver