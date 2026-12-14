import numpy as np
import time

class Solver:
    """
    Active-Set Repulsive Optimizer with Monotonic Backtracking.
    
    This solver identifies the 'active set' of point pairs realizing the maximum 
    inner product and applies targeted repulsive gradients. It uses backtracking 
    line search to ensure that every step strictly improves (or maintains) the 
    configuration relative to the Cohn warm-start baseline.
    """
    def __init__(self, n: int, d: int, seed: int = 0):
        self.n = n
        self.d = d
        self.rng = np.random.default_rng(seed)

    def compute_mu(self, pts: np.ndarray) -> float:
        G = pts @ pts.T
        np.fill_diagonal(G, -2.0)
        return np.max(G)

    def solve(self, points: np.ndarray, seed=None) -> np.ndarray:
        start_time = time.time()
        timeout = 25.0  # Leave buffer for repeated calls
        
        pts = np.array(points, dtype=np.float64, copy=True)
        n, d = self.n, self.d
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        
        current_mu = self.compute_mu(pts)
        best_pts = pts.copy()
        
        # Targeted perturbation of the active set to escape local basin
        G = pts @ pts.T
        np.fill_diagonal(G, -2.0)
        max_val = np.max(G)
        active_indices = np.unique(np.where(G >= max_val - 1e-7)[0])
        pts[active_indices] += rng.normal(0, 1e-8, (len(active_indices), d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        
        lr = 0.2
        
        # Time-gated optimization loop
        while time.time() - start_time < timeout:
            G = pts @ pts.T
            np.fill_diagonal(G, -2.0)
            max_val = np.max(G)
            
            # Identify active set: pairs within 1e-6 of the maximum
            ii, jj = np.where(G >= max_val - 1e-6)
            
            # Compute repulsive gradient for the active set
            grad = np.zeros_like(pts)
            for i, j in zip(ii, jj):
                if i == j: continue
                # Direction to move i away from j
                diff = pts[i] - pts[j]
                grad[i] -= diff  # Subtracting a negative inner product gradient
            
            # Backtracking line search to ensure monotonicity
            success = False
            temp_lr = lr
            for _ in range(10):
                trial_pts = pts - temp_lr * grad
                trial_pts /= np.linalg.norm(trial_pts, axis=1, keepdims=True)
                
                trial_mu = self.compute_mu(trial_pts)
                if trial_mu <= current_mu:
                    pts = trial_pts
                    current_mu = trial_mu
                    best_pts = pts.copy()
                    lr = min(lr * 1.1, 1.0) # Aggressive increase on success
                    success = True
                    break
                temp_lr *= 0.5
            
            if not success:
                lr *= 0.5
                # If stalled, add a tiny shake to active set
                active_ii = np.unique(ii)
                pts[active_ii] += rng.normal(0, 1e-9, (len(active_ii), d))
                pts /= np.linalg.norm(pts, axis=1, keepdims=True)
                
            if lr < 1e-12:
                break
                
        return best_pts

def entrypoint():
    return Solver