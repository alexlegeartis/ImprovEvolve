# MANUAL PATCH (2026-07-18, uncapped-budget probe): evolved self-deadline ~21-22 s
# raised to 280.0 s and attempt caps unbounded; NO other change vs champions/basic_s101.
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
import time

# Enable 64-bit precision for robust geometric calculations
jax.config.update("jax_enable_x64", True)

"""
HEXAGON PACKING OPTIMIZER (PRECISION SYNTHESIS)
==============================================
ALGORITHM:
This solver optimizes the side length L of a flat-topped container using an 
augmented Separating Axis Theorem (SAT) and a density-aware initialization.

1.  **L^2 Objective**: Uses squared side length to maintain gradient magnitude 
    relative to penalty terms near the optimum.
2.  **Corner-Aware SAT**: Supplement face normals with vertex-to-vertex 
    difference vectors to provide torque gradients for corner-on-corner overlaps.
3.  **Adaptive Hardening**: Adjusts the penalty schedule based on the 
    initial feasibility of the configuration to maximize restart throughput.
"""

@jax.jit
def get_unit_hex_verts(center, theta):
    base_angles = jnp.array([0.0, jnp.pi / 3, 2 * jnp.pi / 3, jnp.pi, 4 * jnp.pi / 3, 5 * jnp.pi / 3], dtype=jnp.float64)
    angles = base_angles + theta
    return center + jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def get_container_normals():
    # Flat-topped container normals
    angles = jnp.array([jnp.pi / 6, jnp.pi / 2, 5 * jnp.pi / 6, 7 * jnp.pi / 6, 3 * jnp.pi / 2, 11 * jnp.pi / 6], dtype=jnp.float64)
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def get_hex_normals(theta):
    angles = jnp.array([jnp.pi / 6, jnp.pi / 2, 5 * jnp.pi / 6], dtype=jnp.float64) + theta
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def compute_separation_augmented(c1, theta1, c2, theta2):
    v1 = get_unit_hex_verts(c1, theta1)
    v2 = get_unit_hex_verts(c2, theta2)
    n1 = get_hex_normals(theta1)
    n2 = get_hex_normals(theta2)
    
    diff = c2 - c1
    dist = jnp.linalg.norm(diff)
    n_extra = jax.lax.select(dist > 1e-6, diff / dist, jnp.array([1.0, 0.0]))
    
    # Vertex-to-vertex axes for torque gradients (Insight 4)
    v_diffs = (v1[:, None, :] - v2[None, :, :]).reshape(-1, 2)
    v_norms = jnp.linalg.norm(v_diffs, axis=1, keepdims=True)
    v_axes = v_diffs / jnp.maximum(v_norms, 1e-6)
    
    axes = jnp.concatenate([n1, n2, n_extra[None, :], v_axes], axis=0)
    p1 = jnp.dot(v1, axes.T)
    p2 = jnp.dot(v2, axes.T)
    
    min1, max1 = jnp.min(p1, axis=0), jnp.max(p1, axis=0)
    min2, max2 = jnp.min(p2, axis=0), jnp.max(p2, axis=0)
    
    gaps = jnp.maximum(min1 - max2, min2 - max1)
    return jnp.max(gaps)

@jax.jit
def containment_violation(c, theta, L):
    verts = get_unit_hex_verts(c, theta)
    normals = get_container_normals()
    H = L * (jnp.sqrt(3.0) / 2.0)
    proj = jnp.dot(verts, normals.T)
    return jnp.sum(jax.nn.relu(proj - H) ** 2)

@jax.jit
def loss_function(params, idx_i, idx_j, penalty_weight, overlap_margin):
    N = (params.shape[0] - 1) // 3
    centers = params[: 2 * N].reshape((N, 2))
    thetas = params[2 * N : 3 * N]
    L = params[-1]

    cont_v = jax.vmap(containment_violation, in_axes=(0, 0, None))(centers, thetas, L)
    
    def pairwise_check(i, j):
        sep = compute_separation_augmented(centers[i], thetas[i], centers[j], thetas[j])
        return jax.nn.relu(overlap_margin - sep) ** 2

    overlaps = jax.vmap(pairwise_check)(idx_i, idx_j)
    # L**2 objective for better gradient scaling (Insight 2)
    return L**2 + penalty_weight * (jnp.sum(cont_v) + jnp.sum(overlaps))

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = map(jnp.array, np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        # Density-aware spacing (Insight 1)
        spacing = 2.0 + 0.3 * rng.rand() 
        candidates = []
        for q in range(-7, 8):
            for r in range(-7, 8):
                if -7 <= -q - r <= 7:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    candidates.append((x*x + y*y, x, y))
        candidates.sort()
        selected = candidates[:self.hex_num]
        centers = np.array([[c[1], c[2]] for c in selected])
        angles = rng.uniform(0, jnp.pi / 3, self.hex_num)
        return centers, angles

    def improve(self, input_config, seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        initial_L = max(np.max(np.linalg.norm(centers, axis=1)) + 1.0, np.sqrt(self.hex_num))
        x0 = np.concatenate([centers.flatten(), angles, [initial_L]])
        
        # Check initial violation for adaptive scheduling (Insight 3)
        v0_val, _ = loss_grad(x0.astype(np.float64), self.idx_i, self.idx_j, 1.0, 1e-6)
        if v0_val - initial_L**2 < 1e-4:
            weights = jnp.logspace(2, 8, num=4)
        else:
            weights = jnp.logspace(-1, 8, num=8)
            
        margin = 1e-6
        current_x = x0.astype(np.float64)

        for w in weights:
            def func(x):
                val, grad = loss_grad(x, self.idx_i, self.idx_j, w, margin)
                return float(val), np.array(grad, dtype=np.float64)
            
            bounds = [(-20, 20)] * (2 * self.hex_num) + [(None, None)] * self.hex_num + [(1.0, 20.0)]
            res = minimize(func, current_x, method='L-BFGS-B', jac=True, bounds=bounds,
                           options={'maxiter': 400, 'ftol': 1e-8})
            current_x = res.x

        return current_x[:2*self.hex_num].reshape((self.hex_num, 2)), current_x[2*self.hex_num:3*self.hex_num]

def _direct_vertices(centers, angles):
    offsets = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    theta = np.asarray(angles, dtype=float)[:, None] + offsets[None, :]
    return np.asarray(centers, dtype=float)[:, None, :] + np.stack([np.cos(theta), np.sin(theta)], axis=-1)

def _direct_any_overlap(centers, angles):
    n = len(centers)
    verts = _direct_vertices(centers, angles)
    normal_offsets = np.array([np.pi / 6.0, np.pi / 2.0, 5.0 * np.pi / 6.0])
    theta = np.asarray(angles, dtype=float)[:, None] + normal_offsets[None, :]
    normals = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(centers[i] - centers[j])) >= 2.00000001: continue
            axes = np.concatenate([normals[i], normals[j]], axis=0)
            pi_, pj_ = verts[i] @ axes.T, verts[j] @ axes.T
            gap = np.maximum(pi_.min(axis=0) - pj_.max(axis=0), pj_.min(axis=0) - pi_.max(axis=0))
            if gap.max() < 1e-9: return True
    return False

def _direct_outer_side(centers, angles):
    verts = _direct_vertices(centers, angles).reshape(-1, 2)
    proj = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + np.pi / 6.0
    dirs = np.stack([np.cos(proj), np.sin(proj)], axis=-1)
    return 2.0 * float(np.max(np.abs(verts @ dirs.T))) / np.sqrt(3.0)

class Solver:
    def __init__(self, hex_num: int = 11, seed: int = 0):
        self.hex_num, self.seed = int(hex_num), int(seed)
    def solve(self, hex_num: int, seed=None):
        started = time.monotonic()
        improver = Improver(hex_num=int(hex_num), seed=self.seed if seed is None else int(seed))
        best, best_side = None, float('inf')
        for attempt in range(100000):
            if time.monotonic() - started > 280.0: break
            try:
                c, a = improver.improve(improver.generate_config(improver.seed + attempt * 10007))
                if not _direct_any_overlap(c, a):
                    side = _direct_outer_side(c, a)
                    if side < best_side: best, best_side = (c, a), side
            except: continue
        if best is None:
            return np.stack([2.1 * np.arange(hex_num), np.zeros(hex_num)], axis=-1), np.zeros(hex_num)
        return best

def entrypoint():
    return Solver