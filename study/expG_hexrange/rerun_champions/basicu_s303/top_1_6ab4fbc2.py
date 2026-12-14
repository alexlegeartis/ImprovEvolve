# MANUAL PATCH (2026-07-18, uncapped-budget probe): evolved self-deadline ~21-22 s
# raised to 280.0 s and attempt caps unbounded; NO other change vs champions/basic_s303.
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

# Enable 64-bit precision for robust geometric calculations
jax.config.update("jax_enable_x64", True)

# --- JAX-JIT COMPILED GEOMETRY KERNELS ---

@jax.jit
def get_unit_hex_verts(center, theta):
    """Calculates vertices of a unit regular hexagon (r=1)."""
    base_angles = jnp.array(
        [0.0, jnp.pi / 3, 2 * jnp.pi / 3, jnp.pi, 4 * jnp.pi / 3, 5 * jnp.pi / 3],
        dtype=jnp.float64,
    )
    angles = base_angles + theta
    x = jnp.cos(angles)
    y = jnp.sin(angles)
    return center + jnp.stack([x, y], axis=1)

@jax.jit
def get_container_normals():
    """Returns inward-facing normals for the flat-topped container."""
    angles = jnp.array(
        [jnp.pi / 6, jnp.pi / 2, 5 * jnp.pi / 6, 7 * jnp.pi / 6, 3 * jnp.pi / 2, 11 * jnp.pi / 6],
        dtype=jnp.float64,
    )
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def get_hex_normals(theta):
    """Returns normals for a unit hexagon rotated by theta."""
    angles = jnp.array(
        [jnp.pi / 6, jnp.pi / 2, 5 * jnp.pi / 6, 7 * jnp.pi / 6, 3 * jnp.pi / 2, 11 * jnp.pi / 6],
        dtype=jnp.float64,
    ) + theta
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def compute_separation(c1, theta1, c2, theta2):
    """Computes the separation distance between two hexagons using SAT."""
    v1 = get_unit_hex_verts(c1, theta1)
    v2 = get_unit_hex_verts(c2, theta2)
    n1 = get_hex_normals(theta1)
    n2 = get_hex_normals(theta2)
    axes = jnp.concatenate([n1, n2], axis=0)
    p1 = jnp.dot(v1, axes.T)
    p2 = jnp.dot(v2, axes.T)
    min1 = jnp.min(p1, axis=0)
    max1 = jnp.max(p1, axis=0)
    min2 = jnp.min(p2, axis=0)
    max2 = jnp.max(p2, axis=0)
    gaps = jnp.maximum(min1 - max2, min2 - max1)
    return jnp.max(gaps)

@jax.jit
def containment_violation(c, theta, L):
    """Calculates squared penetration depth outside the container."""
    verts = get_unit_hex_verts(c, theta)
    normals = get_container_normals()
    H = L * (jnp.sqrt(3.0) / 2.0)
    proj = jnp.dot(verts, normals.T)
    diff = proj - H
    return jnp.sum(jax.nn.relu(diff) ** 2)

@jax.jit
def loss_function(params, idx_i, idx_j, penalty_weight, overlap_margin):
    """params: [cx0, cy0, ..., cxN, cyN, theta0, ..., thetaN, L]"""
    N = (params.shape[0] - 1) // 3
    centers = params[: 2 * N].reshape((N, 2))
    thetas = params[2 * N : 3 * N]
    L = params[-1]
    
    # Containment penalty
    cont_v = jax.vmap(containment_violation, in_axes=(0, 0, None))(centers, thetas, L)
    
    # Pairwise overlap penalty
    def pairwise_check(i, j):
        sep = compute_separation(centers[i], thetas[i], centers[j], thetas[j])
        return jax.nn.relu(overlap_margin - sep) ** 2
    overlaps = jax.vmap(pairwise_check)(idx_i, idx_j)
    
    # Objective: L + feasibility penalties + centering (Insight 2.2)
    centering = 1e-5 * jnp.sum(jnp.square(centers))
    return L + penalty_weight * (jnp.sum(cont_v) + jnp.sum(overlaps)) + centering

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = np.triu_indices(hex_num, k=1)
        self.idx_i = jnp.array(self.idx_i)
        self.idx_j = jnp.array(self.idx_j)

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        # Parameterized spacing (Insight 2.1)
        spacing = 1.75 + 0.05 * (self.hex_num > 15)
        candidates = []
        ring_limit = 5
        for q in range(-ring_limit, ring_limit + 1):
            for r in range(-ring_limit, ring_limit + 1):
                if -ring_limit <= -q - r <= ring_limit:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    candidates.append((x*x + y*y, x, y))
        candidates.sort()
        selected = candidates[: self.hex_num]
        centers = np.array([[c[1], c[2]] for c in selected], dtype=np.float64)
        # Scaled jitter (Insight 2.5)
        centers += rng.normal(0, 0.02 * np.sqrt(self.hex_num), size=centers.shape)
        # Aligned start (Insight 2.4)
        angles = np.zeros(self.hex_num, dtype=np.float64)
        return centers, angles

    def improve(self, input_config: tuple[np.ndarray, np.ndarray], seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        max_dist = np.max(np.linalg.norm(centers, axis=1))
        initial_L = max(max_dist + 1.5, 3.0)
        x0 = np.concatenate([centers.flatten(), angles, [initial_L]])
        
        # Deeper schedule (Insight 2.3)
        weights = np.logspace(0, 6, 15)
        margin = 1e-3
        current_x = x0.astype(np.float64)
        
        for w in weights:
            def func(x):
                val, grad = loss_grad(x, self.idx_i, self.idx_j, w, margin)
                return float(val), np.array(grad, dtype=np.float64)
            
            # Bounds: angles in [0, pi/3] for symmetry
            bounds = ([(None, None)] * (2 * self.hex_num) + [(0, np.pi/3.0)] * self.hex_num + [(1.0, 50.0)])
            res = minimize(func, current_x, method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"maxiter": 300, "ftol": 1e-7})
            current_x = res.x
            
        final_centers = current_x[: 2 * self.hex_num].reshape((self.hex_num, 2))
        final_angles = np.mod(current_x[2 * self.hex_num : 3 * self.hex_num], np.pi / 3.0)
        return final_centers, final_angles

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
            if np.linalg.norm(centers[i] - centers[j]) >= 2.0: continue
            axes = np.concatenate([normals[i], normals[j]], axis=0)
            pi_ = verts[i] @ axes.T
            pj_ = verts[j] @ axes.T
            gap = np.maximum(pi_.min(axis=0) - pj_.max(axis=0), pj_.min(axis=0) - pi_.max(axis=0))
            if gap.max() < 1e-7: return True
    return False

def _direct_outer_side(centers, angles):
    verts = _direct_vertices(centers, angles).reshape(-1, 2)
    proj = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + np.pi / 6.0
    dirs = np.stack([np.cos(proj), np.sin(proj)], axis=-1)
    return 2.0 * float(np.max(np.abs(verts @ dirs.T))) / np.sqrt(3.0)

def _direct_solve(hex_num: int, seed: int):
    import time
    started = time.monotonic()
    improver = Improver(hex_num=hex_num, seed=seed)
    best, best_side = None, float("inf")
    for attempt in range(100000):
        r_seed = int(seed) + 9973 * attempt
        try:
            cfg = improver.generate_config(seed=r_seed)
            cfg = improver.improve(cfg, seed=r_seed)
            c, a = cfg
            if not _direct_any_overlap(c, a):
                s = _direct_outer_side(c, a)
                if s < best_side: best, best_side = (c, a), s
        except: pass
        if time.monotonic() - started > 280.0: break
    if best is not None: return best
    return np.stack([2.1 * np.arange(hex_num), np.zeros(hex_num)], axis=-1), np.zeros(hex_num)

class Solver:
    def __init__(self, hex_num=11, seed=0):
        self.hex_num = int(hex_num)
        self.seed = int(seed)
    def solve(self, hex_num, seed=None):
        return _direct_solve(int(hex_num), self.seed if seed is None else int(seed))

def entrypoint():
    return Solver