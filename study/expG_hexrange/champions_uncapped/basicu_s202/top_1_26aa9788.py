# MANUAL PATCH (2026-07-18, uncapped-budget probe): evolved self-deadline ~21-22 s
# raised to 280.0 s and attempt caps unbounded; NO other change vs champions/basic_s202.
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
    min1, max1 = jnp.min(p1, axis=0), jnp.max(p1, axis=0)
    min2, max2 = jnp.min(p2, axis=0), jnp.max(p2, axis=0)
    gaps = jnp.maximum(min1 - max2, min2 - max1)
    return jnp.max(gaps)

@jax.jit
def containment_violation(c, theta, L):
    """Calculates squared penetration depth outside the container."""
    verts = get_unit_hex_verts(c, theta)
    normals = get_container_normals()
    # Apothem of enclosing hexagon
    H = L * (jnp.sqrt(3.0) / 2.0)
    proj = jnp.dot(verts, normals.T)
    diff = proj - H
    return jnp.sum(jax.nn.relu(diff) ** 2)

@jax.jit
def loss_function(params, idx_i, idx_j, penalty_weight, overlap_margin):
    N = (params.shape[0] - 1) // 3
    centers = params[: 2 * N].reshape((N, 2))
    thetas = params[2 * N : 3 * N]
    L = params[-1]

    cont_v = jax.vmap(containment_violation, in_axes=(0, 0, None))(centers, thetas, L)
    total_cont = jnp.sum(cont_v)

    def pairwise_check(i, j):
        sep = compute_separation(centers[i], thetas[i], centers[j], thetas[j])
        return jax.nn.relu(overlap_margin - sep) ** 2

    overlaps = jax.vmap(pairwise_check)(idx_i, idx_j)
    total_overlap = jnp.sum(overlaps)

    # Precision Optimization: Scale penalty by 1/N to keep gradient relative to log(L) consistent
    return jnp.log(L) + (penalty_weight / N) * (total_cont + total_overlap)

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = map(jnp.array, np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        # Precision Optimization: Use a slightly contracted lattice (0.95 factor) to speed up packing
        spacing = 1.732051 * 0.95
        candidates = []
        ring_limit = 5
        for q in range(-ring_limit, ring_limit + 1):
            for r in range(-ring_limit, ring_limit + 1):
                if -ring_limit <= -q - r <= ring_limit:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    candidates.append((x*x + y*y, x, y))
        candidates.sort(key=lambda k: k[0])
        selected = candidates[: self.hex_num]
        centers = np.array([[c[1], c[2]] for c in selected], dtype=np.float64)
        # Initialization Bias: Use full rotation range to escape suboptimal alignments
        angles = rng.uniform(0.0, 2 * np.pi / 6, size=self.hex_num)
        return centers, angles

    def perturb(self, input_config: tuple[np.ndarray, np.ndarray], intensity: float, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        centers, angles = input_config
        centers, angles = centers.copy(), angles.copy()
        scale = 0.05 * intensity
        centers += rng.normal(scale=scale, size=centers.shape)
        angles += rng.normal(scale=scale * 0.1, size=angles.shape)
        if intensity > 1.0 and self.hex_num > 1:
            i, j = rng.choice(self.hex_num, 2, replace=False)
            centers[i], centers[j] = centers[j], centers[i]
        return centers, angles

    def improve(self, input_config: tuple[np.ndarray, np.ndarray], seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        max_dist = np.max(np.linalg.norm(centers, axis=1))
        initial_L = max(max_dist + 1.1, 2.0)
        x0 = np.concatenate([centers.flatten(), angles, [initial_L]])
        # Penalty Annealing Tuning: Expanded schedule for smoother convergence
        weights = [0.1, 10.0, 1000.0, 1e5, 1e7, 1e9]
        margin = 1e-4
        current_x = x0.astype(np.float64)
        for w in weights:
            def func(x):
                val, grad = loss_grad(x, self.idx_i, self.idx_j, w, margin)
                return float(val), np.array(grad, dtype=np.float64)
            bounds = [(-50, 50)] * (2 * self.hex_num) + [(None, None)] * self.hex_num + [(1.0, 50.0)]
            res = minimize(func, current_x, method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"maxiter": 800, "ftol": 1e-8})
            if res.success or w < 1e4:
                current_x = res.x
        final_centers = current_x[: 2 * self.hex_num].reshape((self.hex_num, 2))
        final_angles = np.mod(current_x[2 * self.hex_num : 3 * self.hex_num], 2 * np.pi)
        return final_centers, final_angles

_DIRECT_IMPROVER_CLS = Improver
_DIRECT_TIME_BUDGET_S = 280.0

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
            pi_, pj_ = verts[i] @ axes.T, verts[j] @ axes.T
            gap = np.maximum(pi_.min(axis=0) - pj_.max(axis=0), pj_.min(axis=0) - pi_.max(axis=0))
            if gap.max() < 1e-8: return True
    return False

def _direct_outer_side(centers, angles):
    verts = _direct_vertices(centers, angles).reshape(-1, 2)
    proj = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + np.pi / 6.0
    dirs = np.stack([np.cos(proj), np.sin(proj)], axis=-1)
    return 2.0 * float(np.max(np.abs(verts @ dirs.T))) / np.sqrt(3.0)

def _direct_solve(hex_num: int, seed: int):
    import time
    start = time.monotonic()
    imp = _DIRECT_IMPROVER_CLS(hex_num, seed)
    best_cfg, best_L = None, float('inf')
    for i in range(100000):
        if time.monotonic() - start > _DIRECT_TIME_BUDGET_S: break
        try:
            cfg = imp.generate_config(seed + i * 1000)
            if i > 0: cfg = imp.perturb(best_cfg if best_cfg else cfg, i * 0.5, seed + i)
            res = imp.improve(cfg, seed + i)
            if not _direct_any_overlap(*res):
                L = _direct_outer_side(*res)
                if L < best_L: best_cfg, best_L = res, L
        except: continue
    if best_cfg is None:
        return np.stack([2.001 * np.arange(hex_num), np.zeros(hex_num)], axis=-1), np.zeros(hex_num)
    return best_cfg

class Solver:
    def __init__(self, hex_num=11, seed=0):
        self.hex_num, self.seed = int(hex_num), int(seed)
    def solve(self, hex_num, seed=None):
        return _direct_solve(int(hex_num), self.seed if seed is None else int(seed))

def entrypoint():
    return Solver