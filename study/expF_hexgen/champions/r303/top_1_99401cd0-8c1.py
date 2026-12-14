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
    """Returns inward-facing normals for the flat-topped container (6 directions)."""
    # 30, 90, 150, 210, 270, 330 degrees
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
    """Computes separation distance using SAT. Positive if separated."""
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
    """Calculates Huber-style penetration depth outside the container."""
    verts = get_unit_hex_verts(c, theta)
    normals = get_container_normals()
    H = L * (jnp.sqrt(3.0) / 2.0)
    proj = jnp.dot(verts, normals.T)
    v = jax.nn.relu(proj - H)
    # Huber-style: quadratic for small, linear for large to maintain gradient
    return jnp.sum(jnp.where(v < 0.1, 0.5 * v**2, 0.1 * (v - 0.05)))

@jax.jit
def loss_function(params, idx_i, idx_j, penalty_weight, overlap_margin):
    N = (params.shape[0] - 1) // 3
    centers = params[: 2 * N].reshape((N, 2))
    thetas = params[2 * N : 3 * N]
    L = params[-1]
    cont_v = jax.vmap(containment_violation, in_axes=(0, 0, None))(centers, thetas, L)
    def pairwise_check(i, j):
        sep = compute_separation(centers[i], thetas[i], centers[j], thetas[j])
        v = jax.nn.relu(overlap_margin - sep)
        return jnp.where(v < 0.1, 0.5 * v**2, 0.1 * (v - 0.05))
    overlaps = jax.vmap(pairwise_check)(idx_i, idx_j)
    return L + penalty_weight * (jnp.sum(cont_v) + jnp.sum(overlaps))

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = map(jnp.array, np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        spacing = 2.05 * max(1.0, np.sqrt(self.hex_num / 11.0))
        candidates = []
        ring_limit = int(np.ceil(np.sqrt(self.hex_num))) + 2
        for q in range(-ring_limit, ring_limit + 1):
            for r in range(-ring_limit, ring_limit + 1):
                if abs(q) <= ring_limit and abs(r) <= ring_limit and abs(-q-r) <= ring_limit:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    candidates.append((x*x + y*y, x, y))
        candidates.sort()
        centers = np.array([[c[1], c[2]] for c in candidates[:self.hex_num]], dtype=np.float64)
        # Random initialization to break symmetry
        angles = rng.uniform(0, 2 * np.pi, self.hex_num).astype(np.float64)
        return centers, angles

    def improve(self, input_config: tuple[np.ndarray, np.ndarray], seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        max_dist = np.max(np.linalg.norm(centers, axis=1))
        initial_L = max(max_dist + 1.5, 2.0)
        x0 = np.concatenate([centers.flatten(), angles, [initial_L]]).astype(np.float64)
        
        # Extended penalty schedule for better polishing
        weights = np.logspace(0, 10, num=12)
        margin = 1e-4
        current_x = x0

        for w in weights:
            def func(x):
                val, grad = loss_grad(x, self.idx_i, self.idx_j, w, margin)
                return float(val), np.array(grad, dtype=np.float64)
            
            bounds = [(-50, 50)] * (2 * self.hex_num) + [(None, None)] * self.hex_num + [(1.0, 50.0)]
            res = minimize(func, current_x, method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"maxiter": 800, "ftol": 1e-9, "gtol": 1e-9})
            current_x = res.x

        return current_x[:2*self.hex_num].reshape((self.hex_num, 2)), np.mod(current_x[2*self.hex_num:3*self.hex_num], 2*np.pi)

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
    centers = np.asarray(centers, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(centers[i] - centers[j])) >= 2.0000001: continue
            axes = np.concatenate([normals[i], normals[j]], axis=0)
            pi_, pj_ = verts[i] @ axes.T, verts[j] @ axes.T
            gap = np.maximum(pi_.min(axis=0) - pj_.max(axis=0), pj_.min(axis=0) - pi_.max(axis=0))
            if gap.max() < 1e-9: return True
    return False

def _direct_outer_side(centers, angles):
    verts = _direct_vertices(centers, angles).reshape(-1, 2)
    proj = np.array([[np.sqrt(3)/2.0, 0.5], [0.0, 1.0], [-np.sqrt(3)/2.0, 0.5],
                     [-np.sqrt(3)/2.0, -0.5], [0.0, -1.0], [np.sqrt(3)/2.0, -0.5]])
    # Calculate side length L such that all vertices satisfy proj @ n <= L * sqrt(3)/2
    # This allows the packing to be shifted from (0,0)
    apothems = verts @ proj.T
    h = np.max(apothems)
    return 2.0 * h / np.sqrt(3.0)

def entrypoint(hex_num: int = 11, seed: int = 0):
    import time
    started = time.monotonic()
    improver = Improver(hex_num=hex_num, seed=seed)
    best, best_side = None, float("inf")
    for attempt in range(64):
        s = int(seed) + 9973 * attempt
        try:
            c, a = improver.improve(improver.generate_config(seed=s), seed=s)
            if not _direct_any_overlap(c, a):
                side = _direct_outer_side(c, a)
                if side < best_side: best, best_side = (c, a), side
        except Exception: pass
        if time.monotonic() - started > 250.0: break
    if best is not None: return best
    return np.stack([2.1 * np.arange(hex_num), np.zeros(hex_num)], axis=-1), np.zeros(hex_num)