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
    """Computes separation distance using SAT. Positive=separated, Negative=overlap."""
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
    H = L * (jnp.sqrt(3.0) / 2.0)
    proj = jnp.dot(verts, normals.T)
    return jnp.sum(jax.nn.relu(proj - H) ** 2)

@jax.jit
def loss_function(params, idx_i, idx_j, penalty_weight, overlap_margin):
    """params: [cx0, cy0, ..., theta0, ..., L]"""
    N = (params.shape[0] - 1) // 3
    centers = params[: 2 * N].reshape((N, 2))
    thetas = params[2 * N : 3 * N]
    L = params[-1]
    cont_v = jax.vmap(containment_violation, in_axes=(0, 0, None))(centers, thetas, L)
    def pairwise_check(i, j):
        sep = compute_separation(centers[i], thetas[i], centers[j], thetas[j])
        return jax.nn.relu(overlap_margin - sep) ** 2
    total_overlap = jnp.sum(jax.vmap(pairwise_check)(idx_i, idx_j))
    return L + penalty_weight * (jnp.sum(cont_v) + total_overlap)

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = np.triu_indices(hex_num, k=1)
        self.idx_i, self.idx_j = jnp.array(self.idx_i), jnp.array(self.idx_j)

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        spacing = 1.98  # Insight 2.4: Tighten initialization
        candidates = []
        for q in range(-5, 6):
            for r in range(-5, 6):
                if -5 <= -q - r <= 5:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    candidates.append((x*x + y*y, x, y))
        candidates.sort()
        selected = candidates[: self.hex_num]
        centers = np.array([[c[1], c[2]] for c in selected], dtype=np.float64)
        # Insight 2.3: Jittered discrete angles
        angles = rng.choice([0.0, np.pi / 6.0], size=self.hex_num)
        angles += rng.uniform(-0.05, 0.05, size=self.hex_num)
        return centers, angles

    def perturb(self, input_config, intensity, seed=None):
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        centers, angles = [c.copy() for c in input_config]
        scale = 0.05 * intensity
        centers += rng.normal(scale=scale, size=centers.shape)
        angles += rng.normal(scale=scale * np.pi, size=angles.shape)
        if intensity > 1.0 and self.hex_num > 1:
            for _ in range(int(np.ceil(intensity / 2.0))):
                i, j = rng.choice(self.hex_num, 2, replace=False)
                centers[i], centers[j] = centers[j], centers[i]
        return centers, angles

    def improve(self, input_config, seed=None):
        centers, angles = input_config
        initial_L = max(np.max(np.linalg.norm(centers, axis=1)) + 1.5, 3.0)
        current_x = np.concatenate([centers.flatten(), angles, [initial_L]]).astype(np.float64)
        
        # Insight 2.1: Dual annealing schedule for weights and margins
        weights = [10.0, 1000.0, 1e5, 1e7, 1e9, 1e11]
        margins = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 0.0]
        
        for w, m in zip(weights, margins):
            def func(x):
                val, grad = loss_grad(x, self.idx_i, self.idx_j, w, m)
                return float(val), np.array(grad, dtype=np.float64)
            res = minimize(func, current_x, method="L-BFGS-B", jac=True,
                           bounds=[(-50,50)]*(2*self.hex_num) + [(None,None)]*self.hex_num + [(1.0,50.0)],
                           options={"maxiter": 2000, "ftol": 1e-8, "gtol": 1e-8})
            current_x = res.x
        return current_x[: 2 * self.hex_num].reshape((self.hex_num, 2)), np.mod(current_x[2 * self.hex_num : 3 * self.hex_num], 2 * np.pi)

def entrypoint(hex_num: int = 11, seed: int = 0):
    import time
    started = time.monotonic()
    improver = Improver(hex_num=hex_num, seed=seed)
    best, best_side = None, float("inf")
    
    def _get_side(c, a):
        offs = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        t = np.asarray(a, dtype=float)[:, None] + offs[None, :]
        v = (np.asarray(c, dtype=float)[:, None, :] + np.stack([np.cos(t), np.sin(t)], axis=-1)).reshape(-1, 2)
        p = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + np.pi / 6.0
        d = np.stack([np.cos(p), np.sin(p)], axis=-1)
        return 2.0 * float(np.max(np.abs(v @ d.T))) / np.sqrt(3.0)

    def _check_overlap(c, a):
        n = len(c)
        offs = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        t_v = np.asarray(a, dtype=float)[:, None] + offs[None, :]
        v = np.asarray(c, dtype=float)[:, None, :] + np.stack([np.cos(t_v), np.sin(t_v)], axis=-1)
        no = np.array([np.pi / 6.0, np.pi / 2.0, 5.0 * np.pi / 6.0])
        t_n = np.asarray(a, dtype=float)[:, None] + no[None, :]
        norms = np.stack([np.cos(t_n), np.sin(t_n)], axis=-1)
        for i in range(n):
            for j in range(i + 1, n):
                if np.hypot(*(c[i] - c[j])) >= 2.0000001: continue
                axes = np.concatenate([norms[i], norms[j]], axis=0)
                pi_, pj_ = v[i] @ axes.T, v[j] @ axes.T
                if np.maximum(pi_.min(0) - pj_.max(0), pj_.min(0) - pi_.max(0)).max() < 1e-8: return True
        return False

    for attempt in range(64):
        r_seed = int(seed) + 9973 * attempt
        try:
            cfg = improver.generate_config(seed=r_seed)
            if attempt > 0: cfg = improver.perturb(cfg, intensity=attempt % 5, seed=r_seed)
            cfg = improver.improve(cfg, seed=r_seed)
            if not _check_overlap(*cfg):
                side = _get_side(*cfg)
                if side < best_side: best, best_side = cfg, side
        except Exception: pass
        if time.monotonic() - started > 240.0: break
    if best is not None: return best
    return np.stack([2.1 * np.arange(hex_num), np.zeros(hex_num)], 1), np.zeros(hex_num)