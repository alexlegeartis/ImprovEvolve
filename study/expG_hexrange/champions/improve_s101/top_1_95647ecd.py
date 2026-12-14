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

    overlaps = jax.vmap(pairwise_check)(idx_i, idx_j)
    # Use log(L) to balance objective vs penalty scales
    return jnp.log(L) + penalty_weight * (jnp.sum(cont_v) + jnp.sum(overlaps))

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = map(jnp.array, np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        spacing = 2.0 + (0.1 / np.sqrt(self.hex_num))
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
        # Symmetry-aware initialization
        angles = rng.choice([0.0, np.pi / 3.0], size=self.hex_num)
        return centers, angles

    def perturb(self, input_config: tuple[np.ndarray, np.ndarray], intensity: float, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        centers, angles = input_config
        centers, angles = centers.copy(), angles.copy()
        scale = 0.1 * intensity
        centers += rng.normal(scale=scale, size=centers.shape)
        angles += rng.normal(scale=scale * np.pi, size=angles.shape)
        if intensity > 1.0:
            for _ in range(int(np.ceil(intensity))):
                i, j = rng.choice(self.hex_num, 2, replace=False)
                centers[i], centers[j] = centers[j], centers[i]
                angles[i] = rng.choice([0.0, np.pi/3.0])
        return centers, angles

    def improve(self, input_config: tuple[np.ndarray, np.ndarray], seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        N = self.hex_num
        # Compressing weights to 3 stages to save time budget (Insight 2.1)
        weights = [1e2, 1e5, 1e8]
        margin = 1e-4
        
        # Initial L estimate
        max_dist = np.max(np.linalg.norm(centers, axis=1))
        initial_L = max(max_dist + 1.1, 2.0)
        current_x = np.concatenate([centers.flatten(), angles, [initial_L]]).astype(np.float64)

        def objective(x, w):
            v, g = loss_grad(x, self.idx_i, self.idx_j, w, margin)
            return float(v), np.array(g, dtype=np.float64)

        bounds = [(-20, 20)] * (2 * N) + [(None, None)] * N + [(1.0, 30.0)]

        for w in weights:
            res = minimize(objective, current_x, args=(w,), method="L-BFGS-B", jac=True,
                           bounds=bounds, options={"maxiter": 1000, "ftol": 1e-7})
            current_x = res.x

        return current_x[:2*N].reshape((N, 2)), np.mod(current_x[2*N:3*N], 2*np.pi)

def entrypoint():
    return Improver