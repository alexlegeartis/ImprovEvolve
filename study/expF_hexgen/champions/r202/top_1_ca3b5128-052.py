import jax
from jax import jit, value_and_grad, vmap
import jax.numpy as jnp
import numpy as np
import scipy.optimize

# Ensure 64-bit precision for geometric robustness
jax.config.update("jax_enable_x64", True)

@jit
def get_hex_vertices(center, theta, scale):
    """Computes vertices of a regular hexagon with circumradius `scale`."""
    angles = theta + jnp.array([0.0, jnp.pi / 3, 2 * jnp.pi / 3, jnp.pi, 4 * jnp.pi / 3, 5 * jnp.pi / 3])
    vx = scale * jnp.cos(angles)
    vy = scale * jnp.sin(angles)
    return center + jnp.stack([vx, vy], axis=1)

@jit
def get_normals(theta):
    """Returns the 3 unique unit normal vectors for a regular hexagon."""
    angles = theta + jnp.array([jnp.pi / 6, jnp.pi / 2, 5 * jnp.pi / 6])
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jit
def overlap_amount(c1, t1, c2, t2, margin):
    """SAT-based overlap with margin."""
    r = 1.0 + margin
    n1, n2 = get_normals(t1), get_normals(t2)
    axes = jnp.concatenate([n1, n2])
    v1, v2 = get_hex_vertices(c1, t1, r), get_hex_vertices(c2, t2, r)
    dots1, dots2 = jnp.dot(v1, axes.T), jnp.dot(v2, axes.T)
    overlaps = jnp.minimum(jnp.max(dots1, axis=0), jnp.max(dots2, axis=0)) - \
               jnp.maximum(jnp.min(dots1, axis=0), jnp.min(dots2, axis=0))
    return jax.nn.relu(jnp.min(overlaps))

@jit
def compute_total_overlap(centers, angles, margin):
    N = centers.shape[0]
    matrix = vmap(lambda c1, t1: vmap(lambda c2, t2: overlap_amount(c1, t1, c2, t2, margin))(centers, angles))(centers, angles)
    mask = jnp.triu(jnp.ones((N, N)), k=1)
    return jnp.sum(matrix * mask)

@jit
def get_boundary_violations(centers, angles, L):
    """Smooth boundary violation using Log-Sum-Exp for flat-topped container."""
    verts = vmap(lambda c, t: get_hex_vertices(c, t, 1.0))(centers, angles).reshape((-1, 2))
    x, y = jnp.abs(verts[:, 0]), jnp.abs(verts[:, 1])
    # Flat-topped metric: max(y, (y + sqrt(3)x)/2) <= L * sqrt(3)/2
    apothem_target = L * jnp.sqrt(3.0) / 2.0
    val1 = y
    val2 = (y + jnp.sqrt(3.0) * x) / 2.0
    
    # Smooth max of vertices to find the most violating points
    k = 20.0
    combined = jnp.stack([val1, val2], axis=-1)
    # req_apothem for each vertex
    v_apothem = (1.0/k) * jax.scipy.special.logsumexp(k * combined, axis=-1)
    violations = jax.nn.relu(v_apothem - apothem_target)
    return jnp.sum(violations**2 + 1e2 * violations**4)

@jit
def compute_exact_L(centers, angles):
    verts = vmap(lambda c, t: get_hex_vertices(c, t, 1.0))(centers, angles).reshape((-1, 2))
    x, y = jnp.abs(verts[:, 0]), jnp.abs(verts[:, 1])
    max_apothem = jnp.max(jnp.maximum(y, (y + jnp.sqrt(3) * x) / 2.0))
    return max_apothem * 2.0 / jnp.sqrt(3.0)

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self._compile_functions()

    def _compile_functions(self):
        N = self.hex_num
        def loss_fn(params_flat, w_ov, w_cn, margin):
            centers = params_flat[: 2 * N].reshape((N, 2))
            angles = params_flat[2 * N : 3 * N]
            L = params_flat[3 * N]
            ov = compute_total_overlap(centers, angles, margin)
            cn = get_boundary_violations(centers, angles, L)
            # High-power polynomial penalty for overlap robustness (Insight 1.2)
            penalty_ov = w_ov * (ov**2 + 1e3 * ov**4)
            return L + penalty_ov + w_cn * cn

        self.loss_and_grad_fn = jit(value_and_grad(loss_fn))
        self.check_overlap_fn = jit(lambda c, a: compute_total_overlap(c, a, 0.0))
        self.calc_L_fn = jit(compute_exact_L)

    def generate_config(self, seed=None) -> np.ndarray:
        N = self.hex_num
        rng = np.random.default_rng(seed)
        # Randomized spiral spacing (Insight 1.4)
        spacing = rng.uniform(1.1, 1.4)
        queue, visited, coords = [(0, 0)], {(0, 0)}, []
        dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
        while len(coords) < N:
            q, r = queue.pop(0)
            coords.append((q, r))
            rng.shuffle(dirs)
            for dq, dr in dirs:
                if (q+dq, r+dr) not in visited:
                    visited.add((q+dq, r+dr)); queue.append((q+dq, r+dr))
        centers = np.array([[spacing * np.sqrt(3) * (q + r/2.0), spacing * 1.5 * r] for q, r in coords])
        centers -= np.mean(centers, axis=0)
        angles = rng.uniform(0, 2 * np.pi, size=N)
        L_init = self.calc_L_fn(jnp.array(centers), jnp.array(angles))
        return np.concatenate([centers.flatten(), angles.flatten(), [float(L_init)]])

    def improve(self, x_init) -> tuple[np.ndarray, np.ndarray]:
        N = self.hex_num
        x = x_init.copy()
        best_valid_x, min_L_valid = None, float("inf")
        w_ov, w_cn, margin = 100.0, 100.0, 1e-3

        for stage in range(5):
            def func(x_in):
                v, g = self.loss_and_grad_fn(jnp.array(x_in), w_ov, w_cn, margin)
                return float(v), np.array(g, dtype=np.float64)

            res = scipy.optimize.minimize(func, x, method="L-BFGS-B", jac=True,
                                          options={"maxiter": 1000, "ftol": 1e-9})
            x = res.x
            c_curr, a_curr = x[: 2 * N].reshape((N, 2)), x[2 * N : 3 * N]
            ov_val = float(self.check_overlap_fn(c_curr, a_curr))
            
            if ov_val < 1e-7:
                L_val = float(self.calc_L_fn(c_curr, a_curr))
                if L_val < min_L_valid:
                    min_L_valid, best_valid_x = L_val, x.copy()
                margin = max(1e-8, margin / 10.0)
            else:
                w_ov *= 5.0
            w_cn *= 2.0
        
        x_f = best_valid_x if best_valid_x is not None else x
        return x_f[: 2 * N].reshape((N, 2)), x_f[2 * N : 3 * N]

def entrypoint(hex_num: int = 11, seed: int = 0):
    import time
    started = time.monotonic()
    improver = Improver(hex_num=hex_num, seed=seed)
    best, best_side = None, float("inf")
    for attempt in range(64):
        try:
            x_init = improver.generate_config(seed + attempt * 9973)
            c, a = improver.improve(x_init)
            if float(improver.check_overlap_fn(c, a)) < 1e-7:
                side = float(improver.calc_L_fn(c, a))
                if side < best_side:
                    best, best_side = (c, a), side
        except: pass
        if time.monotonic() - started > 240.0: break
    if best is not None: return best
    return np.stack([2.1*np.arange(hex_num), np.zeros(hex_num)], 1), np.zeros(hex_num)