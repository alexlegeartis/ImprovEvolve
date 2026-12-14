import jax
from jax import jit, value_and_grad, vmap
import jax.numpy as jnp
import numpy as np
import scipy.optimize
import time

# Ensure 64-bit precision for geometric robustness
jax.config.update("jax_enable_x64", True)

@jit
def get_hex_vertices(center, theta, scale):
    """Computes vertices of a regular flat-topped hexagon."""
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
    """SAT-based overlap depth with safety margin."""
    r = 1.0 + margin
    n1, n2 = get_normals(t1), get_normals(t2)
    axes = jnp.concatenate([n1, n2])
    v1, v2 = get_hex_vertices(c1, t1, r), get_hex_vertices(c2, t2, r)
    dots1, dots2 = jnp.dot(v1, axes.T), jnp.dot(v2, axes.T)
    min1, max1 = jnp.min(dots1, axis=0), jnp.max(dots1, axis=0)
    min2, max2 = jnp.min(dots2, axis=0), jnp.max(dots2, axis=0)
    overlaps = jnp.minimum(max1, max2) - jnp.maximum(min1, min2)
    return jax.nn.relu(jnp.min(overlaps))

@jit
def compute_enclosing_L_smooth(centers, angles, alpha):
    """Consistent LSE smoothing for enclosing hexagon side length using all 3 axes."""
    verts = vmap(lambda c, t: get_hex_vertices(c, t, 1.0))(centers, angles).reshape((-1, 2))
    x, y = jnp.abs(verts[:, 0]), jnp.abs(verts[:, 1])
    # Flat-topped hexagon apothem constraints (3 axes of symmetry)
    v1 = y
    v2 = 0.5 * y + (jnp.sqrt(3.0) / 2.0) * x
    v3 = jnp.abs(-0.5 * y + (jnp.sqrt(3.0) / 2.0) * x)
    vals = jnp.concatenate([v1, v2, v3])
    max_apothem = jax.nn.logsumexp(vals * alpha) / alpha
    return max_apothem * 2.0 / jnp.sqrt(3.0)

class Improver:
    def __init__(self, hex_num=11, seed=0):
        self.hex_num = hex_num
        self.seed = seed
        self._compile_functions()

    def _compile_functions(self):
        N = self.hex_num
        idx_i, idx_j = jnp.triu_indices(N, k=1)

        def loss_fn(params_flat, lambdas, rho, alpha, margin):
            centers = params_flat[:2*N].reshape((N, 2))
            angles = params_flat[2*N:]
            L = compute_enclosing_L_smooth(centers, angles, alpha)
            
            def pair_ov(i, j):
                return overlap_amount(centers[i], angles[i], centers[j], angles[j], margin)
            overlaps = vmap(pair_ov)(idx_i, idx_j)
            
            # Augmented Lagrangian with Cubic Penalty (Insight 1.2)
            al_penalty = jnp.sum(lambdas * overlaps + (rho / 2.0) * jnp.square(overlaps) + (rho * 10.0) * jnp.power(overlaps, 3))
            
            # Direct L minimization (Insight 2.4)
            return L + al_penalty

        self.loss_and_grad_fn = jit(value_and_grad(loss_fn))
        self.get_overlaps_fn = jit(lambda c, a, m: vmap(lambda i, j: overlap_amount(c[i], a[i], c[j], a[j], m))(idx_i, idx_j))
        self.calc_L_fn = jit(lambda c, a: compute_enclosing_L_smooth(c, a, 500.0))

    def generate_config(self, seed):
        N = self.hex_num
        rng = np.random.default_rng(seed)
        points = []
        scale_factor = rng.uniform(2.1, 2.4)
        for i in range(-5, 6):
            for j in range(-5, 6):
                x = scale_factor * (i + 0.5 * j)
                y = scale_factor * j * np.sqrt(3) / 2.0
                points.append([x, y])
        points = np.array(points)
        dists = np.linalg.norm(points, axis=1)
        # Add slight jitter to break symmetry
        centers = points[np.argsort(dists + rng.uniform(0, 0.5, len(dists)))[:N]]
        # Restricted rotation range (Insight 1.5)
        return centers, rng.uniform(0, np.pi/3, N)

    def improve(self, config):
        centers, angles = config
        N = self.hex_num
        x = np.concatenate([centers.flatten(), angles.flatten()]).astype(np.float64)
        
        num_pairs = N * (N - 1) // 2
        lambdas = jnp.zeros(num_pairs)
        rho = 20.0
        alpha = 60.0
        best_x, min_L = None, float('inf')

        for outer in range(10): # Increased outer loops (Insight 1.4)
            margin = max(1e-7, 0.02 * (0.6**outer))
            def func(x_in):
                v, g = self.loss_and_grad_fn(jnp.array(x_in), lambdas, rho, alpha, margin)
                return float(v), np.array(g, dtype=np.float64)

            res = scipy.optimize.minimize(func, x, method='L-BFGS-B', jac=True,
                                         options={'maxiter': 250, 'ftol': 1e-9})
            x = res.x
            c_curr, a_curr = x[:2*N].reshape((N, 2)), x[2*N:]
            
            ovs = self.get_overlaps_fn(c_curr, a_curr, 0.0)
            lambdas = jnp.maximum(0, lambdas + rho * ovs)
            rho = min(1e6, rho * 1.8)
            alpha = min(600.0, alpha * 1.4)
            
            if jnp.max(ovs) < 1e-8:
                L_val = float(self.calc_L_fn(c_curr, a_curr))
                if L_val < min_L:
                    min_L, best_x = L_val, x.copy()
            
        final_x = best_x if best_x is not None else x
        return final_x[:2*N].reshape((N, 2)), np.mod(final_x[2*N:], 2*np.pi)

def entrypoint(hex_num: int = 11, seed: int = 0):
    start_time = time.monotonic()
    improver = Improver(hex_num, seed)
    best_config, best_L = None, float('inf')
    
    for attempt in range(40):
        if time.monotonic() - start_time > 265: break
        try:
            init_c, init_a = improver.generate_config(seed + attempt * 10007)
            c, a = improver.improve((init_c, init_a))
            
            ovs = improver.get_overlaps_fn(c, a, 0.0)
            if float(jnp.max(ovs)) < 1e-7:
                L = float(improver.calc_L_fn(c, a))
                if L < best_L:
                    best_L, best_config = L, (c, a)
        except: continue
            
    if best_config is None:
        c = np.stack([2.5 * np.arange(hex_num), np.zeros(hex_num)], axis=-1)
        return c, np.zeros(hex_num)
        
    return best_config