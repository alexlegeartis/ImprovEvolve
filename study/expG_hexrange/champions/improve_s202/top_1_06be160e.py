import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

# Enable 64-bit precision for robust geometric calculations
jax.config.update("jax_enable_x64", True)

"""
ALGORITHM DESCRIPTION:
The optimizer minimizes the side length $L$ of a flat-topped regular hexagon container.
It uses a Multi-Stage Squared Hinge Penalty method.
1.  **Containment**: Uses the analytical support function of a hexagon to find the 
    maximum projection onto container normals, penalizing violations with a squared hinge.
2.  **Overlap**: Uses SAT with a squared hinge penalty to ensure non-overlapping unit hexagons.
3.  **Objective**: Minimizes L directly with a linear pressure term.
4.  **Schedule**: An 8-stage geometric progression of penalty weights (10 to 1e7) 
    with adaptive tolerances (ftol) to balance speed and precision.
"""

@jax.jit
def get_hex_radius_on_axis(theta, axis_angle):
    """Analytical support function: max projection of unit hex onto axis."""
    phi = axis_angle - theta
    # A unit hexagon (r=1) has support h(phi) = cos(mod(phi + pi/6, pi/3) - pi/6)
    return jnp.cos(jnp.mod(phi + jnp.pi/6, jnp.pi/3) - jnp.pi/6)

@jax.jit
def get_unit_hex_verts(center, theta):
    base_angles = jnp.array([0.0, jnp.pi/3, 2*jnp.pi/3, jnp.pi, 4*jnp.pi/3, 5*jnp.pi/3], dtype=jnp.float64)
    return center + jnp.stack([jnp.cos(base_angles + theta), jnp.sin(base_angles + theta)], axis=1)

@jax.jit
def get_hex_normals(theta):
    angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6], dtype=jnp.float64) + theta
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def compute_separation(c1, t1, c2, t2):
    """Computes SAT separation (negative if overlapping)."""
    n1 = get_hex_normals(t1)
    n2 = get_hex_normals(t2)
    axes = jnp.concatenate([n1, n2], axis=0)
    
    # Project centers
    p1 = jnp.dot(axes, c1)
    p2 = jnp.dot(axes, c2)
    center_dist = jnp.abs(p1 - p2)
    
    # Project radii using support function
    axis_angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6, jnp.pi/6, jnp.pi/2, 5*jnp.pi/6])
    # Note: n1 angles are pi/6+t1, n2 are pi/6+t2. We need the absolute axis angles.
    total_angles = jnp.concatenate([jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6]) + t1,
                                    jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6]) + t2])
    
    r1 = jax.vmap(lambda a: get_hex_radius_on_axis(t1, a))(total_angles)
    r2 = jax.vmap(lambda a: get_hex_radius_on_axis(t2, a))(total_angles)
    
    return jnp.max(center_dist - (r1 + r2))

@jax.jit
def loss_function(params, idx_i, idx_j, penalty_weight, overlap_margin):
    N = (params.shape[0] - 1) // 3
    centers = params[: 2 * N].reshape((N, 2))
    thetas = params[2 * N : 3 * N]
    L = params[-1]

    # Container Normals (Flat-topped)
    n_angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6, 7*jnp.pi/6, 3*jnp.pi/2, 11*jnp.pi/6])
    normals = jnp.stack([jnp.cos(n_angles), jnp.sin(n_angles)], axis=1)
    H = L * (jnp.sqrt(3.0) / 2.0)

    # Containment via support function (Insight 1.3)
    def hex_cont_violation(c, t):
        # Max projection of hex onto each container normal
        projs = jnp.dot(normals, c) + jax.vmap(lambda a: get_hex_radius_on_axis(t, a))(n_angles)
        return jnp.maximum(0.0, projs - H)
    
    cont_violations = jax.vmap(hex_cont_violation)(centers, thetas)
    total_cont = jnp.sum(jnp.square(cont_violations))

    # Overlap via SAT (Insight 1.2)
    def pairwise_overlap(i, j):
        sep = compute_separation(centers[i], thetas[i], centers[j], thetas[j])
        return jnp.maximum(0.0, overlap_margin - sep)
    
    overlaps = jax.vmap(pairwise_overlap)(idx_i, idx_j)
    total_overlap = jnp.sum(jnp.square(overlaps))

    return L + penalty_weight * (total_cont + total_overlap)

loss_grad = jax.jit(jax.value_and_grad(loss_function))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = map(jnp.array, np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        spacing = 2.1
        grid = []
        side = 6
        for q in range(-side, side + 1):
            for r in range(-side, side + 1):
                if abs(-q - r) <= side:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    grid.append((x*x + y*y, x, y))
        grid.sort()
        selected = np.array([[c[1], c[2]] for c in grid[:self.hex_num]])
        selected += rng.uniform(-0.1, 0.1, size=selected.shape)
        return selected, rng.uniform(0, 2*jnp.pi, self.hex_num)

    def perturb(self, input_config, intensity, seed=None):
        rng = np.random.RandomState(seed if seed is not None else self.seed)
        c, a = map(np.copy, input_config)
        c += rng.normal(scale=0.2 * intensity, size=c.shape)
        a += rng.normal(scale=0.3 * intensity, size=a.shape)
        if intensity > 1.0 and self.hex_num > 1:
            i, j = rng.choice(self.hex_num, 2, replace=False)
            c[i], c[j] = c[j], c[i]
        return c, a

    def improve(self, input_config, seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        # Insight 2.2: sqrt(N) heuristic for initial L
        L_init = max(float(jnp.sqrt(self.hex_num) * 1.1), 1.0)
        
        x0 = np.concatenate([centers.flatten(), angles, [L_init]]).astype(np.float64)
        margin = 1e-4
        
        # Insight 1.4: 8-Stage Schedule
        weights = np.geomspace(10.0, 1e7, num=8)
        
        for i, w in enumerate(weights):
            # Insight 1.5: Adaptive tolerances
            is_final = (i == len(weights) - 1)
            ftol = 1e-10 if is_final else 1e-6
            maxiter = 400 if is_final else 150
            
            def func(x):
                val, grad = loss_grad(x, self.idx_i, self.idx_j, w, margin)
                return float(val), np.array(grad, dtype=np.float64)

            res = minimize(func, x0, method="L-BFGS-B", jac=True,
                           bounds=[(None, None)]*(2*self.hex_num) + [(None, None)]*self.hex_num + [(1.0, 50.0)],
                           options={"maxiter": maxiter, "ftol": ftol})
            x0 = res.x
        
        return x0[:2*self.hex_num].reshape((self.hex_num, 2)), np.mod(x0[2*self.hex_num:3*self.hex_num], 2*np.pi)

def entrypoint():
    return Improver