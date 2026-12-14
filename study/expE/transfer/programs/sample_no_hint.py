import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

@jax.jit
def get_unit_hex_verts(center, theta):
    # Regular hexagon vertices, circumradius 1.0
    base_angles = jnp.array([0.0, jnp.pi/3, 2*jnp.pi/3, jnp.pi, 4*jnp.pi/3, 5*jnp.pi/3], dtype=jnp.float64)
    angles = base_angles + theta
    return center + jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def get_container_normals():
    # Normals for flat-topped enclosing hexagon (face-centered directions)
    angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6, 7*jnp.pi/6, 3*jnp.pi/2, 11*jnp.pi/6], dtype=jnp.float64)
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def compute_separation(c1, theta1, c2, theta2):
    v1 = get_unit_hex_verts(c1, theta1)
    v2 = get_unit_hex_verts(c2, theta2)
    # The separation axes for two hexagons are the normals of their edges
    axes_angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6], dtype=jnp.float64)
    n1 = jnp.stack([jnp.cos(axes_angles + theta1), jnp.sin(axes_angles + theta1)], axis=1)
    n2 = jnp.stack([jnp.cos(axes_angles + theta2), jnp.sin(axes_angles + theta2)], axis=1)
    axes = jnp.concatenate([n1, n2], axis=0)
    p1 = jnp.dot(v1, axes.T)
    p2 = jnp.dot(v2, axes.T)
    gaps = jnp.maximum(jnp.min(p1, axis=0) - jnp.max(p2, axis=0), jnp.min(p2, axis=0) - jnp.max(p1, axis=0))
    return jnp.max(gaps)

@jax.jit
def objective_fn(params, idx_i, idx_j, weight_cont, weight_ov, margin):
    N = (len(params) - 1) // 3
    centers = params[:2*N].reshape((N, 2))
    thetas = params[2*N:3*N]
    L = params[-1]
    
    # Flat-topped container containment
    # Distance to flat side is L * cos(30) = L * sqrt(3)/2
    H = L * (jnp.sqrt(3.0) / 2.0)
    normals = get_container_normals()
    
    def hex_cont(c, t):
        v = get_unit_hex_verts(c, t)
        # Penalize vertices outside the boundary
        return jnp.sum(jax.nn.relu(jnp.dot(v, normals.T) - H)**2)
    
    total_cont = jnp.sum(jax.vmap(hex_cont)(centers, thetas))

    def hex_ov(i, j):
        sep = compute_separation(centers[i], thetas[i], centers[j], thetas[j])
        return jax.nn.relu(margin - sep)**2

    total_ov = jnp.sum(jax.vmap(hex_ov)(idx_i, idx_j))
    
    # Square L to improve gradient signal near the optimum (Insight 1)
    return L**2 + weight_cont * total_cont + weight_ov * total_ov

_grad_jit = jax.jit(jax.value_and_grad(objective_fn))

class Improver:
    def __init__(self, hex_num=26, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = map(jnp.array, np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        # Spiral initialization for better packing density (Insight 2)
        indices = np.arange(self.hex_num)
        phi = indices * (np.pi * (3.0 - np.sqrt(5.0)))  # golden angle
        r = np.sqrt(indices) * 1.8
        x = r * np.cos(phi)
        y = r * np.sin(phi)
        centers = np.stack([x, y], axis=1)
        angles = rng.uniform(0, np.pi/3, self.hex_num)
        return centers, angles

    def perturb(self, input_config, intensity, seed=None):
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        c, a = map(np.copy, input_config)
        if intensity > 1.0:
            # Shuffle positions
            idx = rng.permutation(self.hex_num)
            c = c[idx]
            a = a[idx]
        
        c += rng.normal(0, 0.1 * intensity, c.shape)
        a += rng.normal(0, 0.05 * intensity, a.shape)
        return c, np.mod(a, np.pi/3)

    def improve(self, input_config, seed=None):
        centers, angles = input_config
        L_est = np.max(np.linalg.norm(centers, axis=1)) + 1.0
        x = np.concatenate([centers.flatten(), angles, [L_est]]).astype(np.float64)
        
        # Stages of increasing penalty hardness
        stages = [
            {'w_cont': 1e3, 'w_ov': 1e3, 'margin': 1e-3, 'maxiter': 400},
            {'w_cont': 1e6, 'w_ov': 1e6, 'margin': 1e-5, 'maxiter': 600},
            {'w_cont': 1e9, 'w_ov': 1e8, 'margin': 0.0, 'maxiter': 800}
        ]

        # Multi-start logic to escape local minima (Insight 4)
        best_x = x
        best_val = np.inf
        
        for attempt in range(2):
            curr_x = x if attempt == 0 else np.concatenate([self.perturb(input_config, 0.5, seed=attempt)[0].flatten(), 
                                                           self.perturb(input_config, 0.5, seed=attempt)[1], [L_est]])
            for st in stages:
                res = minimize(
                    lambda p: tuple(map(np.array, _grad_jit(p, self.idx_i, self.idx_j, st['w_cont'], st['w_ov'], st['margin']))),
                    curr_x, method='L-BFGS-B', jac=True,
                    bounds=[(-15, 15)]*(2*self.hex_num) + [(0.0, np.pi/3)]*self.hex_num + [(1.0, 15.0)],
                    options={'maxiter': st['maxiter'], 'ftol': 1e-9}
                )
                curr_x = res.x
            
            # Evaluate current candidate (primary objective L)
            if curr_x[-1] < best_val:
                best_val = curr_x[-1]
                best_x = curr_x

        final_centers = best_x[:2*self.hex_num].reshape((self.hex_num, 2))
        final_angles = np.mod(best_x[2*self.hex_num:3*self.hex_num], 2*np.pi)
        return final_centers, final_angles

def entrypoint():
    return Improver