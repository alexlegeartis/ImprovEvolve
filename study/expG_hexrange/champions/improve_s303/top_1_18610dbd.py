import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

# Enable 64-bit precision for robust geometric calculations
jax.config.update("jax_enable_x64", True)

"""
ALGORITHM DESCRIPTION:
The optimizer minimizes the squared side length L^2 of a flat-topped regular hexagon container.
It treats L as an explicit decision variable alongside hexagon centers and rotations.
Constraints (non-overlap and containment) are enforced via a squared-hinge penalty 
function optimized through a smooth log-space weight schedule (Continuation Method).
Overlap detection uses the Separating Axis Theorem (SAT) optimized for hexagonal symmetry.
"""

@jax.jit
def get_unit_hex_verts(center, theta):
    base_angles = jnp.array([0.0, jnp.pi/3, 2*jnp.pi/3, jnp.pi, 4*jnp.pi/3, 5*jnp.pi/3], dtype=jnp.float64)
    angles = base_angles + theta
    return center + jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def get_hex_normals(theta):
    # Only 3 axes needed due to hexagonal symmetry
    angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6], dtype=jnp.float64) + theta
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)

@jax.jit
def compute_separation(c1, t1, c2, t2):
    v1 = get_unit_hex_verts(c1, t1)
    v2 = get_unit_hex_verts(c2, t2)
    # 3 axes from each hex = 6 total axes
    axes = jnp.concatenate([get_hex_normals(t1), get_hex_normals(t2)], axis=0)
    p1 = jnp.dot(v1, axes.T)
    p2 = jnp.dot(v2, axes.T)
    gaps = jnp.maximum(jnp.min(p1, axis=0) - jnp.max(p2, axis=0), jnp.min(p2, axis=0) - jnp.max(p1, axis=0))
    return jnp.max(gaps)

@jax.jit
def containment_violation(c, theta, L):
    verts = get_unit_hex_verts(c, theta)
    # Flat-topped container normals
    n_angles = jnp.array([jnp.pi/6, jnp.pi/2, 5*jnp.pi/6, 7*jnp.pi/6, 3*jnp.pi/2, 11*jnp.pi/6])
    normals = jnp.stack([jnp.cos(n_angles), jnp.sin(n_angles)], axis=1)
    H = L * (jnp.sqrt(3.0) / 2.0)
    proj = jnp.dot(verts, normals.T)
    return jnp.sum(jax.nn.relu(proj - H)**2)

@jax.jit
def loss_fn(params, idx_i, idx_j, w_penalty):
    N = (params.shape[0] - 1) // 3
    centers = params[:2*N].reshape((N, 2))
    angles = params[2*N:3*N]
    L = params[-1]
    
    cont_v = jnp.sum(jax.vmap(containment_violation, in_axes=(0, 0, None))(centers, angles, L))
    
    def pair_sep(i, j):
        sep = compute_separation(centers[i], angles[i], centers[j], angles[j])
        return jax.nn.relu(-sep + 0.001)**2
    
    overlap_v = jnp.sum(jax.vmap(pair_sep)(idx_i, idx_j))
    # Using L**2 for stronger gradient signal (Insight 2.1)
    return L**2 + w_penalty * (cont_v + overlap_v)

grad_fn = jax.jit(jax.value_and_grad(loss_fn))

class Improver:
    def __init__(self, hex_num=11, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        self.idx_i, self.idx_j = jnp.array(np.triu_indices(hex_num, k=1))

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        N = self.hex_num
        
        def get_spiral():
            spacing = 2.05
            coords, visited, queue = [], {(0, 0)}, [(0, 0)]
            dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
            while len(coords) < N:
                curr = queue.pop(0)
                coords.append(curr)
                for dq, dr in dirs:
                    nxt = (curr[0]+dq, curr[1]+dr)
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            c = np.array([[spacing * (p[0] + p[1]/2.0), spacing * (np.sqrt(3)/2.0) * p[1]] for p in coords])
            # High-symmetry angle initialization (Insight 1.5)
            a = rng.choice([0.0, np.pi/6.0], N)
            return c, a

        centers, angles = get_spiral()
        return centers, angles

    def perturb(self, input_config: tuple[np.ndarray, np.ndarray], intensity: float, seed=None) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        centers, angles = [arr.copy() for arr in input_config]
        N = self.hex_num
        
        centers += rng.normal(0, 0.1 * intensity, size=centers.shape)
        angles += rng.normal(0, 0.05 * intensity, size=N)
        
        if intensity > 1.0:
            i, j = rng.choice(N, 2, replace=False)
            centers[[i, j]] = centers[[j, i]]
        return centers, angles

    def improve(self, input_config: tuple[np.ndarray, np.ndarray], seed=None) -> tuple[np.ndarray, np.ndarray]:
        centers, angles = input_config
        N = self.hex_num
        L_init = np.max(np.linalg.norm(centers, axis=1)) + 1.5
        x = np.concatenate([centers.flatten(), angles, [L_init]]).astype(np.float64)
        
        # Smoother continuation schedule (Insight 2.3)
        weights = np.logspace(1, 7, num=6)
        
        for w in weights:
            def f(x_in):
                val, grad = grad_fn(jnp.array(x_in), self.idx_i, self.idx_j, w)
                return float(val), np.array(grad, dtype=np.float64)
            
            res = minimize(f, x, method='L-BFGS-B', jac=True, 
                           options={'maxiter': 400, 'ftol': 1e-8})
            x = res.x
            
        return x[:2*N].reshape((N, 2)), np.mod(x[2*N:3*N], 2*np.pi)

def entrypoint():
    return Improver