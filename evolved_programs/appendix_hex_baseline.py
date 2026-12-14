import numpy as np
import jax
import jax.numpy as jnp
import optax

def entrypoint(hex_num=11, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """""
    Algorithm: Gradient-based packing optimization with SAT for non-overlap
    and explicit projection constraints for a flat-topped enclosing hexagon.
    L is the side length (and circumradius) of the container.
    """""
    jax.config.update("jax_enable_x64", True)

    # Flat-topped container normals at 30, 90, 150, 210, 270, 330 degrees
    cont_angles = jnp.deg2rad(jnp.array([30, 90, 150, 210, 270, 330]))
    container_normals = jnp.stack([jnp.cos(cont_angles), jnp.sin(cont_angles)], axis=1)

    # Unit hexagon local geometry
    unit_angles = jnp.arange(6) * (jnp.pi / 3.0)
    unit_verts_local = jnp.stack([jnp.cos(unit_angles), jnp.sin(unit_angles)], axis=1)
    sat_axes_local = jnp.array([0, jnp.pi/3, 2*jnp.pi/3]) + jnp.pi/6  # Midpoints of edges

    def get_world_data(centers, angles):
        c, s = jnp.cos(angles), jnp.sin(angles)
        rot = jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)
        verts = jnp.einsum('nij,kj->nki', rot, unit_verts_local) + centers[:, None, :]
        axes_angles = angles[:, None] + sat_axes_local[None, :]
        axes = jnp.stack([jnp.cos(axes_angles), jnp.sin(axes_angles)], axis=2)
        return verts, axes

    def containment_loss(verts, L):
        # For flat-topped hexagon with side L, apothem is L * cos(30 deg)
        h = L * jnp.cos(jnp.pi / 6.0)
        # Projections of unit hexagon vertices onto container normals must be <= h
        projections = jnp.dot(verts.reshape(-1, 2), container_normals.T)
        return jnp.sum(jax.nn.relu(projections - h)**2)

    def overlap_loss(verts, axes_all):
        N = verts.shape[0]
        idx_i, idx_j = jnp.triu_indices(N, 1)
        
        def pair_penalty(i, j):
            v_i, v_j = verts[i], verts[j]
            axes = jnp.concatenate([axes_all[i], axes_all[j]], axis=0)
            p_i = jnp.dot(v_i, axes.T)
            p_j = jnp.dot(v_j, axes.T)
            gaps = jnp.maximum(jnp.min(p_j, axis=0) - jnp.max(p_i, axis=0), 
                               jnp.min(p_i, axis=0) - jnp.max(p_j, axis=0))
            return jax.nn.relu(-jnp.max(gaps) + 1e-9)**2

        return jnp.sum(jax.vmap(pair_penalty)(idx_i, idx_j))

    def optimize_instance(sub_key):
        total_steps = 22000
        # LLM-EDIT: total_steps = 30000
        k1, k2, k3 = jax.random.split(sub_key, 3)
        
        # Insight: Expanded range based on expected L ~ 4.0
        centers = jax.random.uniform(k1, (hex_num, 2), minval=-3.5, maxval=3.5)
        # LLM_EDIT: centers = jax.random.uniform(k1, (hex_num, 2), minval=-3.0, maxval=3.0)
        init_angles = jax.random.uniform(k2, (hex_num,), minval=0.0, maxval=jnp.pi/3.0)
        params = {'centers': centers, 'angles': init_angles, 'log_L': jnp.log(4.5)}

        lr = optax.cosine_decay_schedule(0.04, total_steps, alpha=1e-3)
        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=lr))
        opt_state = optimizer.init(params)

        def step_fn(carry, i):
            p, state, rng = carry
            prog = i / total_steps
            # Smoother, more gradual weight ramping to allow rearrangement
            weight = 50.0 + 5e6 * jnp.power(prog, 2.8)
            
            def loss_fn(par):
                L = jnp.exp(par['log_L'])
                # Maintain symmetry constraint
                ang = par['angles'] % (jnp.pi / 3.0)
                v, a = get_world_data(par['centers'], ang)
                c_err = containment_loss(v, L)
                o_err = overlap_loss(v, a)
                return L + weight * (c_err + 5.0 * o_err), (L, c_err + o_err)

            (val, (L, err)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            
            rng, n_rng = jax.random.split(rng)
            # Langevin-style noise for escaping local minima
            temp = 1e-3 * jnp.exp(-4.0 * prog)
            # LLM-EDIT: temp = 2e-3 * jnp.exp(-3.5 * prog)
            grads['centers'] += jax.random.normal(n_rng, grads['centers'].shape) * temp
            
            updates, state = optimizer.update(grads, state)
            p = optax.apply_updates(p, updates)
            return (p, state, rng), (L, err)

        (final_p, _, _), (h_L, h_e) = jax.lax.scan(step_fn, (params, opt_state, k3), jnp.arange(total_steps))
        return final_p, h_L[-1], h_e[-1]

    batch_size = 96
    # LLM-EDIT: batch_size = 256
    rng_key = jax.random.PRNGKey(seed)
    keys = jax.random.split(rng_key, batch_size)
    all_p, all_L, all_e = jax.jit(jax.vmap(optimize_instance))(keys)
    
    # Precision check
    valid = all_e < 1e-7
    best_idx = jnp.where(valid, all_L, 1e10).argmin()
    best_idx = jax.lax.cond(valid[best_idx], lambda: best_idx, lambda: all_e.argmin())
    
    res = jax.tree_util.tree_map(lambda x: x[best_idx], all_p)
    return np.array(res['centers']), np.array(res['angles']) % (2*np.pi)