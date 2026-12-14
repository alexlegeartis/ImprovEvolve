import numpy as np
import jax
import jax.numpy as jnp
import optax
from jax.image import resize
from scipy.optimize import minimize

jax.config.update('jax_enable_x64', True)

def entrypoint() -> np.ndarray:
    """""
    Maximizes C(f) = ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf)
    
    Algorithm: 
    A hierarchical multi-scale approach targeting fractal-like function supports. 
    The strategy uses a stochastic pulse-mixture initialization followed by 
    coarse-to-fine optimization (N=1024 up to N=65536) using Adam and L-BFGS-B. 
    The L-infinity norm is approximated by an adaptive p-norm proxy to stabilize 
    gradients across resolution jumps.
    
    $$ C(f) = \frac{\sum |(f \star f)(x)|^2}{(\sum (f \star f)(x)) \cdot \max (f \star f)(x)} $$
    """""

    def get_objective(p, alpha=100.0, exact=False):
        f = jnp.square(p)
        N = f.shape[0]
        n_fft = 2**((2 * N - 1).bit_length())
        f_fft = jnp.fft.rfft(f, n=n_fft)
        g = jnp.fft.irfft(f_fft * f_fft, n=n_fft)[:2*N-1]
        g = jnp.maximum(g, 0.0)
        
        l1 = jnp.sum(f)**2
        l2_sq = jnp.sum(jnp.square(g))
        
        if exact:
            linf = jnp.max(g)
        else:
            # Detached-max p-norm for stable L-infinity approximation
            g_max_stop = jax.lax.stop_gradient(jnp.max(g))
            g_normed = g / (g_max_stop + 1e-18)
            linf = jnp.power(jnp.sum(jnp.power(g_normed, alpha)), 1.0/alpha) * g_max_stop
        
        # Non-negativity and sum constraint are implicit
        return -(l2_sq / (l1 * linf + 1e-15))

    # 1. Stochastic Initialization (Diversity improvement)
    N_base = 1024
    key = jax.random.PRNGKey(np.random.randint(0, 10000))
    k1, k2, k3, k4 = jax.random.split(key, 4)
    
    # Mixture of spikes and low-frequency components
    p = jnp.zeros(N_base)
    spikes = jax.random.choice(k1, N_base, shape=(64,), replace=False)
    p = p.at[spikes].set(jax.random.uniform(k2, (64,)))
    noise = 0.1 * jax.random.normal(k3, (N_base,))
    low_freq = jnp.abs(jnp.fft.irfft(jax.random.normal(k4, (N_base//4,)), n=N_base))
    p = p + noise + low_freq

    # 2. Multi-scale Adam Phase
    # Resolutions and alpha schedules for progressive refinement
    resolutions = [1024, 4096, 16384]
    alphas = [64.0, 128.0, 256.0]
    lrs = [0.01, 0.005, 0.002]
    
    current_p = p
    for res, alpha, base_lr in zip(resolutions, alphas, lrs):
        if current_p.shape[0] != res:
            current_p = resize(current_p, (res,), method='cubic')
        
        optimizer = optax.adam(optax.cosine_decay_schedule(base_lr, 1000))
        opt_state = optimizer.init(current_p)

        @jax.jit
        def train_step(params, state, a):
            loss, grads = jax.value_and_grad(get_objective)(params, a, False)
            updates, next_state = optimizer.update(grads, state, params)
            return optax.apply_updates(params, updates), next_state

        for _ in range(1000):
            current_p, opt_state = train_step(current_p, opt_state, alpha)

    # 3. High-Resolution Polish (L-BFGS-B)
    N_final = 65536
    current_p = resize(current_p, (N_final,), method='cubic')

    @jax.jit
    def val_and_grad_fn(p_in):
        # Use higher alpha for more exactness but still differentiable
        return jax.value_and_grad(get_objective)(p_in, alpha=512.0, exact=False)

    def scipy_interface(p_np):
        p_jax = jnp.array(p_np)
        v, g = val_and_grad_fn(p_jax)
        return np.array(v, dtype=np.float64), np.array(g, dtype=np.float64)

    res_opt = minimize(
        scipy_interface,
        np.array(current_p, dtype=np.float64),
        method='L-BFGS-B', 
        jac=True,
        options={'maxiter': 2500, 'ftol': 1e-12}
    )

    f_final = np.square(res_opt.x)
    f_final = np.maximum(f_final, 0.0)
    v_max = np.max(f_final)
    if v_max > 0:
        f_final /= v_max
    else:
        f_final = np.ones(N_final)

    return f_final.astype(np.float64)