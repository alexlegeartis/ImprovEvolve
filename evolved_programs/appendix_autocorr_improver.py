import numpy as np
import jax
import jax.numpy as jnp
import optax
import jaxopt

# LaTeX: C(f) = \frac{\|f \star f\|_2^2}{\|f \star f\|_1 \|f \star f\|_\infty}
# We use a multi-grid strategy with JAX and an adaptive LogSumExp approximation.
# Resolution scales up to 32768, and Beta scales to 50000 for high-precision convergence.

class Improver:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.key = jax.random.PRNGKey(seed)

    @staticmethod
    @jax.jit
    def calculate_c_loss(w, beta):
        f = jnp.square(w)
        n = f.shape[0]
        n_fft = 2**((2*n - 1).bit_length())
        f_fft = jnp.fft.rfft(f, n=n_fft)
        g = jnp.fft.irfft(f_fft * f_fft, n=n_fft)[:2*n-1]
        g = jnp.maximum(g, 0.0)
        
        l2_sq = jnp.sum(jnp.square(g))
        l1 = jnp.sum(g) + 1e-10
        
        # Stabilized LogSumExp to approximate L_infinity
        g_max = jnp.max(g)
        linf_proxy = jax.nn.logsumexp(beta * (g / (g_max + 1e-10))) / beta * g_max
        
        # Objective: Maximize C -> Minimize -C
        return -(l2_sq / (l1 * linf_proxy + 1e-10))

    def improve(self, input_f: np.ndarray) -> np.ndarray:
        w = jnp.sqrt(jnp.maximum(jnp.array(input_f), 1e-10))
        
        # Multi-grid schedule: increase resolution and beta (sharpness) concurrently
        # Final stage at 32k resolution with very high beta for precision
        stages = [
            {"res": 4096, "beta": 800, "iters": 1000},
            {"res": 16384, "beta": 5000, "iters": 2000},
            {"res": 32768, "beta": 50000, "iters": 3000}
        ]
        # Our own edit to effectively start from the AlphaEvolve's solution:
        # EDIT START
        # w = jnp.sqrt(jnp.maximum(jnp.array(input_f), 0)) # removed 1e-10
        # stages = [
        #   {"res": max(100000, len(input_f)),  "iters": 10000, "beta": 20000,},
        #   {"res": max(200000, len(input_f)),  "iters": 10000, "beta": 20000,},
        #   {"res": max(400000, len(input_f)),  "iters": 10000, "beta": 20000,},
        #   {"res": max(800000, len(input_f)),  "iters": 10000, "beta": 20000,},
        #   {"res": max(1600000, len(input_f)),  "iters": 10000, "beta": 20000,},
        # ]
        # EDIT END

        for st in stages:
            if len(w) != st["res"]:
                # Use linear resizing to avoid Fourier/Gibbs artifacts
                w = jax.image.resize(w, (st["res"],), method='linear')
            
            def obj_fn(weights):
                return self.calculate_c_loss(weights, st["beta"])

            lbfgs = jaxopt.LBFGS(fun=obj_fn, maxiter=st["iters"], tol=1e-12)
            w = lbfgs.run(w).params

        final_f = np.square(np.array(w))
        return final_f / (np.max(final_f) + 1e-15)

    def perturb(self, input_f: np.ndarray, intensity: float) -> np.ndarray:
        self.key, subkey = jax.random.split(self.key)
        n = len(input_f)
        f = jnp.array(input_f)
        # Randomly roll or apply mirror symmetry to find better global shapes
        if jax.random.uniform(subkey) > 0.5:
            f = jnp.flip(f)
        
        noise = jax.random.uniform(subkey, (n,)) * intensity * 0.1
        f = jnp.maximum(f + noise, 0.0)
        return np.array(f)

    def generate_config(self, initial_resolution: int = 2048) -> np.ndarray:
        # Start with a denser initialization to provide more gradient paths
        n = max(initial_resolution, 1024)
        self.key, subkey1, subkey2 = jax.random.split(self.key, 3)
        
        # Mix of uniform noise and specific pulses
        f = jax.random.uniform(subkey1, (n,), minval=0.0, maxval=0.1)
        spike_pos = jax.random.randint(subkey2, (32,), 0, n)
        f = f.at[spike_pos].set(jax.random.uniform(subkey2, (32,), minval=0.5, maxval=1.0))
        
        # Small smoothing to help initial L-BFGS
        x = jnp.linspace(-2, 2, 5)
        kernel = jnp.exp(-x**2)
        f = jnp.convolve(f, kernel / jnp.sum(kernel), mode='same')
        return np.array(f / (jnp.max(f) + 1e-12))

def entrypoint():
    return Improver