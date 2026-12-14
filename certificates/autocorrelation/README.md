# Continuous autocorrelation certificate

Run `python verify.py --full` from the repository root to check the source, the integer weights and the bound. To check the integer proof alone, run the following command from the root.

```bash
python certificates/autocorrelation/verify.py
```

The standalone proof uses NumPy, Python 3.9+ and GNU C++ with C++17 support. The verifier looks for `g++` and versioned executables. Use `--compiler` to supply an executable name or absolute path. Compilation and the intermediate residue arrays stay in a temporary directory. The supplied checker tests the arithmetic on small cases before processing the full function.

The [source record](../../study/expD_aci/artifacts/adapted_record.json) is the original file named `best_f_962584` in [certificate.json](certificate.json). Each nonnegative height is divided by the maximum, multiplied by 2²⁵ and rounded to the closest integer. These 1,600,000 integers are stored in [record_weights.u32.gz](record_weights.u32.gz) as little-endian uint32.

For integer heights aᵢ, let bₖ be their discrete self-convolution. With unit-width intervals, the continuous self-convolution joins consecutive heights bₖ linearly and has zero endpoints. A segment from u to v contributes (u² + uv + v²)/3 to the squared integral. The resulting ratio is

```text
C(f) = (2 Σ bₖ² + Σ bₖ bₖ₊₁) / (3 (Σ aᵢ)² max bₖ).
```

The verifier reconstructs each coefficient from convolution modulo two primes. The modulus product exceeds the maximum possible coefficient. Exact integer comparison places C(f) in [0.96258395218159, 0.96258395218160), which proves the strict lower bound 0.96258. The original floating-point fitness and this exact ratio refer to different numerical evaluations.
