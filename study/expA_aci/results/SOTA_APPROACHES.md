# Reaching C ≥ 0.954 from the found champion (2026-07-27)

Goal: push past the champion's **0.9446** (evolved at N=50k, plateaued) toward **0.954+**,
ideally **0.9610** (AlphaEvolve), *reusing the found program* — scale N and refine.

## The reconciling picture (why we're stuck, and where the headroom is)

- For a **fixed** construction, `compute_c` is resolution-**converged** (flat to ~7 sig figs
  50k→200k). Resampling alone → no gain.
- But the **optimal** C is non-decreasing in N: finer grids carry more degrees of freedom, so the
  best construction at N=1.5M can express fine features a 50k construction cannot. AlphaEvolve's
  0.9610 lives there. **Headroom exists only if we OPTIMIZE at high N, not just resample.**
- Re-optimizing from scratch at high N under-converges (→ ~0.87). **Root cause found in the
  champion code:** `_NativeImprover.improve()` opens every call with `_rescale(f, 500)` — it
  **downsamples any warm-start to 500 points** and re-climbs a 6-stage geometric ladder with only
  `maxiter=80` at the top. So (a) it throws away fine warm-start structure, and (b) it can't
  converge the fine grid. It also optimizes a **softmax proxy** of ‖·‖∞ (`beta=50·√(n/500)`), not
  exact C.

**Unlock:** refine **directly at high N** from the interpolated 0.9446 solution, *without* the
downsample-to-500 restart, with a real iteration budget and β annealed toward the exact ∞-norm.
This is "interpolate + refine" done faithfully — the operation nothing has run yet.

## Approaches, cheapest-first

### A1 — Warm-started single-grid refine (cheap, decisive go/no-go) ← RUN FIRST
Reuse the champion's own analytic objective+gradient (`_objective_and_grad`, a correct grad of the
softened log-C), but drive it with **L-BFGS-B directly at target N**, initialized from
`interp(champion_50k, N)`, `maxiter` large (300–800), β **annealed high** (sharpen proxy→exact).
Score with the **exact** frozen `compute_c`. Ladder N ∈ {100k, 200k, 500k, 1M, 1.5M}.
- Climbs past 0.9446 → the direction is real; escalate to A2/A3.
- Flat/down → 0.9446 is a strong local optimum; structural change needed (A4/A5).
Cost: minutes per N. No LLM.

### A2 — Proper multigrid continuation (if A1 shows life)
Coarse-to-fine *preserving* the warm start: optimize at 50k (from champion) → prolongate to 100k →
refine → … → 1.5M, each level **fully converged** and seeded from the previous level (the multigrid
the champion approximates but breaks by restarting at 500). β annealed per level. Add an **exact-∞
polish** final stage (optimize against the true max, or β→∞) to close the proxy↔exact gap.

### A3 — Interpolate + ImprovEvolve at high N (the user's phrasing, full LLM loop)
Warm a fresh ImprovEvolve run **at N≈200k–500k**, initial program = the champion (its
`generate_config` returns the interpolated 0.9446; `improve` refines at high N). LLM mutates the
*structure* at high N; fitness = `compute_c` at high N. This is the `aci_improve_warm` recipe lifted
to the high-N regime, where better optima exist. Most powerful (can restructure, not just locally
refine); expensive (each eval minutes; a run is hours→days). Escalation if A1/A2 climb but plateau
< 0.954.

### A4 — Richer parametric family, fit at high N (structure discovery, sample-efficient)
Champion's `generate_config` is a 2-parameter analytic form `(x+1e-5)^-0.5·(1-x)^0.1` × spectral
noise. Let an LLM (or a small search) propose **richer families** f_θ(x) — piecewise, spline, base ×
(1 + Σ aₖ·bumpₖ) — and fit θ by optimizing C at high N. Decouples structure (LLM) from parameter
fitting (numeric); often beats raw array mutation. Feed A3.

### A5 — Literature-informed structure prior (parallel, cheap)
The autoconvolution/autocorrelation extremal problem has known structure (endpoint concentration,
decay rates; Martin–O'Bryant, Barnard–Steinerberger lineage). A short lit pass can seed A4's families
and A3's warm archive with shapes known to be near-extremal, rather than rediscovering them.

## Plan
1. **A1 now** (needs the champion's exact 50k array — reproduced via the controller, saving to
   `champion_config_50k.npy`). Decisive, minutes.
2. If A1 climbs → **A2** (multigrid continuation + exact-∞ polish) to chase 0.954/0.9610 numerically.
3. If numeric plateaus < 0.954 → **A3** (ImprovEvolve at high N, warm), with **A4/A5** feeding structure.
Report each curve; no SOTA claim without the exact `compute_c` number.

## Results

**Resample-only N-sweep of the fixed champion** (`repro_and_sweep_N.py`): reproduced champion
exact C=0.945503 @ 50k; resampling to N∈{25k…1.5M} is **FLAT** (0.9457, best 0.945982 @ 25k).
Confirms resampling alone cannot climb — as predicted. AlphaEvolve Δ = −0.0150.

**A1 — warm-started direct refine** (`a1_warm_refine.py`), exact frozen `compute_c`:

| N | resample | champion.improve | **warm-refine (A1)** | Δ vs 0.9446 |
|---|---|---|---|---|
| 100000 | 0.945663 | 0.939221 (degrades) | **0.950955** | +0.00636 |

**Decisive: A1 shows life.** The warm-started direct refine at N=100k reaches **0.9510** — a real
climb past the 0.9446 plateau — while the champion's own `improve()` *degrades* the warm-start to
0.9392 (empirically confirming the downsample-to-500 bug). Direction toward 0.954+ is real and
purely numeric.

### The full numeric battery — every method converges to a **0.9513 basin ceiling**

All scores below are the **exact frozen `compute_c`**, not the softmax proxy.

| Method | script | best exact C | at N | Δ vs ImprovEvolve 0.9512 | Δ vs AlphaEvolve 0.96102 |
|---|---|---|---|---|---|
| Resample-only N-sweep | `repro_and_sweep_N.py` | 0.945982 | 25k | −0.00522 | −0.01504 |
| A1 warm-refine (per-N) | `a1_warm_refine.py` | 0.950955 | 100k | −0.00025 | −0.01007 |
| **A2 multigrid continuation** | `a2_multigrid_continuation.py` | **0.951288** | 750k | **−0.00009** | −0.00973 |
| A3 β-anneal exact-∞ polish | `a3_exact_polish.py` | 0.951284 | 100k | −0.00009 | −0.00973 |
| A4 ε-perturbation basin-hop | `a4_basinhop.py` | 0.950889 (plateau) | 50k | −0.00031 | −0.01013 |

A2's exact-C trajectory up the multigrid ladder is flat past 200k: 50k→0.950669, 100k→0.951049,
200k→0.951273, 350k→0.951269, 500k→0.951268, 750k→0.951288, 1M→0.951279. **Scaling N past ~200k
buys nothing** — the construction is resolution-converged; the ceiling is the *basin*, not the grid.
A1's *independent* per-N refine says the same even more sharply — it **peaks at 100k and decreases**:
100k→0.950955, 200k→0.950852, 500k→0.949821, 1M→0.949312, 1.5M→0.948818 (more DOF, refined from the
coarse seed without multigrid accumulation, under-converges; higher N actively hurts).

**Interpretation — the 0.9513 basin IS the paper's ImprovEvolve.** Every refinement of the found
smooth construction — direct high-N refine, chained multigrid, high-β exact-∞ polish, and
ε=10⁻³ perturbation basin-hopping (the paper's own hint) — lands at **0.9510–0.9513**, i.e. it
**numerically reproduces the paper's ImprovEvolve result 0.9512** from the champion. The paper's
ladder is GigaEvo 0.9478 → ImprovEvolve 0.9512 → AlphaEvolve 0.9610: **AlphaEvolve's 0.9610 is a
separate tier**, a 50,000-step *irregular* function reached by a different, far-more-resourced
system — not a point in the smooth-construction basin our framework explores.

**Why 0.954+ is out of reach for these methods:** the escape requires a genuinely *irregular*
(high-complexity, quasi-discrete) construction, not a refinement of the smooth champion. A4 applied
exactly the paper's ε=10⁻³ perturbation and got **no basin jump** (plateaus at 0.9509) — that hint
describes AlphaEvolve's two-stage validation path in Appendix B, not a reproducible free lunch on
our construction. A5 (CMA global search over a coarse family) confirms the same wall from the other
side: the champion's own shape scores only **0.7957** when compressed to 64 smooth knots — 64 DOF
cannot express a 50k-step function, so a smooth global search stays inside the basin. **Row pending
A5 full-polish.**

### Honest conclusion (numeric path)
Reusing the found program and scaling N / refining reaches **0.9513** — a faithful reproduction of
the paper's own best-framework number (ImprovEvolve 0.9512), and **+0.0035 over the GigaEvo baseline
0.9478**. It does **not** reach 0.954+; that target is AlphaEvolve-tier and lies outside the smooth
basin any refinement of this construction can access. No 0.954 claim is made — every number here is
the exact frozen `compute_c`.
