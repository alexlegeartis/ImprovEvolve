# ACI SOTA chase — feasibility finding (2026-07-26)

**Verdict: resolution-scaling the current champion CANNOT reach the 0.954 / 0.9610 target.
The chase requires finding a *better construction* (re-evolution), not replaying the champion at higher N.**

## The three measurements that settle it

1. **Best construction our optimizer has found = C ≈ 0.9446**, and it has plateaued.
   Grand run `strong_memv2_s501` at 484/500: top-5 fitness all ~0.937–0.9446, gens 5–6 flat.
   No trajectory toward 0.954. `gigaevo top`, not a log scrape.

2. **The raw construction is resolution-FLAT.** Single generate+improve pass, scored by the
   frozen `compute_c`:
   | N | C_gen | C_improve (1 pass) |
   |---|---|---|
   | 50k | 0.833 | 0.851 |
   | 100k | 0.836 | 0.667 (collapse) |
   | 200k | 0.838 | 0.868 |
   | 500k | 0.838 | 0.876 |
   | 1M | 0.839 | 0.863 |
   C_gen sits at ~0.835 for every N. Resolution does not lift the construction.

3. **The champion's `improve()` optimizer under-converges at higher N.** Full controller,
   champion replayed at N=200k, T=300s: **C = 0.8732** (7 proposals, 3 accepted). Barely above
   single-pass 0.868, and far below its own 0.9446 at N=50k. The +0.09 lift that `improve()`
   delivers at N=50k does NOT reproduce at 200k — more variables, same relative budget, and the
   per-restart ceiling is ~0.87. More budget/restarts cannot close a 0.87→0.94 gap because each
   restart's ceiling is itself ~0.87.

## Why "N up to 1.5e6" does not help us

AlphaEvolve's *record* construction (0.9610) lives near N≈1.5e6. That is **their** construction.
**Our** best construction scores 0.9446 at its native N=50k and *degrades* toward ~0.87 as N grows.
Running our champion at 1.5e6 makes it worse, not better. Resolution is a property of *which*
construction you have found, not a free dial on a fixed one.

## Consequence

`n_scaling.py` (replay champion across an N ladder, best-of-K) is now known to cap at ≤0.9446 and
degrade with N — **do not spend compute on it.** The N=50k best-of-K *interface ablation*
(`budget_curves.py`) is unaffected and remains the legitimate deliverable; it is running.

## The real levers to break 0.9446 → 0.954+/0.9610+ (all are re-evolution)

- **A. Evolve AT scale (N≈200k–500k).** Fitness then rewards constructions robust at the record's
  regime. Most principled shot at beating AlphaEvolve. Cost: each eval is minutes; a 500-mutant run
  is DAYS. Will not make a Jul-28 paper deadline.
- **B. Basin-escape at native N=50k.** Several independent fresh runs — different seeds, stronger
  proposer model, hard novelty pressure — best-of. Cheap, deadline-compatible, but the 0.9446 basin
  looks strong; may just re-plateau ~0.94.
- **C. Ship 0.9446 + the interface ablation, no SOTA overclaim.** Honest, deadline-safe. GigaEvo
  re-derives a strong ACI construction (0.9446), below AlphaEvolve's 0.9610.
