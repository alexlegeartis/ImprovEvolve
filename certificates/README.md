# Three improvements in the spherical-code catalogue — artifact bundle

Certified in exact arithmetic:

| Case | Conjectured optimum | Certified |
|---|---|---|
| (24,555) | root of 39x²+72x−16 ≈ 0.2004565282 | μ*(24,555) ≤ 1/5 |
| (9,36) | 1/5 (Ericson–Zinoviev 1995) | μ*(9,36) < 1/5 |
| (14,154) | √30/20 ≈ 0.2738612788 | μ*(14,154) < √30/20 |

## Verify (stdlib Python 3 only — no numpy, no floating point)

```bash
cd certificates

# (9,36):   mu* < 1/5
python3 verify_certificate.py certificate_9_36_rational.json 9 36 "1/5"

# (14,154): mu* < sqrt(30)/20, and the 17x^2-x-1 root is excluded as well
python3 verify_certificate.py certificate_14_154_rational.json 14 154 "sqrt:30/400" "root:17,-1,-1"

# (24,555): mu* <= 1/5
python3 verify_24_555.py
```

Each verifier exits 0 iff the certificate holds, nonzero on any violation. No
floating-point quantity enters any accept/reject decision in any of them.

## What each certificate is

**(9,36) and (14,154) — pointwise rational certificates.** Every point is an exactly
rational point of the sphere: from an integer vector `a` and an integer `D`, the point is
`num/den` with `num = (2aD, D²−|a|²)` and `den = D²+|a|²`, so `|num|² = den²` holds
identically over ℤ. Every pairwise inner product is then compared to the bound in integer
arithmetic (for `1/5`: `5·dot < denᵢ·denⱼ`; for `√30/20`: `dot ≤ 0` or
`(20·dot)² < 30·(denᵢdenⱼ)²`). Floating point was used only to *select* the integers `a`.

**(24,555) — structural certificate.** The witness is 272 equiangular lines at ±1/5 (the
regular two-graph on 276 vertices minus a 4-subset containing exactly two coherent triples),
giving 544 points, plus 11 further points with strict slack. `verify_24_555.py` checks, over
ℚ: that the Seidel matrix `S` is symmetric with zero diagonal and ±1 off-diagonal; that
`B = A[J,J]` is positive definite for the 23-line basis `J` (exact LDL, 23/23 positive
pivots); that `A = A[:,J]·B⁻¹·A[J,:]` holds exactly — which forces `A = I + S/5` to be PSD of
rank 23, hence the 272 lines embed in ℝ²³; that the 11 stereographic points have squared norm
exactly 1; and that all point/line and point/point inner products are ≤ 1/5. Coincident points
would surface as an inner product of 1, so the checks also establish that the 555 points are
distinct.

## Related files

The full campaign, including the floating-point data and generators, is in [the spherical-code artifacts](../problems/spherical_codes_improver_general/deliverable/artifacts/). The [continuous autocorrelation proof](autocorrelation/) is a separate certificate.

## Scope of the claims

These certificates are **upper bounds on μ\*** from explicit witnesses. They disprove the
conjectured optimum values and the optimality of the listed constructions. They do **not**
establish the true optima, and we make no exact-form claim for any of the three.
