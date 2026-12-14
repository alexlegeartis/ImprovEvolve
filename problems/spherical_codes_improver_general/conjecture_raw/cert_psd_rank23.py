"""Exact certificate: B = S + 5I is PSD with rank exactly 23 (S = integer Seidel
matrix of the 272-line system). Symmetric rational elimination: 23 positive pivots,
then the Schur complement must be identically zero."""

from fractions import Fraction

import numpy as np

from pathlib import Path
S = np.load(Path(__file__).with_name("exact_candidate_24_555_seidel272.npy"))
n = S.shape[0]
B = [[Fraction(int(S[i, j]) + (5 if i == j else 0)) for j in range(n)] for i in range(n)]

pivots = []
idx = list(range(n))
step = 0
while True:
    p = next((k for k in range(step, n) if B[idx[k]][idx[k]] > 0), None)
    if p is None:
        break
    idx[step], idx[p] = idx[p], idx[step]
    piv = B[idx[step]][idx[step]]
    pivots.append(piv)
    for r in range(step + 1, n):
        ir = idx[r]
        f = B[ir][idx[step]] / piv
        if f == 0:
            continue
        row_p = B[idx[step]]
        row_r = B[ir]
        for c in range(step, n):
            ic = idx[c]
            row_r[ic] -= f * row_p[ic]
    step += 1
    if step % 5 == 0:
        print(f"  pivot {step}: value {piv}", flush=True)

neg_diag = [B[idx[k]][idx[k]] for k in range(step, n) if B[idx[k]][idx[k]] < 0]
resid_nonzero = 0
for r in range(step, n):
    for c in range(step, n):
        if B[idx[r]][idx[c]] != 0:
            resid_nonzero += 1
print(f"positive pivots: {len(pivots)} (need 23)")
print(f"negative diagonal in remainder: {len(neg_diag)} (need 0)")
print(f"nonzero entries in remaining Schur complement: {resid_nonzero} (need 0)")
ok = len(pivots) == 23 and not neg_diag and resid_nonzero == 0
print(f"CERTIFIED PSD RANK 23: {ok}")
