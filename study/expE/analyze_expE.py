"""Exp E (expert-hint 2x2, hex26_adapt) — per-cell stats from results/*.csv.

Inputs: study/expE/results/<cell>_s<seed>.csv (gigaevo top -f csv; Fitness = -L).
Outputs: results/summary_per_run.csv, results/summary_per_cell.csv, stats to stdout.
"""

import csv
import itertools
from pathlib import Path
from statistics import mean, stdev

from scipy import stats

RESULTS = Path(__file__).parent / "results"
P0_L = 5.716553212963467
BEST_KNOWN_L = 5.70972
CELLS = ["sample_no_hint", "sample_hint", "evolve_no_hint", "evolve_hint"]
SEEDS = ["s711", "s722", "s733", "s744"]

runs = []
for cell, seed in itertools.product(CELLS, SEEDS):
    path = RESULTS / f"{cell}_{seed}.csv"
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    p0_rows = [r for r in rows if r["Gen"] == "1"]
    assert len(p0_rows) == 1, f"{path.name}: expected exactly one gen-1 row"
    p0_l = -float(p0_rows[0]["Fitness"])
    # 600 s grading sits on a plateau with ~5e-5 scatter (saturation probe:
    # 2/3 replicates exact); deltas are measured against each run's OWN p0
    # grade — the value its archive actually compared children to.
    assert abs(p0_l - P0_L) < 5e-4, f"{path.name}: p0 L {p0_l!r} far from {P0_L!r}"
    child_ls = [-float(r["Fitness"]) for r in rows if int(r["Gen"]) >= 2]
    assert child_ls, f"{path.name}: no children"
    best = min(child_ls)
    runs.append(
        {
            "cell": cell,
            "seed": seed,
            "p0_L": p0_l,
            "n_children": len(child_ls),
            "best_child_L": best,
            "delta": p0_l - best,
            "hit": best < p0_l,
            "frac_improving": sum(c < p0_l for c in child_ls) / len(child_ls),
        }
    )

with (RESULTS / "summary_per_run.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(runs[0]))
    w.writeheader()
    w.writerows(runs)

by_cell = {c: [r for r in runs if r["cell"] == c] for c in CELLS}
with (RESULTS / "summary_per_cell.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(
        [
            "cell",
            "hits",
            "best_L_mean",
            "best_L_std",
            "delta_mean",
            "delta_std",
            "delta_min",
            "delta_max",
            "frac_improving_mean",
        ]
    )
    for c in CELLS:
        d = [r["delta"] for r in by_cell[c]]
        b = [r["best_child_L"] for r in by_cell[c]]
        w.writerow(
            [
                c,
                f"{sum(r['hit'] for r in by_cell[c])}/4",
                f"{mean(b):.6f}",
                f"{stdev(b):.6f}",
                f"{mean(d):.2e}",
                f"{stdev(d):.2e}",
                f"{min(d):.2e}",
                f"{max(d):.2e}",
                f"{mean(r['frac_improving'] for r in by_cell[c]):.3f}",
            ]
        )

p0_spread = max(r["p0_L"] for r in runs) - min(r["p0_L"] for r in runs)
print(f"p0 canonical L = {P0_L}; per-run p0 grade spread = {p0_spread:.2e}")
print(
    f"best-known {BEST_KNOWN_L}; headroom p0 -> best-known: {P0_L - BEST_KNOWN_L:.2e}\n"
)
for r in runs:
    mark = "HIT " if r["hit"] else "miss"
    print(
        f"{r['cell']:>15} {r['seed']}  best {r['best_child_L']:.6f}  "
        f"delta {r['delta']:+.2e}  {mark}  ({r['n_children']} children, "
        f"{r['frac_improving']:.0%} improving)"
    )


def deltas(cells):
    return [r["delta"] for c in cells for r in by_cell[c]]


print("\n-- tests on delta = L(p0) - L(best child), positive = improved --")
hint, no_hint = (
    deltas(["sample_hint", "evolve_hint"]),
    deltas(["sample_no_hint", "evolve_no_hint"]),
)
u, p = stats.mannwhitneyu(hint, no_hint, alternative="greater", method="exact")
print(f"hint main effect (n=8 vs 8, MWU exact, greater): U={u:.0f} p={p:.4f}")
evolve, sample = (
    deltas(["evolve_no_hint", "evolve_hint"]),
    deltas(["sample_no_hint", "sample_hint"]),
)
u, p = stats.mannwhitneyu(evolve, sample, alternative="two-sided", method="exact")
print(f"lineage main effect (n=8 vs 8, MWU exact, two-sided): U={u:.0f} p={p:.4f}")
for a, b in [("evolve_hint", "evolve_no_hint"), ("evolve_hint", "sample_hint")]:
    u, p = stats.mannwhitneyu(
        deltas([a]), deltas([b]), alternative="greater", method="exact"
    )
    print(f"gate {a} > {b} (n=4 vs 4, MWU exact, greater): U={u:.0f} p={p:.4f}")
eh = deltas(["evolve_hint"])
k = sum(d > 0 for d in eh)
p_sign = stats.binomtest(k, 4, 0.5, alternative="greater").pvalue
print(f"gate evolve_hint improves p0: {k}/4 runs positive, sign test p={p_sign:.4f}")
h, p = stats.kruskal(*(deltas([c]) for c in CELLS))
print(f"across 4 cells (Kruskal-Wallis, asymptotic): H={h:.2f} p={p:.4f}")


def fracs(cells):
    return [r["frac_improving"] for c in cells for r in by_cell[c]]


print("\n-- tests on fraction of children improving on p0 (preregistered) --")
u, p = stats.mannwhitneyu(
    fracs(["sample_hint", "evolve_hint"]),
    fracs(["sample_no_hint", "evolve_no_hint"]),
    alternative="greater",
    method="exact",
)
print(f"hint main effect (n=8 vs 8, MWU exact, greater): U={u:.0f} p={p:.4f}")
u, p = stats.mannwhitneyu(
    fracs(["evolve_no_hint", "evolve_hint"]),
    fracs(["sample_no_hint", "sample_hint"]),
    alternative="two-sided",
    method="exact",
)
print(f"lineage main effect (n=8 vs 8, MWU exact, two-sided): U={u:.0f} p={p:.4f}")
