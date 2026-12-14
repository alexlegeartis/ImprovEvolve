"""Quality-vs-time-budget curves for the two program types (Exp G budget study).

Question: give both evolved program types more time — which benefits more?

From the sweep_bigbudget.py ledger alone, with no oracle choices:
  basic-type arms (basic, basicu):
           paired-duration bootstrap — resample real (seconds, L) calls with
           replacement, fill budget T sequentially, best L among calls that
           finish inside T. Pairing durations with outcomes charges slow and
           failed calls their true cost; a budget too short to finish one
           call earns inf, never credit.
  chain-type arms (improve, bh, improve_alg1, ...):
           every ledger row carries an anytime trajectory, so quality at any
           truncation t is known. Budget T buys k = T/t chains of length t;
           the (k x t) split is cross-fitted, not oracle: chosen on the
           even-seed half, scored on the odd-seed half (and vice versa),
           the two scores averaged.

The primary curve per arm is the MEAN over its champions (an arm is its
program population, not its luckiest member); min-over-champions is written
to the JSON as best_of_champions, disclosed as an uncharged selection.
Which-arm-benefits-more gains are measured from the common T0 = 600 s.

Outputs results/budget_curves.json and results/plots/budget_curves.png
(one panel per n, expected best L relative to the paper +E bar — a GPU
reference whose compute is NOT matched to these CPU budgets), plus a
which-arm-benefits-more table on stdout.

Usage: python budget_curves.py [ledger.jsonl ...]
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "study" / "expF_hexgen"))
from replay_paper_configs import PAPER  # noqa: E402

RESULTS = HERE / "results"
T_GRID = np.geomspace(21, 31500, 25)
CHAIN_T = (30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0)
GAIN_T0 = 600.0
N_BOOT = 300
ARM_COLORS = {
    "basic": "tab:green",
    "basicu": "tab:olive",
    "improve": "tab:red",
    "bh": "tab:blue",
    "improve_alg1": "tab:purple",
}


def emin_k(samples: list[float], k: int) -> float:
    """Exact E[min of k iid draws (with replacement) from the empirical dist]."""
    xs = np.sort(np.asarray(samples, dtype=float))
    n = xs.size
    if n == 0 or k < 1:
        return math.inf
    i = np.arange(n)
    w = ((n - i) / n) ** k - ((n - i - 1) / n) ** k
    finite = np.isfinite(xs)
    if w[~finite].sum() > 1e-12:
        return math.inf
    return float((xs[finite] * w[finite]).sum())


def q_at(traj: list[list[float]], t: float) -> float:
    vals = [L for elapsed, L in traj if elapsed <= t]
    return min(vals) if vals else math.inf


def boot_basic_curve(
    pairs: list[tuple[float, float]], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Paired-duration bootstrap of E[best L | budget T] over T_GRID.

    Each rep resamples real (seconds, L) calls with replacement and fills the
    budget sequentially; only calls that finish inside T count, invalid calls
    carry L = inf. A rep with no finished valid call is inf, so any sampled
    failure mass keeps the point at inf — unrealizable budgets earn nothing.
    Returns (mean, standard error) over reps."""
    secs = np.asarray([s for s, _ in pairs], dtype=float)
    vals = np.asarray([v for _, v in pairs], dtype=float)
    if secs.size == 0 or secs.max() <= 0:
        return np.full(T_GRID.size, np.inf), np.full(T_GRID.size, np.inf)
    tmax = float(T_GRID[-1])
    q = np.empty((N_BOOT, T_GRID.size))
    for b in range(N_BOOT):
        idx = np.empty(0, dtype=np.intp)
        while secs[idx].sum() < tmax:
            idx = np.concatenate([idx, rng.integers(0, secs.size, size=256)])
        cum = np.cumsum(secs[idx])
        prefix_min = np.minimum.accumulate(vals[idx])
        pos = np.searchsorted(cum, T_GRID, side="right") - 1
        q[b] = np.where(pos >= 0, prefix_min[np.maximum(pos, 0)], np.inf)
    mean = q.mean(axis=0)
    se = np.full(T_GRID.size, np.inf)
    fin = np.isfinite(mean)
    se[fin] = q[:, fin].std(axis=0) / math.sqrt(N_BOOT)
    return mean, se


def chain_split_q(select_rows: list[dict], eval_rows: list[dict], T: float) -> float:
    """Best (k chains x t seconds) split chosen on select_rows via the exact
    E[min of k] over quality-at-t samples, then scored on eval_rows."""
    best_t, best_sel = None, math.inf
    for t in sorted({*CHAIN_T, T}):
        if t > T:
            continue
        samples = [q_at(r["traj"], t) for r in select_rows if r["wall"] >= t]
        if not samples:
            continue
        v = emin_k(samples, max(1, int(T // t)))
        if v < best_sel:
            best_sel, best_t = v, t
    if best_t is None:
        return math.inf
    samples = [q_at(r["traj"], best_t) for r in eval_rows if r["wall"] >= best_t]
    if not samples:
        return math.inf
    return emin_k(samples, max(1, int(T // best_t)))


def chain_q(rows: list[dict], T: float) -> float:
    """Cross-fitted quality at budget T: split by seed parity, choose the
    split on one half, score on the other, average both directions."""
    even = [r for r in rows if r["seed"] % 2 == 0]
    odd = [r for r in rows if r["seed"] % 2 == 1]
    if not even or not odd:
        return math.inf
    return 0.5 * (chain_split_q(even, odd, T) + chain_split_q(odd, even, T))


def main() -> int:
    ledgers = [Path(a) for a in sys.argv[1:]] or [RESULTS / "sweep_bigbudget.jsonl"]
    basic_pairs: dict[tuple[str, int], list[tuple[float, float]]] = {}
    basic_arm: dict[str, str] = {}
    chains: dict[tuple[str, int], list[dict]] = {}
    chain_arm: dict[str, str] = {}
    for ledger in ledgers:
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            key = (Path(row["champ"]).parent.name, row["n"])
            if row["arm"].startswith("basic"):
                basic_arm[key[0]] = row["arm"]
                basic_pairs.setdefault(key, []).append(
                    (row["seconds"], row["L"] if row["valid"] else math.inf)
                )
            else:
                chain_arm[key[0]] = row["arm"]
                chains.setdefault(key, []).append(
                    {
                        "seed": row["seed"],
                        "traj": row.get("traj", []),
                        "wall": row.get("wall", 0.0),
                    }
                )

    rng = np.random.default_rng(0)
    basic_curve: dict[tuple[str, int], np.ndarray] = {}
    basic_se: dict[tuple[str, int], np.ndarray] = {}
    for key in sorted(basic_pairs):
        basic_curve[key], basic_se[key] = boot_basic_curve(basic_pairs[key], rng)

    sizes = sorted({n for _, n in list(basic_pairs) + list(chains)})
    arms = sorted(set(basic_arm.values())) + sorted(set(chain_arm.values()))
    curves: dict[int, dict[str, list]] = {}
    curves_best: dict[int, dict[str, list]] = {}
    curves_se: dict[int, dict[str, list]] = {}
    curves_std: dict[int, dict[str, list]] = {}
    support: dict[int, dict[str, dict[str, int]]] = {}
    for n in sizes:
        curves[n] = {a: [] for a in arms}
        curves_best[n] = {a: [] for a in arms}
        curves_se[n] = {a: [] for a in arms}
        curves_std[n] = {a: [] for a in arms}
        support[n] = {a: {} for a in arms}
        for run, _ in [k for k in basic_pairs if k[1] == n]:
            support[n][basic_arm[run]][run] = len(basic_pairs[(run, n)])
        for run, _ in [k for k in chains if k[1] == n]:
            support[n][chain_arm[run]][run] = len(chains[(run, n)])
        for j, T in enumerate(T_GRID):
            per_arm: dict[str, list[float]] = {a: [] for a in arms}
            per_arm_se: dict[str, list[float]] = {a: [] for a in arms}
            for key in basic_curve:
                if key[1] == n:
                    per_arm[basic_arm[key[0]]].append(float(basic_curve[key][j]))
                    per_arm_se[basic_arm[key[0]]].append(float(basic_se[key][j]))
            for key, rows in chains.items():
                if key[1] == n:
                    per_arm[chain_arm[key[0]]].append(chain_q(rows, float(T)))
            for a in arms:
                vs = per_arm[a]
                curves[n][a].append(float(np.mean(vs)) if vs else math.inf)
                curves_best[n][a].append(min(vs) if vs else math.inf)
                curves_std[n][a].append(
                    float(np.std(vs, ddof=1))
                    if len(vs) > 1 and all(math.isfinite(v) for v in vs)
                    else None
                )
                ses = per_arm_se[a]
                curves_se[n][a].append(
                    math.sqrt(sum(s * s for s in ses)) / len(ses)
                    if ses and all(math.isfinite(s) for s in ses)
                    else None
                )

    i600 = int(np.argmin(np.abs(T_GRID - GAIN_T0)))
    print(
        f"{'n':>3} {'arm':>8} {'Q(21s)':>10} {'Q(10min)':>10} {'Q(max)':>10} "
        f"{'gain600':>9}"
    )
    verdicts: dict[int, str | None] = {}
    for n in sizes:
        gains = {}
        for arm in arms:
            q = curves[n][arm]
            if not any(math.isfinite(v) for v in q):
                continue
            if math.isfinite(q[i600]) and math.isfinite(q[-1]):
                gains[arm] = q[i600] - q[-1]
            g = f"{gains[arm]:>9.6f}" if arm in gains else f"{'--':>9}"
            print(f"{n:>3} {arm:>8} {q[0]:>10.6f} {q[i600]:>10.6f} {q[-1]:>10.6f} {g}")
        verdicts[n] = max(gains, key=lambda a: gains[a]) if gains else None
        if verdicts[n] is None:
            continue
        msg = f"    -> larger gain from extra time past {GAIN_T0:.0f}s: {verdicts[n]}"
        if "basic" in gains and "improve" in gains:
            cross = next(
                (
                    float(T_GRID[j])
                    for j in range(len(T_GRID))
                    if curves[n]["improve"][j] < curves[n]["basic"][j] - 1e-12
                ),
                None,
            )
            msg += (
                "; improve first ahead at "
                f"T={'never' if cross is None else f'{cross:.0f}s'}"
            )
        print(msg)

    cols = 3 if len(sizes) <= 6 else 5
    nrows = -(-len(sizes) // cols)
    fig, axes = plt.subplots(
        nrows, cols, figsize=(3.2 * cols, 2.9 * nrows), sharex=True, squeeze=False
    )
    x_ticks = [30, 120, 600, 3600, 14400]
    x_labels = ["0.3s", "1.3s", "6s", "38s", "2.5m"]
    N_CORES = 96
    for ax in axes.flat[len(sizes) :]:
        ax.set_visible(False)
    for ax, n in zip(axes.flat, sizes):
        bars = PAPER.get(n, {})
        bar, prior = bars.get("plus_e"), bars.get("prior")
        finite = [
            q
            for arm in arms
            for src in (curves, curves_best)
            for q in src[n][arm]
            if math.isfinite(q)
        ]
        for i, arm in enumerate(arms):
            ys = np.array([q if math.isfinite(q) else np.nan for q in curves[n][arm]])
            color = ARM_COLORS.get(arm, f"C{i}")
            ax.plot(T_GRID, ys, color=color, marker="o", markersize=3, label=arm)
            sd = np.array(
                [s if s is not None else np.nan for s in curves_std[n][arm]],
                dtype=float,
            )
            if np.isfinite(sd).any():
                ax.fill_between(
                    T_GRID, ys - sd, ys + sd, color=color, alpha=0.15, linewidth=0
                )
            yb = [q if math.isfinite(q) else np.nan for q in curves_best[n][arm]]
            ax.plot(T_GRID, yb, color=color, linestyle="--", linewidth=1.0, alpha=0.8)
        if bar is not None:
            lo = min(bar - 1.5e-3, min(finite, default=bar) - 1e-3)
            ax.set_ylim(lo, lo + 0.015)
            ax.axhline(
                bar,
                color="black",
                linestyle="--",
                linewidth=1.2,
                label="paper +E (GPU reference)",
            )
            ax.axhspan(
                bar - 5e-4,
                bar + 5e-4,
                color="gold",
                alpha=0.45,
                label="±0.0005 of +E (≈3-decimal tie)",
            )
        if prior is not None:
            ax.axhline(
                prior, color="gray", linestyle=":", linewidth=1.2, label="prior SOTA"
            )
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.4f}")
        )
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.set_xscale("log")
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(labelsize=8, labelbottom=True)
        ax.set_title(f"n={n}" + ("" if bar is not None else " (no +E bar)"))
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [
        matplotlib.lines.Line2D([], [], color="gray", linestyle="--", linewidth=1.0),
        matplotlib.patches.Patch(color="gray", alpha=0.25),
    ]
    labels += ["best of champions (uncharged)", "mean ±1 std over champions"]
    axes[0, 0].legend(handles, labels, fontsize=7)
    for ax in axes[0]:
        top = ax.secondary_xaxis(
            "top", functions=(lambda t: t / N_CORES, lambda w: w * N_CORES)
        )
        top.set_xticks([t / N_CORES for t in x_ticks])
        top.set_xticklabels(["30s", "2m", "10m", "1h", "4h"])
        top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        top.tick_params(labelsize=7)
    axes[-1, cols // 2].set_xlabel("wall-clock to result on one 96-core node")
    for ax in axes[:, 0]:
        ax.set_ylabel("best side length L\n(lower = better)")
    fig.suptitle(
        "Expected best hexagon side length L vs time budget — wall-clock on one "
        "96-core node, mean over champions\n"
        "top axis: aggregate CPU-core compute T (restart-parallel arms; chain "
        "arms bounded by their chain wall)\n"
        "basic: paired (duration, L) bootstrap · chains: seed-split k×t split · "
        "+E bar = GPU reference, compute not matched",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_png = RESULTS / "plots" / "budget_curves.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)

    out_json = RESULTS / "budget_curves.json"
    out_json.write_text(
        json.dumps(
            {
                "T_grid": [float(t) for t in T_GRID],
                "chain_t_grid": list(CHAIN_T),
                "estimator": {
                    "basic": (
                        f"paired-duration bootstrap ({N_BOOT} reps, rng seed 0): "
                        "resample real (seconds, L) calls, fill T, best finished "
                        "L; invalid = inf; champion-mean primary"
                    ),
                    "chain": (
                        "even/odd seed-split cross-fit of the (k chains x t "
                        "seconds) split via exact E[min of k]; champion-mean "
                        "primary"
                    ),
                    "gain_T0_s": GAIN_T0,
                    "T_units": (
                        "CPU-core seconds (aggregate compute, restarts/chains "
                        "summed); wall-clock ~ T/96 for restart-parallel arms, "
                        "chain arms bounded by their chain wall"
                    ),
                },
                "curves": {
                    str(n): {
                        a: [q if math.isfinite(q) else None for q in curves[n][a]]
                        for a in arms
                    }
                    for n in sizes
                },
                "best_of_champions_uncharged": {
                    str(n): {
                        a: [q if math.isfinite(q) else None for q in curves_best[n][a]]
                        for a in arms
                    }
                    for n in sizes
                },
                "std_across_champions": {
                    str(n): {a: curves_std[n][a] for a in arms} for n in sizes
                },
                "se_champion_mean": {
                    str(n): {a: curves_se[n][a] for a in arms} for n in sizes
                },
                "support_rows": {
                    str(n): {a: support[n][a] for a in arms if support[n][a]}
                    for n in sizes
                },
                "larger_gain_arm": {str(n): verdicts[n] for n in sizes},
            },
            indent=2,
        )
        + "\n"
    , encoding="utf-8", newline="\n")
    print(f"wrote {out_json}\nwrote {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
