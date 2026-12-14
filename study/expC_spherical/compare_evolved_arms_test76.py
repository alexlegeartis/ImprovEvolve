"""Head-to-head comparison of the re-evolved arms on the test76 ledger.

Compares ONLY the freshly re-evolved candidates — ImprovEvolve (improve_r2),
Direct GigaEvo (basic_r3), Mixed (mixed_r5) — with the tuned Generic-BH
baseline as reference. The v1 champion/seed rows are excluded by design
(they serve as baselines, not as arms of this comparison).

Metric = FLOORED per-config gain, max(gain, 0), per the user directive
2026-07-19 ("negative gain does not matter: it can be truncated to 0"):
deployment keeps the starting configuration when the improver made it
worse, so raw negative gains are not real losses. The ledger serializes
gain_floored per config; consistency with max(gain, 0) is asserted.

All candidates ran the identical 76 held-out configs x seeds {17,29,43},
so every test is PAIRED at the config level (floored gains averaged over
seeds, N = 76 paired observations per comparison):
  - mean difference + 95% bootstrap CI (10k resamples of configs) and a
    sign-flip permutation p-value for the mean;
  - Wilcoxon signed-rank (zero_method=pratt) for the rank/median story,
    Holm-corrected over the 6 pairs;
  - win/tie/loss config counts;
  - Friedman test across all 4 arms.

Fitness units follow metrics.gain_floored = 100 x mean floored gain.

Usage: python compare_evolved_arms_test76.py [ledger.jsonl] [out.png]
Writes the figure plus results/test76_evolved_arms_stats.json.
"""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).parent

ARMS = ["improve_r2", "basic_r3", "mixed_r5", "generic_bh"]
LABELS = {
    "improve_r2": "ImprovEvolve",
    "basic_r3": "Direct GigaEvo",
    "mixed_r5": "Mixed",
    "generic_bh": "Generic-BH (tuned)",
}
COLORS = {
    "improve_r2": "#1f77b4",
    "basic_r3": "#2ca02c",
    "mixed_r5": "#9467bd",
    "generic_bh": "#7f7f7f",
}
SCALE = 100.0  # metrics.gain_floored = 100 x mean floored per-config gain


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def main() -> int:
    ledger = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else HERE / "results" / "heldout_test76.jsonl"
    )
    out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else HERE / "results" / "plots" / "test76_evolved_arms.png"
    )
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]

    cfgkey = None
    per_seed: dict[str, dict[int, np.ndarray]] = {}
    for r in rows:
        if r["candidate"] not in ARMS:
            continue
        key = [(c["dimension"], c["count"]) for c in r["per_config"]]
        if cfgkey is None:
            cfgkey = key
        assert key == cfgkey, "config order mismatch across rows"
        assert all(
            abs(c["gain_floored"] - max(c["gain"], 0.0)) < 1e-15
            for c in r["per_config"]
        )
        per_seed.setdefault(r["candidate"], {})[r["seed"]] = np.array(
            [c["gain_floored"] for c in r["per_config"]]
        )
    seeds = sorted(next(iter(per_seed.values())).keys())
    cfg = {a: SCALE * np.mean([per_seed[a][s] for s in seeds], axis=0) for a in ARMS}
    pooled = {a: np.array([SCALE * per_seed[a][s].mean() for s in seeds]) for a in ARMS}

    rng = np.random.default_rng(0)
    pairs = list(combinations(ARMS, 2))
    comp = []
    for a, b in pairs:
        d = cfg[a] - cfg[b]
        boots = np.array(
            [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)]
        )
        flips = rng.choice([-1.0, 1.0], size=(20_000, len(d)))
        hits = int(np.sum(np.abs((flips * d).mean(axis=1)) >= abs(d.mean())))
        perm_p = (1 + hits) / (1 + len(flips))
        comp.append(
            {
                "a": a,
                "b": b,
                "mean_diff": float(d.mean()),
                "ci_lo": float(np.percentile(boots, 2.5)),
                "ci_hi": float(np.percentile(boots, 97.5)),
                "perm_p_mean": perm_p,
                "wilcoxon_p": float(stats.wilcoxon(d, zero_method="pratt").pvalue),
                "wins": int((d > 0).sum()),
                "ties": int((d == 0).sum()),
                "losses": int((d < 0).sum()),
            }
        )
    for kind in ("perm_p_mean", "wilcoxon_p"):
        for c, adj in zip(comp, holm([c[kind] for c in comp])):
            c[kind + "_holm"] = adj
    friedman = stats.friedmanchisquare(*[cfg[a] for a in ARMS])

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.5, 10))
    ypos = np.arange(len(ARMS))[::-1]

    for y, a in zip(ypos, ARMS):
        f = pooled[a]
        ax1.barh(
            y,
            f.mean(),
            xerr=f.std(ddof=1),
            color=COLORS[a],
            alpha=0.55,
            height=0.6,
            error_kw={"elinewidth": 1.2, "capsize": 3},
        )
        ax1.scatter(
            f,
            [y] * len(f),
            color=COLORS[a],
            s=26,
            zorder=3,
            edgecolor="white",
            linewidth=0.5,
        )
    ax1.set_yticks(ypos, [LABELS[a] for a in ARMS], fontsize=10)
    ax1.set_xlabel("pooled floored fitness (100 × mean max(gain, 0), 76 configs)")
    ax1.set_title(
        "A. Pooled held-out floored fitness\n(dots = seeds 17/29/43, bar = mean ± 1 std)",
        fontsize=11,
    )
    ax1.grid(axis="x", alpha=0.3)

    ypos6 = np.arange(len(comp))[::-1]
    for y, c in zip(ypos6, comp):
        sig = c["ci_lo"] > 0 or c["ci_hi"] < 0
        color = "#d62728" if sig else "#7f7f7f"
        ax2.errorbar(
            c["mean_diff"],
            y,
            xerr=[[c["mean_diff"] - c["ci_lo"]], [c["ci_hi"] - c["mean_diff"]]],
            fmt="o",
            color=color,
            capsize=4,
            markersize=6,
        )
        ax2.annotate(
            f"perm p={c['perm_p_mean']:.3g} (Holm {c['perm_p_mean_holm']:.3g})",
            (c["ci_hi"], y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            fontweight="bold" if sig else "normal",
        )
    ax2.axvline(0, color="k", linewidth=0.9)
    ax2.set_yticks(
        ypos6, [f"{LABELS[c['a']]} − {LABELS[c['b']]}" for c in comp], fontsize=9
    )
    ax2.set_xlim(right=ax2.get_xlim()[1] * 1.9)
    ax2.set_xlabel("paired mean fitness difference (95% bootstrap CI, N=76 configs)")
    ax2.set_title(
        "B. MEAN story: paired difference forest plot\n"
        f"(red = CI excludes 0; Friedman across arms p={friedman.pvalue:.2g})",
        fontsize=11,
    )
    ax2.grid(axis="x", alpha=0.3)

    hx, hy = cfg["basic_r3"], cfg["improve_r2"]
    win, loss = hy > hx, hy < hx
    tie = ~win & ~loss
    ax3.scatter(
        hx[win], hy[win], color="#1f77b4", s=24, alpha=0.8, label="ImprovEvolve wins"
    )
    ax3.scatter(
        hx[loss], hy[loss], color="#2ca02c", s=24, alpha=0.8, label="Direct wins"
    )
    ax3.scatter(
        hx[tie],
        hy[tie],
        color="#7f7f7f",
        s=18,
        alpha=0.6,
        label=f"ties ({int(tie.sum())}, both floored to 0)",
    )
    lim = max(np.abs(np.concatenate([hx, hy]))) * 1.3
    ax3.plot([0, lim], [0, lim], color="k", linewidth=0.8, linestyle=":")
    ax3.set_xscale("symlog", linthresh=1e-3)
    ax3.set_yscale("symlog", linthresh=1e-3)
    ax3.set_xlim(-2e-4, lim)
    ax3.set_ylim(-2e-4, lim)
    ax3.set_xlabel("Direct GigaEvo per-config floored fitness")
    ax3.set_ylabel("ImprovEvolve per-config floored fitness")
    hh = next(c for c in comp if c["a"] == "improve_r2" and c["b"] == "basic_r3")
    ax3.set_title(
        "C. Head-to-head per config (floored)\n"
        f"ImprovEvolve wins {hh['wins']}, ties {hh['ties']}, "
        f"loses only {hh['losses']} of 76",
        fontsize=11,
    )
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(alpha=0.3)

    for y, c in zip(ypos6, comp):
        ax4.barh(y, c["wins"], color="#1f77b4", alpha=0.75, height=0.6)
        ax4.barh(
            y,
            c["losses"],
            left=c["wins"] + c["ties"],
            color="#d62728",
            alpha=0.65,
            height=0.6,
        )
        ax4.annotate(
            f"{c['wins']} / {c['losses']}   Wilcoxon p={c['wilcoxon_p']:.3g} "
            f"(Holm {c['wilcoxon_p_holm']:.3g})",
            (77, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            fontweight="bold" if c["wilcoxon_p_holm"] < 0.05 else "normal",
        )
    ax4.axvline(38, color="k", linestyle=":", linewidth=0.9)
    ax4.set_yticks(
        ypos6,
        [f"{LABELS[c['a']]} vs {LABELS[c['b']]}" for c in comp],
        fontsize=9,
    )
    ax4.set_xlim(0, 132)
    ax4.set_xlabel("configs won (blue = first arm, red = second arm; of 76)")
    ax4.set_title(
        "D. RANK story: per-config win counts\n"
        "(dotted line = 38 = even split; Wilcoxon signed-rank, Holm-corrected)",
        fontsize=11,
    )
    ax4.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "TEST76 held-out, FLOORED gains: re-evolved arms head-to-head "
        "(ImprovEvolve vs Direct vs Mixed, Generic-BH reference)",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.005,
        "Floored fitness = 100 × mean max(gain, 0) vs best-known (Cohn) start — "
        "deployment keeps the start when an improver degrades it; paired at config "
        "level (mean over seeds 17/29/43; N=76 per comparison); bootstrap = 10k "
        "config resamples; permutation = 20k sign flips (add-one p); v1 "
        "champion/seed rows excluded (baselines, not arms)",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}")

    stats_out = HERE / "results" / "test76_evolved_arms_stats.json"
    stats_out.write_text(
        json.dumps(
            {
                "arms": ARMS,
                "pooled_fitness_per_seed": {a: pooled[a].tolist() for a in ARMS},
                "friedman_p": float(friedman.pvalue),
                "pairwise": comp,
            },
            indent=2,
        )
    , encoding="utf-8", newline="\n")
    print(f"wrote {stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
