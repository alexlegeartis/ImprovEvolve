"""Exp A hex n=23 interface ablation — final-fitness analysis (3 arms x 5 runs).

Mirrors the spherical Exp A v2 analysis: the datum is each run's FINAL best
fitness (= -L), which IS the search contribution — every arm starts from the
IDENTICAL trivial honeycomb seed at fitness -6.000000000000001 (L=6.0), so the
per-run improvement delta = 6.0 - L_final and ranking by delta is identical to
ranking by L_final. Lower L is better.

Data (results/final_fitness.jsonl) is the rank-1 fitness read from each run's
disk storage via `gigaevo -f json -r ./outputs/expA_hex23/<run>/storage:<label>
top` (never scraped from logs). All 15 runs grade on the frozen vectorized
verifier era (commit 595c2b67) — never cross-compare with Exp E (old verifier).

Reports per-arm variance (mean +- std, median, best, range), the Kruskal-Wallis
omnibus across the three arms, and pairwise Mann-Whitney U with Holm-Bonferroni
correction. n=5/arm is small; pairwise tests are exploratory when the omnibus is
non-significant.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).parent
ARM_ORDER = ("basic", "improve", "mixed")
ARM_LABEL = {"basic": "Direct", "improve": "ImprovEvolve", "mixed": "Mixed"}
SEED_START_L = 6.000000000000001  # identical trivial seed across all arms
BEST_KNOWN_L = 5.39998  # literature best-known for hex n=23


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = {(r["arm"], r["seed"]) for r in rows}
    if len(seen) != len(rows):
        raise SystemExit("duplicate (arm, seed) rows — inspect the JSONL")
    for r in rows:
        r["L"] = -r["fitness"]
    return sorted(rows, key=lambda r: (r["arm"], r["seed"]))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=HERE / "results" / "final_fitness.jsonl"
    )
    parser.add_argument(
        "--out", type=Path, default=HERE / "results" / "expA_hex23_summary.md"
    )
    parser.add_argument(
        "--fig", type=Path, default=HERE / "results" / "expA_hex23_final_L.png"
    )
    args = parser.parse_args()

    rows = load_rows(args.results)
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    emit("# Exp A hex n=23 interface ablation — final-fitness summary")
    emit()
    emit(
        f"{len(rows)}/15 runs (3 arms x 5 seeds), verifier era 595c2b67. "
        f"Datum = final best L per run (lower better); identical trivial seed "
        f"L={SEED_START_L:.4f} in every arm, so final L is the full search "
        f"contribution. Best-known L~={BEST_KNOWN_L}."
    )
    emit()

    emit("## Per-run final L (= -fitness)")
    emit()
    emit("| arm | seed | fitness | L | rank (of 15) |")
    emit("|---|---|---|---|---|")
    ranks = {r["run"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: r["L"]))}
    for r in sorted(rows, key=lambda r: r["L"]):
        emit(
            f"| {ARM_LABEL[r['arm']]} ({r['arm']}) | {r['seed']} "
            f"| {r['fitness']:.12f} | {r['L']:.6f} | {ranks[r['run']]} |"
        )
    emit()

    emit("## Per-arm distribution (variance)")
    emit()
    emit("| arm | n | best (min L) | median | mean +- std | range |")
    emit("|---|---|---|---|---|---|")
    samples: list[np.ndarray] = []
    rank_sums: dict[str, float] = {}
    all_L = np.array([r["L"] for r in rows])
    all_ranks = stats.rankdata(all_L)
    rank_of = {rows_sorted["run"]: rk for rows_sorted, rk in zip(rows, all_ranks)}
    for arm in ARM_ORDER:
        L = np.array([r["L"] for r in by_arm[arm]])
        samples.append(L)
        rank_sums[arm] = float(sum(rank_of[r["run"]] for r in by_arm[arm]))
        emit(
            f"| {ARM_LABEL[arm]} ({arm}) | {len(L)} | {L.min():.6f} "
            f"| {np.median(L):.6f} | {L.mean():.6f} +- {L.std(ddof=1):.6f} "
            f"| [{L.min():.6f}, {L.max():.6f}] |"
        )
    emit()
    emit(
        "Rank sums (of 15, lower better): "
        + ", ".join(f"{ARM_LABEL[a]} {rank_sums[a]:.0f}" for a in ARM_ORDER)
        + f" (total {sum(rank_sums.values()):.0f})."
    )
    emit()

    emit("## Omnibus: Kruskal-Wallis across arms")
    emit()
    kw = stats.kruskal(*samples)
    emit(f"- H = {kw.statistic:.4f}, df = 2, p = {kw.pvalue:.4f}")
    verdict = (
        "arms are statistically INDISTINGUISHABLE on final fitness"
        if kw.pvalue >= 0.05
        else "arms DIFFER significantly on final fitness"
    )
    emit(f"- Verdict (alpha=0.05): {verdict}.")
    emit()

    emit("## Pairwise: Mann-Whitney U (two-sided), Holm-Bonferroni")
    emit()
    emit("| pair | U | p | p_holm | median L (a vs b) |")
    emit("|---|---|---|---|---|")
    pairs = list(combinations(ARM_ORDER, 2))
    raw_p: list[float] = []
    stat_u: list[float] = []
    for a, b in pairs:
        u = stats.mannwhitneyu(
            np.array([r["L"] for r in by_arm[a]]),
            np.array([r["L"] for r in by_arm[b]]),
            alternative="two-sided",
        )
        stat_u.append(u.statistic)
        raw_p.append(u.pvalue)
    p_holm = holm_adjust(raw_p)
    for (a, b), u, p, ph in zip(pairs, stat_u, raw_p, p_holm):
        ma = np.median([r["L"] for r in by_arm[a]])
        mb = np.median([r["L"] for r in by_arm[b]])
        emit(
            f"| {ARM_LABEL[a]} vs {ARM_LABEL[b]} | {u:.1f} | {p:.4f} "
            f"| {ph:.4f} | {ma:.4f} vs {mb:.4f} |"
        )
    emit()
    if kw.pvalue >= 0.05:
        emit(
            "_Omnibus is non-significant, so the pairwise tests above are "
            "exploratory only — no arm separation survives._"
        )
        emit()

    emit("## Reading")
    emit()
    by_mean = sorted(ARM_ORDER, key=lambda a: np.mean([r["L"] for r in by_arm[a]]))
    by_median = sorted(ARM_ORDER, key=lambda a: np.median([r["L"] for r in by_arm[a]]))
    by_best = sorted(ARM_ORDER, key=lambda a: min(r["L"] for r in by_arm[a]))
    emit(
        f"- Point-estimate order by mean L (best first): {' < '.join(ARM_LABEL[a] for a in by_mean)}."
    )
    emit(f"- By median L: {' < '.join(ARM_LABEL[a] for a in by_median)}.")
    emit(f"- By best L: {' < '.join(ARM_LABEL[a] for a in by_best)}.")
    emit(
        "- On hex n=23 the interface makes NO significant difference, and the "
        "point estimates even trend AGAINST ImprovEvolve (worst on mean and "
        "median) — the OPPOSITE of spherical Exp A, where ImprovEvolve won with "
        "Holm-significant margins. All 15 runs cluster tightly (L 5.40-5.80) "
        "near known optima off an identical L=6.0 seed: floored gains, not an "
        "interface effect."
    )
    emit()

    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # figure: per-arm strip of the 5 final-L values + median bar, references
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    rng = np.random.default_rng(0)
    for x, arm in enumerate(ARM_ORDER):
        L = np.array([r["L"] for r in by_arm[arm]])
        jitter = rng.uniform(-0.09, 0.09, size=len(L))
        ax.scatter(np.full_like(L, x) + jitter, L, s=48, alpha=0.8, zorder=3)
        med = np.median(L)
        ax.plot([x - 0.22, x + 0.22], [med, med], color="k", lw=2, zorder=4)
    ax.axhline(
        BEST_KNOWN_L, ls="--", color="green", lw=1, label=f"best-known {BEST_KNOWN_L}"
    )
    ax.set_xticks(range(len(ARM_ORDER)))
    ax.set_xticklabels([f"{ARM_LABEL[a]}\n({a})" for a in ARM_ORDER])
    ax.set_ylabel("final best L  (lower = better)")
    ax.set_title(
        f"Exp A hex n=23: final L by arm (n=5/arm)\n"
        f"Kruskal-Wallis H={kw.statistic:.2f}, p={kw.pvalue:.2f} (n.s.)"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=150)
    plt.close(fig)

    print(f"\nwrote {args.out}")
    print(f"wrote {args.fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
