"""Test76 held-out summary infographic, rebuilt only from the serialized ledger.

Reads results/heldout_test76.jsonl (6 candidates x seeds {17,29,43}, 600 s
x 76 held-out configs each) and renders a 3-panel figure:
  1. pooled fitness per candidate (per-seed points, mean +/- 1 std);
  2. consistency: fraction of configs improved + per-config median gain,
     with the reuse-gate reading (positive pooled mean AND median);
  3. sorted per-config gain profiles (symlog) exposing tail shape.

Usage: python plot_test76_summary.py [ledger.jsonl] [out.png]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent

COLORS = {
    "v1_improve_r1": "#d62728",
    "v1_improve_r1_seed": "#ff7f0e",
    "improve_r2": "#1f77b4",
    "mixed_r5": "#9467bd",
    "basic_r3": "#2ca02c",
    "generic_bh": "#7f7f7f",
}


def main() -> int:
    ledger = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else HERE / "results" / "heldout_test76.jsonl"
    )
    out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else HERE / "results" / "plots" / "test76_summary.png"
    )
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]

    fitness: dict[str, list[float]] = {}
    gains: dict[str, list[float]] = {}
    for r in rows:
        fitness.setdefault(r["candidate"], []).append(r["metrics"]["fitness"])
        gains.setdefault(r["candidate"], []).extend(c["gain"] for c in r["per_config"])
    order = sorted(fitness, key=lambda c: -float(np.mean(fitness[c])))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 5.2))
    ypos = np.arange(len(order))[::-1]

    for y, cand in zip(ypos, order):
        f = np.array(fitness[cand])
        c = COLORS.get(cand, "#333333")
        ax1.barh(
            y,
            f.mean(),
            xerr=f.std(ddof=1),
            color=c,
            alpha=0.55,
            height=0.6,
            error_kw={"elinewidth": 1.2, "capsize": 3},
        )
        ax1.scatter(
            f, [y] * len(f), color=c, s=22, zorder=3, edgecolor="white", linewidth=0.5
        )
    ax1.set_yticks(ypos, order, fontsize=9)
    ax1.set_xlabel("pooled fitness (76 held-out configs)")
    ax1.set_title(
        "Pooled fitness per candidate\n(dots = seeds 17/29/43, bar = mean ± 1 std)",
        fontsize=10,
    )
    ax1.grid(axis="x", alpha=0.3)

    for y, cand in zip(ypos, order):
        g = np.array(gains[cand])
        frac, med = float(np.mean(g > 0)), float(np.median(g))
        gate = np.mean(g) > 0 and med > 0
        c = COLORS.get(cand, "#333333")
        ax2.barh(y, frac, color=c, alpha=0.55, height=0.6)
        ax2.annotate(
            f"med {med:+.1e}  {'GATE PASS' if gate else 'gate fail'}",
            (frac, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            fontweight="bold" if gate else "normal",
        )
    ax2.axvline(0.5, color="k", linestyle=":", linewidth=0.8)
    ax2.set_yticks(ypos, order, fontsize=9)
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("fraction of configs improved (gain > 0)")
    ax2.set_title(
        "Consistency + reuse gate\n(gate = positive pooled mean AND median gain)",
        fontsize=10,
    )
    ax2.grid(axis="x", alpha=0.3)

    for cand in order:
        g = np.sort(np.array(gains[cand]))[::-1]
        ax3.plot(
            np.arange(1, len(g) + 1),
            g,
            color=COLORS.get(cand, "#333333"),
            linewidth=1.4,
            label=cand,
        )
    ax3.axhline(0.0, color="k", linewidth=0.8)
    ax3.set_yscale("symlog", linthresh=1e-5)
    ax3.set_xlabel("config × seed rank (76 configs × 3 seeds, sorted by gain)")
    ax3.set_ylabel("per-config gain (symlog)")
    ax3.set_title(
        "Gain profiles: tail shape\n(v1 champion = few big wins; seed = many small ones)",
        fontsize=10,
    )
    ax3.legend(fontsize=7.5, loc="upper right")
    ax3.grid(alpha=0.3)

    n_seeds = len(next(iter(fitness.values())))
    fig.suptitle("Exp C spherical held-out TEST76 — final results", fontsize=13, y=1.0)
    fig.text(
        0.5,
        0.005,
        f"{len(rows)} runs = {len(order)} candidates × {n_seeds} seeds, 600 s × 76 held-out configs each; "
        "all runs valid, 0 dead configs; gains vs best-known (Cohn) start, μ_Cohn ≈ 0.43909",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
