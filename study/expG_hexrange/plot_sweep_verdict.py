"""Deployment-sweep verdict figure: per-arm best L minus the paper +E bar.

Reads results/sweep_vs_bars.json (written by compare_sweep_to_bars.py) and
plots, for each n, the replayed best L of each arm relative to the paper
ImprovEvolve+E record (zero line). Shaded band = replay tolerance (5e-5);
green bands = train sizes. Negative = below the published record.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent / "results"
TRAIN_N = (11, 12, 15, 17, 23)
TOL = 5e-5


def main() -> int:
    rows = json.loads((RESULTS / "sweep_vs_bars.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(12, 5))
    for arm, color, marker in (
        ("basic", "tab:green", "o"),
        ("improve", "tab:red", "s"),
    ):
        pts = [
            (r["n"], (r["arm_best"][arm] - r["bars"]["plus_e"]) * 1e3)
            for r in rows
            if r["arm_best"].get(arm) is not None
            and r["bars"].get("plus_e") is not None
        ]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=color,
            marker=marker,
            markersize=5,
            linewidth=1.2,
            label=f"{arm} arm best (100 seeds x 20 s)",
        )
    ns = [r["n"] for r in rows]
    ax.axhline(0.0, color="black", linewidth=1.0, label="paper +E record")
    ax.axhspan(
        -TOL * 1e3, TOL * 1e3, color="gray", alpha=0.25, label="replay tol (5e-5)"
    )
    ax.axhspan(-0.5, 0.5, color="gold", alpha=0.12, label="3-decimal round band")
    for n in TRAIN_N:
        ax.axvspan(n - 0.25, n + 0.25, color="green", alpha=0.08)
    ax.set_xticks(sorted(ns))
    ax.set_xlabel(
        "n (green bands = train sizes; all other sizes never gave fitness signal)"
    )
    ax.set_ylabel("best L − paper +E record  [×10⁻³]")
    ax.set_title(
        "Exp G deployment sweep vs paper records "
        "(range-trained champions, certificates replay-verified)"
    )
    ax.set_ylim(-1.5, 20)
    for r in rows:
        for arm in ("basic", "improve"):
            v = r["arm_best"].get(arm)
            bar = r["bars"].get("plus_e")
            if v is not None and bar is not None and (v - bar) * 1e3 > 20:
                ax.annotate(
                    f"{arm} {(v - bar) * 1e3:+.0f}",
                    (r["n"], 19.2),
                    ha="center",
                    fontsize=7,
                    color="tab:red",
                )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = RESULTS / "plots" / "deployment_vs_bars.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
