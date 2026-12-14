"""Live training-trajectory plots for Exp G runs (disk storage).

Reads program JSONs from outputs/expG_hexrange/*/storage/*/programs, orders
by created_at (atomic counter is unreliable), and plots best-so-far curves:
aggregate fitness plus per-train-size ratio L_n/sqrt(n). Improve arm solid,
basic arm dashed; one color per seed. Safe to run while runs are live —
read-only.

Usage:
  python plot_progress.py [--runs-dir outputs/expG_hexrange] [--out PNG]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TRAIN_N = (11, 12, 15, 17, 23)
SEED_COLORS = {"101": "tab:blue", "202": "tab:orange", "303": "tab:green"}
# Paper per-instance ImprovEvolve+E records (replay_paper_configs.PAPER) —
# aspirational reference: they came from full per-instance evolution, not a
# single-seed 30 s slice.
PLUS_E = {11: 3.9245, 12: 3.9416, 15: 4.4473, 17: 4.6136, 23: 5.4000}


def load_run(run_dir: Path) -> list[dict]:
    rows = []
    for f in run_dir.glob("storage/*/programs/*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        m = d.get("metrics") or {}
        if "fitness" not in m:
            continue
        rows.append({"created_at": d["created_at"], **m})
    rows.sort(key=lambda r: r["created_at"])
    return rows


def best_so_far(values: list[float]) -> list[float]:
    out, best = [], -math.inf
    for v in values:
        best = max(best, v)
        out.append(best)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir", type=Path, default=REPO / "outputs" / "expG_hexrange"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "results" / "plots" / "progress.png",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    runs = {d.name: load_run(d) for d in sorted(args.runs_dir.iterdir()) if d.is_dir()}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    panels = [("fitness", "aggregate fitness")] + [
        (f"fitness_{n}", f"n={n}: L/sqrt(n)") for n in TRAIN_N
    ]

    for ax, (key, title) in zip(axes.flat, panels):
        for name, rows in runs.items():
            arm, seed = name.rsplit("_s", 1)
            vals = [r[key] for r in rows if key in r and r[key] > -900]
            if not vals:
                continue
            curve = best_so_far(vals)
            if key != "fitness":
                n = int(key.split("_")[1])
                curve = [-v / math.sqrt(n) for v in curve]
            ax.plot(
                range(1, len(curve) + 1),
                curve,
                color=SEED_COLORS.get(seed, "gray"),
                linestyle="-" if arm == "improve" else "--",
                label=name,
                linewidth=1.5,
            )
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if key != "fitness":
            n = int(key.split("_")[1])
            ax.axhline(
                PLUS_E[n] / math.sqrt(n),
                color="black",
                linestyle=":",
                linewidth=1,
                label="paper +E record",
            )
            ax.invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("programs evaluated (creation order)")
    axes[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle(
        "Exp G best-so-far (improve solid, basic dashed; lower is better on per-n panels)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    counts = {k: len(v) for k, v in runs.items()}
    print(json.dumps({"out": str(args.out), "programs": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
