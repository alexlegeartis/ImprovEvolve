"""Exp G generalization analysis: train vs holdout vs beyond-range.

Combines the per-run train-side champion metrics (champions_summary.json)
with the post-hoc holdout gradings (holdout_<run>.json, all under the same
frozen 30 s/size protocol) and the expF r303 reference row
(holdout_expF_r303.json, full 11-30 grid). Produces:

  1. results/generalization_table.json — per champion, L/sqrt(n) at every n.
  2. Headline: per-arm train-vs-holdout gap (mean L/sqrt(n) on {13,14,16}
     minus mean on train sizes) — preregistered in the 2026-07-18 amendment.
  3. results/plots/generalization.png — L/sqrt(n) vs n, improve solid /
     basic dashed / r303 dash-dot, paper +E records dotted, size-role bands.

Run only after all holdout_*.json files exist.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "study" / "expF_hexgen"))
from replay_paper_configs import PAPER  # noqa: E402

TRAIN_N = (11, 12, 15, 17, 23)
HOLDOUT_N = (13, 14, 16)
POST_HOC = (18, 19, 20, 21, 22)
BEYOND = (24, 25, 26, 27, 28, 29, 30)
RUNS = [
    "improve_s101",
    "improve_s202",
    "improve_s303",
    "basic_s101",
    "basic_s202",
    "basic_s303",
]
SEED_COLORS = {"101": "tab:blue", "202": "tab:orange", "303": "tab:green"}


def ratios_from_metrics(metrics: dict) -> dict[int, float]:
    out = {}
    for k, v in metrics.items():
        if k.startswith("fitness_") and v > -900:
            n = int(k.split("_")[1])
            out[n] = -v / math.sqrt(n)
    return out


def main() -> int:
    champs = {
        r["run"]: r
        for r in json.loads((HERE / "results" / "champions_summary.json").read_text(encoding="utf-8"))
    }

    table: dict[str, dict[int, float]] = {}
    for run in RUNS:
        train = {
            int(n): float(L) / math.sqrt(int(n))
            for n, L in champs[run]["per_n_L"].items()
        }
        hold = json.loads((HERE / "results" / f"holdout_{run}.json").read_text(encoding="utf-8"))
        table[run] = {**train, **ratios_from_metrics(hold["metrics"])}

    r303 = json.loads((HERE / "results" / "holdout_expF_r303.json").read_text(encoding="utf-8"))
    table["expF_r303"] = ratios_from_metrics(r303["metrics"])

    rows = []
    print(f"{'run':>12} | train | holdout | gap (hold-train) | beyond")
    for run in RUNS + ["expF_r303"]:
        t = table[run]
        mean = lambda ns: (  # noqa: E731
            sum(t[n] for n in ns if n in t) / len([n for n in ns if n in t])
            if any(n in t for n in ns)
            else None
        )
        train_m, hold_m, beyond_m = mean(TRAIN_N), mean(HOLDOUT_N), mean(BEYOND)
        gap = None if (train_m is None or hold_m is None) else hold_m - train_m
        n_missing = [n for n in TRAIN_N + HOLDOUT_N + POST_HOC + BEYOND if n not in t]
        rows.append(
            {
                "run": run,
                "ratios": {str(n): t[n] for n in sorted(t)},
                "train_mean": train_m,
                "holdout_mean": hold_m,
                "beyond_mean": beyond_m,
                "gap_holdout_minus_train": gap,
                "invalid_sizes": n_missing,
            }
        )
        fmt = lambda x: "  --  " if x is None else f"{x:.4f}"  # noqa: E731
        print(
            f"{run:>12} | {fmt(train_m)} | {fmt(hold_m)} | {fmt(gap)} | {fmt(beyond_m)}"
            + (f"  INVALID at {n_missing}" if n_missing else "")
        )

    out = HERE / "results" / "generalization_table.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(figsize=(12, 6))
    all_n = list(range(11, 31))
    for run in RUNS:
        arm, seed = run.rsplit("_s", 1)
        t = table[run]
        ns = [n for n in all_n if n in t]
        ax.plot(
            ns,
            [t[n] for n in ns],
            color=SEED_COLORS[seed],
            linestyle="-" if arm == "improve" else "--",
            marker="o",
            markersize=3,
            linewidth=1.3,
            label=run,
        )
    t = table["expF_r303"]
    ns = [n for n in all_n if n in t]
    ax.plot(
        ns,
        [t[n] for n in ns],
        color="black",
        linestyle="-.",
        marker="s",
        markersize=3,
        linewidth=1.3,
        label="expF r303 (reference)",
    )
    paper_ns = [n for n in all_n if PAPER[n]["plus_e"] is not None]
    ax.plot(
        paper_ns,
        [PAPER[n]["plus_e"] / math.sqrt(n) for n in paper_ns],
        color="red",
        linestyle=":",
        linewidth=1.5,
        label="paper +E record",
    )
    for n in TRAIN_N:
        ax.axvspan(n - 0.25, n + 0.25, color="green", alpha=0.08)
    for n in HOLDOUT_N:
        ax.axvspan(n - 0.25, n + 0.25, color="purple", alpha=0.10)
    ax.set_xticks(all_n)
    ax.set_xlabel("n (green bands = train sizes, purple = sealed holdout)")
    ax.set_ylabel("L / sqrt(n)  (lower is better)")
    ax.set_title(
        "Exp G generalization: 30 s/size post-hoc grading "
        "(improve solid, basic dashed, r303 dash-dot)"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig_path = HERE / "results" / "plots" / "generalization.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=130)
    print(f"wrote {out}\nwrote {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
