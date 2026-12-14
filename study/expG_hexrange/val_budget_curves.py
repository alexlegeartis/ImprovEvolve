"""Validation fitness vs grading budget for all six Exp G champions.

Regrades every champion through the FROZEN evolution-time grader — the same
Algorithm-1 controller (improve arm) / run_direct (basic arm), sandbox,
verifier, acceptance rule, grading seed and train sizes {11,12,15,17,23} that
evolution used — at several per-size budgets around the protocol's 30 s. This
answers two questions at once: (a) was the training-time improve-vs-basic
comparison sensitive to the grading budget, and (b) confirms in the positive
that champions grade sanely under the correct validation loop (the buggy
chained-improve loop existed only in sweep_champions.py, never in grading).

Usage: python val_budget_curves.py [--budgets 10 30 90 300] [--workers 6]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVOLUTION_BUDGET_S = 30.0


def run_one(task: tuple[str, str, float]) -> dict:
    champ, arm, seconds = task
    from sweep_champions import _load_class

    from study.benchmarks.hex_range_grading import (
        grade_range_controller,
        grade_range_direct,
    )
    from study.common.adapters import ModularAdapter

    t0 = time.monotonic()
    cls = _load_class(champ)
    try:
        if arm == "improve":
            metrics = grade_range_controller(ModularAdapter, cls, seconds=seconds)
        else:
            metrics = grade_range_direct(cls, seconds=seconds)
        err = None
    except Exception as exc:
        metrics, err = {}, f"{type(exc).__name__}: {exc}"
    row = {
        "champ": champ,
        "run": Path(champ).parent.name,
        "arm": arm,
        "budget_s": seconds,
        "wall_s": round(time.monotonic() - t0, 1),
        **{k: v for k, v in metrics.items() if not k.startswith("fitness_")},
        "per_n": {k: v for k, v in metrics.items() if k.startswith("fitness_")},
    }
    if err:
        row["error"] = err
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--budgets", type=float, nargs="+", default=[10.0, 30.0, 90.0, 300.0]
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "val_budget.jsonl"
    )
    args = parser.parse_args()

    champs = []
    for run_dir in sorted((HERE / "champions").iterdir()):
        prog = next(run_dir.glob("top_1_*.py"))
        champs.append((str(prog.resolve()), run_dir.name.rsplit("_s", 1)[0]))

    done = set()
    rows = []
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["champ"], row["budget_s"]))
            rows.append(row)

    tasks = sorted(
        (
            (champ, arm, b)
            for champ, arm in champs
            for b in args.budgets
            if (champ, b) not in done
        ),
        key=lambda t: -t[2],
    )
    print(f"{len(tasks)} gradings to run ({len(done)} ledgered)", flush=True)

    with (
        args.ledger.open("a") as ledger,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for row in pool.map(run_one, tasks):
            ledger.write(json.dumps(row) + "\n")
            ledger.flush()
            rows.append(row)
            print(
                f"{row['run']:>12} @{row['budget_s']:>5.0f}s/size -> "
                f"fitness {row.get('fitness', float('nan')):.6f} "
                f"({row['wall_s']:.0f}s wall)",
                flush=True,
            )

    fig, ax = plt.subplots(figsize=(8, 5.5))
    arm_style = {"basic": "tab:green", "improve": "tab:red"}
    # The all-invalid sentinel (-1000) is a real outcome — basic's solve() needs
    # ~21 s, so tiny budgets grade INVALID — but it would crush the y scale, so
    # it becomes an annotation rather than a point.
    sane = [r for r in rows if r.get("fitness", -1e9) > -50.0]
    dead: dict[str, set[float]] = {a: set() for a in arm_style}
    for row in rows:
        if "fitness" in row and row["fitness"] <= -50.0:
            dead[row["arm"]].add(row["budget_s"])
    # Partial-validity grades (some sizes invalid, so the +1/invalid penalty
    # puts them far below the fully-valid band): keep them on the thin lines
    # but zoom the axis to the band and let them run off-scale, annotated.
    band = [r["fitness"] for r in sane if r["fitness"] > -2.0]
    offscale = [r for r in sane if r["fitness"] <= -2.0]
    by_arm: dict[str, dict[float, list[float]]] = {a: {} for a in arm_style}
    for row in sane:
        by_arm[row["arm"]].setdefault(row["budget_s"], []).append(row["fitness"])
        run_pts = sorted(
            (r["budget_s"], r["fitness"]) for r in sane if r["run"] == row["run"]
        )
        ax.plot(
            [p[0] for p in run_pts],
            [p[1] for p in run_pts],
            color=arm_style[row["arm"]],
            alpha=0.35,
            linewidth=1,
        )
    notes = [
        f"{arm}: graded INVALID at {sorted(bs)}s/size" for arm, bs in dead.items() if bs
    ]
    notes += [
        f"{r['run']} @ {r['budget_s']:.0f}s: fitness {r['fitness']:.2f} "
        f"({r.get('n_valid', '?')}/5 sizes valid, off-scale)"
        for r in offscale
    ]
    if notes:
        ax.text(
            0.02,
            0.03,
            "\n".join(notes),
            transform=ax.transAxes,
            fontsize=8,
            color="dimgray",
        )
    for arm, color in arm_style.items():
        pts = sorted(
            (b, sum(v) / len(v)) for b, v in by_arm[arm].items() if len(v) == 3
        )
        if pts:
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=color,
                marker="o",
                linewidth=2.5,
                label=f"{arm} (mean of 3 champions)",
            )
    ax.axvline(
        EVOLUTION_BUDGET_S,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label="budget used during evolution (30s)",
    )
    if band:
        ax.set_ylim(min(band) - 0.004, max(band) + 0.002)
    budgets = sorted({r["budget_s"] for r in rows})
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b:.0f}s" for b in budgets])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("validation budget per size [s]")
    ax.set_ylabel("validation fitness  −(mean L/√n + 1·#invalid)   (higher = better)")
    ax.set_title(
        "Frozen validation grader (Algorithm-1 controller) vs grading budget\n"
        "thin lines = individual champions, thick = arm mean, train sizes "
        "{11,12,15,17,23}"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = HERE / "results" / "plots" / "val_budget_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
