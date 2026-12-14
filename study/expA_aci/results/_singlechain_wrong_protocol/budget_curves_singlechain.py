"""Test-time compute-scaling curves for Exp A ACI, N=50000 (3 arms x 3 seeds).

Re-grades each run's evolved champion through the FROZEN grading harness
(study.benchmarks.aci_grading -- the same controller, sandbox, verifier,
acceptance rule and grading seed evolution the runs used) across a ladder of
wall-clock budgets, and plots achieved quality (autocorrelation ratio C, higher
= better) against the compute budget. This is the test-time compute-scaling
plot: not the evolution trajectory, but "give the evolved optimizer more eval
budget and watch its solution improve", with every arm compared at the SAME
total budget.

The single budget axis is wall-clock seconds, and each arm spends it exactly as
its interface prescribes (study.common.controller):

  - improve / mixed: Stage A runs the seed round, then Stage B repeats the K-step
    sigma ladder round after round until the clock runs out -- so more budget
    buys more T x K transitions;
  - basic: repeated seeded solve() restarts until the clock runs out -- so more
    budget buys more restarts.

The achieved count per grade is recorded (metrics.proposals == the T x K
transition count for improve/mixed, the restart count for basic), giving a
load-invariant companion axis alongside wall-clock seconds.

Champions are the argmax-fitness program of each of the 9 runs, identical to the
values `gigaevo top` reports for each store. Fitness = C, maximized; the cold
floor is the all-ones seed at C = 2/3; the AlphaEvolve reference is C = 0.9610.

Grades are single-threaded (OMP/MKL/OPENBLAS = 1) so N workers never
oversubscribe and each grade's wall-clock budget buys reproducible compute
(score must be load-invariant). Run it while the machine is otherwise quiet.

Usage: python budget_curves.py [--budgets 15 30 60 120 300 600 1200] [--workers 8]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARM_ORDER = ("basic", "improve", "mixed")
ARM_LABEL = {"basic": "Direct", "improve": "ImprovEvolve", "mixed": "Mixed"}
ARM_COLOR = {"basic": "tab:green", "improve": "tab:red", "mixed": "tab:blue"}
EVOLUTION_BUDGET_S = 600.0  # budgets.aci.candidate_evaluation_seconds
ALPHAEVOLVE_C = 0.9610210777840239
SEED_FLOOR_C = 2.0 / 3.0


def champion_of(store: Path) -> dict:
    """argmax metrics.fitness over every graded program in a run's storage."""
    best = None
    for f in glob.glob(f"{store}/programs/*.json"):
        d = json.load(open(f, encoding="utf-8"))
        if "fitness" not in d.get("metrics", {}):
            continue
        if best is None or float(d["metrics"]["fitness"]) > float(
            best["metrics"]["fitness"]
        ):
            best = d
    if best is None:
        raise RuntimeError(f"no graded programs in {store}")
    return best


def discover_champions(arms: tuple[str, ...], base: Path) -> list[dict]:
    champs = []
    for arm in arms:
        for run in sorted(glob.glob(f"{base}/{arm}_s*")):
            if "_DIED_" in run:
                continue
            seed = Path(run).name.rsplit("_s", 1)[1]
            champ = champion_of(Path(run) / "storage" / f"aci_{arm}")
            champs.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "run": Path(run).name,
                    "program_id": champ["id"],
                    "fitness_evo": float(champ["metrics"]["fitness"]),
                    "code": champ["code"],
                }
            )
    return champs


def run_one(task: dict) -> dict:
    from study.benchmarks.aci_grading import grade_controller, grade_direct
    from study.common.adapters import ModularAdapter, UnifiedAdapter

    ns: dict = {}
    exec(compile(task["code"], f"<champion {task['program_id']}>", "exec"), ns)
    cls = ns["entrypoint"]()

    t0 = time.monotonic()
    try:
        if task["arm"] == "improve":
            metrics = grade_controller(ModularAdapter, cls, seconds=task["budget_s"])
        elif task["arm"] == "mixed":
            metrics = grade_controller(UnifiedAdapter, cls, seconds=task["budget_s"])
        else:
            metrics = grade_direct(cls, seconds=task["budget_s"])
        err = None
    except Exception as exc:
        metrics, err = {}, f"{type(exc).__name__}: {exc}"

    fitness = metrics.get("fitness")
    valid = fitness is not None and fitness > -900
    row = {
        "arm": task["arm"],
        "seed": task["seed"],
        "run": task["run"],
        "program_id": task["program_id"],
        "budget_s": task["budget_s"],
        "wall_s": round(time.monotonic() - t0, 1),
        "fitness": fitness,
        "C": fitness if valid else None,
        "is_valid": metrics.get("is_valid"),
        "proposals": metrics.get("proposals"),
        "accepted": metrics.get("accepted"),
        "valid_rate": metrics.get("valid_rate"),
    }
    if err:
        row["error"] = err
    return row


def plot(rows: list[dict], budgets: list[float], out: Path) -> None:
    valid = [r for r in rows if r.get("C") is not None]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.6))

    def draw(ax, xkey: str, xlabel: str, log: bool) -> None:
        for arm in ARM_ORDER:
            color = ARM_COLOR[arm]
            n_arm = len({r["run"] for r in rows if r["arm"] == arm})
            for run in sorted({r["run"] for r in valid if r["arm"] == arm}):
                pts = sorted(
                    (r[xkey], r["C"]) for r in valid if r["run"] == run and r[xkey]
                )
                if pts:
                    ax.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color=color,
                        alpha=0.3,
                        linewidth=1,
                    )
            # Thick line = mean over the FULL cohort only, so no point is
            # survivor-biased by the low-budget validity ramp (basic can go
            # invalid at short budgets). Budgets where an arm has < n_arm valid
            # champions get no mean marker; the thin lines carry that region.
            mean_pts = []
            for b in budgets:
                cell = [r for r in valid if r["arm"] == arm and r["budget_s"] == b]
                if len(cell) == n_arm and all(r[xkey] for r in cell):
                    x = sum(r[xkey] for r in cell) / n_arm
                    y = sum(r["C"] for r in cell) / n_arm
                    mean_pts.append((x, y))
            mean_pts.sort()
            if mean_pts:
                ax.plot(
                    [p[0] for p in mean_pts],
                    [p[1] for p in mean_pts],
                    color=color,
                    marker="o",
                    linewidth=2.5,
                    label=f"{ARM_LABEL[arm]} (mean of {n_arm})",
                )
        ax.axhline(
            ALPHAEVOLVE_C,
            ls="--",
            color="black",
            lw=1,
            label=f"AlphaEvolve C={ALPHAEVOLVE_C:.4f}",
        )
        ax.axhline(
            SEED_FLOOR_C,
            ls=":",
            color="gray",
            lw=1,
            label=f"cold floor C={SEED_FLOOR_C:.4f}",
        )
        if log:
            ax.set_xscale("log")
            ax.set_xticks(budgets)
            ax.set_xticklabels([f"{b:.0f}" for b in budgets])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.axvline(
                EVOLUTION_BUDGET_S,
                color="dimgray",
                ls=":",
                lw=1.2,
                label=f"evolution budget ({EVOLUTION_BUDGET_S:.0f}s)",
            )
        else:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("achieved autocorrelation ratio C  (higher = better)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    draw(axL, "budget_s", "eval budget [wall-clock s]  (time of compute)", log=True)

    # Validity ramp: how many champions grade valid at each budget. The Direct
    # arm's solve() self-budgets and needs enough remaining time to launch a
    # restart, so it can grade invalid on some seeds until the budget is large.
    ramp = []
    for arm in ARM_ORDER:
        n_arm = len({r["run"] for r in rows if r["arm"] == arm})
        counts = [
            sum(1 for r in valid if r["arm"] == arm and r["budget_s"] == b)
            for b in budgets
        ]
        if any(c < n_arm for c in counts):
            ramp.append(
                f"{ARM_LABEL[arm]} valid/{n_arm}: "
                + " ".join(f"{int(b)}s:{c}" for b, c in zip(budgets, counts))
            )
    if ramp:
        axL.text(
            0.02,
            0.03,
            "\n".join(ramp),
            transform=axL.transAxes,
            fontsize=7.5,
            color="dimgray",
            va="bottom",
        )
    draw(
        axR,
        "proposals",
        "eval count  (improve/mixed: T x K transitions;  basic: restarts)",
        log=False,
    )
    fig.suptitle(
        "Exp A ACI N=50000: test-time compute scaling of evolved champions "
        "(3 arms x 3 seeds)\n"
        "thin = per-champion, thick = arm mean; identical trivial seed at C=0.667"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0],
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arms", nargs="+", default=list(ARM_ORDER))
    parser.add_argument("--base", type=Path, default=REPO / "outputs" / "expA_aci")
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "budget_curve.jsonl"
    )
    parser.add_argument(
        "--fig", type=Path, default=HERE / "results" / "expA_aci_budget_curves.png"
    )
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    champs = discover_champions(tuple(args.arms), args.base)
    print(f"{len(champs)} champions discovered", flush=True)

    done = set()
    rows: list[dict] = []
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["run"], r["budget_s"]))
            rows.append(r)

    if not args.plot_only:
        tasks = sorted(
            (
                {**c, "budget_s": b}
                for c in champs
                for b in args.budgets
                if (c["run"], b) not in done
            ),
            key=lambda t: -t["budget_s"],
        )
        print(f"{len(tasks)} gradings to run ({len(done)} ledgered)", flush=True)
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        with (
            args.ledger.open("a") as ledger,
            ProcessPoolExecutor(max_workers=args.workers) as pool,
        ):
            for row in pool.map(run_one, tasks):
                row = {k: v for k, v in row.items() if k != "code"}
                ledger.write(json.dumps(row) + "\n")
                ledger.flush()
                rows.append(row)
                C = row.get("C")
                print(
                    f"{row['run']:>14} @{row['budget_s']:>6.0f}s -> "
                    f"C={C if C is None else round(C, 6)!s:>8} "
                    f"props={row.get('proposals')} ({row['wall_s']:.0f}s wall)",
                    flush=True,
                )

    plot(rows, sorted(args.budgets), args.fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
