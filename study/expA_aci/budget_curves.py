"""Test-time compute-scaling curves for Exp A ACI, N=50000 — the spherical protocol.

Identical in spirit to the spherical held-out eval (study/expC_spherical): each
evolved champion is graded through the FROZEN grader at K INDEPENDENT execution seeds,
each seed a full run at a fixed per-seed wall T. The seed feeds both the candidate's own
init and the controller's proposal stream (study/expA_aci/eval_lib.grade_at_seed), so
distinct seeds are genuinely independent runs — not one deterministic chain re-run for
longer.

The budget is spent as T x K: T seconds per seed, K seeds, so the total compute is T*K
and more budget means more independent seeds. At each K the achieved quality is the
BEST-OF-K — the max valid C over the first K seeds of a fixed pool (spherical reports
"best of 3 random seeds"; §1095 of the ICML paper). Nesting over one ordered pool makes
best-of-K monotone in K and needs only |pool| grades per champion, K-subsets being free
reductions. Every arm is compared at the SAME total budget T*K: improve/mixed spend each
seed's T on the Stage-A + Stage-B controller; basic spends it on repeated seeded solve()
restarts.

Higher C is better; the AlphaEvolve reference is C=0.9610 and the cold all-ones floor is
C=2/3. Champions are the argmax-fitness program of each of the 9 runs, identical to what
`gigaevo top` reports.

Grades are single-threaded (OMP/MKL/OPENBLAS=1) so N workers never oversubscribe and each
seed's wall budget buys reproducible compute (score must be load-invariant: byte-identical
alone and under concurrency). Run it while the machine is otherwise quiet.

Usage: python budget_curves.py [--workers 8]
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
import matplotlib.ticker  # noqa: E402

ARM_ORDER = ("basic", "improve", "mixed")
ARM_LABEL = {"basic": "Direct", "improve": "ImprovEvolve", "mixed": "Mixed"}
ARM_COLOR = {"basic": "tab:green", "improve": "tab:red", "mixed": "tab:blue"}

# T x K budget: T seconds per seed (the evolution wall), K seeds. Nested best-of-K over a
# fixed ordered pool of independent execution seeds — the first three are spherical's own
# held-out seeds (manifest heldout_execution_seeds), for continuity.
PER_SEED_T = (
    3600.0  # generous test-time budget, 6x manifest candidate_evaluation_seconds
)
SEED_POOL = (17, 29, 43, 61, 79, 97, 113, 131)
K_LADDER = (1, 2, 3, 5, 8)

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
                    "replicate": seed,
                    "run": Path(run).name,
                    "program_id": champ["id"],
                    "fitness_evo": float(champ["metrics"]["fitness"]),
                    "code": champ["code"],
                }
            )
    return champs


def run_one(task: dict) -> dict:
    from study.expA_aci.eval_lib import grade_at_seed

    ns: dict = {}
    exec(compile(task["code"], f"<champion {task['program_id']}>", "exec"), ns)
    cls = ns["entrypoint"]()

    t0 = time.monotonic()
    try:
        metrics = grade_at_seed(
            task["arm"], cls, seconds=PER_SEED_T, seed=task["exec_seed"]
        )
        err = None
    except Exception as exc:
        metrics, err = {}, f"{type(exc).__name__}: {exc}"

    fitness = metrics.get("fitness")
    valid = fitness is not None and fitness > -900
    row = {
        "arm": task["arm"],
        "replicate": task["replicate"],
        "run": task["run"],
        "program_id": task["program_id"],
        "exec_seed": task["exec_seed"],
        "per_seed_t": PER_SEED_T,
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


def _c_by_run_seed(rows: list[dict]) -> dict:
    """(run, exec_seed) -> C (None if invalid or missing)."""
    return {(r["run"], r["exec_seed"]): r.get("C") for r in rows}


def best_of_first_k(cbs: dict, run: str, k: int) -> float | None:
    """Best valid C over the first k seeds of the ordered pool, None if all invalid."""
    vals = [cbs.get((run, s)) for s in SEED_POOL[:k] if cbs.get((run, s)) is not None]
    return max(vals) if vals else None


def plot(rows: list[dict], out: Path) -> None:
    cbs = _c_by_run_seed(rows)
    runs_by_arm = {
        a: sorted({r["run"] for r in rows if r["arm"] == a}) for a in ARM_ORDER
    }
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.6))

    # LEFT: best-of-K achieved C vs total budget T*K. Thin = per champion, thick = arm
    # mean over its champions (only at K where every champion has a valid best-of-K).
    for arm in ARM_ORDER:
        color = ARM_COLOR[arm]
        runs = runs_by_arm[arm]
        for run in runs:
            pts = [(PER_SEED_T * k, best_of_first_k(cbs, run, k)) for k in K_LADDER]
            pts = [(x, y) for x, y in pts if y is not None]
            if pts:
                axL.plot(
                    [x for x, _ in pts],
                    [y for _, y in pts],
                    color=color,
                    alpha=0.3,
                    linewidth=1,
                )
        mean_pts = []
        for k in K_LADDER:
            vals = [best_of_first_k(cbs, run, k) for run in runs]
            if runs and all(v is not None for v in vals):
                mean_pts.append((PER_SEED_T * k, sum(vals) / len(vals)))
        if mean_pts:
            axL.plot(
                [x for x, _ in mean_pts],
                [y for _, y in mean_pts],
                color=color,
                marker="o",
                linewidth=2.5,
                label=f"{ARM_LABEL[arm]} (best-of-K, mean of {len(runs)})",
            )
    axL.axhline(
        ALPHAEVOLVE_C,
        ls="--",
        color="black",
        lw=1,
        label=f"AlphaEvolve C={ALPHAEVOLVE_C:.4f}",
    )
    axL.axhline(
        SEED_FLOOR_C,
        ls=":",
        color="gray",
        lw=1,
        label=f"cold floor C={SEED_FLOOR_C:.4f}",
    )
    axL.set_xscale("log")
    totals = [PER_SEED_T * k for k in K_LADDER]
    axL.set_xticks(totals)
    axL.set_xticklabels([f"{int(t)}\n(K={k})" for t, k in zip(totals, K_LADDER)])
    axL.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axL.set_xlabel(f"total budget  T*K  [s]   (T={PER_SEED_T:.0f}s/seed x K seeds)")
    axL.set_ylabel("best-of-K achieved C   (higher = better)")
    axL.grid(alpha=0.3)
    axL.legend(fontsize=8, loc="lower right")
    axL.set_title("Best-of-K scaling: more independent seeds -> better best solution")

    # RIGHT: the single-seed C spread each best-of-K draws from. Every valid single run
    # (3 champions x up to 8 seeds) as a jittered strip per arm, with the arm's mean
    # (single-run expectation, ~flat) and best-of-all (max) marked. The gap between the
    # cloud's mean and its max is exactly what more seeds buy.
    for i, arm in enumerate(ARM_ORDER):
        color = ARM_COLOR[arm]
        singles = [
            cbs[(run, s)]
            for run in runs_by_arm[arm]
            for s in SEED_POOL
            if cbs.get((run, s)) is not None
        ]
        if not singles:
            continue
        jitter = [i + (0.16 * ((j % 5) - 2) / 2) for j in range(len(singles))]
        axR.scatter(jitter, singles, color=color, alpha=0.45, s=18)
        mean_v = sum(singles) / len(singles)
        best_v = max(singles)
        axR.plot([i - 0.28, i + 0.28], [mean_v, mean_v], color=color, lw=2)
        axR.plot([i - 0.28, i + 0.28], [best_v, best_v], color=color, lw=2, ls="--")
        axR.annotate(
            f"best {best_v:.3f}\nmean {mean_v:.3f}",
            (i, best_v),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7.5,
            color=color,
        )
    axR.axhline(ALPHAEVOLVE_C, ls="--", color="black", lw=1)
    axR.axhline(SEED_FLOOR_C, ls=":", color="gray", lw=1)
    axR.set_xticks(range(len(ARM_ORDER)))
    axR.set_xticklabels([ARM_LABEL[a] for a in ARM_ORDER])
    axR.set_ylabel(f"single-seed achieved C  (each run at T={PER_SEED_T:.0f}s)")
    axR.grid(alpha=0.3, axis="y")
    axR.set_title(
        "Per-seed spread (solid=mean, dashed=best): the variance best-of-K mines"
    )

    fig.suptitle(
        f"Exp A ACI N=50000: test-time compute scaling, spherical protocol "
        f"(T={PER_SEED_T:.0f}s/seed x K independent seeds, best-of-K)\n"
        "3 arms x 3 champions; thin = per champion, thick = arm mean; trivial seed C=0.667"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arms", nargs="+", default=list(ARM_ORDER))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEED_POOL))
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
            done.add((r["run"], r["exec_seed"]))
            rows.append(r)

    if not args.plot_only:
        tasks = [
            {**c, "exec_seed": s}
            for c in champs
            for s in args.seeds
            if (c["run"], s) not in done
        ]
        print(
            f"{len(tasks)} gradings to run ({len(done)} ledgered): "
            f"{len(champs)} champions x {len(args.seeds)} seeds @ {PER_SEED_T:.0f}s",
            flush=True,
        )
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
                    f"{row['run']:>14} seed={row['exec_seed']:>4} -> "
                    f"C={C if C is None else round(C, 6)!s:>8} "
                    f"props={row.get('proposals')} ({row['wall_s']:.0f}s wall)",
                    flush=True,
                )

    plot(rows, args.fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
