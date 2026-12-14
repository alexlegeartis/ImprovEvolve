"""Resolution-scaling SOTA chase for Exp A ACI: the single best evolved champion, run
through the frozen controller at an ample per-seed budget across a ladder of grid
resolutions N, best-of-K over independent seeds.

Distinct from `budget_curves.py`. That one fixes N and asks which INTERFACE scales best
(the ablation). This one fixes the interface to the OVERALL champion and asks how high C
climbs with RESOLUTION and compute — the absolute objective, targeting C >= 0.954 and
ideally >= 0.9610 (the AlphaEvolve record, itself set near N ~ 1.5e6).

The champion is a continuous construction: `generate_config` samples a smooth density and
`improve` runs a multi-grid L-BFGS refinement, so a finer grid is a finer approximation of
the same function and C rises with N (a single improve pass can fall into the constant
basin at large N; the controller's restart + monotone-acceptance loop rejects that, which
is why this grades through the full controller, not a bare improve call). `ACIBenchmark`
was built with `items` a parameter precisely for this sweep.

Each (N, seed) is one independent full-budget controller run via
`study/expA_aci/eval_lib.grade_at_seed(items=N)`; the seed feeds both the candidate init
and the controller stream, so best-of-K over the seed pool is a real quantity. Grades are
single-threaded (OMP/MKL/OPENBLAS=1) and load-invariant; run on a quiet machine.

Usage: python n_scaling.py [--workers 12] [--budget 3600] [--ns 50000 ... 1500000]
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

# The program interface fixes the adapter arm: a strong-run warm program speaks the
# aci_improve (generate_config/improve/perturb) interface, so it grades on the improve arm.
STORAGE_ARM = {
    "aci_basic": "basic",
    "aci_improve": "improve",
    "aci_mixed": "mixed",
    "aci_improve_warm": "improve",
}

N_LADDER = (50000, 100000, 200000, 500000, 1000000, 1500000)
PER_SEED_T = 3600.0
SEED_POOL = (17, 29, 43, 61, 79)
K_LADDER = (1, 3, 5)

ALPHAEVOLVE_C = 0.9610210777840239
TARGET_C = 0.954
SEED_FLOOR_C = 2.0 / 3.0


def overall_champion(base: Path) -> dict:
    """The single argmax-fitness program across every run under base (ablation + strong)."""
    best = None
    for store in glob.glob(f"{base}/*/storage/aci_*"):
        arm = STORAGE_ARM.get(Path(store).name)
        if arm is None:
            continue
        run = Path(store).parents[1].name
        for f in glob.glob(f"{store}/programs/*.json"):
            d = json.load(open(f, encoding="utf-8"))
            fit = d.get("metrics", {}).get("fitness")
            if fit is None:
                continue
            if best is None or float(fit) > best["fitness_evo"]:
                best = {
                    "arm": arm,
                    "run": run,
                    "program_id": d["id"],
                    "fitness_evo": float(fit),
                    "code": d["code"],
                }
    if best is None:
        raise RuntimeError(f"no graded programs under {base}")
    return best


def run_one(task: dict) -> dict:
    from study.expA_aci.eval_lib import grade_at_seed

    ns: dict = {}
    exec(compile(task["code"], f"<champion {task['program_id']}>", "exec"), ns)
    cls = ns["entrypoint"]()

    t0 = time.monotonic()
    try:
        metrics = grade_at_seed(
            task["arm"],
            cls,
            seconds=task["budget_s"],
            seed=task["exec_seed"],
            items=task["n"],
        )
        err = None
    except Exception as exc:
        metrics, err = {}, f"{type(exc).__name__}: {exc}"

    fitness = metrics.get("fitness")
    valid = fitness is not None and fitness > -900
    row = {
        "arm": task["arm"],
        "run": task["run"],
        "program_id": task["program_id"],
        "n": task["n"],
        "exec_seed": task["exec_seed"],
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


def _c_by_n_seed(rows: list[dict]) -> dict:
    return {(r["n"], r["exec_seed"]): r.get("C") for r in rows}


def best_of_first_k(cbs: dict, n: int, k: int) -> float | None:
    vals = [cbs.get((n, s)) for s in SEED_POOL[:k] if cbs.get((n, s)) is not None]
    return max(vals) if vals else None


def plot(rows: list[dict], champ: dict, out: Path) -> None:
    cbs = _c_by_n_seed(rows)
    ns_present = sorted({r["n"] for r in rows})
    fig, ax = plt.subplots(figsize=(9.5, 6))

    # per-seed points
    for n in ns_present:
        ys = [cbs[(n, s)] for s in SEED_POOL if cbs.get((n, s)) is not None]
        ax.scatter([n] * len(ys), ys, color="tab:gray", alpha=0.4, s=20, zorder=2)
    # best-of-K curves
    for k, style in zip(K_LADDER, ("-.", "--", "-")):
        pts = [(n, best_of_first_k(cbs, n, k)) for n in ns_present]
        pts = [(x, y) for x, y in pts if y is not None]
        if pts:
            ax.plot(
                [x for x, _ in pts],
                [y for _, y in pts],
                style,
                marker="o",
                linewidth=2 if k == max(K_LADDER) else 1.3,
                label=f"best-of-{k}",
                zorder=3,
            )
    ax.axhline(
        ALPHAEVOLVE_C,
        ls="--",
        color="black",
        lw=1.2,
        label=f"AlphaEvolve {ALPHAEVOLVE_C:.4f}",
    )
    ax.axhline(
        TARGET_C, ls=":", color="tab:orange", lw=1.2, label=f"target {TARGET_C:.3f}"
    )
    ax.axhline(
        SEED_FLOOR_C, ls=":", color="gray", lw=1, label=f"floor {SEED_FLOOR_C:.4f}"
    )
    ax.set_xscale("log")
    ax.set_xlabel("grid resolution N (log)")
    ax.set_ylabel("achieved C   (higher = better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(
        f"Exp A ACI SOTA chase: champion {champ['program_id'][:8]} "
        f"({champ['run']}, evo C={champ['fitness_evo']:.4f} @ N=50000)\n"
        f"C vs resolution, best-of-K, T={PER_SEED_T:.0f}s/seed"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--budget", type=float, default=PER_SEED_T)
    parser.add_argument("--ns", type=int, nargs="+", default=list(N_LADDER))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEED_POOL))
    parser.add_argument("--base", type=Path, default=REPO / "outputs" / "expA_aci")
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "n_scaling.jsonl"
    )
    parser.add_argument(
        "--fig", type=Path, default=HERE / "results" / "expA_aci_n_scaling.png"
    )
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    champ = overall_champion(args.base)
    print(
        f"champion {champ['program_id']} ({champ['run']}, arm={champ['arm']}, "
        f"evo C={champ['fitness_evo']:.6f})",
        flush=True,
    )

    done = set()
    rows: list[dict] = []
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["n"], r["exec_seed"]))
            rows.append(r)

    if not args.plot_only:
        tasks = [
            {**champ, "n": n, "exec_seed": s, "budget_s": args.budget}
            for n in args.ns
            for s in args.seeds
            if (n, s) not in done
        ]
        # largest N first: the slowest, most informative grades start immediately
        tasks.sort(key=lambda t: (-t["n"], t["exec_seed"]))
        print(
            f"{len(tasks)} grades ({len(done)} ledgered) @ {args.budget:.0f}s",
            flush=True,
        )
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        with (
            args.ledger.open("a") as ledger,
            ProcessPoolExecutor(max_workers=args.workers) as pool,
        ):
            for row in pool.map(run_one, tasks):
                row = {k: v for k, v in row.items() if k not in ("code",)}
                ledger.write(json.dumps(row) + "\n")
                ledger.flush()
                rows.append(row)
                C = row.get("C")
                print(
                    f"N={row['n']:>8} seed={row['exec_seed']:>4} -> "
                    f"C={C if C is None else round(C, 6)!s:>9} "
                    f"props={row.get('proposals')} ({row['wall_s']:.0f}s)",
                    flush=True,
                )

    plot(rows, champ, args.fig)
    best = max((r["C"] for r in rows if r.get("C") is not None), default=None)
    print(f"BEST C over sweep: {best}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
