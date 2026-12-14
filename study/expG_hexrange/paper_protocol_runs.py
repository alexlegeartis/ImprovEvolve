"""Faithful Algorithm-1 (paper validation scheme) runs for the improve champions.

sweep_bigbudget.py runs independent K=1 basin-hopping chains (needed for the
iid budget curves). The paper's Algorithm 1 is structurally different: Stage A
pools K seeds and keeps a SINGLE best incumbent, then Stage B spends all
R rounds x M sigma-steps on it. This script runs that exact shape with the
paper's large-scale GPU-validation hyperparameters — K=100 seeds,
sigma = geomspace(1000, 0.001, 25) restarted every round, monotonic
acceptance — and at least R=100 rounds (Stage B continues to the wall, and
past it until R_MIN rounds are done, hard-capped), so each run matches or
exceeds the paper's ~2600 improve calls per size. Arm label: improve_alg1.

Usage:
  python paper_protocol_runs.py [--sizes 11 16 25 26 27 28] [--reps 3]
      [--stage-a 100] [--wall 1800] [--cap 3600] [--workers 12]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from sweep_bigbudget import MISS_SIZES, SIGMAS, _alarm  # noqa: E402, I001
from sweep_champions import _check, _load_class, _reduce  # noqa: E402

R_MIN = 100


def run_one(task: tuple[str, int, int, int, float, float]) -> dict:
    champ, n, rep, stage_a, wall, cap = task
    t0 = time.monotonic()
    row: dict = {"champ": champ, "arm": "improve_alg1", "n": n, "seed": rep}
    best, last_err, iters, rounds = None, None, 0, 0
    traj: list[list[float]] = []
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(cap) + 600)
    try:
        cls = _load_class(champ)
        obj = cls(hex_num=n, seed=rep)
        base_seed = 1_000_000 * (rep + 1)
        for i in range(stage_a):
            try:
                cfg = obj.improve(
                    obj.generate_config(seed=base_seed + i), seed=base_seed + i
                )
            except TimeoutError:
                raise
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                continue
            checked, err = _check(*cfg, n)
            if err:
                last_err = err
            elif best is None or checked[2] < best[2]:
                best = checked
        row["stage_a_L"] = None if best is None else best[2]
        row["stage_a_seconds"] = round(time.monotonic() - t0, 1)
        if best is not None:
            traj.append([row["stage_a_seconds"], best[2]])
            tb0 = time.monotonic()
            while True:
                elapsed_b = time.monotonic() - tb0
                if elapsed_b >= cap or (elapsed_b >= wall and rounds >= R_MIN):
                    break
                for sigma in SIGMAS:
                    if time.monotonic() - tb0 >= cap:
                        break
                    iters += 1
                    s = base_seed + 10_000 + 7 * iters
                    try:
                        cand = obj.improve(
                            obj.perturb((best[0], best[1]), float(sigma), seed=s),
                            seed=s + 1,
                        )
                    except TimeoutError:
                        raise
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                        continue
                    checked, err = _check(*cand, n)
                    if err:
                        last_err = err
                    elif checked[2] < best[2]:
                        best = checked
                        traj.append([round(time.monotonic() - t0, 1), checked[2]])
                rounds += 1
    except Exception as exc:
        last_err = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
    row.update(
        seconds=round(time.monotonic() - t0, 1),
        iters=iters,
        rounds=rounds,
        wall=wall,
        traj=traj,
    )
    if best is None:
        row.update(valid=False, error=last_err or "no valid iterate")
    else:
        centers, angles, side = best
        row.update(valid=True, L=side, centers=centers.tolist(), angles=angles.tolist())
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(MISS_SIZES))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--stage-a", type=int, default=100)
    parser.add_argument("--wall", type=float, default=1800.0)
    parser.add_argument("--cap", type=float, default=3600.0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "paper_protocol.jsonl"
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=HERE / "results" / "paper_protocol_summary.json",
    )
    args = parser.parse_args()

    champs = [
        str(next(run_dir.glob("top_1_*.py")).resolve())
        for run_dir in sorted((HERE / "champions").iterdir())
        if run_dir.name.startswith("improve")
    ]

    done: set[tuple[str, int, int]] = set()
    best: dict[tuple[str, int], dict] = {}
    stats: dict[tuple[str, int], int] = {}
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["champ"], row["n"], row["seed"]))
            _reduce(best, stats, row)

    tasks = [
        (champ, n, rep, args.stage_a, args.wall, args.cap)
        for champ in champs
        for n in args.sizes
        for rep in range(args.reps)
        if (champ, n, rep) not in done
    ]
    print(
        f"{len(tasks)} Algorithm-1 runs ({len(done)} already ledgered), "
        f"workers={args.workers}",
        flush=True,
    )

    t0 = time.monotonic()
    with args.ledger.open("a") as ledger, Pool(processes=args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            ledger.write(json.dumps(row) + "\n")
            ledger.flush()
            _reduce(best, stats, row)
            print(
                f"[{i}/{len(tasks)}] {Path(row['champ']).parent.name} n={row['n']} "
                f"rep={row['seed']} valid={row['valid']} rounds={row['rounds']} "
                f"L={row.get('L', float('nan')):.6f} "
                f"({(time.monotonic() - t0) / 60:.1f}m elapsed)",
                flush=True,
            )

    summary = []
    for (champ, n), row in sorted(best.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        run = Path(champ).parent.name
        summary.append(
            {
                "champion": champ,
                "run": run,
                "arm": "improve_alg1",
                "n": n,
                "best_L": row["L"],
                "best_seed": row["seed"],
                "valid_seeds": stats[(champ, n)],
                "total_seeds": args.reps,
                "centers": row["centers"],
                "angles": row["angles"],
            }
        )
        print(
            f"{run:>12} n={n:2d}  alg1 best L={row['L']:.6f} "
            f"(rep {row['seed']}, {stats[(champ, n)]}/{args.reps} valid)"
        )
    args.summary.write_text(json.dumps({"rows": summary}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
