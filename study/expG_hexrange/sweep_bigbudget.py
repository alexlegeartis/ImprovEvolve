"""Big-budget record chase on the sizes the first sweep missed at 3 decimals.

The paper's +E table numbers came from a GPU validation run with K=100
seeds, R=100 basin-hopping rounds and sigma schedule geomspace(1000, 0.001,
25) per size (modevolve_kdd.tex "increased computational budgets"). The
first Exp G sweep gave each champion only 100 seeds x 20 s and never called
perturb(). This sweep closes both gaps on the miss sizes:

  basic arm:   solve() self-caps at ~21 s internally, so its budget lever
               is restarts — 1500 fresh seeds per champion per size.
  improve arm: the paper's own Stage-B loop — perturb(best, sigma) then
               improve(), sigma cycling through geomspace(1000, 0.001, 25),
               monotonic acceptance (T=0), 600 s wall per seed (~30x the
               first sweep), 34 seeds x 3 champions ~= the paper's K=100.

Doubles as the budget-scaling study: every improve row carries an anytime
trajectory (traj = [[elapsed_s, L], ...] at each incumbent improvement) and
its wall, and a deep tier (--deep-seeds x --deep-wall, seeds from 20000)
extends chains past 600 s. Quality-vs-total-budget curves for both arms
then come from the ledger alone: improve directly from trajectories, basic
by bootstrapping best-of-k over its independent ~21 s solves (budget 21k s).

Ledger/summary schema matches sweep_champions.py so
compare_sweep_to_bars.py can grade the result.

Workers are pinned to distinct cores and the task list is shuffled with a
fixed seed so arms interleave under the same load conditions.

Usage:
  python sweep_bigbudget.py [--sizes 11 16 25 26 27 28] [--workers 80]
      [--basic-seeds 1500] [--improve-seeds 34] [--improve-wall 600]
      [--basicu-seeds 112] [--bh-seeds 102] [--bh-deep-seeds 12]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool, Value  # noqa: E402
from pathlib import Path  # noqa: E402
import random  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402, I001
from sweep_champions import _check, _load_class, _reduce  # noqa: E402

MISS_SIZES = (11, 16, 25, 26, 27, 28)
SEED0 = 10_000
DEEP_SEED0 = 20_000
SIGMAS = np.geomspace(1000.0, 0.001, 25)
BASIC_TIMEOUT_S = 300
BASICU_TIMEOUT_S = 420


def _alarm(_sig, _frame):
    raise TimeoutError("call exceeded alarm budget")


def _pin_worker(counter) -> None:
    with counter.get_lock():
        slot = counter.value
        counter.value += 1
    os.sched_setaffinity(0, {slot % os.cpu_count()})


def run_one(task: tuple[str, str, int, int, float]) -> dict:
    champ, arm, n, seed, improve_wall = task
    t0 = time.monotonic()
    row: dict = {
        "champ": champ,
        "arm": arm,
        "n": n,
        "seed": seed,
        "load1": round(os.getloadavg()[0], 1),
    }
    best, last_err, iters = None, None, 0
    traj: list[list[float]] = []
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(
        BASICU_TIMEOUT_S
        if arm == "basicu"
        else BASIC_TIMEOUT_S
        if arm == "basic"
        else int(improve_wall) + 120
    )
    try:
        cls = _load_class(champ)
        obj = cls(hex_num=n, seed=seed)
        if not arm.startswith("basic"):
            cfg = obj.improve(obj.generate_config(seed=seed), seed=seed)
            checked, err = _check(*cfg, n)
            elapsed = time.monotonic() - t0
            if err:
                last_err = err
            elif elapsed <= improve_wall:
                best = checked
                traj.append([round(elapsed, 1), checked[2]])
            while time.monotonic() - t0 < improve_wall:
                sigma = float(SIGMAS[iters % len(SIGMAS)])
                iters += 1
                base = (best[0], best[1]) if best is not None else cfg
                try:
                    cand = obj.improve(
                        obj.perturb(base, sigma, seed=seed + 9973 * iters),
                        seed=seed + 9973 * iters + 1,
                    )
                except TimeoutError:
                    raise
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    continue
                checked, err = _check(*cand, n)
                elapsed = time.monotonic() - t0
                if err:
                    last_err = err
                    cfg = cand
                elif (best is None or checked[2] < best[2]) and elapsed <= improve_wall:
                    best = checked
                    traj.append([round(elapsed, 1), checked[2]])
        else:
            checked, err = _check(*obj.solve(n, seed=seed), n)
            best, last_err, iters = checked, err, 1
    except Exception as exc:
        last_err = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
    row.update(seconds=round(time.monotonic() - t0, 1), iters=iters)
    if not arm.startswith("basic"):
        row.update(wall=improve_wall, traj=traj)
    if best is None:
        row.update(valid=False, error=last_err or "no valid iterate")
    else:
        centers, angles, side = best
        row.update(valid=True, L=side, centers=centers.tolist(), angles=angles.tolist())
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(MISS_SIZES))
    parser.add_argument("--basic-seeds", type=int, default=1500)
    parser.add_argument("--improve-seeds", type=int, default=34)
    parser.add_argument("--improve-wall", type=float, default=600.0)
    parser.add_argument("--deep-seeds", type=int, default=4)
    parser.add_argument("--deep-wall", type=float, default=1800.0)
    parser.add_argument("--basicu-seeds", type=int, default=112)
    parser.add_argument("--bh-seeds", type=int, default=102)
    parser.add_argument("--bh-deep-seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=80)
    parser.add_argument("--champions-dir", type=Path, default=HERE / "champions")
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "sweep_bigbudget.jsonl"
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=HERE / "results" / "sweep_bigbudget_summary.json",
    )
    args = parser.parse_args()

    champs = []
    for run_dir in sorted(args.champions_dir.iterdir()):
        prog = next(run_dir.glob("top_1_*.py"))
        champs.append((str(prog.resolve()), run_dir.name.rsplit("_s", 1)[0]))

    done: set[tuple[str, int, int]] = set()
    best: dict[tuple[str, int], dict] = {}
    stats: dict[tuple[str, int], int] = {}
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["champ"], row["n"], row["seed"]))
            _reduce(best, stats, row)

    n_seeds = {
        "basic": args.basic_seeds,
        "basicu": args.basicu_seeds,
        "improve": args.improve_seeds,
        "bh": args.bh_seeds,
    }
    deep_seeds = {"bh": args.bh_deep_seeds}
    tasks = [
        (champ, arm, n, s, args.improve_wall)
        for champ, arm in champs
        for n in args.sizes
        for s in range(SEED0, SEED0 + n_seeds.get(arm, args.improve_seeds))
        if (champ, n, s) not in done
    ]
    tasks += [
        (champ, arm, n, s, args.deep_wall)
        for champ, arm in champs
        if not arm.startswith("basic")
        for n in args.sizes
        for s in range(DEEP_SEED0, DEEP_SEED0 + deep_seeds.get(arm, args.deep_seeds))
        if (champ, n, s) not in done
    ]
    random.Random(0).shuffle(tasks)
    cpu_h = (
        sum(
            21.0 if t[1] == "basic" else 280.0 if t[1].startswith("basic") else t[4]
            for t in tasks
        )
        / 3600
    )
    print(
        f"{len(tasks)} calls to run ({len(done)} already ledgered), "
        f"workers={args.workers}, ~{cpu_h:.0f} CPU-h",
        flush=True,
    )

    t0 = time.monotonic()
    with (
        args.ledger.open("a") as ledger,
        Pool(
            processes=args.workers,
            initializer=_pin_worker,
            initargs=(Value("i", 0),),
        ) as pool,
    ):
        for i, row in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            ledger.write(json.dumps(row) + "\n")
            ledger.flush()
            _reduce(best, stats, row)
            if i % 200 == 0 or i == len(tasks):
                rate = i / (time.monotonic() - t0) * 60
                print(
                    f"[{i}/{len(tasks)}] {rate:.0f} calls/min, "
                    f"elapsed {(time.monotonic() - t0) / 60:.1f}m",
                    flush=True,
                )

    summary = []
    for (champ, n), row in sorted(best.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        run = Path(champ).parent.name
        summary.append(
            {
                "champion": champ,
                "run": run,
                "arm": run.rsplit("_s", 1)[0],
                "n": n,
                "best_L": row["L"],
                "best_seed": row["seed"],
                "valid_seeds": stats[(champ, n)],
                "total_seeds": n_seeds.get(run.rsplit("_s", 1)[0], args.improve_seeds)
                + (
                    0
                    if run.startswith("basic")
                    else deep_seeds.get(run.rsplit("_s", 1)[0], args.deep_seeds)
                ),
                "centers": row["centers"],
                "angles": row["angles"],
            }
        )
        print(
            f"{run:>12} n={n:2d}  best L={row['L']:.6f} "
            f"(seed {row['seed']}, {stats[(champ, n)]} valid)"
        )
    args.summary.write_text(json.dumps({"rows": summary}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
