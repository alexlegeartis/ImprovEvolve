"""Best-of-K-seeds deployment sweep for the 6 Exp G champions (expF protocol).

Same design as study/expF_hexgen/sweep_multiseed.py — K seeds per
(champion, n), validate with the problem's own checker, keep the best valid
configuration as a replayable certificate, JSONL ledger with skip-on-rerun —
adapted to the Exp G class contracts instead of a module-level entrypoint:

  basic arm:   cls = entrypoint(); config = cls(hex_num=n, seed=s).solve(n, seed=s)
               (one call — the champion's own 20 s internal budget fills it)
  improve arm: incumbent-chained improve loop under the SAME 20 s wall
               budget, keeping the best valid iterate — a single
               generate_config+improve chain costs <1 s and would undersell
               the arm by ~0.1 L; equal per-call wall-clock is the fair
               deployment analog (and mirrors r303's own deployment loop).

A 300 s SIGALRM guards each call against runaway iterations at large n.

Usage:
  python sweep_champions.py [--instances 11 ... 30] [--seeds 100] [--workers 80]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"
sys.path.insert(0, str(PROBLEM))
import numpy as np  # noqa: E402, I001
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402

CALL_TIMEOUT_S = 300
PER_CALL_BUDGET_S = 20.0
_CLASSES: dict[str, object] = {}


def _load_class(path_str: str):
    cls = _CLASSES.get(path_str)
    if cls is None:
        path = Path(path_str)
        spec = importlib.util.spec_from_file_location(f"champion_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = mod.entrypoint()
        _CLASSES[path_str] = cls
    return cls


def _alarm(_sig, _frame):
    raise TimeoutError(f"call exceeded {CALL_TIMEOUT_S}s")


def _check(centers, angles, n):
    centers = np.asarray(centers, dtype=float)
    angles = np.asarray(angles, dtype=float).reshape(-1)
    if centers.shape != (n, 2) or angles.shape != (n,):
        return None, f"shape {centers.shape}/{angles.shape}"
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(angles))):
        return None, "non-finite values"
    if check_hexagon_overlap_many(centers, angles):
        return None, "overlap"
    return (
        centers,
        angles,
        float(compute_outer_hex_side_length(centers, angles)),
    ), None


def run_one(task: tuple[str, str, int, int]) -> dict:
    champ, arm, n, seed = task
    t0 = time.monotonic()
    row: dict = {"champ": champ, "arm": arm, "n": n, "seed": seed}
    best, last_err, iters = None, None, 0
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CALL_TIMEOUT_S)
    try:
        cls = _load_class(champ)
        obj = cls(hex_num=n, seed=seed)
        if arm == "improve":
            cfg = obj.generate_config(seed=seed)
            while time.monotonic() - t0 < PER_CALL_BUDGET_S:
                cfg = obj.improve(cfg, seed=seed + 9973 * iters)
                iters += 1
                checked, err = _check(*cfg, n)
                if err:
                    last_err = err
                elif best is None or checked[2] < best[2]:
                    best = checked
        else:
            checked, err = _check(*obj.solve(n, seed=seed), n)
            best, last_err, iters = checked, err, 1
    except Exception as exc:
        last_err = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
    row.update(seconds=round(time.monotonic() - t0, 1), iters=iters)
    if best is None:
        row.update(valid=False, error=last_err or "no valid iterate")
    else:
        centers, angles, side = best
        row.update(valid=True, L=side, centers=centers.tolist(), angles=angles.tolist())
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=int, nargs="+", default=list(range(11, 31)))
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=80)
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "sweep_champions.jsonl"
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=HERE / "results" / "sweep_champions_summary.json",
    )
    args = parser.parse_args()

    champs = []
    for run_dir in sorted((HERE / "champions").iterdir()):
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

    tasks = [
        (champ, arm, n, s)
        for champ, arm in champs
        for n in args.instances
        for s in range(args.seeds)
        if (champ, n, s) not in done
    ]
    print(
        f"{len(tasks)} calls to run ({len(done)} already ledgered), "
        f"workers={args.workers}",
        flush=True,
    )

    t0 = time.monotonic()
    with args.ledger.open("a") as ledger, Pool(processes=args.workers) as pool:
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
        summary.append(
            {
                "champion": champ,
                "run": Path(champ).parent.name,
                "arm": Path(champ).parent.name.rsplit("_s", 1)[0],
                "n": n,
                "best_L": row["L"],
                "best_seed": row["seed"],
                "valid_seeds": stats[(champ, n)],
                "total_seeds": args.seeds,
                "centers": row["centers"],
                "angles": row["angles"],
            }
        )
        print(
            f"{Path(champ).parent.name:>12} n={n:2d}  best L={row['L']:.6f} "
            f"(seed {row['seed']}, {stats[(champ, n)]}/{args.seeds} valid)"
        )
    args.summary.write_text(json.dumps({"rows": summary}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.summary}")
    return 0


def _reduce(best: dict, stats: dict, row: dict) -> None:
    if not row.get("valid"):
        return
    key = (row["champ"], row["n"])
    stats[key] = stats.get(key, 0) + 1
    if key not in best or row["L"] < best[key]["L"]:
        best[key] = row


if __name__ == "__main__":
    raise SystemExit(main())
