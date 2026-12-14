"""Matched-budget multi-seed transfer sweep for expF champions.

The paper validated ImprovEvolve with K=100 initial seeds per instance; the
single-seed sweep (validate_champion.py) gave the baseline only seed=0. This
runs entrypoint(hex_num=n, seed=s) for s in 0..K-1 over the full paper range
of n, validates every result with the problem's own checker, and keeps the
best valid configuration per (champion, n) as a replayable certificate.

Progress/crash-safety: every completed call is appended to a JSONL ledger;
reruns skip already-ledgered (champion, n, seed) triples.

Usage:
  python sweep_multiseed.py CHAMPION.py [CHAMPION2.py ...]
      [--instances 11 ... 23] [--seeds 100] [--workers 88]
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
import sys  # noqa: E402
import time  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"
sys.path.insert(0, str(PROBLEM))
import numpy as np  # noqa: E402, I001
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402

_MODULES: dict[str, object] = {}


def _load(path_str: str):
    mod = _MODULES.get(path_str)
    if mod is None:
        path = Path(path_str)
        spec = importlib.util.spec_from_file_location(f"champion_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[path_str] = mod
    return mod


def run_one(task: tuple[str, int, int]) -> dict:
    champ, n, seed = task
    t0 = time.monotonic()
    row: dict = {"champ": champ, "n": n, "seed": seed}
    try:
        centers, angles = _load(champ).entrypoint(hex_num=n, seed=seed)
        centers = np.asarray(centers, dtype=float)
        angles = np.asarray(angles, dtype=float).reshape(-1)
    except Exception as exc:
        row.update(valid=False, error=f"{type(exc).__name__}: {exc}")
        row["seconds"] = round(time.monotonic() - t0, 1)
        return row
    row["seconds"] = round(time.monotonic() - t0, 1)
    if centers.shape != (n, 2) or angles.shape != (n,):
        row.update(valid=False, error=f"shape {centers.shape}/{angles.shape}")
    elif not (np.all(np.isfinite(centers)) and np.all(np.isfinite(angles))):
        row.update(valid=False, error="non-finite values")
    elif check_hexagon_overlap_many(centers, angles):
        row.update(valid=False, error="overlap")
    else:
        row.update(
            valid=True,
            L=float(compute_outer_hex_side_length(centers, angles)),
            centers=centers.tolist(),
            angles=angles.tolist(),
        )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("champions", type=Path, nargs="+")
    parser.add_argument("--instances", type=int, nargs="+", default=list(range(11, 24)))
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=88)
    parser.add_argument(
        "--ledger", type=Path, default=Path(__file__).parent / "results" / "sweep_multiseed.jsonl"
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path(__file__).parent / "results" / "sweep_multiseed_summary.json",
    )
    args = parser.parse_args()

    done: set[tuple[str, int, int]] = set()
    best: dict[tuple[str, int], dict] = {}
    stats: dict[tuple[str, int], int] = {}
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["champ"], row["n"], row["seed"])
            done.add(key)
            _reduce(best, stats, row)

    tasks = [
        (str(c.resolve()), n, s)
        for c in args.champions
        for n in args.instances
        for s in range(args.seeds)
        if (str(c.resolve()), n, s) not in done
    ]
    total = len(tasks) + len(done)
    print(f"{len(tasks)} calls to run ({len(done)} already ledgered), workers={args.workers}", flush=True)

    t0 = time.monotonic()
    with args.ledger.open("a") as ledger, Pool(processes=args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            ledger.write(json.dumps(row) + "\n")
            ledger.flush()
            _reduce(best, stats, row)
            if i % 100 == 0 or i == len(tasks):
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
            f"{Path(champ).parent.name:>6} n={n:2d}  best L={row['L']:.6f} "
            f"(seed {row['seed']}, {stats[(champ, n)]}/{args.seeds} valid)"
        )
    args.summary.write_text(json.dumps({"total_calls": total, "rows": summary}, indent=2) + "\n", encoding="utf-8", newline="\n")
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
