"""Exploratory deep tier: 3600 s improve chains on the k x t boundary sizes.

At the top budget (T = 31.5 ks) the k x t split sweep chooses t = 1800 s —
the longest chain in the ledger — at n = 16 and n = 27: a boundary
solution, so chain depth is right-censored exactly there. This runner
extends the improve arm's chain-length axis on those two sizes only:
6 fresh seeds x 3600 s per champion (36 chains, ~36 CPU-h).

EXPLORATORY by design: separate ledger, seed base 30000 (disjoint from
the protocol's 10000/20000 ranges so chains stay independent samples),
launched only after the clean sweep completes. The frozen Option-A
protocol and results/sweep_clean.jsonl are untouched; the paper figure
stays clean-ledger-only unless the extended variant is signed off.

Usage: python sweep_deep3600.py [--workers 36]
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool, Value
from pathlib import Path
import sys
import time

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from sweep_bigbudget import _pin_worker, run_one  # noqa: E402

SIZES = (16, 27)
SEED0 = 30_000
N_SEEDS = 6
WALL = 3600.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument(
        "--ledger", type=Path, default=HERE / "results" / "sweep_deep3600.jsonl"
    )
    args = parser.parse_args()

    champs = [
        str(next(d.glob("top_1_*.py")).resolve())
        for d in sorted((HERE / "champions").iterdir())
        if d.name.startswith("improve_s")
    ]
    done: set[tuple[str, int, int]] = set()
    if args.ledger.exists():
        for line in args.ledger.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["champ"], row["n"], row["seed"]))
    tasks = [
        (champ, "improve", n, s, WALL)
        for champ in champs
        for n in SIZES
        for s in range(SEED0, SEED0 + N_SEEDS)
        if (champ, n, s) not in done
    ]
    print(f"{len(tasks)} exploratory 3600 s chains ({len(done)} ledgered)", flush=True)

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
            print(
                f"[{i}/{len(tasks)}] n={row['n']} seed={row['seed']} "
                f"valid={row['valid']} L={row.get('L')} {row['seconds']}s "
                f"(elapsed {(time.monotonic() - t0) / 60:.0f}m)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
