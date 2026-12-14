"""Seed smoke for hexagon_pack_general: every transferred seed, n=11 and n=12.

Patches each seed's _DIRECT_TIME_BUDGET_S down so the whole smoke stays short;
the full 240 s budget is exercised only in the real runs. Validates with the
PROBLEM's own checker (helper.check_hexagon_overlap_many) — the same functions
validate.py uses — so a smoke pass means the harness would accept the config.

Run only when the box is idle (wall-clock-graded work owns it otherwise).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"

sys.path.insert(0, str(PROBLEM))
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402, I001


def load_seed(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=20.0)
    parser.add_argument("--instances", type=int, nargs="+", default=[11, 12])
    args = parser.parse_args()

    failures = 0
    for path in sorted((PROBLEM / "initial_programs").glob("*_direct.py")):
        module = load_seed(path)
        module._DIRECT_TIME_BUDGET_S = args.budget
        for n in args.instances:
            t0 = time.monotonic()
            centers, angles = module.entrypoint(hex_num=n, seed=0)
            elapsed = time.monotonic() - t0
            ok = (
                centers.shape == (n, 2)
                and angles.shape == (n,)
                and not check_hexagon_overlap_many(centers, angles)
            )
            side = compute_outer_hex_side_length(centers, angles)
            fell_back = (
                abs(side - compute_outer_hex_side_length(*module._direct_fallback(n)))
                < 1e-12
            )
            status = "OK " if ok else "FAIL"
            if not ok:
                failures += 1
            print(
                f"{status} {path.stem:16s} n={n:2d} L={side:.4f} "
                f"{elapsed:6.1f}s{'  (fallback row)' if fell_back else ''}",
                flush=True,
            )
    print(f"\n{'SMOKE FAIL' if failures else 'SMOKE PASS'} ({failures} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
