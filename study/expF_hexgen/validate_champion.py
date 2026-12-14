"""Transfer sweep for expF_hexgen champions: re-validate at OTHER instance sizes.

Loads a champion program file (fetch it via `gigaevo top` from the run's disk
storage — never scrape logs), calls entrypoint(hex_num=n, seed=0) for each n,
and validates with the PROBLEM's own geometry (helper.py): overlap check with
the count pinned to the requested n, plus the recomputed enclosing side length.
This is the honest version of the paper's footnote-1 protocol: the n=11-evolved
program is *asked* for n=12 instead of having its 11-hexagon config re-validated
against a 12-hexagon spec.

Usage:
  python validate_champion.py CHAMPION.py [--instances 11 12 14 15 16 17 23]
                                          [--budget SECONDS]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"

sys.path.insert(0, str(PROBLEM))
import numpy as np  # noqa: E402, I001
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402


def load_program(path: Path):
    spec = importlib.util.spec_from_file_location(f"champion_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_at(module, n: int, budget: float | None) -> dict:
    if budget is not None and hasattr(module, "_DIRECT_TIME_BUDGET_S"):
        module._DIRECT_TIME_BUDGET_S = budget
    t0 = time.monotonic()
    try:
        centers, angles = module.entrypoint(hex_num=n, seed=0)
    except Exception as exc:
        return {"n": n, "valid": False, "error": f"{type(exc).__name__}: {exc}"}
    elapsed = time.monotonic() - t0
    centers = np.asarray(centers, dtype=float)
    angles = np.asarray(angles, dtype=float).reshape(-1)
    if centers.shape != (n, 2) or angles.shape != (n,):
        return {
            "n": n,
            "valid": False,
            "error": f"shape {centers.shape}/{angles.shape}",
        }
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(angles))):
        return {"n": n, "valid": False, "error": "non-finite values"}
    overlap = check_hexagon_overlap_many(centers, angles)
    side = compute_outer_hex_side_length(centers, angles)
    return {
        "n": n,
        "valid": not overlap,
        "L": round(float(side), 6),
        "seconds": round(elapsed, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("champion", type=Path)
    parser.add_argument(
        "--instances", type=int, nargs="+", default=[11, 12, 14, 15, 16, 17, 23]
    )
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    module = load_program(args.champion)
    rows = [validate_at(module, n, args.budget) for n in args.instances]
    for row in rows:
        if row["valid"]:
            print(f"n={row['n']:2d}  VALID    L={row['L']:.4f}  {row['seconds']:6.1f}s")
        else:
            print(f"n={row['n']:2d}  INVALID  {row.get('error', 'overlap')}")
    report = {"champion": str(args.champion), "results": rows}
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"\nwrote {args.json_out}")
    return 0 if all(r["valid"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
