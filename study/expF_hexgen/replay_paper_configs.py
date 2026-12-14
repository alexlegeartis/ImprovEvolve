"""Certificate check of ImprovEvolve's published hex packings.

Replays every ImprovEvolve/hexagon_data/best_config_{n}.json (the paper's
claimed artifacts) through OUR problem checker (problems/hexagon_pack_general/
helper.py, vectorized, equality-proven vs the original) and diffs the
recomputed side length L against the values printed in the paper tables
(tab:new_sota_transposed for n=11,12; tab:hex_large_scale for n=13-30).

The checker reads ONLY the serialized payload — nothing is recomputed from the
generator side.

Usage:
  python replay_paper_configs.py [--json-out results/replay_paper_configs.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"
CONFIG_DIR = REPO / "hexagon_data"

sys.path.insert(0, str(PROBLEM))
import numpy as np  # noqa: E402, I001
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402

# Values as printed. Historical comparisons are documented in the root README.
PAPER = {
    11: {"improv": 3.9245, "plus_e": 3.9245},
    12: {"improv": 3.9416, "plus_e": 3.9416},
    13: {"improv": 4.0000, "plus_e": 4.0000},
    14: {"improv": 4.2724, "plus_e": 4.2690},
    15: {"improv": 4.4473, "plus_e": 4.4473},
    16: {"improv": 4.5275, "plus_e": 4.5275},
    17: {"improv": 4.6188, "plus_e": 4.6136},
    18: {"improv": 4.6188, "plus_e": 4.6188},
    19: {"improv": 4.6188, "plus_e": 4.6188},
    20: {"improv": 5.0000, "plus_e": 5.0000},
    21: {"improv": 5.0000, "plus_e": 5.0000},
    22: {"improv": 5.2857, "plus_e": 5.2856},
    23: {"improv": 5.4848, "plus_e": 5.4000},
    24: {"improv": 5.4848, "plus_e": 5.4848},
    25: {"improv": 5.6510, "plus_e": 5.6239},
    26: {"improv": 5.7142, "plus_e": 5.7097},
    27: {"improv": 5.7142, "plus_e": 5.7142},
    28: {"improv": 5.9723, "plus_e": 5.9089},
    29: {"improv": 6.0000, "plus_e": 6.0000},
    30: {"improv": 6.0045, "plus_e": 6.0000},
}
TOL = 5e-5  # claimed values are printed to 4 decimals


def replay(path: Path, n: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    centers = np.asarray(data["centers"], dtype=float)
    angles = np.asarray(data["angles"], dtype=float).reshape(-1)
    if centers.shape != (n, 2) or angles.shape != (n,):
        return {"n": n, "valid": False, "error": f"shape {centers.shape}/{angles.shape}"}
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(angles))):
        return {"n": n, "valid": False, "error": "non-finite values"}
    overlap = check_hexagon_overlap_many(centers, angles)
    side = float(compute_outer_hex_side_length(centers, angles))
    return {"n": n, "valid": not overlap, "L": side}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    ok = True
    for path in sorted(CONFIG_DIR.glob("best_config_*.json")):
        n = int(path.stem.rsplit("_", 1)[1])
        row = replay(path, n)
        claims = PAPER.get(n, {})
        claimed = min(v for v in (claims.get("improv"), claims.get("plus_e")) if v) if claims else None
        row["claimed"] = claimed
        if not row["valid"]:
            verdict = f"INVALID ({row.get('error', 'overlap')})"
            ok = False
        elif claimed is None:
            verdict = "no paper claim (extra config)"
        else:
            diff = row["L"] - claimed
            stands = diff <= TOL
            verdict = f"{'VALID' if stands else 'WORSE than claimed'} (diff {diff:+.6f})"
            if not stands:
                ok = False
        row["verdict"] = verdict
        l_str = f"{row['L']:.6f}" if row["valid"] else "-"
        print(f"n={n:2d}  L={l_str:>10}  claimed={claimed}  {verdict}")
        rows.append(row)

    if args.json_out:
        args.json_out.write_text(json.dumps({"tolerance": TOL, "rows": rows}, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"\nwrote {args.json_out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
