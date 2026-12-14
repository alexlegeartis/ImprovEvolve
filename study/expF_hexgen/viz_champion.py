"""Render an expF champion's packing: n unit hexagons inside the enclosing hexagon.

Re-runs entrypoint(hex_num=n, seed=0) (deterministic), validates with the
problem's own helper, and draws the configuration with the recomputed L.

Usage:
  python viz_champion.py CHAMPION.py [--n 11] [--out packing.png]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "problems" / "hexagon_pack_general"))
from helper import (  # noqa: E402
    check_hexagon_overlap_many,
    compute_outer_hex_side_length,
    get_hexagon_vertices,
)


def load_program(path: Path):
    spec = importlib.util.spec_from_file_location(f"champion_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("champion", type=Path)
    parser.add_argument("--n", type=int, default=11)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    module = load_program(args.champion)
    centers, angles = module.entrypoint(hex_num=args.n, seed=0)
    centers = np.asarray(centers, dtype=float)
    angles = np.asarray(angles, dtype=float).reshape(-1)
    overlap = check_hexagon_overlap_many(centers, angles)
    side = compute_outer_hex_side_length(centers, angles)

    fig, ax = plt.subplots(figsize=(7, 7))
    outer_angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    outer = np.stack(
        [side * np.cos(outer_angles), side * np.sin(outer_angles)], axis=-1
    )
    ax.add_patch(
        Polygon(outer, closed=True, fill=False, edgecolor="black", linewidth=2)
    )
    cmap = plt.get_cmap("viridis")
    for i, (c, a) in enumerate(zip(centers, angles)):
        verts = get_hexagon_vertices(c, a)
        ax.add_patch(
            Polygon(
                verts,
                closed=True,
                facecolor=cmap(i / max(len(centers) - 1, 1)),
                edgecolor="black",
                alpha=0.75,
                linewidth=1,
            )
        )
    ax.set_aspect("equal")
    lim = side * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title(
        f"{args.champion.stem}  n={args.n}  L={side:.6f}  "
        f"{'VALID' if not overlap else 'OVERLAP'}"
    )
    ax.set_xticks([])
    ax.set_yticks([])

    out = args.out or args.champion.with_suffix("").parent / (
        f"packing_n{args.n}_{args.champion.stem}.png"
    )
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"L={side:.6f} valid={not overlap} -> {out}")
    return 0 if not overlap else 1


if __name__ == "__main__":
    raise SystemExit(main())
