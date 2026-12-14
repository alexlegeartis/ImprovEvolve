"""Build the frozen spherical splits and the dated Cohn snapshot (runbook 11.1-11.3).

Selection is deterministic and blind to results: membership depends only on the
dimension and the code size N, never on an observed gain. That is the whole point
— a control set chosen after seeing which cases improved would prove nothing.

  dev14      the existing PANEL: the 14 high-headroom cases evolution already saw.
  test76     every other case in the 90-case benchmark. Held out.
  control18  two cases per dimension d=8..16, nearest the 1/3 and 2/3 quantiles of
             the held-out N for that dimension.
  full9      one case per dimension, nearest the median held-out N.

control18 and full9 are subsets of test76, so they stay held out too.

The splits say *which* cases. The snapshot says what Cohn's value *was* on the day
we froze it, with a hash of the coordinates it came from — that is the baseline
every reported gain is measured against, and it must not drift underneath us.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems/spherical_codes_improver_general"
PROTOCOL = REPO / "study/protocol"
SOURCE_URL = "https://spherical-codes.org/data/{d}/{n}"

Case = tuple[int, int]


def load_catalogue():
    sys.path.insert(0, str(PROBLEM))
    try:
        spec = importlib.util.spec_from_file_location(
            "cohn_catalogue", PROBLEM / "cohn_catalogue.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(PROBLEM))


def nearest_to_quantile(sizes: list[int], quantile: float) -> int:
    """The N closest to a quantile of the held-out sizes; ties go to the smaller N."""
    target = float(np.quantile(sizes, quantile))
    return min(sorted(sizes), key=lambda n: (abs(n - target), n))


def build_splits(catalogue) -> dict[str, list[Case]]:
    all90 = sorted(catalogue.CONFIGS)
    dev14 = sorted(catalogue.PANEL)
    test76 = sorted(set(all90) - set(dev14))

    heldout_by_dimension: dict[int, list[int]] = {}
    for dimension, count in test76:
        heldout_by_dimension.setdefault(dimension, []).append(count)

    control18: list[Case] = []
    full9: list[Case] = []
    for dimension in sorted(heldout_by_dimension):
        sizes = heldout_by_dimension[dimension]
        for quantile in (1 / 3, 2 / 3):
            case = (dimension, nearest_to_quantile(sizes, quantile))
            if case not in control18:
                control18.append(case)
        full9.append((dimension, nearest_to_quantile(sizes, 0.5)))

    return {
        "all90": all90,
        "dev14": dev14,
        "test76": test76,
        "control18": sorted(control18),
        "full9": sorted(full9),
    }


def write_split(path: Path, cases: list[Case]) -> None:
    lines = ["dimension,count"] + [f"{d},{n}" for d, n in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_snapshot(catalogue, all90: list[Case]) -> dict:
    configs = []
    for dimension, count in all90:
        packing = catalogue._packing_path(dimension, count)
        points, mu_cohn = catalogue.load_frozen(dimension, count)
        configs.append(
            {
                "dimension": dimension,
                "count": count,
                "mu_cohn": mu_cohn,
                "source_url": SOURCE_URL.format(d=dimension, n=count),
                "packing_sha256": hashlib.sha256(packing.read_bytes()).hexdigest(),
                "cached_at": datetime.fromtimestamp(
                    packing.stat().st_mtime, tz=UTC
                ).isoformat(),
                "shape": list(points.shape),
            }
        )
    return {
        "frozen_at": datetime.now(UTC).isoformat(),
        "source": SOURCE_URL,
        "provenance": "public catalogue only; no private correspondence",
        "mu_definition": "max_{i<j} <x_i, x_j> over unit-norm rows, float64",
        "note": (
            "mu_cohn is recomputed from the cached coordinates, never transcribed. "
            "cached_at is when each packing was fetched, which is NOT necessarily "
            "today: the catalogue is live and some entries may have been improved "
            "since. Re-fetch and rebuild before claiming a gain over 'the current "
            "catalogue'."
        ),
        "configs": configs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild in memory and fail if the files on disk disagree",
    )
    args = parser.parse_args()

    catalogue = load_catalogue()
    splits = build_splits(catalogue)
    snapshot = build_snapshot(catalogue, splits["all90"])

    wanted = {
        PROTOCOL / f"splits/spherical_{name}.csv": "\n".join(
            ["dimension,count"] + [f"{d},{n}" for d, n in cases]
        )
        + "\n"
        for name, cases in splits.items()
    }
    wanted[PROTOCOL / "catalogue/cohn_snapshot.json"] = (
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n"
    )

    if args.check:
        for path, content in wanted.items():
            if not path.exists():
                print(f"MISSING {path.relative_to(REPO)}")
                return 1
            if path.name != "cohn_snapshot.json" and path.read_text(encoding="utf-8") != content:
                print(f"DRIFTED {path.relative_to(REPO)}")
                return 1
        print("splits on disk match the deterministic rule")
        return 0

    for path, content in wanted.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")

    for name, cases in splits.items():
        print(f"{name:>10}: {len(cases):3d} cases")
    print(f"  snapshot: {len(snapshot['configs'])} configs -> cohn_snapshot.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
