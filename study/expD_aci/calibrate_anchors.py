"""Exp D anchor calibration (plan step 2). The shipped verifier must reproduce
both published anchors BEFORE any condition runs:

  AlphaEvolve start  artifacts/alphaevolve_start.json  -> 0.96102 (paper, 5 dp)
  Adapted record     artifacts/adapted_record.json     -> 0.9625839725411991

The start anchor is in this archive and its half of the check runs as shipped. The
adapted record is a run artifact and is not: pass it with --record, shaped like the
start file ({"fitness": float, "f": [...]}), to run the second half.

Prints observed |dC| and the manifest tolerance fills. verifier_abs_tolerance
covers the anchor reproduction error with margin; acceptance_abs_tolerance is
self-normalized to 10% of the adapted gain (record - start), not an absolute
constant. Exit 1 on any reproduction failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.expD_aci import verifier

HERE = Path(__file__).parent
REPO = HERE.parents[1]
PAPER_START_C = 0.96102
VERIFIER_ABS_TOLERANCE = 1e-9


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", type=Path, default=HERE / "artifacts" / "adapted_record.json"
    )
    parser.add_argument(
        "--start", type=Path, default=HERE / "artifacts" / "alphaevolve_start.json"
    )
    args = parser.parse_args()

    ok = True

    start = json.load(open(args.start, encoding="utf-8"))
    rep_start = verifier.verify(np.asarray(start["f"], dtype=np.float64))
    d_start = abs(round(rep_start["c"], 5) - PAPER_START_C)
    print(
        f"start:  C={rep_start['c']:.16f}  paper={PAPER_START_C}  "
        f"|d(5dp)|={d_start:.1e}  pad_sens={rep_start['padding_sensitivity_abs']:.1e}  "
        f"fft_vs_direct={rep_start['reduced_fft_vs_direct_abs_diff']:.1e}"
    )
    if round(rep_start["c"], 5) != PAPER_START_C:
        print("FAIL: start anchor does not round to the paper value")
        ok = False

    record = json.load(open(args.record, encoding="utf-8"))
    stored_c = float(record["fitness"])
    rep_rec = verifier.verify(np.asarray(record["f"], dtype=np.float64))
    d_rec = abs(rep_rec["c"] - stored_c)
    print(
        f"record: C={rep_rec['c']:.16f}  stored={stored_c:.16f}  |d|={d_rec:.1e}  "
        f"pad_sens={rep_rec['padding_sensitivity_abs']:.1e}  "
        f"fft_vs_direct={rep_rec['reduced_fft_vs_direct_abs_diff']:.1e}"
    )
    for key in ("l2_sq", "l1", "linf"):
        stored = float(record["metrics"][key])
        d = abs(rep_rec[key] - stored)
        print(f"  {key}: {rep_rec[key]:.16f} stored {stored:.16f} |d|={d:.1e}")
        if d > VERIFIER_ABS_TOLERANCE:
            print(f"FAIL: {key} beyond verifier tolerance")
            ok = False
    if d_rec > VERIFIER_ABS_TOLERANCE:
        print("FAIL: record anchor beyond verifier tolerance")
        ok = False

    gain = stored_c - rep_start["c"]
    acceptance = round(0.10 * gain, 6)
    print(
        f"\nmanifest fills:\n"
        f"  verifier_abs_tolerance:   {VERIFIER_ABS_TOLERANCE:.0e} "
        f"(anchor error {d_rec:.1e} with margin)\n"
        f"  acceptance_abs_tolerance: {acceptance} "
        f"(10% of adapted gain {gain:.6f}, self-normalized)"
    )
    print("CALIBRATION", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
