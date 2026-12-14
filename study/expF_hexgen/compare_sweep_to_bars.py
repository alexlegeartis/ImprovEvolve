"""Compare multi-seed sweep bests against the paper bars, replaying each
best certificate through the geometry verifier before trusting it.

Bars per n (replay_paper_configs.PAPER): prior SOTA, paper ImprovEvolve,
paper ImprovEvolve+E. Output: per-n overall best (champion, seed, L),
re-verified, with beat/miss margins vs each bar.
"""

import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(REPO / "study" / "expF_hexgen"))

import numpy as np  # noqa: E402, I001
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402
from replay_paper_configs import PAPER, TOL  # noqa: E402

RESULTS = Path(__file__).parent / "results"


def main() -> int:
    summary = json.loads((RESULTS / "sweep_multiseed_summary.json").read_text(encoding="utf-8"))
    by_n: dict[int, dict] = {}
    for row in summary["rows"]:
        n = row["n"]
        champ = Path(row["champion"]).parts[-2]
        centers = np.asarray(row["centers"], dtype=float)
        angles = np.asarray(row["angles"], dtype=float).reshape(-1)
        overlap = bool(check_hexagon_overlap_many(centers, angles))
        L_replay = float(compute_outer_hex_side_length(centers, angles))
        rec = {
            "champion": champ,
            "seed": row["best_seed"],
            "L_sweep": row["best_L"],
            "L_replay": L_replay,
            "replay_valid": not overlap,
            "valid_seeds": row["valid_seeds"],
        }
        if not rec["replay_valid"]:
            print(f"REPLAY INVALID: {champ} n={n} — excluded", file=sys.stderr)
            continue
        if abs(L_replay - row["best_L"]) > 1e-9:
            print(f"REPLAY MISMATCH: {champ} n={n}", file=sys.stderr)
        if n not in by_n or L_replay < by_n[n]["L_replay"]:
            by_n[n] = rec

    out = []
    print(f"{'n':>3} {'best L':>10} {'champ':>5} {'seed':>4} | prior improv +E  (beat = L < bar - tol)")
    for n in sorted(by_n):
        rec = by_n[n]
        bars = PAPER.get(n, {})
        flags = {}
        for name in ("prior", "improv", "plus_e"):
            bar = bars.get(name)
            if bar is None:
                flags[name] = "n/a"
            else:
                margin = bar - rec["L_replay"]
                flags[name] = f"{'BEAT' if margin > TOL else ('tie' if abs(margin) <= TOL else 'miss')}{margin:+.6f}"
        print(
            f"{n:>3} {rec['L_replay']:>10.6f} {rec['champion']:>5} {rec['seed']:>4} | "
            f"prior {flags['prior']:<16} improv {flags['improv']:<16} +E {flags['plus_e']}"
        )
        out.append({"n": n, **rec, "bars": bars, "flags": flags})

    (RESULTS / "sweep_vs_bars.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {RESULTS / 'sweep_vs_bars.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
