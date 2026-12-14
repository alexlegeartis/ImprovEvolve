"""Compare the Exp G deployment sweep against the paper bars.

Same pattern as study/expF_hexgen/compare_sweep_to_bars.py: replay every
best certificate through the geometry verifier before trusting it, then
report per-n margins vs {prior SOTA, paper ImprovEvolve, paper +E}. Adds the
Exp G questions: per-arm deployment bests (improve vs basic champions under
the same 20 s/call, 100-seed protocol) and a 3-decimal verdict column (the
paper reports 3 digits). If the expF sweep verdict file exists, its per-n
best is included as the r303-era deployment reference.
"""

import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
PROBLEM = REPO / "problems" / "hexagon_pack_general"
EXPF = REPO / "study" / "expF_hexgen"
sys.path.insert(0, str(PROBLEM))
sys.path.insert(0, str(EXPF))

import numpy as np  # noqa: E402, I001
from helper import check_hexagon_overlap_many, compute_outer_hex_side_length  # noqa: E402
from replay_paper_configs import PAPER, TOL  # noqa: E402

RESULTS = Path(__file__).parent / "results"


def main() -> int:
    if len(sys.argv) > 1:
        summary_path = Path(sys.argv[1])
        out_path = summary_path.with_name(
            summary_path.stem.replace("_summary", "") + "_vs_bars.json"
        )
    else:
        summary_path = RESULTS / "sweep_champions_summary.json"
        out_path = RESULTS / "sweep_vs_bars.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_n: dict[int, dict] = {}
    by_arm_n: dict[tuple[str, int], dict] = {}
    for row in summary["rows"]:
        n = row["n"]
        centers = np.asarray(row["centers"], dtype=float)
        angles = np.asarray(row["angles"], dtype=float).reshape(-1)
        overlap = bool(check_hexagon_overlap_many(centers, angles))
        L_replay = float(compute_outer_hex_side_length(centers, angles))
        rec = {
            "run": row["run"],
            "arm": row["arm"],
            "seed": row["best_seed"],
            "L_sweep": row["best_L"],
            "L_replay": L_replay,
            "replay_valid": not overlap,
            "valid_seeds": row["valid_seeds"],
            "total_seeds": row["total_seeds"],
        }
        if not rec["replay_valid"]:
            print(f"REPLAY INVALID: {row['run']} n={n} — excluded", file=sys.stderr)
            continue
        if abs(L_replay - row["best_L"]) > 1e-9:
            print(f"REPLAY MISMATCH: {row['run']} n={n}", file=sys.stderr)
        if n not in by_n or L_replay < by_n[n]["L_replay"]:
            by_n[n] = rec
        key = (row["arm"], n)
        if key not in by_arm_n or L_replay < by_arm_n[key]["L_replay"]:
            by_arm_n[key] = rec

    expf_ref: dict[int, float] = {}
    expf_path = EXPF / "results" / "sweep_vs_bars.json"
    if expf_path.exists():
        for r in json.loads(expf_path.read_text(encoding="utf-8")):
            expf_ref[r["n"]] = r["L_replay"]

    out = []
    print(
        f"{'n':>3} {'best L':>10} {'run':>12} {'seed':>4} {'improve':>10} "
        f"{'basic':>10} {'expF':>10} | vs prior / improv / +E   (3dp vs +E)"
    )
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
                flags[name] = (
                    f"{'BEAT' if margin > TOL else ('tie' if abs(margin) <= TOL else 'miss')}"
                    f"{margin:+.6f}"
                )
        plus_e = bars.get("plus_e")
        round3 = (
            "n/a"
            if plus_e is None
            else ("MATCH" if round(rec["L_replay"], 3) <= round(plus_e, 3) else "miss")
        )
        arm_L = {
            arm: by_arm_n[(arm, n)]["L_replay"] if (arm, n) in by_arm_n else None
            for arm in ("improve", "basic")
        }
        fmt = lambda x: "    --    " if x is None else f"{x:>10.6f}"  # noqa: E731
        print(
            f"{n:>3} {rec['L_replay']:>10.6f} {rec['run']:>12} {rec['seed']:>4} "
            f"{fmt(arm_L['improve'])} {fmt(arm_L['basic'])} {fmt(expf_ref.get(n))} | "
            f"prior {flags['prior']:<15} improv {flags['improv']:<15} "
            f"+E {flags['plus_e']:<15} ({round3})"
        )
        out.append(
            {
                "n": n,
                **rec,
                "arm_best": arm_L,
                "expF_deploy_ref": expf_ref.get(n),
                "bars": bars,
                "flags": flags,
                "round3_vs_plus_e": round3,
            }
        )

    for arm in ("improve", "basic"):
        wins = sum(
            1
            for n in sorted(by_n)
            if by_arm_n.get((arm, n))
            and all(
                by_arm_n[(arm, n)]["L_replay"] <= by_arm_n[(o, n)]["L_replay"] + 1e-12
                for o in ("improve", "basic")
                if (o, n) in by_arm_n
            )
        )
        ratios = [
            by_arm_n[(arm, n)]["L_replay"] / math.sqrt(n)
            for n in sorted(by_n)
            if (arm, n) in by_arm_n
        ]
        if not ratios:
            print(f"arm {arm:>7}: no valid cells")
            continue
        print(
            f"arm {arm:>7}: per-n wins-or-ties {wins}/{len(by_n)}, "
            f"mean L/sqrt(n) {sum(ratios) / len(ratios):.6f}"
        )

    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
