"""Extract per-run champions from Exp G disk storage after completion.

Champion = highest metrics.fitness in the run's program archive (ties broken
by earliest created_at). Seed-pool baseline = best of the run's 5 earliest
programs (the graded seeds). Writes champion code to champions/<run>/ and a
summary table to results/champions_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO / "outputs" / "expG_hexrange"
OUT_DIR = Path(__file__).parent / "champions"
TRAIN_N = (11, 12, 15, 17, 23)


def main() -> int:
    summary = []
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        progs = []
        for f in run_dir.glob("storage/*/programs/*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            m = d.get("metrics") or {}
            if "fitness" not in m:
                continue
            progs.append(d)
        progs.sort(key=lambda d: d["created_at"])
        seeds = progs[:5]
        champ = max(progs, key=lambda d: (d["metrics"]["fitness"], d["created_at"]))
        run = run_dir.name
        dest = OUT_DIR / run
        dest.mkdir(parents=True, exist_ok=True)
        code_path = dest / f"top_1_{champ['id'][:8]}.py"
        code_path.write_text(champ["code"], encoding="utf-8", newline="\n")
        m = champ["metrics"]
        row = {
            "run": run,
            "champion_id": champ["id"],
            "iteration": champ["iteration"],
            "created_at": champ["created_at"],
            "fitness": m["fitness"],
            "n_valid": m.get("n_valid"),
            "per_n_L": {
                str(n): -m[f"fitness_{n}"] for n in TRAIN_N if f"fitness_{n}" in m
            },
            "seed_pool_best": max(s["metrics"]["fitness"] for s in seeds),
            "n_programs": len(progs),
            "code_path": str(code_path.relative_to(REPO)),
        }
        row["improvement_over_seed"] = row["fitness"] - row["seed_pool_best"]
        summary.append(row)
        print(json.dumps(row))

    out = Path(__file__).parent / "results" / "champions_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
