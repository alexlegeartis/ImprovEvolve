"""Freeze the 15 Exp A v2 champions as loadable files, for screening and held-out use.

Champion rule is the deliverable's, verbatim: argmax metrics.fitness over every graded
program in the run (deliverable_expA_v2/code/eval_experiment_a.py, Run.champion).
Every extracted fitness is cross-checked against the deliverable's per_run.json — a mismatch
means this script and the published analysis disagree about who the champion is, and it dies
rather than freeze the wrong program.
"""

from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
ARMS = ("basic", "improve", "mixed")
N_REPLICAS = 5
PER_RUN = REPO / "deliverable_expA_v2/results/per_run.json"


def champion_of(store: Path) -> dict:
    best = None
    for f in glob.glob(f"{store}/programs/*.json"):
        d = json.load(open(f, encoding="utf-8"))
        m = d.get("metrics", {})
        if "fitness" not in m:
            continue
        if best is None or float(m["fitness"]) > float(best["metrics"]["fitness"]):
            best = d
    if best is None:
        raise RuntimeError(f"no graded programs in {store}")
    return best


def main() -> int:
    recorded = {
        (r["arm"], r["replica"]): r["final_fitness"] for r in json.load(open(PER_RUN, encoding="utf-8"))
    }
    out_dir = HERE / "champions"
    out_dir.mkdir(exist_ok=True)
    manifest = []

    for arm in ARMS:
        for i in range(1, N_REPLICAS + 1):
            store = REPO / f"outputs/expA_v2/{arm}_r{i}/storage/spherical_{arm}"
            champ = champion_of(store)
            fitness = float(champ["metrics"]["fitness"])
            want = recorded[(arm, i)]
            if round(fitness, 6) != want:
                raise RuntimeError(
                    f"{arm} r{i}: extracted champion fitness {fitness!r} != "
                    f"deliverable per_run.json {want!r}"
                )
            code = champ["code"]
            path = out_dir / f"{arm}_r{i}.py"
            path.write_text(code, encoding="utf-8", newline="\n")
            manifest.append(
                {
                    "arm": arm,
                    "replica": i,
                    "file": path.name,
                    "program_id": champ["id"],
                    "fitness_dev14": fitness,
                    "iteration": champ["iteration"],
                    "created_at": champ["created_at"],
                    "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                    "source_store": str(store.relative_to(REPO)),
                }
            )
            print(f"{arm} r{i}: {champ['id']}  fitness={fitness:.6f}  OK")

    (HERE / "champions.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{len(manifest)} champions frozen -> {out_dir.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
