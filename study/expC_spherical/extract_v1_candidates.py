"""Freeze the v1 strong-seed candidates (preregistration amendment, 2026-07-18).

Amendment, decided BEFORE any held-out data exists: add the Exp A v1 improve-arm
champion (evolved from the GPT-5-Pro seed pool) and its best seed program as
held-out candidates. v1 is superseded for the ARM COMPARISON (unequal seeds) but
its champion is a legitimate capability candidate; the seed row isolates what
evolution added on top of the strong start. Selection is dev-only: same argmax
metrics.fitness rule as extract_champions.py, cross-checked against the v1
deliverable's per_run.json (snapshotted from ImprovEvolve git 3cd0c21 to
results/v1_per_run.json). v1 runs graded on dev14 only — never control18/test76.
"""

from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
STORE = REPO / "outputs/2026-07-14/23-54-43/storage/spherical_improve"
PER_RUN = HERE / "results" / "v1_per_run.json"
SEED_SOURCE = "initial_program"


def graded_programs(store: Path) -> list[dict]:
    programs = []
    for f in glob.glob(f"{store}/programs/*.json"):
        d = json.load(open(f, encoding="utf-8"))
        if "fitness" in d.get("metrics", {}):
            programs.append(d)
    if not programs:
        raise RuntimeError(f"no graded programs in {store}")
    return programs


def entry(name: str, role: str, program: dict) -> dict:
    code = program["code"]
    path = HERE / "champions" / f"{name}.py"
    path.write_text(code, encoding="utf-8", newline="\n")
    print(f"{name}: {program['id']}  fitness={program['metrics']['fitness']:.6f}  OK")
    return {
        "name": name,
        "role": role,
        "arm": "improve",
        "replica": 1,
        "file": path.name,
        "program_id": program["id"],
        "fitness_dev14": float(program["metrics"]["fitness"]),
        "iteration": program["iteration"],
        "created_at": program["created_at"],
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "source_store": str(STORE.relative_to(REPO)),
    }


def main() -> int:
    recorded = next(
        r
        for r in json.load(open(PER_RUN, encoding="utf-8"))
        if r["arm"] == "improve" and r["replica"] == 1
    )
    programs = graded_programs(STORE)
    champion = max(programs, key=lambda d: float(d["metrics"]["fitness"]))
    seeds = [d for d in programs if d.get("metadata", {}).get("source") == SEED_SOURCE]
    if len(seeds) != 5:
        raise RuntimeError(f"expected 5 seed programs, found {len(seeds)}")
    seed = max(seeds, key=lambda d: float(d["metrics"]["fitness"]))

    for program, want in (
        (champion, recorded["final_fitness"]),
        (seed, recorded["seed_fitness"]),
    ):
        got = float(program["metrics"]["fitness"])
        if round(got, 6) != want:
            raise RuntimeError(
                f"{program['id']}: extracted fitness {got!r} != v1 per_run.json {want!r}"
            )

    manifest = json.load(open(HERE / "champions.json", encoding="utf-8"))
    manifest = [c for c in manifest if "name" not in c]
    manifest.append(entry("v1_improve_r1", "v1 strong-seed champion", champion))
    manifest.append(entry("v1_improve_r1_seed", "v1 best seed (GPT-5-Pro pool)", seed))
    (HERE / "champions.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{len(manifest)} entries -> champions.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
