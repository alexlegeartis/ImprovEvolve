"""Control18 screening (runbook §11.5): every v2 champion, 600 s, one frozen seed.

Dev-side — Control18 is the control split, not held-out; no ALLOW_HELDOUT here and
none accepted. Candidates run SEQUENTIALLY: one candidate is 18 one-core workers on
an otherwise idle 96-core box, so no two candidates ever contend for cores and the
wall-clock budget buys every champion the same compute.

Idempotent: a champion already in the output JSONL is skipped, so a crash resumes
where it stopped instead of double-grading.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from study.expC_spherical.eval_lib import ADAPTERS, grade_split, read_split
from study.protocol.settings import grading_seed, manifest
from study.seeds.arms import load

HERE = Path(__file__).parent
REPO = HERE.parents[1]

SCREEN_SECONDS = float(manifest()["budgets"]["spherical"]["screening_seconds"])
CONTROL18 = read_split(REPO / manifest()["benchmarks"]["spherical"]["control_split"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="grade one champion, e.g. improve_r2")
    parser.add_argument("--smoke", action="store_true", help="2 configs x 45s")
    args = parser.parse_args()

    champions = json.load(open(HERE / "champions.json", encoding="utf-8"))
    if args.only:
        champions = [c for c in champions if f"{c['arm']}_r{c['replica']}" == args.only]
        if not champions:
            raise SystemExit(f"no champion named {args.only!r}")

    configs = CONTROL18[:2] if args.smoke else CONTROL18
    seconds = 45.0 if args.smoke else SCREEN_SECONDS
    seed = grading_seed()
    out = (
        HERE
        / "results"
        / ("screen_smoke.jsonl" if args.smoke else "screen_control18.jsonl")
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["arm"], row["replica"]))

    todo = [c for c in champions if (c["arm"], c["replica"]) not in done]
    print(
        f"{len(todo)}/{len(champions)} champions to grade: "
        f"{len(configs)} configs x {seconds:.0f}s, seed {seed} -> {out.name}",
        flush=True,
    )

    for c in todo:
        cls = load(HERE / "champions" / c["file"])
        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        metrics, per_config = grade_split(
            ADAPTERS[c["arm"]], cls, configs, seconds, seed
        )
        row = {
            "arm": c["arm"],
            "replica": c["replica"],
            "program_id": c["program_id"],
            "code_sha256": c["code_sha256"],
            "split": "control18_smoke" if args.smoke else "control18",
            "seconds": seconds,
            "seed": seed,
            "started_at": started,
            "duration_s": round(time.monotonic() - t0, 1),
            "metrics": metrics,
            "per_config": per_config,
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"{c['arm']} r{c['replica']}: fitness={metrics.get('fitness'):.6f} "
            f"valid={metrics.get('is_valid')} "
            f"improved={metrics.get('configs_improved')}/{len(configs)} "
            f"({row['duration_s']:.0f}s)",
            flush=True,
        )
    print("screening pass complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
