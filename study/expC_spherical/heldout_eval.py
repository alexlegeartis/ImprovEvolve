"""Held-out spherical evaluation (runbook §11.4 test76, §11.5 full9). GATED.

Runs ONLY with ALLOW_HELDOUT=1 and a verified protocol lock, after the explicit
Telegram approval the preregistration requires. Everything dev-side — champion
selection, Generic-BH calibration — must be complete and COMMITTED before this
executes; nothing dev-side may change after test76 is seen.

One uniform batch: each candidate x each of the manifest's three frozen held-out
execution seeds, candidates strictly sequential, 18 concurrent one-core workers per
candidate (the same concurrency the Control18 screening ran on this box, so the
pid-pinning collision odds match the dev-side precedent). test76 runs the screening
budget, full9 the maximum-effort budget.

--smoke grades 2 CONTROL split configs at 45 s and skips the guards: it verifies
wiring without touching held-out data, which is the point.

Idempotent: (candidate, seed) rows already in the output JSONL are skipped.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from study.common.adapters import UnifiedAdapter
from study.common.heldout_guard import assert_heldout_allowed, require_lock
from study.expC_spherical.eval_lib import ADAPTERS, grade_split, read_split
from study.expC_spherical.generic_bh import PARAMS_FILE, load_params, tuned
from study.protocol.settings import manifest
from study.seeds.arms import load

HERE = Path(__file__).parent
REPO = HERE.parents[1]

MAX_WORKERS = 18
# One candidate per representation, selected on dev14 alone, plus the classical
# baseline: the uniform batch §11.4's per-arm held-out comparison needs.
# Amendment 2026-07-18 (before any held-out data): v1 strong-seed champion + its
# best GPT-5-Pro seed — capability row + seed control (extract_v1_candidates.py).
CANDIDATES = (
    "improve_r2",
    "basic_r3",
    "mixed_r5",
    "generic_bh",
    "v1_improve_r1",
    "v1_improve_r1_seed",
)

SPLITS = {
    "test76": ("heldout_split", "screening_seconds"),
    "full9": ("maximum_effort_split", "maximum_effort_seconds"),
}


def candidate_class(name: str) -> tuple[type, object, dict]:
    """(program class, adapter, attestation fields) for one candidate name."""
    if name == "generic_bh":
        params = load_params()
        import hashlib

        yaml_sha = hashlib.sha256(PARAMS_FILE.read_bytes()).hexdigest()
        return (
            tuned(params),
            UnifiedAdapter,
            {"params": params, "yaml_sha256": yaml_sha},
        )
    champions = {
        c.get("name", f"{c['arm']}_r{c['replica']}"): c
        for c in json.load(open(HERE / "champions.json", encoding="utf-8"))
    }
    c = champions[name]
    fields = {
        "arm": c["arm"],
        "replica": c["replica"],
        "program_id": c["program_id"],
        "code_sha256": c["code_sha256"],
    }
    return load(HERE / "champions" / c["file"]), ADAPTERS[c["arm"]], fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument(
        "--candidates", nargs="+", default=list(CANDIDATES), metavar="NAME"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="2 CONTROL configs x 45s, guards skipped"
    )
    args = parser.parse_args()

    split_key, budget_key = SPLITS[args.split]
    if args.smoke:
        configs = read_split(
            REPO / manifest()["benchmarks"]["spherical"]["control_split"]
        )[:2]
        seconds = 45.0
        seeds = [int(manifest()["budgets"]["spherical"]["heldout_execution_seeds"][0])]
        out = HERE / "results" / f"heldout_{args.split}_smoke.jsonl"
    else:
        assert_heldout_allowed(f"spherical {args.split}")
        require_lock()
        configs = read_split(REPO / manifest()["benchmarks"]["spherical"][split_key])
        seconds = float(manifest()["budgets"]["spherical"][budget_key])
        seeds = [
            int(s)
            for s in manifest()["budgets"]["spherical"]["heldout_execution_seeds"]
        ]
        out = HERE / "results" / f"heldout_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["candidate"], row["seed"]))

    jobs = [
        (name, seed)
        for name in args.candidates
        for seed in seeds
        if (name, seed) not in done
    ]
    total = len(args.candidates) * len(seeds)
    print(
        f"{len(jobs)}/{total} candidate-seed runs: {len(configs)} configs x "
        f"{seconds:.0f}s, {MAX_WORKERS} workers, seeds {seeds} -> {out.name}",
        flush=True,
    )

    for name, seed in jobs:
        cls, adapter, fields = candidate_class(name)
        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        metrics, per_config = grade_split(
            adapter, cls, configs, seconds, seed, max_workers=MAX_WORKERS
        )
        row = {
            "candidate": name,
            **fields,
            "split": f"{args.split}_smoke" if args.smoke else args.split,
            "seconds": seconds,
            "seed": seed,
            "max_workers": MAX_WORKERS,
            "started_at": started,
            "duration_s": round(time.monotonic() - t0, 1),
            "metrics": metrics,
            "per_config": per_config,
        }
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"{name} seed={seed}: fitness={metrics.get('fitness'):.6f} "
            f"improved={metrics.get('configs_improved')}/{len(configs)} "
            f"({row['duration_s']:.0f}s)",
            flush=True,
        )
    print("held-out pass complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
