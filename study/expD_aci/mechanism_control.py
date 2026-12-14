"""Exp D driver — ACI mechanism control (runbook §12).

One (condition, seed) run per invocation: 15 polish units from the AlphaEvolve
start under the frozen +E program; conditions differ ONLY in what happens
between units.

  polish_only        nothing between units (deterministic chain; 1 run)
  generic_perturb    additive Gaussian at eps=1e-3 from the best-so-far,
                     greedy accept-if-better
  evolved_perturb    evolved perturb() at eps=1e-3 from the best-so-far,
                     greedy accept-if-better
  full_adapted_loop  evolved perturb() cycling the eps ladder
                     [100, 10, 1, 0.1, 0.01, 0.001], greedy chain acceptance
                     (the verbatim record protocol)
  verbatim_automatic the SAME loop protocol but with the unedited automatic
                     champion program (1e-10 clip, base 32768 schedule) —
                     zero human edits; tests whether +E can be dropped
                     entirely (user request 2026-07-18)

Every unit's output goes through the independent numpy verifier; the JAX
objective never decides acceptance. Per-unit RNG is reseeded deterministically
(fold_in(seed, unit)) so interrupted runs resume with identical streams.
Idempotent: completed units for a (condition, seed) are skipped via the output
JSONL + a state npz. Thread caps set here; core pinning happens in the blast
script so test76's 18 held-out workers are never starved.

Usage:
  python -m study.expD_aci.mechanism_control --condition polish_only
  python -m study.expD_aci.mechanism_control --condition full_adapted_loop --seed 811
  --smoke: 2 units on a <=200k schedule, lock check skipped, separate outputs.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import jax
import numpy as np

from study.expD_aci import verifier
from study.expD_aci.adapted_program import AdaptedImprover, generic_perturb

HERE = Path(__file__).parent
START_FILE = HERE / "artifacts" / "alphaevolve_start.json"

CONDITIONS = (
    "polish_only",
    "generic_perturb",
    "evolved_perturb",
    "full_adapted_loop",
    "verbatim_automatic",
)
UNITS = 15
FIXED_INTENSITY = 0.001
LADDER = (100.0, 10.0, 1.0, 0.1, 0.01, 0.001)
SMOKE_UNITS = 2
SMOKE_SCHEDULE = (
    {"res": 100000, "iters": 1000, "beta": 20000},
    {"res": 200000, "iters": 1000, "beta": 20000},
)


def load_start(path: Path = START_FILE) -> np.ndarray:
    return np.asarray(json.load(open(path, encoding="utf-8"))["f"], dtype=np.float64)


def run(
    condition: str,
    seed: int,
    units: int,
    out_path: Path,
    state_dir: Path,
    verified_dir: Path,
    schedule: tuple[dict, ...] | None = None,
    iters_per_stage: int | None = None,
    wall_cap_s: float | None = None,
    smoke: bool = False,
    start_f: np.ndarray | None = None,
) -> dict:
    from study.expD_aci.adapted_program import BaseImprover, adapted_schedule

    start = load_start() if start_f is None else np.asarray(start_f, dtype=np.float64)
    cls = BaseImprover if condition == "verbatim_automatic" else AdaptedImprover
    improver = cls(seed=seed, schedule=schedule)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    done_units = 0
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["condition"] == condition and row["seed"] == seed:
                done_units = max(done_units, row["unit"])

    state_file = state_dir / f"{condition}_{seed}.npz"
    if done_units and state_file.exists():
        st = np.load(state_file)
        current, best = st["current"], st["best"]
        c_current, c_best = float(st["c_current"]), float(st["c_best"])
        c_start = float(st["c_start"])
    else:
        done_units = 0
        current = best = start
        c_start = verifier.verify(start)["c"]
        c_current = c_best = c_start

    def emit(row: dict) -> None:
        with out_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    base = {
        "condition": condition,
        "seed": seed,
        "units_total": units,
        "iters_per_stage": iters_per_stage,
        "smoke": smoke,
    }
    if done_units == 0:
        emit(
            {
                **base,
                "unit": 0,
                "c": c_start,
                "c_best": c_start,
                "resolution": len(start),
                "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    print(
        f"{condition} seed={seed}: resuming at unit {done_units + 1}/{units}, "
        f"c_start={c_start:.10f} c_best={c_best:.10f}",
        flush=True,
    )

    t_run0 = time.monotonic()
    for unit in range(done_units + 1, units + 1):
        if wall_cap_s is not None and time.monotonic() - t_run0 > wall_cap_s:
            print(
                f"wall cap {wall_cap_s}s hit before unit {unit}; stopping", flush=True
            )
            break

        intensity = None
        if condition == "polish_only":
            candidate = current
        elif condition == "generic_perturb":
            intensity = FIXED_INTENSITY
            candidate = generic_perturb(
                best, intensity, np.random.default_rng((seed, unit))
            )
        elif condition == "evolved_perturb":
            intensity = FIXED_INTENSITY
            improver.key = jax.random.fold_in(jax.random.PRNGKey(seed), unit)
            candidate = improver.perturb(best, intensity)
        elif condition in ("full_adapted_loop", "verbatim_automatic"):
            intensity = LADDER[(unit - 1) % len(LADDER)]
            improver.key = jax.random.fold_in(jax.random.PRNGKey(seed), unit)
            candidate = improver.perturb(current, intensity)
        else:
            raise ValueError(f"unknown condition {condition!r}")

        if (
            iters_per_stage is not None
            and schedule is None
            and condition != "verbatim_automatic"
        ):
            improver.schedule = adapted_schedule(len(candidate), iters_per_stage)

        started = datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.monotonic()
        improved = improver.improve(candidate)
        unit_wall = time.monotonic() - t0
        report = verifier.verify(improved)
        c_new = report["c"]

        if condition == "polish_only":
            accepted = True
            current, c_current = improved, c_new
        elif condition in ("full_adapted_loop", "verbatim_automatic"):
            accepted = c_new >= c_current
            if accepted:
                current, c_current = improved, c_new
        else:
            accepted = c_new >= c_best
        if c_new >= c_best:
            best, c_best = improved, c_new

        emit(
            {
                **base,
                "unit": unit,
                "intensity": intensity,
                "accepted": accepted,
                "c": c_new,
                "c_best": c_best,
                "resolution": report["resolution"],
                "l1": report["l1"],
                "l2_sq": report["l2_sq"],
                "linf": report["linf"],
                "padding_sensitivity_abs": report["padding_sensitivity_abs"],
                "lbfgs_iters": improver.last_stage_iters,
                "unit_wall_s": round(unit_wall, 1),
                "f_sha256": report["sha256"],
                "started_at": started,
            }
        )
        tmp = state_file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            current=current,
            best=best,
            c_current=c_current,
            c_best=c_best,
            c_start=c_start,
        )
        os.replace(tmp, state_file)
        print(
            f"{condition} seed={seed} unit {unit}/{units}: c={c_new:.10f} "
            f"best={c_best:.10f} accepted={accepted} iters={improver.last_stage_iters} "
            f"({unit_wall:.0f}s)",
            flush=True,
        )

    verified_path = verifier.write_verified(
        best,
        verified_dir,
        extra={
            "experiment": "expD_aci_mechanism_control",
            "condition": condition,
            "seed": seed,
            "units_total": units,
            "c_start": c_start,
            "smoke": smoke,
        },
    )
    print(
        f"{condition} seed={seed} DONE: c_best={c_best:.10f} "
        f"(start {c_start:.10f}) verified -> {verified_path.name}",
        flush=True,
    )
    return {"condition": condition, "seed": seed, "c_start": c_start, "c_best": c_best}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=811)
    parser.add_argument("--units", type=int, default=None)
    parser.add_argument("--iters-per-stage", type=int, default=None)
    parser.add_argument("--wall-cap-seconds", type=float, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        units = args.units or SMOKE_UNITS
        schedule = SMOKE_SCHEDULE
        out_path = HERE / "results" / "mechanism_control_smoke.jsonl"
        verified_dir = HERE / "results" / "verified_smoke" / "aci"
    else:
        from study.common.heldout_guard import require_lock

        require_lock()
        units = args.units or UNITS
        schedule = None
        out_path = HERE / "results" / "mechanism_control.jsonl"
        verified_dir = HERE / "results" / "verified" / "aci"

    run(
        condition=args.condition,
        seed=args.seed,
        units=units,
        out_path=out_path,
        state_dir=out_path.parent / "state" / ("smoke" if args.smoke else "prod"),
        verified_dir=verified_dir,
        schedule=schedule,
        iters_per_stage=args.iters_per_stage,
        wall_cap_s=args.wall_cap_seconds,
        smoke=args.smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
