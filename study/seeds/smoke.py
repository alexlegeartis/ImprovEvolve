"""Re-run every seed program through its arm's real grader, on a short budget.

Generation already admitted each seed through this same grader, so a green smoke is
expected rather than surprising. It is run anyway because the pool on disk is what the
experiment starts from: a seed edited, half-written or left over from an earlier model
would pass no gate at all, and this is the check that reads the files.

    python -m study.seeds.smoke -b spherical --seconds 20
"""

from __future__ import annotations

import argparse

from study.prompts.render import REPO
from study.seeds.arms import ARMS, METHODS, Arm, load
from study.seeds.generate import key


def smoke(arm: Arm, seconds: float) -> list[dict]:
    rows = []
    for path in arm.seeds():
        metrics = arm.grade(load(path), seconds)
        rows.append({"program": str(path.relative_to(REPO)), **metrics})
        score = f"{metrics['fitness']:.4f}" if metrics["is_valid"] else "INVALID"
        print(
            f"  {path.name:>10}  fitness={score:>8}"
            f"  proposals={metrics.get('proposals', 0):>4}"
            f"  accepted={metrics.get('accepted', 0):>3}"
            f"  valid_rate={metrics.get('valid_rate', 0.0):.2f}"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--benchmark", choices=sorted(ARMS), required=True)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--arm", choices=sorted(METHODS), action="append")
    args = parser.parse_args()

    arms = ARMS[args.benchmark]
    dead = []
    for name in args.arm or sorted(arms):
        print(f"{key(args.benchmark)}_{name} ({args.seconds:.0f}s per seed)")
        dead += [row for row in smoke(arms[name], args.seconds) if not row["is_valid"]]

    if dead:
        print(f"\n{len(dead)} seed(s) produced nothing valid:")
        for row in dead:
            print(f"  {row['program']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
