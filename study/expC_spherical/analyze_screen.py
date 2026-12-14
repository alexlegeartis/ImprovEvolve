"""Control18 screening analysis (runbook §11.5): all 15 champions, one table.

Candidates for held-out were dev-selected and frozen BEFORE any control grading
(improve_r2 / basic_r3 / mixed_r5) — this analysis characterizes transfer, it
does not re-pick. It reports per-champion fitness on Control18, per-arm
mean/std + Kruskal-Wallis across arms, whether each dev-selected candidate is
also its arm's control winner, and per-dimension gains for the dev picks.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
DEV_SELECTED = {"improve": 2, "basic": 3, "mixed": 5}
ARM_ORDER = ("basic", "improve", "mixed")


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    seen = {(r["arm"], r["replica"]) for r in rows}
    if len(seen) != len(rows):
        raise SystemExit("duplicate (arm, replica) rows — inspect the JSONL")
    return sorted(rows, key=lambda r: (r["arm"], r["replica"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=HERE / "results" / "screen_control18.jsonl"
    )
    parser.add_argument(
        "--out", type=Path, default=HERE / "results" / "screen_control18_summary.md"
    )
    args = parser.parse_args()

    rows = load_rows(args.results)
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    emit("# Control18 screening summary (§11.5)")
    emit()
    emit(
        f"{len(rows)}/15 champions graded, split=control18, "
        f"seconds={rows[0]['seconds']:.0f}, seed={rows[0]['seed']}"
    )
    emit()
    emit(
        "| arm | replica | fitness | gain_floored | improved | dead | valid_rate | dev-pick |"
    )
    emit("|---|---|---|---|---|---|---|---|")
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        m = r["metrics"]
        by_arm[r["arm"]].append(r)
        pick = "<-" if DEV_SELECTED.get(r["arm"]) == r["replica"] else ""
        emit(
            f"| {r['arm']} | r{r['replica']} | {m['fitness']:.6f} "
            f"| {m['gain_floored']:.6f} | {m['configs_improved']}/{m['configs_graded']} "
            f"| {m['configs_dead']} | {m['valid_rate']:.4f} | {pick} |"
        )
    emit()

    emit("## Per-arm (fitness on Control18)")
    emit()
    samples = []
    for arm in ARM_ORDER:
        arm_rows = by_arm.get(arm, [])
        if not arm_rows:
            continue
        fit = np.array([r["metrics"]["fitness"] for r in arm_rows])
        samples.append(fit)
        best = max(arm_rows, key=lambda r: r["metrics"]["fitness"])
        dev_pick = DEV_SELECTED[arm]
        agrees = (
            "YES"
            if best["replica"] == dev_pick
            else f"NO (control best = r{best['replica']})"
        )
        emit(
            f"- {arm}: mean {fit.mean():.6f} +- {fit.std(ddof=1):.6f} (n={len(fit)}), "
            f"best r{best['replica']} {best['metrics']['fitness']:.6f}; "
            f"dev pick r{dev_pick} is control winner: {agrees}"
        )
    if len(samples) == 3 and all(len(s) > 1 for s in samples):
        kw = stats.kruskal(*samples)
        emit(f"- Kruskal-Wallis across arms: H={kw.statistic:.4f}, p={kw.pvalue:.4f}")
    emit()

    emit("## Dev-selected candidates, per-dimension gain_floored")
    emit()
    for arm in ARM_ORDER:
        pick = next(
            (r for r in by_arm.get(arm, []) if r["replica"] == DEV_SELECTED[arm]), None
        )
        if pick is None:
            continue
        by_dim: dict[int, list[float]] = defaultdict(list)
        for cfg in pick["per_config"]:
            by_dim[cfg["dimension"]].append(cfg["gain_floored"])
        cells = "  ".join(f"d{d}:{np.mean(g):.2e}" for d, g in sorted(by_dim.items()))
        emit(f"- {arm}_r{DEV_SELECTED[arm]}: {cells}")
    emit()

    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
