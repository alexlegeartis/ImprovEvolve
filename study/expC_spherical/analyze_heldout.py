"""Preregistered §11.4 analysis: written and frozen BEFORE any held-out row exists.

Reads results/heldout_<split>.jsonl and writes results/heldout_<split>_report.md.
Everything the runbook's report owes, per candidate: signed absolute and relative
gain, success rate, mean/median over all configs, conditional mean among successes,
results by dimension and by N, and every failure. Plus the manifest's held-out
reuse gate — positive pooled mean AND positive pooled median of the signed
relative gain — evaluated for each candidate.

Seeds are reported separately AND pooled: the three frozen execution seeds are
replicates, and the variance-floor rule wants both views.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

HERE = Path(__file__).parent


def fmt(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def analyze(rows: list[dict]) -> str:
    lines: list[str] = []
    by_candidate: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_candidate[row["candidate"]].append(row)

    for name, runs in by_candidate.items():
        runs.sort(key=lambda r: r["seed"])
        lines.append(f"\n## {name}\n")

        lines.append("| seed | fitness (signed) | gain_floored | improved | duration |")
        lines.append("|---|---|---|---|---|")
        for r in runs:
            m = r["metrics"]
            n_configs = len(r["per_config"])
            lines.append(
                f"| {r['seed']} | {fmt(m.get('fitness'))} | "
                f"{fmt(m.get('gain_floored'))} | "
                f"{m.get('configs_improved')}/{n_configs} | {r['duration_s']:.0f}s |"
            )
        fits = [r["metrics"]["fitness"] for r in runs]
        if len(fits) > 1:
            lines.append(
                f"\nacross seeds: fitness mean {statistics.mean(fits):.4f}, "
                f"std {statistics.stdev(fits):.4f}, "
                f"range [{min(fits):.4f}, {max(fits):.4f}]"
            )

        pooled = [(r["seed"], c) for r in runs for c in r["per_config"]]
        gains = [c["gain"] for _, c in pooled]
        abs_gains = [c["mu_cohn"] - c["mu_best"] for _, c in pooled]
        successes = [c for _, c in pooled if c["gain_floored"] > 0.0]
        never_feasible = [(s, c) for s, c in pooled if c["valid_rate"] == 0.0]

        mean_gain = statistics.mean(gains)
        median_gain = statistics.median(gains)
        lines.append(
            f"\npooled over {len(pooled)} config-seed evaluations:\n"
            f"- signed relative gain: mean {mean_gain:.6f}, median {median_gain:.6f}\n"
            f"- signed absolute gain (mu_cohn - mu_incumbent): "
            f"mean {statistics.mean(abs_gains):.6f}, "
            f"median {statistics.median(abs_gains):.6f}\n"
            f"- success rate (improved on Cohn): {len(successes)}/{len(pooled)} "
            f"= {len(successes) / len(pooled):.3f}\n"
            f"- conditional mean relative gain among successes: "
            + (
                fmt(
                    statistics.mean([c["gain_floored"] for c in successes])
                    if successes
                    else None,
                    6,
                )
            )
            + f"\n- configs never feasible: {len(never_feasible)}"
        )

        gate = mean_gain > 0.0 and median_gain > 0.0
        lines.append(
            f"\n**held-out reuse gate** (positive pooled mean AND median): "
            f"{'PASS' if gate else 'FAIL'} "
            f"(mean {mean_gain:.6f}, median {median_gain:.6f})"
        )

        for axis, key in (("dimension", "dimension"), ("N", "count")):
            groups: dict[int, list[dict]] = defaultdict(list)
            for _, c in pooled:
                groups[c[key]].append(c)
            lines.append(f"\nby {axis}:\n")
            lines.append(f"| {axis} | mean signed gain | improved | evals |")
            lines.append("|---|---|---|---|")
            for value in sorted(groups):
                cs = groups[value]
                improved = sum(1 for c in cs if c["gain_floored"] > 0.0)
                lines.append(
                    f"| {value} | {statistics.mean([c['gain'] for c in cs]):.6f} | "
                    f"{improved}/{len(cs)} | {len(cs)} |"
                )

        failures = [(s, c) for s, c in pooled if c["gain_floored"] <= 0.0]
        lines.append(f"\nfailures (no improvement on Cohn): {len(failures)}\n")
        if failures:
            lines.append("| dim | N | seed | mu_cohn | best validated | valid_rate |")
            lines.append("|---|---|---|---|---|---|")
            for s, c in sorted(
                failures, key=lambda x: (x[1]["dimension"], x[1]["count"], x[0])
            ):
                lines.append(
                    f"| {c['dimension']} | {c['count']} | {s} | "
                    f"{c['mu_cohn']:.6f} | {fmt(c.get('mu_proposed'), 6)} | "
                    f"{c['valid_rate']:.2f} |"
                )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["test76", "full9"], required=True)
    args = parser.parse_args()

    source = HERE / "results" / f"heldout_{args.split}.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    report = (
        f"# Held-out {args.split} report (preregistered analysis)\n\n"
        f"source: {source.name}, {len(rows)} candidate-seed runs\n"
        + analyze(rows)
        + "\n"
    )
    out = HERE / "results" / f"heldout_{args.split}_report.md"
    out.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    print(f"\nwritten -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
