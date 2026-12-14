"""Recompute the numerical data for Table 5 and Figure 3 from the AAAI ledgers.

Usage: python check_results.py [aaai27_code_and_data.zip OR code_and_data DIRECTORY]
Only reads the supplied data. Stdout is JSON. Requires Python 3.9+ and SciPy.
"""
import argparse
from collections import defaultdict
import gzip
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

from scipy.stats import kruskal, mannwhitneyu

ARMS = ("improve", "mixed", "basic")
HEX = "study/expG_hexrange/results/"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def summary(values):
    return {arm: {"mean": mean(v), "sample_sd": stdev(v)} for arm, v in values.items()}


def groups(rows, key, key_id, scale=1):
    values = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        check(len(subset) == len({r[key_id] for r in subset}) == 5, f"Bad replica IDs for {arm}")
        values[arm] = [scale * r[key] for r in subset]
    check(len(rows) == 15, f"Expected 15 runs for {key}")
    pairs = []
    for x, y in combinations(ARMS, 2):
        test = mannwhitneyu(values[x], values[y], alternative="two-sided", method="exact")
        pairs.append((float(test.pvalue), f"{x} vs {y}"))
    holm = {}
    p_max = 0.0
    for i, (p, name) in enumerate(sorted(pairs)):
        p_max = min(1.0, max(p_max, (len(pairs)-i)*p))
        holm[name] = p_max
    return dict(results=summary(values), kw_p=float(kruskal(*values.values()).pvalue), holm_p=holm)


def autocorrelation(rows):
    check(len(rows) == 72 and all(r["is_valid"] and r["per_seed_t"] == 3600 for r in rows),
          "Expected 72 valid one-hour gradings")
    curves, best = {}, {}
    for arm in ARMS:
        runs = defaultdict(dict)
        for r in rows:
            if r["arm"] == arm:
                runs[r["run"]][r["exec_seed"]] = r["C"]
        check(len(runs) == 3 and all(len(v) == 8 for v in runs.values()), "Bad ACI run or seed count")
        check(len({frozenset(v) for v in runs.values()}) == 1, "Expected the same seeds for each program")
        # Average over all K-subsets of the eight gradings for each program.
        curves[arm] = [mean(mean(max(s) for s in combinations(v.values(), k))
                            for v in runs.values()) for k in range(1, 9)]
        best[arm] = [max(v.values()) for v in runs.values()]
    p = mannwhitneyu(best["improve"], best["basic"], alternative="greater", method="exact").pvalue
    return dict(results=summary(best), one_sided_vs_basic=float(p)), curves


def hex_budget(rows):
    series = {}
    for arm in ("improve", "basic"):
        series[arm] = {}
        for seconds in (10, 20, 30, 60, 120, 300):
            subset = [r for r in rows if r["arm"] == arm and r["budget_s"] == seconds]
            check(len(subset) == len({r["run"] for r in subset}) == 3, "Bad budget group")
            full = [-r["fitness"] for r in subset if r["n_valid"] == 5]
            series[arm][seconds] = dict(valid_programs=len(full), fraction_valid=len(full)/3,
                                        mean_normalized_length=mean(full) if full else None)
    return series


def hex_range(rows):
    sizes = (11, 16, 25, 26, 27, 28)
    minima = defaultdict(lambda: float("inf"))
    for row in rows:
        if row["valid"]:
            key = row["arm"], row["n"]
            minima[key] = min(minima[key], row["L"])
    results = {arm: mean(minima[arm, n] / sqrt(n) for n in sizes)
               for arm in ("improve", "basic", "bh")}
    results["improve_minus_basic"] = results["improve"] - results["basic"]
    return results


def compute(read):
    def records(path):
        data = read(path)
        if path.endswith(".gz"):
            data = gzip.decompress(data)
        return (json.loads(line) for line in data.splitlines() if line.strip())

    sphere = json.loads(read("deliverable_expA_v2/results/per_run.json"))
    spherical = groups(sphere, "final_fitness", "replica")
    invalid = groups(sphere, "invalid_fraction", "replica")
    hex23 = groups(list(records("study/expA_hex23/results/final_fitness.jsonl")),
                   "fitness", "seed", scale=-1)
    aci, fig3b = autocorrelation(list(records("study/expA_aci/results/budget_curve.jsonl")))
    fig3a = hex_budget(list(records(HEX + "val_budget.jsonl")))
    ranges = hex_range(records(HEX + "sweep_clean.jsonl.gz"))
    check(round(spherical["holm_p"]["improve vs mixed"], 3) == 0.048, "Spherical contrast")
    check(round(hex23["kw_p"], 2) == 0.81, "HEX 23")
    check(round(invalid["kw_p"], 4) == 0.0025, "Invalid fraction")
    check([round(aci["results"][a]["mean"], 4) for a in ARMS] == [0.9103, 0.9072, 0.9017],
          "ACI best of eight")
    check(aci["one_sided_vs_basic"] == 0.5, "ACI one-sided contrast")
    check([round(ranges[a], 4) for a in ("improve", "basic", "bh")] == [1.1295, 1.1294, 1.1307],
          "HEX range")
    check([v["valid_programs"] for v in fig3a["basic"].values()] == [0, 0, 3, 3, 3, 3],
          "DirectEvolve coverage")
    check(all(v["valid_programs"] == 3 for v in fig3a["improve"].values()), "ImprovEvolve coverage")
    return {"arm_labels": dict(improve="ImprovEvolve", mixed="UnifiedEvolve",
                               basic="DirectEvolve", bh="Generic-BH"),
            "table_5": dict(hex23=hex23, spherical=spherical, aci_best_of_8=aci, hex_range=ranges),
            "invalid_fraction": invalid, "figure_3a": fig3a, "figure_3b_K_1_to_8": fig3b}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    source = parser.parse_args().data
    if source.is_dir():
        results = compute(lambda p: (source / p).read_bytes())
    else:
        with ZipFile(source) as archive:
            prefix = "code_and_data/" if "code_and_data/README.md" in archive.namelist() else ""
            results = compute(lambda p: archive.read(prefix + p))
    print(json.dumps(results, indent=2, allow_nan=False))
