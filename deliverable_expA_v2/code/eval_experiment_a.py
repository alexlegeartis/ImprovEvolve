"""Experiment A eval: three interface arms x five replicas on the spherical panel.

The arms differ in nothing but the interface the LLM implements -- basic = DirectEvolve,
mixed = UnifiedEvolve, improve = ImprovEvolve -- and every run is graded by the same
`fitness`: mean signed relative improvement over the Cohn warm-start across the 14
development configurations, higher is better (problems/spherical_*/metrics.yaml).

Three things this eval is deliberate about, because the data punishes shortcuts:

  1. PROGRAM INDEX IS `iteration`. It is the engine's canonical per-program counter --
     unique, contiguous 0..N, seeds at 0..4. `created_at` disagrees with it in dozens of
     places (async workers persist out of order) and `atomic_counter` is non-monotone, so
     both are wrong for a trajectory. Order and align on `iteration`.

  2. UNGRADED PROGRAMS ARE DROPPED BY MISSING FITNESS, NOT BY STATE. A run ends with a few
     programs still in flight; some carry `state=running` yet already have a graded
     `metrics.fitness`, and some do not. The honest filter is "has a fitness", full stop.

  3. THE ARMS START LEVEL BY CONSTRUCTION (v2 re-seeding). Every arm is seeded with one
     trivial identity program that returns the Cohn warm-start unchanged, so every seed
     grades to fitness 0.000 exactly (mean_mu_proposed == mean_mu on every config). Raw
     final fitness is therefore the clean end-to-end output of interface + search from an
     identical start, and Delta = final - seed collapses onto the final fitness. Final
     fitness is the answer; Delta is retained only as a check that the seed baseline held
     at 0. (v1 started unequal -- basic ~0.057 vs mixed/improve ~0.15 -- which is the
     confound this re-seeding removes.)

n = 5 per arm. The eval leads with distributions and effect sizes; the rank/omnibus tests
corroborate. The blocked (Friedman / average within-replica rank) view is reported because
it is what "average rank per approach" means, with the caveat that replicas are paired only
by launch window -- the dominant variance (LLM sampling at temp 0.6, unseeded RNG) is
independent across all 15 runs and does not respect that block -- so the unblocked
Kruskal-Wallis is the primary and the two are cross-checked.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
from pathlib import Path
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, kruskal, mannwhitneyu

HERE = Path(__file__).parent
REPO = HERE.parent
OUT = HERE / "results"

ARMS = [("basic", "DirectEvolve"), ("mixed", "UnifiedEvolve"), ("improve", "ImprovEvolve")]
SLUGS = [s for s, _ in ARMS]
DISP = dict(ARMS)
N_REPLICAS = 5
SEED_SOURCE = "initial_program"
BOOTSTRAP = 10_000
RNG = random.Random(20260715)


@dataclass(frozen=True)
class Program:
    iteration: int
    fitness: float
    gain_floored: float
    mean_mu: float
    mean_mu_proposed: float
    is_valid: float
    valid_rate: float
    configs_improved: float
    configs_dead: float
    proposals: float
    accepted: float
    is_seed: bool


@dataclass(frozen=True)
class Run:
    arm: str
    replica: int
    path: str
    programs: tuple[Program, ...]  # graded only, i.e. those with a fitness

    @property
    def champion(self) -> Program:
        return max(self.programs, key=lambda p: p.fitness)

    @property
    def final_fitness(self) -> float:
        return self.champion.fitness

    @property
    def seed_fitness(self) -> float:
        return max(p.fitness for p in self.programs if p.is_seed)

    @property
    def delta(self) -> float:
        return self.final_fitness - self.seed_fitness

    @property
    def invalid_fraction(self) -> float:
        return sum(1 for p in self.programs if p.is_valid < 1) / len(self.programs)

    def best_so_far(self) -> tuple[np.ndarray, np.ndarray]:
        """(iteration, best-fitness-so-far), ordered by the canonical program index."""
        ordered = sorted(self.programs, key=lambda p: p.iteration)
        its = np.array([p.iteration for p in ordered], dtype=float)
        cummax = np.maximum.accumulate([p.fitness for p in ordered])
        return its, cummax


def load_run(arm: str, replica: int, path: str) -> Run:
    programs, skipped = [], 0
    for f in glob.glob(f"{path}/programs/*.json"):
        d = json.load(open(f))
        m = d.get("metrics", {})
        if "fitness" not in m:  # in-flight, never graded
            skipped += 1
            continue
        programs.append(
            Program(
                iteration=int(d["iteration"]),
                fitness=float(m["fitness"]),
                gain_floored=float(m.get("gain_floored", max(m["fitness"], 0.0))),
                mean_mu=float(m.get("mean_mu", float("nan"))),
                mean_mu_proposed=float(m.get("mean_mu_proposed", float("nan"))),
                is_valid=float(m.get("is_valid", 0.0)),
                valid_rate=float(m.get("valid_rate", float("nan"))),
                configs_improved=float(m.get("configs_improved", float("nan"))),
                configs_dead=float(m.get("configs_dead", float("nan"))),
                proposals=float(m.get("proposals", float("nan"))),
                accepted=float(m.get("accepted", float("nan"))),
                is_seed=d.get("metadata", {}).get("source") == SEED_SOURCE,
            )
        )
    seeds = sum(p.is_seed for p in programs)
    assert seeds == 1, f"{arm} r{replica}: expected 1 identity seed, found {seeds}"
    print(f"  r{replica} spherical_{arm:<8} graded={len(programs):<4} skipped_ungraded={skipped}  {Path(path).relative_to(REPO)}")
    return Run(arm, replica, path, tuple(programs))


def discover(arm: str) -> list[Run]:
    # v2 runs land in a dedicated tree with a deterministic replica name (outputs/expA_v2/
    # <arm>_r<N>), so discovery is by explicit path -- no glob over outputs/ that could pick
    # up v1 leftovers, and the replica index comes from the dir name, not sort position.
    runs = []
    for i in range(1, N_REPLICAS + 1):
        path = REPO / f"outputs/expA_v2/{arm}_r{i}/storage/spherical_{arm}"
        assert path.is_dir(), f"{arm} r{i}: missing run dir {path.relative_to(REPO)}"
        runs.append(load_run(arm, i, str(path)))
    return runs


def bootstrap_ci(xs, level: float = 0.95) -> tuple[float, float]:
    n = len(xs)
    boots = [np.mean([xs[RNG.randrange(n)] for _ in range(n)]) for _ in range(BOOTSTRAP)]
    lo = (1 - level) / 2 * 100
    return float(np.percentile(boots, lo)), float(np.percentile(boots, 100 - lo))


def cliffs_delta(a, b) -> float:
    gt = sum(x > y for x in a for y in b)
    lt = sum(x < y for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def cliff_label(d: float) -> str:
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def holm(pairs: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pairs.items(), key=lambda kv: kv[1])
    m, running, adj = len(ordered), 0.0, {}
    for i, (k, p) in enumerate(ordered):
        running = max(running, min((m - i) * p, 1.0))
        adj[k] = running
    return adj


def average_within_block_rank(runs: dict[str, list[Run]], attr: str) -> dict[str, float]:
    """Rank the 3 arms within each replica (1 = best = highest value), then average."""
    ranks = {s: [] for s in SLUGS}
    for rep in range(N_REPLICAS):
        vals = {s: getattr(runs[s][rep], attr) for s in SLUGS}
        order = sorted(SLUGS, key=lambda s: vals[s], reverse=True)
        for pos, s in enumerate(order, start=1):
            ranks[s].append(pos)
    return {s: float(np.mean(ranks[s])) for s in SLUGS}


def report(name: str, per_arm: dict[str, list[float]], runs: dict[str, list[Run]], attr: str) -> None:
    print(f"\n### {name}")
    for s in SLUGS:
        xs = per_arm[s]
        lo, hi = bootstrap_ci(xs)
        print(f"  {DISP[s]:<12} mean {np.mean(xs):+.4f}  95%CI [{lo:+.4f},{hi:+.4f}]  "
              f"median {np.median(xs):+.4f}  min {min(xs):+.4f}  max {max(xs):+.4f}")

    avg_rank = average_within_block_rank(runs, attr)
    print("  average within-replica rank (1=best):  " + "   ".join(f"{DISP[s]} {avg_rank[s]:.2f}" for s in SLUGS))

    h, p_kw = kruskal(*(per_arm[s] for s in SLUGS))
    fr, p_fr = friedmanchisquare(*([getattr(runs[s][r], attr) for r in range(N_REPLICAS)] for s in SLUGS))
    print(f"  Kruskal-Wallis (unblocked, primary) H={h:.3f} p={p_kw:.4f}   |   "
          f"Friedman (blocked-by-replica) chi2={fr:.3f} p={p_fr:.4f}")

    raw = {}
    for i in range(len(SLUGS)):
        for j in range(i + 1, len(SLUGS)):
            si, sj = SLUGS[i], SLUGS[j]
            _, pu = mannwhitneyu(per_arm[si], per_arm[sj], alternative="two-sided")
            raw[f"{DISP[si]} vs {DISP[sj]}"] = pu
    adj = holm(raw)
    for i in range(len(SLUGS)):
        for j in range(i + 1, len(SLUGS)):
            si, sj = SLUGS[i], SLUGS[j]
            key = f"{DISP[si]} vs {DISP[sj]}"
            d = cliffs_delta(per_arm[si], per_arm[sj])
            print(f"    {key:<28} Mann-Whitney p={raw[key]:.4f} (Holm {adj[key]:.4f})  Cliff d={d:+.2f} ({cliff_label(d)})")


def figure(runs: dict[str, list[Run]]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    color = {"basic": "#4477AA", "mixed": "#CCBB44", "improve": "#EE6677"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    for panel, (attr, ttl, show_seed) in enumerate(
        [("final_fitness", "Final fitness (end-to-end)", True),
         ("delta", "Δ fitness over best seed (search adds)", False)]
    ):
        for x, s in enumerate(SLUGS):
            xs = [getattr(r, attr) for r in runs[s]]
            ax[panel].scatter([x] * len(xs), xs, color=color[s], s=55, zorder=3, alpha=0.85)
            lo, hi = bootstrap_ci(xs)
            mean = np.mean(xs)
            ax[panel].errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt="D", color="black", capsize=6, zorder=4, ms=7)
            if show_seed:
                seeds = [r.seed_fitness for r in runs[s]]
                ax[panel].scatter([x] * len(seeds), seeds, marker="_", color=color[s], s=220, zorder=2, alpha=0.6)
        ax[panel].set_xticks(range(len(SLUGS)))
        ax[panel].set_xticklabels([DISP[s] for s in SLUGS], rotation=12)
        ax[panel].set_title(f"{ttl}\n(n=5, ◆ mean ± 95% CI" + (", – = best seed)" if show_seed else ")"))
        ax[panel].grid(axis="y", alpha=0.3)

    for s in SLUGS:
        curves = [r.best_so_far() for r in runs[s]]
        top = int(min(c[0].max() for c in curves))
        grid = np.arange(0, top + 1)
        stack = np.vstack([np.interp(grid, its, ys) for its, ys in curves])
        mean = stack.mean(0)
        se = stack.std(0, ddof=1) / np.sqrt(stack.shape[0])
        ax[2].plot(grid, mean, color=color[s], label=DISP[s], lw=2)
        ax[2].fill_between(grid, mean - 1.96 * se, mean + 1.96 * se, color=color[s], alpha=0.2)
    ax[2].set_title("Best-so-far fitness vs program index\n(iteration; mean ± 95% CI over 5 replicas)")
    ax[2].set_xlabel("iteration (canonical program index)")
    ax[2].set_ylabel("fitness")
    ax[2].legend()
    ax[2].grid(alpha=0.3)

    fig.suptitle("Experiment A — interface arms on the spherical panel (identical grader, 500-mutant budget)", fontsize=13)
    fig.tight_layout()
    p = OUT / "experiment_a.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main() -> int:
    print("=== discovering runs (5 replicas per arm) ===")
    runs = {s: discover(s) for s in SLUGS}

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SLUGS:
        for r in runs[s]:
            c = r.champion
            rows.append(dict(
                arm=s, interface=DISP[s], replica=r.replica,
                final_fitness=round(r.final_fitness, 6), seed_fitness=round(r.seed_fitness, 6),
                delta=round(r.delta, 6), gain_floored=round(c.gain_floored, 6),
                champion_mean_mu=round(c.mean_mu, 6), champion_mean_mu_proposed=round(c.mean_mu_proposed, 6),
                champion_configs_improved=None if np.isnan(c.configs_improved) else int(c.configs_improved),
                champion_configs_dead=None if np.isnan(c.configs_dead) else int(c.configs_dead),
                champion_proposals=None if np.isnan(c.proposals) else int(c.proposals),
                champion_accepted=None if np.isnan(c.accepted) else int(c.accepted),
                invalid_fraction=round(r.invalid_fraction, 4),
                mean_valid_rate=round(float(np.mean([p.valid_rate for p in r.programs])), 4),
                n_graded=len(r.programs),
            ))
    (OUT / "per_run.json").write_text(json.dumps(rows, indent=2))

    print("\n=== the 15 runs (raw) ===")
    print(f"{'arm':<9}{'rep':<4}{'final':>9}{'seed':>9}{'delta':>9}{'ch_mu':>9}{'inval%':>8}")
    for x in rows:
        print(f"{x['arm']:<9}{x['replica']:<4}{x['final_fitness']:>9.4f}{x['seed_fitness']:>9.4f}"
              f"{x['delta']:>9.4f}{x['champion_mean_mu']:>9.4f}{x['invalid_fraction'] * 100:>7.1f}%")

    report("FINAL FITNESS  (end-to-end interface output; primary claim metric)",
           {s: [r.final_fitness for r in runs[s]] for s in SLUGS}, runs, "final_fitness")
    report("Δ OVER BEST SEED  (what the search added; controls the seed-start gap, issue #4)",
           {s: [r.delta for r in runs[s]] for s in SLUGS}, runs, "delta")

    p = figure(runs)
    print(f"\nfigure  -> {p}")
    print(f"per-run -> {OUT / 'per_run.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
