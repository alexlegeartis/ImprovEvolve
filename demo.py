"""One small local search using the optimizer printed in Appendix L."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from evolved_programs.appendix_novel_hex_improver import Improver
from study.benchmarks.hex import verify


def main():
    optimizer = Improver(hex_num=11, seed=7)
    best = None
    best_side = float("inf")
    for seed in range(3):
        start = optimizer.generate_config(seed=seed)
        candidate = optimizer.improve(start)
        report = verify(candidate, items=11)
        if report.feasible and report.outer_side < best_side:
            best, best_side = candidate, report.outer_side
            print(f"Start {seed} accepted   L = {best_side:.9f}")
    if best is None:
        raise RuntimeError("No valid packing found among the three starts")
    for step, intensity in enumerate((2.5, 1.0, 0.3, 0.05), 1):
        trial = optimizer.perturb(best, intensity, seed=100 + step)
        candidate = optimizer.improve(trial)
        report = verify(candidate, items=11)
        if report.feasible and report.outer_side < best_side:
            best, best_side = candidate, report.outer_side
        print(f"Hop {step}   intensity {intensity:.2f}   best L = {best_side:.9f}")
    print(f"Verified packing of 11 hexagons. Container side {best_side:.9f}")


if __name__ == "__main__":
    main()
