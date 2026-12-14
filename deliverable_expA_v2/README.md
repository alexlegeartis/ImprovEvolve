# Experiment A v2 on spherical codes

We compared ImprovEvolve, UnifiedEvolve and DirectEvolve on 14 spherical codes. Each method started from a program that returned the initial code unchanged. We ran evolution five times per method.

Read the [statistical results with all five plots](05_results.md) or the [full report (PDF)](report/experiment_a_report.pdf). The [task descriptions](report/task_descriptions/) and [initial programs](seeds/) describe the three methods.

## Reproduce the comparison

From the repository root, follow the [setup instructions](../REPRODUCE.md#set-up-the-cpu-checks), then run the commands below.

```bash
python check_results.py
python verify.py
```

These commands use the [15 run records](results/per_run.json) to recompute and check the spherical-code comparison in Table 5. The [full statistics](results/stats_full.json) also include the secondary analyses and trajectories. The [historical scripts](code/) require the original MAP-Elites storage, which is absent from this distribution.

## Original files

The [July 16 archive](../provenance/2026-07-16/) preserves the original README and checksums. We moved the Markdown report up one directory so its relative image paths resolve. The report, plots, data and programs retain their original bytes. `python verify.py --integrity-only` checks both versions of the file list.
