# Reproducing ImprovEvolve

The offline commands use data already in the repository. They run independently of GigaEvo and the hosted model. Run them from the repository root. You can unzip a tagged release or use a clean checkout.

## Set up the CPU checks

We tested the following combination on x86-64 Windows and Ubuntu 20.04 under WSL with CPython 3.12.13. You need Python 3.12 and the packages below. The full certificate check also needs GNU C++ with C++17 support. The exact proof ran with MinGW-w64 GCC 15.2 on Windows and GCC 10.3 in WSL.

Use separate environments for Windows and Linux. If you have [uv](https://docs.astral.sh/uv/), the following PowerShell commands work without activating an environment or changing the execution policy.

```powershell
uv venv --python 3.12 .venv/win
$py = ".\.venv\win\Scripts\python.exe"
uv pip install --python $py -r requirements-demo.txt -r requirements-plot.txt
uv pip check --python $py
& $py verify.py --full
& $py demo.py
& $py plot_figure3.py
```

On Linux or WSL, run these commands inside the Linux shell.

```bash
uv venv --python 3.12 .venv/ubuntu
py=.venv/ubuntu/bin/python
uv pip install --python "$py" -r requirements-demo.txt -r requirements-plot.txt
uv pip check --python "$py"
"$py" verify.py --full
"$py" demo.py
"$py" plot_figure3.py
```

With a fresh, activated Python 3.12 environment and pip, run `python -m pip install -r requirements-demo.txt -r requirements-plot.txt`. For verification alone, install [requirements-verify.txt](requirements-verify.txt). You can disconnect from the network after installation.

The verifier looks for `g++` on PATH and tries versioned names such as `g++-10`. You can also run `python verify.py --full --compiler g++-10` or pass an absolute path to the executable. If you have no compiler, `python verify.py` still checks the other results and all 1,600,000 input weights.

## Map from the paper to the files

Table 5 compares search strategies. In the last row, ImprovEvolve and Generic-BH had the same time limit for each number of hexagons. DirectEvolve used its own stopping rule. Table 3 reports constructions from longer searches.

| Paper | Source | Calculation |
| --- | --- | --- |
| Table 3, packing | [Packing coordinates](hexagon_data/) | Construct all vertices. Check separation for every pair and measure the smallest enclosing side for the saved orientation. |
| Table 3, spherical codes | [Certificates](certificates/) | Check rational point coordinates or a rank-23 Gram matrix in exact arithmetic. These results disprove three proposed optima. |
| Appendix E.1 | [Original function](study/expD_aci/artifacts/adapted_record.json) and [integer weights](certificates/autocorrelation/) | Normalize the heights by their maximum, scale by 2²⁵, round to integers and verify the continuous ratio. |
| Table 5, HEX 23 | [15 final scores](study/expA_hex23/results/final_fitness.jsonl) | Negate the fitness to get side length. Kruskal–Wallis p = 0.81058. |
| Table 5, spherical codes | [15 runs with the identity seed](deliverable_expA_v2/results/per_run.json) | Use final fitness on the 14 codes used for evolution. Apply exact two-sided Mann–Whitney tests and Holm correction across three pairs. Recompute rejection rates separately. |
| Table 5, autocorrelation and Figure 3b | [72 held-out scores](study/expA_aci/results/budget_curve.jsonl) | For each program average the maximum over every K-subset of eight seeds, then average the three programs per method. K = 8 gives the table row. The older first-K plotting routine in the study directory uses a different estimator. |
| Table 5, HEX range | [Clean sweep](study/expG_hexrange/results/sweep_clean.jsonl.gz) | For each method take the best valid L at each of 11, 16, 25, 26, 27 and 28, then average L/√n. |
| Figure 3a | [36 validation scores](study/expG_hexrange/results/val_budget.jsonl) | Negate the stored fitness to recover mean L/√n over n = 11, 12, 15, 17 and 23. Average over programs with five valid packings. Omit the point if none qualify. |

`basic` means DirectEvolve, `mixed` means UnifiedEvolve, `improve` means ImprovEvolve and `bh` means Generic-BH. The reference JSON gives the expected values at full precision. The plot uses those calculations directly from the ledgers. In Figure 3a the horizontal axis shows time per packing on a logarithmic scale. Filled symbols mark complete results and open symbols mark incomplete results. The cross at 10 seconds means DirectEvolve never started.

## Commands and expected results

- `python verify.py --integrity-only` checks the release manifest, both Experiment A manifests and each set of nine protocol inputs.
- `python verify.py` additionally checks the comparison against the reference JSON, seven geometries, three spherical certificates and the byte-level correspondence of all integer weights to the saved source.
- `python verify.py --full` also compiles a C++17 verifier in a temporary directory, runs integer tests and proves the autocorrelation lower bound. Expect the enclosure [0.96258395218159, 0.96258395218160).
- `python check_results.py` prints the computed data. Pass the original code-and-data ZIP as an optional argument to compare its ledgers.
- `python plot_figure3.py` requires [requirements-plot.txt](requirements-plot.txt). It writes two files under `figure3/`. Repeated calls replace these generated files.
- `python demo.py` uses the CPU and [requirements-demo.txt](requirements-demo.txt). JAX compiles the numerical kernels at first use. Check that it reports a verified packing of 11 hexagons. Example final side lengths were 3.977364286 on Windows and 3.977386201 in WSL. Floating-point trajectories can vary across platforms. The fixed-coordinate checks are separate from this stochastic search.

Use a little-endian machine and a compiler with the GNU C++ runtime for the full check. The original host environment in the [protocol bundle](study/protocol/) documents package versions and includes local paths. The lightweight requirement files are the installation targets for these checks.

## Search code and limits

The [controller](study/common/controller.py), [adapters](study/common/adapters.py), [graders](study/benchmarks/), [problems](problems/README.md) and [task descriptions](study/prompts/) describe how the LLM-generated programs were run. [Evolved programs](evolved_programs/) reproduces the listings. The [GigaEvo guide](docs/GIGAEVO_README.md) covers the underlying engine.

Fresh evolution requires a separate environment with the framework dependencies, a configured model provider and substantial CPU time. The historical Linux launch scripts record the budgets, model and settings. They can start paid model calls, create many workers and overwrite run files. Use an isolated copy for new runs. The historical setup allowed candidate programs to inherit network access and environment variables. Keep credentials outside candidate workers and isolate untrusted generated code before running new searches. The offline checks do not start evolution.

- The original raw MAP-Elites storage is absent. The Experiment A v2 analysis that reads it is archived for provenance. Use the root scripts to compute the reported statistics from the per-run records.
- The [June 2026 spherical snapshot](study/protocol/catalogue/cohn_snapshot.json) contains values and hashes. The corresponding third-party coordinate files are absent. A fresh download can change the benchmark. The mathematical certificates and statistical checks are self-contained.
- The full design in `study/expD_aci/results/` was tested at smoke scale. The separate saved 1.6-million-interval construction supports the bound. The smoke tests give no estimate of the expert edit's causal effect.
- `_singlechain_wrong_protocol/`, the pooled seed candidates, and `v1_per_run.json` are earlier protocols. The root scripts omit those data.
- The original development tests cover retired seed selection, missing coordinates and POSIX process controls. The portable release checks above are the supported offline test suite.

## Provenance

The original code-and-data ZIP has SHA-256 `a2770e2045a6ed269c202866c768a774e18060a295044502025828d665d0db20`. The current distribution adds the exact autocorrelation proof, original input function, release scripts and protocol originals. It removes run logs and the lab notification helper, adapts host paths in the study launchers, and separates verification of packing geometry from historical ranking.

The [Experiment A v2 report](deliverable_expA_v2/05_results.md) is available with its five plots and as a [PDF](deliverable_expA_v2/report/experiment_a_report.pdf). The [original file list and README](provenance/2026-07-16/) document the July archive.

See [AlphaEvolve data](NOTICE.md#alphaevolve-data) for the source of the starting function and [protocol notes](study/protocol/README.md) for the July smoke check. The root manifest lists the distributed files except itself. The Git attributes preserve file bytes across platforms. Run checksum verification on a clean copy before modifying any data or scripts.

## Maintaining a Git release

Stage intentional changes and review the tracked file list first. Run `python tools/manifest.py` to hash the working copies of tracked files, then review and stage `MANIFEST.sha256`. Keep the protocol locks and the original Experiment A checksums in `provenance/` intact. The [CI workflow](.github/workflows/verify.yml) runs `python tools/manifest.py --check` before verifying the results on Windows and Linux. The checksum and result checks in `verify.py` also work in a ZIP without Git.
