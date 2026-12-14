# ImprovEvolve

**Basin-Hopping Meets LLM-Guided Evolutionary Search**

Alexey Kravatskiy · Valentin Khrulkov · Ivan Oseledets  
[Preprint](https://arxiv.org/abs/2602.10233) · [Reproduction guide](REPRODUCE.md) · [Evolved programs](evolved_programs/) · [Certificates](certificates/) · [Protocol](study/protocol/README.md)

ImprovEvolve uses a language model to evolve programs that generate, refine and perturb mathematical constructions. A search procedure inspired by basin-hopping combines these operations. The resulting optimizer can improve an existing solution without further help from the model.

| Initialize | Improve | Perturb and repeat |
| --- | --- | --- |
| `generate_config` proposes a starting point. | `improve` runs local optimization. | `perturb` proposes a move. After refinement, the search accepts a valid construction if it is at least as good as the current one. |

<p align="center">
  <img src="hexagon_data/figs/hex15_side_4.44727.svg" width="29%" alt="15 unit hexagons in a hexagonal container">
  <img src="hexagon_data/figs/hex17_side_4.6136.svg" width="29%" alt="17 unit hexagons in a hexagonal container">
  <img src="hexagon_data/figs/hex27_side_5.71415.svg" width="29%" alt="27 unit hexagons in a hexagonal container">
</p>

## Try the optimizer on a CPU

Use a fresh Python 3.12 environment. The [Windows and Linux setup instructions](REPRODUCE.md#set-up-the-cpu-checks) include PowerShell and WSL examples. Run these commands from the repository root with the environment activated.

```bash
python -m pip install -r requirements-demo.txt
python demo.py
```

The [demo](demo.py) runs three starts and four hops of the [hexagon optimizer](evolved_programs/appendix_novel_hex_improver.py) from the appendix. It prints the smallest feasible container found for 11 unit hexagons. Its small search budget makes it a quick example. The full record search used a much longer schedule.

## Check the results offline

Once the dependencies are installed, the checks run on a CPU without network access or an API key. The demo dependencies already include the verification dependencies.

```bash
python -m pip install -r requirements-verify.txt
python verify.py --full
```

The full check needs GNU C++ with C++17 support. On Windows we used MinGW-w64. Run `python verify.py` to skip just the exact integer convolution, or `python verify.py --integrity-only` for standard-library checksum checks.

| Result | Evidence |
| --- | --- |
| Seven hexagon packings | [Coordinates](hexagon_data/) and [geometric checks](study/benchmarks/hex.py) for containment and pairwise separation |
| Improved bounds for three spherical codes | [Exact arithmetic](certificates/README.md) for (9, 36), (14, 154) and (24, 555) |
| Continuous autocorrelation bound **C(f) > 0.96258** | [Integer witness, certificate and verifier](certificates/autocorrelation/) for 1,600,000 intervals |
| Comparisons of search strategies | [Data and statistics](reference/results.json) for Table 5 and Figure 3 of the revised paper |

The [July 27, 2026 catalogue snapshot](https://github.com/erich-friedman/erich-friedman.github.io/blob/7d8831b1f3bd5ab379cfb280cda99cbe4babf42f/packing/hexinhex/index.html) credited our team with seven packing records. The unedited program produced results for 15, 16 and 27 hexagons. The program revised by a human produced the other four, for 17, 25, 26 and 28. The [live catalogue](https://erich-friedman.github.io/packing/hexinhex/) changes over time. Small differences in reported side lengths can reflect how the same packing was measured. We report the lengths computed from our saved coordinates.

## Reproduce the comparison

```bash
python check_results.py
python -m pip install -r requirements-plot.txt
python plot_figure3.py
```

The first command prints JSON computed from the saved runs. The plot command regenerates both panels as SVG and PNG under `figure3/`.

![Budget curves for hexagon packing and autocorrelation](reference/budget_curves.png)

ImprovEvolve achieved a larger mean reduction in the maximum pairwise inner product than UnifiedEvolve on 14 spherical codes (Holm-adjusted p = 0.047619, five independent runs per method). For 23 hexagons, variation across runs exceeded the differences between methods. On autocorrelation, DirectEvolve led for one run and ImprovEvolve led for the best of eight. With three programs per method, this last comparison is descriptive.

The [reproduction guide](REPRODUCE.md) maps each result to its inputs and explains the limits on rerunning the searches. In particular, the original spherical warm starts and the raw MAP-Elites stores are unavailable here.

## Citation and software

This repository accompanies the revised manuscript. The linked preprint may show an earlier version with different numbering and results.

```bibtex
@misc{kravatskiy2026improvevolve,
  title = {{ImprovEvolve}: Basin-Hopping Meets {LLM}-Guided Evolutionary Search},
  author = {Kravatskiy, Alexey and Khrulkov, Valentin and Oseledets, Ivan},
  year = {2026},
  eprint = {2602.10233},
  archivePrefix = {arXiv},
  primaryClass = {cs.NE}
}
```

[CITATION.cff](CITATION.cff) provides the citation in machine-readable form.

## Licenses

Our original code is available under [MIT](LICENSE) and our research data under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). [GigaEvo](docs/GIGAEVO_README.md) retains its [original MIT notice](LICENSES/GigaEvo-MIT.txt). See [NOTICE.md](NOTICE.md) for third-party inputs, including the [AlphaEvolve starting function](NOTICE.md#alphaevolve-data) from Google DeepMind.
