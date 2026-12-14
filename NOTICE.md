# Attribution and licenses

## ImprovEvolve

Alexey Kravatskiy, Valentin Khrulkov and Ivan Oseledets, *ImprovEvolve: Basin-Hopping Meets LLM-Guided Evolutionary Search* ([paper](https://arxiv.org/abs/2602.10233)).

- **Code.** The authors' original ImprovEvolve code is available under the [MIT License](LICENSE). This includes the release scripts, study code, evolved programs and mathematical verifiers, to the extent that the authors hold rights in them.
- **Data.** The authors' original data are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) ([full text](LICENSES/CC-BY-4.0.txt)). These include the authors' packing coordinates, spherical and autocorrelation witnesses, experimental measurements and derived results. Code embedded in a data file follows the code license.

Suggested data attribution is “ImprovEvolve research data, Alexey Kravatskiy, Valentin Khrulkov and Ivan Oseledets, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).” When reusing the data, link to the source version and indicate any changes.

## Other materials

The code and data licenses above apply only to the authors' contributions. They do not relicense third-party material, the paper or the archived report.

- GigaEvo and its accompanying framework files retain the [MIT license and copyright notice from AI Research](LICENSES/GigaEvo-MIT.txt). The package metadata in `pyproject.toml` describes GigaEvo.
- Henry Cohn maintains the [spherical-code catalogue](https://spherical-codes.org/). The study includes dated reference values and hashes. The historical third-party warm-start coordinates are absent.
- [Erich Friedman's catalogue](https://erich-friedman.github.io/packing/hexinhex/) provides the dated comparison for the packing results.

## AlphaEvolve data

Copyright 2026 Google DeepMind Technologies Limited. The data for the [second autocorrelation inequality](https://github.com/google-deepmind/alphaevolve/blob/c42694909d50f92cb01c2d50916f022b1c7e74d1/maths/second_autocorrelation_inequality/verification.ipynb) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The `f` array in [alphaevolve_start.json](study/expD_aci/artifacts/alphaevolve_start.json) contains the 50,000 values of `heights_sequence_2` from the linked notebook. We preserved their values and order, converted the sequence to JSON and added evaluation metadata. Starting from this function, we refined the grid and optimized the heights to obtain [our construction](study/expD_aci/artifacts/adapted_record.json).
