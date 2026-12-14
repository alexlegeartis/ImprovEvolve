# Framework documentation

Everything in this directory is GigaEvo's own documentation, carried at the revision
the study's runs used. `GIGAEVO_README.md` is the framework's README and the entry
point; the rest is reference material for the engine.

## Read this before following any of it

These documents describe the **whole** framework. This archive carries only the part
the ImprovEvolve study needs: the engine, the configuration tree, and the problem
definitions listed in `problems/README.md`. Three consequences:

- **Some paths in these documents do not exist here.** The chain and NLP problem
  families (HoVer, HotpotQA, IFBench), the tabular and DAG problems, the adversarial
  co-evolution setups, the development tooling under `tools/`, and the framework's own
  test suites were all left out. Documentation that walks through
  `problems/chains/…`, `problems/tabular/…`, `tests/database/…` or `experiments/…` is
  describing capabilities whose files are outside this archive, not a broken link into
  it.
- **Tutorial paths are placeholders.** `QUICKSTART.md` and `DAG_SYSTEM.md` build up a
  `problems/my_problem/` and a `config/pipeline/my_pipeline.yaml` as worked examples.
  They are meant to be created by the reader, and were never files in the repository.
- **A few figures are missing.** `memory_v2_bayesian_system_report.md` links diagrams
  that were not committed upstream either.

What the paper actually depends on is not documented here. The frozen protocol is in
`study/protocol/`, the arms and their prompts are in `problems/`, and the archive's own
`README.md` maps the whole tree.
