# Seed tooling, and the retired seed pools

Two different things live here. `arms.py`, `generate.py`, `smoke.py` and
`strip_p0_annotations.py` are live tooling. `candidates/` and the three
`provenance_*.json` files are the record of a protocol that was **retired before any
reported run started**, and nothing in the paper rests on them.

## What was retired

The first protocol matched the three arms by *selection*. An initializer model
(`gemini-3.1-pro-preview`) authored ten candidate programs per arm; five were selected
per arm so that the arms' pooled median starting fitness agreed within a stated spread.
The idea was that no arm should begin with an advantage.

It was replaced on **2026-07-17**, before the first hexagon evolution run, by matching
by *construction*: every arm starts from one trivial seed that wraps the same
deterministic honeycomb construction in that arm's own interface. The arms then start
from literally the same configuration, so there is no residual start gap to report and
no initializer model that could hand one arm a better pool than another. The manifest
records the amendment, its date and its reason under `llm.seed_protocol`.

The pools are kept because the amendment is part of the study's history and a reader
should be able to check what was discarded. **Do not read the pooled-median fitnesses in
`provenance_*.json` as the study's starting point.** The seeds the reported runs used
are the single `seed1.py` in each arm of `problems/`.

## Why some paths in these files do not resolve

`provenance_hex11.json`, `provenance_hex23.json` and `provenance_spherical.json` name
the destinations the selected candidates would have been written to —
`problems/hex11_*/initial_programs/seed1.py` through `seed5.py`, and the same for the
hex23 and spherical arms. Those files were never part of the reported protocol, so they
are not in this archive:

- the `hex11_*` problem directories do not exist at all; n = 11 sits on a proven
  analytic optimum, and the study retargeted to n = 23 before any run;
- `seed2.py` … `seed5.py` do not exist in the arms that remain, because the surviving
  protocol places exactly one seed per arm.

`generate.py` is retired with the protocol and says so at runtime: asked for
`llm.initializer`, which the manifest no longer carries, it raises rather than guess. Its
two test modules, `tests/study/test_seed_gate.py` and `tests/study/test_seed_matching.py`,
therefore fail against the current manifest — nine failures, all the same `RuntimeError`.
They are kept as the specification of what the retired protocol did, not as a suite that
is expected to pass.

The candidate programs themselves are not lost. `candidates/<benchmark>/<arm>.json`
carries all ten per arm inline — the full source, its sha256, its line count, and the
`gate` record holding the fitness it was measured at, how many proposals the gate ran
and what fraction were valid — together with the ones that were rejected and why.

## The one live artifact

`strip_p0_annotations.py` produces the Experiment E run seed by removing every
`# EDIT:` and `# LLM-EDIT:` annotation from the published appendix listing. Its output
is `problems/hex26_adapt/initial_programs/p0_improver.py`, whose sha256 is pinned in the
manifest as `hex_seed_stripped_sha256`. `tests/study/test_expE_harness.py` regenerates
the seed from the listing and asserts it byte-for-byte, that no annotation marker
survived, that the `+E` oracle patch did not leak in, and that what remains still
parses and still exposes `generate_config` / `perturb` / `improve`.
