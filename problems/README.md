# Problem definitions

A GigaEvo problem is a directory holding `task_description.txt` (the prompt the model
sees, verbatim), `initial_programs/` (the seeds the archive starts from), `validate.py`
(the grader) and `metrics.yaml`. `python run.py problem.name=<directory>` runs one.

Twenty-one directories are here. Ten are the arms of the reported comparisons, three
are the provenance of programs the supplement prints, and four are framework problem
definitions the reported runs do not use. This table says which is which, so that no
directory has to be guessed at.

## Arms of the reported comparisons

The `*_basic` / `*_improve` / `*_mixed` triples are DirectEvolve / ImprovEvolve /
UnifiedEvolve on the same benchmark. Within a triple the prompts differ only in the
declared interface spans, which is the property Experiment A rests on and which
`tests/study/test_prompts.py` checks by stripping those spans and comparing what is left.

| Directory | Used by |
|---|---|
| `hex23_basic`, `hex23_improve`, `hex23_mixed` | Experiment A on hexagon-in-hexagon packing at n = 23 |
| `spherical_basic`, `spherical_improve`, `spherical_mixed` | Experiment A v2 on spherical codes; the bundle in `deliverable_expA_v2/` launches these |
| `aci_basic`, `aci_improve`, `aci_mixed` | Experiment A on the second autocorrelation inequality. `aci_improve/task_description.txt` is also the source the other two ACI prompts are derived from |
| `aci_improve_warm` | The tenth ACI run, deliberately outside the matched nine: warm archive, memory v2, 1000 mutants. A compound treatment, not a memory ablation |
| `hex_range_basic`, `hex_range_improve` | Experiment G, size-generalizing hexagon packing over a range of n |
| `hex26_adapt` | Experiment E, expert-hint adaptation at n = 26. `initial_programs/p0_improver.py` is frozen: its sha256 is pinned in the manifest as `hex_seed_stripped_sha256` and linting it would break the guard test |
| `hexagon_pack_general` | Experiment F, the single-call direct solver |

## Provenance of the published programs

| Directory | What it anchors |
|---|---|
| `hexagon_improver` | The source task description every hexagon prompt is derived from by span replacement — the file the published ImprovEvolve numbers came from. It is never hand-edited; that is what makes it usable as the provenance anchor |
| `spherical_codes_improver_general` | The published spherical pipeline. `initial_programs/champion_gen11_199c6110.py` is the program the supplement prints as the spherical champion, and `conjecture_raw/` plus `deliverable/` hold the working copies of the three exact-arithmetic certificates. The authoritative certificates are in `certificates/` at the archive root |
| `alphaevolve/second_autocorr_ineq` | The autocorrelation problem as the framework ships it. `study/benchmarks/aci_grading.py` matches its `metrics.yaml` so that the study's ACI scores stay comparable to the published anchor |

## Framework definitions the reported runs do not use

These are earlier spherical variants, kept because they carry provenance or code the
live pipeline still imports. None of them is launched by any script in this archive.

| Directory | Why it is still here |
|---|---|
| `spherical_codes_improver` | Superseded by `spherical_codes_improver_general`, but not dead: that pipeline imports `formatter.py` from here |
| `spherical_codes_improver_v2` | A superseded spherical variant, with its own seeds and reference packings |
| `spherical_codes_baseline` | The earlier from-scratch spherical arm |
| `spherical_codes_improver_v3` | Solutions only, no problem definition. It holds the per-candidate ledger and the best configuration for (N, d) = (600, 11) — the configuration the paper's spherical improver was evolved on — and for (100, 5). `study/` does not read them; they are the run's own record, and their recorded objective values recompute from the coordinates they carry |

## What each arm starts from

`initial_programs/` does not hold the same number of seeds everywhere, and the
difference is the protocol rather than an accident.

- **Experiment A** — one `seed1.py` per arm, in `hex23_*`, `spherical_*` and `aci_*`.
  All three arms of a benchmark wrap the same deterministic construction in their own
  interface, so the arms start from literally the same configuration. Matching by
  construction, which is what the amendment of 2026-07-17 replaced matching by
  selection with.
- **Experiments F and G** — five LLM-authored seeds per arm, in `hexagon_pack_general`
  and `hex_range_*`. These are the seeds those runs used.
- **`aci_improve_warm`** — five warm seeds, the compound treatment described above.
- **`hex26_adapt`** — the single frozen `p0_improver.py`.

The retired matching protocol is not in this tree at all: its LLM-authored candidate
pools and their selection record live in `study/seeds/`, and no reported run started
from them. `study/seeds/README.md` says what was retired and why.
