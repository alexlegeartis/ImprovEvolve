# The programs printed in the supplement

These are the exact files the supplement typesets in *Evolved Programs*, byte-for-byte,
plus the per-configuration table it includes. They are the artifacts the paper's claims
are about, collected here so they can be read and run without extracting them from run
storage.

| File | Supplement subsection | Program | Evolution fitness | Re-validated |
|---|---|---|---|---|
| `appendix_hex_baseline.py` | Hexagon packing, single function (DirectEvolve) | `80ed10a3`, gen. 13 | $-3.9327$ | $L = 3.9296$ |
| `appendix_novel_hex_improver.py` | Hexagon packing, three operators (ImprovEvolve) | `e98264be`, gen. 13 | $-3.92467$ | $L = 3.9245$ |
| `appendix_autocorr_baseline.py` | Autocorrelation, single function (DirectEvolve) | `175c1208`, gen. 18 | $0.9406$ | $C(f) = 0.9478$ |
| `appendix_autocorr_improver.py` | Autocorrelation, three operators (ImprovEvolve) | `b8dadcb7`, gen. 11 | $0.9512$ | — |
| `appendix_spherical_codes_baseline.py` | Spherical codes, as evolved | — | — | — |
| `appendix_spherical_codes_edits.diff` | Spherical codes, the edits giving ImprovEvolve+E | — | — | — |
| `appendix_spherical_codes_edited.py` | The same edited program in full (the supplement prints only the diff) | — | — | — |
| `appendix_spherical_codes_champion.py` | Spherical codes, the calibrated general improver (ImprovEvolve×2) | — | — | — |
| `table_cohn.txt` | Per-configuration values for the spherical-code scan | — | — | — |

## The expert edits

Two of these files carry the human edits in place, marked in the source, so the unedited
and edited programs are the same file read two ways:

- `appendix_novel_hex_improver.py` — lines marked `EDIT`. Four numerical changes: the local
  minimizer from `L-BFGS-B` to `SLSQP`, softer initial penalty weights, relaxed variable
  bounds, and a raised iteration limit.
- `appendix_autocorr_improver.py` — lines between `EDIT START` and `EDIT END`. Three changes,
  the essential one rescaling the grid-refinement schedule from a cap of $32\,768$ steps to a
  progressive schedule reaching $1.6$ million, which is what lets AlphaEvolve's $50\,000$-step
  function be accepted and refined at all.

Neither set of edits changes the structure of the program; both change the scale and the
solver settings it works at. This is the distinction the paper draws between ImprovEvolve
and ImprovEvolve+E.

## Where the rest lives

The task descriptions these programs were evolved from are in `problems/<arm>/task_description.txt`.
The seeds every controlled comparison starts from are in `study/seeds/`. The champions
extracted from other runs are under `study/exp*/champions/`.
