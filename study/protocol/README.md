# Protocol and provenance

The study used a documented set of prompts, seeds, budgets, data splits and catalogue references. Run `python verify.py --integrity-only` from the repository root to verify both copies of the nine pinned files.

## Original record

[provenance/2026-07-25](../../provenance/2026-07-25/) holds the original, unredacted experiment manifest and the other eight inputs under their historical paths. The original manifest SHA-256 is `05b838f9a816e2586de3910619a8d8b33cdeecdd21d47623239acd8dff7de32b`.

The lock was generated on July 25, 2026 after the spherical and hexagon runs, before the controlled autocorrelation runs. It records `smoke: true`, a draft manifest, a dirty working tree and unresolved placeholders. It establishes file integrity for that snapshot. It cannot establish preregistration of all experiments. Comments about records reflect the dates at which they were written.

## Paths in this release

[experiment_manifest.yaml](experiment_manifest.yaml) maps `resubmit/` to `study/` and module names from `resubmit.` to `study.`. The [release copy of the lock](protocol_lock.json) records the resulting manifest digest and mapped paths. The historical Git commit, timestamp and smoke flags refer to the experiment system. The original lock is unchanged in the provenance folder. Use the root integrity check to verify a distribution independently of Git.

| Input | Purpose |
| --- | --- |
| [Manifest](experiment_manifest.yaml) | Methods, prompts, budgets, experiment settings, decisions and dated amendments |
| [Environment](environment.lock.txt) | Full inventory of the original environment, including an unused local `gigaevo-memory` dependency. For offline installation use the [verification requirements](../../requirements-verify.txt). |
| [Five splits](splits/) | 90 configurations, 14 development cases, 76 holdouts, 18 screening cases and the nine-case subset |
| [Catalogue](catalogue/cohn_snapshot.json) | June 19–20, 2026 baseline values, source URLs and coordinate hashes |
| [Hints](../hints/hint_bank.yaml) | Seven hints and their wrapper |

## Coordinates and changed references

The historical Cohn warm starts are third-party data. The release includes the hashes needed for checking an existing copy. The grader looks under `problems/spherical_codes_improver_general/cohn_cache/packing_<d>_<N>.txt`. The July 31 check of six live downloads reproduced zero of the six frozen file hashes. Some objective values also changed. Redownloading from the live catalogue would change the experiment.

The historical catalogue downloader and split builder can access the network. The root-level analysis and verification commands only use local files. They cover the reported numerical comparisons and exact certificates without the original coordinate cache.
