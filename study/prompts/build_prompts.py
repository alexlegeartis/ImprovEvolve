"""Materialize the derived prompts, the diff snapshots, and the prompt hashes.

The `improve` prompt is NOT written here: it already exists as the problem's shipped
task_description.txt, and copying it would create a second version of the text that
could drift from the one that actually ran. Every other representation is that file
with its declared interface spans replaced.

`--check` re-derives everything and fails if the files on disk disagree, so a prompt
edit that was never regenerated cannot slip into a frozen protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from study.prompts.render import REPO, diff, prompt_sha256
from study.prompts.representations import EDITS, HEX_N, arm_source, prompt

PROMPTS = REPO / "study/prompts"

SOURCE = "improve"

# A representation with a problem package gets its prompt written straight into it,
# so the file the run actually sends is the file `--check` gates. The alternative —
# render here, copy there — is exactly how the two shipped hex prompts came to name
# two different targets.
PACKAGES = {
    **{
        ("hex", representation): REPO / f"problems/hex{HEX_N}_{representation}"
        for representation in ("improve", "mixed", "basic")
    },
    **{
        ("spherical", representation): REPO / f"problems/spherical_{representation}"
        for representation in ("improve", "mixed", "basic")
    },
    **{
        ("aci", representation): REPO / f"problems/aci_{representation}"
        for representation in ("improve", "mixed", "basic")
    },
}


def representations() -> list[tuple[str, str]]:
    return [
        (benchmark, representation)
        for benchmark, reps in EDITS.items()
        for representation in reps
    ]


def derived() -> list[tuple[str, str]]:
    return [
        (benchmark, representation)
        for benchmark, representation in representations()
        if representation != SOURCE
    ]


def destination(benchmark: str, representation: str) -> Path:
    package = PACKAGES.get((benchmark, representation))
    if package is not None:
        return package / "task_description.txt"
    return PROMPTS / f"rendered/{benchmark}_{representation}.txt"


def artifacts() -> dict[Path, str]:
    wanted: dict[Path, str] = {}
    for benchmark, representation in representations():
        rendered = prompt(benchmark, representation)
        wanted[destination(benchmark, representation)] = rendered
        if representation == SOURCE:
            continue
        # Diffed against the arm source, not the shipped file: the snapshot is supposed
        # to show the INTERFACE difference alone. Diffing the published prompt would
        # bury it under the instance retarget, which every arm shares.
        wanted[PROMPTS / f"snapshots/{benchmark}_{representation}.diff"] = diff(
            arm_source(benchmark), rendered, benchmark, representation
        )
    return wanted


def hashes() -> dict[str, str]:
    return {
        f"{benchmark}_{representation}_sha256": prompt_sha256(
            prompt(benchmark, representation)
        )
        for benchmark, reps in EDITS.items()
        for representation in reps
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    wanted = artifacts()

    if args.check:
        for path, content in wanted.items():
            if not path.exists():
                print(f"MISSING {path.relative_to(REPO)}")
                return 1
            if path.read_text(encoding="utf-8") != content:
                print(f"DRIFTED {path.relative_to(REPO)}")
                return 1
        print("rendered prompts and diff snapshots match the declared spans")
        return 0

    for path, content in wanted.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Stated, not inherited from the locale: these files are the prompts the runs
        # send and the manifest freezes their sha256, so the bytes must not depend on
        # which machine regenerated them.
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPO)}")

    for name, digest in hashes().items():
        print(f"{name:>28}: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
