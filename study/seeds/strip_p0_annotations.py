"""Materialize the expert-hint-study seed p0 from the published appendix source.

The appendix file (sha256 recorded as base_programs.hex_source_sha256 in
study/protocol/experiment_manifest.yaml) carries the automatic HEX champion
as its ACTIVE code, but is annotated with the manual +E patch (`# EDIT:` lines)
and alternative-branch provenance (`# LLM-EDIT:` lines). Seeding runs with the
file verbatim would show every cell the oracle answer, so this script strips
the annotations deterministically:

  - delete any line whose stripped form starts with `# EDIT:` or `# LLM-EDIT:`
  - after a deleted marker line, keep deleting subsequent FULL-line comments
    until a non-comment line (consumes the commented-out alternative-stages
    block that follows a bare `# LLM-EDIT:` marker)

p0's own comments are untouched; the active code is byte-identical.

Usage: python study/seeds/strip_p0_annotations.py
Writes problems/hex26_adapt/initial_programs/p0_improver.py, prints its sha256.
"""

import hashlib
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "evolved_programs/appendix_novel_hex_improver.py"
TARGET = REPO / "problems/hex26_adapt/initial_programs/p0_improver.py"
MARKERS = ("# EDIT:", "# LLM-EDIT:")


def strip_annotations(text: str) -> str:
    out: list[str] = []
    in_marker_tail = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if any(stripped.startswith(m) for m in MARKERS):
            in_marker_tail = True
            continue
        if in_marker_tail and stripped.startswith("#"):
            continue
        in_marker_tail = False
        out.append(line)
    return "".join(out)


def main() -> None:
    source_text = SOURCE.read_text(encoding="utf-8")
    src_sha = hashlib.sha256(source_text.encode()).hexdigest()
    expected = "3b3722a188542963395966e66d24913a63704375fe1694f20504c3c5fc12511b"
    if src_sha != expected:
        sys.exit(f"appendix source sha256 drifted: {src_sha} != manifest {expected}")

    stripped = strip_annotations(source_text)
    if "EDIT" in stripped:
        sys.exit("contamination: an EDIT marker survived the strip")
    if "SLSQP" in stripped:
        sys.exit("contamination: the +E patch (SLSQP) leaked into p0")
    compile(stripped, str(TARGET), "exec")

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(stripped, encoding="utf-8", newline="\n")
    print(f"wrote {TARGET.relative_to(REPO)}")
    print(f"sha256 {hashlib.sha256(stripped.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
