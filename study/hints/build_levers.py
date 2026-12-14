"""Build a single-hint levers file for the expert-hint adaptation study.

Renders one hint from the frozen bank (study/hints/hint_bank.yaml) as a
one-block levers .md for StaticLeverMemoryProvider (memory=static,
expected_blocks=1): prompt_wrapper with the hint id filled in, then the hint
text, verbatim. The bank hash is checked against the manifest freeze so a
drifted bank fails the build instead of silently changing the treatment.

Usage: python study/hints/build_levers.py [HINT-ID]   (default HEX-TASK-01)
Writes study/hints/levers_<hint-id-lower>.md, prints its sha256.
"""

import hashlib
from pathlib import Path
import sys

import yaml

HERE = Path(__file__).resolve().parent
BANK = HERE / "hint_bank.yaml"
FROZEN_SHA = "13e8fc992ae0fe40f67874327f2bc8f975dc471d05543c9906b700388c86be6f"


def build(hint_id: str) -> Path:
    raw = BANK.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != FROZEN_SHA:
        sys.exit(f"hint bank sha256 drifted: {sha} != frozen {FROZEN_SHA}")

    bank = yaml.safe_load(raw)
    hints = {h["id"]: h for h in bank["hints"]}
    if hint_id not in hints:
        sys.exit(f"unknown hint id {hint_id}; bank has {sorted(hints)}")

    wrapper = bank["prompt_wrapper"].format(hint_id=hint_id).strip()
    text = hints[hint_id]["text"].strip()
    block = f"{wrapper}\n\n{text}\n"
    if any(line.strip() == "---" for line in block.splitlines()):
        sys.exit("hint text contains a `---` line; it would split into blocks")

    target = HERE / f"levers_{hint_id.lower()}.md"
    target.write_text(block, encoding="utf-8", newline="\n")
    return target


def main() -> None:
    hint_id = sys.argv[1] if len(sys.argv) > 1 else "HEX-TASK-01"
    target = build(hint_id)
    print(f"wrote {target}")
    print(f"sha256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
