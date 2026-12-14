"""Derive each representation's prompt from the ImprovEvolve prompt by replacing spans.

The comparison in Experiment A is only about the *interface* — three methods, versus
one operator, versus one from-scratch solver. If one arm's prompt also happened to
describe the geometry better, or name a tighter target, or list a different time
budget, the experiment would be measuring prompt quality and we would not be able to
tell the difference.

So the other prompts are not written. They are *derived*: the source is the
task_description.txt that actually produced the published ImprovEvolve numbers, and
each representation is that file with a declared list of interface spans swapped out.
Every byte not covered by a declared span is identical by construction, which is a
stronger guarantee than diffing independently maintained files and eyeballing them.

A span that does not appear exactly once is an error, not a no-op. Silent
non-replacement is the failure mode that would matter: it would ship a "mixed"
prompt still telling the model to implement improve() and perturb().
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

TASK_DESCRIPTIONS = {
    "hex": REPO / "problems/hexagon_improver/task_description.txt",
    "spherical": REPO
    / "problems/spherical_codes_improver_general/task_description.txt",
    # ACI's improve arm IS its own source: it was authored for this study rather than
    # inherited from a published run, so the source file and the improve-arm package are
    # the same path. build_prompts writes the improve arm back to it unchanged (no shared
    # edits), which is why that write is idempotent.
    "aci": REPO / "problems/aci_improve/task_description.txt",
}


class PromptSpanError(RuntimeError):
    """A declared interface span did not appear exactly once in the source prompt."""


@dataclass(frozen=True)
class InterfaceEdit:
    """One span of interface-specific text, and what this representation says instead."""

    name: str
    source: str
    replacement: str


def render(source: str, edits: list[InterfaceEdit]) -> str:
    for edit in edits:
        found = source.count(edit.source)
        if found != 1:
            raise PromptSpanError(
                f"span {edit.name!r} appears {found} times in the source prompt, "
                "expected exactly once — the prompt has changed underneath this edit"
            )
        source = source.replace(edit.source, edit.replacement)
    return source


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def diff(source: str, derived: str, benchmark: str, representation: str) -> str:
    return "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            derived.splitlines(keepends=True),
            fromfile=f"{benchmark}/improve",
            tofile=f"{benchmark}/{representation}",
        )
    )
