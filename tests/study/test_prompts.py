"""Task 06 acceptance: the arms' prompts differ ONLY in the interface.

Experiment A claims that the interface a program is asked to expose — three methods,
one operator, or one from-scratch solver — changes how well the search does. That
claim is only as good as the guarantee that nothing *else* differs between the
prompts. A prompt that quietly described the geometry worse, or named a laxer target,
would turn the headline result into a measurement of prompt quality.

The proof here is `test_the_shared_text_is_byte_identical`: strip the declared
interface spans out of the source prompt and out of the derived one, and what remains
must be the same bytes. That is stronger than reading a diff and agreeing it looks
fine.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
import yaml

from study.benchmarks.hex import HexBenchmark
from study.common.adapters import UnifiedAdapter, attempt
from study.common.budget import WallClockBudget
from study.common.controller import ControllerConfig, SeedSchedule, run
from study.prompts.build_prompts import SOURCE, artifacts, derived, hashes
from study.prompts.render import (
    REPO,
    InterfaceEdit,
    PromptSpanError,
    prompt_sha256,
    render,
)
from study.prompts.representations import (
    EDITS,
    HEX_N,
    HEX_TARGET,
    PUBLISHED_N,
    arm_source,
    hex_instance_edits,
    prompt,
    source_prompt,
)

# What each representation's interface is *called*. A name from one representation
# appearing in another's prompt means a span was missed.
INTERFACE_NAMES = {
    "improve": re.compile(r"improve\(|perturb\(|generate_config|Improver"),
    "mixed": re.compile(r"propose\(|Proposer"),
    "basic": re.compile(r"solve\(|Solver"),
}

REPRESENTATIONS = [(b, r) for b, reps in EDITS.items() for r in reps]
DERIVED = derived()


def strip_spans(text: str, spans: list[str]) -> str:
    for span in spans:
        text = text.replace(span, "")
    return text


@pytest.mark.parametrize("benchmark,representation", DERIVED)
def test_the_shared_text_is_byte_identical(benchmark, representation):
    """THE test. Remove the declared interface spans from the arm source and from the
    derived prompt; everything that is left — the geometry, the target, the
    constraints, the libraries, the failure modes, the time budget, the
    generalization requirement — must be the same bytes. Any other difference would
    be a confound in Experiment A.

    The baseline is `arm_source`, not the shipped file: the instance retarget and the
    evaluation-budget section are applied to all three arms identically, so they are
    shared text by construction and belong on the shared side of this comparison."""
    edits = EDITS[benchmark][representation]

    source_rest = strip_spans(arm_source(benchmark), [e.source for e in edits])
    derived_rest = strip_spans(
        prompt(benchmark, representation), [e.replacement for e in edits]
    )

    assert source_rest == derived_rest


@pytest.mark.parametrize("benchmark,representation", DERIVED)
def test_no_trace_of_another_interface_survives(benchmark, representation):
    """A leftover 'perturb->improve rounds' would be telling a model that only has
    propose() to use two methods it does not have. This caught exactly that."""
    foreign = [
        pattern for name, pattern in INTERFACE_NAMES.items() if name != representation
    ]

    leaks = [
        line
        for line in prompt(benchmark, representation).splitlines()
        if any(pattern.search(line) for pattern in foreign)
    ]

    assert leaks == []


@pytest.mark.parametrize("benchmark", EDITS)
def test_the_mixed_prompt_asks_for_exactly_one_operator(benchmark):
    mixed = prompt(benchmark, "mixed")

    assert "propose(input_config, intensity, seed=None)" in mixed
    assert mixed.count("def propose(") == 1


def test_the_basic_prompt_asks_for_one_seeded_solver():
    """DirectEvolve is only a fair baseline if the model knows the evaluator will
    call it many times with different seeds. A prompt that let the model hardcode a
    seed would produce a program that wastes every call after the first."""
    basic = prompt("hex", "basic")

    assert basic.count("def solve(") == 1
    assert "calls solve repeatedly within ONE total wall-clock budget" in basic
    assert "Seed-Blind Solver" in basic


@pytest.mark.parametrize("benchmark", EDITS)
def test_the_source_prompt_is_the_one_that_actually_shipped(benchmark):
    """The improve prompt is not re-authored here — it is read from the problem's
    task_description.txt, the file that produced the published ImprovEvolve numbers.
    If this ever became a copy, the two could drift apart."""
    shipped = {
        "hex": REPO / "problems/hexagon_improver/task_description.txt",
        "spherical": REPO
        / "problems/spherical_codes_improver_general/task_description.txt",
        # ACI's improve arm is its own source: authored for this study, so the shipped
        # file and the improve-arm package coincide.
        "aci": REPO / "problems/aci_improve/task_description.txt",
    }[benchmark]

    assert source_prompt(benchmark) == shipped.read_text(encoding="utf-8")


@pytest.mark.parametrize("benchmark", EDITS)
def test_the_improve_arm_carries_no_interface_edit(benchmark):
    """improve IS the source representation: it is the arm source and nothing more.
    Every difference between it and the other two arms is an interface span."""
    assert prompt(benchmark, SOURCE) == arm_source(benchmark)


def test_the_instance_edits_are_the_identity_at_the_published_instance():
    """The four instance spans are anchored by their published text. If any one of them
    were anchored wrong, `render` would raise — and if all four happened to match text
    that means something else, retargeting to the published instance would still change
    the document. It must not: at N=11 with the published target, this transformation
    has nothing to do.

    This is the only check that the spans are where we think they are. Without it, an
    arm could ship a prompt that still asks for eleven hexagons while the grader packs
    twenty-three."""
    published = source_prompt("hex")

    assert render(published, hex_instance_edits(PUBLISHED_N, 3.92)) == published


@pytest.mark.parametrize("representation", EDITS["hex"])
def test_every_hex_arm_names_the_manifest_instance_and_target(representation):
    """The two shipped hex prompts named different targets (L <= 3.92 in the improver,
    side_length <= 3.93 in hexagon_pack). Deriving every arm from one source document
    is what makes that particular confound impossible now — and the instance the arms
    are asked for is the instance the manifest says they are graded on, not a literal
    that can drift away from it."""
    rendered = prompt("hex", representation)

    assert f"**Specific Benchmark:** $N={HEX_N}$." in rendered
    assert f"*Target for N={HEX_N}:* $L \\le {HEX_TARGET:.2f}$." in rendered
    assert f"hex_num={HEX_N}" in rendered


@pytest.mark.parametrize("representation", EDITS["hex"])
def test_every_hex_arm_is_told_a_call_costs_time(representation):
    """Stage B runs until the wall clock is spent, so how long a call takes decides how
    many calls there are. An arm that was never told that cannot trade the cost of a
    move against its quality — and only the basic prompt used to say it."""
    rendered = prompt("hex", representation)

    assert "**EVALUATION BUDGET**" in rendered
    assert "a cheap call buys more calls" in rendered


def test_a_span_that_no_longer_matches_is_an_error_not_a_silent_no_op():
    """The dangerous failure is silent non-replacement: it would ship a 'mixed'
    prompt still instructing the model to implement improve() and perturb()."""
    edit = InterfaceEdit(name="gone", source="text that is not there", replacement="x")

    with pytest.raises(PromptSpanError, match="expected exactly once"):
        render("some prompt", [edit])


def test_an_ambiguous_span_is_an_error_too():
    edit = InterfaceEdit(name="twice", source="repeated", replacement="x")

    with pytest.raises(PromptSpanError, match="appears 2 times"):
        render("repeated and repeated", [edit])


@pytest.mark.parametrize(
    "path,content", list(artifacts().items()), ids=lambda p: str(p)
)
def test_the_rendered_prompts_and_diff_snapshots_on_disk_are_current(path, content):
    """The runbook asks for the prompt diff in a test snapshot. This is it: if
    someone edits a span without regenerating, the snapshot no longer matches."""
    assert Path(path).exists(), f"{path} missing — run study.prompts.build_prompts"
    assert Path(path).read_text(encoding="utf-8") == content


def test_the_frozen_manifest_hashes_match_the_prompts_that_would_actually_be_sent():
    """The protocol freezes prompt hashes. If a prompt is edited and the manifest is
    not re-frozen, the runs would be sending something the protocol never declared."""
    manifest = yaml.safe_load(
        (REPO / "study/protocol/experiment_manifest.yaml").read_text(encoding="utf-8")
    )

    for name, digest in hashes().items():
        assert manifest["prompts"][name] == digest, f"{name} drifted from the manifest"


def test_every_representation_is_a_distinct_document():
    digests = {
        prompt_sha256(prompt(benchmark, representation))
        for benchmark, representation in REPRESENTATIONS
    }

    assert len(digests) == len(REPRESENTATIONS)


class TrivialProposer:
    """A valid-but-dumb single-operator program: hexagons on a wide grid, spaced far
    enough apart that they cannot overlap. Intensity jitters them.

    It returns the (centers, angles) tuple the prompt declares — not a dict. A double
    that returns something the real programs never return would pass this smoke while
    every real program failed the verifier, which is exactly what happened once."""

    def __init__(self, hex_num=11, seed=0):
        self.hex_num = hex_num

    def propose(self, input_config, intensity, seed=None):
        rng = np.random.default_rng(seed or 0)
        if input_config is None:
            columns = int(np.ceil(np.sqrt(self.hex_num)))
            grid = np.array(
                [(i % columns, i // columns) for i in range(self.hex_num)], dtype=float
            )
            return grid * 4.0, np.zeros(self.hex_num)

        centers, angles = input_config
        step = min(float(intensity), 1.0) * 0.05
        return np.asarray(centers) + rng.normal(
            scale=step, size=(self.hex_num, 2)
        ), angles


def test_a_trivial_mixed_program_completes_stage_a_and_stage_b():
    """The end-to-end smoke the runbook asks for: a trivial valid program must run
    through the same controller the real ones do, be accepted in Stage A, and be
    carried into Stage B without special-casing."""
    # Stage B is bounded by the clock, not a round count, so the budget is what stops
    # this — on a fake clock, or a trivial proposer would spin for a real 60 seconds.
    now = [0.0]
    budget = WallClockBudget(total_s=5.0, clock=lambda: now[0])

    def supervise(call, label):
        now[0] += 1.0
        return attempt(call, label)

    outcome = run(
        UnifiedAdapter(TrivialProposer()),
        HexBenchmark(items=11),
        ControllerConfig(stage_a_proposals=2, sigma_schedule=(1.0, 0.1, 0.01)),
        budget,
        SeedSchedule(101),
        supervise,
    )

    assert outcome.config is not None, "Stage A never produced a feasible config"
    assert outcome.objective is not None
    assert outcome.proposals == 5, "two Stage A proposals then one sweep of the ladder"
    assert outcome.accepted >= 1
