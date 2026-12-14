"""Harness tests for the expert-hint adaptation study (manifest expert_hint block).

Four claims the launch depends on, each tested through the real code path:

1. sample-cell lineage pin — NeverReplaceArchiveSelector + a single archive cell
   keeps the archive == {p0} forever (children graded, never parents);
2. the p0 seed is the automatic champion with every ``# EDIT:`` / ``# LLM-EDIT:``
   annotation stripped — no oracle leakage into any cell;
3. the levers file serves the frozen HEX-TASK-01 hint verbatim as ONE card;
4. the hinted prompt differs from the unhinted prompt by EXACTLY the rendered
   memory block — header + card scaffolding + hint — and nothing else.
"""

import ast
from pathlib import Path

import pytest
import yaml

from gigaevo.database.disk_program_storage import (
    DiskProgramStorage,
    DiskProgramStorageConfig,
)
from gigaevo.evolution.storage.archive_storage import DiskArchiveStorage
from gigaevo.evolution.strategies.selectors import NeverReplaceArchiveSelector
from gigaevo.llm.agents.mutation_suggestions import MutationSuggestionAgent
from gigaevo.memory.provider import StaticLeverMemoryProvider
from gigaevo.programs.program import Program
from gigaevo.programs.program_state import ProgramState
from gigaevo.programs.stages.memory_context import MemoryContextStage
from study.seeds.strip_p0_annotations import MARKERS, SOURCE, strip_annotations

REPO = Path(__file__).resolve().parents[2]
SEED = REPO / "problems/hex26_adapt/initial_programs/p0_improver.py"
LEVERS = REPO / "study/hints/levers_hex-task-01.md"
BANK = REPO / "study/hints/hint_bank.yaml"


def _prog(fitness: float) -> Program:
    p = Program(code="def solve(): return 1", state=ProgramState.DONE)
    p.add_metrics({"fitness": fitness})
    return p


def _expected_card_text() -> str:
    bank = yaml.safe_load(BANK.read_text(encoding="utf-8"))
    wrapper = bank["prompt_wrapper"].format(hint_id="HEX-TASK-01").strip()
    text = {h["id"]: h for h in bank["hints"]}["HEX-TASK-01"]["text"].strip()
    return f"{wrapper}\n\n{text}"


@pytest.fixture
def storage(tmp_path) -> DiskProgramStorage:
    config = DiskProgramStorageConfig(root_dir=str(tmp_path), key_prefix="test")
    return DiskProgramStorage(config)


@pytest.fixture
def archive(storage) -> DiskArchiveStorage:
    return DiskArchiveStorage(storage, key_prefix="test")


def test_never_replace_selector_always_rejects():
    sel = NeverReplaceArchiveSelector(fitness_keys=["fitness"])
    seed, better, worse = _prog(-6.0), _prog(-5.3), _prog(-9.0)
    assert sel(better, seed) is False
    assert sel(worse, seed) is False
    assert sel(seed, better) is False


async def test_sample_archive_stays_pinned_to_seed(storage, archive):
    """The real admission path: empty-cell admission lets p0 in; after that the
    never-replace comparator rejects every child, better or worse, so the
    archive (= the parent pool) is {p0} forever."""
    sel = NeverReplaceArchiveSelector(fitness_keys=["fitness"])
    p0, better_child, worse_child = _prog(-6.0), _prog(-5.3), _prog(-9.0)
    for p in (p0, better_child, worse_child):
        await storage.add(p)

    cell = (0,)  # primary_resolution=1 -> every program maps to the same cell
    assert await archive.add_elite(cell, p0, sel) is True
    assert await archive.add_elite(cell, better_child, sel) is False
    assert await archive.add_elite(cell, worse_child, sel) is False
    assert await archive.get_all_elites() == [p0.id]


def test_p0_seed_regenerates_and_is_annotation_free():
    src = SOURCE.read_text(encoding="utf-8")
    seed = SEED.read_text(encoding="utf-8")
    assert strip_annotations(src) == seed, "seed drifted from the strip of the appendix"
    for marker in MARKERS:
        assert marker not in seed
    assert "SLSQP" not in seed, "the +E oracle patch leaked into p0"

    tree = ast.parse(seed)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    methods = {
        n.name for n in classes["Improver"].body if isinstance(n, ast.FunctionDef)
    }
    assert {"generate_config", "perturb", "improve"} <= methods
    assert "entrypoint" in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


async def test_levers_file_serves_frozen_hint_verbatim_as_one_card():
    provider = StaticLeverMemoryProvider(levers_file=LEVERS, expected_blocks=1)
    selection = await provider.select_cards(
        _prog(-6.0), task_description="", metrics_description=""
    )
    assert selection.cards == (_expected_card_text(),)
    assert selection.card_ids == ("static:levers_hex-task-01:1",)


async def test_hinted_prompt_is_unhinted_plus_exact_block():
    provider = StaticLeverMemoryProvider(levers_file=LEVERS, expected_blocks=1)
    stage = MemoryContextStage(
        memory_provider=provider,
        task_description="t",
        metrics_description="m",
        fresh_context_reorder=False,
        no_card_control_probability=0.0,
        timeout=30.0,
    )
    rendered = (await stage.compute(_prog(-6.0))).data
    assert (
        rendered == f"[card 1] id=static:levers_hex-task-01:1\n{_expected_card_text()}"
    )

    # Unhinted cells (memory=none) leave the slot empty -> the block collapses
    # to nothing; hinted cells get exactly header + rendered cards. The user
    # template has a single {memory_cards_block} slot, so this IS the whole
    # difference between the paired prompts.
    fmt = MutationSuggestionAgent._format_memory_cards_block
    assert fmt(None) == ""
    assert fmt("") == ""
    assert fmt(rendered) == (
        "\n\n## Memory Cards — Cross-Population Mechanism Levers (global bank)"
        f"\n\n{rendered}"
    )
    template = (REPO / "gigaevo/prompts/mutation_suggestions/user.txt").read_text(encoding="utf-8")
    assert template.count("{memory_cards_block}") == 1
