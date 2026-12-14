"""The three arms of each benchmark, and what a seed program must satisfy to be admitted.

Admission has two parts, and both are needed.

The static part: a seed that does not expose its arm's interface cannot be driven by
that arm's adapter — the mixed adapter calls propose(), the modular one calls
generate_config, perturb and improve, the direct evaluator calls solve().

The runtime part: a seed that exposes all three method names and still cannot produce
one feasible configuration is, on run day, a member of a starting population that
produces nothing valid. `grade` is how that is checked, and it is the arm's real grader
rather than a cheaper stand-in — the seeds are admitted by exactly the machinery that
will later score their descendants.

The arms are keyed by benchmark because the INTERFACE is the treatment and the benchmark
is not: `improve` means the same three methods whether the config is a hexagon packing
or a spherical code, and it must, or the comparison stops being a comparison of
interfaces. What changes per benchmark is only which grader those methods are driven by
and which package the seeds are written into.

What is deliberately NOT checked is internal structure. A Proposer whose propose()
internally perturbs and then locally optimizes is a perfectly good unified program;
the treatment is which method the CONTROLLER may call, not how the program organizes
itself behind it. Rejecting a seed for naming a helper `perturb` would be cosmetic,
and would hide the fact that a unified program can rediscover decomposition inside
its one operator — which is a result, not a defect.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
import importlib.util
from pathlib import Path
from typing import Any

from study.benchmarks.hex_grading import HEX_NUM, grade_controller, grade_direct
from study.benchmarks.spherical_grading import grade as grade_spherical
from study.common.adapters import ModularAdapter, UnifiedAdapter
from study.prompts.render import REPO

# The interface each arm's seed must expose. One definition, shared by every benchmark —
# a benchmark that quietly asked `improve` for a fourth method would be comparing a
# different interface under the same name.
METHODS = {
    "improve": ("generate_config", "perturb", "improve"),
    "mixed": ("propose",),
    "basic": ("solve",),
}

# How each arm's seed is driven, per benchmark. The adapter is the treatment; `None` on
# the basic arm is the direct path, which takes no adapter at all.
GRADERS: dict[str, dict[str, Callable[[Any, float], dict]]] = {
    "hex": {
        "improve": lambda program, seconds: grade_controller(
            ModularAdapter, program, seconds=seconds
        ),
        "mixed": lambda program, seconds: grade_controller(
            UnifiedAdapter, program, seconds=seconds
        ),
        "basic": lambda program, seconds: grade_direct(program, seconds=seconds),
    },
    "spherical": {
        "improve": lambda program, seconds: grade_spherical(
            ModularAdapter, program, seconds=seconds
        ),
        "mixed": lambda program, seconds: grade_spherical(
            UnifiedAdapter, program, seconds=seconds
        ),
        "basic": lambda program, seconds: grade_spherical(
            None, program, seconds=seconds
        ),
    },
}


@dataclass(frozen=True)
class Arm:
    benchmark: str
    name: str
    methods: tuple[str, ...]
    grade: Callable[[Any, float], dict]

    @property
    def package(self) -> Path:
        if self.benchmark == "hex":
            return REPO / f"problems/hex{HEX_NUM}_{self.name}"
        return REPO / f"problems/{self.benchmark}_{self.name}"

    @property
    def prompt(self) -> str:
        """The arm's own task_description.txt — the file the runs actually send."""
        return (self.package / "task_description.txt").read_text(encoding="utf-8")

    @property
    def initial_programs(self) -> Path:
        return self.package / "initial_programs"

    def seeds(self) -> list[Path]:
        return sorted(self.initial_programs.glob("seed*.py"))


ARMS = {
    benchmark: {
        name: Arm(benchmark, name, METHODS[name], grade)
        for name, grade in graders.items()
    }
    for benchmark, graders in GRADERS.items()
}


def load(path: Path):
    """The class a seed file's entrypoint() hands back."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.entrypoint()


def _entrypoint_class(tree: ast.Module) -> ast.ClassDef | None:
    """The class `entrypoint()` hands back. GigaEvo instantiates exactly this one, so
    it is the only class whose methods are the program's interface."""
    entrypoint = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "entrypoint"
        ),
        None,
    )
    if entrypoint is None:
        return None

    returned = {
        node.value.id
        for node in ast.walk(entrypoint)
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Name)
    }
    classes = {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }
    for name in returned:
        if name in classes:
            return classes[name]
    return None


def violations(source: str, arm: Arm) -> list[str]:
    """Every reason this source is not a usable seed for this arm. Empty means usable."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"does not parse: {exc}"]

    klass = _entrypoint_class(tree)
    if klass is None:
        return ["no entrypoint() returning a class defined in this module"]

    defined = {
        node.name
        for node in klass.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }

    return [
        f"{klass.name} does not define {m}()" for m in arm.methods if m not in defined
    ]
