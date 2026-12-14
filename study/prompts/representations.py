"""The interface spans that separate the three representations' prompts.

One source document per benchmark — the shipped ImprovEvolve task_description.txt,
the prompt the published numbers came from. Every other representation's prompt is
that file with a declared list of interface spans replaced:

  improve  the source, verbatim (no edits)
  mixed    one operator:  propose(input_config, intensity, seed=None)
  basic    one solver:    solve(instance, seed)

Everything here is interface text: how many methods the model implements and what
they are called. Nothing here touches the geometry, the target, the constraints, the
libraries, the failure modes, the time budget or the generalization requirement —
those come through byte-for-byte, and the tests prove it. Without that guarantee the
three-way comparison would be measuring prompt quality, not interface arity.

The bullet lists are quoted from the runbook's interface fragments so that every
benchmark describes a given operator in exactly the same words.
"""

from __future__ import annotations

import math

from study.prompts.render import TASK_DESCRIPTIONS, InterfaceEdit, render
from study.protocol.settings import best_known, evolution_instance

# The instance the published prompt was written for, and the target it names. These are
# the bytes on disk in problems/hexagon_improver/task_description.txt, not a preference.
PUBLISHED_N = 11

HEX_N = evolution_instance("hex")
# Floored, not rounded: a target must never be looser than the record. At n=11 this
# reproduces the shipped "$L \\le 3.92$" exactly, which is what makes the identity test
# below meaningful.
HEX_TARGET = math.floor(best_known("hex", HEX_N) * 100) / 100


def hex_instance_edits(n: int, target: float) -> list[InterfaceEdit]:
    """Retarget the published prompt from its instance to ours.

    Applied to all three arms identically, so the instance can never become a confound:
    the arms differ in their interface spans and in nothing else. At n=11 with the
    published target every replacement below equals its own source — the transformation
    is the identity — and `test_the_instance_edits_are_the_identity_at_n_11` pins that.
    It is the only evidence that these four spans are anchored where we think they are;
    a mis-anchored span would silently ship a prompt still asking for eleven hexagons.
    """
    return [
        InterfaceEdit(
            name="hex.instance.benchmark",
            source=f"**Specific Benchmark:** $N={PUBLISHED_N}$.",
            replacement=f"**Specific Benchmark:** $N={n}$.",
        ),
        InterfaceEdit(
            name="hex.instance.target",
            source=f"*Target for N={PUBLISHED_N}:* $L \\le 3.92$.",
            replacement=f"*Target for N={n}:* $L \\le {target:.2f}$.",
        ),
        InterfaceEdit(
            name="hex.instance.constructor",
            source=f"    def __init__(self, hex_num={PUBLISHED_N}, seed: int = 0):",
            replacement=f"    def __init__(self, hex_num={n}, seed: int = 0):",
        ),
        InterfaceEdit(
            name="hex.instance.wrong_shape",
            source=f"*   **Wrong Shapes:** Returning arrays of shape `({PUBLISHED_N + 1}, ...)` when `hex_num={PUBLISHED_N}`.",
            replacement=f"*   **Wrong Shapes:** Returning arrays of shape `({n + 1}, ...)` when `hex_num={n}`.",
        ),
    ]


# Every arm is bounded by one wall clock and nothing else, so every arm has to be TOLD
# that. The basic contract below has always said it — "the evaluator calls solve
# repeatedly within ONE total wall-clock budget" — while the improve and mixed prompts
# said nothing about a clock at all. That was not a harmless omission once Stage B
# became budget-bound: a program that does not know a call costs time cannot trade the
# cost of a move against its quality, which is the whole thing the modular interface is
# supposed to let a search do. Shared text, so it stays byte-identical across arms.
HEX_BUDGET_EDIT = InterfaceEdit(
    name="hex.protocol.evaluation_budget",
    source="**IMPLEMENTATION REQUIREMENTS**",
    replacement="""**EVALUATION BUDGET**
One evaluation gives your class ONE total wall-clock budget. The evaluator calls it repeatedly until that budget is spent, independently validates every configuration it hands back, and keeps the best valid one. Nothing else is rationed, so the cost of a call is a real cost: a cheap call buys more calls, and an expensive call has to earn its keep by being better. Time spent inside one call is time no other call can use.

**IMPLEMENTATION REQUIREMENTS**""",
)

MIXED_CONTRACT = """- If input_config is None, propose a starting configuration.
- Otherwise, return a candidate derived from the supplied incumbent.
- intensity controls the scale of the attempted basin transition.
- The method may internally initialize, perturb, locally optimize, or combine these operations.
- The outer evaluator independently validates every candidate and accepts only feasible improvements."""

BASIC_CONTRACT = """- Compute a complete configuration from scratch. There is no incumbent to build on.
- The evaluator calls solve repeatedly within ONE total wall-clock budget and keeps the best valid result. A single call may use all the time that remains.
- seed differs on every call. A different seed must explore a different solution, or the repeated calls all recompute one answer and the budget is wasted.
- The outer evaluator independently validates every candidate and accepts only feasible improvements."""


# The instance edits run first, so the span the interface edits look for is the class as
# it reads AFTER retargeting — hence hex_num={HEX_N}, not the published 11.
HEX_SOURCE_CLASS = f'''**Class Interface:**
You must implement the following class structure exactly:

```python
import numpy as np

class Improver:
    def __init__(self, hex_num={HEX_N}, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        # Initialize RNG or JAX keys here

    def improve(self, input_config: tuple[np.ndarray, np.ndarray], seed=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Refines an existing configuration.
        Must accept valid OR invalid inputs and push them toward validity and optimality.

        Args:
            input_config: Tuple (centers, angles)
            seed: Optional seed

        Returns:
            centers: np.ndarray of shape (hex_num, 2)
            angles: np.ndarray of shape (hex_num,) in radians [0, 2π)
        """
        pass

    def perturb(self, input_config: tuple[np.ndarray, np.ndarray], intensity: float, seed=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Applies DISCRETE or structural modifications to escape local optima.
        Since improve() handles continuous local search, perturb() must handle the "jumps" that improve() cannot do.

        Args:
            input_config: Tuple (centers, angles)
            intensity: Float (1e-3 to 1e3). Higher intensity = more drastic structural changes.

        Returns:
             tuple(centers, angles) - new perturbed configuration
        """
        pass

    def generate_config(self, seed=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Generates a valid starting configuration.

        Returns:
            centers: np.ndarray of shape (hex_num, 2)
            angles: np.ndarray of shape (hex_num,)
        """
        pass

def entrypoint():
    return Improver
```'''


HEX_MIXED_EDITS = [
    InterfaceEdit(
        name="hex.mixed.class_interface",
        source=HEX_SOURCE_CLASS,
        replacement=f'''**Class Interface:**
You must implement the following class structure exactly:

Implement a Python class with one method:

propose(input_config, intensity, seed=None)

{MIXED_CONTRACT}

```python
import numpy as np

class Proposer:
    def __init__(self, hex_num={HEX_N}, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        # Initialize RNG or JAX keys here

    def propose(self, input_config: tuple[np.ndarray, np.ndarray] | None, intensity: float, seed=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns a candidate configuration.
        If input_config is None, propose a starting configuration.
        Otherwise, return a candidate derived from the supplied incumbent.
        May internally initialize, perturb, locally optimize, or combine these.
        Must accept valid OR invalid inputs and push them toward validity and optimality.

        Args:
            input_config: Tuple (centers, angles), or None
            intensity: Float (1e-3 to 1e3). Higher intensity = more drastic structural changes.
            seed: Optional seed

        Returns:
            centers: np.ndarray of shape (hex_num, 2)
            angles: np.ndarray of shape (hex_num,) in radians [0, 2π)
        """
        pass

def entrypoint():
    return Proposer
```''',
    ),
]


HEX_BASIC_EDITS = [
    InterfaceEdit(
        name="hex.basic.class_interface",
        source=HEX_SOURCE_CLASS,
        replacement=f'''**Class Interface:**
You must implement the following class structure exactly:

Implement a Python class with one method:

solve(hex_num, seed)

{BASIC_CONTRACT}

```python
import numpy as np

class Solver:
    def __init__(self, hex_num={HEX_N}, seed: int = 0):
        self.hex_num = hex_num
        self.seed = seed
        # Initialize RNG or JAX keys here

    def solve(self, hex_num: int, seed=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes a complete configuration from scratch.

        Args:
            hex_num: number of unit hexagons to place
            seed: differs on every call. A different seed must explore a different
                  solution — a hardcoded seed makes every call return one answer.

        Returns:
            centers: np.ndarray of shape (hex_num, 2)
            angles: np.ndarray of shape (hex_num,) in radians [0, 2π)
        """
        pass

def entrypoint():
    return Solver
```''',
    ),
    InterfaceEdit(
        name="hex.basic.failure_mode",
        source="*   **Invalid Output:** Hexagons overlapping or protruding outside the boundary in the final result.",
        replacement="""*   **Invalid Output:** Hexagons overlapping or protruding outside the boundary in the final result.
*   **Seed-Blind Solver:** Hardcoding a fixed RNG seed (e.g. `np.random.seed(42)`) so that every call returns the identical configuration. The evaluator calls solve repeatedly; identical answers waste the entire budget.""",
    ),
]


SPHERICAL_MIXED_EDITS = [
    InterfaceEdit(
        name="spherical.mixed.regime",
        source="measures how much improve() and perturb() lower mu",
        replacement="measures how much propose() lowers mu",
    ),
    InterfaceEdit(
        name="spherical.mixed.grader_protocol",
        source="""- improve(current): accept the result if it lowers mu
- then R rounds of B steps:
    perturb(current, intensity) -> improve(result) -> accept only if it lowers mu
  intensity sweeps high to low across each round (geometric schedule)
  acceptance is monotone: mu can only decrease; ties accepted, regressions discarded
- per-config score = relative reduction of mu vs the baseline, clamped at zero
A raised exception costs only that one call (improve in stage A, or that one
perturb->improve pair in stage B). The run aborts only if no configuration ever
returns a valid array.""",
        replacement="""- propose(current, intensity=0): accept the result if it lowers mu
- then R rounds of B steps:
    propose(current, intensity) -> accept only if it lowers mu
  intensity sweeps high to low across each round (geometric schedule)
  acceptance is monotone: mu can only decrease; ties accepted, regressions discarded
- per-config score = relative reduction of mu vs the baseline, clamped at zero
A raised exception costs only that one call (that one propose call). The run
aborts only if no configuration ever returns a valid array.""",
    ),
    InterfaceEdit(
        name="spherical.mixed.depth_advice",
        source="restarts, finer convergence, and more perturb->improve rounds all push mu lower.",
        replacement="restarts, finer convergence, and more propose rounds all push mu lower.",
    ),
    InterfaceEdit(
        name="spherical.mixed.anytime",
        source="The grader keeps the best configuration any completed improve()/perturb() call",
        replacement="The grader keeps the best configuration any completed propose() call",
    ),
    InterfaceEdit(
        name="spherical.mixed.required_class",
        source="""class Improver:
    def __init__(self, n: int, d: int, seed: int = 0): ...
    def generate_config(self, seed=None) -> np.ndarray: ...      # (n, d) unit-norm; interface only
    def improve(self, points: np.ndarray, seed=None) -> np.ndarray: ...
    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray: ...

def entrypoint():
    return Improver

- improve: refine a configuration toward lower mu; return (n, d) unit-norm.
- perturb: structured escape from a local optimum, scaled by intensity in [0, 1];
  return (n, d) unit-norm. Larger intensity means a larger structural move.
- generate_config is part of the interface; the grader warm-starts from the
  best-known config, not from generate_config.""",
        replacement=f"""class Proposer:
    def __init__(self, n: int, d: int, seed: int = 0): ...
    def propose(self, input_config, intensity: float, seed=None) -> np.ndarray: ...

def entrypoint():
    return Proposer

Implement a Python class with one method:

propose(input_config, intensity, seed=None)

{MIXED_CONTRACT}
- Return (n, d) unit-norm. The grader warm-starts from the best-known config, so
  input_config is normally that config rather than None.""",
    ),
]


# Spherical never cold-starts: the grader seeds every evaluation with the best-known
# config and floors the score at that baseline. So the hex BASIC_CONTRACT ("from scratch,
# there is no incumbent to build on") cannot be reused here — a from-scratch solver would
# score exactly zero on every instance in every replicate, and the arm would be
# unmeasurable rather than merely weak. The direct program is therefore warm-started like
# the other two, and what remains different is the only thing we want to vary: who runs
# the outer search loop. Here the program does; for mixed and improve, the controller does.
SPHERICAL_BASIC_CONTRACT = """- You receive the best-known configuration. Return one with lower mu.
- The evaluator calls solve repeatedly within ONE total wall-clock budget and keeps the best valid result. A single call may use all the time that remains.
- seed differs on every call. A different seed must explore a different solution, or the repeated calls all recompute one answer and the budget is wasted.
- There is no separate perturb operator and no intensity schedule. Any escape from a local optimum has to happen inside solve. State kept on self persists across calls, so managing your own search is your job.
- The outer evaluator independently validates every candidate and accepts only feasible improvements."""


SPHERICAL_BASIC_EDITS = [
    InterfaceEdit(
        name="spherical.basic.regime",
        source="measures how much improve() and perturb() lower mu",
        replacement="measures how much solve() lowers mu",
    ),
    InterfaceEdit(
        name="spherical.basic.grader_protocol",
        source="""- improve(current): accept the result if it lowers mu
- then R rounds of B steps:
    perturb(current, intensity) -> improve(result) -> accept only if it lowers mu
  intensity sweeps high to low across each round (geometric schedule)
  acceptance is monotone: mu can only decrease; ties accepted, regressions discarded
- per-config score = relative reduction of mu vs the baseline, clamped at zero
A raised exception costs only that one call (improve in stage A, or that one
perturb->improve pair in stage B). The run aborts only if no configuration ever
returns a valid array.""",
        replacement="""- solve(current) is called repeatedly until the total wall-clock budget is spent
  each returned configuration is accepted only if it lowers mu
  acceptance is monotone: mu can only decrease; ties accepted, regressions discarded
- per-config score = relative reduction of mu vs the baseline, clamped at zero
A raised exception costs only that one call (that one solve call). The run aborts
only if no configuration ever returns a valid array.""",
    ),
    InterfaceEdit(
        name="spherical.basic.depth_advice",
        source="restarts, finer convergence, and more perturb->improve rounds all push mu lower.",
        replacement="restarts, finer convergence, and deeper search inside each solve call all push mu lower.",
    ),
    InterfaceEdit(
        name="spherical.basic.anytime",
        source="The grader keeps the best configuration any completed improve()/perturb() call",
        replacement="The grader keeps the best configuration any completed solve() call",
    ),
    InterfaceEdit(
        name="spherical.basic.required_class",
        source="""class Improver:
    def __init__(self, n: int, d: int, seed: int = 0): ...
    def generate_config(self, seed=None) -> np.ndarray: ...      # (n, d) unit-norm; interface only
    def improve(self, points: np.ndarray, seed=None) -> np.ndarray: ...
    def perturb(self, points: np.ndarray, intensity: float, seed=None) -> np.ndarray: ...

def entrypoint():
    return Improver

- improve: refine a configuration toward lower mu; return (n, d) unit-norm.
- perturb: structured escape from a local optimum, scaled by intensity in [0, 1];
  return (n, d) unit-norm. Larger intensity means a larger structural move.
- generate_config is part of the interface; the grader warm-starts from the
  best-known config, not from generate_config.""",
        replacement=f"""class Solver:
    def __init__(self, n: int, d: int, seed: int = 0): ...
    def solve(self, points: np.ndarray, seed=None) -> np.ndarray: ...

def entrypoint():
    return Solver

Implement a Python class with one method:

solve(points, seed=None)

{SPHERICAL_BASIC_CONTRACT}
- Return (n, d) unit-norm.""",
    ),
    # The search advice itself (active set, LogSumExp, tangent steps) stays byte-identical
    # across all three arms — it is domain knowledge, not interface. Only the trailing
    # clause is retargeted, because it names a parameter this arm does not receive.
    InterfaceEdit(
        name="spherical.basic.orchestration",
        source="orchestrate these by intensity.",
        replacement="orchestrate these yourself, across and within repeated solve calls.",
    ),
]


# ACI's improve prompt was authored for this study (problems/aci_improve), not inherited
# from a published run, so unlike hex it needs no instance retarget and states its own
# evaluation budget inline -- SHARED_EDITS["aci"] is empty and the class-interface block
# is the ONE span that differs across arms. n=50000 is written directly into the source,
# so the span below matches the file byte-for-byte with no f-string retarget (contrast
# HEX_SOURCE_CLASS, whose hex_num is substituted to the retargeted instance first).
ACI_SOURCE_CLASS = '''**Class Interface:**
You must implement the following class structure exactly:

```python
import numpy as np

class Improver:
    def __init__(self, n=50000, seed: int = 0):
        self.n = n
        self.seed = seed
        # Initialize RNG or JAX keys here

    def improve(self, input_config: np.ndarray, seed=None) -> np.ndarray:
        """
        Refines an existing array f toward higher C.
        Must accept valid OR invalid inputs and push them toward validity and optimality.

        Args:
            input_config: np.ndarray of shape (n,) -- the current f
            seed: Optional seed

        Returns:
            f: np.ndarray of shape (n,), entrywise non-negative
        """
        pass

    def perturb(self, input_config: np.ndarray, intensity: float, seed=None) -> np.ndarray:
        """
        Applies DISCRETE or structural modifications to escape local optima.
        Since improve() handles continuous local search, perturb() must handle the "jumps" that improve() cannot do.

        Args:
            input_config: np.ndarray of shape (n,) -- the current f
            intensity: Float in (0, 1]. Higher intensity = a larger move, as a fraction of the current scale of f.

        Returns:
            f: np.ndarray of shape (n,), entrywise non-negative
        """
        pass

    def generate_config(self, seed=None) -> np.ndarray:
        """
        Builds a valid starting array f from scratch.

        Returns:
            f: np.ndarray of shape (n,), entrywise non-negative
        """
        pass

def entrypoint():
    return Improver
```'''


ACI_MIXED_EDITS = [
    InterfaceEdit(
        name="aci.mixed.class_interface",
        source=ACI_SOURCE_CLASS,
        replacement=f'''**Class Interface:**
You must implement the following class structure exactly:

Implement a Python class with one method:

propose(input_config, intensity, seed=None)

{MIXED_CONTRACT}

```python
import numpy as np

class Proposer:
    def __init__(self, n=50000, seed: int = 0):
        self.n = n
        self.seed = seed
        # Initialize RNG or JAX keys here

    def propose(self, input_config: np.ndarray | None, intensity: float, seed=None) -> np.ndarray:
        """
        Returns a candidate array f.
        If input_config is None, propose a starting array from scratch.
        Otherwise, return a candidate derived from the supplied incumbent.
        May internally initialize, perturb, locally optimize, or combine these.
        Must accept valid OR invalid inputs and push them toward validity and optimality.

        Args:
            input_config: np.ndarray of shape (n,), or None
            intensity: Float in (0, 1]. Higher intensity = a larger move, as a fraction of the current scale of f.
            seed: Optional seed

        Returns:
            f: np.ndarray of shape (n,), entrywise non-negative
        """
        pass

def entrypoint():
    return Proposer
```''',
    ),
]


ACI_BASIC_EDITS = [
    InterfaceEdit(
        name="aci.basic.class_interface",
        source=ACI_SOURCE_CLASS,
        replacement=f'''**Class Interface:**
You must implement the following class structure exactly:

Implement a Python class with one method:

solve(n, seed)

{BASIC_CONTRACT}

```python
import numpy as np

class Solver:
    def __init__(self, n=50000, seed: int = 0):
        self.n = n
        self.seed = seed
        # Initialize RNG or JAX keys here

    def solve(self, n: int, seed=None) -> np.ndarray:
        """
        Computes a complete array f from scratch.

        Args:
            n: grid resolution -- the length of the array f to return
            seed: differs on every call. A different seed must explore a different
                  solution -- a hardcoded seed makes every call return one answer.

        Returns:
            f: np.ndarray of shape (n,), entrywise non-negative
        """
        pass

def entrypoint():
    return Solver
```''',
    ),
]


# `improve` is the source document, so it carries no INTERFACE edits.
EDITS = {
    "hex": {"improve": [], "mixed": HEX_MIXED_EDITS, "basic": HEX_BASIC_EDITS},
    "spherical": {
        "improve": [],
        "mixed": SPHERICAL_MIXED_EDITS,
        "basic": SPHERICAL_BASIC_EDITS,
    },
    "aci": {"improve": [], "mixed": ACI_MIXED_EDITS, "basic": ACI_BASIC_EDITS},
}

# Applied to every arm identically, before any interface edit. Anything here is shared
# text by construction and so can never be the thing that separates the arms.
SHARED_EDITS = {
    "hex": [*hex_instance_edits(HEX_N, HEX_TARGET), HEX_BUDGET_EDIT],
    "spherical": [],
    # ACI states its instance and budget in the source itself, so there is nothing to
    # retarget: every arm shares the whole document except the one class-interface span.
    "aci": [],
}


def source_prompt(benchmark: str) -> str:
    """The prompt exactly as it was shipped — the one the published numbers used.

    Never edited on disk: it is the provenance anchor. Retargeting it to another
    instance is a declared transformation (SHARED_EDITS), not a hand edit to this file.

    The encoding is stated rather than inherited from the locale. The hexagon prompt
    contains a pi; read under a legacy codepage it arrives as mojibake, every declared
    span then matches zero times, and the derivation fails on a machine whose only
    fault is not defaulting to UTF-8.
    """
    return TASK_DESCRIPTIONS[benchmark].read_text(encoding="utf-8")


def arm_source(benchmark: str) -> str:
    """What all three arms have in common: the published prompt, retargeted to the
    manifest's instance and told about the wall clock.

    This — not the shipped file — is the baseline the byte-identical guarantee is
    stated against, because every arm's prompt is this text with its interface spans
    swapped out.
    """
    return render(source_prompt(benchmark), SHARED_EDITS[benchmark])


def prompt(benchmark: str, representation: str) -> str:
    return render(arm_source(benchmark), EDITS[benchmark][representation])
