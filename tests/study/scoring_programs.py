"""Candidate programs whose quality is known in advance, so the score can be asserted.

Same transport as hostile_programs.py: the CLASS is pickled by value into a fresh
interpreter, so the module is registered for by-value pickling by the test that uses it.

Each one implements the unified interface (`propose`), which is enough to be driven by
UnifiedAdapter through the real controller. What they differ in is where they land
relative to Cohn — and that is the only thing the scoring tests are about.
"""

from __future__ import annotations

import numpy as np


class Echo:
    """Hands back the warm start unchanged. Lands EXACTLY on the baseline."""

    def __init__(self, n, d, seed):
        self.n, self.d = n, d

    def propose(self, input_config, intensity, seed=None):
        return np.asarray(input_config, dtype=np.float64)


class Worse:
    """Valid unit vectors, deliberately worse than Cohn: it rotates two points together
    until they nearly coincide, which drives mu up towards 1 without ever leaving the
    sphere. The verifier accepts it; it is simply a bad code."""

    def __init__(self, n, d, seed):
        self.n, self.d = n, d

    def propose(self, input_config, intensity, seed=None):
        points = np.asarray(input_config, dtype=np.float64).copy()
        points[1] = points[0]
        return points / np.linalg.norm(points, axis=1, keepdims=True)


class Silent:
    """Never returns anything the verifier will accept. Not a crash — a program that
    produces nothing, which is the case the score must not reward."""

    def __init__(self, n, d, seed):
        self.n, self.d = n, d

    def propose(self, input_config, intensity, seed=None):
        return np.zeros((self.n, self.d), dtype=np.float64)


# Longer than any budget the startup test grades under, so a harness that bills
# construction to the search budget cannot merely shorten this program's search — it
# leaves it none at all, and the difference is unmissable.
BUILD_SECONDS = 8.0


class SlowToBuild:
    """Expensive to CONSTRUCT and cheap to call, which is what a real candidate that
    imports JAX or SciPy looks like: the cost is paid once, in the worker, before the
    program computes anything. Behaves exactly like Echo once it is up.

    A sleep stands in for the import deliberately — importing a heavy library in a test
    would measure the machine's page cache rather than the harness's accounting.
    """

    def __init__(self, n, d, seed):
        import time

        self.n, self.d = n, d
        time.sleep(BUILD_SECONDS)

    def propose(self, input_config, intensity, seed=None):
        return np.asarray(input_config, dtype=np.float64)
