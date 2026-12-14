"""ImprovEvolve arm of the matched spherical study: generate_config / perturb / improve.

The grading lives in study.benchmarks.spherical_grading, shared with the mixed and
basic arms. The only thing this file chooses is the adapter.
"""

from study.benchmarks.spherical_grading import grade
from study.common.adapters import ModularAdapter


def validate(program_class):
    return grade(ModularAdapter, program_class)
