"""ImprovEvolve arm of the matched HEX-23 study: generate_config / perturb / improve.

The grading lives in study.benchmarks.hex_grading, shared with the mixed and
basic arms. The only thing this file chooses is the adapter.
"""

from study.benchmarks.hex_grading import grade_controller
from study.common.adapters import ModularAdapter


def validate(program_class):
    return grade_controller(ModularAdapter, program_class)
