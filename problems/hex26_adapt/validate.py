"""Expert-hint adaptation study (manifest expert_hint block): HEX n=26 from p0.

Same grading as the main study, retargeted to n=26 after the 2026-07-16
+E-necessity audit killed the n=23 premise (study/expE/JOURNAL.md): n=26 is
one of two instances where a gap to the published +E value survives equal
clock. The candidate budget is the study's candidate_timeout_seconds
(study/protocol/experiment_manifest.yaml), set from the n=26 saturation
probe — every one of the four conditions runs at this identical budget, so the
override is a study constant, not a knob.
"""

from study.benchmarks.hex_grading import grade_controller
from study.common.adapters import ModularAdapter


def validate(program_class):
    return grade_controller(ModularAdapter, program_class, items=26, seconds=600)
