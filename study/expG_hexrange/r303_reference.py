"""Reference row for Exp G: the expF r303 general champion under Exp G protocol.

The frozen r303 file's module-level entrypoint(hex_num, seed) is a 250 s
self-driving deployment loop — not the class contract grade_holdout expects.
Its Improver class, however, matches the frozen Exp A improver contract
(constructor (hex_num, seed), generate_config/improve), so this wrapper
exposes it as entrypoint() -> class for grade_holdout.py --arm improve.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

R303 = (
    Path(__file__).resolve().parents[1]
    / "expF_hexgen"
    / "champions"
    / "r303"
    / "top_1_99401cd0-8c1.py"
)


def entrypoint():
    spec = importlib.util.spec_from_file_location("expf_r303", R303)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Improver
