"""Loader shim: lets the sweep's champion-directory scan pick up Generic-BH."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generic_bh_hex import entrypoint, load_params  # noqa: E402, F401

if not load_params().get("calibrated", False):
    raise RuntimeError(
        "generic_bh_hex.yaml has calibrated: false — "
        "run calibrate_generic_bh_hex.py to freeze a winner before sweeping bh"
    )
