"""Transfer ImprovEvolve's hexagon improver initials to the direct-packing task.

Mechanical, rerunnable transfer: each problems/hexagon_improver/initial_programs/
gemini{1..5}.py (the paper's Gemini-3-Pro seeds, contract: class Improver +
`def entrypoint(): return Improver`) is copied VERBATIM and an adapter appended
that (a) captures the class, (b) redefines `entrypoint(hex_num, seed)` to the
direct single-call contract: time-guarded best-of-restarts over
generate_config -> improve, keeping the best configuration that passes a
self-contained SAT overlap check, (c) falls back to a spaced row layout that is
valid for every N by construction. Content parity with the ImprovEvolve arm is
the point: the entire improver machinery (including perturb) rides along for
the mutation LLM to exploit.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE_DIR = REPO / "problems" / "hexagon_improver" / "initial_programs"
TARGET_DIR = REPO / "problems" / "hexagon_pack_general" / "initial_programs"

ADAPTER = '''

# =============================================================================
# DIRECT-INTERFACE ADAPTER (seed transferred from an ImprovEvolve initial).
# The Improver machinery above is unchanged. entrypoint() below replaces the
# class-returning entrypoint with the direct contract: one call spends its
# wall-clock budget on restarts of generate_config -> improve and returns the
# best configuration that passes the self-contained overlap check below.
# Falls back to a spaced row, which is valid for every hex_num by construction.
_DIRECT_IMPROVER_CLS = entrypoint()
_DIRECT_TIME_BUDGET_S = 240.0  # stay under the 300 s evaluation timeout
_DIRECT_MAX_RESTARTS = 64
_DIRECT_SAFETY_MARGIN = 1e-7


def _direct_vertices(centers, angles):
    offsets = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    theta = np.asarray(angles, dtype=float)[:, None] + offsets[None, :]
    return np.asarray(centers, dtype=float)[:, None, :] + np.stack(
        [np.cos(theta), np.sin(theta)], axis=-1
    )


def _direct_any_overlap(centers, angles):
    """Pairwise SAT on the 3+3 face normals; conservative by _DIRECT_SAFETY_MARGIN."""
    n = len(centers)
    verts = _direct_vertices(centers, angles)
    normal_offsets = np.array([np.pi / 6.0, np.pi / 2.0, 5.0 * np.pi / 6.0])
    theta = np.asarray(angles, dtype=float)[:, None] + normal_offsets[None, :]
    normals = np.stack([np.cos(theta), np.sin(theta)], axis=-1)  # (n, 3, 2)
    centers = np.asarray(centers, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(centers[i] - centers[j])) >= 2.0:
                continue  # circumradius 1 each: distance >= 2 cannot overlap
            axes = np.concatenate([normals[i], normals[j]], axis=0)
            pi_ = verts[i] @ axes.T
            pj_ = verts[j] @ axes.T
            gap = np.maximum(
                pi_.min(axis=0) - pj_.max(axis=0), pj_.min(axis=0) - pi_.max(axis=0)
            )
            if gap.max() < _DIRECT_SAFETY_MARGIN:
                return True
    return False


def _direct_outer_side(centers, angles):
    verts = _direct_vertices(centers, angles).reshape(-1, 2)
    proj = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + np.pi / 6.0
    dirs = np.stack([np.cos(proj), np.sin(proj)], axis=-1)
    return 2.0 * float(np.max(np.abs(verts @ dirs.T))) / np.sqrt(3.0)


def _direct_fallback(hex_num):
    centers = np.stack(
        [2.0000001 * np.arange(hex_num, dtype=float), np.zeros(hex_num)], axis=-1
    )
    return centers, np.zeros(hex_num)


def _direct_clean(config, hex_num):
    centers = np.asarray(config[0], dtype=float)
    angles = np.asarray(config[1], dtype=float).reshape(-1)
    if centers.shape != (hex_num, 2) or angles.shape != (hex_num,):
        return None
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(angles))):
        return None
    return centers, np.mod(angles, 2.0 * np.pi)


def entrypoint(hex_num: int = 11, seed: int = 0):
    import time

    started = time.monotonic()
    improver = _DIRECT_IMPROVER_CLS(hex_num=hex_num, seed=seed)
    best = None
    best_side = float("inf")
    for attempt in range(_DIRECT_MAX_RESTARTS):
        restart_seed = int(seed) + 9973 * attempt
        try:
            config = improver.generate_config(seed=restart_seed)
            config = improver.improve(config, seed=restart_seed)
            cleaned = _direct_clean(config, hex_num)
            if cleaned is not None and not _direct_any_overlap(*cleaned):
                side = _direct_outer_side(*cleaned)
                if side < best_side:
                    best, best_side = cleaned, side
        except Exception:
            pass
        if time.monotonic() - started > _DIRECT_TIME_BUDGET_S:
            break
    return best if best is not None else _direct_fallback(hex_num)
'''


def main() -> int:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    sources = sorted(SOURCE_DIR.glob("gemini*.py"))
    if len(sources) != 5:
        raise SystemExit(f"expected 5 improver initials, found {len(sources)}")
    for src in sources:
        body = src.read_text(encoding="utf-8")
        if body.count("def entrypoint") != 1 or "class Improver" not in body:
            raise SystemExit(f"{src.name}: unexpected structure, refusing to transfer")
        target = TARGET_DIR / f"{src.stem}_direct.py"
        target.write_text(body.rstrip() + "\n" + ADAPTER, encoding="utf-8", newline="\n")
        print(f"{src.name} -> {target.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
