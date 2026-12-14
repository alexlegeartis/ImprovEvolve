"""Verify protocol_lock.json against the current repository state.

Usage:
    python -m study.protocol.check_lock [--lock PATH] [--repo-root PATH] [--smoke]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from loguru import logger

from study.common.errors import GitError, LockError
from study.common.hashing import sha256_file
from study.protocol.build_lock import (
    DEFAULT_LOCK_REL,
    DEFAULT_REPO_ROOT,
    GitStateReader,
    read_git_state,
)


@dataclass(frozen=True)
class Violation:
    kind: str
    path: str | None
    severity: str
    detail: str

    def render(self) -> str:
        return f"[{self.kind}] {self.path or '<git>'}: {self.detail}"


def load_lock(lock_path: Path) -> dict:
    if not lock_path.is_file():
        raise LockError(f"protocol lock not found: {lock_path}")
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise LockError(f"protocol lock is not valid JSON: {lock_path}: {err}") from err
    if not isinstance(lock, dict) or not isinstance(lock.get("files"), dict):
        raise LockError(f"protocol lock malformed, no 'files' mapping: {lock_path}")
    return lock


def check_lock(
    lock: dict,
    repo_root: Path,
    *,
    smoke: bool = False,
    git_state_reader: GitStateReader = read_git_state,
) -> list[Violation]:
    violations: list[Violation] = []
    for rel_path, expected in sorted(lock["files"].items()):
        full = repo_root / rel_path
        if not full.is_file():
            violations.append(
                Violation(
                    "missing_file",
                    rel_path,
                    "error",
                    f"locked file missing on disk (locked sha256 {expected})",
                )
            )
            continue
        actual = sha256_file(full)
        if actual != expected:
            violations.append(
                Violation(
                    "hash_mismatch",
                    rel_path,
                    "error",
                    f"sha256 {actual} != locked {expected}",
                )
            )

    git_severity = "warning" if smoke else "error"
    try:
        git_state = git_state_reader(repo_root)
    except GitError as err:
        violations.append(Violation("git_unavailable", None, git_severity, str(err)))
    else:
        if git_state.sha != lock.get("git_sha"):
            violations.append(
                Violation(
                    "git_drift",
                    None,
                    git_severity,
                    f"HEAD {git_state.sha} != locked {lock.get('git_sha')}",
                )
            )
    return violations


def log_violations(violations: list[Violation]) -> None:
    for violation in violations:
        if violation.severity == "error":
            logger.error(violation.render())
        else:
            logger.warning(violation.render())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recompute every hash in protocol_lock.json and report drift."
    )
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="downgrade git drift/unavailability to a warning",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    lock_path = args.lock or repo_root / DEFAULT_LOCK_REL
    try:
        lock = load_lock(lock_path)
    except LockError as err:
        logger.error(str(err))
        return 2

    violations = check_lock(lock, repo_root, smoke=args.smoke)
    log_violations(violations)
    errors = [v for v in violations if v.severity == "error"]
    if errors:
        logger.error(f"protocol lock check FAILED: {len(errors)} error(s)")
        return 1
    logger.info(
        f"protocol lock check OK ({len(lock['files'])} files, git {lock.get('git_sha')})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
