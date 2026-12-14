"""Held-out data access guard and protocol-lock precondition for runners."""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger

from study.common.errors import HeldoutAccessError, LockMismatchError
from study.protocol.build_lock import (
    DEFAULT_LOCK_REL,
    DEFAULT_REPO_ROOT,
    GitStateReader,
    read_git_state,
)
from study.protocol.check_lock import check_lock, load_lock, log_violations

ALLOW_HELDOUT_ENV = "ALLOW_HELDOUT"


def assert_heldout_allowed(what: str) -> None:
    if os.environ.get(ALLOW_HELDOUT_ENV) != "1":
        raise HeldoutAccessError(
            f"held-out access denied for {what!r}: set {ALLOW_HELDOUT_ENV}=1 to opt in"
        )
    logger.info(f"held-out access granted for {what!r} ({ALLOW_HELDOUT_ENV}=1)")


def require_lock(
    repo_root: Path | None = None,
    lock_path: Path | None = None,
    *,
    smoke: bool = False,
    git_state_reader: GitStateReader = read_git_state,
) -> dict:
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    path = lock_path or root / DEFAULT_LOCK_REL
    lock = load_lock(path)
    violations = check_lock(lock, root, smoke=smoke, git_state_reader=git_state_reader)
    log_violations(violations)
    errors = [v for v in violations if v.severity == "error"]
    if errors:
        raise LockMismatchError(
            "protocol lock verification failed: "
            + "; ".join(v.render() for v in errors)
        )
    return lock
