"""Build protocol_lock.json from the experiment manifest.

Usage:
    python -m study.protocol.build_lock [--manifest PATH] [--repo-root PATH]
                                              [--output PATH] [--smoke]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import sys

from loguru import logger
import yaml

from study.common.errors import (
    DirtyGitTreeError,
    GitError,
    ManifestError,
    MissingArtifactError,
    ProtocolError,
)
from study.common.hashing import sha256_file

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_REL = Path("study/protocol/experiment_manifest.yaml")
DEFAULT_LOCK_REL = Path("study/protocol/protocol_lock.json")
DEFAULT_HINT_BANK_REL = Path("study/hints/hint_bank.yaml")

_SPHERICAL_ARTIFACT_KEYS = ("benchmark_manifest", "catalogue_snapshot")


@dataclass(frozen=True)
class GitState:
    sha: str
    dirty: bool


GitStateReader = Callable[[Path], GitState]


def read_git_state(repo_root: Path) -> GitState:
    def run(*args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout.strip()

    return GitState(
        sha=run("rev-parse", "HEAD"),
        dirty=bool(run("status", "--porcelain")),
    )


def load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        raise ManifestError(f"manifest not found: {manifest_path}")
    loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ManifestError(f"manifest is not a mapping: {manifest_path}")
    return loaded


def find_required_placeholders(node: object, path: str = "") -> list[str]:
    if _is_placeholder(node):
        return [path or "<root>"]
    if isinstance(node, dict):
        return [
            hit
            for key, value in node.items()
            for hit in find_required_placeholders(
                value, f"{path}.{key}" if path else str(key)
            )
        ]
    if isinstance(node, list):
        return [
            hit
            for idx, value in enumerate(node)
            for hit in find_required_placeholders(value, f"{path}[{idx}]")
        ]
    return []


def _is_placeholder(value: object) -> bool:
    return isinstance(value, str) and "REQUIRED" in value


def _section(manifest: dict, *keys: str) -> dict:
    node: object = manifest
    for key in keys:
        if not isinstance(node, dict):
            return {}
        node = node.get(key)
    return node if isinstance(node, dict) else {}


def _is_real_path_value(value: object) -> bool:
    return isinstance(value, str) and bool(value) and not _is_placeholder(value)


@dataclass(frozen=True)
class Artifact:
    rel_path: str
    declared_at: str


def resolve_artifacts(
    manifest: dict, repo_root: Path
) -> tuple[list[Artifact], list[Artifact]]:
    """Returns (declared, optional): declared paths must exist in production;
    optional ones are locked only when present."""
    declared: list[Artifact] = []
    optional: list[Artifact] = []

    env_lock = _section(manifest, "protocol").get("environment_lockfile")
    if _is_real_path_value(env_lock):
        declared.append(Artifact(env_lock, "protocol.environment_lockfile"))

    locked = _section(manifest, "protocol").get("locked_files")
    for idx, entry in enumerate(locked if isinstance(locked, list) else []):
        if _is_real_path_value(entry):
            declared.append(Artifact(entry, f"protocol.locked_files[{idx}]"))

    hint_bank = _section(manifest, "expert_hint_adaptation").get("hint_bank")
    if _is_real_path_value(hint_bank):
        declared.append(Artifact(hint_bank, "expert_hint_adaptation.hint_bank"))
    elif (repo_root / DEFAULT_HINT_BANK_REL).is_file():
        optional.append(
            Artifact(DEFAULT_HINT_BANK_REL.as_posix(), "<default hint bank>")
        )

    spherical = _section(manifest, "benchmarks", "spherical")
    for key, value in spherical.items():
        is_artifact_key = key in _SPHERICAL_ARTIFACT_KEYS or key.endswith("_split")
        if is_artifact_key and _is_real_path_value(value):
            declared.append(Artifact(value, f"benchmarks.spherical.{key}"))

    return declared, optional


def _relativize(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def build_lock(
    manifest_path: Path,
    repo_root: Path,
    *,
    smoke: bool = False,
    git_state_reader: GitStateReader = read_git_state,
    now: Callable[[], datetime] | None = None,
) -> dict:
    manifest = load_manifest(manifest_path)
    bypassed: list[str] = []

    def refuse_or_bypass(condition: str, exc: ProtocolError) -> None:
        if not smoke:
            raise exc
        bypassed.append(condition)
        logger.warning(f"smoke mode bypassing [{condition}]: {exc}")

    try:
        git_state = git_state_reader(repo_root)
    except GitError as err:
        refuse_or_bypass("git_unavailable", err)
        git_state = GitState(sha="UNKNOWN", dirty=False)
    if git_state.dirty:
        refuse_or_bypass(
            "dirty_git_tree",
            DirtyGitTreeError(f"refusing to lock a dirty git tree at {repo_root}"),
        )

    status = _section(manifest, "protocol").get("status")
    if status != "FROZEN":
        refuse_or_bypass(
            f"manifest_status_{status}",
            ManifestError(f"manifest protocol.status must be FROZEN, got {status!r}"),
        )

    placeholders = find_required_placeholders(manifest)
    if placeholders:
        refuse_or_bypass(
            "required_placeholders",
            ManifestError(
                "REQUIRED placeholders remain in manifest: " + ", ".join(placeholders)
            ),
        )

    files: dict[str, str] = {
        _relativize(manifest_path, repo_root): sha256_file(manifest_path)
    }
    declared, optional = resolve_artifacts(manifest, repo_root)
    for artifact in declared:
        full = repo_root / artifact.rel_path
        if full.is_dir():
            for child in sorted(p for p in full.rglob("*") if p.is_file()):
                files[_relativize(child, repo_root)] = sha256_file(child)
            continue
        if not full.is_file():
            if not smoke:
                raise MissingArtifactError(
                    f"{artifact.rel_path} (declared at {artifact.declared_at}) is missing on disk"
                )
            logger.warning(
                f"smoke mode skipping missing artifact {artifact.rel_path} "
                f"(declared at {artifact.declared_at})"
            )
            continue
        files[artifact.rel_path] = sha256_file(full)
    for artifact in optional:
        files[artifact.rel_path] = sha256_file(repo_root / artifact.rel_path)

    timestamp = (now or (lambda: datetime.now(UTC)))()
    lock = {
        "protocol_version": _section(manifest, "protocol").get("version"),
        "git_sha": git_state.sha,
        "generated_utc": timestamp.isoformat(),
        "smoke": smoke,
        "files": files,
    }
    if smoke:
        lock["smoke_bypassed"] = bypassed
    return lock


def write_lock(lock: dict, lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    , newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate protocol_lock.json from the experiment manifest."
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="bypass production refusals (dirty tree, DRAFT status, placeholders); every bypass is logged",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    manifest_path = args.manifest or repo_root / DEFAULT_MANIFEST_REL
    output = args.output or repo_root / DEFAULT_LOCK_REL
    try:
        lock = build_lock(manifest_path, repo_root, smoke=args.smoke)
    except ProtocolError as err:
        logger.error(f"lock build refused: {err}")
        return 2
    write_lock(lock, output)
    logger.info(
        f"wrote {output} ({len(lock['files'])} files, git {lock['git_sha']}, smoke={lock['smoke']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
