from pathlib import Path

import pytest
import yaml

from study.common.errors import (
    DirtyGitTreeError,
    ManifestError,
    MissingArtifactError,
)
from study.common.hashing import sha256_file, sha256_text
from study.protocol.build_lock import GitState, build_lock, write_lock
from study.protocol.build_lock import main as build_main
from study.protocol.check_lock import check_lock, load_lock
from study.protocol.check_lock import main as check_main

CLEAN_GIT = GitState(sha="a" * 40, dirty=False)
DIRTY_GIT = GitState(sha="a" * 40, dirty=True)


def git_reader(state: GitState):
    return lambda repo_root: state


def make_repo(
    tmp_path: Path,
    *,
    status: str = "FROZEN",
    env_lockfile: str | None = "env.lock",
    placeholder: bool = False,
    create_split: bool = True,
    create_catalogue: bool = True,
    create_hint_bank: bool = True,
    locked_files: list[str] | None = None,
) -> tuple[Path, Path]:
    manifest = {
        "protocol": {
            "version": "1.0.0",
            "status": status,
            "environment_lockfile": env_lockfile,
            **({"locked_files": locked_files} if locked_files is not None else {}),
        },
        "benchmarks": {
            "spherical": {
                "development_split": "splits/dev.csv",
                "catalogue_snapshot": "catalogue/snapshot.json",
                "acceptance_abs_tolerance": "REQUIRED" if placeholder else 1e-9,
            }
        },
        "expert_hint_adaptation": {"hint_bank": "hints/hint_bank.yaml"},
    }
    manifest_path = tmp_path / "experiment_manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8", newline="\n")
    if env_lockfile:
        (tmp_path / env_lockfile).write_text("numpy==2.0.0\n", encoding="utf-8", newline="\n")
    if create_split:
        (tmp_path / "splits").mkdir(exist_ok=True)
        (tmp_path / "splits" / "dev.csv").write_text("d,N\n8,669\n", encoding="utf-8", newline="\n")
    if create_catalogue:
        (tmp_path / "catalogue").mkdir(exist_ok=True)
        (tmp_path / "catalogue" / "snapshot.json").write_text("{}\n", encoding="utf-8", newline="\n")
    if create_hint_bank:
        (tmp_path / "hints").mkdir(exist_ok=True)
        (tmp_path / "hints" / "hint_bank.yaml").write_text(
            "hints: []\n", encoding="utf-8"
        , newline="\n")
    return manifest_path, tmp_path


class TestHashing:
    def test_sha256_text_known_digest(self):
        assert (
            sha256_text("abc")
            == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

    def test_sha256_text_stable(self):
        assert sha256_text("payload") == sha256_text("payload")

    def test_sha256_file_matches_text(self, tmp_path: Path):
        target = tmp_path / "f.txt"
        target.write_text("abc", encoding="utf-8", newline="\n")
        assert sha256_file(target) == sha256_text("abc")


class TestBuildLock:
    def test_production_happy_path(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path)
        lock = build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))
        assert lock["git_sha"] == CLEAN_GIT.sha
        assert lock["protocol_version"] == "1.0.0"
        assert lock["smoke"] is False
        assert "smoke_bypassed" not in lock
        assert lock["files"]["experiment_manifest.yaml"] == sha256_file(manifest_path)
        assert lock["files"]["splits/dev.csv"] == sha256_file(root / "splits/dev.csv")
        assert lock["files"]["catalogue/snapshot.json"] == sha256_file(
            root / "catalogue/snapshot.json"
        )
        assert lock["files"]["hints/hint_bank.yaml"] == sha256_file(
            root / "hints/hint_bank.yaml"
        )
        assert lock["files"]["env.lock"] == sha256_file(root / "env.lock")

    def test_smoke_happy_path_records_bypasses(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, status="DRAFT", placeholder=True)
        lock = build_lock(
            manifest_path, root, smoke=True, git_state_reader=git_reader(DIRTY_GIT)
        )
        assert lock["smoke"] is True
        assert "dirty_git_tree" in lock["smoke_bypassed"]
        assert "manifest_status_DRAFT" in lock["smoke_bypassed"]
        assert "required_placeholders" in lock["smoke_bypassed"]
        assert lock["files"]["experiment_manifest.yaml"] == sha256_file(manifest_path)

    def test_locked_files_entry_is_hashed(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, locked_files=["prompts/task.txt"])
        (root / "prompts").mkdir()
        (root / "prompts" / "task.txt").write_text("solve it\n", encoding="utf-8", newline="\n")
        lock = build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))
        assert lock["files"]["prompts/task.txt"] == sha256_file(
            root / "prompts/task.txt"
        )

    def test_locked_files_directory_expands_recursively(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, locked_files=["prompts"])
        (root / "prompts" / "sub").mkdir(parents=True)
        (root / "prompts" / "a.txt").write_text("A", encoding="utf-8", newline="\n")
        (root / "prompts" / "sub" / "b.txt").write_text("B", encoding="utf-8", newline="\n")
        lock = build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))
        assert lock["files"]["prompts/a.txt"] == sha256_text("A")
        assert lock["files"]["prompts/sub/b.txt"] == sha256_text("B")

    def test_locked_files_missing_refused_in_production(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, locked_files=["prompts/gone.txt"])
        with pytest.raises(MissingArtifactError, match="prompts/gone.txt"):
            build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))

    def test_locked_files_missing_skipped_in_smoke(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, locked_files=["prompts/gone.txt"])
        lock = build_lock(
            manifest_path, root, smoke=True, git_state_reader=git_reader(CLEAN_GIT)
        )
        assert "prompts/gone.txt" not in lock["files"]

    def test_required_placeholder_refused_in_production(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, placeholder=True)
        with pytest.raises(ManifestError, match="REQUIRED placeholders"):
            build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))

    def test_unfrozen_status_refused_in_production(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, status="DRAFT")
        with pytest.raises(ManifestError, match="FROZEN"):
            build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))

    def test_dirty_tree_refused_in_production(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path)
        with pytest.raises(DirtyGitTreeError):
            build_lock(manifest_path, root, git_state_reader=git_reader(DIRTY_GIT))

    def test_missing_declared_artifact_refused_in_production(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, create_split=False)
        with pytest.raises(MissingArtifactError, match="splits/dev.csv"):
            build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))

    def test_missing_declared_artifact_skipped_in_smoke(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, create_split=False)
        lock = build_lock(
            manifest_path, root, smoke=True, git_state_reader=git_reader(CLEAN_GIT)
        )
        assert "splits/dev.csv" not in lock["files"]
        assert "catalogue/snapshot.json" in lock["files"]

    def test_missing_manifest_refused(self, tmp_path: Path):
        with pytest.raises(ManifestError, match="not found"):
            build_lock(
                tmp_path / "absent.yaml",
                tmp_path,
                git_state_reader=git_reader(CLEAN_GIT),
            )

    def test_deterministic_except_timestamp(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path)
        reader = git_reader(CLEAN_GIT)
        first = build_lock(manifest_path, root, git_state_reader=reader)
        second = build_lock(manifest_path, root, git_state_reader=reader)
        first.pop("generated_utc")
        second.pop("generated_utc")
        assert first == second


class TestCheckLock:
    def _built_lock(self, tmp_path: Path, **kwargs) -> tuple[dict, Path, Path]:
        manifest_path, root = make_repo(tmp_path, **kwargs)
        lock = build_lock(manifest_path, root, git_state_reader=git_reader(CLEAN_GIT))
        lock_path = root / "protocol_lock.json"
        write_lock(lock, lock_path)
        return load_lock(lock_path), root, lock_path

    def test_clean_state_has_no_violations(self, tmp_path: Path):
        lock, root, _ = self._built_lock(tmp_path)
        assert check_lock(lock, root, git_state_reader=git_reader(CLEAN_GIT)) == []

    def test_detects_hash_mismatch(self, tmp_path: Path):
        lock, root, _ = self._built_lock(tmp_path)
        (root / "splits" / "dev.csv").write_text("d,N\n9,999\n", encoding="utf-8", newline="\n")
        violations = check_lock(lock, root, git_state_reader=git_reader(CLEAN_GIT))
        assert [(v.kind, v.path, v.severity) for v in violations] == [
            ("hash_mismatch", "splits/dev.csv", "error")
        ]

    def test_detects_missing_file(self, tmp_path: Path):
        lock, root, _ = self._built_lock(tmp_path)
        (root / "env.lock").unlink()
        violations = check_lock(lock, root, git_state_reader=git_reader(CLEAN_GIT))
        assert [(v.kind, v.path, v.severity) for v in violations] == [
            ("missing_file", "env.lock", "error")
        ]

    def test_git_drift_is_error_in_production(self, tmp_path: Path):
        lock, root, _ = self._built_lock(tmp_path)
        drifted = git_reader(GitState(sha="b" * 40, dirty=False))
        violations = check_lock(lock, root, git_state_reader=drifted)
        assert [(v.kind, v.severity) for v in violations] == [("git_drift", "error")]

    def test_git_drift_is_warning_in_smoke(self, tmp_path: Path):
        lock, root, _ = self._built_lock(tmp_path)
        drifted = git_reader(GitState(sha="b" * 40, dirty=False))
        violations = check_lock(lock, root, smoke=True, git_state_reader=drifted)
        assert [(v.kind, v.severity) for v in violations] == [("git_drift", "warning")]


class TestCli:
    def test_build_then_check_smoke_roundtrip(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, status="DRAFT", placeholder=True)
        lock_path = root / "protocol_lock.json"
        build_args = [
            "--manifest",
            str(manifest_path),
            "--repo-root",
            str(root),
            "--output",
            str(lock_path),
        ]
        check_args = ["--lock", str(lock_path), "--repo-root", str(root)]

        assert build_main([*build_args, "--smoke"]) == 0
        assert check_main([*check_args, "--smoke"]) == 0

    def test_build_cli_refuses_in_production(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, status="DRAFT")
        assert (
            build_main(["--manifest", str(manifest_path), "--repo-root", str(root)])
            == 2
        )

    def test_check_cli_fails_on_tamper(self, tmp_path: Path):
        manifest_path, root = make_repo(tmp_path, status="DRAFT", placeholder=True)
        lock_path = root / "protocol_lock.json"
        args = [
            "--manifest",
            str(manifest_path),
            "--repo-root",
            str(root),
            "--output",
            str(lock_path),
        ]
        assert build_main([*args, "--smoke"]) == 0
        (root / "hints" / "hint_bank.yaml").write_text(
            "hints: [tampered]\n", encoding="utf-8"
        , newline="\n")
        assert (
            check_main(["--lock", str(lock_path), "--repo-root", str(root), "--smoke"])
            == 1
        )

    def test_check_cli_missing_lock(self, tmp_path: Path):
        assert (
            check_main(
                ["--lock", str(tmp_path / "absent.json"), "--repo-root", str(tmp_path)]
            )
            == 2
        )
