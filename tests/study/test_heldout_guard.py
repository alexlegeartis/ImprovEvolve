from pathlib import Path

import pytest
import yaml

from study.common.errors import (
    HeldoutAccessError,
    LockError,
    LockMismatchError,
)
from study.common.heldout_guard import (
    ALLOW_HELDOUT_ENV,
    assert_heldout_allowed,
    require_lock,
)
from study.protocol.build_lock import GitState, build_lock, write_lock

CLEAN_GIT = GitState(sha="a" * 40, dirty=False)


def git_reader(state: GitState):
    return lambda repo_root: state


def make_locked_repo(tmp_path: Path) -> tuple[Path, Path]:
    manifest = {
        "protocol": {
            "version": "1.0.0",
            "status": "FROZEN",
            "environment_lockfile": "env.lock",
        },
        "benchmarks": {"spherical": {"development_split": "splits/dev.csv"}},
        "expert_hint_adaptation": {"hint_bank": None},
    }
    manifest_path = tmp_path / "experiment_manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8", newline="\n")
    (tmp_path / "env.lock").write_text("numpy==2.0.0\n", encoding="utf-8", newline="\n")
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "dev.csv").write_text("d,N\n8,669\n", encoding="utf-8", newline="\n")
    lock = build_lock(manifest_path, tmp_path, git_state_reader=git_reader(CLEAN_GIT))
    lock_path = tmp_path / "protocol_lock.json"
    write_lock(lock, lock_path)
    return tmp_path, lock_path


class TestAssertHeldoutAllowed:
    def test_denied_when_env_unset(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv(ALLOW_HELDOUT_ENV, raising=False)
        with pytest.raises(HeldoutAccessError, match="spherical_test76"):
            assert_heldout_allowed("spherical_test76")

    @pytest.mark.parametrize("value", ["0", "", "true", "yes", "2"])
    def test_denied_on_non_one_values(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ):
        monkeypatch.setenv(ALLOW_HELDOUT_ENV, value)
        with pytest.raises(HeldoutAccessError):
            assert_heldout_allowed("heldout split")

    def test_allowed_when_env_is_one(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv(ALLOW_HELDOUT_ENV, "1")
        assert_heldout_allowed("heldout split")


class TestRequireLock:
    def test_happy_path_returns_lock(self, tmp_path: Path):
        root, lock_path = make_locked_repo(tmp_path)
        lock = require_lock(root, lock_path, git_state_reader=git_reader(CLEAN_GIT))
        assert set(lock["files"]) == {
            "experiment_manifest.yaml",
            "env.lock",
            "splits/dev.csv",
        }

    def test_raises_on_tampered_file(self, tmp_path: Path):
        root, lock_path = make_locked_repo(tmp_path)
        (root / "splits" / "dev.csv").write_text("tampered\n", encoding="utf-8", newline="\n")
        with pytest.raises(LockMismatchError, match="splits/dev.csv"):
            require_lock(root, lock_path, git_state_reader=git_reader(CLEAN_GIT))

    def test_raises_on_git_drift_in_production(self, tmp_path: Path):
        root, lock_path = make_locked_repo(tmp_path)
        drifted = git_reader(GitState(sha="b" * 40, dirty=False))
        with pytest.raises(LockMismatchError, match="git_drift"):
            require_lock(root, lock_path, git_state_reader=drifted)

    def test_git_drift_tolerated_in_smoke(self, tmp_path: Path):
        root, lock_path = make_locked_repo(tmp_path)
        drifted = git_reader(GitState(sha="b" * 40, dirty=False))
        lock = require_lock(root, lock_path, smoke=True, git_state_reader=drifted)
        assert lock["git_sha"] == CLEAN_GIT.sha

    def test_missing_lock_raises_lock_error(self, tmp_path: Path):
        with pytest.raises(LockError, match="not found"):
            require_lock(tmp_path, tmp_path / "absent.json")
