"""Unit tests for startup log-file retention pruning."""

import os
import time
from pathlib import Path
from collections.abc import Iterator

import pytest
import logfire

from discordbot import _TeeStream, setup_logging, _prune_expired_logs
from discordbot.typings.config import clear_bot_config_cache


def _touch_with_mtime(path: Path, mtime: float) -> Path:
    """Creates `path` and sets its access and modification timestamps to `mtime`."""
    path.write_text(data="log line\n", encoding="utf-8")
    os.utime(path=path, times=(mtime, mtime))
    return path


def test_prune_expired_logs_deletes_expired_and_keeps_boundary_and_recent(tmp_path: Path) -> None:
    """Files strictly older than the cutoff are deleted; exact-boundary and newer files stay."""
    now = 1_750_000_000.0
    retention_days = 14
    cutoff = now - retention_days * 86400

    expired = _touch_with_mtime(path=tmp_path / "expired.log", mtime=cutoff - 1)
    boundary = _touch_with_mtime(path=tmp_path / "boundary.log", mtime=cutoff)
    recent = _touch_with_mtime(path=tmp_path / "recent.log", mtime=cutoff + 60)

    deleted = _prune_expired_logs(log_dir=tmp_path, retention_days=retention_days, now=now)

    assert deleted == 1
    assert not expired.exists()
    assert boundary.exists()
    assert recent.exists()


def test_prune_expired_logs_protects_current_log_even_when_expired(tmp_path: Path) -> None:
    """The active `current_log` file is never deleted even if its mtime predates the cutoff."""
    now = 1_750_000_000.0
    old_mtime = now - 30 * 86400

    current = _touch_with_mtime(path=tmp_path / "current.log", mtime=old_mtime)
    other = _touch_with_mtime(path=tmp_path / "other.log", mtime=old_mtime)

    deleted = _prune_expired_logs(
        log_dir=tmp_path, retention_days=14, current_log=current, now=now
    )

    assert deleted == 1
    assert current.exists()
    assert not other.exists()


def test_prune_expired_logs_preserves_non_log_files_subdirs_and_symlinks(tmp_path: Path) -> None:
    """Only regular `*.log` files directly in `log_dir` are pruned."""
    now = 1_750_000_000.0
    old_mtime = now - 30 * 86400

    expired = _touch_with_mtime(path=tmp_path / "expired.log", mtime=old_mtime)
    non_log = _touch_with_mtime(path=tmp_path / "notes.txt", mtime=old_mtime)

    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    nested_log = _touch_with_mtime(path=nested_dir / "old.log", mtime=old_mtime)

    dir_named_log = tmp_path / "archive.log"
    dir_named_log.mkdir()
    os.utime(path=dir_named_log, times=(old_mtime, old_mtime))

    outside_target = _touch_with_mtime(path=tmp_path / "target.txt", mtime=old_mtime)
    symlink_log = tmp_path / "link.log"
    symlink_log.symlink_to(target=outside_target)

    deleted = _prune_expired_logs(log_dir=tmp_path, retention_days=14, now=now)

    assert deleted == 1
    assert not expired.exists()
    assert non_log.exists()
    assert nested_log.exists()
    assert dir_named_log.is_dir()
    assert symlink_log.is_symlink()
    assert outside_target.exists()


@pytest.mark.parametrize("retention_days", [0, -1])
def test_prune_expired_logs_disabled_returns_zero_without_touching_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retention_days: int
) -> None:
    """`retention_days <= 0` returns `0` immediately without scanning the directory."""

    def _forbid_iterdir(self: Path) -> Iterator[Path]:
        raise AssertionError(f"unexpected iterdir on {self}")

    monkeypatch.setattr(target=Path, name="iterdir", value=_forbid_iterdir)

    deleted = _prune_expired_logs(log_dir=tmp_path, retention_days=retention_days)

    assert deleted == 0


def test_prune_expired_logs_returns_zero_and_warns_on_directory_scan_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory-level `OSError` during `iterdir()` logs a warning and returns `0`."""
    warnings_logged: list[tuple[str, dict[str, object]]] = []

    def _fail_iterdir(self: Path) -> Iterator[Path]:
        raise PermissionError("unreadable log directory")

    def _record_warn(message: str, **kwargs: object) -> None:
        warnings_logged.append((message, kwargs))

    monkeypatch.setattr(target=Path, name="iterdir", value=_fail_iterdir)
    monkeypatch.setattr("discordbot.logfire.warn", _record_warn)

    deleted = _prune_expired_logs(log_dir=tmp_path, retention_days=14)

    assert deleted == 0
    assert len(warnings_logged) == 1
    assert warnings_logged[0][1]["directory"] == str(tmp_path)
    assert isinstance(warnings_logged[0][1]["_exc_info"], PermissionError)


def test_prune_expired_logs_continues_best_effort_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `OSError` while deleting one expired file does not stop pruning the remaining files."""
    now = 1_750_000_000.0
    old_mtime = now - 30 * 86400

    failing = _touch_with_mtime(path=tmp_path / "failing.log", mtime=old_mtime)
    succeeding = _touch_with_mtime(path=tmp_path / "succeeding.log", mtime=old_mtime)

    original_unlink = Path.unlink

    def _flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == failing:
            raise PermissionError("locked")
        original_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(target=Path, name="unlink", value=_flaky_unlink)

    deleted = _prune_expired_logs(log_dir=tmp_path, retention_days=14, now=now)

    assert deleted == 1
    assert failing.exists()
    assert not succeeding.exists()


def test_setup_logging_prunes_expired_logs_and_protects_active_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`setup_logging()` prunes expired logs and passes `current_log` so the active file stays."""
    monkeypatch.chdir(tmp_path)
    logs_dir = tmp_path / "data" / "logs"
    logs_dir.mkdir(parents=True)
    real_now = time.time()
    expired = _touch_with_mtime(
        path=logs_dir / "2000-01-01_00-00-00.log", mtime=real_now - 30 * 86400
    )
    # Advance the prune clock past retention so the newly opened active log also predates cutoff.
    monkeypatch.setattr("discordbot.time.time", lambda: real_now + 30 * 86400)

    configured_streams: list[_TeeStream] = []

    def _fake_configure(console: logfire.ConsoleOptions, **kwargs: object) -> None:
        del kwargs
        assert isinstance(console.output, _TeeStream)
        configured_streams.append(console.output)

    monkeypatch.setattr("discordbot.logfire.configure", _fake_configure)

    setup_logging()
    try:
        assert not expired.exists()
        remaining = list(logs_dir.glob(pattern="*.log"))
        assert len(remaining) == 1
    finally:
        for stream in configured_streams:
            stream._file.close()


def test_setup_logging_respects_config_retention_days_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bot_config_isolated: Path
) -> None:
    """`setup_logging()` reads `[global.logging].retention_days` from config (`0` disables pruning)."""
    bot_config_isolated.write_text(data="[global.logging]\nretention_days = 0\n", encoding="utf-8")
    clear_bot_config_cache()

    monkeypatch.chdir(tmp_path)
    logs_dir = tmp_path / "data" / "logs"
    logs_dir.mkdir(parents=True)
    expired = _touch_with_mtime(
        path=logs_dir / "2000-01-01_00-00-00.log", mtime=time.time() - 30 * 86400
    )

    configured_streams: list[_TeeStream] = []

    def _fake_configure(console: logfire.ConsoleOptions, **kwargs: object) -> None:
        del kwargs
        assert isinstance(console.output, _TeeStream)
        configured_streams.append(console.output)

    monkeypatch.setattr("discordbot.logfire.configure", _fake_configure)

    setup_logging()
    try:
        assert expired.exists()
    finally:
        for stream in configured_streams:
            stream._file.close()
