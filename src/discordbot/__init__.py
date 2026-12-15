"""Package root: loads `.env` on import, and defines the console + file logging setup."""

import re
import sys
import stat
import time
from typing import TextIO, cast
from pathlib import Path
from datetime import datetime
import warnings
from importlib.metadata import version

import dotenv
import logfire

from discordbot.typings.config import load_bot_config

dotenv.load_dotenv()
_ANSI_ESCAPE = re.compile(pattern=r"\x1b\[[0-9;]*m")
__version__ = version(distribution_name="discordbot")


class _TeeStream:
    """A stream that writes to both a console and a file, stripping ANSI codes for the file."""

    def __init__(self, console: TextIO, file: TextIO) -> None:
        """Initialises the stream wrapper."""
        self._console = console
        self._file = file

    def write(self, data: str) -> int:
        """Writes `data` to both streams, flushes them, and returns `len(data)`."""
        self._console.write(data)
        self._file.write(_ANSI_ESCAPE.sub(repl="", string=data))
        self._console.flush()
        self._file.flush()
        return len(data)

    def flush(self) -> None:
        """Flushes both streams."""
        self._console.flush()
        self._file.flush()

    def isatty(self) -> bool:
        """Returns whether the console stream is attached to a TTY."""
        return self._console.isatty()


def _prune_expired_logs(
    log_dir: Path, retention_days: int, current_log: Path | None = None, now: float | None = None
) -> int:
    """Deletes regular `*.log` files directly under `log_dir` older than `retention_days` days.

    Returns the number of deleted files. When `retention_days <= 0`, returns `0` without
    touching disk. Per-file `OSError` failures are logged as warnings and skipped so startup
    never breaks.

    Args:
        log_dir (Path): Directory holding timestamped `*.log` files.
        retention_days (int): Age threshold in days; `<= 0` disables pruning.
        current_log (Path | None): Active log file path to exclude from deletion.
        now (float | None): Reference Unix timestamp in seconds; defaults to `time.time()`.
    """
    if retention_days <= 0:
        return 0

    seconds_per_day = 86400
    cutoff = (time.time() if now is None else now) - retention_days * seconds_per_day
    current_resolved: Path | None = None
    if current_log is not None:
        try:
            current_resolved = current_log.resolve()
        except OSError:
            current_resolved = current_log

    try:
        entries = [entry for entry in log_dir.iterdir() if entry.suffix == ".log"]
    except OSError as exc:
        logfire.warn(
            "Failed to scan log directory for expired logs", directory=str(log_dir), _exc_info=exc
        )
        return 0

    deleted = 0
    for entry in entries:
        try:
            entry_stat = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(entry_stat.st_mode):
                continue
            if current_resolved is not None and entry.resolve() == current_resolved:
                continue
            if entry_stat.st_mtime < cutoff:
                entry.unlink()
                deleted += 1
        except OSError as exc:
            logfire.warn("Failed to prune expired log file", filename=entry.name, _exc_info=exc)
    return deleted


def setup_logging() -> None:
    """Configures logfire logging to stdout and `./data/logs/<timestamp>.log`.

    Applies `[global.logging].level` (default `debug`) as the minimum console/file level,
    prunes expired log files per `[global.logging].retention_days`, and suppresses pydantic
    serializer warnings from Responses API payloads.
    """
    # LiteLLM forwards Responses API reasoning items that pydantic's union serializer does
    # not recognise, emitting a noisy UserWarning per reply while streaming works fine.
    warnings.filterwarnings(
        action="ignore", message=r"Pydantic serializer warnings:", category=UserWarning
    )
    started_at = datetime.now().strftime(format="%Y-%m-%d_%H-%M-%S")
    log_path = Path(f"./data/logs/{started_at}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open(mode="a", encoding="utf-8")
    logging_config = load_bot_config().global_config.logging
    logfire.configure(
        send_to_logfire=False,
        scrubbing=False,
        inspect_arguments=False,
        console=logfire.ConsoleOptions(
            colors="auto",
            span_style="show-parents",
            include_timestamps=True,
            verbose=True,
            min_log_level=logging_config.level,
            output=cast("TextIO", _TeeStream(console=sys.stdout, file=log_file)),
        ),
    )
    _prune_expired_logs(
        log_dir=log_path.parent, retention_days=logging_config.retention_days, current_log=log_path
    )
