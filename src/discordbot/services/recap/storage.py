"""Atomic on-disk storage for rendered annual recap PNG cards and metadata.

Stores artifacts strictly outside `data/memories/` under:
- `<root_dir>/users/<user_id>/<year>/meta.json` and `card_01.png` .. `card_0N.png`
- `<root_dir>/guilds/<guild_id>/<year>/meta.json` and `card_01.png` .. `card_0N.png`
"""

import os
import re
from pathlib import Path
import secrets
from collections.abc import Sequence

import logfire
from pydantic import Field, BaseModel, ValidationError

from discordbot.typings.config import load_bot_config
from discordbot.services.recap.models import RecapMeta, RecapScopeType

_CARD_FILENAME_RE = re.compile(pattern=r"^card_(\d{2})\.png$")


def _default_recap_root() -> Path:
    """Returns the configured `[global.recap].directory` path."""
    return Path(load_bot_config().global_config.recap.directory)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Writes `data` to a sibling temp file and atomically replaces `path`."""
    temp_path = path.with_name(name=f".{path.name}.{secrets.token_hex(nbytes=6)}.tmp")
    try:
        temp_path.write_bytes(data=data)
        os.replace(src=temp_path, dst=path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


class RecapStorage(BaseModel):
    """Manages atomic reads and writes of rendered recap cards and `meta.json`."""

    root_dir: Path = Field(
        default_factory=_default_recap_root,
        description="Root directory storing `users/<id>/<year>/` and `guilds/<id>/<year>/` bundles.",
    )

    def _scope_root(self, scope_type: RecapScopeType, scope_id: int) -> Path:
        """Returns the scope root directory after validating numeric `scope_id`."""
        if scope_id < 1:
            raise ValueError(f"scope_id must be a positive integer, got {scope_id}")
        bucket = "users" if scope_type == "user" else "guilds"
        return self.root_dir / bucket / str(scope_id)

    def bundle_dir(self, scope_type: RecapScopeType, scope_id: int, year: int) -> Path:
        """Returns the directory path for one `(scope_type, scope_id, year)` recap bundle."""
        if year < 2000 or year > 9999:
            raise ValueError(f"year must be a 4-digit year >= 2000, got {year}")
        return self._scope_root(scope_type=scope_type, scope_id=scope_id) / str(year)

    def save_recap(  # noqa: PLR0913 -- explicit scope, metadata, cards, and optional share card
        self,
        scope_type: RecapScopeType,
        scope_id: int,
        year: int,
        meta: RecapMeta,
        cards: Sequence[bytes],
        share_card: bytes | None = None,
    ) -> list[Path]:
        """Atomically writes `card_01.png`..`card_0N.png`, optional `share_card.png`, and `meta.json`.

        Args:
            scope_type (RecapScopeType): Target scope (`'user'` or `'guild'`).
            scope_id (int): Discord user ID or guild ID.
            year (int): Target calendar year.
            meta (RecapMeta): Metadata snapshot written last so partial bundles stay invisible.
            cards (Sequence[bytes]): Ordered PNG card payloads.
            share_card (bytes | None): Optional consolidated 5-in-1 `share_card.png` payload.
        """
        if not cards:
            raise ValueError("cards must not be empty")
        target_dir = self.bundle_dir(scope_type=scope_type, scope_id=scope_id, year=year)
        target_dir.mkdir(parents=True, exist_ok=True)

        written_paths: list[Path] = []
        written_names: set[str] = set()
        for index, card_bytes in enumerate(cards, start=1):
            filename = f"card_{index:02d}.png"
            card_path = target_dir / filename
            _atomic_write_bytes(path=card_path, data=card_bytes)
            written_paths.append(card_path)
            written_names.add(filename)

        # Clean any stale card files from an earlier render with more pages.
        for existing in target_dir.iterdir():
            if (
                existing.is_file()
                and _CARD_FILENAME_RE.match(existing.name)
                and existing.name not in written_names
            ):
                existing.unlink(missing_ok=True)

        share_path = target_dir / "share_card.png"
        if share_card is not None:
            _atomic_write_bytes(path=share_path, data=share_card)
        else:
            share_path.unlink(missing_ok=True)

        meta_path = target_dir / "meta.json"
        _atomic_write_bytes(
            path=meta_path, data=meta.model_dump_json(indent=2).encode(encoding="utf-8")
        )
        return written_paths

    def load_share_card_path(
        self, scope_type: RecapScopeType, scope_id: int, year: int
    ) -> Path | None:
        """Returns the path to `share_card.png` for a saved recap, or None when absent."""
        share_path = (
            self.bundle_dir(scope_type=scope_type, scope_id=scope_id, year=year) / "share_card.png"
        )
        return share_path if share_path.is_file() else None

    def load_card_paths(self, scope_type: RecapScopeType, scope_id: int, year: int) -> list[Path]:
        """Returns sorted `card_XX.png` paths for a saved recap, or `[]` when absent."""
        target_dir = self.bundle_dir(scope_type=scope_type, scope_id=scope_id, year=year)
        if not target_dir.is_dir():
            return []
        matched: list[tuple[int, Path]] = []
        for entry in target_dir.iterdir():
            if not entry.is_file():
                continue
            match = _CARD_FILENAME_RE.match(entry.name)
            if match is not None:
                matched.append((int(match.group(1)), entry))
        matched.sort(key=lambda item: item[0])
        return [path for _, path in matched]

    def load_meta(self, scope_type: RecapScopeType, scope_id: int, year: int) -> RecapMeta | None:
        """Loads and validates `meta.json` for a saved recap, returning None if missing or corrupt."""
        meta_path = (
            self.bundle_dir(scope_type=scope_type, scope_id=scope_id, year=year) / "meta.json"
        )
        if not meta_path.is_file():
            return None
        try:
            raw = meta_path.read_text(encoding="utf-8")
            return RecapMeta.model_validate_json(json_data=raw)
        except (OSError, ValidationError) as exc:
            logfire.warn(
                "Failed to load recap metadata",
                path=str(meta_path),
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None

    def list_saved_years(self, scope_type: RecapScopeType, scope_id: int) -> list[int]:
        """Returns all years with valid `meta.json` and at least one saved card, newest first."""
        scope_root = self._scope_root(scope_type=scope_type, scope_id=scope_id)
        if not scope_root.is_dir():
            return []
        years: list[int] = []
        for entry in scope_root.iterdir():
            if not entry.is_dir() or not entry.name.isascii() or not entry.name.isdigit():
                continue
            year = int(entry.name)
            if year < 2000 or year > 9999:
                continue
            if (entry / "meta.json").is_file() and self.load_card_paths(
                scope_type=scope_type, scope_id=scope_id, year=year
            ):
                years.append(year)
        years.sort(reverse=True)
        return years
