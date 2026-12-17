"""Reaction emojis and footnote symbols for reply turns.

Single source of truth for the reply turn's vocabulary, kept separate from auto-expansion marks.
"""

from typing import Final

from discordbot.typings.emojis import (
    DONE_EMOJI,
    IMAGE_EMOJI,
    VIDEO_EMOJI,
    VOICE_EMOJI,
    ANSWER_EMOJI,
    FAILED_EMOJI,
    ROUTING_EMOJI,
    YOUTUBE_EMOJI,
)

# Marks a message that asked for nothing, beside the bare `?` reply.
EMPTY_PROMPT_EMOJI: Final[str] = "❓"
# No app emoji exists for music.
MUSIC_EMOJI: Final[str] = "🎵"

# Memory, schedule and restriction footnote symbols; utils/llm_transcript.py::USAGE_FOOTER_RE matches them too.
MEMORY_READ_EMOJI: Final[str] = "📖"
MEMORY_WRITE_EMOJI: Final[str] = "✏️"
MEMORY_FORGET_EMOJI: Final[str] = "🩹"
SCHEDULE_EMOJI: Final[str] = "⏰"
COOLDOWN_NOTE_EMOJI: Final[str] = "🧊"
AUTO_BAN_NOTE_EMOJI: Final[str] = "⛔"

__all__ = [
    "ANSWER_EMOJI",
    "AUTO_BAN_NOTE_EMOJI",
    "COOLDOWN_NOTE_EMOJI",
    "DONE_EMOJI",
    "EMPTY_PROMPT_EMOJI",
    "FAILED_EMOJI",
    "IMAGE_EMOJI",
    "MEMORY_FORGET_EMOJI",
    "MEMORY_READ_EMOJI",
    "MEMORY_WRITE_EMOJI",
    "MUSIC_EMOJI",
    "ROUTING_EMOJI",
    "SCHEDULE_EMOJI",
    "VIDEO_EMOJI",
    "VOICE_EMOJI",
    "YOUTUBE_EMOJI",
]
