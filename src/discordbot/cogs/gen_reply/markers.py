"""Inline reply markers for spoken segments, media generation, research, memory, schedules, cooldowns, and reactions.

`<generate-voice>` strips only its tags and keeps inner text visible in the reply. Every other
marker (`<voice-style>`, `<generate-image>`, `<generate-music>`, `<generate-video>`,
`<deep-research>`, `<write-memory>`, `<forget-memory>`, `<write-server-memory>`, `<set-schedule>`,
`<stop-schedule>`, `<remove-schedule>`, `<cooldown>`, and `<react>`) is pulled in full from the
visible reply. Tags are hyphenated (or non-HTML) to avoid HTML, SVG, and SSML collisions.
"""

import re
from typing import Final
from functools import cached_property

from pydantic import Field, BaseModel, ConfigDict

# Voice clip + 9 images fills Discord's 10-attachment cap; MediaDeliveryPlanner clamps extras.
MAX_INLINE_IMAGES = 9

# Sanity cap on memory notes of one kind per reply before downstream review.
MAX_MEMORY_NOTES = 5

# Sanity cap on schedule operations of one kind per reply.
MAX_SCHEDULE_OPS = 5


class _Marker(BaseModel):
    """One marker tag and its compiled regex patterns.

    Block matching is non-greedy across newlines, and all patterns are case-insensitive so
    stray-cased model output is still caught.
    """

    name: str = Field(
        ..., description="The tag name the model writes.", examples=["generate-image"]
    )

    @property
    def open(self) -> str:
        """The opening tag."""
        return f"<{self.name}>"

    @property
    def close(self) -> str:
        """The closing tag."""
        return f"</{self.name}>"

    @cached_property
    def block(self) -> re.Pattern[str]:
        """A complete block, capturing its body."""
        return re.compile(rf"<{self.name}>(.*?)</{self.name}>", re.IGNORECASE | re.DOTALL)

    @cached_property
    def tag(self) -> re.Pattern[str]:
        """A bare, unpaired tag, scrubbed so it never leaks into the visible reply."""
        return re.compile(rf"</?{self.name}>", re.IGNORECASE)

    @cached_property
    def trailing(self) -> re.Pattern[str]:
        """An unclosed opening tag and everything after it, hidden once it starts streaming."""
        return re.compile(rf"<{self.name}>.*\Z", re.IGNORECASE | re.DOTALL)

    def pull(self, text: str) -> tuple[list[str], str]:
        """Removes this marker's blocks from `text`, returning non-empty bodies and the remaining text.

        An unclosed trailing open tag is treated as a final block so its raw body never leaks.
        """
        bodies = [body for match in self.block.finditer(text) if (body := match.group(1).strip())]
        cleaned = self.block.sub("", text)
        trailing = self.trailing.search(cleaned)
        if trailing is not None:
            if body := trailing.group(0)[len(self.open) :].strip():
                bodies.append(body)
            cleaned = self.trailing.sub("", cleaned)
        return bodies, cleaned

    def hide(self, text: str) -> str:
        """Removes complete blocks and an unclosed trailing open, for a live preview."""
        return self.trailing.sub("", self.block.sub("", text))


class InlineMediaPrompt(BaseModel):
    """Parsed `<generate-image>` or `<generate-video>` payload with optional self-reference flag."""

    model_config = ConfigDict(frozen=True)

    prompt: str = Field(..., description="Non-empty media generation description.")
    use_self_reference: bool = Field(
        default=False,
        description=(
            'Whether `self="true"` was set on the tag so the configured persona reference image '
            "is appended as the final reference."
        ),
    )


_SELF_TRUE_ATTR_RE = re.compile(
    pattern=r"""(?:^|\s)self\s*=\s*(?:"true"|'true'|true)(?=\s|$)""", flags=re.IGNORECASE
)


def _parse_self_attr(raw_attr: str | None) -> bool:
    """Returns whether an opening media tag's attribute string sets `self="true"`."""
    if raw_attr is None or not raw_attr.strip():
        return False
    return _SELF_TRUE_ATTR_RE.search(string=raw_attr) is not None


class _MediaMarker(BaseModel):
    """Attribute-bearing inline media marker (`<generate-image>` / `<generate-video>`)."""

    name: str = Field(
        ..., description="The tag name the model writes.", examples=["generate-image"]
    )

    @property
    def open(self) -> str:
        """The bare opening tag."""
        return f"<{self.name}>"

    @property
    def close(self) -> str:
        """The closing tag."""
        return f"</{self.name}>"

    @cached_property
    def block(self) -> re.Pattern[str]:
        """A complete block with optional attributes, capturing `(attrs, body)`."""
        return re.compile(
            pattern=rf"<{self.name}(\s+[^>]*)?>(.*?)</{self.name}>",
            flags=re.IGNORECASE | re.DOTALL,
        )

    @cached_property
    def trailing(self) -> re.Pattern[str]:
        """An unclosed opening tag (with optional attributes) and everything after it."""
        return re.compile(
            pattern=rf"<{self.name}(\s+[^>]*)?>(.*)\Z", flags=re.IGNORECASE | re.DOTALL
        )

    @cached_property
    def tag(self) -> re.Pattern[str]:
        """A bare, unpaired tag (with optional attributes), scrubbed from the visible reply."""
        return re.compile(pattern=rf"</?{self.name}(?:\s+[^>]*)?>", flags=re.IGNORECASE)

    @cached_property
    def partial_open(self) -> re.Pattern[str]:
        """A partially streamed opening tag at the tail of `text`, hidden during live previews."""
        return re.compile(pattern=rf"<{self.name}(?:\s+[^>]*)?\Z", flags=re.IGNORECASE)

    def pull(self, text: str) -> tuple[list[InlineMediaPrompt], str]:
        """Removes blocks and unclosed trailing opens, returning non-empty prompts and remaining text."""
        prompts: list[InlineMediaPrompt] = []
        for match in self.block.finditer(string=text):
            if body := match.group(2).strip():
                prompts.append(
                    InlineMediaPrompt(
                        prompt=body, use_self_reference=_parse_self_attr(raw_attr=match.group(1))
                    )
                )
        cleaned = self.block.sub(repl="", string=text)
        trailing = self.trailing.search(string=cleaned)
        if trailing is not None:
            if body := trailing.group(2).strip():
                prompts.append(
                    InlineMediaPrompt(
                        prompt=body,
                        use_self_reference=_parse_self_attr(raw_attr=trailing.group(1)),
                    )
                )
            cleaned = self.trailing.sub(repl="", string=cleaned)
        return prompts, cleaned

    def scrub(self, text: str) -> str:
        """Removes stray unpaired tags and partial trailing opening tags from `text`."""
        cleaned = self.tag.sub(repl="", string=text)
        return self.partial_open.sub(repl="", string=cleaned)

    def hide(self, text: str) -> str:
        """Removes complete, unclosed, stray, and partially streamed tags for live previews."""
        cleaned = self.block.sub(repl="", string=text)
        cleaned = self.trailing.sub(repl="", string=cleaned)
        return self.scrub(text=cleaned)


_MARKERS: Final[list[_Marker]] = []


def _declare(name: str) -> _Marker:
    """Declares one marker, registering it so a pass over every marker cannot miss it."""
    marker = _Marker(name=name)
    _MARKERS.append(marker)
    return marker


_VOICE = _declare(name="generate-voice")
_VOICE_STYLE = _declare(name="voice-style")
_IMAGE = _MediaMarker(name="generate-image")
_MUSIC = _declare(name="generate-music")
_VIDEO = _MediaMarker(name="generate-video")
_DEEP_RESEARCH = _declare(name="deep-research")
_WRITE_MEMORY = _declare(name="write-memory")
_FORGET_MEMORY = _declare(name="forget-memory")
_WRITE_SERVER_MEMORY = _declare(name="write-server-memory")
_SET_SCHEDULE = _declare(name="set-schedule")
_STOP_SCHEDULE = _declare(name="stop-schedule")
_REMOVE_SCHEDULE = _declare(name="remove-schedule")
_REACT = _declare(name="react")

_MEDIA_MARKERS: Final[tuple[_MediaMarker, ...]] = (_IMAGE, _VIDEO)

COOLDOWN_TAG_NAME: Final[str] = "cooldown"
COOLDOWN_OPEN: Final[str] = f"<{COOLDOWN_TAG_NAME}>"
COOLDOWN_CLOSE: Final[str] = f"</{COOLDOWN_TAG_NAME}>"

MARKER_TAG_NAMES: Final[tuple[str, ...]] = (
    *(marker.name for marker in _MARKERS),
    *(marker.name for marker in _MEDIA_MARKERS),
    COOLDOWN_TAG_NAME,
)

# Tag literals are the single source of truth shared by the prompt instructions and this parser.
VOICE_OPEN = _VOICE.open
VOICE_CLOSE = _VOICE.close
VOICE_STYLE_OPEN = _VOICE_STYLE.open
VOICE_STYLE_CLOSE = _VOICE_STYLE.close
IMAGE_OPEN = _IMAGE.open
IMAGE_CLOSE = _IMAGE.close
MUSIC_OPEN = _MUSIC.open
MUSIC_CLOSE = _MUSIC.close
VIDEO_OPEN = _VIDEO.open
VIDEO_CLOSE = _VIDEO.close
DEEP_RESEARCH_OPEN = _DEEP_RESEARCH.open
DEEP_RESEARCH_CLOSE = _DEEP_RESEARCH.close
WRITE_MEMORY_OPEN = _WRITE_MEMORY.open
WRITE_MEMORY_CLOSE = _WRITE_MEMORY.close
FORGET_MEMORY_OPEN = _FORGET_MEMORY.open
FORGET_MEMORY_CLOSE = _FORGET_MEMORY.close
WRITE_SERVER_MEMORY_OPEN = _WRITE_SERVER_MEMORY.open
WRITE_SERVER_MEMORY_CLOSE = _WRITE_SERVER_MEMORY.close
SET_SCHEDULE_OPEN = _SET_SCHEDULE.open
SET_SCHEDULE_CLOSE = _SET_SCHEDULE.close
STOP_SCHEDULE_OPEN = _STOP_SCHEDULE.open
STOP_SCHEDULE_CLOSE = _STOP_SCHEDULE.close
REMOVE_SCHEDULE_OPEN = _REMOVE_SCHEDULE.open
REMOVE_SCHEDULE_CLOSE = _REMOVE_SCHEDULE.close
REACT_OPEN = _REACT.open
REACT_CLOSE = _REACT.close

_PULLED = tuple(marker for marker in _MARKERS if marker is not _VOICE)

_ALL_TAGS = (
    *(
        literal
        for marker in (*_PULLED, _VOICE, *_MEDIA_MARKERS)
        for literal in (marker.open, marker.close)
    ),
    COOLDOWN_OPEN,
    COOLDOWN_CLOSE,
)

_COOLDOWN_BLOCK_RE = re.compile(
    pattern=rf"<{COOLDOWN_TAG_NAME}(\s+[^>]*)?>(.*?)</{COOLDOWN_TAG_NAME}>",
    flags=re.IGNORECASE | re.DOTALL,
)
_COOLDOWN_TRAILING_RE = re.compile(
    pattern=rf"<{COOLDOWN_TAG_NAME}(\s+[^>]*)?>(.*)\Z", flags=re.IGNORECASE | re.DOTALL
)
_COOLDOWN_TAG_RE = re.compile(
    pattern=rf"</?{COOLDOWN_TAG_NAME}(?:\s+[^>]*)?>", flags=re.IGNORECASE
)
_COOLDOWN_PARTIAL_OPEN_RE = re.compile(
    pattern=rf"<{COOLDOWN_TAG_NAME}(?:\s+[^>]*)?\Z", flags=re.IGNORECASE
)
_COOLDOWN_ATTR_RE = re.compile(
    pattern=r"""^\s+user_id\s*=\s*(?:"(\d+)"|'(\d+)'|(\d+))\s*$""", flags=re.IGNORECASE
)

_COLLAPSE_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Standard Unicode emoji base ranges (BMP emoji + SMP pictographs, excluding Fitzpatrick
# skin-tone modifiers 1F3FB-1F3FF which are matched only as trailing modifiers).
_EMOJI_BASE = (
    r"[\u00A9\u00AE\u203C\u2049\u2122\u2139\u2194-\u2199\u21A9-\u21AA"
    r"\u231A-\u231B\u2328\u23CF\u23E9-\u23F3\u23F8-\u23FA\u24C2"
    r"\u25AA-\u25AB\u25B6\u25C0\u25FB-\u25FE\u2600-\u27BF\u2934-\u2935"
    r"\u2B05-\u2B07\u2B1B-\u2B1C\u2B50\u2B55\u3030\u303D\u3297\u3299"
    r"\U0001F004\U0001F0CF\U0001F170-\U0001F171\U0001F17E-\U0001F17F\U0001F18E"
    r"\U0001F191-\U0001F19A\U0001F201-\U0001F202\U0001F21A\U0001F22F"
    r"\U0001F232-\U0001F23A\U0001F250-\U0001F251"
    r"\U0001F300-\U0001F3FA\U0001F400-\U0001F5FF"
    r"\U0001F600-\U0001F64F\U0001F680-\U0001F6FF"
    r"\U0001F7E0-\U0001F7EB\U0001F7F0"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF]"
)
_EMOJI_ATOM = rf"{_EMOJI_BASE}(?:\uFE0F|[\U0001F3FB-\U0001F3FF])?"
_SINGLE_UNICODE_EMOJI_RE = re.compile(
    pattern=(
        r"[0-9#*]\uFE0F?\u20E3"
        r"|[\U0001F1E6-\U0001F1FF]{2}"
        r"|\U0001F3F4[\U000E0020-\U000E007E]{1,30}\U000E007F"
        rf"|{_EMOJI_ATOM}(?:\u200D{_EMOJI_ATOM}){{0,7}}"
    )
)


def is_single_unicode_emoji(text: str) -> bool:
    """Returns whether `text` is exactly one standard Unicode emoji sequence.

    Accepts standard pictographs, VS16/skin-tone modifiers, ZWJ sequences, regional-indicator
    flags, subdivision tag flags, and keycap sequences; rejects custom Discord emoji,
    `:shortcodes:`, plain text/digits/punctuation, and multi-emoji strings.
    """
    return _SINGLE_UNICODE_EMOJI_RE.fullmatch(string=text) is not None


class CooldownRequest(BaseModel):
    """Parsed `<cooldown>` marker payload targeting the current speaker or a scoped participant."""

    target_user_id: int | None = Field(
        default=None,
        description=(
            "Explicit target Discord user ID parsed from `user_id=...`, or None to target the "
            "current speaker."
        ),
    )
    reason: str = Field(
        ..., description="Non-empty model-provided reason explaining why cooldown was triggered."
    )


def _parse_cooldown_attr(raw_attr: str | None) -> tuple[bool, int | None]:
    """Parses an optional `user_id` attribute on `<cooldown>`, returning `(valid, user_id)`."""
    if raw_attr is None or not raw_attr.strip():
        return True, None
    match = _COOLDOWN_ATTR_RE.match(string=raw_attr)
    if match is None:
        return False, None
    uid = int(match.group(1) or match.group(2) or match.group(3))
    if uid <= 0:
        return False, None
    return True, uid


def _pull_cooldown(text: str) -> tuple[CooldownRequest | None, str]:
    """Removes all `<cooldown>` blocks and unclosed trailing opens, returning the first valid one."""
    first: CooldownRequest | None = None
    for match in _COOLDOWN_BLOCK_RE.finditer(string=text):
        if first is not None:
            continue
        valid, target_user_id = _parse_cooldown_attr(raw_attr=match.group(1))
        reason = match.group(2).strip()
        if valid and reason:
            first = CooldownRequest(target_user_id=target_user_id, reason=reason)
    cleaned = _COOLDOWN_BLOCK_RE.sub(repl="", string=text)
    trailing = _COOLDOWN_TRAILING_RE.search(string=cleaned)
    if trailing is not None:
        if first is None:
            valid, target_user_id = _parse_cooldown_attr(raw_attr=trailing.group(1))
            reason = trailing.group(2).strip()
            if valid and reason:
                first = CooldownRequest(target_user_id=target_user_id, reason=reason)
        cleaned = _COOLDOWN_TRAILING_RE.sub(repl="", string=cleaned)
    return first, cleaned


class InlineMarkers(BaseModel):
    """Markers extracted from a finished reply: the visible text plus its media requests."""

    cleaned_text: str = Field(
        ...,
        description=(
            "Reply text with every pulled block removed and voice tags stripped "
            "(voice content kept)."
        ),
    )
    voice_text: str = Field(
        default="",
        description="Concatenated <generate-voice> segments to synthesize aloud; empty when none.",
    )
    voice_requested: bool = Field(
        default=False, description="Whether the reply wrapped any segment in <generate-voice>."
    )
    voice_style: str | None = Field(
        default=None,
        description="First <voice-style> delivery direction for the spoken clip, or None when absent.",
    )
    image_prompts: list[InlineMediaPrompt] = Field(
        default_factory=list,
        description=(
            "The `<generate-image>` requests to render, in order, up to MAX_INLINE_IMAGES; "
            "empty when none."
        ),
    )
    image_requests: int = Field(
        default=0,
        description="How many <generate-image> descriptions the reply wrote, past the cap too.",
    )
    music_prompt: str | None = Field(
        default=None,
        description="First <generate-music> description to generate a single clip, or None when absent.",
    )
    video_prompt: InlineMediaPrompt | None = Field(
        default=None,
        description=(
            "First `<generate-video>` request to generate a single clip, or None when absent."
        ),
    )
    research_brief: str | None = Field(
        default=None,
        description="First <deep-research> brief to launch a research thread, or None when absent.",
    )
    memory_notes: list[str] = Field(
        default_factory=list,
        description="Every <write-memory> note about the message author, in order; empty when none.",
        examples=[["使用者希望回覆用繁體中文"]],
    )
    forget_notes: list[str] = Field(
        default_factory=list,
        description="Every <forget-memory> note naming what the author no longer wants remembered.",
        examples=[["使用者已經不住台中了"]],
    )
    server_memory_notes: list[str] = Field(
        default_factory=list,
        description="Every <write-server-memory> note about the community, in order; empty when none.",
    )
    cooldown: CooldownRequest | None = Field(
        default=None,
        description="First valid non-empty `<cooldown>` request in this reply, or None when absent.",
    )
    set_schedules: list[str] = Field(
        default_factory=list,
        description=(
            "Raw `<set-schedule>` payloads in order, up to `MAX_SCHEDULE_OPS`; empty when none."
        ),
    )
    stop_schedules: list[str] = Field(
        default_factory=list,
        description=(
            "Raw `<stop-schedule>` payloads in order, up to `MAX_SCHEDULE_OPS`; empty when none."
        ),
    )
    remove_schedules: list[str] = Field(
        default_factory=list,
        description=(
            "Raw `<remove-schedule>` payloads in order, up to `MAX_SCHEDULE_OPS`; empty when none."
        ),
    )
    reaction_emoji: str | None = Field(
        default=None,
        description=(
            "First valid single standard Unicode emoji from `<react>`, or None when absent or invalid."
        ),
    )

    @property
    def media_requested(self) -> bool:
        """Returns whether the reply asked for any spoken clip, image, song, or video."""
        return bool(
            self.voice_requested or self.image_prompts or self.music_prompt or self.video_prompt
        )


def extract_inline_markers(text: str) -> InlineMarkers:
    """Returns `text` split into visible reply text and extracted inline marker payloads.

    Pulled blocks (`<voice-style>`, `<generate-image>`, `<generate-music>`, `<generate-video>`,
    `<deep-research>`, `<cooldown>`, `<react>`, and the memory/schedule tags) are removed
    completely, including unclosed trailing opens. Image prompts are capped at `MAX_INLINE_IMAGES`,
    memory notes at `MAX_MEMORY_NOTES` per kind, and voice style, music, video, research, cooldown,
    and reaction keep only their first valid non-empty block.
    `<generate-voice>` tags are stripped while leaving their inner text in place, and only
    complete voice blocks are concatenated into `voice_text`. Stray unpaired tags are scrubbed.

    Args:
        text (str): Raw reply text from the answer model.
    """
    cleaned = text
    pulled: dict[str, list[str]] = {}
    for marker in _PULLED:
        pulled[marker.open], cleaned = marker.pull(text=cleaned)
    image_items, cleaned = _IMAGE.pull(text=cleaned)
    video_items, cleaned = _VIDEO.pull(text=cleaned)
    cooldown, cleaned = _pull_cooldown(text=cleaned)

    # Complete voice blocks only: an unclosed <generate-voice> stays visible, so speaking it would
    # read unmarked text.
    voice_segments = [
        segment for match in _VOICE.block.finditer(cleaned) if (segment := match.group(1).strip())
    ]
    cleaned = _VOICE.block.sub(r"\1", cleaned)
    for marker in (*_PULLED, _VOICE):
        cleaned = marker.tag.sub("", cleaned)
    for media_marker in _MEDIA_MARKERS:
        cleaned = media_marker.scrub(text=cleaned)
    cleaned = _COOLDOWN_TAG_RE.sub(repl="", string=cleaned)
    cleaned = _COOLDOWN_PARTIAL_OPEN_RE.sub(repl="", string=cleaned)
    # Collapse extra blank lines only when markers were removed, preserving whitespace otherwise.
    if cleaned != text:
        cleaned = _COLLAPSE_BLANK_LINES_RE.sub("\n\n", cleaned).strip()

    return InlineMarkers(
        cleaned_text=cleaned,
        voice_text="\n".join(voice_segments),
        voice_requested=bool(voice_segments),
        voice_style=next(iter(pulled[VOICE_STYLE_OPEN]), None),
        image_prompts=image_items[:MAX_INLINE_IMAGES],
        image_requests=len(image_items),
        music_prompt=next(iter(pulled[MUSIC_OPEN]), None),
        video_prompt=next(iter(video_items), None),
        research_brief=next(iter(pulled[DEEP_RESEARCH_OPEN]), None),
        memory_notes=pulled[WRITE_MEMORY_OPEN][:MAX_MEMORY_NOTES],
        forget_notes=pulled[FORGET_MEMORY_OPEN][:MAX_MEMORY_NOTES],
        server_memory_notes=pulled[WRITE_SERVER_MEMORY_OPEN][:MAX_MEMORY_NOTES],
        cooldown=cooldown,
        set_schedules=pulled[SET_SCHEDULE_OPEN][:MAX_SCHEDULE_OPS],
        stop_schedules=pulled[STOP_SCHEDULE_OPEN][:MAX_SCHEDULE_OPS],
        remove_schedules=pulled[REMOVE_SCHEDULE_OPEN][:MAX_SCHEDULE_OPS],
        reaction_emoji=next(
            (emoji for emoji in pulled[REACT_OPEN] if is_single_unicode_emoji(text=emoji)), None
        ),
    )


def scrub_markers_for_preview(text: str) -> str:
    """Returns `text` with complete, unclosed, or partially streamed markers hidden for preview.

    Pulled blocks and their unclosed trailing opens are removed in `_PULLED` order to match
    `extract_inline_markers`, `<cooldown>` blocks and partial opening tags are hidden,
    `<generate-voice>` tags are stripped while keeping their inner text, and any trailing prefix
    of a known marker tag is trimmed.

    Args:
        text (str): Accumulated streaming reply text.
    """
    cleaned = text
    for marker in _PULLED:
        cleaned = marker.hide(text=cleaned)
    for media_marker in _MEDIA_MARKERS:
        cleaned = media_marker.hide(text=cleaned)
    cleaned = _COOLDOWN_BLOCK_RE.sub(repl="", string=cleaned)
    cleaned = _COOLDOWN_TRAILING_RE.sub(repl="", string=cleaned)
    cleaned = _COOLDOWN_TAG_RE.sub(repl="", string=cleaned)
    cleaned = _COOLDOWN_PARTIAL_OPEN_RE.sub(repl="", string=cleaned)
    cleaned = _VOICE.tag.sub("", _VOICE.block.sub(r"\1", cleaned))
    stripped = cleaned.rstrip()
    lowered = stripped.lower()
    for tag in _ALL_TAGS:
        for cut in range(len(tag) - 1, 1, -1):
            if lowered.endswith(tag[:cut].lower()):
                return stripped[:-cut].rstrip()
    return stripped
