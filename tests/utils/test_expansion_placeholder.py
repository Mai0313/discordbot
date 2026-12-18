"""Tests for the reply slot a link expansion claims before it has anything to show."""

import io
import json

import pytest
from nextcord import File, Message, ButtonStyle
from nextcord.http import HTTPClient
from nextcord.components import Button as V2Button
from nextcord.components import (
    Section,
    Container,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
)

from discordbot.typings.emojis import LinkSourceName
from discordbot.utils.timezone import database_now
from discordbot.cogs.parse_threads.cog import ThreadsCogs
from discordbot.utils.expansion_placeholder import (
    EXPANSION_FAILED_EMOJI,
    EXPANSION_WORKING_EMOJI,
    StaticV2View,
    ExpansionPlaceholder,
    _load_pending,
    send_expansion_placeholder,
    resume_expansion_placeholders,
)

from tests.helpers.casting import (
    as_bot,
    as_message,
    make_forbidden,
    make_not_found,
    make_invalid_form_body,
)
from tests.helpers.discord_mocks import FakeUser, FakeDiscordMessage
from tests.helpers.logfire_capture import capture_logs

_TEXT = "-# 正在讀取貼文⋯"
_SOURCE: LinkSourceName = "threads"
_URL = "https://www.threads.com/@someone/post/AAA"


async def _placeholder() -> tuple[FakeDiscordMessage, ExpansionPlaceholder]:
    """Returns the message carrying the link and the placeholder posted under it."""
    source = FakeDiscordMessage()
    placeholder = await send_expansion_placeholder(
        message=as_message(fake=source), text=_TEXT, source=_SOURCE, url=_URL
    )
    assert placeholder is not None  # a FakeDiscordMessage never refuses the reply
    return source, placeholder


async def test_the_placeholder_replies_to_the_message_carrying_the_link() -> None:
    """It has to be a Components V2 reply so the final V2 card can edit it in place."""
    source, placeholder = await _placeholder()

    reply = source.replies[0]
    assert "content" not in reply
    assert "embeds" not in reply
    flags = reply["flags"]
    assert flags is not None
    assert flags.is_components_v2 is True
    view = reply["view"]
    assert isinstance(view, StaticV2View)
    assert len(view.v2_components) == 1
    assert isinstance(view.v2_components[0], TextDisplay)
    assert view.v2_components[0].content == _TEXT
    assert reply["mention_author"] is False
    assert placeholder.message is source.reply_messages[0]


async def test_an_expansion_edits_the_placeholder_with_v2_components_only() -> None:
    """Delivery edits the V2 placeholder via `StaticV2View` without passing legacy `content` or `embeds`."""
    source, placeholder = await _placeholder()

    await placeholder.deliver(components=[TextDisplay(content="the card")])

    edit = source.reply_messages[0].edits[0]
    assert "content" not in edit
    assert "embeds" not in edit
    assert "files" not in edit
    view = edit["view"]
    assert isinstance(view, StaticV2View)
    assert [c.to_dict() for c in view.v2_components] == [TextDisplay(content="the card").to_dict()]


async def test_v2_gallery_and_attachments_serialize_cleanly_through_nextcord_multipart() -> None:
    """Verifies `StaticV2View` with `MediaGallery` (`attachment://` image + video) serializes via nextcord."""
    view = StaticV2View(
        components=[
            TextDisplay(content="🐦 **@alice**\nhello"),
            MediaGallery(
                items=[
                    MediaGalleryItem(media=UnfurledMedia(url="attachment://card_image_0.jpg")),
                    MediaGalleryItem(media=UnfurledMedia(url="attachment://video_0.mp4")),
                ]
            ),
            Container(accent_color=None, components=[TextDisplay(content="💬 **@bob**\nquoted")]),
            Section(
                components=[TextDisplay(content="-# ♥ 1")],
                accessory=V2Button(
                    style=ButtonStyle.link, label="在 X 開啟 ↗", url="https://x.com/alice/status/1"
                ),
            ),
        ]
    )
    files = [
        File(fp=io.BytesIO(b"img"), filename="card_image_0.jpg"),
        File(fp=io.BytesIO(b"vid"), filename="video_0.mp4"),
    ]
    http = object.__new__(HTTPClient)
    form = http.get_message_multipart_form(
        payload={"components": view.to_components()}, files=files
    )
    payload_json = json.loads(form[-1]["value"])

    assert [entry["filename"] for entry in payload_json["attachments"]] == [
        "card_image_0.jpg",
        "video_0.mp4",
    ]
    assert payload_json["components"][1]["type"] == 12
    assert payload_json["components"][2]["accent_color"] is None


async def test_a_delivered_placeholder_is_never_taken_back() -> None:
    """`discard` runs unconditionally in a `finally`, so delivery has to disarm it."""
    source, placeholder = await _placeholder()

    await placeholder.deliver(components=[TextDisplay(content="the card")])
    await placeholder.discard()

    assert source.reply_messages[0].deleted is False


async def test_an_undelivered_placeholder_is_removed() -> None:
    """A failed expansion leaves the reaction and nothing else."""
    source, placeholder = await _placeholder()

    await placeholder.discard()

    assert source.reply_messages[0].deleted is True


async def test_a_removal_that_fails_never_replaces_the_failure_that_called_it() -> None:
    """Discarding runs in a `finally` under whatever sent the expansion down that path."""
    source, placeholder = await _placeholder()

    async def refuse() -> None:
        """Fails the way a deleted placeholder or a lost connection does."""
        raise RuntimeError("discord said no")

    source.reply_messages[0].delete = refuse

    await placeholder.discard()


async def _refusing(error: Exception) -> FakeDiscordMessage:
    """Builds a message whose reply is refused the way a real channel refuses one."""
    source = FakeDiscordMessage()

    async def refuse(**kwargs: object) -> FakeDiscordMessage:
        """Raises instead of posting, keeping the recorded payload out of the way."""
        del kwargs
        raise error

    source.reply = refuse
    return source


async def test_a_channel_that_refuses_the_placeholder_answers_none() -> None:
    """A channel that will not take one line will not take the card either.

    Answering None rather than raising is what keeps a read-only channel from logging an
    unexpected error per pasted link: the caller marks the expansion failed and reads nothing.
    """
    source = await _refusing(error=make_forbidden())

    assert (
        await send_expansion_placeholder(
            message=as_message(fake=source), text=_TEXT, source=_SOURCE, url=_URL
        )
        is None
    )


async def test_a_refused_placeholder_is_logged_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The channel's overwrites are the server's to set, so the ids are the whole finding."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    source = await _refusing(error=make_forbidden())

    await send_expansion_placeholder(
        message=as_message(fake=source), text=_TEXT, source=_SOURCE, url=_URL
    )

    ((_message, fields),) = warns
    assert (fields["message_id"], fields["channel_id"]) == (source.id, source.channel.id)
    assert fields["code"] == 0
    assert fields["error_type"] == "Forbidden"
    assert "_exc_info" not in fields


async def test_a_link_deleted_before_the_placeholder_answers_none() -> None:
    """Discord answers 50035 rather than NotFound when the message replied to is gone."""
    source = await _refusing(error=make_invalid_form_body())

    assert (
        await send_expansion_placeholder(
            message=as_message(fake=source), text=_TEXT, source=_SOURCE, url=_URL
        )
        is None
    )


async def test_any_other_send_failure_still_raises() -> None:
    """Only the two refusals are routine; anything else is the listener's to report."""
    source = await _refusing(error=RuntimeError("discord exploded"))

    with pytest.raises(RuntimeError):
        await send_expansion_placeholder(
            message=as_message(fake=source), text=_TEXT, source=_SOURCE, url=_URL
        )


class _FakeChannel:
    """A channel the restart sweep can read its two messages back out of.

    Only `fetch_message` is here because that is the whole of what `MessageFetcher` asks
    for, and being a Protocol rather than `nextcord.abc.Messageable` is what lets this
    double satisfy the `isinstance` in the sweep at all.
    """

    def __init__(self, messages: dict[int, FakeDiscordMessage]) -> None:
        """Holds the messages by id; anything else answers the way a deleted one does."""
        self.id = 2
        self.messages = messages

    async def fetch_message(self, id: int, /) -> Message:  # noqa: A002 -- nextcord's own name
        """Answers with the stored message, or `NotFound` when it is gone."""
        message = self.messages.get(id)
        if message is None:
            raise make_not_found()
        return as_message(fake=message)


class _FakeBot:
    """A bot that resolves exactly one channel, the way `on_ready` finds a cached one."""

    def __init__(self, channel: _FakeChannel | None) -> None:
        """Holds the channel `get_channel` answers with, or None for one that is gone."""
        self.channel = channel
        # The sweep scopes its reaction removals to the bot, as every reaction path does.
        self.user = FakeUser(user_id=999, bot=True)

    def get_channel(self, channel_id: int, /) -> _FakeChannel | None:
        """Answers from the cache, as nextcord's own does."""
        del channel_id
        return self.channel

    async def fetch_channel(self, channel_id: int, /) -> _FakeChannel:
        """The uncached fallback; a channel that is really gone answers `NotFound`."""
        del channel_id
        if self.channel is None:
            raise make_not_found()
        return self.channel


class _RecordingExpand:
    """Stands in for a cog's `_expand`, recording the call and choosing its outcome."""

    def __init__(self, deliver: bool = True) -> None:
        """Records nothing yet; `deliver` picks between a successful and a failed expansion."""
        self.calls: list[dict[str, object]] = []
        self.deliver = deliver

    async def __call__(
        self, message: Message, url: str, current_emoji: str, placeholder: ExpansionPlaceholder
    ) -> None:
        """Records what it was handed, then delivers or returns as a real `_expand` does."""
        self.calls.append({"message": message, "url": url, "current_emoji": current_emoji})
        if self.deliver:
            await placeholder.deliver(components=[TextDisplay(content="the card")])


async def _interrupted() -> tuple[FakeDiscordMessage, FakeDiscordMessage, _FakeChannel]:
    """Leaves a recorded placeholder behind with nothing delivered onto it, as a restart does."""
    source = FakeDiscordMessage()
    placeholder = await send_expansion_placeholder(
        message=as_message(fake=source), text=_TEXT, source=_SOURCE, url=_URL
    )
    assert placeholder is not None
    posted = source.reply_messages[0]
    return source, posted, _FakeChannel(messages={source.id: source, posted.id: posted})


async def test_a_restart_runs_the_interrupted_expansion_again() -> None:
    """The entry point is all that is new: what runs is the cog's own `_expand`, unchanged."""
    source, placeholder_message, channel = await _interrupted()
    expand = _RecordingExpand()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )

    assert len(expand.calls) == 1
    assert expand.calls[0]["url"] == _URL
    # The reaction the listener already put on the source, so the resumed expansion replaces
    # that one rather than leaving a second working ring behind.
    assert expand.calls[0]["current_emoji"] == EXPANSION_WORKING_EMOJI
    assert placeholder_message.edits, "the resumed expansion never reached its placeholder"
    assert source.deleted is False


async def test_a_restart_leaves_the_expansions_this_process_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listener runs before `on_ready` does, and the expansion it started is still running.

    Driven through a cog so the cutoff is the cog's own start: a placeholder recorded after it
    is what a link pasted between READY and `on_ready` leaves, while one recorded before it is
    what the restart interrupted.
    """
    interrupted, _placeholder, before = await _interrupted()
    bot = _FakeBot(channel=None)
    cog = ThreadsCogs(bot=as_bot(fake=bot))
    _source, running, after = await _interrupted()
    bot.channel = _FakeChannel(messages={**before.messages, **after.messages})
    expand = _RecordingExpand()
    monkeypatch.setattr(cog, "_expand", expand)

    await cog.on_ready()

    assert [call["message"] for call in expand.calls] == [interrupted]
    pending = await _load_pending(source=cog.SOURCE, created_before=database_now())
    assert [row.message_id for row in pending] == [running.id]


async def test_a_resumed_expansion_that_fails_takes_its_placeholder_back() -> None:
    """The fallback the user asked for: what cannot be retried is at least not left behind."""
    _source, placeholder_message, channel = await _interrupted()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=_RecordingExpand(deliver=False),
        created_before=database_now(),
    )

    assert placeholder_message.deleted is True


async def test_a_link_withdrawn_while_the_bot_was_down_is_never_expanded() -> None:
    """Posting nothing is what a live expansion does for a deleted source, restart or not."""
    source, placeholder_message, channel = await _interrupted()
    del channel.messages[source.id]
    expand = _RecordingExpand()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )

    assert expand.calls == []
    assert placeholder_message.deleted is True


async def test_a_placeholder_removed_by_hand_ends_the_row() -> None:
    """Nothing is left to deliver onto, so the row goes and the sweep never runs twice.

    Read off the table rather than off a second sweep: with the placeholder gone, a second sweep
    finds nothing to expand whether the row survived or not.
    """
    _source, placeholder_message, channel = await _interrupted()
    del channel.messages[placeholder_message.id]
    expand = _RecordingExpand()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )

    assert expand.calls == []
    assert await _load_pending(source=_SOURCE, created_before=database_now()) == []


async def test_a_delivered_expansion_leaves_nothing_for_a_restart_to_find() -> None:
    """The row is the in-flight state alone; a finished expansion must never be redone."""
    _source, _placeholder, channel = await _interrupted()
    expand = _RecordingExpand()
    bot = as_bot(fake=_FakeBot(channel=channel))

    await resume_expansion_placeholders(
        bot=bot, source=_SOURCE, expand=expand, created_before=database_now()
    )
    await resume_expansion_placeholders(
        bot=bot, source=_SOURCE, expand=expand, created_before=database_now()
    )

    assert len(expand.calls) == 1


async def test_a_cog_never_resumes_another_platforms_expansion() -> None:
    """Each cog sweeps its own rows, so a Threads row can never reach the Douyin `_expand`."""
    _source, _placeholder, channel = await _interrupted()
    expand = _RecordingExpand()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source="douyin",
        expand=expand,
        created_before=database_now(),
    )

    assert expand.calls == []


async def test_a_channel_the_bot_can_no_longer_reach_drops_the_row() -> None:
    """A kicked guild or a deleted channel must not stall the rest of the backlog."""
    _source, _placeholder, channel = await _interrupted()
    expand = _RecordingExpand()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=None)),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )
    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )

    assert expand.calls == []


async def test_a_resumed_expansion_that_raises_still_marks_the_source() -> None:
    """The sweep is the listener's outer handler on this path, so it owes the same cross.

    `_expand` reports its own failures and returns, but not every step is inside its guards —
    a rendered plan blowing up is staged in the Threads suite. Without the mark the source
    keeps the working ring for good, which is the never-resolving state the sweep exists to
    clear, moved off the placeholder and onto the reaction.
    """
    source, placeholder_message, channel = await _interrupted()

    async def explode(
        message: Message, url: str, current_emoji: str, placeholder: ExpansionPlaceholder
    ) -> None:
        """Fails the way a step outside `_expand`'s own guards does."""
        del message, url, current_emoji, placeholder
        raise RuntimeError("the embed plan blew up")

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=explode,
        created_before=database_now(),
    )

    assert source.reactions[-1] == EXPANSION_FAILED_EMOJI
    assert placeholder_message.deleted is True
    assert await _load_pending(source=_SOURCE, created_before=database_now()) == []


async def test_resuming_in_an_uncached_channel_fetches_the_channel_only_once() -> None:
    """An uncached channel is resolved once and reused for both the placeholder and source reads."""
    _source, placeholder_message, channel = await _interrupted()
    fetch_calls: list[int] = []

    class _UncachedBot:
        user = FakeUser(user_id=999, bot=True)

        def get_channel(self, channel_id: int, /) -> None:
            del channel_id

        async def fetch_channel(self, channel_id: int, /) -> _FakeChannel:
            fetch_calls.append(channel_id)
            return channel

    expand = _RecordingExpand()
    await resume_expansion_placeholders(
        bot=as_bot(fake=_UncachedBot()),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )

    assert len(expand.calls) == 1
    assert placeholder_message.edits
    assert len(fetch_calls) == 1


@pytest.mark.parametrize("stage", ["placeholder", "source"])
async def test_resume_warns_without_traceback_when_discord_refuses_a_fetch(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """A 403 during restart resume logs at `warn` with code and error_type, no traceback."""
    source, placeholder_message, channel = await _interrupted()
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    forbidden = make_forbidden(message="Missing Access", code=50001)
    refused_id = placeholder_message.id if stage == "placeholder" else source.id
    original_fetch = channel.fetch_message

    async def refusing_fetch(id: int, /) -> Message:  # noqa: A002 -- nextcord's own name
        if id == refused_id:
            raise forbidden
        return await original_fetch(id)

    monkeypatch.setattr(target=channel, name="fetch_message", value=refusing_fetch)
    expand = _RecordingExpand()

    await resume_expansion_placeholders(
        bot=as_bot(fake=_FakeBot(channel=channel)),
        source=_SOURCE,
        expand=expand,
        created_before=database_now(),
    )

    assert expand.calls == []
    assert len(warns) == 1
    _, fields = warns[0]
    assert fields == {
        "channel_id": channel.id,
        "message_id": refused_id,
        "code": 50001,
        "error_type": "Forbidden",
    }
    assert await _load_pending(source=_SOURCE, created_before=database_now()) == []
    if stage == "source":
        assert placeholder_message.deleted is True
