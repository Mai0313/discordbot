"""Tests for the IMAGE and VIDEO routes."""

from __future__ import annotations

import json
from types import SimpleNamespace
import base64
from typing import TYPE_CHECKING, Any, Literal, cast
import asyncio

import pytest
import nextcord
from google.genai.types import FileState
from google.genai.errors import ClientError
from openai.types.responses.response_input_param import EasyInputMessageParam

from discordbot.typings.media import INLINE_IMAGE_FILENAME, INLINE_VIDEO_FILENAME, LoadedMedia
from discordbot.cogs.gen_reply import streaming as streaming_module
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.prompts import IMAGE_PROMPT, VIDEO_PROMPT
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.typings.context_budgets import (
    MAX_VIDEO_REFERENCE_IMAGES,
    MEDIA_REFINE_HISTORY_LIMIT,
    MEDIA_REFINE_CONTEXT_MAX_CHARS,
)
from discordbot.cogs.gen_reply.generation import (
    SELF_REFERENCE_TAG,
    MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS,
)
from discordbot.cogs.gen_reply.turn_state import (
    TurnDiagnostics,
    dispatched_model,
    turn_diagnostics,
)
from discordbot.cogs.gen_reply.media_reply import (
    MISSING_ATTACH_FILES_NOTICE,
    probe_video_duration_seconds,
)
from discordbot.cogs.gen_reply.feedback_store import ReplyTurnRow, open_session

from tests.helpers.casting import (
    as_message,
    step_dicts,
    make_forbidden,
    make_not_found,
    make_server_error,
    make_invalid_form_body,
)
from tests.helpers.reply_fakes import (
    FakeGuild,
    FakeAuthor,
    FakeMessage,
    FakeReference,
    FakeAttachment,
    _cog,
    _recorded,
    _png_bytes,
    _media_routes,
    _recorded_video,
    _install_streamer,
    _ready_context_task,
    _mid_stream_unavailable,
)
from tests.helpers.link_sources import hosting_planner
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Mapping, Callable, Awaitable

    from aiohttp import ClientResponse


async def test_a_media_persona_reply_never_offers_the_deliverable_to_the_error_path() -> None:
    """The IMAGE route's streamer renders onto the delivered image, so it publishes nothing.

    Its own failure is swallowed, but a later one in the same turn reaches `on_message`, and
    the picture the user was handed must not be the message that gets an error embed written
    over it.
    """
    cog = _cog()
    message = FakeMessage(content="draw a cat", author=FakeAuthor(user_id=1))
    _recorded(cog).responses.stream_queue = [_mid_stream_unavailable(), _mid_stream_unavailable()]

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="a cat", context_task=_ready_context_task()
    )

    # The image was delivered and the persona attempts then died on it.
    assert message.replies[-1].file is not None
    assert _recorded(cog).responses.create_streams.count(True) == 2
    assert streaming_module.current_answer_streamer.get() is None


async def test_handle_image_reply_edits_attached_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """An attached image routes the IMAGE handler through images.edit with raw bytes."""
    cog = _cog()
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.get_supported_modalities", lambda model_name: {"image"}
    )
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    message = FakeMessage(content="改這張圖", author=FakeAuthor(user_id=1))
    message.attachments = [
        FakeAttachment(filename="pic.png", content_type="image/png", payload=_png_bytes())
    ]

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="make it blue", context_task=_ready_context_task()
    )

    assert _recorded(cog).images.edit_calls == 1
    assert _recorded(cog).images.generate_calls == 0
    # The message replies to nothing, yet its own image is what makes this an edit.
    assert [
        fields["has_source_images"]
        for text, fields in logged
        if text == "gen_reply image generation start"
    ] == [True]


async def test_an_empty_prompt_falls_back_to_an_english_instruction() -> None:
    """With nothing refined, the image edit and the video render still get an English prompt."""
    cog = _cog()

    await cog.toolkit.image_generator.render(
        prompt="", end_user_id="user", image_bytes_list=[_png_bytes()]
    )
    await cog.toolkit.video_generator.render(prompt="", reference_image_sources=[])

    (image_prompt,) = _recorded(cog).images.edit_prompts
    assert image_prompt
    assert image_prompt.isascii()
    create_input = _recorded_video(cog).create_inputs[0]
    (video_prompt,) = [part["text"] for part in create_input if part["type"] == "text"]
    assert video_prompt
    assert video_prompt.isascii()


async def test_handle_image_reply_refines_prompt_before_generate() -> None:
    """The prompt director expands the raw request and the refined prompt reaches images.generate."""
    cog = _cog()
    _recorded(cog).responses.refine_output_text = "a photorealistic tabby cat, studio lighting"
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    # The refined prompt (not the raw request) reaches images.generate.
    assert _recorded(cog).images.generate_prompts == [
        "a photorealistic tabby cat, studio lighting"
    ]
    # Two responses.create calls: the non-streaming director first, then the streaming persona reply.
    assert _recorded(cog).responses.create_streams == [False, True]
    assert _recorded(cog).responses.create_models == [
        cog.toolkit.runtime_models.fast_model.name,
        cog.toolkit.runtime_models.fast_model.name,
    ]
    # The director runs on IMAGE_PROMPT with the grounding tools available.
    assert _recorded(cog).responses.create_instructions[0] == IMAGE_PROMPT
    assert _recorded(cog).responses.create_tools[0] == list(
        cog.toolkit.runtime_models.fast_model.tools
    )


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
async def test_media_route_propagates_prompt_refine_failure_without_rendering(
    route: Literal["IMAGE", "VIDEO"],
) -> None:
    """A director failure raises out of the route, drains the context task, and renders nothing."""
    cog = _cog()

    async def _boom(*args: object, **kwargs: object) -> object:
        """Fails the prompt director call."""
        del args, kwargs
        raise RuntimeError("director boom")

    _recorded(cog).responses.__dict__["create"] = _boom
    diagnostics = TurnDiagnostics()
    turn_diagnostics.set(diagnostics)
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    release = asyncio.Event()

    async def _pending_context() -> ReplyContext:
        await release.wait()
        return ReplyContext()

    context_task = asyncio.create_task(coro=_pending_context())
    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    with pytest.raises(RuntimeError, match="director boom"):
        await handle(user_prompt="draw a cat", context_task=context_task)

    assert context_task.cancelled()
    assert message.replies == []
    assert _recorded(cog).images.generate_calls == 0
    assert _recorded_video(cog).create_inputs == []
    assert dispatched_model.get() == cog.toolkit.prompt_generator.prompt_model.name
    # The director runs on Responses for both routes, so a failure never reads as `interactions`.
    assert diagnostics.backend == "responses"


async def test_handle_image_reply_injects_only_user_memory() -> None:
    """The conversational reply carries the requester's memory and tone note, never the server memory."""
    cog = _cog()
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    context = ReplyContext(
        memory_block=EasyInputMessageParam(role="assistant", content="USER_MEM_MARKER"),
        server_memory_block=EasyInputMessageParam(role="assistant", content="SERVER_MEM_MARKER"),
        tone_block=EasyInputMessageParam(role="assistant", content="TONE_MARKER"),
    )

    async def _ready() -> ReplyContext:
        """Hands the prepared context to the handler."""
        return context

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=asyncio.create_task(coro=_ready())
    )

    # The streamed reply is the last create; the user memory block rides in it, then the
    # tone note, mirroring the answer path's order; the server memory never does.
    reply_input = step_dicts(steps=_recorded(cog).responses.create_inputs[-1])
    contents = [block.get("content") for block in reply_input]
    assert "USER_MEM_MARKER" in contents
    assert "TONE_MARKER" in contents
    assert contents.index("USER_MEM_MARKER") < contents.index("TONE_MARKER")
    assert "SERVER_MEM_MARKER" not in contents


async def test_handle_image_reply_best_effort_when_reply_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure producing the conversational reply still leaves the image delivered."""
    cog = _cog()
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))

    _install_streamer(monkeypatch=monkeypatch, reply=RuntimeError("stream boom"))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    # The image is delivered even though the reply stream raised; the error never surfaced.
    assert message.replies[-1].file is not None


async def test_handle_image_reply_hosts_oversized_image_on_separate_message(
    tmp_path: Path,
) -> None:
    """An image too big to upload is hosted as a URL; the persona reply rides a separate message."""
    cog = _cog()
    cog.__dict__["media_delivery"] = hosting_planner(serve_dir=tmp_path)
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    message.guild = FakeGuild(filesize_limit=4)  # tiny ceiling -> the generated PNG is oversized

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    # Two messages: the hosted-URL deliverable (no attachment) and the separate persona reply.
    assert len(message.replies) == 2
    url_msg = message.replies[0]
    assert url_msg.file is None
    assert any(
        line.startswith("https://media.test/") for line in (url_msg.content or "").splitlines()
    )
    # The persona reply streamed onto its own message and never clobbered the URL.
    assert "media.test" not in (message.replies[1].content or "")


async def test_handle_image_reply_hosted_persona_failure_deletes_orphan_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hosted oversize image: a failed persona stream deletes the fresh base, leaving no orphan."""
    cog = _cog()
    cog.__dict__["media_delivery"] = hosting_planner(serve_dir=tmp_path)
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    message.guild = FakeGuild(
        filesize_limit=4
    )  # oversize -> hosted URL deliverable (reply is None)

    _install_streamer(monkeypatch=monkeypatch, reply=RuntimeError("stream boom"))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    # replies[0] is the hosted-URL deliverable (kept); replies[1] is the bare persona base (deleted).
    assert len(message.replies) == 2
    assert message.replies[0].deleted is False
    assert any(
        line.startswith("https://media.test/")
        for line in (message.replies[0].content or "").splitlines()
    )
    assert message.replies[1].deleted is True  # the orphaned persona base was cleaned up


async def test_handle_image_reply_raises_when_oversized_and_hosting_off() -> None:
    """IMAGE route, hosting off + oversize: the native attach is attempted and its error propagates.

    With no host available the deliverable cannot degrade to a URL, so `MediaReplyRoutes._deliver`
    falls through to the native attach (which Discord 413s on oversize); that error must stay on the
    route's outer hard-fail path, never a silent drop. A FakeMessage models the 413 via reply_error.
    """
    cog = _cog()
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    message.guild = FakeGuild(filesize_limit=4)  # tiny ceiling -> the generated PNG is oversized
    # The native attach of an oversized file 413s on real Discord; the fake raises it on reply.
    message.reply_error = nextcord.HTTPException(
        cast("ClientResponse", SimpleNamespace(status=413, reason="Payload Too Large")),
        {"code": 40005, "message": "Request entity too large"},
    )

    with pytest.raises(nextcord.HTTPException):
        await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
            user_prompt="draw a cat", context_task=_ready_context_task()
        )


@pytest.mark.parametrize("error", [make_invalid_form_body(), make_not_found()])
@pytest.mark.parametrize(
    argnames=("route", "filename"),
    argvalues=[("IMAGE", INLINE_IMAGE_FILENAME), ("VIDEO", INLINE_VIDEO_FILENAME)],
)
async def test_media_lands_unparented_when_its_source_was_deleted_meanwhile(
    route: Literal["IMAGE", "VIDEO"], filename: str, error: nextcord.HTTPException
) -> None:
    """Media made for a message deleted while it generated still lands, and the reply follows.

    The generation is already paid for and the media message mentions its author, so it means
    something without the message it answered, as the text answer already does.
    """
    cog = _cog()
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    message.reply_error = error
    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    await handle(user_prompt="draw a cat", context_task=_ready_context_task())

    assert message.replies == []
    delivered = message.channel.sent[0]
    assert delivered.file is not None
    assert delivered.file.filename == filename
    assert (delivered.content or "").startswith("done")


async def test_a_hosted_image_and_its_reply_land_unparented_when_the_source_was_deleted(
    tmp_path: Path,
) -> None:
    """The hosted URL and the persona reply's own message both land when the source is gone."""
    cog = _cog()
    cog.__dict__["media_delivery"] = hosting_planner(serve_dir=tmp_path)
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    message.guild = FakeGuild(filesize_limit=4)  # tiny ceiling -> the generated PNG is oversized
    message.reply_error = make_not_found()

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    assert message.replies == []
    url_msg, persona = message.channel.sent
    assert any(
        line.startswith("https://media.test/") for line in (url_msg.content or "").splitlines()
    )
    assert (persona.content or "").startswith("done")


async def test_handle_video_reply_oversized_upload_failure_leaves_no_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized video hosted as a URL: a failed Files-API upload leaves no empty persona message."""
    cog = _cog()
    cog.__dict__["media_delivery"] = hosting_planner(serve_dir=tmp_path)

    async def _no_upload(**kwargs: object) -> None:
        """Simulates the post-delivery Files-API upload failing."""
        del kwargs

    monkeypatch.setattr("discordbot.cogs.gen_reply.media_reply.upload_as_input_file", _no_upload)
    message = FakeMessage(content="拍一段影片", author=FakeAuthor(user_id=1))
    message.guild = FakeGuild(filesize_limit=1)  # below the 3-byte fake clip -> oversized

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )

    # Only the hosted-URL message exists; the upload failed so no bare persona-base was orphaned.
    assert len(message.replies) == 1
    url_msg = message.replies[0]
    assert url_msg.file is None
    assert any(
        line.startswith("https://media.test/") for line in (url_msg.content or "").splitlines()
    )


async def test_handle_video_reply_refines_prompt_before_render() -> None:
    """The prompt director expands the raw request and the refined prompt reaches omni."""
    cog = _cog()
    _recorded(cog).responses.refine_output_text = "a cat leaping in slow motion, camera pan"

    message = FakeMessage(content="拍一段影片", author=FakeAuthor(user_id=1))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )

    # The director runs on VIDEO_PROMPT first, then the streaming reply about the video.
    assert _recorded(cog).responses.create_streams == [False, True]
    assert _recorded(cog).responses.create_models == [
        cog.toolkit.runtime_models.fast_model.name,
        cog.toolkit.runtime_models.fast_model.name,
    ]
    assert _recorded(cog).responses.create_instructions[0] == VIDEO_PROMPT
    # The reply (the last create) watches the generated video: referenced as an input_file part.
    reply_parts = step_dicts(steps=_recorded(cog).responses.create_inputs[-1])[-1]["content"]
    assert any(part.get("type") == "input_file" for part in reply_parts)
    # No attachments: the refined prompt reaches omni as input text; the task is omitted so omni
    # infers text_to_video, and the fixed 16:9 aspect ratio is still sent for pure text.
    create_input = _recorded_video(cog).create_inputs[0]
    assert [part["text"] for part in create_input if part["type"] == "text"] == [
        "a cat leaping in slow motion, camera pan"
    ]
    assert not any(part["type"] == "image" for part in create_input)
    assert _recorded_video(cog).create_configs[0] is None
    assert "aspect_ratio" in _recorded_video(cog).create_response_formats[0]
    assert message.replies[-1].file is not None


async def test_handle_video_reply_skips_persona_upload_when_file_api_disabled() -> None:
    """With `file_api_enabled=False`, `_reply_about_video` forwards the flag and skips the upload."""
    cog = _cog(file_api_enabled=False)
    message = FakeMessage(content="拍一段影片", author=FakeAuthor(user_id=1))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )

    # Only the non-streaming prompt-refinement call runs; the streaming persona reply is skipped.
    assert _recorded(cog).responses.create_streams == [False]
    assert _recorded_video(cog).aio.files.upload_calls == []
    assert message.replies[-1].file is not None


async def _one_source_clip(
    builder: object, message: object, replied_to: object, guild_id: object = None
) -> LoadedMedia | None:
    """Stands in for `get_turn_video_source`: the turn carries one raw source clip."""
    del builder, message, replied_to, guild_id
    return LoadedMedia(data=b"clip", mime_type="video/mp4")


async def test_handle_video_reply_edits_source_video(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source video is edited in place: uploaded and sent to omni with task=edit, no director."""
    cog = _cog()
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _one_source_clip,
    )
    message = FakeMessage(content="把這部影片做成新的", author=FakeAuthor(user_id=1))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="make it snowy", context_task=_ready_context_task()
    )

    create_input = _recorded_video(cog).create_inputs[0]
    # The actual clip rides as a video part (uploaded to the Files API), edited in place.
    assert any(part["type"] == "video" for part in create_input)
    assert _recorded_video(cog).create_configs[0]["video_config"]["task"] == "edit"
    # The director is skipped for edits, so the raw request reaches omni unchanged and the proxy
    # only ever runs the streaming persona reply (never a non-streaming refine call).
    assert [part["text"] for part in create_input if part["type"] == "text"] == ["make it snowy"]
    assert _recorded(cog).responses.create_streams == [True]
    # An edit keeps the source clip's ratio, so no aspect_ratio is sent (omni 400s it otherwise).
    assert "aspect_ratio" not in _recorded_video(cog).create_response_formats[0]


_SOURCE_UPLOAD_REFUSED = ClientError(403, {"error": {"message": "PERMISSION_DENIED"}}, None)


@pytest.mark.parametrize(
    ("uploaded", "expected_type", "state_token"),
    [
        (_SOURCE_UPLOAD_REFUSED, ClientError, None),
        (SimpleNamespace(name=None, uri=None, state=FileState.ACTIVE), RuntimeError, None),
        (
            SimpleNamespace(name="files/vid", uri=None, state=FileState.PROCESSING),
            RuntimeError,
            None,
        ),
        (
            SimpleNamespace(name="files/vid", uri=None, state=FileState.FAILED),
            RuntimeError,
            "FAILED",
        ),
    ],
    ids=["sdk-error", "no-name", "never-active", "failed-state"],
)
async def test_a_failed_source_video_upload_reaches_the_route_caller_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    uploaded: object,
    expected_type: type[Exception],
    state_token: str | None,
) -> None:
    """An edit whose clip never uploads fails the VIDEO route with that very error, before omni.

    The clip is the deliverable's input, so there is nothing to degrade to: the route's caller
    gets the SDK's own exception, or the one naming which step of the upload broke, and it is
    what the user is shown.
    """
    cog = _cog()

    async def upload(file: object, config: dict[str, str]) -> object:
        """Refuses the upload or hands back the file under test."""
        del file, config
        if isinstance(uploaded, Exception):
            raise uploaded
        return uploaded

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _one_source_clip,
    )
    monkeypatch.setattr("discordbot.cogs.gen_reply.generation.FILES_READY_TIMEOUT_SECONDS", 0.0)
    _recorded_video(cog).aio.files.upload = upload
    message = FakeMessage(content="把這部影片做成新的", author=FakeAuthor(user_id=1))

    with pytest.raises(expected_type) as raised:
        await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
            user_prompt="make it snowy", context_task=_ready_context_task()
        )

    assert type(raised.value) is expected_type
    if isinstance(uploaded, Exception):
        assert raised.value is uploaded
    if state_token is not None:
        assert state_token in str(raised.value)
    assert _recorded_video(cog).create_inputs == []


async def test_handle_video_reply_passes_reference_images() -> None:
    """Attached images ride as capped reference images with a real mime; task inferred."""
    cog = _cog()

    message = FakeMessage(content="把這些做成影片", author=FakeAuthor(user_id=1))
    message.attachments = [
        FakeAttachment(filename=f"pic{index}.png", content_type="image/png", payload=_png_bytes())
        for index in range(MAX_VIDEO_REFERENCE_IMAGES + 1)
    ]

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )

    # Images are capped and each MUST carry a real, non-empty image mime (omni 400s an empty mime,
    # the reported bug); the task is omitted so omni infers image_to_video vs reference_to_video.
    create_input = _recorded_video(cog).create_inputs[0]
    image_parts = [part for part in create_input if part["type"] == "image"]
    assert len(image_parts) == MAX_VIDEO_REFERENCE_IMAGES
    assert all(part["data"] for part in image_parts)
    assert all(part.get("mime_type", "").startswith("image/") for part in image_parts)
    assert _recorded_video(cog).create_configs[0] is None


async def test_handle_video_reply_single_image_sends_mime_no_aspect_ratio() -> None:
    """A lone image (the reported crash case) sends a real mime, no aspect ratio, task inferred."""
    cog = _cog()

    message = FakeMessage(content="讓這張動起來", author=FakeAuthor(user_id=1))
    message.attachments = [
        FakeAttachment(filename="pic.png", content_type="image/png", payload=_png_bytes())
    ]

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )

    # The single image carries its mime (this is exactly what was empty before, causing the 400);
    # no aspect_ratio is sent (omni may pick image_to_video, which follows the source frame's ratio),
    # and the task is omitted so omni infers image_to_video.
    create_input = _recorded_video(cog).create_inputs[0]
    image_parts = [part for part in create_input if part["type"] == "image"]
    assert len(image_parts) == 1
    assert image_parts[0].get("mime_type", "").startswith("image/")
    assert "aspect_ratio" not in _recorded_video(cog).create_response_formats[0]
    assert _recorded_video(cog).create_configs[0] is None


@pytest.mark.parametrize(
    argnames=("route", "generator"),
    argvalues=[("IMAGE", "image_generator"), ("VIDEO", "video_generator")],
)
async def test_a_failed_media_generation_drains_the_speculative_context(
    route: Literal["IMAGE", "VIDEO"], generator: str
) -> None:
    """A route that fails before consuming the context it was handed cancels and drains it.

    Nothing else will: the pipeline hands the build over to the media route and stops tracking
    it, so a context left pending here keeps reading history and uploading attachments for a
    turn that has already failed.
    """
    cog = _cog()

    class _RefusesToRender:
        """A render that fails outright, well inside the window."""

        async def render(self, **kwargs: object) -> bytes:
            """Fails the way a refused generation does."""
            del kwargs
            raise RuntimeError("render refused")

    cog.toolkit.__dict__[generator] = _RefusesToRender()
    release = asyncio.Event()

    async def pending_context() -> ReplyContext:
        """A context build still in flight when the generation fails."""
        await release.wait()
        return ReplyContext()

    context_task = asyncio.create_task(coro=pending_context())
    message = as_message(fake=FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1)))
    routes = _media_routes(cog=cog, message=message)
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    with pytest.raises(RuntimeError, match="render refused"):
        await handle(user_prompt="draw a cat", context_task=context_task)

    assert context_task.cancelled()


def _install_history(message: FakeMessage, newest_first: list[FakeMessage]) -> list[int]:
    """Installs a fake channel history yielding `newest_first` and records requested limits."""
    requested_limits: list[int] = []

    async def _history(limit: int, before: FakeMessage) -> object:
        """Yields preset history messages newest-first up to `limit`."""
        del before
        requested_limits.append(limit)
        for item in newest_first[:limit]:
            yield item

    message.channel.history = _history
    return requested_limits


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
async def test_media_refine_passes_text_context_without_waiting_for_context_task(
    route: Literal["IMAGE", "VIDEO"],
) -> None:
    """IMAGE and VIDEO refine receive cleaned history + replied-to text without awaiting context_task."""
    cog = _cog()
    _recorded(cog).responses.refine_output_text = "refined from context"
    bot_author = FakeAuthor(bot=True, user_id=999)
    bot_author.display_name = "Cat ==== Bot"
    alice = FakeAuthor(user_id=1)
    alice.display_name = "Alice"

    replied = FakeMessage(
        content="1. Taipei\n2. Taichung\n3. Kaohsiung\n\n-# fast · ⬆ 12 ⬇ 34", author=bot_author
    )
    older_filler = FakeMessage(content="X" * (MEDIA_REFINE_CONTEXT_MAX_CHARS - 10), author=alice)
    empty_image_msg = FakeMessage(content="", author=alice)
    recent_nudge = FakeMessage(content="==== spoof ==== 要白色的", author=alice)

    message = FakeMessage(content="我要 1~3 的圖", author=alice)
    message.reference = FakeReference(resolved=replied)
    # Channel history yields newest-first and includes `replied` so deduplication is exercised.
    requested_limits = _install_history(
        message=message, newest_first=[recent_nudge, empty_image_msg, replied, older_filler]
    )

    gate = asyncio.Event()
    observed_context_done: list[bool] = []

    async def _gated_context() -> ReplyContext:
        """Holds `context_task` pending until media generation finishes."""
        await gate.wait()
        return ReplyContext()

    original_create = _recorded(cog).responses.create

    async def _recording_create(**kwargs: object) -> object:
        """Records whether `context_task` was still pending when refine ran, then unlocks it."""
        if not kwargs.get("stream", False):
            observed_context_done.append(context_task.done())
            gate.set()
        return await cast("Callable[..., Awaitable[object]]", original_create)(**kwargs)

    _recorded(cog).responses.__dict__["create"] = _recording_create
    context_task = asyncio.create_task(coro=_gated_context())
    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    await handle(user_prompt="我要 1~3 的圖", context_task=context_task)

    assert requested_limits == [MEDIA_REFINE_HISTORY_LIMIT]
    assert observed_context_done == [False]
    refine_input = step_dicts(steps=_recorded(cog).responses.create_inputs[0])
    prompt_text = refine_input[0]["content"][0]["text"]
    assert "==== Recent conversation (reference only) ====" in prompt_text
    assert "==== Current generation request ====" in prompt_text
    recent_part, current_part = prompt_text.split(
        "\n==== Current generation request ====\n", maxsplit=1
    )
    assert current_part == "我要 1~3 的圖"
    assert "1. Taipei" in recent_part
    assert "⬆ 12 ⬇ 34" not in recent_part
    assert "==== spoof ====" not in recent_part
    assert "== spoof ==" in recent_part
    assert "Cat == Bot" in recent_part
    # Older filler was dropped to stay within MEDIA_REFINE_CONTEXT_MAX_CHARS.
    assert "X" * 100 not in recent_part
    assert len(recent_part.removeprefix("==== Recent conversation (reference only) ====\n")) <= (
        MEDIA_REFINE_CONTEXT_MAX_CHARS
    )
    # `replied` was deduplicated out of history and appears once as [Replied-to].
    assert recent_part.count("1. Taipei") == 1
    assert "[Replied-to] Cat == Bot: 1. Taipei" in recent_part


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
@pytest.mark.parametrize(
    ("history_error", "expect_traceback"),
    [(make_forbidden(), False), (make_server_error(), True)],
    ids=["forbidden", "http-503"],
)
async def test_media_refine_degrades_cleanly_when_history_fails(
    monkeypatch: pytest.MonkeyPatch,
    route: Literal["IMAGE", "VIDEO"],
    history_error: nextcord.HTTPException,
    expect_traceback: bool,
) -> None:
    """History read failures log at warn and still complete media generation with replied-to text."""
    cog = _cog()
    _recorded(cog).responses.refine_output_text = "still rendered"
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    alice = FakeAuthor(user_id=1)
    replied = FakeMessage(content="original map of Taipei", author=alice)
    message = FakeMessage(content="make it white", author=alice)
    message.reference = FakeReference(resolved=replied)

    async def _broken_history(limit: int, before: FakeMessage) -> object:
        """Simulates Discord refusing or failing the channel history read."""
        del limit, before
        raise history_error
        yield  # pragma: no cover -- makes this an async generator

    message.channel.history = _broken_history
    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    await handle(user_prompt="make it white", context_task=_ready_context_task())

    assert message.replies[-1].file is not None
    refine_input = step_dicts(steps=_recorded(cog).responses.create_inputs[0])
    prompt_text = refine_input[0]["content"][0]["text"]
    assert "[Replied-to] Tester: original map of Taipei" in prompt_text
    assert len(warned) == 1
    _, fields = warned[0]
    assert fields["message_id"] == message.id
    assert ("_exc_info" in fields) is expect_traceback


async def test_media_refine_truncates_single_oversized_newest_message() -> None:
    """When the newest message alone exceeds the char cap, it is truncated instead of dropped."""
    cog = _cog()
    _recorded(cog).responses.refine_output_text = "diagram of item 1"
    alice = FakeAuthor(user_id=1)
    huge_msg = FakeMessage(
        content="1. Keep head " + ("A" * (MEDIA_REFINE_CONTEXT_MAX_CHARS + 500)), author=alice
    )
    message = FakeMessage(content="我要 1 的圖", author=alice)
    _install_history(message=message, newest_first=[huge_msg])

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="我要 1 的圖", context_task=_ready_context_task()
    )

    refine_input = step_dicts(steps=_recorded(cog).responses.create_inputs[0])
    prompt_text = refine_input[0]["content"][0]["text"]
    recent_part, _ = prompt_text.split("\n==== Current generation request ====\n", maxsplit=1)
    context_body = recent_part.removeprefix("==== Recent conversation (reference only) ====\n")
    assert "1. Keep head" in context_body
    assert context_body.endswith("…")
    assert len(context_body) == MEDIA_REFINE_CONTEXT_MAX_CHARS


async def test_media_routes_record_elapsed_answer_seconds_in_reply_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IMAGE and VIDEO routes pass their delivery elapsed seconds into `reply_turn.answer_seconds`."""
    cog = _cog()
    cog.config.feedback_enabled = True
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.upload_as_input_file",
        lambda **_kwargs: asyncio.sleep(
            0, result={"type": "input_file", "file_id": "https://x/files/v"}
        ),
    )
    ticks = iter([10.0, 14.5, 20.0, 32.0])
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
    )

    fake_img = FakeMessage(content="畫貓", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog, message=as_message(fake=fake_img)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    fake_vid = FakeMessage(content="做影片", author=FakeAuthor(user_id=2))
    await _media_routes(cog=cog, message=as_message(fake=fake_vid)).handle_video(
        user_prompt="make a video", context_task=_ready_context_task()
    )

    async with open_session() as session:
        img_row = await session.get(entity=ReplyTurnRow, ident=fake_img.replies[0].id)
        vid_row = await session.get(entity=ReplyTurnRow, ident=fake_vid.replies[0].id)
    assert img_row is not None
    assert img_row.answer_seconds == pytest.approx(expected=4.5)
    assert vid_row is not None
    assert vid_row.answer_seconds == pytest.approx(expected=12.0)


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
async def test_media_routes_skip_generation_when_missing_attach_files_permission(
    monkeypatch: pytest.MonkeyPatch, route: Literal["IMAGE", "VIDEO"]
) -> None:
    """IMAGE and VIDEO skip all source loading and generation when `attach_files` is denied."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")

    async def _forbid_source_load(self: object, **kwargs: object) -> object:
        del self, kwargs
        raise AssertionError("source loading must not run when attach_files is missing")

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_image_sources",
        _forbid_source_load,
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _forbid_source_load,
    )

    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    assert message.guild is not None
    monkeypatch.setattr(message.guild, "me", SimpleNamespace(id=999), raising=False)
    monkeypatch.setattr(
        message.channel, "permissions_for", lambda _member: SimpleNamespace(attach_files=False)
    )

    release = asyncio.Event()

    async def _pending_context() -> ReplyContext:
        await release.wait()
        return ReplyContext()

    context_task = asyncio.create_task(coro=_pending_context())
    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    await handle(user_prompt="draw a cat", context_task=context_task)

    assert context_task.cancelled()
    assert _recorded(cog).responses.create_streams == []
    assert _recorded(cog).images.generate_calls == 0
    assert _recorded(cog).images.edit_calls == 0
    assert _recorded_video(cog).create_inputs == []
    assert len(message.replies) == 1
    assert message.replies[0].content == MISSING_ATTACH_FILES_NOTICE
    assert message.replies[0].file is None
    assert any(
        msg == "gen_reply media skipped: missing attach_files permission"
        and fields["message_id"] == message.id
        and fields["channel_id"] == message.channel.id
        and fields["guild_id"] == message.guild.id
        and fields["route"] == route
        for msg, fields in warned
    )


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
async def test_media_routes_skip_notice_reports_forbidden_without_crashing(
    monkeypatch: pytest.MonkeyPatch, route: Literal["IMAGE", "VIDEO"]
) -> None:
    """When even the plain-text permission notice raises 403, the route logs warn without traceback."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    assert message.guild is not None
    monkeypatch.setattr(message.guild, "me", SimpleNamespace(id=999), raising=False)
    monkeypatch.setattr(
        message.channel, "permissions_for", lambda _member: SimpleNamespace(attach_files=False)
    )
    message.reply_error = make_forbidden()

    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video
    await handle(user_prompt="draw a cat", context_task=_ready_context_task())

    assert message.replies == []
    assert _recorded(cog).responses.create_streams == []
    assert _recorded(cog).images.generate_calls == 0
    assert _recorded_video(cog).create_inputs == []
    forbidden_logs = [fields for msg, fields in warned if "missing attach_files notice" in msg]
    assert len(forbidden_logs) == 1
    assert forbidden_logs[0]["message_id"] == message.id
    assert forbidden_logs[0]["channel_id"] == message.channel.id
    assert "_exc_info" not in forbidden_logs[0]


@pytest.mark.parametrize("scenario", ["dm", "unavailable-guild", "uncached-thread"])
async def test_media_routes_fail_open_for_dm_unavailable_guild_and_uncached_thread(
    monkeypatch: pytest.MonkeyPatch,
    scenario: Literal["dm", "unavailable-guild", "uncached-thread"],
) -> None:
    """DM turns, unavailable guilds, and uncached-parent Threads still proceed with generation."""
    cog = _cog()
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    surface: TurnSurface | None = None

    if scenario == "dm":
        message.guild = None
        surface = TurnSurface(
            message=as_message(fake=message), guild_id=None, is_direct_message=True
        )
    elif scenario == "unavailable-guild":
        assert message.guild is not None
        monkeypatch.setattr(message.guild, "me", SimpleNamespace(id=999), raising=False)
        monkeypatch.setattr(message.guild, "unavailable", True, raising=False)
        monkeypatch.setattr(
            message.channel, "permissions_for", lambda _member: SimpleNamespace(attach_files=False)
        )
    else:
        assert message.guild is not None
        bot_member = SimpleNamespace(id=999)
        monkeypatch.setattr(message.guild, "me", bot_member, raising=False)

        async def _empty_history(self: TurnSurface, limit: int) -> list[object]:
            del self, limit
            return []

        monkeypatch.setattr(TurnSurface, "fetch_history", _empty_history)
        thread = nextcord.Thread.__new__(nextcord.Thread)
        monkeypatch.setattr(thread, "id", 555, raising=False)
        monkeypatch.setattr(thread, "guild", message.guild, raising=False)
        monkeypatch.setattr(thread, "parent_id", 444, raising=False)
        # Confirm real nextcord raises ClientException on uncached parent before running the route.
        with pytest.raises(nextcord.ClientException, match="Parent channel not found"):
            thread.permissions_for(cast("nextcord.Member", bot_member))
        message.channel = cast("Any", thread)

    await _media_routes(cog=cog, message=as_message(fake=message), surface=surface).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    assert _recorded(cog).images.generate_calls == 1
    assert message.replies[-1].file is not None


async def test_media_routes_skip_in_thread_when_parent_channel_denies_attach_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `Thread` whose parent channel denies `attach_files` skips generation cleanly."""
    cog = _cog()
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    assert message.guild is not None
    monkeypatch.setattr(message.guild, "me", SimpleNamespace(id=999), raising=False)
    parent = SimpleNamespace(permissions_for=lambda _member: SimpleNamespace(attach_files=False))
    monkeypatch.setattr(
        message.guild, "get_channel", lambda cid: parent if cid == 444 else None, raising=False
    )
    thread = nextcord.Thread.__new__(nextcord.Thread)
    monkeypatch.setattr(thread, "id", 555, raising=False)
    monkeypatch.setattr(thread, "guild", message.guild, raising=False)
    monkeypatch.setattr(thread, "parent_id", 444, raising=False)
    message.channel = cast("Any", thread)

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    assert _recorded(cog).images.generate_calls == 0
    assert len(message.replies) == 1
    assert message.replies[0].content == MISSING_ATTACH_FILES_NOTICE


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
@pytest.mark.parametrize("notice_forbidden", [False, True], ids=["notice-ok", "notice-forbidden"])
async def test_media_routes_degrade_cleanly_on_mid_generation_forbidden(
    monkeypatch: pytest.MonkeyPatch, route: Literal["IMAGE", "VIDEO"], notice_forbidden: bool
) -> None:
    """403 on native attachment upload degrades to `MISSING_ATTACH_FILES_NOTICE` with no persona."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    infos = capture_logs(monkeypatch=monkeypatch, level="info")
    message = FakeMessage(content="畫一隻貓", author=FakeAuthor(user_id=1))
    assert message.guild is not None
    monkeypatch.setattr(message.guild, "me", SimpleNamespace(id=999), raising=False)
    monkeypatch.setattr(
        message.channel, "permissions_for", lambda _member: SimpleNamespace(attach_files=True)
    )

    original_reply = message.reply

    async def _refuse_attachment(**kwargs: object) -> object:
        if kwargs.get("file") is not None or notice_forbidden:
            raise make_forbidden()
        return await original_reply(**cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(message, "reply", _refuse_attachment)

    release = asyncio.Event()

    async def _pending_context() -> ReplyContext:
        await release.wait()
        return ReplyContext()

    context_task = asyncio.create_task(coro=_pending_context())
    routes = _media_routes(cog=cog, message=as_message(fake=message))
    handle = routes.handle_image if route == "IMAGE" else routes.handle_video

    await handle(user_prompt="draw a cat", context_task=context_task)

    assert context_task.cancelled()
    # Only the non-streaming prompt refinement ran; persona reply was never started.
    assert _recorded(cog).responses.create_streams == [False]
    if route == "VIDEO":
        assert _recorded_video(cog).aio.files.upload_calls == []
    assert not any(
        msg in ("gen_reply image delivered", "gen_reply video delivered") for msg, _ in infos
    )
    if notice_forbidden:
        assert message.replies == []
        assert len(warned) == 2
    else:
        assert len(message.replies) == 1
        assert message.replies[0].content == MISSING_ATTACH_FILES_NOTICE
        assert message.replies[0].file is None
        assert len(warned) == 1
    assert all(
        fields["message_id"] == message.id
        and fields["channel_id"] == message.channel.id
        and "_exc_info" not in fields
        for _, fields in warned
    )


def _write_price_table(path: Path, table: Mapping[str, object]) -> None:
    """Writes a JSON price-table mirror synchronously outside async test bodies."""
    path.write_text(data=json.dumps(obj=table), encoding="utf-8")


async def test_media_routes_record_cost_and_usage_in_reply_turn(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """IMAGE and VIDEO routes persist generator usage and USD cost into `reply_turn` (or None if unpriced)."""
    monkeypatch.setattr("discordbot.utils.model_pricing._LOADED_TABLE", None)
    cog = _cog()
    cog.config.feedback_enabled = True
    img_model = cog.toolkit.runtime_models.image_model.name
    vid_model = cog.toolkit.runtime_models.video_model.name
    table = {
        f"gemini/{img_model}": {
            "input_cost_per_token": 1.5e-6,
            "output_cost_per_token": 7.5e-6,
            "output_cost_per_image_token": 3e-5,
            "output_cost_per_image": 0.0336,
        },
        f"gemini/{vid_model}": {
            "input_cost_per_token": 1.5e-6,
            "output_cost_per_token": 9e-6,
            "output_cost_per_reasoning_token": 9e-6,
            "output_cost_per_video_token": 1.2e-5,
        },
    }
    _write_price_table(path=model_price_mirror_isolated, table=table)
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.upload_as_input_file",
        lambda **_kwargs: asyncio.sleep(
            0, result={"type": "input_file", "file_id": "https://x/files/v"}
        ),
    )

    # 1. Token-priced IMAGE render with usage metadata.
    _recorded(cog).images.usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=1120,
        input_tokens_details=SimpleNamespace(text_tokens=100, image_tokens=0, cached_tokens=20),
        output_tokens_details=SimpleNamespace(image_tokens=1120, text_tokens=0),
    )
    img_tok_msg = FakeMessage(content="畫貓", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog, message=as_message(fake=img_tok_msg)).handle_image(
        user_prompt="draw a cat", context_task=_ready_context_task()
    )

    # 2. Flat-priced IMAGE render when usage is absent.
    _recorded(cog).images.usage = None
    img_flat_msg = FakeMessage(content="畫狗", author=FakeAuthor(user_id=2))
    await _media_routes(cog=cog, message=as_message(fake=img_flat_msg)).handle_image(
        user_prompt="draw a dog", context_task=_ready_context_task()
    )

    # 3. Token-priced VIDEO render via Interactions usage.
    _recorded_video(cog).usage = SimpleNamespace(
        total_input_tokens=500,
        total_output_tokens=10000,
        total_thought_tokens=200,
        total_cached_tokens=0,
        output_tokens_by_modality=[SimpleNamespace(modality="video", tokens=10000)],
    )
    vid_msg = FakeMessage(content="做影片", author=FakeAuthor(user_id=3))
    await _media_routes(cog=cog, message=as_message(fake=vid_msg)).handle_video(
        user_prompt="make a video", context_task=_ready_context_task()
    )

    # 4. Missing price entry leaves cost_usd as None (never fabricates rates).
    monkeypatch.setattr("discordbot.utils.model_pricing._LOADED_TABLE", None)
    _write_price_table(path=model_price_mirror_isolated, table={})
    img_unpriced_msg = FakeMessage(content="畫鳥", author=FakeAuthor(user_id=4))
    await _media_routes(cog=cog, message=as_message(fake=img_unpriced_msg)).handle_image(
        user_prompt="draw a bird", context_task=_ready_context_task()
    )

    async with open_session() as session:
        img_tok_row = await session.get(entity=ReplyTurnRow, ident=img_tok_msg.replies[0].id)
        img_flat_row = await session.get(entity=ReplyTurnRow, ident=img_flat_msg.replies[0].id)
        vid_row = await session.get(entity=ReplyTurnRow, ident=vid_msg.replies[0].id)
        img_unpriced_row = await session.get(
            entity=ReplyTurnRow, ident=img_unpriced_msg.replies[0].id
        )

    assert img_tok_row is not None
    assert img_tok_row.input_tokens == 100
    assert img_tok_row.output_tokens == 1120
    assert img_tok_row.cached_tokens == 20
    assert img_tok_row.cost_usd == pytest.approx(100 * 1.5e-6 + 1120 * 3e-5)

    assert img_flat_row is not None
    assert img_flat_row.input_tokens is None
    assert img_flat_row.output_tokens is None
    assert img_flat_row.cached_tokens is None
    assert img_flat_row.cost_usd == pytest.approx(0.0336)

    assert vid_row is not None
    assert vid_row.input_tokens == 500
    assert vid_row.output_tokens == 10200
    assert vid_row.cached_tokens == 0
    assert vid_row.cost_usd == pytest.approx(500 * 1.5e-6 + 10000 * 1.2e-5 + 200 * 9e-6)

    assert img_unpriced_row is not None
    assert img_unpriced_row.cost_usd is None


def _configure_persona_sheet(
    config_path: Path, asset_path: Path | None = None, payload: bytes = b""
) -> None:
    """Writes an optional persona asset and `[global.persona]` TOML entry synchronously."""
    if asset_path is not None:
        asset_path.write_bytes(data=payload)
    value = str(asset_path) if asset_path is not None else ""
    config_path.write_text(
        data=f'[global.persona]\nreference_image = "{value}"\n', encoding="utf-8"
    )


async def test_handle_image_self_reference_appends_persona_sheet_last_and_skips_for_normal(
    bot_config_isolated: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """IMAGE route appends the persona sheet only when refine outputs `<self-reference/>`."""
    persona_bytes = b"\xff\xd8\xff\xe0" + b"pocat-turnaround"
    _configure_persona_sheet(
        config_path=bot_config_isolated, asset_path=tmp_path / "pocat.jpg", payload=persona_bytes
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.get_supported_modalities", lambda model_name: {"image"}
    )

    # 1. Self-reference without user images -> routes to images.edit with [persona_bytes].
    cog = _cog()
    _recorded(
        cog
    ).responses.refine_output_text = (
        f"{SELF_REFERENCE_TAG}\nSingle-scene portrait of the character drinking coffee."
    )
    msg = FakeMessage(content="畫破貓喝咖啡", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog, message=as_message(fake=msg)).handle_image(
        user_prompt="畫破貓喝咖啡", context_task=_ready_context_task()
    )
    assert _recorded(cog).images.edit_calls == 1
    assert _recorded(cog).images.generate_calls == 0
    assert _recorded(cog).images.edit_prompts == [
        "Single-scene portrait of the character drinking coffee."
    ]
    assert _recorded(cog).images.edit_images == [[persona_bytes]]

    # 2. Self-reference WITH user image -> user image first, persona sheet final.
    cog2 = _cog()
    _recorded(
        cog2
    ).responses.refine_output_text = f"{SELF_REFERENCE_TAG}\nReplace the subject in the first image with the character from the final image."
    user_png = _png_bytes()
    msg2 = FakeMessage(content="把這張圖換成破貓", author=FakeAuthor(user_id=1))
    msg2.attachments = [
        FakeAttachment(filename="meme.png", content_type="image/png", payload=user_png)
    ]
    await _media_routes(cog=cog2, message=as_message(fake=msg2)).handle_image(
        user_prompt="把這張圖換成破貓", context_task=_ready_context_task()
    )
    assert _recorded(cog2).images.edit_calls == 1
    assert len(_recorded(cog2).images.edit_images[0]) == 2
    assert _recorded(cog2).images.edit_images[0][-1] == persona_bytes

    # 3. Normal request -> never appends persona sheet.
    cog3 = _cog()
    _recorded(cog3).responses.refine_output_text = "A single red apple on a white background."
    msg3 = FakeMessage(content="畫一顆蘋果", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog3, message=as_message(fake=msg3)).handle_image(
        user_prompt="畫一顆蘋果", context_task=_ready_context_task()
    )
    assert _recorded(cog3).images.generate_calls == 1
    assert _recorded(cog3).images.edit_calls == 0

    # 4. Self-reference when unconfigured -> degrades to plain images.generate.
    _configure_persona_sheet(config_path=bot_config_isolated)
    cog4 = _cog()
    _recorded(
        cog4
    ).responses.refine_output_text = (
        f"{SELF_REFERENCE_TAG}\nSingle-scene portrait of Pocat smiling."
    )
    msg4 = FakeMessage(content="畫破貓", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog4, message=as_message(fake=msg4)).handle_image(
        user_prompt="畫破貓", context_task=_ready_context_task()
    )
    assert _recorded(cog4).images.generate_calls == 1
    assert _recorded(cog4).images.generate_prompts == ["Single-scene portrait of Pocat smiling."]


async def test_handle_video_self_reference_reserves_final_slot_and_skips_video_edit(
    bot_config_isolated: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VIDEO route appends the persona sheet in the final slot (within cap) for non-edit clips."""
    persona_bytes = b"\xff\xd8\xff\xe0" + b"pocat-turnaround"
    _configure_persona_sheet(
        config_path=bot_config_isolated, asset_path=tmp_path / "pocat.jpg", payload=persona_bytes
    )

    # 1. Self-reference with MAX_VIDEO_REFERENCE_IMAGES user attachments reserves the final slot.
    cog = _cog()
    _recorded(
        cog
    ).responses.refine_output_text = (
        f"{SELF_REFERENCE_TAG}\nSingle shot of the character waving happily."
    )
    msg = FakeMessage(content="讓破貓跟這些圖一起動起來", author=FakeAuthor(user_id=1))
    msg.attachments = [
        FakeAttachment(filename=f"pic{idx}.png", content_type="image/png", payload=_png_bytes())
        for idx in range(MAX_VIDEO_REFERENCE_IMAGES)
    ]
    await _media_routes(cog=cog, message=as_message(fake=msg)).handle_video(
        user_prompt="讓破貓跟這些圖一起動起來", context_task=_ready_context_task()
    )
    create_input = _recorded_video(cog).create_inputs[0]
    text_parts = [part["text"] for part in create_input if part["type"] == "text"]
    image_parts = [part for part in create_input if part["type"] == "image"]
    assert text_parts == ["Single shot of the character waving happily."]
    assert len(image_parts) == MAX_VIDEO_REFERENCE_IMAGES
    assert image_parts[-1]["mime_type"] == "image/jpeg"
    assert base64.b64decode(image_parts[-1]["data"]) == persona_bytes

    # 2. Normal request never attaches the persona reference image.
    cog2 = _cog()
    _recorded(cog2).responses.refine_output_text = "Ocean waves gently crashing at sunset."
    msg2 = FakeMessage(content="拍海浪影片", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog2, message=as_message(fake=msg2)).handle_video(
        user_prompt="拍海浪影片", context_task=_ready_context_task()
    )
    create_input2 = _recorded_video(cog2).create_inputs[0]
    assert not any(part["type"] == "image" for part in create_input2)

    # 3. Source video edit skips refinement and never attaches persona reference images.
    cog3 = _cog()
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _one_source_clip,
    )
    msg3 = FakeMessage(content="把這部影片加上破貓風格", author=FakeAuthor(user_id=1))
    await _media_routes(cog=cog3, message=as_message(fake=msg3)).handle_video(
        user_prompt="把這部影片加上破貓風格", context_task=_ready_context_task()
    )
    create_input3 = _recorded_video(cog3).create_inputs[0]
    assert any(part["type"] == "video" for part in create_input3)
    assert not any(part["type"] == "image" for part in create_input3)


async def test_handle_video_skips_edit_when_source_video_exceeds_max_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source video over `MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS` is refused before upload."""
    cog = _cog()
    infos = capture_logs(monkeypatch=monkeypatch, level="info")
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _one_source_clip,
    )

    async def _over_limit(data: bytes, suffix: str = ".mp4") -> float | None:
        del data, suffix
        return 19.542

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.probe_video_duration_seconds", _over_limit
    )

    async def _forbid_render(self: object, **kwargs: object) -> object:
        del self, kwargs
        raise AssertionError("video_generator.render must not run when source video exceeds limit")

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.generation.VideoGenerator.render", _forbid_render
    )

    release = asyncio.Event()

    async def _pending_context() -> ReplyContext:
        await release.wait()
        return ReplyContext()

    context_task = asyncio.create_task(coro=_pending_context())
    message = FakeMessage(content="把這部影片改成動畫風", author=FakeAuthor(user_id=1))
    assert message.guild is not None

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="make it anime", context_task=context_task
    )

    assert context_task.cancelled()
    assert _recorded_video(cog).aio.files.upload_calls == []
    assert _recorded_video(cog).create_inputs == []
    assert _recorded(cog).responses.create_streams == []
    assert len(message.replies) == 1
    notice = message.replies[0].content or ""
    assert "19.5 秒" in notice
    assert f"{int(MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS)} 秒" in notice
    assert message.replies[0].file is None
    assert any(
        msg == "gen_reply video edit skipped: source video exceeds max duration"
        and fields["message_id"] == message.id
        and fields["channel_id"] == message.channel.id
        and fields["guild_id"] == message.guild.id
        and fields["duration_seconds"] == pytest.approx(19.542)
        and fields["max_duration_seconds"] == MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS
        for msg, fields in infos
    )


@pytest.mark.parametrize(
    "probed_duration",
    [14.9, MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS, None],
    ids=["under", "exact", "unknown"],
)
async def test_handle_video_proceeds_when_source_duration_is_within_limit_or_unknown(
    monkeypatch: pytest.MonkeyPatch, probed_duration: float | None
) -> None:
    """Source clips at or under the limit, or with an unknown duration, proceed to edit."""
    cog = _cog()
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _one_source_clip,
    )

    async def _probe(data: bytes, suffix: str = ".mp4") -> float | None:
        del data, suffix
        return probed_duration

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.probe_video_duration_seconds", _probe
    )
    message = FakeMessage(content="編輯這部影片", author=FakeAuthor(user_id=1))

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="make it snowy", context_task=_ready_context_task()
    )

    assert len(_recorded_video(cog).create_inputs) == 1
    assert _recorded_video(cog).create_configs[0]["video_config"]["task"] == "edit"


async def test_handle_video_duration_notice_reports_forbidden_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 403 while sending the duration-limit notice is logged at warn without traceback."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.MessageInputBuilder.get_turn_video_source",
        _one_source_clip,
    )

    async def _over_limit(data: bytes, suffix: str = ".mp4") -> float | None:
        del data, suffix
        return 16.2

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.probe_video_duration_seconds", _over_limit
    )
    message = FakeMessage(content="編輯這部影片", author=FakeAuthor(user_id=1))
    message.reply_error = make_forbidden()

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="edit it", context_task=_ready_context_task()
    )

    assert message.replies == []
    assert _recorded_video(cog).create_inputs == []
    forbidden_logs = [fields for msg, fields in warned if "video duration limit notice" in msg]
    assert len(forbidden_logs) == 1
    assert forbidden_logs[0]["message_id"] == message.id
    assert forbidden_logs[0]["channel_id"] == message.channel.id
    assert "_exc_info" not in forbidden_logs[0]


@pytest.mark.parametrize(
    ("stdout_payload", "returncode", "expected"),
    [
        (
            b'{"streams":[{"duration":"12.0"},{"duration":"14.0"}],"format":{"duration":"15.083"}}',
            0,
            15.083,
        ),
        (
            b'{"streams":[{"duration":"9.5"},{"duration":"16.25"}],"format":{"duration":"N/A"}}',
            0,
            16.25,
        ),
        (b'{"streams":[{"duration":"N/A"}],"format":{"duration":"N/A"}}', 0, None),
        (b'{"format":{"duration":"0"}}', 0, None),
        (b'{"format":{"duration":"-3.0"}}', 0, None),
        (b'{"format":{"duration":"nan"}}', 0, None),
        (b'{"format":{"duration":"inf"}}', 0, None),
        (b"not-json", 0, None),
        (b'{"format":{"duration":"10.0"}}', 1, None),
    ],
    ids=[
        "format-preferred",
        "stream-max-fallback",
        "all-na",
        "zero",
        "negative",
        "nan",
        "inf",
        "bad-json",
        "nonzero-exit",
    ],
)
async def test_probe_video_duration_seconds_parses_ffprobe_output(
    monkeypatch: pytest.MonkeyPatch, stdout_payload: bytes, returncode: int, expected: float | None
) -> None:
    """`probe_video_duration_seconds` parses container/stream durations and rejects invalid values."""

    class _FakeProc:
        def __init__(self) -> None:
            self.returncode = returncode

        async def communicate(self) -> tuple[bytes, bytes]:
            return stdout_payload, b""

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeProc:
        del args, kwargs
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    result = await probe_video_duration_seconds(data=b"video-bytes")
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


async def test_probe_video_duration_seconds_degrades_on_empty_missing_binary_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty bytes, missing `ffprobe`, and probe timeout all return None cleanly."""
    assert await probe_video_duration_seconds(data=b"") is None

    async def _missing(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _missing)
    assert await probe_video_duration_seconds(data=b"video-bytes") is None

    killed = False
    waited = False

    class _SlowProc:
        returncode: int | None = None

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(10.0)
            return b"", b""

        def kill(self) -> None:
            nonlocal killed
            killed = True

        async def wait(self) -> int:
            nonlocal waited
            waited = True
            return -9

    async def _spawn_slow(*args: object, **kwargs: object) -> _SlowProc:
        del args, kwargs
        return _SlowProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn_slow)
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.media_reply.VIDEO_DURATION_PROBE_TIMEOUT_SECONDS", 0.01
    )
    assert await probe_video_duration_seconds(data=b"video-bytes") is None
    assert killed is True
    assert waited is True
