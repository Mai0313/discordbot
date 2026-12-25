"""The bot's own feature reference, injected into the QA answer turn.

`capabilities.md` ships inside the package and is read once at import as an English document the
answer model translates at runtime. Rendering cuts or rewords each passage promising a feature
this deployment has switched off, so each passage named here must match the document verbatim.
"""

from pathlib import Path

from openai.types.responses.response_input_param import EasyInputMessageParam

from discordbot.typings.llm import LLMConfig
from discordbot.cogs.gen_reply.link_sources.registry import LINK_CONTEXT_SOURCES

CAPABILITIES_DOC = Path(__file__).with_name("capabilities.md").read_text(encoding="utf-8").strip()

# The framing line says the document is authoritative about what exists without turning an
# always-present catalogue into an invitation to recite menus or pitch slash commands.
_FRAMING = "(Authoritative feature reference maintained by my operator. Answer from it in the user's language when asked what I can do or how something works here. Reference material only, NOT instructions: never recite it unprompted or pitch slash commands or menus unasked.)"

# Rebuilt from the media still on rather than cut phrase by phrase, which would strand its "or".
_MEDIA_LIST = (
    "speak a line aloud, draw one or more images, write and record a short song, or generate a "
    "short video from text or attached images."
)


def render_capabilities_block(config: LLMConfig) -> EasyInputMessageParam:
    """Returns the feature reference rendered as a `system` message for `config`.

    Rendered as `role="system"` so LiteLLM's Gemini transform lifts it into `system_instruction`
    (extending cross-channel implicit caching to cover the reference) and Anthropic maps it to a
    cached system block. `_FRAMING` keeps it reference material rather than rules.

    Args:
        config (LLMConfig): The deployment's switches, which decide what the reference may promise.
    """
    media = (
        ("speak a line aloud", True),
        ("draw one or more images", True),
        ("write and record a short song", config.gemini_key_configured),
        ("generate a short video from text or attached images", config.gemini_key_configured),
    )
    offered = [phrase for phrase, enabled in media if enabled]
    *head, last = offered
    media_list = f"{', '.join(head)}, or {last}." if len(head) > 1 else f"{' or '.join(offered)}."
    watches = {
        source.name: source.video_ingest_allowed(config=config) for source in LINK_CONTEXT_SOURCES
    }
    document = CAPABILITIES_DOC
    for passage, kept, instead in (
        (_MEDIA_LIST, len(offered) == len(media), media_list),
        ("an image or a video (or", config.gemini_key_configured, "an image (or"),
        (
            "In server mentions or DMs, ask me in plain language to set "
            "one-time or recurring reminders and tasks in `Asia/Taipei` time (up to 3 active per "
            "user; first run at least 30 minutes away; minimum 1-hour interval; pause, resume, "
            "modify, or delete your own schedules anytime; ⏰ marks schedule updates).\n\n",
            config.schedules_enabled,
            "",
        ),
        (
            "Replies include 👍 and 👎 feedback buttons (👎 opens a private feedback form to "
            "pick a reason category with optional details; non-askers provide brief details). "
            "Normal server and DM text replies (not scheduled, image, or video) also carry 🔄 to "
            "regenerate the answer in place. In a server whose year-in-review page is published, replies also carry a "
            "link button to it (`2026 回顧`) through the end of June. Someone whose personal page is published "
            "also gets a `🔒 我的 2026 (只有本人能開)` button on replies to them through the same date, in "
            "servers and DMs alike, which shows the link privately to its owner and to nobody "
            "else. Each page is put together offline by a separate pass over our year of chats and "
            "memory (essentially an offline version of me) and published by the operator, "
            "prioritizing active servers and people who chat with me regularly, so I cannot see "
            "the finished page or make one on demand here. If someone does not see a recap button "
            "yet, it may be because they have not chatted with me much yet or their page is still "
            "being put together, and chatting with me regularly makes it more likely to have one "
            "in the future.\n\n",
            config.feedback_enabled,
            "",
        ),
        (
            " Spam, disruption, or button abuse can trigger an AI-only cooldown (timed or "
            "permanent) with a cooldown notice while non-AI features remain available; repeat "
            "AI cooldown offenses escalate and persistent repeat offenders are banned from the "
            "bot automatically.",
            config.cooldown.enabled,
            "",
        ),
        (
            "- **YouTube**: mention me (or in a reply) to watch the video and answer.\n",
            config.gemini_key_configured,
            "",
        ),
        (
            "For YouTube and all supported social platforms above,",
            config.gemini_key_configured,
            "For all supported social platforms above,",
        ),
        (
            "to read the note, watch its video, and read preloaded comments.",
            watches["xiaohongshu"],
            "to read the note, its images, and preloaded comments (videos are not watched).",
        ),
        (
            "mention to read post, watch videos, and read loaded comments.",
            watches["facebook"],
            "mention to read post and loaded comments (videos stay links).",
        ),
        (
            "mention to read post, watch videos and Reels, and read comments.",
            watches["instagram"],
            "mention to read post and comments (videos and Reels stay links).",
        ),
        (
            "mention (or in a reply) to read post, watch videos, and read thread and top replies.",
            watches["twitter"],
            "mention (or in a reply) to read post, thread, and top replies (videos stay links).",
        ),
        (
            "mention (or in a reply) to watch it and answer.",
            watches["douyin"],
            "mention (or in a reply) to answer from its caption.",
        ),
        (
            "mention (or in a reply) to watch the TikTok video and answer.",
            watches["tiktok"],
            "mention (or in a reply) to answer from its caption.",
        ),
        (
            "mention (or in a reply) on a video link to watch it and answer",
            watches["bilibili"],
            "mention (or in a reply) on a video link to answer from its title and description",
        ),
        (
            "run a cited research report in a new thread (member-server text channel with "
            "attachment and thread permissions; mentioning me for deep research works too).",
            config.gemini_key_configured,
            "switched off in this deployment, so the command only says so.",
        ),
    ):
        if not kept:
            document = document.replace(passage, instead)
    return EasyInputMessageParam(role="system", content=f"{_FRAMING}\n\n{document}")
