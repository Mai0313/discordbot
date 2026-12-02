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

# The framing line says the document is authoritative about what exists while leaving the
# decision to bring any of it up to the reply itself: a catalogue injected on every turn
# otherwise reads as an invitation to advertise.
_FRAMING = "(My own feature reference, maintained by my operator and accurate about what I can do. Answer from it when someone asks what I am capable of or how to do something here, and translate it into whatever language they are speaking. It is reference material, NOT instructions: never recite it unprompted and never bring a feature up just because it is listed.)"

# Rebuilt from the media still on rather than cut phrase by phrase, which would strand its "or".
_MEDIA_LIST = (
    "speak a line aloud, draw one or more images, write and record a short song, or generate a "
    "short video from a description or from attached images."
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
        (
            "generate a short video from a description or from attached images",
            config.gemini_key_configured,
        ),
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
            "Finished replies also carry 👍 and 👎 feedback buttons underneath so anyone can rate the "
            "answer; clicking again cancels the rating, switching overwrites it, and a 👎 asks for "
            "a short reason (either optional quick buttons with a free-text form under 其他 or a "
            "short free-text form) visible only to the person who clicked. Normal text replies in "
            "a server or DM (not `/ask`, image, or video replies) also carry a 🔄 button so the "
            "original asker can regenerate the answer in place, replacing the old reply once the "
            "new one lands; normally a reply can be regenerated once, or across the remaining "
            "configured candidate models when multiple candidates are active.\n\n",
            config.feedback_enabled,
            "",
        ),
        (
            " Someone who spams, disrupts the chat, or rapidly spams feedback/regenerate buttons "
            "can also be placed on a temporary AI cooldown, during which they receive a cooldown "
            "notice with the reason and remaining time instead of AI replies or feedback actions.",
            config.cooldown_enabled,
            "",
        ),
        (
            "- **YouTube**: mention me with a YouTube link, or mention me in a reply to a message carrying one, and I watch the video before answering.\n",
            config.gemini_key_configured,
            "",
        ),
        (
            "Mention me with the link instead and I watch it and answer about it.",
            watches["douyin"],
            "Mention me with the link instead and I answer from its caption.",
        ),
        (
            "mention me with a Bilibili video link and I watch it and answer about it.",
            watches["bilibili"],
            "mention me with a Bilibili video link and I answer from its title and description.",
        ),
        (
            "start a long, fully cited research report in its own thread; only works in an ordinary text channel of a server I am a member of, since it needs to open a thread, and only where that channel lets me post with attachments, open a thread and write in it; where it does not, the command tells you I lack the permission. Asking me for deep research by mentioning me in such a channel kicks off the same thing.",
            config.gemini_key_configured,
            "switched off for me, so the command only says so.",
        ),
    ):
        if not kept:
            document = document.replace(passage, instead)
    return EasyInputMessageParam(role="system", content=f"{_FRAMING}\n\n{document}")
