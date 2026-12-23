"""Tests for Discord markdown post-processing (`sanitize_discord_markdown`)."""

import pytest

from discordbot.utils.discord_markdown import sanitize_discord_markdown

# ----- horizontal rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Section A\n\n---\n\nSection B", "Section A\n\nSection B"),
        ("Section A\n---\nSection B", "Section A\n\nSection B"),
        ("Section A\n***\nSection B", "Section A\n\nSection B"),
        ("Section A\n___\nSection B", "Section A\n\nSection B"),
        ("Section A\n- - -\nSection B", "Section A\n\nSection B"),
        ("Section A\n  *  *  *  \nSection B", "Section A\n\nSection B"),
        ("Section A\n   _ _ _ _\nSection B", "Section A\n\nSection B"),
        ("Section A\n-----\nSection B", "Section A\n\nSection B"),
        ("Section A\n\n---\n\n---\n\nSection B", "Section A\n\nSection B"),
        ("---\n\nOnly body", "Only body"),
        ("Only body\n\n---", "Only body"),
        ("---\n\nOnly body\n\n***", "Only body"),
        ("---", ""),
        ("", ""),
    ],
    ids=[
        "blank_surrounded_dashes",
        "tight_dashes",
        "asterisks",
        "underscores",
        "spaced_dashes",
        "indented_spaced_asterisks",
        "indented_spaced_underscores",
        "five_dashes",
        "consecutive_rules",
        "leading_rule",
        "trailing_rule",
        "leading_and_trailing_rules",
        "only_rule",
        "empty",
    ],
)
def test_horizontal_rules_replaced_with_clean_blank_lines(raw: str, expected: str) -> None:
    """Standalone thematic-break lines collapse to a single blank line (dropped at edges)."""
    assert sanitize_discord_markdown(text=raw) == expected


def test_preserves_indentation_lists_tables_and_non_hr_blank_lines() -> None:
    """Non-HR structures stay untouched, including nested list indentation and table rows."""
    raw = (
        "- item 1\n"
        "  - nested item\n"
        "    ---- indented four spaces is not an HR\n"
        "| Col | Val |\n"
        "| --- | --- |\n"
        "| a | 1 |\n"
        "\n\n\n"
        "Paragraph after intentional spacing"
    )
    assert sanitize_discord_markdown(text=raw) == raw


# ----- fenced code blocks and inline code spans ---------------------------------------------


def test_skips_backtick_and_tilde_fenced_code_blocks() -> None:
    """YAML frontmatter, horizontal rules, and CJK bold inside fenced blocks are untouched."""
    raw = (
        "Before\n"
        "---\n"
        "```yaml\n"
        "---\n"
        "title: **「重點」**的測試\n"
        "---\n"
        "```\n"
        "~~~\n"
        "***\n"
        "**foo（bar）**：說明\n"
        "~~~\n"
        "After"
    )
    expected = (
        "Before\n"
        "\n"
        "```yaml\n"
        "---\n"
        "title: **「重點」**的測試\n"
        "---\n"
        "```\n"
        "~~~\n"
        "***\n"
        "**foo（bar）**：說明\n"
        "~~~\n"
        "After"
    )
    assert sanitize_discord_markdown(text=raw) == expected


def test_unclosed_code_fence_stays_protected_for_streaming_previews() -> None:
    """An unclosed opening fence protects streamed code lines until the closing fence arrives."""
    raw = "```yaml\n---\nkey: **「值」**的"
    assert sanitize_discord_markdown(text=raw) == raw


def test_single_line_triple_backtick_code_span_does_not_open_fence() -> None:
    """CommonMark 4.5: backticks in a backtick info string make it an inline code span, not a fence."""
    raw = "```inline``` **foo（bar）**：說明\n---\nNext"
    assert sanitize_discord_markdown(text=raw) == "```inline``` **foo（bar）** ：說明\n\nNext"


def test_skips_inline_code_spans_including_multi_backtick_and_bold_wrapped_code() -> None:
    """Inline code spans never get rewritten, even when nested inside a bold span."""
    assert sanitize_discord_markdown(text="Use `**foo（bar）**：` here") == (
        "Use `**foo（bar）**：` here"
    )
    assert sanitize_discord_markdown(text="Use `` `**「x」**的` `` here") == (
        "Use `` `**「x」**的` `` here"
    )
    assert sanitize_discord_markdown(text="**`code`（說明）**的用法") == (
        "**`code`（說明）** 的用法"
    )
    assert sanitize_discord_markdown(text="**foo `bar**baz` qux**") == "**foo `bar**baz` qux**"


# ----- CJK bold flanking fixes --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("**foo（bar）**：說明", "**foo（bar）** ：說明"),
        ("**「foo」**的內容", "**「foo」** 的內容"),
        ("這是**「重點」**的內容", "這是 **「重點」** 的內容"),
        ("說明：**「重點」**", "說明： **「重點」**"),
        ("- **選項一（推薦）**：直接用這個", "- **選項一（推薦）** ：直接用這個"),
        ("**「一」**、**「二」**", "**「一」** 、 **「二」**"),
        ("**（a）**的**（b）**", "**（a）** 的 **（b）**"),
        ("**50%**的機率", "**50%** 的機率"),
        ("**C++**很強", "**C++** 很強"),
        ("***「斜粗體」***的範例", "***「斜粗體」*** 的範例"),
        ("這是***（斜粗體）***的範例", "這是 ***（斜粗體）*** 的範例"),
        ("**https://example.com（備註）**的連結", "**https://example.com（備註）** 的連結"),
    ],
    ids=[
        "closing_fullwidth_paren_before_colon",
        "closing_corner_bracket_before_cjk",
        "opening_and_closing_corner_brackets",
        "opening_after_fullwidth_colon",
        "list_item_with_parenthetical_bold",
        "adjacent_bracketed_bolds_with_dunhao",
        "two_parenthetical_bolds_around_cjk",
        "percent_before_cjk",
        "cpp_plus_before_cjk",
        "bold_italic_closing",
        "bold_italic_both_sides",
        "bold_url_with_cjk_note",
    ],
)
def test_fixes_broken_bold_flanking(raw: str, expected: str) -> None:
    """Punctuation-adjacent bold delimiters get minimal ASCII spacing so Discord renders them."""
    result = sanitize_discord_markdown(text=raw)
    assert result == expected
    # Sanitization must be idempotent.
    assert sanitize_discord_markdown(text=result) == expected


@pytest.mark.parametrize(
    "unchanged",
    [
        "**bold** text",
        "**標題**：說明",
        "**中文**的說明",
        "**foo (bar)**: baz",
        "**foo (bar)**, baz",
        "**foo (bar)**.",
        "[**「標題」**](https://example.com)",
        "***bold italic*** text",
        "*italic* text",
        "2**3**4",
        "a ** b",
        r"這是\**「轉義」\**的內容",
        "https://example.com/**(foo)**/bar",
        "**https://example.com**",
        "這是**「未閉合",
    ],
    ids=[
        "plain_bold",
        "cjk_word_before_colon",
        "cjk_word_before_cjk",
        "ascii_paren_before_ascii_colon",
        "ascii_paren_before_ascii_comma",
        "ascii_paren_before_ascii_period",
        "bold_inside_markdown_link",
        "plain_bold_italic",
        "plain_italic",
        "exponent_like_digits",
        "spaced_asterisks",
        "escaped_asterisks",
        "asterisks_in_url",
        "bolded_bare_url",
        "unclosed_streaming_bold",
    ],
)
def test_leaves_valid_markdown_urls_and_escapes_untouched(unchanged: str) -> None:
    """Valid bold/italic, ASCII punctuation, URLs, escapes, and unclosed runs stay verbatim."""
    assert sanitize_discord_markdown(text=unchanged) == unchanged
