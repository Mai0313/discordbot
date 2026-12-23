"""Post-processes model-written markdown for clean rendering in Discord messages.

Strips standalone horizontal-rule lines (which Discord prints as literal text) and inserts
minimal ASCII spacing around bold delimiters (`**` / `***`) where adjacent Unicode punctuation
breaks Discord's CommonMark flanking rules. Fenced code blocks, inline code spans, and URLs are
passed through verbatim.
"""

import re
import unicodedata

# CommonMark Section 4.5 fenced code block opener (up to 3 leading spaces, 3+ backticks or tildes).
_FENCE_OPEN_RE = re.compile(pattern=r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")

# CommonMark Section 4.1 thematic break (`---`, `***`, `___`, optionally spaced).
_HR_LINE_RE = re.compile(
    pattern=r"^[ ]{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})[ \t\r]*$"
)

# Bare ASCII HTTP(S) URLs skipped by the inline bold scanner so asterisks in URLs stay untouched.
_URL_RE = re.compile(pattern=r"https?://[!#$%&()*+,\-./0-9:;=?@A-Z\[\\\]^_`a-z{|}~]+")


def _is_unicode_punct(char: str) -> bool:
    """Returns whether `char` is Unicode punctuation or symbol per CommonMark 0.30+."""
    return unicodedata.category(char)[0] in ("P", "S")


def _is_ascii_punct(char: str) -> bool:
    """Returns whether `char` is ASCII punctuation or symbol."""
    return char.isascii() and _is_unicode_punct(char=char)


def _count_run(line: str, start: int, char: str) -> int:
    """Returns the end index of the maximal run of `char` starting at `start`."""
    end = start
    length = len(line)
    while end < length and line[end] == char:
        end += 1
    return end


def _find_closing_backticks(line: str, start: int, count: int) -> int:
    """Returns the index right after a matching `count`-backtick closer, or `-1` if unclosed."""
    pos = start
    length = len(line)
    while pos < length:
        if line[pos] != "`":
            pos += 1
            continue
        end = _count_run(line=line, start=pos, char="`")
        if end - pos == count:
            return end
        pos = end
    return -1


def _skip_url(line: str, pos: int) -> int:
    """Returns the end index past a bare HTTP(S) URL at `pos`, or `pos` if none starts there."""
    if not line.startswith(("http://", "https://"), pos):
        return pos
    url_match = _URL_RE.match(string=line, pos=pos)
    if url_match is None:
        return pos
    # Leave trailing `*` outside the URL so bolded links like `**https://...**` close cleanly.
    return pos + len(url_match.group(0).rstrip("*"))


def _find_bold_runs(line: str) -> list[tuple[int, int, int]]:
    """Returns `(start, end, length)` for unescaped `**` / `***` runs outside code spans and URLs."""
    runs: list[tuple[int, int, int]] = []
    pos = 0
    length = len(line)
    while pos < length:
        char = line[pos]
        if char == "\\":
            pos += 2
        elif char == "`":
            end = _count_run(line=line, start=pos, char="`")
            closed = _find_closing_backticks(line=line, start=end, count=end - pos)
            pos = closed if closed != -1 else end
        elif char == "h" and (url_end := _skip_url(line=line, pos=pos)) > pos:
            pos = url_end
        elif char == "*":
            end = _count_run(line=line, start=pos, char="*")
            if end - pos in (2, 3):
                runs.append((pos, end, end - pos))
            pos = end
        else:
            pos += 1
    return runs


def _pair_bold_runs(
    line: str, runs: list[tuple[int, int, int]]
) -> list[tuple[int, int, int, int]]:
    """Pairs matching-length `**`/`***` runs left-to-right with non-whitespace inner boundaries."""
    stack: list[tuple[int, int, int]] = []
    pairs: list[tuple[int, int, int, int]] = []
    length = len(line)
    for start, end, run_len in runs:
        can_close = start > 0 and not line[start - 1].isspace()
        can_open = end < length and not line[end].isspace()
        if (
            can_close
            and stack
            and stack[-1][2] == run_len
            and start > stack[-1][1]
            and not line[stack[-1][1]].isspace()
        ):
            open_start, open_end, _ = stack.pop()
            pairs.append((open_start, open_end, start, end))
        elif can_open:
            stack.append((start, end, run_len))
    return pairs


def _needs_flank_space(outer: str, inner: str) -> bool:
    """Returns whether an outer neighbor and inner punctuation need a separating ASCII space."""
    return (
        not outer.isspace() and not _is_ascii_punct(char=outer) and _is_unicode_punct(char=inner)
    )


def _fix_bold_flanking_in_line(line: str) -> str:
    """Inserts a space outside `**`/`***` delimiters when adjacent punctuation breaks flanking."""
    if "**" not in line:
        return line
    runs = _find_bold_runs(line=line)
    if len(runs) < 2:
        return line
    pairs = _pair_bold_runs(line=line, runs=runs)
    if not pairs:
        return line

    length = len(line)
    insert_at: set[int] = set()
    for open_start, open_end, close_start, close_end in pairs:
        if open_start > 0 and _needs_flank_space(outer=line[open_start - 1], inner=line[open_end]):
            insert_at.add(open_start)
        if close_end < length and _needs_flank_space(
            outer=line[close_end], inner=line[close_start - 1]
        ):
            insert_at.add(close_end)

    if not insert_at:
        return line

    parts: list[str] = []
    cursor = 0
    for idx in sorted(insert_at):
        parts.append(line[cursor:idx])
        parts.append(" ")
        cursor = idx
    parts.append(line[cursor:])
    return "".join(parts)


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    """Returns whether `line` closes a fenced code block opened with `fence_char * fence_len`."""
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3 or not stripped.startswith(fence_char * fence_len):
        return False
    return not stripped.lstrip(fence_char).strip(" \t\r")


def _opening_fence(line: str) -> tuple[str, int] | None:
    """Returns `(fence_char, fence_len)` if `line` opens a CommonMark 4.5 fenced code block."""
    opener = _FENCE_OPEN_RE.match(string=line)
    if opener is None:
        return None
    marker, info = opener.group(1), opener.group(2)
    # CommonMark 4.5: a backtick fence's info string cannot contain backticks
    # (prevents treating single-line ```code``` as an unclosed fenced block).
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker)


def _collapse_hr_runs(tagged: list[tuple[str, bool, bool]]) -> list[str]:
    """Collapses blank/HR runs that contain at least one HR while keeping other blank lines."""
    output: list[str] = []
    idx = 0
    total = len(tagged)
    while idx < total:
        content, is_blank_or_hr, _ = tagged[idx]
        if not is_blank_or_hr:
            output.append(content)
            idx += 1
            continue
        run_start = idx
        has_hr = False
        while idx < total and tagged[idx][1]:
            has_hr = has_hr or tagged[idx][2]
            idx += 1
        if not has_hr:
            output.extend(tagged[pos][0] for pos in range(run_start, idx))
        elif output and idx < total:
            output.append("")
    return output


def sanitize_discord_markdown(text: str) -> str:
    """Sanitizes model-written markdown for Discord without altering fenced or inline code.

    Replaces standalone horizontal-rule lines (`---`, `***`, `___`, optionally spaced) with a
    single blank line (dropping leading/trailing rules cleanly) and adds minimal ASCII spacing
    outside `**`/`***` delimiters when adjacent Unicode punctuation breaks flanking.

    Args:
        text (str): Model markdown text destined for a Discord message.
    """
    if not text:
        return text

    tagged: list[tuple[str, bool, bool]] = []
    fence: tuple[str, int] | None = None

    for line in text.split("\n"):
        if fence is not None:
            if _is_closing_fence(line=line, fence_char=fence[0], fence_len=fence[1]):
                fence = None
            tagged.append((line, False, False))
            continue

        opened = _opening_fence(line=line)
        if opened is not None:
            fence = opened
            tagged.append((line, False, False))
            continue

        if _HR_LINE_RE.match(string=line) is not None:
            tagged.append(("", True, True))
        elif not line.strip(" \t\r"):
            tagged.append((line, True, False))
        else:
            tagged.append((_fix_bold_flanking_in_line(line=line), False, False))

    return "\n".join(_collapse_hr_runs(tagged=tagged))
