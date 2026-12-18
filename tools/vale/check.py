#!/usr/bin/env python3
"""Check prose against the mechanical unslop rules with a pinned Vale.

This is an agent-side check, not a CI gate. Two modes:

  check.py --changed <base-ref>   lines added since the merge base of <base-ref>
                                  and HEAD, in tracked Markdown files, including
                                  uncommitted edits, plus every line of untracked
                                  (not ignored) Markdown files
  check.py --text <file>          a PR, issue or comment body; "-" reads stdin

Exit 0: no alert. Exit 1: at least one alert, each printed as
"<path>:<line>:<col>: <rule> (unslop <n>): <message>". Exit 2: the check could
not run (Vale missing or the wrong version, a git error, bad arguments).

An alert counts as changed when any line of its paragraph changed, so a
phrase that wraps onto a changed line is reported (on the line it starts).

Translated docs (a CN, ES or JA suffix such as README_CN.md, when README.md
sits beside it), archived history (docs/history, docs/audits), generated files
(merge=ours in .gitattributes), vendored files and this tool's canaries are
never checked. Vale skips code spans and fenced code by itself. In --text mode
block quotes (">" lines) are not checked either: in a PR or issue body they
hold logs or someone else's words, not the author's prose. GitHub alert blocks
("> [!NOTE]", "> [!WARNING]" and the rest) are the author's text and are
checked. In --changed mode all block quotes are checked, because a doc's block
quotes are its author's notes.

Footnote definitions are checked like any paragraph, also inside a block quote
or a list item (get_footnotes_as_paragraphs).
Ranges are not dashes: digits on both sides of an em, en or figure dash
("30–60 s", "1–~595", "555‒1234"), an unspaced en dash between letters or
digits ("A–J", "P42a–f"), or an unspaced "--" between digits ("35--37%",
"1--~595"). The horizontal bar, two-em, three-em and small em dash have no
range exception. An em dash in a quoted title inside link text is still
flagged: quote the title with a plain hyphen instead.

A spaced hyphen (" - ") and a "--" after a word are dashes by default. The
only exceptions: a list marker at the start of a line, a command flag ("-v",
"--flag"), a negative number ("-1"), a hyphen that opens a table cell, and
the digit "--" range above. There is no arithmetic exception: "5 - 3" and
"x - y = z" in prose are dashes. Write maths in a code span (`x - y`), where
neither reader looks, or say "minus". The hyphen characters U+2010, U+2011,
U+FE63 and U+FF0D follow the same rule: spaced, they are dashes; unspaced,
they are hyphens. A no-break space (U+00A0, "&nbsp;", "&#160;") counts as a
space ("&NBSP;" is not: entity names are case-sensitive).

One block reader (read_markdown) decides what is code, prose and paragraph
for the mask, the scanner and the blocks. It reads CommonMark containers (a
quote, a list item, a footnote) and fails loud: a line is code only when it is
sure; any line it cannot place is prose. A list item is read as CommonMark
reads it: "1." or "2. then" under a paragraph line continues that paragraph.

Vale 3.32 lints nothing after a run of three or more backticks on its line,
so build_group_text masks every such run outside code. It also starts each
group with an empty HTML comment, so Vale never reads a "---" block as front
matter.

Vale 3.32 can move an alert to another line or drop it, so two safeguards run:
- Each changed block is linted in a file of its own with no padding, and the
  block's line offset is added to Vale's line number (see build_group_text).
- For dashes, arrows and curly quotes, an independent scanner (scan_lines)
  reads the same lines, and the two results are merged. An alert only one of
  them found is still reported, marked "[scanner only]" or "[Vale only]".
"""
import argparse
import hashlib
import json
import platform
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VALE_VERSION = "3.32.0"
# sha256 of the vale binary inside each pinned release archive (install.sh pins
# the archives). A binary that differs is refused, whatever version it prints.
VALE_BINARY_SHA256 = {
    "x86_64": "a7a624e4d1716d83530ebfedc1e954730be3c3ab3505f52258a0d18a6acf3b59",
    "aarch64": "9e5873e7cd8adf96a2f1454a7a99691fe2dc787dba7f7dd622a6e0bab4bf43a2",
    "arm64": "9e5873e7cd8adf96a2f1454a7a99691fe2dc787dba7f7dd622a6e0bab4bf43a2",
}
HERE = Path(__file__).resolve().parent
CONFIG = HERE / "vale.ini"

ARCHIVED_PREFIXES = ("docs/history/", "docs/audits/")
# Vendored text, and the canaries that break every rule on purpose.
VENDORED_PREFIXES = ("app/static/vendor/", "tools/vale/canary/")
# A language suffix on the file stem, for the locales this repo translates
# into (README_CN.md, README_ES.md, Home-JA.md). Other suffixes are English
# names (ship-it.md, opt-in-de.md) and are checked.
TRANSLATED_SUFFIX = re.compile(r"[-_.](?:cn|es|ja)\.md$", re.IGNORECASE)
HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
UNSLOP_NUMBER = re.compile(r"unslop (\d+)\b")
FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def get_fence_mark(match):
    """Return the fence's opening run for a FENCE_OPEN match, or None.

    CommonMark: a backtick fence's info string may not hold a backtick, so
    "```x``` is crucial" opens no fence. It is an inline code span and prose.
    """
    if match is None or (match.group(1)[0] == "`" and "`" in match.group(2)):
        return None
    return match.group(1)


class CheckError(Exception):
    """The check could not run; the message says why."""


def is_checked_path(path, exists, derived=frozenset()):
    """Return True when a repo-relative path is an English Markdown doc to check.

    A suffix for one of the repo's locales (TRANSLATED_SUFFIX: CN, ES, JA)
    marks a translation only when exists() finds the same doc without it
    beside it (README_CN.md and README.md). Otherwise the suffix is part of an
    English name (ship-it.md, notes-es.md alone) and the doc is checked.
    """
    path = path.replace("\\", "/")
    if not path.lower().endswith(".md"):
        return False
    if path.startswith(ARCHIVED_PREFIXES) or path.startswith(VENDORED_PREFIXES):
        return False
    suffix = TRANSLATED_SUFFIX.search(path)
    if suffix and exists(path[:suffix.start()] + path[-3:]):
        return False
    return path not in derived


C_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def get_unquoted_path(target):
    """Return a diff header path without git's C quoting ("b/a \\"q\\".md" gives b/a "q".md).

    git quotes a path that holds a double quote, a backslash or a control
    character. An escape it does not write is an error, not a guess.
    """
    if not (len(target) >= 2 and target.startswith('"') and target.endswith('"')):
        return target
    body, raw, index = target[1:-1], bytearray(), 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            raw += char.encode("utf-8", "surrogateescape")
            index += 1
            continue
        escape = body[index + 1:index + 2]
        if escape in C_ESCAPES:
            raw.append(C_ESCAPES[escape])
            index += 2
        elif re.fullmatch(r"[0-3][0-7]{2}", body[index + 1:index + 4]):
            raw.append(int(body[index + 1:index + 4], 8))
            index += 4
        else:
            raise CheckError(f"unreadable quoted path in git diff: {target!r}")
    return raw.decode("utf-8", "surrogateescape")


def parse_added_lines(diff_text):
    """Map each new-side path in a `git diff -U0` to the line numbers it adds.

    Deleted files are left out. Lines are counted from the hunk headers and the
    "+" lines inside each hunk, so an added line that itself starts with "++"
    is not mistaken for a file header.
    """
    added = {}
    path = None
    line_number = None
    in_hunk = False
    for line in split_lines(diff_text):
        if line.startswith("diff --git "):
            path, line_number, in_hunk = None, None, False
            continue
        if not in_hunk:
            if line.startswith("+++ "):
                target = get_unquoted_path(line[4:].rstrip("\t"))
                path = None if target == "/dev/null" else target[2:] if target.startswith("b/") else target
                continue
            if not line.startswith("@@"):
                continue
            in_hunk = True
        if line.startswith("@@"):
            match = HUNK_HEADER.match(line)
            if match is None:
                raise CheckError(f"unreadable hunk header in git diff: {line!r}")
            line_number = int(match.group(1))
            continue
        if path is None or line_number is None:
            continue
        if line.startswith("+"):
            added.setdefault(path, set()).add(line_number)
            line_number += 1
        elif line.startswith(" "):
            line_number += 1
    return added


def select_changed_lines(added, exists, derived=frozenset()):
    """Keep only the checked paths of a parse_added_lines result (None means every line)."""
    return {path: lines for path, lines in added.items()
            if (lines is None or lines) and is_checked_path(path, exists, derived)}


def split_lines(text):
    """Split text at "\\n" only, as git counts lines, and drop each line's trailing "\\r".

    str.splitlines() also splits at a form feed, U+2028, NEL and a lone CR,
    which would move every later line number.
    """
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def format_alert(path, line, column, check, message):
    match = UNSLOP_NUMBER.match(message)
    number = match.group(1) if match else "?"
    text = message[match.end():].lstrip(": ") if match else message
    return f"{path}:{line}:{column}: {check} (unslop {number}): {text}"


def _git(repo, *args):
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    # Bytes, decoded here: text mode would turn a lone CR inside a line into a line break.
    result = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=repo, env=environment,
                            capture_output=True)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", "replace").strip()
        raise CheckError(f"git {' '.join(args)} failed: {stderr}")
    return result.stdout.decode("utf-8", "surrogateescape")


def get_derived_paths(repo, paths):
    """Return the paths git marks merge=ours: the repo's generated files (Rule 26)."""
    if not paths:
        return frozenset()
    output = _git(repo, "check-attr", "-z", "merge", "--", *paths)
    fields = output.split("\0")
    return frozenset(fields[index] for index in range(0, len(fields) - 2, 3)
                     if fields[index + 2] == "ours")


def get_changed_lines(repo, base_ref):
    """Added lines of Markdown since merge-base(base_ref, HEAD), working tree included.

    An untracked, not ignored Markdown file maps to None: every line is new.
    """
    merge_base = _git(repo, "merge-base", base_ref, "HEAD").strip()
    diff = _git(repo, "diff", "-U0", "--no-color", "--no-ext-diff", "--find-renames",
                merge_base, "--", ":(icase)*.md")
    added = parse_added_lines(diff)
    untracked = _git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", ":(icase)*.md")
    for path in filter(None, untracked.split("\0")):
        added[path] = None
    return select_changed_lines(added, lambda path: (Path(repo) / path).is_file(),
                                get_derived_paths(repo, sorted(added)))


def get_file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_vale_binary():
    """Return the pinned Vale binary: $AA2_VALE_BIN, else the install.sh location.

    The binary must match the pinned sha256; it is never run before that check.
    """
    explicit = os.environ.get("AA2_VALE_BIN")
    if explicit:
        binary = Path(explicit)
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        home = Path(os.environ.get("AA2_VALE_HOME") or Path(cache) / "aa2-vale")
        binary = home / VALE_VERSION / "vale"
    if not binary.is_file():
        raise CheckError(f"Vale {VALE_VERSION} is not installed at {binary}; run tools/vale/install.sh")
    expected = VALE_BINARY_SHA256.get(platform.machine().lower())
    if expected is None:
        raise CheckError(f"no pinned Vale {VALE_VERSION} build for {platform.machine()}")
    actual = get_file_sha256(binary)
    if actual != expected:
        raise CheckError(f"{binary} has sha256 {actual}, not the pinned Vale {VALE_VERSION} build; "
                         "run tools/vale/install.sh")
    return binary


def split_blocks(lines):
    """Split Markdown lines into blocks: (first, last) line numbers, 1-based, inclusive.

    A block is a run of lines that are not blank (read_markdown), so fenced
    code and an HTML comment block are each one block even when they hold
    blank lines.
    """
    blocks = []
    start = None
    for number, (kind, _, _, _) in enumerate(read_markdown(lines), 1):
        if kind == "blank":
            if start is not None:
                blocks.append((start, number - 1))
                start = None
        elif start is None:
            start = number
    if start is not None:
        blocks.append((start, len(lines)))
    return blocks


def select_groups(lines, changed):
    """Return the line ranges to lint for a set of changed line numbers.

    Each block holding a changed line is taken whole, together with the blocks
    above it back to one that starts at the margin, so that an indented list
    continuation keeps its list item and is not read as an indented code block.
    """
    blocks = split_blocks(lines)
    groups = []
    for position, (first, last) in enumerate(blocks):
        if not any(first <= number <= last for number in changed):
            continue
        while position > 0 and lines[first - 1][:1] in (" ", "\t"):
            position -= 1
            first = blocks[position][0]
        if groups and first <= groups[-1][1] + 1:
            groups[-1] = (groups[-1][0], max(groups[-1][1], last))
        else:
            groups.append((first, last))
    return groups


def build_group_text(lines, group):
    """Return (text, offset): the group's lines alone, and what to add to Vale's line.

    Vale 3.32 can report a punctuation match at the wrong line when a block
    holds inline markup: it then searches from the first place the block's
    first word appears anywhere in the file. A file holding one group gives
    it nothing else to land on. The group is not padded to its own line
    numbers: with 200 or more leading blank lines Vale moves alerts again.
    An empty HTML comment line (GROUP_GUARD) goes first, so Vale never reads
    the group as front matter: Vale 3.32 takes a "---" block as YAML front
    matter even after blank lines and exits 2 when it is not YAML ("---" /
    "The plan held" / "---", a thematic break over a setext heading). The
    comment holds no word and ends at its own line, so the group's first
    line starts a block as it would after a blank line.
    Characters other parsers treat as line breaks (form feed, U+2028, NEL, a
    lone CR) become spaces, so Vale cannot count an extra line.
    Vale 3.32 lints nothing after a run of three or more backticks on the
    same line, wherever the run sits and whether or not a closing run
    follows ("Note ```x``` is crucial." gives no alert). The next line is
    linted again. So on every line but code (read_markdown) such a run
    becomes "C" letters of the same width (_mask_long_backticks), and so
    does the whole code span it opens or sits in. Vale reads a word, and the
    columns do not move.
    """
    first, last = group
    rows = _mask_long_backticks(lines[first - 1:last])
    body = OTHER_LINE_BREAKS.sub(" ", "\n".join(rows))
    return GROUP_GUARD + "\n" + body + "\n", first - 2


GROUP_GUARD = "<!-- -->"
LONG_BACKTICKS = re.compile(r"`{3,}")


def _mask_long_backticks(rows):
    """Return rows with each run of 3+ backticks outside code turned into "C" letters.

    Every line but code (read_markdown: a real fence's lines, an indented
    code block) is masked, so a line the reader cannot place is masked too.
    A code span that holds such a run, as its delimiters or inside it, is
    masked whole, on every line of its paragraph it wraps onto
    (get_code_spans); spans never pair across a paragraph boundary. A run in
    no code span (unmatched, escaped, or inside a link destination, an HTML
    tag or a comment) is masked alone. Container markers ("> ", "- ") are kept.
    """
    masked = [list(row) for row in rows]
    reading = read_markdown(rows)
    for run in get_runs(rows, [kind == "prose" for kind, _, _, _ in reading]):
        for text, places in get_code_spans([rows[number - 1] for number in run]):
            if LONG_BACKTICKS.search(text):
                for row, column in places:
                    masked[run[row] - 1][column - 1] = "C"
    for index, row in enumerate(masked):
        if reading[index][0] not in ("fence", "code"):
            masked[index] = list(LONG_BACKTICKS.sub(lambda match: "C" * len(match.group()), "".join(row)))
    return ["".join(row) for row in masked]


OTHER_LINE_BREAKS = re.compile("[\r\v\f\x1c-\x1e\x85\u2028\u2029]")
# A footnote marker after its container is stripped: any indent, block-quote
# markers and a list marker, in any mix ("> [^1]:", "- [^2]:", "  [^3]:").
FOOTNOTE_MARKER = re.compile(r"^((?:[ \t]*>)*[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+)?)(\[\^[^\]\s]+\]:)")
FOOTNOTE_INDENT = re.compile(r"^(?: {4}|\t)")
QUOTE_MARKERS = re.compile(r"^(?:[ \t]*>)*")


def get_footnotes_as_paragraphs(lines):
    """Return (lines, column shifts): footnote definitions rewritten so Vale reads them.

    Vale 3.32 does not lint a footnote definition. The container (indent,
    ">" markers, a list marker) is stripped before the "[^N]:" marker is
    matched, with or without a space after the colon. The marker becomes "F"
    letters and one space, the same width, so the first paragraph keeps its
    columns and its first word starts a word. The footnote's later lines keep
    the marker line's ">" markers. After them, a later paragraph (indented
    after a blank line; a ">" line alone is blank in a quote) loses one
    indent, which shifts[index] gives back to Vale's column. The scanner
    reads the original lines.
    """
    result, shifts = [], []
    in_footnote = previous_blank = False
    quotes = ""
    for line in lines:
        marker = FOOTNOTE_MARKER.match(line)
        shift = 0
        if marker:
            line = marker.group(1) + "F" * (len(marker.group(2)) - 1) + " " + line[marker.end():]
            in_footnote = True
            quotes = QUOTE_MARKERS.match(marker.group(1)).group(0)
            body = line[len(quotes):]
        elif in_footnote:
            prefix = quotes if line.startswith(quotes) else ""
            body = line[len(prefix):]
            if body.strip():
                indent = FOOTNOTE_INDENT.match(body)
                if indent:
                    body = body[indent.end():]
                    line, shift = prefix + body, indent.end()
                elif previous_blank:
                    in_footnote = False
        else:
            body = line
        previous_blank = not body.strip()
        result.append(line)
        shifts.append(shift)
    return result, shifts


# The independent scanner. It reads Markdown on its own (no Vale) and finds
# the punctuation that Dashes, Arrows and CurlyQuotes look for, so an alert
# Vale moves or drops is still reported.
SCANNED_CHECKS = ("Unslop.Dashes", "Unslop.Arrows", "Unslop.CurlyQuotes")
SCANNER_MESSAGES = {
    "Unslop.Dashes": "unslop 13: dash used as punctuation; use a period or a comma.",
    "Unslop.Arrows": "unslop 33: arrow '{}'; spell it out.",
    "Unslop.CurlyQuotes": "unslop 19: curly quote '{}'; use a straight quote.",
}
CONTAINER_PREFIX = re.compile(r"^\s*(?:>\s?)*\s*(?:(?:[-*+]|\d{1,9}[.)])\s+(?:\[[ xX]\]\s+)?|#{1,6}\s+)?")
# Spans the scanner does not read, all removed: inline HTML comments (also
# across lines), HTML tags, autolinks, link and image destinations, bare URLs.
# Code spans become one placeholder that counts as a word, as Vale's "*" mask does.
HIDDEN_SPAN = re.compile(r"<!--[\s\S]*?-->|</?[A-Za-z][^<>]*>|<[a-z][a-z0-9+.-]*:[^<>\s]*>"
                         r"|(?<=\])\([^()\s]*(?:\s+\"[^\"]*\")?\)|https?://\S+", re.IGNORECASE)
CODE_MARK = "\x00"
ALNUM = re.compile(r"[^\W_]")
# Hyphens that are dashes when spaced, the same set as Dashes.yml: the
# hyphen-minus, the hyphen (U+2010), the non-breaking hyphen (U+2011), the
# small hyphen-minus (U+FE63) and the fullwidth hyphen-minus (U+FF0D).
# There is no arithmetic exception: maths belongs in a code span.
HYPHENS = "-\u2010\u2011\ufe63\uff0d"
# Em dashes by name or use: horizontal bar, two-em, three-em and small em dash.
# They have no range exception. The figure dash takes the em dash's digit rule.
EM_DASH_FAMILY = "―⸺⸻﹘"
DASH_CHARS = "—–‒" + EM_DASH_FAMILY
ARROW_CHARS = "→←⇒⇐⟶⟵⟷↔⇔➜➔"
SPACED_ARROW = re.compile(r"(?:(?<=\s)|^)(<->|-->|<-|->|=>)(?=\s|$)")
JOINED_ARROW = re.compile(r"(?<=[^\W\d_])(<->|<-|->)(?=[^\W\d_])")



# The one Markdown block reader (read_markdown). split_blocks, the
# long-backtick mask and the scanner all take their lines from it (Rule 15).
QUOTE_MARKER = re.compile(r" {0,3}>[ \t]?")
# A link reference definition exactly as CommonMark writes it: a label (not a
# footnote), a destination and at most a quoted title. "[a]: x is crucial." is
# a paragraph, because its title is not quoted.
REFERENCE_DEFINITION = re.compile(r"^ {0,3}\[(?!\^)(?:[^\[\]\\]|\\.)+\]:[ \t]*(?:<[^<>\n]*>|[^\s<]\S*)"
                                  r"(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?[ \t]*$")
FOOTNOTE_START = re.compile(r"^ {0,3}\[\^[^\]\s]+\]:")
LIST_MARKER = re.compile(r"^( {0,3})(?:[-*+]|(\d{1,9})[.)])(?=[ \t]|$)([ \t]*)")
SETEXT_EQUALS = re.compile(r"^ {0,3}=+[ \t]*$")
# Table delimiter rows ("|---|:--|", "| - | - |") and thematic breaks hold no words.
TABLE_RULE = re.compile(r"^\s*(?:>\s?)*\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
THEMATIC_BREAK = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
# GitHub alert blocks: the author's own text, though written as a block quote.
ALERT_MARKER = re.compile(r"^\s*>\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", re.IGNORECASE)


def _strip_quotes(line, limit=None):
    """Return (block-quote depth, the line after its ">" markers), reading at most limit markers."""
    depth, position = 0, 0
    while limit is None or depth < limit:
        marker = QUOTE_MARKER.match(line, position)
        if marker is None:
            break
        depth, position = depth + 1, marker.end()
    return depth, line[position:]


def _expand_indent(text):
    """Return text with the tabs of its indentation expanded to 4-column stops."""
    width = index = 0
    while index < len(text) and text[index] in " \t":
        width = width + 1 if text[index] == " " else width + 4 - width % 4
        index += 1
    return " " * width + text[index:]


def _get_indent(text):
    return len(text) - len(text.lstrip(" "))


def _closes_fence(content, fence):
    """True when content (read from the fence's container column) is the fence's closing line."""
    body = content.lstrip(" ")
    return (_get_indent(content) <= 3 and body.startswith(fence[0] * fence[1])
            and not body.rstrip(" \t").strip(fence[0]))


def _is_comment_start(content):
    """True when content opens an HTML comment block with no text after its "-->" on the line.

    CommonMark: a line that starts with "<!--" opens an HTML block that ends
    at the line holding "-->". A "<!--" later on a line is inline HTML in a
    paragraph, and text after "-->" on the opening line is linted by Vale,
    so both stay prose.
    """
    stripped = content.lstrip(" ")
    if not stripped.startswith("<!--"):
        return False
    after = stripped[4:]
    return "-->" not in after or not after.split("-->", 1)[1].strip()


def read_markdown(lines):
    """Return one (kind, paragraph, quoted, alert) per line: the block reader every caller shares.

    kind is "fence" (a real fence's opening or closing line), "code" (inside
    a fence, or an indented code block), "comment" (an HTML comment block),
    "definition" (a link reference definition exactly as CommonMark writes
    it), "rule" (a thematic break, setext underline, table delimiter row or
    empty list item: no words), "break" (">" markers alone: a blank line in
    a quote), "blank" or "prose". paragraph numbers the paragraph of a prose
    line; a heading or table row is a paragraph alone. quoted: the line is in
    a block quote, a lazy continuation included; alert: that quote is a
    GitHub alert block ("> [!NOTE]").

    It follows CommonMark 0.31 for the containers it tracks, block quotes,
    list items and footnotes, each by its content column. A fence opens at
    most 3 columns into its container, its info string holds no backtick,
    and it ends with its container. An indented line is code only after a
    blank line or a block that has ended; under a paragraph line it
    continues the paragraph. A setext underline, a quote marker and a new
    list item end a paragraph, and a list item interrupts a paragraph only
    when it does not start empty and, if ordered, starts at 1 (section 5.2).

    Fail loud: a line is "code" only when the reader is sure. Anything it
    cannot place is prose, so a misread gives an extra alert, not a silent
    pass.
    """
    result = []
    fence = None      # (char, length, quote depth, container column)
    comment = None    # (quote depth, container column) of an open HTML comment block
    lists, list_depth = [], 0
    paragraph, paragraph_depth, count = None, 0, 0
    can_code = True   # an indented line here would start an indented code block
    standalone = in_quote = in_alert = False
    for line in lines:
        if fence is not None:
            depth, rest = _strip_quotes(line, fence[2])
            rest = _expand_indent(rest)
            if depth == fence[2] and (not rest.strip() or _get_indent(rest) >= fence[3]):
                if rest.strip() and _closes_fence(rest[fence[3]:], fence):
                    fence, can_code = None, True
                    result.append(("fence", None, False, False))
                else:
                    result.append(("code", None, False, False))
                continue
            fence = None  # its container ended: read the line afresh
        if comment is not None:
            depth, rest = _strip_quotes(line, comment[0])
            rest = _expand_indent(rest)
            ended = depth < comment[0] or (comment[0] and not line.strip()) \
                or bool(rest.strip() and _get_indent(rest) < comment[1])
            if not ended:
                if "-->" in line:
                    comment, can_code = None, True
                result.append(("comment", None, False, False))
                continue
            comment = None
        if not line.strip():
            paragraph, can_code, standalone, in_quote = None, True, False, False
            result.append(("blank", None, False, False))
            continue
        depth, rest = _strip_quotes(line)
        rest = _expand_indent(rest)
        if depth and not rest.strip():
            if not in_quote:
                in_alert = False
            paragraph, can_code, standalone, in_quote = None, True, False, True
            result.append(("break", None, True, in_alert))
            continue
        current = lists if depth == list_depth else []
        indent = _get_indent(rest)
        matched = 0
        while matched < len(current) and current[matched] <= indent:
            matched += 1
        base = current[matched - 1] if matched else 0
        content = rest[base:]
        stripped = content.lstrip(" ")
        open_paragraph = paragraph is not None and not standalone
        same = open_paragraph and depth == paragraph_depth and matched == len(current)
        lazy = open_paragraph and not same and depth <= paragraph_depth
        item = LIST_MARKER.match(content)
        mark = get_fence_mark(FENCE_OPEN.match(content))
        kind, joins, opened, alone, code_after = "prose", False, None, False, False
        if indent - base >= 4:
            if open_paragraph and (same or lazy):
                joins = True
            elif can_code:
                kind, code_after = "code", True
        elif mark:
            kind, fence = "fence", (mark[0], len(mark), depth, base)
        elif _is_comment_start(content):
            kind, code_after = "comment", True
            if "-->" not in stripped[4:]:
                comment = (depth, base)
        elif THEMATIC_BREAK.match(content) or (same and SETEXT_EQUALS.match(content)):
            kind, code_after = "rule", True
        elif TABLE_RULE.match(content):
            kind = "rule"
        elif stripped.startswith(("#", "|")):
            alone = True
        elif item and not (same and (not content[item.end():].strip()
                                     or (item.group(2) is not None and int(item.group(2)) != 1))):
            spaces = len(item.group(3))
            column = base + (item.end() if 1 <= spaces <= 4 else item.end() - spaces + 1)
            opened = current[:matched] + [column]
            inner = get_fence_mark(FENCE_OPEN.match(content[item.end():])) if 1 <= spaces <= 4 else None
            if inner:
                kind, fence = "fence", (inner[0], len(inner), depth, column)
            elif not content[item.end():].strip():
                kind, code_after = "rule", True
        elif FOOTNOTE_START.match(content) and not same:
            opened = current[:matched] + [base + _get_indent(content) + 4]
        elif not open_paragraph and REFERENCE_DEFINITION.match(content):
            kind = "definition"
        elif open_paragraph and (same or lazy):
            joins = True
        if joins:
            if same:
                lists, list_depth = current, depth
        else:
            lists, list_depth = (current[:matched] if opened is None else opened), depth
            paragraph = None
            if kind == "prose":
                count += 1
                paragraph, paragraph_depth = count, depth
        can_code, standalone = code_after, alone
        quoted = depth > 0 or (joins and lazy and paragraph_depth > 0)
        if quoted and not in_quote:
            in_alert = ALERT_MARKER.match(line) is not None
        in_quote = quoted
        result.append((kind, paragraph if kind == "prose" else None, quoted, in_alert and quoted))
    return result


def get_prose_mask(lines, skip_quotes=False):
    """Return a list with, per line, True when it is prose (read_markdown).

    With skip_quotes, block quotes and their lazy continuation lines are not
    prose either, except a GitHub alert block ("> [!NOTE]").
    """
    return [kind == "prose" and not (skip_quotes and quoted and not alert)
            for kind, _, quoted, alert in read_markdown(lines)]


def get_runs(lines, prose):
    """Group the prose line numbers into paragraphs (read_markdown), the runs inline markup can span.

    A heading or a table row is a run alone. A line that is not prose ends a run.
    """
    runs = []
    reading = read_markdown(lines)
    for number, (_, paragraph, _, _) in enumerate(reading, 1):
        if not prose[number - 1]:
            continue
        if runs and runs[-1][-1] == number - 1 and paragraph is not None \
                and reading[number - 2][1] == paragraph:
            runs[-1].append(number)
        else:
            runs.append([number])
    return runs


def get_visible_chars(run_lines):
    """Return, per line of a run, its prose characters as [(char, 1-based column)].

    The container prefix (">", a list marker, "#") and hidden spans are
    dropped, emphasis "*" is dropped, and a code span becomes one CODE_MARK
    on each line it touches (a code span can wrap onto the next line). An
    HTML no-break space ("&nbsp;", "&#160;", "&#xA0;") is read as U+00A0,
    a space, at the column of its "&", as Vale reads it.
    """
    return _read_run(run_lines)[0]


def get_code_spans(run_lines):
    """Return [(text, [(row, 1-based column), ...])] for each backtick run of a paragraph.

    One entry per code span (its delimiters and content, across lines) and
    one per backtick run that opens none. The places skip the container
    prefix of each line and the line breaks. Read with get_visible_chars's
    rules (CommonMark: a run closes at the next run of the same length).
    """
    return _read_run(run_lines)[1]


# CommonMark entity names are case-sensitive ("&NBSP;" is literal text); the
# "x" of a hex reference and its digits are not, and digits may be zero-padded.
NBSP_ENTITY = re.compile(r"&(?:nbsp|#0*160|#[xX]0*[aA]0);")


ASCII_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _read_run(run_lines):
    """Return (get_visible_chars's result, get_code_spans's result) for one paragraph."""
    chars = []
    for row, line in enumerate(run_lines):
        start = CONTAINER_PREFIX.match(line).end()
        chars.extend((line[column], row, column + 1) for column in range(start, len(line)))
        chars.append(("\n", row, len(line) + 1))
    text = "".join(char for char, _, _ in chars)
    visible = [[] for _ in run_lines]
    spans = []
    index = 0
    while index < len(text):
        char, row, column = chars[index]
        if char == "`":
            run = len(text[index:]) - len(text[index:].lstrip("`"))
            closer = re.compile(r"(?<!`)" + "`" * run + r"(?!`)").search(text, index + run)
            end = closer.end() if closer else index + run
            spans.append((text[index:end], [(inner_row, inner_column) for inner_char, inner_row, inner_column
                                            in chars[index:end] if inner_char != "\n"]))
            if closer is None:
                visible[row].extend((char, column + offset) for offset in range(run))
                index += run
                continue
            touched = {}
            for _, inner_row, inner_column in chars[index:closer.end()]:
                touched.setdefault(inner_row, inner_column)
            for inner_row, inner_column in touched.items():
                visible[inner_row].append((CODE_MARK, inner_column))
            index = closer.end()
            continue
        if char == "\\" and index + 1 < len(text) and text[index + 1] in ASCII_PUNCTUATION:
            # CommonMark backslash escape: the next character is literal and
            # opens nothing ("\\`" is a backtick, not a code span).
            visible[row].extend((inner_char, inner_column) for inner_char, _, inner_column
                                in chars[index:index + 2] if inner_char != "\n")
            index += 2
            continue
        entity = NBSP_ENTITY.match(text, index)
        if entity is not None:
            visible[row].append(("\u00a0", column))
            index = entity.end()
            continue
        hidden = HIDDEN_SPAN.match(text, index)
        if hidden is not None and hidden.end() > index:
            index = hidden.end()
            continue
        if char not in "*\n":
            visible[row].append((char, column))
        index += 1
    return visible, spans


def _nearest(chars, position, step, beyond=()):
    """The nearest non-space char from position in direction step.

    Returns "" at a table cell edge. At the line edge it reads on into beyond
    (the neighbouring line of the same paragraph, already ordered outward).
    """
    position += step
    while 0 <= position < len(chars):
        char = chars[position][0]
        if char == "|":
            return ""
        if not char.isspace():
            return char
        position += step
    for char, _ in beyond:
        if char == "|":
            return ""
        if not char.isspace():
            return char
    return ""


def _is_range(chars, position):
    """True when an en dash joins two letters or digits with no space: "A–J", "P42a–f", "1–~595"."""
    if position == 0 or position + 1 >= len(chars):
        return False
    left, right = chars[position - 1][0], chars[position + 1][0]
    if right == "~" and position + 2 < len(chars):
        right = chars[position + 2][0] if chars[position + 2][0].isdigit() else right
    return ALNUM.match(left) is not None and ALNUM.match(right) is not None


def _is_spaced_dash(text, position, next_chars, previous_chars=()):
    """True when the hyphen at position, with space on both sides, is used as a dash.

    Every spaced hyphen (any of HYPHENS) with text on each side is a dash
    except a list marker (nothing before it on the line) and a hyphen that
    opens a table cell ("| - |"; Vale reads each cell alone and never sees
    it). There is no arithmetic exception: "5 - 3" in prose is a dash, and
    maths goes in a code span. A hyphen that ends its line takes what
    follows from the next line of the paragraph. A hyphen other than "-" at
    a line start is no list marker: it takes what comes before it from the
    previous line of the paragraph.
    """
    if position > 0 and not text[position - 1].isspace():
        return False
    after = text[position + 1:]
    if after and not after[0].isspace():
        return False
    before = text[:position].rstrip()
    if not before and text[position] != "-":
        before = "".join(char for char, _ in previous_chars).rstrip()
    if not before or before[-1] == "|":
        return False
    return bool(after.strip() or "".join(char for char, _ in next_chars).strip())


TOKEN_OPENERS = "([{\"'“‘"


def _is_double_hyphen_dash(text, start, next_chars):
    """True when the "--" at start is a dash: after a word, or spaced with text after it.

    "--flag" at the start of a token is a command flag, and a "--" with
    nothing after it in the paragraph is left alone. An unspaced "--" with
    a digit on each side ("35--37%", "1--~595") is a numeric range.
    """
    following = text[start + 2:] + (" " + "".join(char for char, _ in next_chars) if next_chars else "")
    if not following.strip():
        return False
    if start > 0 and text[start - 1].isdigit() and re.match(r"~?\d", following):
        return False
    if _starts_token(text, start):
        return following[0].isspace()
    return True


def _starts_token(text, start):
    """True when only opening brackets and quotes stand between start and a space or the line start.

    A quote right after a word closes a quote, so '"go"--then' is not a token start.
    """
    index = start - 1
    while index >= 0 and text[index] in TOKEN_OPENERS:
        index -= 1
    return index < 0 or text[index].isspace()


def scan_line(chars, next_chars=(), previous_chars=()):
    """Return (column, check, token) for each dash, arrow and curly quote in one line's visible chars."""
    text = "".join(char for char, _ in chars)
    found = []
    for position, char in enumerate(text):
        column = chars[position][1]
        if char in DASH_CHARS:
            if char == "–" and _is_range(chars, position):
                continue
            left = _nearest(chars, position, -1, list(reversed(previous_chars)))
            right = _nearest(chars, position, 1, next_chars)
            if char in EM_DASH_FAMILY:
                if left or right:
                    found.append((column, "Unslop.Dashes", char))
            elif (left and not left.isdigit() and left not in DASH_CHARS) or \
                    (right and not right.isdigit() and right not in DASH_CHARS):
                found.append((column, "Unslop.Dashes", char))
        elif char in HYPHENS and _is_spaced_dash(text, position, next_chars, previous_chars):
            found.append((column, "Unslop.Dashes", char))
        elif char in ARROW_CHARS:
            found.append((column, "Unslop.Arrows", char))
        elif char in "“”‘’":
            found.append((column, "Unslop.CurlyQuotes", char))
    for match in re.finditer(r"(?<![-<>!])--(?![->])", text):
        if _is_double_hyphen_dash(text, match.start(), next_chars):
            found.append((chars[match.start()][1], "Unslop.Dashes", "--"))
    for pattern in (SPACED_ARROW, JOINED_ARROW):
        for match in pattern.finditer(text):
            found.append((chars[match.start(1)][1], "Unslop.Arrows", match.group(1)))
    return sorted(found)


def scan_lines(lines, wanted):
    """Return (line, column, check, message) for the scanned checks on the wanted lines."""
    alerts = []
    for run in get_runs(lines, get_prose_mask(lines)):
        if not wanted.intersection(run):
            continue
        visible = get_visible_chars([lines[number - 1] for number in run])
        for row, number in enumerate(run):
            if number not in wanted:
                continue
            following = visible[row + 1] if row + 1 < len(run) else ()
            preceding = visible[row - 1] if row else ()
            for column, check, token in scan_line(visible[row], following, preceding):
                alerts.append((number, column, check, SCANNER_MESSAGES[check].format(token)))
    return alerts


def merge_alerts(vale_alerts, scanned_alerts):
    """Union Vale's and the scanner's alerts, one document at a time.

    Both are (line, column, check, message). For the scanned checks, a line
    where the two disagree keeps every alert, and the ones only one side
    found are marked. Vale's other checks pass through unchanged.
    """
    keys = {(line, check) for line, _, check, _ in vale_alerts if check in SCANNED_CHECKS}
    keys |= {(line, check) for line, _, check, _ in scanned_alerts}
    merged = [alert for alert in vale_alerts if alert[2] not in SCANNED_CHECKS]
    for line, check in keys:
        from_vale = [alert for alert in vale_alerts if alert[0] == line and alert[2] == check]
        from_scan = [alert for alert in scanned_alerts if alert[0] == line and alert[2] == check]
        vale_columns = {alert[1] for alert in from_vale}
        scan_columns = {alert[1] for alert in from_scan}
        for alert in from_vale:
            if len(from_vale) > len(from_scan) and alert[1] not in scan_columns:
                alert = alert[:3] + (alert[3] + " [Vale only]",)
            merged.append(alert)
        extra = [alert for alert in from_scan if alert[1] not in vale_columns]
        for alert in extra[:max(0, len(from_scan) - len(from_vale))]:
            merged.append(alert[:3] + (alert[3] + " [scanner only]",))
    return sorted(merged)


def mask_block_quotes(text):
    """Return text with block-quote lines (and their lazy continuations) blanked."""
    lines = split_lines(text)
    keep = get_prose_mask(lines, skip_quotes=True)
    quoted = get_prose_mask(lines, skip_quotes=False)
    return "\n".join("" if quoted[index] and not keep[index] else line
                     for index, line in enumerate(lines)) + "\n"


def run_vale(binary, files, cwd):
    """Run Vale on files and return (path, line, column, check, message) tuples."""
    if not files:
        return []
    result = subprocess.run([str(binary), f"--config={CONFIG}", "--output=JSON", "--no-exit", *files],
                            cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise CheckError(f"vale exited {result.returncode}: {result.stderr.strip()}")
    try:
        report = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as error:
        raise CheckError(f"vale printed something that is not JSON: {error}") from error
    if not isinstance(report, dict):
        raise CheckError(f"vale printed an error instead of alerts: {result.stdout.strip()[:300]}")
    alerts = []
    for path, entries in report.items():
        for entry in entries:
            alerts.append((path, entry["Line"], entry["Span"][0], entry["Check"], entry["Message"]))
    return sorted(alerts)


def get_paragraph_lines(lines, changed):
    """Return the changed lines plus every line of a paragraph (get_runs) that holds one."""
    changed = set(changed)
    kept = set(changed)
    for run in get_runs(lines, get_prose_mask(lines)):
        if not changed.isdisjoint(run):
            kept.update(run)
    return kept


def lint_documents(binary, documents, scan=True):
    """Lint {label: (text, changed line numbers or None for all)}; return alerts on changed paragraphs.

    An alert is kept when any line of its paragraph changed, so a phrase that
    wraps from an unchanged line onto a changed one is not dropped. With scan,
    the scanner's alerts are merged in (merge_alerts).
    """
    by_label = {label: [] for label in documents}
    wanted_by_label = {}
    with tempfile.TemporaryDirectory(prefix="aa2-vale.") as scratch:
        owners = {}
        for label, (text, changed) in documents.items():
            lines = split_lines(text)
            if changed is None:
                changed = range(1, len(lines) + 1)
            wanted = get_paragraph_lines(lines, changed)
            vale_lines, shifts = get_footnotes_as_paragraphs(lines)
            wanted_by_label[label] = (lines, wanted, shifts)
            for group in select_groups(vale_lines, set(changed)):
                shadow = Path(scratch) / f"g{len(owners):05d}.md"
                group_text, offset = build_group_text(vale_lines, group)
                shadow.write_text(group_text, encoding="utf-8")
                owners[str(shadow)] = (label, offset)
        alerts = run_vale(binary, sorted(owners), scratch) if owners else []
    for path, line, column, check, message in alerts:
        label, offset = owners[path]
        lines, wanted, shifts = wanted_by_label[label]
        if line + offset in wanted:
            by_label[label].append((line + offset, column + shifts[line + offset - 1], check, message))
    kept = []
    for label, vale_alerts in by_label.items():
        lines, wanted, _ = wanted_by_label[label]
        merged = merge_alerts(vale_alerts, scan_lines(lines, wanted)) if scan else vale_alerts
        kept.extend((label,) + alert for alert in merged)
    return sorted(kept)


def check_changed(repo, base_ref):
    changed = get_changed_lines(repo, base_ref)
    documents = {}
    for path, lines in sorted(changed.items()):
        source = Path(repo) / path
        if not source.is_file():
            raise CheckError(f"changed file {path!r} is not a readable file in the work tree")
        documents[path] = (source.read_bytes().decode("utf-8"), lines)
    if not documents:
        return []
    return lint_documents(get_vale_binary(), documents)


def check_text(text, label):
    """Lint a PR, issue or comment body; block quotes are not the author's prose and are skipped."""
    return lint_documents(get_vale_binary(), {label: (mask_block_quotes(text), None)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--changed", metavar="BASE_REF", help="check lines added since BASE_REF")
    mode.add_argument("--text", metavar="FILE", help='check a PR, issue or comment body ("-" for stdin)')
    parser.add_argument("--repo", default=".", help="repository for --changed (default: current directory)")
    args = parser.parse_args(argv)
    try:
        if args.changed is not None:
            repo = _git(args.repo, "rev-parse", "--show-toplevel").strip()
            alerts = check_changed(repo, args.changed)
        elif args.text == "-":
            alerts = check_text(sys.stdin.buffer.read().decode("utf-8"), "<stdin>")
        else:
            alerts = check_text(Path(args.text).read_bytes().decode("utf-8"), args.text)
    except (CheckError, OSError, UnicodeDecodeError) as error:
        print(f"vale-unslop: {error}", file=sys.stderr)
        return 2
    for alert in alerts:
        print(format_alert(*alert))
    if alerts:
        print(f"vale-unslop: {len(alerts)} alert(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
