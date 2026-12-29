#!/usr/bin/env python3
"""Check prose against the Unslop and Alexandria rules with a pinned Vale.

This is an agent-side check, not a CI gate. Three modes:

  check.py --changed <base-ref>   lines added since the merge base of <base-ref>
                                  and HEAD, in tracked Markdown files, including
                                  uncommitted edits, plus every line of untracked
                                  (not ignored) Markdown files
  check.py --text <file>          a PR, issue or comment body; "-" reads stdin
  check.py --ui [<file> ...]      UI copy and user guides, whole files, with the
                                  AlexandriaUI rules only (see "UI mode" below)

Exit 0: no alert. Exit 1: at least one alert, each printed as
"<path>:<line>:<col>: <rule>: <message>". Unslop rules include their number.
Exit 2: the check could not run (Vale missing or the wrong version, a git
error, bad arguments).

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

One Markdown reader (parse_document, backed by the pinned markdown-it-py
wheel) decides what is prose, code, HTML, paragraph and link title for the
mask, the scanner, block splitting and Vale groups (Rule 15). Prose is
paragraphs, headings, list items, block quotes, table cells, link text and
link titles. Code spans, code blocks, HTML blocks and URLs are not prose.
Footnote definitions are normalized to paragraphs before parsing
(get_footnotes_as_paragraphs) so both Vale and markdown-it-py read them with
exact column shifts.

Vale 3.32 lints nothing after a run of three or more backticks on its line,
so build_group_text masks every such run outside code. It also starts each
group with an empty HTML comment, so Vale never reads a "---" block as front
matter.

Vale 3.32 can move an alert to another line or drop it, so two safeguards run:
- Unslop checks each changed block in a file of its own with no padding. The
  block's line offset is added to Vale's line number (see build_group_text).
- For dashes, arrows and curly quotes, an independent scanner (scan_lines)
  reads the same lines, and the two results are merged. An alert only one of
  them found is still reported, marked "[scanner only]" or "[Vale only]".

Alexandria checks the visible prose of a document together, so a spelling
in one paragraph can conflict with a spelling in another (build_prose_rows).

UI mode reads UI_SOURCES when no file is given: the English UI catalog, the
pages in app/static, README.md and the English guides. It has its own config,
vale-ui.ini, and none of its rules run in the other two modes. Guides get the
link, image, heading, position and spelling rules, not the button and message
rules. The catalog is generated, so change a string where it is written, then
run tools/regen_derived.sh. Not read: title, placeholder and aria-label
attributes and <pre> text in a page (the catalog holds the translated ones),
and text that JavaScript builds without the catalog.
"""
import argparse
import hashlib
import html
import json
import os
import platform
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
# Pure-Python wheels installed by install.sh into $AA2_VALE_HOME/python/ and
# loaded via zipimport after their sha256 is checked (never installed into app/env).
MARKDOWN_IT_VERSION = "4.4.0"
MARKDOWN_IT_WHEELS = (
    ("markdown_it_py-4.4.0-py3-none-any.whl",
     "54aabf22be5c222fb6267aa11bed4c616658c7cee1ba0dc9bd87a1e3258395ad"),
    ("mdurl-0.1.2-py3-none-any.whl",
     "84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8"),
)
_MARKDOWN_PARSER = None
HERE = Path(__file__).resolve().parent
CONFIG = HERE / "vale.ini"
UI_CONFIG = HERE / "vale-ui.ini"
UI_SOURCES = ("app/static/i18n/ui.en.json", "app/static/*.html", "README.md", "docs/guides/*.md", "docs/wiki/*.md")
# The sections of vale-ui.ini. Vale skips any other file and reports no alert.
UI_SUFFIXES = (".json", ".html", ".md")

ARCHIVED_PREFIXES = ("docs/history/", "docs/audits/")
# Vendored text, and the canaries that break every rule on purpose.
VENDORED_PREFIXES = ("app/static/vendor/", "tools/vale/canary/")
# A language suffix on the file stem, for the locales this repo translates
# into (README_CN.md, README_ES.md, Home-JA.md). Other suffixes are English
# names (ship-it.md, opt-in-de.md) and are checked.
TRANSLATED_SUFFIX = re.compile(r"[-_.](?:cn|es|ja)\.md$", re.IGNORECASE)
HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
UNSLOP_NUMBER = re.compile(r"unslop (\d+)\b")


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
    if match:
        check += f" (unslop {match.group(1)})"
        message = message[match.end():].lstrip(": ")
    return f"{path}:{line}:{column}: {check}: {message}"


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


def get_vale_home():
    """Return the tool's cache directory: $AA2_VALE_HOME, else $XDG_CACHE_HOME/aa2-vale."""
    explicit = os.environ.get("AA2_VALE_HOME")
    if explicit:
        return Path(explicit)
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "aa2-vale"


def get_vale_binary():
    """Return the pinned Vale binary: $AA2_VALE_BIN, else the install.sh location.

    The binary must match the pinned sha256; it is never run before that check.
    """
    explicit = os.environ.get("AA2_VALE_BIN")
    binary = Path(explicit) if explicit else get_vale_home() / VALE_VERSION / "vale"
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


def get_markdown_wheels():
    """Return verified paths to the pinned markdown-it-py wheels installed by install.sh."""
    python_dir = get_vale_home() / "python"
    verified = []
    for filename, expected in MARKDOWN_IT_WHEELS:
        wheel = python_dir / filename
        if not wheel.is_file():
            raise CheckError(f"{filename} is not installed at {wheel}; run tools/vale/install.sh")
        actual = get_file_sha256(wheel)
        if actual != expected:
            raise CheckError(f"{wheel} has sha256 {actual}, not the pinned {filename}; run tools/vale/install.sh")
        verified.append(str(wheel))
    return tuple(verified)


def _is_module_in_wheel(module, wheel_path):
    """Return True when module.__file__ resolves inside the verified wheel archive."""
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        return False
    prefix = os.path.realpath(wheel_path) + os.sep
    return os.path.realpath(mod_file).startswith(prefix)


def get_markdown_parser():
    """Return the pinned markdown-it-py CommonMark+table parser after checking wheel hashes."""
    global _MARKDOWN_PARSER
    wheels = get_markdown_wheels()
    added = []
    try:
        for wheel in reversed(wheels):
            if wheel not in sys.path:
                sys.path.insert(0, wheel)
                added.append(wheel)
        import markdown_it
        import mdurl
        version = getattr(markdown_it, "__version__", None)
        if version != MARKDOWN_IT_VERSION or not _is_module_in_wheel(markdown_it, wheels[0]):
            raise CheckError(
                f"loaded markdown_it {version!r} from {getattr(markdown_it, '__file__', None)!r}, "
                f"not the pinned {MARKDOWN_IT_VERSION} wheel {wheels[0]}"
            )
        if not _is_module_in_wheel(mdurl, wheels[1]):
            raise CheckError(
                f"loaded mdurl from {getattr(mdurl, '__file__', None)!r}, "
                f"not the pinned wheel {wheels[1]}"
            )
        if _MARKDOWN_PARSER is None:
            _MARKDOWN_PARSER = markdown_it.MarkdownIt("commonmark").enable("table")
        return _MARKDOWN_PARSER
    finally:
        for wheel in added:
            sys.path.remove(wheel)


def split_blocks(lines):
    """Split Markdown lines into blocks: (first, last) line numbers, 1-based, inclusive.

    A block is a run of lines that are not blank (read_markdown), so fenced
    code and an HTML block are each one block even when they hold blank
    lines.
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

    Every line but code (parse_document: a real fence's lines, an indented
    code block) is masked. A code span that holds such a run, as its
    delimiters or inside it, is masked whole, on every line of its paragraph
    it wraps onto; spans never pair across a block boundary because
    markdown-it-py parses them. A run in no code span (unmatched, escaped, or
    inside a link destination, an HTML tag or a comment) is masked alone.
    Container markers ("> ", "- ") are kept.
    """
    masked = [list(row) for row in rows]
    parsed = parse_document(rows)
    for text, places in parsed["code_spans"]:
        if LONG_BACKTICKS.search(text):
            for line_idx, column in places:
                if 0 <= line_idx < len(masked) and 1 <= column <= len(masked[line_idx]):
                    masked[line_idx][column - 1] = "C"
    for index, row in enumerate(masked):
        if parsed["lines"][index][0] not in ("fence", "code"):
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


# The independent scanner. It reads Markdown through the same markdown-it-py
# parser (parse_document) and finds the punctuation that Dashes, Arrows and
# CurlyQuotes look for, so an alert Vale moves or drops is still reported.
SCANNED_CHECKS = ("Unslop.Dashes", "Unslop.Arrows", "Unslop.CurlyQuotes")
SCANNER_MESSAGES = {
    "Unslop.Dashes": "unslop 13: dash used as punctuation; use a period or a comma.",
    "Unslop.Arrows": "unslop 33: arrow '{}'; spell it out.",
    "Unslop.CurlyQuotes": "unslop 19: curly quote '{}'; use a straight quote.",
}
CODE_MARK = "\x00"
ALNUM = re.compile(r"[^\W_]")
BARE_URL = re.compile(r"https?://\S+", re.IGNORECASE)
HTML_ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
ASCII_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
TRAILING_ATX_HASHES = re.compile(r"[ \t]+#+[ \t]*$")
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
# GitHub alert blocks: the author's own text, though written as a block quote.
ALERT_MARKER = re.compile(r"^\s*>\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", re.IGNORECASE)


def _locate_content_line(raw_line, cline, is_heading=False):
    """Return the 0-based start column of an inline content line inside raw_line."""
    if not cline:
        return len(raw_line)
    if raw_line.endswith(cline):
        return len(raw_line) - len(cline)
    rstripped = raw_line.rstrip(" \t")
    if rstripped.endswith(cline):
        return len(rstripped) - len(cline)
    if is_heading:
        trimmed = TRAILING_ATX_HASHES.sub("", raw_line).rstrip(" \t")
        if trimmed.endswith(cline):
            return len(trimmed) - len(cline)
    found = raw_line.find(cline)
    return found if found >= 0 else 0


def _build_inline_line_col(inline_content, clean_lines, shifts, start_line, is_heading=False,
                           is_table_cell=False, row_cursor=0):
    """Map each offset in inline_content to (0-based line_idx, 1-based original column)."""
    content_lines = inline_content.split("\n")
    line_col = []
    next_cursor = row_cursor
    for offset, cline in enumerate(content_lines):
        line_idx = start_line + offset
        raw_line = clean_lines[line_idx] if line_idx < len(clean_lines) else ""
        shift = shifts[line_idx] if line_idx < len(shifts) else 0
        escaped_pipes = False
        if is_table_cell:
            found = raw_line.find(cline, next_cursor)
            if found >= 0:
                col0, next_cursor = found, found + len(cline)
            elif "|" in cline:
                escaped = cline.replace("|", "\\|")
                found = raw_line.find(escaped, next_cursor)
                if found >= 0:
                    col0, next_cursor, escaped_pipes = found, found + len(escaped), True
                else:
                    col0, next_cursor = next_cursor, next_cursor + len(cline)
            else:
                col0 = next_cursor
        else:
            col0 = _locate_content_line(raw_line, cline, is_heading=is_heading)
        extra = 0
        for index, ch in enumerate(cline):
            if escaped_pipes and ch == "|":
                extra += 1
            line_col.append((line_idx, col0 + index + extra + 1 + shift))
        if offset + 1 < len(content_lines):
            line_col.append((line_idx, col0 + len(cline) + extra + 1 + shift))
    return line_col, next_cursor


def _skip_inline_link_dest(text, pos):
    """Parse '(' destination [title] ')' at pos; return (end_pos, title_start_pos or None)."""
    length = len(text)
    if pos >= length or text[pos] != "(":
        return pos, None
    index = pos + 1
    while index < length and text[index].isspace():
        index += 1
    if index < length and text[index] == "<":
        index += 1
        while index < length and text[index] != ">":
            index += 2 if text[index] == "\\" and index + 1 < length else 1
        if index < length:
            index += 1
    else:
        parens = 0
        while index < length and not text[index].isspace():
            ch = text[index]
            if ch == "\\" and index + 1 < length:
                index += 2
                continue
            if ch == "(":
                parens += 1
            elif ch == ")":
                if parens == 0:
                    break
                parens -= 1
            index += 1
    while index < length and text[index].isspace():
        index += 1
    title_start = None
    if index < length and text[index] in "\"'(":
        opener = text[index]
        closer = ")" if opener == "(" else opener
        title_start = index + 1
        index += 1
        while index < length and text[index] != closer:
            index += 2 if text[index] == "\\" and index + 1 < length else 1
        if index < length:
            index += 1
        while index < length and text[index].isspace():
            index += 1
    if index < length and text[index] == ")":
        index += 1
    return index, title_start


def _find_ref_label_end(text):
    """Return the index of the closing ']:' for a reference definition, skipping escapes."""
    start = text.find("[")
    if start < 0:
        return -1
    index = start + 1
    length = len(text)
    while index < length:
        if text[index] == "\\" and index + 1 < length:
            index += 2
            continue
        if text[index] == "]" and index + 1 < length and text[index + 1] == ":":
            return index
        index += 1
    return -1


def _find_ref_title_positions(clean_lines, shifts, ref_map, title):
    """Return [(1-based line, 1-based col, line_text), ...] for a reference definition's title."""
    start, end = ref_map
    raw_lines = clean_lines[start:end]
    joined = "\n".join(raw_lines)
    line_col = []
    for offset, raw_line in enumerate(raw_lines):
        line_idx = start + offset
        shift = shifts[line_idx] if line_idx < len(shifts) else 0
        for col in range(len(raw_line)):
            line_col.append((line_idx, col + 1 + shift))
        if offset + 1 < len(raw_lines):
            line_col.append((line_idx, len(raw_line) + 1 + shift))
    index = _find_ref_label_end(joined)
    if index < 0:
        return []
    index += 2
    length = len(joined)
    while index < length and joined[index].isspace():
        index += 1
    if index < length and joined[index] == "<":
        index += 1
        while index < length and joined[index] != ">":
            index += 2 if joined[index] == "\\" and index + 1 < length else 1
        if index < length:
            index += 1
    else:
        while index < length and not joined[index].isspace():
            index += 1
    while index < length and joined[index].isspace():
        index += 1
    if index >= length or joined[index] not in "\"'(":
        return []
    return _split_title_lines(joined, index + 1, title, line_col)


def _map_decoded_chars(decoded, source, pos, line_col):
    """Map each character of decoded text back to its (0-based line_idx, 1-based col) in source."""
    places = []
    c_idx = 0
    while c_idx < len(decoded):
        ch = decoded[c_idx]
        if pos + 1 < len(source) and source[pos] == "\\" and source[pos + 1] == ch and ch in ASCII_PUNCTUATION:
            place = line_col[pos + 1] if pos + 1 < len(line_col) else None
            places.append((ch, place))
            pos += 2
            c_idx += 1
        elif pos < len(source) and source[pos] == "&":
            entity = HTML_ENTITY.match(source, pos)
            unescaped = html.unescape(entity.group(0)) if entity is not None else ""
            if entity is not None and unescaped != entity.group(0) and decoded.startswith(unescaped, c_idx):
                place = line_col[pos] if pos < len(line_col) else None
                for uch in unescaped:
                    places.append((uch, place))
                pos = entity.end()
                c_idx += len(unescaped)
            elif source[pos] == ch:
                place = line_col[pos] if pos < len(line_col) else None
                places.append((ch, place))
                pos += 1
                c_idx += 1
            else:
                found = source.find(ch, pos, pos + 8)
                if found >= 0:
                    place = line_col[found] if found < len(line_col) else None
                    places.append((ch, place))
                    pos = found + 1
                else:
                    place = line_col[min(pos, len(line_col) - 1)] if line_col else None
                    places.append((ch, place))
                c_idx += 1
        elif pos < len(source) and source[pos] == ch:
            place = line_col[pos] if pos < len(line_col) else None
            places.append((ch, place))
            pos += 1
            c_idx += 1
        else:
            found = source.find(ch, pos, pos + 8)
            if found >= 0:
                place = line_col[found] if found < len(line_col) else None
                places.append((ch, place))
                pos = found + 1
            else:
                place = line_col[min(pos, len(line_col) - 1)] if line_col else None
                places.append((ch, place))
            c_idx += 1
    return places, pos


def _find_title_end(source, title_start):
    """Return the index of the closing delimiter for a link title starting at title_start."""
    if title_start <= 0 or title_start > len(source) or source[title_start - 1] not in "\"'(":
        raise CheckError(f"could not locate link title opener at offset {title_start}")
    opener = source[title_start - 1]
    closer = ")" if opener == "(" else opener
    index = title_start
    while index < len(source):
        if source[index] == "\\" and index + 1 < len(source):
            index += 2
            continue
        if source[index] == closer:
            return index
        index += 1
    raise CheckError(f"could not locate closing delimiter {closer!r} for link title at offset {title_start}")


def _advance_title_newline(source, pos, title_end):
    """Advance past a literal or entity newline and following horizontal whitespace inside [pos, title_end)."""
    if pos < title_end and source[pos] == "\n":
        pos += 1
    elif pos < title_end and source[pos] == "&":
        entity = HTML_ENTITY.match(source, pos, title_end)
        if entity is not None and html.unescape(entity.group(0)) == "\n":
            pos = entity.end()
        else:
            raise CheckError(
                f"could not locate link title newline at source offset {pos} before title end {title_end}"
            )
    else:
        raise CheckError(
            f"could not locate link title newline at source offset {pos} before title end {title_end}"
        )
    while pos < title_end:
        if source[pos] in " \t":
            pos += 1
            continue
        if source[pos] == "&":
            entity = HTML_ENTITY.match(source, pos, title_end)
            if entity is not None and html.unescape(entity.group(0)) in (" ", "\t"):
                pos = entity.end()
                continue
        break
    return pos


def _split_title_lines(source, title_start, title, line_col):
    """Return [(1-based line, 1-based col, line_text, (col_per_char, ...)), ...] for a title."""
    if not title or title_start is None:
        return []
    title_end = _find_title_end(source, title_start)
    parts = title.split("\n")
    result = []
    pos = title_start
    for idx, raw_part in enumerate(parts):
        part = raw_part.lstrip(" \t") if idx > 0 else raw_part
        if part:
            if pos >= len(line_col):
                raise CheckError(
                    f"could not map link title line {part!r}: source position {pos} past end of {len(line_col)}"
                )
            mapped, pos = _map_decoded_chars(part, source, pos, line_col)
            cols = tuple(place[1] for _, place in mapped if place is not None)
            if len(cols) != len(part):
                raise CheckError(
                    f"could not map link title line {part!r}: mapped {len(cols)} of {len(part)} character(s)"
                )
            line_idx = mapped[0][1][0]
            result.append((line_idx + 1, cols[0], part, cols))
        if idx + 1 < len(parts):
            pos = _advance_title_newline(source, pos, title_end)
    return result


def _extract_inline(inline_token, clean_lines, shifts, is_heading=False, is_table_cell=False, row_cursor=0,
                    mark_urls=False):
    """Walk one markdown-it-py inline token; return (visible_by_line, code_spans, link_titles, next_cursor)."""
    start_line, end_line = inline_token.map
    source = inline_token.content
    line_col, next_cursor = _build_inline_line_col(
        source, clean_lines, shifts, start_line,
        is_heading=is_heading, is_table_cell=is_table_cell, row_cursor=row_cursor,
    )
    visible = {line_idx: [] for line_idx in range(start_line, end_line)}
    code_spans = []
    link_titles = []
    pos = 0
    autolink_depth = 0
    link_stack = []

    def _walk(children):
        nonlocal pos, autolink_depth
        for child in children or ():
            ctype = child.type
            if ctype in ("softbreak", "hardbreak"):
                nl = source.find("\n", pos)
                if nl >= 0:
                    pos = nl + 1
            elif ctype == "code_inline":
                markup = child.markup
                pattern = re.compile(r"(?<!`)" + re.escape(markup) + r"(?!`)")
                opener = pattern.search(source, pos)
                closer = pattern.search(source, opener.end()) if opener else None
                if opener and closer:
                    raw_span = source[opener.start():closer.end()]
                    places = [line_col[i] for i in range(opener.start(), closer.end())
                              if i < len(line_col) and source[i] != "\n"]
                    code_spans.append((raw_span, places))
                    touched = {}
                    for line_idx, col in places:
                        touched.setdefault(line_idx, col)
                    for line_idx, col in touched.items():
                        visible.setdefault(line_idx, []).append((CODE_MARK, col))
                    pos = closer.end()
            elif ctype == "html_inline":
                found = source.find(child.content, pos)
                if found >= 0:
                    pos = found + len(child.content)
            elif ctype == "link_open":
                if child.markup == "autolink":
                    autolink_depth += 1
                    link_stack.append(("autolink", ""))
                    if mark_urls and pos < len(line_col):
                        line_idx, col = line_col[pos]
                        visible.setdefault(line_idx, []).append((CODE_MARK, col))
                    gt = source.find(">", pos)
                    if gt >= 0:
                        pos = gt + 1
                else:
                    link_stack.append(("link", child.attrGet("title") or ""))
                    bracket = source.find("[", pos)
                    if bracket >= 0:
                        pos = bracket + 1
            elif ctype == "link_close":
                kind, title = link_stack.pop() if link_stack else ("link", "")
                if kind == "autolink":
                    autolink_depth = max(0, autolink_depth - 1)
                else:
                    close_bracket = source.find("]", pos)
                    if close_bracket >= 0:
                        pos = close_bracket + 1
                    if pos < len(source) and source[pos] == "(":
                        end_pos, title_start = _skip_inline_link_dest(source, pos)
                        if title and title_start is not None:
                            link_titles.extend(_split_title_lines(source, title_start, title, line_col))
                        pos = end_pos
                    elif pos < len(source) and source[pos] == "[":
                        end_ref = source.find("]", pos + 1)
                        if end_ref >= 0:
                            pos = end_ref + 1
            elif ctype == "image":
                bang = source.find("![", pos)
                if bang >= 0:
                    pos = bang + 2
                _walk(child.children)
                close_bracket = source.find("]", pos)
                if close_bracket >= 0:
                    pos = close_bracket + 1
                title = child.attrGet("title") or ""
                if pos < len(source) and source[pos] == "(":
                    end_pos, title_start = _skip_inline_link_dest(source, pos)
                    if title and title_start is not None:
                        link_titles.extend(_split_title_lines(source, title_start, title, line_col))
                    pos = end_pos
                elif pos < len(source) and source[pos] == "[":
                    end_ref = source.find("]", pos + 1)
                    if end_ref >= 0:
                        pos = end_ref + 1
            elif ctype in ("em_open", "em_close", "strong_open", "strong_close"):
                if child.markup:
                    found = source.find(child.markup, pos)
                    if found >= 0:
                        pos = found + len(child.markup)
            elif ctype == "text":
                if autolink_depth > 0:
                    continue
                content = child.content
                url_ranges = [(m.start(), m.end()) for m in BARE_URL.finditer(content)]
                mapped, pos = _map_decoded_chars(content, source, pos, line_col)
                url_idx = 0
                for c_idx, (ch, place) in enumerate(mapped):
                    while url_idx < len(url_ranges) and c_idx >= url_ranges[url_idx][1]:
                        url_idx += 1
                    in_url = url_idx < len(url_ranges) and url_ranges[url_idx][0] <= c_idx < url_ranges[url_idx][1]
                    if in_url and mark_urls and c_idx == url_ranges[url_idx][0]:
                        ch = CODE_MARK
                    elif in_url:
                        continue
                    if place is not None:
                        line_idx, col = place
                        visible.setdefault(line_idx, []).append((ch, col))

    _walk(inline_token.children)
    return visible, code_spans, link_titles, next_cursor


def parse_document(lines, *, mark_urls=False):
    """Parse lines once with markdown-it-py (CommonMark + GFM tables).

    With mark_urls, a URL leaves a code marker so the words around it do
    not become neighbors in the plain text.

    Returns a dict with:
      - lines: [(kind, paragraph_id, quoted, alert), ...] per line
      - units: [visible_by_line_dict, ...] per prose block/table-cell
      - code_spans: [(raw_text, [(0-based line_idx, 1-based col), ...]), ...]
      - link_titles: [(1-based line, 1-based col, title_text, title_cols), ...]
    """
    n_lines = len(lines)
    if n_lines == 0:
        return {"lines": [], "units": [], "code_spans": [], "link_titles": []}
    norm_lines, shifts = get_footnotes_as_paragraphs(lines)
    clean_lines = [OTHER_LINE_BREAKS.sub(" ", line) for line in norm_lines]
    env = {}
    tokens = get_markdown_parser().parse("\n".join(clean_lines) + "\n", env)

    kinds = [None] * n_lines
    paragraphs = [None] * n_lines
    in_quote = [False] * n_lines
    in_alert = [False] * n_lines

    quote_alerts = []
    para_count = 0
    current_para = None
    in_heading = False
    in_table_cell = False
    row_cursor = 0
    units = []
    code_spans = []
    link_titles = []

    for token in tokens:
        ttype = token.type
        tmap = token.map
        if ttype == "blockquote_open":
            s, e = tmap
            is_alert = any(quote_alerts) or (s < n_lines and ALERT_MARKER.match(lines[s]) is not None)
            quote_alerts.append(is_alert)
            for idx in range(s, min(e, n_lines)):
                in_quote[idx] = True
                if is_alert:
                    in_alert[idx] = True
        elif ttype == "blockquote_close":
            if quote_alerts:
                quote_alerts.pop()
        elif ttype == "fence":
            s, e = tmap
            closed = (s + 1 + token.content.count("\n")) < e
            for idx in range(s, min(e, n_lines)):
                if idx == s or (closed and idx == e - 1):
                    kinds[idx] = "fence"
                else:
                    kinds[idx] = "code"
        elif ttype == "code_block":
            s, e = tmap
            for idx in range(s, min(e, n_lines)):
                kinds[idx] = "blank" if not lines[idx].strip() else "code"
        elif ttype == "html_block":
            s, e = tmap
            for idx in range(s, min(e, n_lines)):
                kinds[idx] = "html"
        elif ttype == "hr":
            s, e = tmap
            for idx in range(s, min(e, n_lines)):
                kinds[idx] = "rule"
        elif ttype == "heading_open":
            s, e = tmap
            para_count += 1
            current_para = para_count
            in_heading = True
            if e - s > 1 and e - 1 < n_lines:
                kinds[e - 1] = "rule"
        elif ttype == "heading_close":
            in_heading = False
            current_para = None
        elif ttype == "paragraph_open":
            para_count += 1
            current_para = para_count
        elif ttype == "paragraph_close":
            current_para = None
        elif ttype == "table_open":
            s, _ = tmap
            if s + 1 < n_lines:
                kinds[s + 1] = "rule"
        elif ttype == "tr_open":
            para_count += 1
            current_para = para_count
            row_cursor = 0
        elif ttype == "tr_close":
            current_para = None
        elif ttype in ("th_open", "td_open"):
            in_table_cell = True
        elif ttype in ("th_close", "td_close"):
            in_table_cell = False
        elif ttype == "inline" and tmap is not None:
            s, e = tmap
            for idx in range(s, min(e, n_lines)):
                kinds[idx] = "prose"
                paragraphs[idx] = current_para
            visible, spans, titles, row_cursor = _extract_inline(
                token, clean_lines, shifts,
                is_heading=in_heading, is_table_cell=in_table_cell, row_cursor=row_cursor, mark_urls=mark_urls,
            )
            units.append(visible)
            code_spans.extend(spans)
            link_titles.extend(titles)

    seen_ref_maps = set()
    for ref in env.get("references", {}).values():
        ref_map = ref.get("map")
        if ref_map:
            s, e = ref_map
            for idx in range(s, min(e, n_lines)):
                if kinds[idx] is None:
                    kinds[idx] = "definition"
            map_key = (s, e)
            if ref.get("title") and map_key not in seen_ref_maps:
                seen_ref_maps.add(map_key)
                link_titles.extend(_find_ref_title_positions(clean_lines, shifts, ref_map, ref["title"]))

    line_info = []
    for idx in range(n_lines):
        kind = kinds[idx]
        if kind is None:
            if not lines[idx].strip():
                kind = "blank"
            elif in_quote[idx] and not lines[idx].replace(">", "").strip():
                kind = "break"
            else:
                kind = "rule"
        line_info.append((kind, paragraphs[idx] if kind == "prose" else None,
                          in_quote[idx], in_alert[idx] and in_quote[idx]))

    return {
        "lines": line_info,
        "units": units,
        "code_spans": code_spans,
        "link_titles": sorted(set(link_titles)),
    }


def read_markdown(lines):
    """Return one (kind, paragraph, quoted, alert) per line from markdown-it-py.

    kind is "fence" (a real fence's opening or closing line), "code" (inside
    a fence, or an indented code block), "html" (a CommonMark HTML block,
    including comments), "definition" (a link reference definition), "rule"
    (a thematic break, setext underline, table delimiter row or empty list
    item), "break" (">" markers alone: a blank line in a quote), "blank" or
    "prose". paragraph numbers the paragraph of a prose line; a heading or
    table row is a paragraph alone. quoted: the line is in a block quote, a
    lazy continuation included; alert: that quote is a GitHub alert block
    ("> [!NOTE]").
    """
    return parse_document(lines)["lines"]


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
    """Return, per line of a run, its prose characters as [(char, 1-based column)]."""
    parsed = parse_document(run_lines)
    merged = [[] for _ in run_lines]
    for unit in parsed["units"]:
        for line_idx, chars in unit.items():
            if 0 <= line_idx < len(merged):
                merged[line_idx].extend(chars)
    return merged


def get_code_spans(run_lines):
    """Return [(text, [(row, 1-based column), ...])] for each code span in run_lines."""
    return parse_document(run_lines)["code_spans"]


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
    parsed = parse_document(lines)
    for unit in parsed["units"]:
        line_indices = sorted(unit)
        if not any((idx + 1) in wanted for idx in line_indices):
            continue
        for pos, line_idx in enumerate(line_indices):
            number = line_idx + 1
            if number not in wanted:
                continue
            following = unit[line_indices[pos + 1]] if pos + 1 < len(line_indices) else ()
            preceding = unit[line_indices[pos - 1]] if pos else ()
            for column, check, token in scan_line(unit[line_idx], following, preceding):
                alerts.append((number, column, check, SCANNER_MESSAGES[check].format(token)))
    for line_number, _col, title_text, title_cols in parsed["link_titles"]:
        if line_number not in wanted:
            continue
        title_chars = list(zip(title_text, title_cols, strict=True))
        for column, check, token in scan_line(title_chars):
            alerts.append((line_number, column, check, SCANNER_MESSAGES[check].format(token)))
    return sorted(alerts)


def _is_entity_at(line_text, col):
    """Return True when a decoded HTML entity starts at 1-based col in line_text."""
    if not line_text or col < 1 or col > len(line_text):
        return False
    match = HTML_ENTITY.match(line_text, col - 1)
    return match is not None and html.unescape(match.group(0)) != match.group(0)


def merge_alerts(vale_alerts, scanned_alerts, lines=None, shifts=None):
    """Union Vale's and the scanner's alerts, one document at a time.

    Both are (line, column, check, message). For the scanned checks, a line
    where the two disagree keeps every alert, and the ones only one side
    found are marked. When Vale falls back to column 1 (plus any footnote
    shift) because a match was written as an HTML entity, the scanner's
    column is used instead. Vale's other checks pass through unchanged.
    """
    keys = {(line, check) for line, _, check, _ in vale_alerts if check in SCANNED_CHECKS}
    keys |= {(line, check) for line, _, check, _ in scanned_alerts}
    merged = [alert for alert in vale_alerts if alert[2] not in SCANNED_CHECKS]
    for line, check in keys:
        from_vale = [alert for alert in vale_alerts if alert[0] == line and alert[2] == check]
        from_scan = [alert for alert in scanned_alerts if alert[0] == line and alert[2] == check]
        vale_columns = {alert[1] for alert in from_vale}
        scan_columns = {alert[1] for alert in from_scan}
        line_text = lines[line - 1] if lines is not None and 1 <= line <= len(lines) else ""
        shift = shifts[line - 1] if shifts is not None and 1 <= line <= len(shifts) else 0
        unmatched_entities = [
            alert for alert in sorted(from_scan)
            if alert[1] not in vale_columns and _is_entity_at(line_text, alert[1])
        ]
        entity_idx = 0
        consumed_scan = set()
        for alert in from_vale:
            if (alert[1] == 1 + shift and alert[1] not in scan_columns
                    and entity_idx < len(unmatched_entities)):
                target_col = unmatched_entities[entity_idx][1]
                entity_idx += 1
                consumed_scan.add(target_col)
                alert = (alert[0], target_col, alert[2], alert[3])
            elif len(from_vale) > len(from_scan) and alert[1] not in scan_columns:
                alert = alert[:3] + (alert[3] + " [Vale only]",)
            merged.append(alert)
        extra = [alert for alert in from_scan
                 if alert[1] not in vale_columns and alert[1] not in consumed_scan]
        for alert in extra[:max(0, len(from_scan) - len(from_vale))]:
            merged.append(alert[:3] + (alert[3] + " [scanner only]",))
    return sorted(merged)


CONFLICT_PREFIX = re.compile(r"^ {0,3}(<{7,}|>{7,}|={7,}(?=[ \t]*$))(?=[ \t]|$)")


def get_ignored_marker_lines(lines, parsed, shifts=None):
    """Protect code examples, HTML, link titles and Setext headings from the raw Vale rule.

    A separator under a line of prose looks like a heading underline, even
    inside a real conflict. Check the surrounding document, since either edge
    can be outside the block that changed.
    """
    shifts = shifts or [0] * len(lines)
    ignored = {
        row + 1 for _, places in parsed["code_spans"]
        for row, col in places if col - shifts[row] <= 4
    }
    ignored.update(
        line_number for line_number, col, _, _ in parsed["link_titles"]
        if col - shifts[line_number - 1] <= 4
    )
    opening = None
    underlines = set()
    for number, (kind, *_) in enumerate(parsed["lines"], 1):
        if kind in ("fence", "code", "html") or number in ignored:
            ignored.add(number)
            continue
        match = CONFLICT_PREFIX.match(lines[number - 1])
        if not match:
            continue
        marker = match[1]
        if marker.startswith("<"):
            opening = len(marker)
            underlines.clear()
        elif marker.startswith(">"):
            if opening == len(marker):
                ignored.difference_update(underlines)
            opening = None
        elif kind == "rule":
            ignored.add(number)
            if opening == len(marker):
                underlines.add(number)
    return ignored


def mask_block_quotes(text):
    """Return text with block-quote lines (and their lazy continuations) blanked."""
    lines = split_lines(text)
    # Markers interrupt quoted text. A closing marker would otherwise start
    # seven nested quotes and swallow the next paragraph. Classify the lines
    # with a heading in each marker's place, but give Vale the source. A marker
    # in a footnote's later paragraph starts its line once the indent is gone.
    unindented, _ = get_footnotes_as_paragraphs(lines)
    reading = read_markdown([CONFLICT_PREFIX.sub("# marker", line) for line in unindented])
    return "\n".join(
        "" if quoted and not alert and kind in ("prose", "definition") else line
        for line, (kind, _, quoted, alert) in zip(lines, reading, strict=True)
    ) + "\n"


def run_vale(binary, files, cwd, config=CONFIG):
    """Run Vale on files and return (path, line, column, check, message) tuples.

    Vale also merges in a user's own config, and a rule set to NO there would
    be off here too. --no-global leaves that file out.
    """
    if not files:
        return []
    result = subprocess.run([str(binary), f"--config={config}", "--no-global", "--output=JSON", "--no-exit",
                             *files],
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


# Skip paths, filenames, flags and numbered adapter IDs such as male-lora-01.
# The executable is spelled ffmpeg in a command or a PATH diagnostic.
PROSE_LITERAL = re.compile(
    r"(?i:\b(?:https?://|www\.)\S+)|(?<![\w.-])(?:[\w.-]*[/\\][\w./\\-]*(?:[?#][\w.&=%/#+-]+)?|"
    r"[\w-]*\.[\w.-]*\w|--[\w-]+|(?:\w+-){2,}\d+\b)|"
    r"\bffmpeg\b(?=\s+-|[^.!?]*\bPATH\b)"
)


def build_prose_rows(lines, parsed, wanted):
    """Return one plain-text row and its source positions per prose unit.

    Vale keeps the first spelling it sees in a file. Put unchanged paragraphs
    first, even for an edit at the top, then report only changed paragraphs.
    A bar keeps repetition and phrase matches from crossing code, paths,
    paragraphs or table cells. Soft wraps within a paragraph become spaces.
    """
    # The API table copies operation names from the contract. Its generated
    # labels are not house terminology. Unslop still checks the original rows.
    generated = range(0)
    start = None
    for index, (kind, *_) in enumerate(parsed["lines"]):
        if kind == "html":
            if lines[index] == "<!-- api-reference-start -->":
                start = index
            elif start is not None and lines[index] == "<!-- api-reference-end -->":
                generated = range(start, index + 1)
                break
    units = list(parsed["units"])
    for number, _, title, columns in parsed["link_titles"]:
        units.append({number - 1: list(zip(title, columns, strict=True))})
    rows = []
    for unit in units:
        chars, places = [], []
        for index, visible in unit.items():
            if index in generated:
                continue
            for char, column in visible:
                chars.append("|" if char == CODE_MARK else char)
                places.append((index + 1, column))
            chars.append(" ")
            places.append((index + 1, 1))
        if places:
            chars[-1] = "|"
            text = re.sub(r"\s", " ", "".join(chars))
            text = PROSE_LITERAL.sub(lambda m: "|" * len(m.group()), text)
            rows.append((text, places))
    return sorted(rows, key=lambda row: (row[1][0][0] in wanted, row[1][0]))


def lint_documents(binary, documents, scan=True):
    """Lint {label: (text, changed line numbers or None for all)}; return alerts on changed paragraphs.

    An alert is kept when any line of its paragraph changed, so a phrase that
    wraps from an unchanged line onto a changed one is not dropped. Link
    titles are passed to both Vale and the scanner with their source line and
    column. With scan, the scanner's alerts are merged in (merge_alerts).
    """
    by_label = {label: [] for label in documents}
    wanted_by_label = {}
    ignored_markers = {}
    with tempfile.TemporaryDirectory(prefix="aa2-vale.") as scratch:
        owners = {}
        prose = {}
        for label, (text, changed) in documents.items():
            lines = split_lines(text)
            if changed is None:
                changed = range(1, len(lines) + 1)
            wanted = get_paragraph_lines(lines, changed)
            vale_lines, shifts = get_footnotes_as_paragraphs(lines)
            wanted_by_label[label] = (lines, wanted, shifts)
            parsed = parse_document(lines, mark_urls=True)
            ignored_markers[label] = get_ignored_marker_lines(vale_lines, parsed, shifts)
            rows = build_prose_rows(lines, parsed, wanted)
            if rows:
                shadow = Path(scratch) / f"p{len(prose):05d}.txt"
                shadow.write_text("\n".join(text for text, _ in rows), encoding="utf-8")
                prose[str(shadow)] = (label, rows)
            for group in select_groups(vale_lines, set(changed)):
                shadow = Path(scratch) / f"g{len(owners):05d}.block"
                group_text, offset = build_group_text(vale_lines, group)
                shadow.write_text(group_text, encoding="utf-8")
                owners[str(shadow)] = (label, offset, None, None)
            for line_number, col, title_text, title_cols in parsed["link_titles"]:
                if line_number not in wanted:
                    continue
                shadow = Path(scratch) / f"g{len(owners):05d}.block"
                clean_title = LONG_BACKTICKS.sub(lambda m: "C" * len(m.group()),
                                                 OTHER_LINE_BREAKS.sub(" ", title_text))
                shadow.write_text(GROUP_GUARD + "\n" + clean_title + "\n", encoding="utf-8")
                owners[str(shadow)] = (label, line_number - 2, col - 1, title_cols)
        alerts = run_vale(binary, sorted(owners.keys() | prose.keys()), scratch)
    for path, line, column, check, message in alerts:
        if path in prose:
            label, rows = prose[path]
            actual_line, actual_col = rows[line - 1][1][column - 1]
            if actual_line in wanted_by_label[label][1]:
                by_label[label].append((actual_line, actual_col, check, message))
            continue
        label, offset, col_offset, title_cols = owners[path]
        lines, wanted, shifts = wanted_by_label[label]
        actual_line = line + offset
        if check == "Alexandria.MergeConflictMarkers" and (
                col_offset is not None or actual_line in ignored_markers[label]):
            continue
        if actual_line in wanted:
            if title_cols is not None and 1 <= column <= len(title_cols):
                actual_col = title_cols[column - 1]
            else:
                shift = shifts[actual_line - 1] if col_offset is None else col_offset
                actual_col = column + shift
            by_label[label].append((actual_line, actual_col, check, message))
    kept = []
    for label, vale_alerts in by_label.items():
        lines, wanted, shifts = wanted_by_label[label]
        merged = merge_alerts(vale_alerts, scan_lines(lines, wanted), lines, shifts) if scan else vale_alerts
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


def get_ui_files(repo):
    """Return the repo-relative files of UI_SOURCES, without translated guides."""
    repo = Path(repo)
    files = []
    for pattern in UI_SOURCES:
        found = sorted(path.relative_to(repo).as_posix() for path in repo.glob(pattern) if path.is_file())
        if not found:
            raise CheckError(f"no file matches {pattern} in {repo}")
        files += [path for path in found
                  if not path.endswith(".md") or is_checked_path(path, lambda base: (repo / base).is_file())]
    return files


def check_ui(cwd, files):
    """Lint whole UI and guide files with vale-ui.ini.

    Vale walks a folder and says nothing about the files it skips, so a folder
    is refused even when its name ends like a file's.
    """
    for path in files:
        if Path(path).suffix not in UI_SUFFIXES:
            raise CheckError(f"--ui reads {', '.join(UI_SUFFIXES)} files, not {path!r}")
        if Path(cwd, path).is_dir():
            raise CheckError(f"--ui reads files, and {path!r} is a folder")
    return run_vale(get_vale_binary(), files, cwd, UI_CONFIG)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--changed", metavar="BASE_REF", help="check lines added since BASE_REF")
    mode.add_argument("--text", metavar="FILE", help='check a PR, issue or comment body ("-" for stdin)')
    mode.add_argument("--ui", nargs="*", metavar="FILE",
                      help="check UI copy and guides (default: the UI catalog, the pages and the English guides)")
    parser.add_argument("--repo", default=".",
                        help="repository for --changed, and for --ui without files (default: current directory)")
    args = parser.parse_args(argv)
    try:
        if args.changed is not None:
            repo = _git(args.repo, "rev-parse", "--show-toplevel").strip()
            alerts = check_changed(repo, args.changed)
        elif args.ui:
            alerts = check_ui(".", args.ui)
        elif args.ui is not None:
            repo = _git(args.repo, "rev-parse", "--show-toplevel").strip()
            alerts = check_ui(repo, get_ui_files(repo))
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
