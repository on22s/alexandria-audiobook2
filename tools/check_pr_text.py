#!/usr/bin/env python3
"""Check that the description of a pull request follows the PR guidelines.

``--event``      Read the pull request from ``GITHUB_EVENT_PATH``. The workflow uses this.
``--body FILE``  Check a description before you open the pull request.

A missing part exits 1. A long description or a large change is only a warning, because some good changes need it.
The script sees that a section has text. It can't see whether the text is true. ``.github/CONTRIBUTING.md`` has the rules.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

SECTIONS = ("What changes for the user", "Limits", "How I checked it")
MAX_WORDS = 300
MAX_APP_LINES = 400

# Match openers in prose order so comments and code spans keep their contents.
_QUOTE = re.compile(r" {0,3}> ?")
_LIST_MARKER = r"(?:[-+*]|[0-9]{1,9}[.)])"
_CONTAINER = re.compile(rf"(?P<quote>{_QUOTE.pattern})| {{0,3}}{_LIST_MARKER} {{1,4}}| {{4,}}")
_CODE_OR_COMMENT = re.compile(
    rf"^(?P<prefix>(?:[ \t]*(?:>|{_LIST_MARKER}(?=[ \t])))*[ \t]*)"
    r"(?P<fence>`{3,}(?!`)(?=[^`\n]*$)|~{3,}(?!~))[^\n]*$"
    r"|(?<![\\`])(?:\\\\)*(?:\\`(?=`))?(?P<ticks>`+)(?!`)"
    r"(?:[^\n]|\n(?![ \t]*\n| {0,3}(?:#{1,6}(?:[ \t]|$)|>|`{3,}|~{3,}"
    rf"|{_LIST_MARKER}[ \t])))*?(?<!`)(?P=ticks)(?!`)"
    r"|<!--.*?(?:-->|\Z)", re.DOTALL | re.MULTILINE)
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$", re.MULTILINE)
_ISSUE = r"(?:[\w.-]+/[\w.-]+)?#\d+|https://github\.com/[\w.-]+/[\w.-]+/issues/\d+"
_CLOSES = rf"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?[ \t]+(?:{_ISSUE})"
_NAMES_ISSUE = rf"(?:{_CLOSES}|\b(?:related(?: to)?|part of):?[ \t]+(?:{_ISSUE}))"
_CLOSING_REFERENCE = re.compile(_CLOSES, re.IGNORECASE)
_GAP = r"(?:[ \t]+|[ \t]*\n[ \t]*)"  # A list can wrap onto the next line.
_MISSING_KEYWORD = re.compile(
    rf"{_CLOSES}(?:[ \t]*,{_GAP}?(?:and{_GAP})?|{_GAP}and{_GAP})(?:{_ISSUE})", re.IGNORECASE)
# "<the reason>" is what the template says.
_ISSUE_LINE = re.compile(rf"{_NAMES_ISSUE}|\bNo issue[:\uff1a](?! *<the reason>).*\w", re.IGNORECASE)
_ISSUE_LIST = re.compile(rf"^[ \t]*[-*][ \t]+{_NAMES_ISSUE}.*$", re.IGNORECASE | re.MULTILINE)
_NEGATED_CLOSE = re.compile(rf"(?:\bnot|n['’]t)[ \t]+{_CLOSES}", re.IGNORECASE)
# The last section often ends with these two. They don't say how somebody checked the change, so they are left out of it.
_AI = re.compile(r"^[^\w\n]*(?:This (?:pull request|PR) is from\b.*\bAI model\b|Generated with \[Claude Code\].*)", re.IGNORECASE | re.MULTILINE)
_REVIEW = re.compile(r"^[^\w\n]*Review:.*\b\d+(?:\.\d+)?/10\b.*", re.IGNORECASE | re.MULTILINE)
# A list item that is only a label is what the template leaves behind. A line that only names issues tells nobody what changed.
_LABEL = re.compile(r"^[ \t]*[-*][^:\n]*:[ \t]*$", re.MULTILINE)
_ISSUE_WORDS = frozenset("close closes closed fix fixes fixed resolve resolves resolved related to part of and".split())


def _get_fence_end(body, opening):
    """Find the closing fence or the end of its Markdown container."""
    fence = opening["fence"]
    # Keep the nesting order. A list continues with indentation in place of
    # its marker, whereas each quoted line must repeat the quote marker.
    containers = list(_CONTAINER.finditer(opening["prefix"].expandtabs(4)))
    boundary = opening.end()
    while boundary < len(body):
        end = body.find("\n", boundary + 1)
        if end == -1:
            end = len(body)
        line = body[boundary + 1:end].expandtabs(4)
        for container in containers:
            if container["quote"]:
                prefix = _QUOTE.match(line)
                if prefix is None:
                    return boundary
                line = line[prefix.end():]
            elif line.strip():
                width = len(container[0])
                if not line.startswith(" " * width):
                    return boundary
                line = line[width:]
        stripped = line.lstrip(" ")
        rest = stripped.lstrip(fence[0])
        if len(line) - len(stripped) <= 3 and len(stripped) - len(rest) >= len(fence) and not rest.strip(" \t"):
            return end
        boundary = end
    return boundary


def _get_text_and_inline_close(body):
    """Keep inline text for section checks, but flag closing references inside it."""
    body = (body or "").replace("\r\n", "\n")
    inline_close = False
    parts = []
    cursor = 0
    while match := _CODE_OR_COMMENT.search(body, cursor):
        parts.append(body[cursor:match.start()])
        cursor = match.end()
        if match["fence"]:
            cursor = _get_fence_end(body, match)
            parts.append("code")
        elif match["ticks"]:
            # A heading ends on its own line. Resume before the next paragraph's ticks.
            if "\n" in match[0] and _HEADING.match(body, body.rfind("\n", 0, match.start()) + 1):
                cursor = match.end("ticks")
                parts.append(body[match.start():cursor])
                continue
            parts.append(match[0])
            inline_close |= bool(_CLOSING_REFERENCE.search(match[0].replace("\n", " ")))
    parts.append(body[cursor:])
    return "".join(parts).replace("**", "").replace("_", ""), inline_close


def get_plain_text(body):
    """Return the description without comments, formatting marks and fenced examples."""
    return _get_text_and_inline_close(body)[0]


def get_section_text(body, title):
    """Return the text below the heading ``title`` with its subsections, or None if there is no such heading."""
    headings = list(_HEADING.finditer(body))
    for at, heading in enumerate(headings):
        # Only the words count, not an emoji, a number, or a colon beside them.
        if " ".join(re.findall(r"[^\W\d]+", heading[2])).casefold() == title.casefold():
            end = next((later.start() for later in headings[at + 1:] if len(later[1]) <= len(heading[1])), len(body))
            return body[heading.end():end]
    return None


def is_filled(text):
    """Return whether ``text`` says more than the labels of the template and the numbers of issues."""
    return any(not word.isdigit() and word.casefold() not in _ISSUE_WORDS for word in re.findall(r"\w+", _LABEL.sub("", text)))


def get_problems(body):
    """Return the errors that block a merge."""
    body, inline_close = _get_text_and_inline_close(body)
    unsigned = _REVIEW.sub("", _AI.sub("", body))
    problems = []
    for title in SECTIONS:
        text = get_section_text(unsigned, title)
        if text is None:
            problems.append(f'Add the heading "## {title}" and write that section.')
        elif not is_filled(text):
            problems.append(f'The section "{title}" is empty. Write at least one sentence. '
                            'Text between "<!--" and "-->" is hidden and does not count.')
    if inline_close:
        problems.append('Remove the backticks around closing references so GitHub can close the issues.')
    elif not _ISSUE_LINE.search(body):
        problems.append('Name the issue: "Closes #123" if this fixes all of it, or "Related: #123". '
                        'If there is none, write "No issue: " and the reason.')
    if _MISSING_KEYWORD.search(body):
        problems.append('Repeat the closing keyword before each issue number, as in "Closes #1, closes #2".')
    if _AI.search(body) and not _REVIEW.search(body):
        problems.append('An AI model wrote this, so it needs a line that starts with "Review:" and has the score, '
                        'such as "Review: 2 rounds (7/10, 9/10)." '
                        "A maintainer arranges the review. Add the line when it is done.")
    return problems


def get_warnings(body, app_lines=0):
    """Return one sentence for each thing to look at again. None of them blocks a merge."""
    body = get_plain_text(body)
    warnings = []
    if (words := len(_ISSUE_LIST.sub("", body).split())) > MAX_WORDS:  # A list of issues with their titles is quick to skip.
        warnings.append(f"The description has {words} words. Aim for {MAX_WORDS} or fewer.")
    if app_lines > MAX_APP_LINES:
        warnings.append(f"This changes {app_lines} lines of app code. Aim for fewer than {MAX_APP_LINES}. "
                        "If it is more than 1,000, split the change or say why it can't be split.")
    if _NEGATED_CLOSE.search(body):
        warnings.append('GitHub closes an issue even if you write "does not close" in front of its number. Write "Related: #123".')
    return warnings


def get_app_lines(base, head="HEAD"):
    """Return how many lines of app code changed, without tests, libraries of others, and JSON files."""
    result = subprocess.run(
        ["git", "diff", "--numstat", base, head, "--", ":(top)app", ":(top,exclude)app/tests",
         ":(top,exclude)app/static/vendor", ":(top,exclude)*.json"],
        capture_output=True, text=True, encoding="utf-8", check=True)
    return sum(int(count) for line in result.stdout.splitlines() for count in line.split("\t")[:2] if count != "-")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--event", action="store_true", help="check the pull request of this workflow run")
    source.add_argument("--body", type=Path, help="check the description in this file")
    parser.add_argument("--base", help="also count the changed lines of app code since this commit")
    args = parser.parse_args(argv)
    if args.event:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        body = event["pull_request"]["body"]
    else:
        body = args.body.read_text(encoding="utf-8-sig")
    problems = get_problems(body)
    app_lines = 0
    try:
        app_lines = get_app_lines(args.base) if args.base else 0
    except (OSError, subprocess.CalledProcessError) as error:  # The count only warns, so it must not block.
        print(f"Could not count the changed lines: {error}")
    warnings = get_warnings(body, app_lines)
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for level, sentences in (("error", problems), ("warning", warnings)):
        for sentence in sentences:
            print(f"::{level}::{sentence}" if in_actions else f"{level}: {sentence}")
    if problems:
        print("Edit the description of the pull request. That starts a new check. \"Re-run\" would read the old description again.")
        print("The rules: https://github.com/on22s/alexandria-audiobook2/blob/main/.github/CONTRIBUTING.md#pr-guidelines")
    else:
        print("The description has every part that it needs.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
