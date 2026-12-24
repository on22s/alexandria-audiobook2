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

_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_ISSUE = r"(?:[\w.-]+/[\w.-]+)?#\d+|https://github\.com/[\w.-]+/[\w.-]+/issues/\d+"
_CLOSES = rf"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?[ \t]+(?:{_ISSUE})"
_ISSUE_LINE = re.compile(rf"{_CLOSES}|\brelated(?: to)?:?[ \t]+(?:{_ISSUE})|^No issue:[ \t]*\w", re.IGNORECASE | re.MULTILINE)
_NEGATED_CLOSE = re.compile(rf"(?:\bnot|n['’]t)[ \t]+{_CLOSES}", re.IGNORECASE)
_AI = re.compile(r"^\W*This (?:pull request|PR) is from\b.*\bAI model\b|\bGenerated with \[Claude Code\]", re.IGNORECASE | re.MULTILINE)
_REVIEW = re.compile(r"^\W*Review:.*\b\d+(?:\.\d+)?/10\b", re.IGNORECASE | re.MULTILINE)
# A list item that is only a label is what the template leaves behind. A line that only names issues tells nobody what changed.
_LABEL = re.compile(r"^[ \t]*[-*][^:\n]*:[ \t]*$", re.MULTILINE)
_ISSUE_WORDS = frozenset("close closes closed fix fixes fixed resolve resolves resolved related to and".split())


def get_section_text(body, title):
    """Return the text below the heading ``title`` with its subsections, or None if there is no such heading."""
    headings = list(_HEADING.finditer(body))
    for at, heading in enumerate(headings):
        if heading[2].casefold() == title.casefold():
            end = next((later.start() for later in headings[at + 1:] if len(later[1]) <= len(heading[1])), len(body))
            return body[heading.end():end]
    return None


def is_filled(text):
    """Return whether ``text`` says more than the labels of the template and the numbers of issues."""
    return any(not word.isdigit() and word.casefold() not in _ISSUE_WORDS for word in re.findall(r"\w+", _LABEL.sub("", text)))


def get_problems(body):
    """Return one sentence for each part that the description ``body`` is missing."""
    body = _COMMENT.sub("", (body or "").replace("\r\n", "\n"))
    problems = []
    for title in SECTIONS:
        text = get_section_text(body, title)
        if text is None:
            problems.append(f'Add the heading "## {title}" and write that section.')
        elif not is_filled(text):
            problems.append(f'The section "{title}" is empty. Write at least one sentence.')
    if not _ISSUE_LINE.search(body):
        problems.append('Name the issue: "Closes #123" if this fixes all of it, or "Related: #123". '
                        'If there is none, write "No issue: " and the reason.')
    if _AI.search(body) and not _REVIEW.search(body):
        problems.append('An AI model wrote this, so it needs a line such as "Review: 2 rounds (7/10, 9/10)." '
                        "A maintainer arranges the review. Add the line when it is done.")
    return problems


def get_warnings(body, app_lines=0):
    """Return one sentence for each thing to look at again. None of them blocks a merge."""
    body = _COMMENT.sub("", body or "")
    warnings = []
    if (words := len(body.split())) > MAX_WORDS:
        warnings.append(f"The description has {words} words. Aim for {MAX_WORDS} or fewer.")
    if app_lines > MAX_APP_LINES:
        warnings.append(f"This changes {app_lines} lines of app code. Aim for fewer than {MAX_APP_LINES}, or say why it can't be split.")
    if _NEGATED_CLOSE.search(body):
        warnings.append('GitHub closes an issue even if you write "does not close" in front of its number. Write "Related: #123".')
    return warnings


def get_app_lines(base, head="HEAD"):
    """Return how many lines of app code changed, without tests and JSON files."""
    result = subprocess.run(
        ["git", "diff", "--numstat", base, head, "--", ":(top)app", ":(top,exclude)app/tests", ":(top,exclude)*.json"],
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
        body = args.body.read_text(encoding="utf-8")
    problems = get_problems(body)
    warnings = get_warnings(body, get_app_lines(args.base) if args.base else 0)
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for level, sentences in (("error", problems), ("warning", warnings)):
        for sentence in sentences:
            print(f"::{level}::{sentence}" if in_actions else f"{level}: {sentence}")
    if problems:
        print("Edit the description of the pull request. The check then runs again by itself.")
        print("The rules: https://github.com/on22s/alexandria-audiobook2/blob/main/.github/CONTRIBUTING.md#pr-guidelines")
    else:
        print("The description has every part that it needs.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
