#!/usr/bin/env python3
"""Check prose against the mechanical unslop rules with a pinned Vale.

This is an agent-side check, not a CI gate. Two modes:

  check.py --changed <base-ref>   lines added since the merge base of <base-ref>
                                  and HEAD, in tracked Markdown files, including
                                  uncommitted edits to tracked files
  check.py --text <file>          a PR, issue or comment body; "-" reads stdin

Exit 0: no alert. Exit 1: at least one alert, each printed as
"<path>:<line>:<col>: <rule> (unslop <n>): <message>". Exit 2: the check could
not run (Vale missing or the wrong version, a git error, bad arguments).

Translated docs, archived history (docs/history, docs/audits), generated files
(merge=ours in .gitattributes), vendored files and this tool's canaries are
never checked. Vale skips code spans and fenced code by itself.

Each changed block is linted in a file of its own, padded with blank lines so
Vale's line numbers stay those of the source: linted whole, Vale 3.32 can move
an alert to another block's line (see build_group_text).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VALE_VERSION = "3.32.0"
HERE = Path(__file__).resolve().parent
CONFIG = HERE / "vale.ini"

ARCHIVED_PREFIXES = ("docs/history/", "docs/audits/")
# Vendored text, and the canaries that break every rule on purpose.
VENDORED_PREFIXES = ("app/static/vendor/", "tools/vale/canary/")
# A language suffix on the file stem: README_CN.md, Home-JA.md, guide.zh-TW.md.
TRANSLATED_SUFFIX = re.compile(
    r"[-_.](?:cn|zh(?:[-_](?:cn|tw|hk|hans|hant))?|ja|jp|ko|es|fr|de|it|ru|pt(?:[-_]br)?)\.md$",
    re.IGNORECASE)
HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
UNSLOP_NUMBER = re.compile(r"unslop (\d+)\b")
FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")


class CheckError(Exception):
    """The check could not run; the message says why."""


def is_checked_path(path, derived=frozenset()):
    """Return True when a repo-relative path is an English Markdown doc to check."""
    path = path.replace("\\", "/")
    if not path.lower().endswith(".md"):
        return False
    if path.startswith(ARCHIVED_PREFIXES) or path.startswith(VENDORED_PREFIXES):
        return False
    if TRANSLATED_SUFFIX.search(path.rsplit("/", 1)[-1]):
        return False
    return path not in derived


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
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            path, line_number, in_hunk = None, None, False
            continue
        if not in_hunk:
            if line.startswith("+++ "):
                target = line[4:].rstrip("\t")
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


def select_changed_lines(added, derived=frozenset()):
    """Keep only the checked paths of a parse_added_lines result."""
    return {path: lines for path, lines in added.items() if lines and is_checked_path(path, derived)}


def format_alert(path, line, column, check, message):
    match = UNSLOP_NUMBER.match(message)
    number = match.group(1) if match else "?"
    text = message[match.end():].lstrip(": ") if match else message
    return f"{path}:{line}:{column}: {check} (unslop {number}): {text}"


def _git(repo, *args):
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    result = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=repo, env=environment,
                            capture_output=True, text=True, encoding="utf-8", errors="surrogateescape")
    if result.returncode != 0:
        raise CheckError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def get_derived_paths(repo, paths):
    """Return the paths git marks merge=ours: the repo's generated files (Rule 26)."""
    if not paths:
        return frozenset()
    output = _git(repo, "check-attr", "-z", "merge", "--", *paths)
    fields = output.split("\0")
    return frozenset(fields[index] for index in range(0, len(fields) - 2, 3)
                     if fields[index + 2] == "ours")


def get_changed_lines(repo, base_ref):
    """Added lines of tracked Markdown since merge-base(base_ref, HEAD), working tree included."""
    merge_base = _git(repo, "merge-base", base_ref, "HEAD").strip()
    diff = _git(repo, "diff", "-U0", "--no-color", "--no-ext-diff", "--find-renames",
                merge_base, "--", "*.md", "*.MD")
    added = parse_added_lines(diff)
    return select_changed_lines(added, get_derived_paths(repo, sorted(added)))


def get_vale_binary():
    """Return the pinned Vale binary: $AA2_VALE_BIN, else the install.sh location."""
    explicit = os.environ.get("AA2_VALE_BIN")
    if explicit:
        binary = Path(explicit)
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        home = Path(os.environ.get("AA2_VALE_HOME") or Path(cache) / "aa2-vale")
        binary = home / VALE_VERSION / "vale"
    if not binary.is_file():
        raise CheckError(f"Vale {VALE_VERSION} is not installed at {binary}; run tools/vale/install.sh")
    result = subprocess.run([str(binary), "--version"], capture_output=True, text=True)
    version = result.stdout.strip().rsplit(" ", 1)[-1]
    if result.returncode != 0 or version != VALE_VERSION:
        raise CheckError(f"{binary} reports {result.stdout.strip() or 'nothing'}; this check pins Vale {VALE_VERSION}")
    return binary


def split_blocks(lines):
    """Split Markdown lines into blocks: (first, last) line numbers, 1-based, inclusive.

    A block is a run of non-blank lines. Front matter, fenced code and HTML
    comments are each one block even when they hold blank lines.
    """
    blocks = []
    index = 0
    if lines and lines[0].strip() == "---":
        for end in range(1, len(lines)):
            if lines[end].strip() in ("---", "..."):
                blocks.append((1, end + 1))
                index = end + 1
                break
    start = None
    closer = None
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if closer is not None:
            if closer(stripped):
                closer = None
        elif not stripped:
            if start is not None:
                blocks.append((start, index))
                start = None
            index += 1
            continue
        else:
            fence = FENCE_OPEN.match(line)
            if fence:
                mark = fence.group(1)
                closer = lambda text, mark=mark: (text.startswith(mark[0] * len(mark))
                                                  and not text.strip(mark[0]))
            elif "<!--" in line and "-->" not in line.split("<!--", 1)[1]:
                closer = lambda text: "-->" in text
        if start is None:
            start = index + 1
        index += 1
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
    """The group's lines at their own line numbers: blank lines stand in for the rest.

    Vale 3.32 can report a punctuation match at the wrong line when a block
    holds inline markup: it then searches from the first place the block's
    first word appears anywhere in the file. A file holding one group gives
    it nothing else to land on.
    """
    first, last = group
    return "\n" * (first - 1) + "\n".join(lines[first - 1:last]) + "\n"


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


def lint_documents(binary, documents):
    """Lint {label: (text, changed line numbers or None for all)}; return alerts on changed lines."""
    with tempfile.TemporaryDirectory(prefix="aa2-vale.") as scratch:
        owners = {}
        for label, (text, changed) in documents.items():
            lines = text.splitlines()
            wanted = set(range(1, len(lines) + 1)) if changed is None else set(changed)
            for group in select_groups(lines, wanted):
                shadow = Path(scratch) / f"g{len(owners):05d}.md"
                shadow.write_text(build_group_text(lines, group), encoding="utf-8")
                owners[str(shadow)] = (label, wanted)
        alerts = run_vale(binary, sorted(owners), scratch) if owners else []
    kept = []
    for path, line, column, check, message in alerts:
        label, wanted = owners[path]
        if line in wanted:
            kept.append((label, line, column, check, message))
    return sorted(kept)


def check_changed(repo, base_ref):
    changed = get_changed_lines(repo, base_ref)
    documents = {}
    for path, lines in sorted(changed.items()):
        source = Path(repo) / path
        if source.is_file():
            documents[path] = (source.read_text(encoding="utf-8"), lines)
    if not documents:
        return []
    return lint_documents(get_vale_binary(), documents)


def check_text(text, label):
    return lint_documents(get_vale_binary(), {label: (text, None)})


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
            alerts = check_text(sys.stdin.read(), "<stdin>")
        else:
            alerts = check_text(Path(args.text).read_text(encoding="utf-8"), args.text)
    except (CheckError, OSError) as error:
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
