#!/usr/bin/env python3
"""Flag open issues and pull requests that are missing a required label.

An issue needs at least one ``area: *`` and one ``priority: *`` label. A pull
request needs at least one kind label (``bug``, ``documentation`` or
``enhancement``) and one ``area: *``. A test/CI-only pull request is the one
exception: ``area: tests`` stands in for its kind, because there is no
user-facing kind to choose (matches how the existing backlog is labeled).

Two modes:

``--event``   Check only the issue or pull request that triggered the workflow,
              read from ``GITHUB_EVENT_PATH``. No API call, so it needs no
              token. The workflow runs with read-only permissions and without
              passing ``GITHUB_TOKEN`` to this step.

default       Sweep every open issue and pull request through the REST API.
              Needs ``GITHUB_TOKEN``/``GH_TOKEN``, or a signed-in ``gh`` CLI.

Findings become workflow annotations and a Markdown job summary. Local runs
with neither ``GITHUB_STEP_SUMMARY`` nor ``GITHUB_ACTIONS`` set also print the
Markdown table to stdout. A per-event check is advisory and always exits 0, so
opening an unlabeled issue does not paint the default branch red; the full
sweep exits 1 on findings, which is the daily flag. The workflow should not
be made a required status check.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request

AREA_PREFIX = "area: "
PRIORITY_PREFIX = "priority: "
KIND_LABELS = frozenset({"bug", "documentation", "enhancement"})
TEST_AREA = "area: tests"
API_VERSION = "2022-11-28"
PAGE_SIZE = 100
MAX_PAGES = 100

Item = collections.namedtuple("Item", "kind number title labels")
_TABLE_LINE_BREAK_RE = re.compile(r"\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")


def label_names(item):
    """Return an item's label names, tolerating strings and missing labels."""
    names = set()
    for label in item.get("labels") or ():
        if isinstance(label, str):
            names.add(label)
        elif isinstance(label, dict) and isinstance(label.get("name"), str):
            names.add(label["name"])
    return names


def _has_prefix(labels, prefix):
    return any(name.startswith(prefix) and name[len(prefix):].strip()
               for name in labels)


def missing_labels(kind, labels):
    """Return the label groups ``kind`` (``issue`` or ``pr``) is missing."""
    missing = []
    if kind == "pr" and not labels & KIND_LABELS and TEST_AREA not in labels:
        missing.append("kind (bug, documentation or enhancement)")
    if not _has_prefix(labels, AREA_PREFIX):
        missing.append("area: *")
    if kind == "issue" and not _has_prefix(labels, PRIORITY_PREFIX):
        missing.append("priority: *")
    return missing


def item_from(issue, kind=None):
    """Build an audit item from an API or event issue/pull-request object."""
    if kind is None:
        kind = "pr" if "pull_request" in issue else "issue"
    return Item(
        kind=kind,
        number=issue.get("number"),
        title=(issue.get("title") or "").strip(),
        labels=label_names(issue),
    )


def event_items(payload):
    """Return the open item an ``issues``/``pull_request*`` event describes.

    ``issues`` events carry ``issue``. ``pull_request`` and
    ``pull_request_target`` events carry ``pull_request`` instead, without the
    ``pull_request`` marker the issues endpoint uses to label a row as a PR.
    """
    issue = payload.get("issue")
    if isinstance(issue, dict):
        return [] if issue.get("state") == "closed" else [item_from(issue)]
    pull_request = payload.get("pull_request")
    if isinstance(pull_request, dict):
        if pull_request.get("state") != "closed":
            return [item_from(pull_request, kind="pr")]
    return []


def _github_get(path, token):
    request = urllib.request.Request(
        "https://api.github.com" + path,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "alexandria-label-audit",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _gh_open_items(repo):
    try:
        result = subprocess.run(
            ["gh", "api", "--paginate", "--slurp",
             f"/repos/{repo}/issues?state=open&per_page={PAGE_SIZE}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=180,
        )
    except FileNotFoundError:
        raise SystemExit("Install gh or set GITHUB_TOKEN to run the label audit.") from None
    except subprocess.TimeoutExpired:
        raise SystemExit(f"gh api timed out while listing open items for {repo}.") from None
    if result.returncode != 0:
        raise SystemExit(f"gh api failed: {result.stderr.strip()}")
    raw = result.stdout or ""
    if not raw.strip():
        raise SystemExit(
            f"gh api returned empty output while listing open items for {repo}."
        )
    pages = json.loads(raw)
    return [item for page in pages for item in page]


def open_items(repo):
    """Return every open issue and pull request in ``repo``.

    GitHub's issues endpoint returns pull requests too, each carrying a
    ``pull_request`` key, so one paginated listing covers both.
    """
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        return _gh_open_items(repo)
    items = []
    # An empty lookahead distinguishes exactly MAX_PAGES full pages from a
    # truncated listing.
    for page in range(1, MAX_PAGES + 2):
        try:
            batch = _github_get(
                f"/repos/{repo}/issues?state=open&per_page={PAGE_SIZE}&page={page}",
                token)
        except urllib.error.HTTPError as error:
            raise SystemExit(
                f"Could not list open items for {repo}: GitHub returned HTTP {error.code}."
            ) from None
        except (urllib.error.URLError, TimeoutError) as error:
            raise SystemExit(
                f"Could not reach GitHub while listing open items for {repo} "
                f"({type(error).__name__})."
            ) from None
        if page > MAX_PAGES and batch:
            raise SystemExit(f"{repo} has more than {MAX_PAGES * PAGE_SIZE} open items.")
        items.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
    return items


def audit(items):
    """Return one finding per item that is missing a required label group."""
    findings = []
    for item in items:
        missing = missing_labels(item.kind, item.labels)
        if missing:
            findings.append((item, missing))
    return findings


def _annotation_text(text):
    """Escape a GitHub annotation message."""
    return (text.replace("%", "%25").replace("\r", "%0D")
            .replace("\n", "%0A").strip())


def _shorten(text, limit):
    return text if len(text) <= limit else text[:limit - 1] + "\u2026"


def _audit_summary_line(checked, missing):
    if not missing:
        if not checked:
            return "No issues or pull requests to check."
        if checked == 1:
            return "The checked item has all required labels."
        return f"All {checked} checked items have their required labels."
    if checked == 1:
        return "The checked item is missing a required label."
    return f"{missing} of {checked} checked items are missing a required label."


def render_markdown(findings, checked):
    """Render the job summary with the findings table."""
    count = _audit_summary_line(checked, len(findings))
    if not findings:
        return count + "\n"
    lines = [
        count + "\n",
        "| # | type | title | missing |",
        "|---|---|---|---|",
    ]
    for item, missing in findings:
        title = (_TABLE_LINE_BREAK_RE.sub(" ", item.title)
                 .replace("\\", "\\\\").replace("|", "\\|"))
        lines.append(f"| #{item.number} | {item.kind} | {title} | "
                     f"{', '.join(missing)} |")
    return "\n".join(lines) + "\n"


def _has_env_value(name):
    return bool((os.environ.get(name) or "").strip())


def _write_summary(markdown):
    path = (os.environ.get("GITHUB_STEP_SUMMARY") or "").strip()
    if not path:
        return False
    with open(path, "a", encoding="utf-8") as stream:
        stream.write("### Label audit\n\n" + markdown)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--event", action="store_true",
                        help="check only the item in GITHUB_EVENT_PATH")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"),
                        help="owner/name to sweep (default: $GITHUB_REPOSITORY)")
    args = parser.parse_args(argv)

    if args.event:
        event_path = os.environ.get("GITHUB_EVENT_PATH")
        if not event_path:
            parser.error("--event needs GITHUB_EVENT_PATH (set by GitHub Actions)")
        payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        items = event_items(payload)
        if not items:
            print("No open issue or pull request in this event.")
            return 0
    else:
        if not args.repo:
            parser.error("set GITHUB_REPOSITORY or pass --repo owner/name")
        items = [item_from(issue) for issue in open_items(args.repo)]

    findings = audit(items)
    for item, missing in findings:
        title = _annotation_text(_shorten(item.title, 80))
        print(f"::warning title=Missing labels on #{item.number}::"
              f"{item.kind} #{item.number} '{title}' "
              f"is missing {_annotation_text(', '.join(missing))}")

    markdown = render_markdown(findings, len(items))
    # Send the full title table only to the summary file in Actions, or to
    # stdout in local runs. Actions reads stdout as a command stream, so only
    # the escaped, shortened annotations carry titles there.
    wrote_summary = _write_summary(markdown)
    if wrote_summary or _has_env_value("GITHUB_ACTIONS"):
        print(_audit_summary_line(len(items), len(findings)))
    else:
        print(markdown, end="")
    # Per-event checks are advisory: annotate, never fail the run. The sweep is
    # the flag, so drift still gets a failed daily run.
    return 1 if findings and not args.event else 0


if __name__ == "__main__":
    sys.exit(main())
