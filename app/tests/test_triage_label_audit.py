"""The label audit names exactly the label groups an item is missing."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import sys
import urllib.error
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from tools import triage_label_audit as audit


def issue(number, title, *labels, pull_request=False):
    item = {"number": number, "title": title,
            "labels": [{"name": name} for name in labels]}
    if pull_request:
        item["pull_request"] = {"url": "https://example.invalid"}
    return item


class MissingLabelTests(unittest.TestCase):
    def test_labeled_issue_needs_nothing_more(self):
        self.assertEqual([], audit.missing_labels(
            "issue", {"area: review", "priority: high"}))

    def test_issue_missing_each_group_names_that_group(self):
        cases = (
            ({"area: tests"}, ["priority: *"]),
            ({"priority: low"}, ["area: *"]),
            ({"platform: windows"}, ["area: *", "priority: *"]),
            (set(), ["area: *", "priority: *"]),
        )
        for labels, expected in cases:
            with self.subTest(labels=labels):
                self.assertEqual(expected, audit.missing_labels("issue", labels))

    def test_bare_prefix_does_not_count_as_a_label(self):
        self.assertEqual(["area: *", "priority: *"],
                         audit.missing_labels("issue", {"area: ", "priority:"}))

    def test_pull_request_needs_a_kind_and_an_area(self):
        for kind in ("bug", "documentation", "enhancement"):
            with self.subTest(kind=kind):
                self.assertEqual([], audit.missing_labels("pr", {kind, "area: tts"}))
        self.assertEqual(["kind (bug, documentation or enhancement)"],
                         audit.missing_labels("pr", {"area: tts"}))
        self.assertEqual(["area: *"], audit.missing_labels("pr", {"enhancement"}))
        self.assertEqual(["kind (bug, documentation or enhancement)", "area: *"],
                         audit.missing_labels("pr", {"platform: macos"}))

    def test_test_only_pull_request_needs_no_kind(self):
        self.assertEqual([], audit.missing_labels(
            "pr", {"area: tests", "platform: windows"}))

    def test_pull_requests_never_require_a_priority(self):
        self.assertEqual([], audit.missing_labels("pr", {"bug", "area: ui"}))


class ItemParsingTests(unittest.TestCase):
    def test_labels_accept_names_missing_lists_and_plain_strings(self):
        self.assertEqual({"bug", "area: ui"}, audit.label_names(
            {"labels": [{"name": "bug"}, "area: ui", {"id": 1}, None]}))
        self.assertEqual(set(), audit.label_names({}))
        self.assertEqual(set(), audit.label_names({"labels": None}))

    def test_event_payload_recognizes_issues_and_pull_requests(self):
        found = audit.event_items({"issue": issue(7, "Broken", "bug")})
        self.assertEqual([("issue", 7, "Broken", {"bug"})],
                         [tuple(item) for item in found])
        found = audit.event_items(
            {"issue": issue(8, "Faster", "enhancement", pull_request=True)})
        self.assertEqual("pr", found[0].kind)
        self.assertEqual([], audit.event_items({"action": "opened"}))
        self.assertEqual([], audit.event_items({"issue": "not an object"}))

    def test_pull_request_target_payloads_are_read_as_pull_requests(self):
        payload = {"number": 21, "pull_request": {
            "number": 21, "title": "Faster path",
            "labels": [{"name": "area: tts"}]}}
        found = audit.event_items(payload)
        self.assertEqual([("pr", 21, "Faster path", {"area: tts"})],
                         [tuple(item) for item in found])
        self.assertEqual(["kind (bug, documentation or enhancement)"],
                         audit.missing_labels(found[0].kind, found[0].labels))

    def test_sweep_labels_pull_requests_from_the_issues_endpoint(self):
        self.assertEqual("pr", audit.item_from(
            issue(9, "Fix", "bug", pull_request=True)).kind)
        self.assertEqual("issue", audit.item_from(issue(10, "Ask")).kind)

    def test_closed_items_are_not_audited_on_label_events(self):
        for key in ("issue", "pull_request"):
            with self.subTest(key=key):
                payload = {key: dict(issue(12, "Done"), state="closed")}
                self.assertEqual([], audit.event_items(payload))


class SweepPaginationTests(unittest.TestCase):
    def test_token_sweep_keeps_reading_after_full_pages(self):
        pages = [[issue(1, "One"), issue(2, "Two", pull_request=True)],
                 [issue(3, "Three"), issue(4, "Four")],
                 [issue(5, "Five")]]
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}, clear=True), \
                mock.patch.object(audit, "PAGE_SIZE", 2), \
                mock.patch.object(audit, "_github_get", side_effect=pages) as get:
            self.assertEqual([row for page in pages for row in page], audit.open_items("owner/name"))
        self.assertEqual([
            mock.call(f"/repos/owner/name/issues?state=open&per_page=2&page={page}", "test-token")
            for page in (1, 2, 3)
        ], get.call_args_list)

    def test_token_sweep_distinguishes_exact_limit_from_truncation(self):
        full_page = [issue(1, "One"), issue(2, "Two")]
        with mock.patch.dict(os.environ, {"GH_TOKEN": "test-token"}, clear=True), \
                mock.patch.object(audit, "PAGE_SIZE", 2), \
                mock.patch.object(audit, "MAX_PAGES", 1):
            with mock.patch.object(audit, "_github_get", side_effect=[full_page, []]) as get:
                self.assertEqual(full_page, audit.open_items("owner/name"))
                self.assertEqual(2, get.call_count)
            with mock.patch.object(audit, "_github_get",
                                   side_effect=[full_page, [issue(3, "Three")]]):
                with self.assertRaisesRegex(SystemExit, "owner/name has more than 2 open items"):
                    audit.open_items("owner/name")

    def test_token_sweep_reports_api_errors(self):
        cases = (
            (urllib.error.HTTPError("", 404, "Not found", None, None), "HTTP 404"),
            (urllib.error.URLError("Unreachable"), "Could not reach GitHub"),
            (TimeoutError(), "TimeoutError"),
        )
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}, clear=True):
            for error, message in cases:
                with self.subTest(error=type(error).__name__), \
                        mock.patch.object(audit, "_github_get", side_effect=error):
                    with self.assertRaisesRegex(SystemExit, message):
                        audit.open_items("owner/name")

    def test_cli_sweep_reads_slurped_pages_without_a_token(self):
        first = issue(1, "One")
        second = issue(2, "Two", pull_request=True)
        response = mock.Mock(returncode=0, stdout=json.dumps([[first], [second]]))
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(audit.subprocess, "run", return_value=response) as run:
            self.assertEqual([first, second], audit.open_items("owner/name"))
        run.assert_called_once_with(
            ["gh", "api", "--paginate", "--slurp", "/repos/owner/name/issues?state=open&per_page=100"],
            capture_output=True, text=True, timeout=180)

    def test_cli_sweep_explains_a_missing_cli(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(audit.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(SystemExit, "Install gh or set GITHUB_TOKEN"):
                audit.open_items("owner/name")

    def test_cli_sweep_reports_a_failed_command(self):
        response = mock.Mock(returncode=2, stdout="[]", stderr="Request failed")
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(audit.subprocess, "run", return_value=response):
            with self.assertRaisesRegex(SystemExit, "gh api failed: Request failed"):
                audit.open_items("owner/name")

    def test_cli_sweep_reports_a_timeout(self):
        timeout = audit.subprocess.TimeoutExpired(["gh", "api"], timeout=180)
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(audit.subprocess, "run", side_effect=timeout):
            with self.assertRaisesRegex(SystemExit, "gh api timed out"):
                audit.open_items("owner/name")


class RenderingTests(unittest.TestCase):
    def test_clean_sweep_says_what_was_checked(self):
        self.assertEqual(
            "All 3 checked items have their required labels.\n",
            audit.render_markdown([], 3))

    def test_findings_table_keeps_pipes_and_names_the_item(self):
        item = audit.Item("issue", 4, "Quote | pipe", {"area: ui"})
        text = audit.render_markdown([(item, ["priority: *"])], 5)
        self.assertIn("1 of 5 checked items", text)
        self.assertIn("| #4 | issue | Quote \\| pipe | priority: * |", text)

    def test_findings_table_escapes_a_backslash_before_a_pipe(self):
        item = audit.Item("issue", 4, r"Prose \| next", {"area: ui"})
        text = audit.render_markdown([(item, ["priority: *"])], 1)
        self.assertIn(r"| #4 | issue | Prose \\\| next | priority: * |", text)

    def test_annotation_escapes_command_and_formatting_characters(self):
        self.assertEqual("a:: b 50%25%0Anext",
                         audit._annotation_text("a:: b 50%\nnext"))
        self.assertEqual("50%25, now", audit._annotation_text("50%, now"))
        self.assertEqual("a:b,c", audit._annotation_text("a:b,c"))
        self.assertEqual("short", audit._shorten("short", 10))
        self.assertEqual("abcde\u2026", audit._shorten("abcdefgh", 6))


class CommandLineTests(unittest.TestCase):
    def run_main(self, argv, payload=None):
        with tempfile.TemporaryDirectory() as tmp:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("GITHUB_TOKEN", "GH_TOKEN")}
            env.pop("GITHUB_STEP_SUMMARY", None)
            if payload is not None:
                event_path = Path(tmp, "event.json")
                event_path.write_text(json.dumps(payload), encoding="utf-8")
                env["GITHUB_EVENT_PATH"] = str(event_path)
            summary = Path(tmp, "summary.md")
            env["GITHUB_STEP_SUMMARY"] = str(summary)
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), \
                    contextlib.redirect_stdout(out):
                code = audit.main(argv)
            summary_text = summary.read_text(encoding="utf-8") if summary.exists() else ""
            return code, out.getvalue(), summary_text

    def test_clean_event_exits_zero_without_an_annotation(self):
        code, out, summary = self.run_main(
            ["--event"], {"issue": issue(1, "Fine", "area: ui", "priority: med")})
        self.assertEqual(0, code)
        self.assertNotIn("::warning", out)
        self.assertEqual("### Label audit\n\nThe checked item has all required labels.\n", summary)

    def test_mislabeled_event_warns_but_exits_zero(self):
        code, out, summary = self.run_main(
            ["--event"], {"issue": issue(12, "EPUB: chapters, notes")})
        self.assertEqual(0, code)
        self.assertIn("::warning title=Missing labels on #12::", out)
        self.assertIn("issue #12 'EPUB: chapters, notes'", out)
        self.assertIn("missing area: *, priority: *", out)
        out_lines = out.splitlines()
        self.assertEqual(2, len(out_lines))
        self.assertEqual("The checked item is missing a required label.", out_lines[1])
        self.assertIn("The checked item is missing a required label.", summary)
        self.assertIn("| #12 | issue | EPUB: chapters, notes | area: *, priority: * |",
                      summary)

    def test_mislabeled_pull_request_event_reports_kind_and_area(self):
        code, out, _ = self.run_main(
            ["--event"],
            {"issue": issue(13, "Faster path", "platform: linux",
                            pull_request=True)})
        self.assertEqual(0, code)
        self.assertIn("pr #13", out)

    def test_pull_request_event_checks_the_pull_request(self):
        code, out, _ = self.run_main(
            ["--event"],
            {"number": 14, "pull_request": {
                "number": 14, "title": "Faster path",
                "labels": [{"name": "platform: linux"}]}})
        self.assertEqual(0, code)
        self.assertIn("pr #14", out)
        self.assertIn("missing kind (bug, documentation or enhancement), area: *",
                      out)

    def test_event_needs_a_payload_path(self):
        env = {key: value for key, value in os.environ.items()
               if key != "GITHUB_EVENT_PATH"}
        with mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                audit.main(["--event"])
        self.assertEqual(2, raised.exception.code)

    def test_closed_item_event_reports_no_open_item(self):
        code, out, summary = self.run_main(
            ["--event"], {"issue": dict(issue(1, "Done"), state="closed")})
        self.assertEqual(0, code)
        self.assertEqual("No open issue or pull request in this event.\n", out)
        self.assertEqual("", summary)

    def test_empty_sweep_reports_no_items(self):
        with mock.patch.object(audit, "open_items", return_value=[]):
            code, out, summary = self.run_main(["--repo", "owner/name"])
        self.assertEqual(0, code)
        self.assertEqual("No issues or pull requests to check.\n", out)
        self.assertEqual("### Label audit\n\n" + out, summary)

    def test_mislabeled_sweep_still_exits_one(self):
        items = [issue(15, "Drift", "bug")]
        with mock.patch.object(audit, "open_items", return_value=items):
            code, out, _ = self.run_main(["--repo", "owner/name"])
        self.assertEqual(1, code)
        self.assertIn("::warning title=Missing labels on #15::", out)

    def test_sweep_uses_one_paginated_listing_for_issues_and_pull_requests(self):
        items = [issue(1, "Issue", "area: ui", "priority: low"),
                 issue(2, "Pull", "bug", "area: tts", pull_request=True)]
        out = io.StringIO()
        with mock.patch.object(audit, "open_items", return_value=items) as listing, \
                contextlib.redirect_stdout(out):
            with tempfile.TemporaryDirectory() as tmp:
                with mock.patch.dict(os.environ,
                                     {"GITHUB_STEP_SUMMARY": str(Path(tmp, "s.md"))}):
                    code = audit.main(["--repo", "owner/name"])
        listing.assert_called_once_with("owner/name")
        self.assertEqual(0, code)
        self.assertIn("All 2 checked items", out.getvalue())

    def test_sweep_requires_a_repository(self):
        env = {key: value for key, value in os.environ.items()
               if key != "GITHUB_REPOSITORY"}
        with mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                audit.main([])
        self.assertEqual(2, raised.exception.code)


if __name__ == "__main__":
    unittest.main()
