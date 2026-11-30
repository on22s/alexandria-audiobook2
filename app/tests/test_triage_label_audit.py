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
        self.assertEqual([], audit.missing_labels(
            "pr", {"bug", "area: tts"}))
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


class RenderingTests(unittest.TestCase):
    def test_clean_sweep_says_what_was_checked(self):
        self.assertEqual(
            "All 3 open issues and pull requests carry their required labels.\n",
            audit.render_markdown([], 3))

    def test_findings_table_keeps_pipes_and_names_the_item(self):
        item = audit.Item("issue", 4, "Quote | pipe", {"area: ui"})
        text = audit.render_markdown([(item, ["priority: *"])], 5)
        self.assertIn("1 of 5 open items", text)
        self.assertIn("| #4 | issue | Quote \\| pipe | priority: * |", text)

    def test_annotation_escapes_command_and_formatting_characters(self):
        self.assertEqual("a:: b 50%25%0Anext",
                         audit._annotation_text("a:: b 50%\nnext"))
        self.assertEqual("50%25%2C now",
                         audit._annotation_text("50%, now", prop=True))
        self.assertEqual("a%3Ab%2Cc",
                         audit._annotation_text("a:b,c", prop=True))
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
            return code, out.getvalue(), summary.read_text(encoding="utf-8")

    def test_clean_event_exits_zero_without_an_annotation(self):
        code, out, summary = self.run_main(
            ["--event"], {"issue": issue(1, "Fine", "area: ui", "priority: med")})
        self.assertEqual(0, code)
        self.assertNotIn("::warning", out)
        self.assertIn("All 1 open issues and pull requests", summary)

    def test_mislabeled_event_exits_one_and_annotates(self):
        code, out, summary = self.run_main(
            ["--event"], {"issue": issue(12, "Needs labels")})
        self.assertEqual(1, code)
        self.assertIn("::warning title=Missing labels on #12::", out)
        self.assertIn("missing area: *, priority: *", out)
        self.assertIn("| #12 | issue | Needs labels | area: *, priority: * |",
                      summary)

    def test_mislabeled_pull_request_event_reports_kind_and_area(self):
        code, out, _ = self.run_main(
            ["--event"],
            {"issue": issue(13, "Faster path", "platform: linux",
                            pull_request=True)})
        self.assertEqual(1, code)
        self.assertIn("pr #13", out)

    def test_pull_request_target_event_checks_the_pull_request(self):
        code, out, _ = self.run_main(
            ["--event"],
            {"number": 14, "pull_request": {
                "number": 14, "title": "Faster path",
                "labels": [{"name": "platform: linux"}]}})
        self.assertEqual(1, code)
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
        self.assertIn("All 2 open issues", out.getvalue())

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
