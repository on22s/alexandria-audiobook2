"""The check of a pull request description names exactly what is missing, and accepts the finished template."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from tools import check_pr_text as check

GOOD = """This pull request is from Example 1, an AI model, posting on behalf of @someone.

## What changes for the user

A long book no longer stops at a dash.

Closes #12

## Limits

None known.

## How I checked it

- New test that fails without this change: test_dash
- Not tested: Windows

Review: 2 rounds (7/10, 9/10). Fixer: Example 1. Scorer: Example 2.
"""


class PullRequestTextTests(unittest.TestCase):
    def assert_one_problem(self, body, words):
        problems = check.get_problems(body)
        self.assertEqual(1, len(problems), problems)
        self.assertIn(words, problems[0])

    def test_a_finished_description_passes(self):
        for body in (GOOD, GOOD.replace("\n", "\r\n"), GOOD.replace("## ", "### "), GOOD.replace("## L", "## l"),
                     GOOD.replace("None known.", "### In the editor\n\nNone known.")):
            self.assertEqual([], check.get_problems(body))
            self.assertEqual([], check.get_warnings(body, check.MAX_APP_LINES))

    def test_the_template_has_every_section_and_does_not_pass_unfilled(self):
        template = (ROOT / ".github/pull_request_template.md").read_text(encoding="utf-8")
        for title in check.SECTIONS:
            self.assertIn(f"\n## {title}\n", "\n" + template)
        problems = check.get_problems(template)
        self.assertEqual([*check.SECTIONS, "Name the issue"],
                         [match[1] or match[2] for text in problems for match in [re.search(r'section "([^"]+)" is empty|^(Name the issue)', text)]])

    def test_no_text_at_all_misses_everything_but_the_review(self):
        for body in (None, "", "Fix bug"):
            self.assertEqual(len(check.SECTIONS) + 1, len(check.get_problems(body)))

    def test_a_missing_or_empty_section_is_named(self):
        for title, text in (("What changes for the user", "A long book no longer stops at a dash."), ("Limits", "None known.")):
            self.assert_one_problem(GOOD.replace(f"## {title}\n", ""), f'"## {title}"')
            for empty in ("", "<!-- None known. -->", "<!-- never closed", "- Not tested:", "..."):
                if empty == "<!-- never closed":  # It hides the rest of the page on GitHub too.
                    self.assertGreater(len(check.get_problems(GOOD.replace(text, empty))), 1)
                    continue
                with self.subTest(title=title, empty=empty):
                    self.assert_one_problem(GOOD.replace(text, empty), f'"{title}" is empty')

    def test_an_issue_or_a_reason_for_none(self):
        for line in ("Fixes #3", "closes: #3", "Related: #3", "Resolves someone/project#3", "No issue: a typo",
                     "Closes https://github.com/someone/project/issues/3"):
            self.assertEqual([], check.get_problems(GOOD.replace("Closes #12", line)), line)
        for line in ("", "Closes #", "See #12", "No issue:", "<!-- Closes #12 -->", "`encloses` #12"):
            with self.subTest(line=line):
                self.assert_one_problem(GOOD.replace("Closes #12", line), "Name the issue")

    def test_only_text_from_an_ai_model_needs_a_review_line(self):
        review = re.search(r"Review: .*\n", GOOD)[0]
        for changed in ("", "Review: later.\n", "Reviewed by Example 2.\n"):
            self.assert_one_problem(GOOD.replace(review, changed), "AI model")
        person = GOOD.replace(review, "").split("\n", 2)[2]
        self.assertEqual([], check.get_problems(person + "\nThe app asks an AI model who speaks.\n"))
        self.assert_one_problem(person + "\nGenerated with [Claude Code](https://claude.com/claude-code)\n", "AI model")

    def test_long_texts_and_large_changes_only_warn(self):
        long = GOOD.replace("None known.", "word " * check.MAX_WORDS)
        self.assertEqual([], check.get_problems(long))
        self.assertRegex(check.get_warnings(long)[0], r"has \d+ words")
        self.assertIn("401 lines", check.get_warnings(GOOD, 401)[0])
        self.assertIn("closes an issue even if", check.get_warnings(GOOD + "This doesn't fix #13.")[0])

    def run_main(self, *args, **env):
        output = io.StringIO()
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "", **env}), contextlib.redirect_stdout(output):
            return check.main([*args]), output.getvalue()

    def test_the_exit_code_blocks_only_on_a_missing_part(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "text.md")
            for body, code in ((GOOD, 0), (GOOD.replace("None known.", "word " * 400), 0), (GOOD.replace("## Limits", ""), 1)):
                path.write_text(body, encoding="utf-8")
                self.assertEqual(code, self.run_main("--body", str(path))[0])
            for body, code in ((GOOD, 0), (None, 1)):
                path.write_text(json.dumps({"pull_request": {"body": body}}), encoding="utf-8")
                result, output = self.run_main("--event", GITHUB_EVENT_PATH=str(path), GITHUB_ACTIONS="true")
                self.assertEqual((code, bool(code)), (result, "::error::" in output))

    def test_a_message_never_repeats_the_description(self):
        # A line of the description could otherwise be a command for GitHub Actions.
        body = "::error::planted\n## Limits\n::add-mask::planted\nThis does not close #987654.\n"
        self.assertNotRegex("".join(check.get_problems(body) + check.get_warnings(body)), "planted|987654")

    def test_only_app_code_is_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            def git(*args):
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=", *args],
                               cwd=folder, check=True, capture_output=True)
            git("init", "-q")
            git("commit", "-q", "--allow-empty", "-m", "start")
            for name in ("app/a.py", "app/static/b.js", "app/tests/test_a.py", "app/static/c.json", "docs/d.md"):
                Path(folder, name).parent.mkdir(parents=True, exist_ok=True)
                Path(folder, name).write_text("one\ntwo\n", encoding="utf-8")
            Path(folder, "app/e.png").write_bytes(b"\0\1\2")
            git("add", ".")
            git("commit", "-q", "-m", "change")
            run = subprocess.run
            with mock.patch.object(check.subprocess, "run", lambda *args, **options: run(*args, cwd=folder, **options)):
                self.assertEqual(4, check.get_app_lines("HEAD^"))


if __name__ == "__main__":
    unittest.main()
