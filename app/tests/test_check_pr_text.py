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
import time
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from tests import hypothesis_profile  # noqa: F401 - use the shared CI profile
from tests.test_support import get_isolated_git_environment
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
        self.assertEqual(problems, check.get_problems(template.replace("\n", "\r\n")))  # GitHub's website sends these line ends.
        self.assertEqual([*check.SECTIONS, "Name the issue"],
                         [match[1] or match[2] for text in problems for match in [re.search(r'section "([^"]+)" is empty|^(Name the issue)', text)]])

    def test_no_text_at_all_misses_everything_but_the_review(self):
        for body in (None, "", "Fix bug"):
            self.assertEqual(len(check.SECTIONS) + 1, len(check.get_problems(body)))

    def test_a_missing_or_empty_section_is_named(self):
        checked = "- New test that fails without this change: test_dash\n- Not tested: Windows"
        for title, text in (("What changes for the user", "A long book no longer stops at a dash."), ("Limits", "None known."),
                            ("How I checked it", checked)):
            self.assert_one_problem(GOOD.replace(f"## {title}\n", ""), f'"## {title}"')
            for empty in ("", "<!-- None known. -->", "<!-- never closed", "- Not tested:", "..."):
                if empty == "<!-- never closed":  # It hides the rest of the page on GitHub too.
                    self.assertGreater(len(check.get_problems(GOOD.replace(text, empty))), 1)
                    continue
                with self.subTest(title=title, empty=empty):
                    self.assert_one_problem(GOOD.replace(text, empty), f'"{title}" is empty')

    def test_code_is_neither_a_heading_nor_a_comment(self):
        for code in ("```\n# run the new test\npython -m unittest\n```", "~~~sh\n# run it\n~~~", "````\n```\n# run it\n```\n````",
                     "It keeps a `<!--` mark.", "```html\n<!-- page 3\n```"):
            for text in ("A long book no longer stops at a dash.", "None known.", "- Not tested: Windows"):
                with self.subTest(code=code, text=text):
                    self.assertEqual([], check.get_problems(GOOD.replace(text, code)))
        self.assertEqual(4, len(check.get_problems("```\n" + GOOD.split("\n", 2)[2] + "```\n")))

    def test_marks_around_the_right_words_do_no_harm(self):
        for old, new in (("## Limits", "## **Limits**"), ("## Limits", "## \u26a0\ufe0f Limits"), ("## Limits", "## 2. Limits:"),
                         ("Closes #12", "**Closes** #12"), ("Closes #12", "**No issue:** a typo"), ("Closes #12", "- No issue: a typo"),
                         ("Closes #12", "No issue\uff1a\u9519\u5b57"), ("Review:", "**Review**:"), ("9/10)", "`9/10`)"),
                         ("Closes #12", "No issue: `main` was red"), ("Closes #12", 'No issue: "Setup" was spelled wrong'), ("Closes #12", "_No issue: a typo_"),
                         ("Closes #12", "__No issue:__ a typo"), ("Review:", "_Review:_"), ("Review:", "__Review:__"), ("Review:", "- Review:")):
            with self.subTest(new=new):
                self.assertEqual([], check.get_problems(GOOD.replace(old, new)))

    def test_a_sentence_that_starts_like_a_signature_counts(self):
        person = re.sub(r"Review: .*\n", "", GOOD).split("\n", 2)[2]
        for old, new in (("- New test that fails without this change: test_dash\n- Not tested: Windows", "Review: I read every line."),
                         ("A long book no longer stops at a dash.", "Review: a stopped run starts where it stopped."),
                         ("None known.", "Generated with [another tool](https://example.invalid) it still fails."),
                         ("A long book no longer stops at a dash.", "This PR is from Example 1, an AI model. A long book no longer stops at a dash.\n\nReview: 9/10")):
            with self.subTest(new=new):
                self.assertEqual([], check.get_problems(person.replace(old, new)))
        checked = GOOD.replace("- New test that fails without this change: test_dash\n- Not tested: Windows\n", "")
        for line in ("", "___\n", "Generated with [Claude Code](https://claude.com/claude-code)\n"):
            with self.subTest(line=line):
                self.assert_one_problem(checked + line, '"How I checked it" is empty')

    def test_a_strange_description_is_read_quickly(self):
        for text in ("# x" + " " * 65_000 + "x", "\n" * 65_000, "-\n" * 32_000, "`" * 65_000, "`a" * 32_000, "```\n" * 16_000, "<!--" * 16_000):
            with self.subTest(text=text[:5]):
                start = time.process_time()
                check.get_problems(text)
                self.assertLess(time.process_time() - start, 5)

    def test_an_issue_or_a_reason_for_none(self):
        for line in ("Fixes #3", "closes: #3", "Related: #3", "Resolves someone/project#3", "No issue: a typo",
                     "I fixed a typo. No issue: I saw it while I was reading.", "No issue: <https://example.invalid/forum>",
                     "Closes https://github.com/someone/project/issues/3"):
            self.assertEqual([], check.get_problems(GOOD.replace("Closes #12", line)), line)
        for line in ("", "Closes #", "See #12", "No issue:", "<!-- Closes #12 -->", "`encloses` #12", "No issue: <the reason>", "No issue: -", "__No issue:__",
                     "If there is none, write: No issue: <the reason>"):
            with self.subTest(line=line):
                self.assert_one_problem(GOOD.replace("Closes #12", line), "Name the issue")

    @given(keyword=st.sampled_from("close closes closed fix fixes fixed resolve resolves resolved".split()),
           number=st.integers(1, 999999), ticks=st.integers(1, 6))
    @example(keyword="Closes", number=4609, ticks=1)
    @example(keyword="Fixes", number=1, ticks=1)
    def test_closing_references_need_plain_text_and_a_keyword_per_issue(self, keyword, number, ticks):
        phrase = f"{keyword} #{number}"
        delimiter = "`" * ticks
        self.assert_one_problem(GOOD + f"See {delimiter}{phrase}{delimiter}.", "backticks")
        self.assert_one_problem(GOOD + f"{phrase}, #2", "Repeat")
        self.assert_one_problem(GOOD + f"{phrase} and #2", "Repeat")
        self.assertEqual([], check.get_problems(GOOD.replace("Closes #12", f"{phrase}, closes #2.")))
        self.assertEqual([], check.get_problems(GOOD.replace("Closes #12", f"{phrase} and closes #2.")))

    def test_inline_closing_references_block_even_among_valid_links(self):
        for line in ("`Closes #4609`", "``Run `FIXED: #1` here``", "`see resolved\t#23.`",
                     "`before` and `closes #1`", "`Closes\n#1`", "```Closes #1```"):
            with self.subTest(line=line):
                self.assert_one_problem(GOOD + line, "backticks")
        self.assert_one_problem(GOOD.replace("Closes #12", "`Closes #4609`"), "backticks")

    def test_a_later_issue_cannot_omit_its_closing_keyword(self):
        for line in ("Closes #1, #2", "Fixes #1, #2, #3", "RESOLVED: #1,#2.",
                     "Closed #1, fixes #2 ,\t#3", "Resolve #1,\r\n  #2", "**Fixes** #1, #2",
                     "Resolved #1, and #2", "Fixes #1 and #2", "Closes #1 and #2",
                     "Closed #1, fixes #2 AND #3", "Resolves #1\tand\tsomeone/project#2",
                     "Fix #1\r\n  and #2", "Resolve #1 and\n  https://github.com/a/b/issues/2"):
            with self.subTest(line=line):
                self.assert_one_problem(GOOD.replace("Closes #12", line), "Repeat")

    def test_nonclosing_lists_and_fenced_examples_do_not_trigger_the_guard(self):
        for line in ("Closes #1, closes #2.", "Closes #1.", "Part of #1, #2", "Related: #1, #2",
                     "Fixes #1 and fixes #2", "Closes #1; #2", "Closes #1 #2",
                     "Part of #1 and #2", "Related: #1 and #2", "Fixes #1 and see #2",
                     "Closes #1\n\nand #2", "Fixes #1 and#2", "Fixes #1and #2",
                     "Closes #1. See #2, #3.", "`encloses #1`. Fix #2.", "`a` Closes #1 `b`",
                     "Closes #1\n<!-- `Fixed #2` and resolves #3, #4 -->"):
            with self.subTest(line=line):
                self.assertEqual([], check.get_problems(GOOD.replace("Closes #12", line)))
        for fence in ("```", "~~~", "````"):
            block = f"{fence}md\n`Closes #1`\nFixes #2, #3\n{fence}\n"
            self.assertEqual([], check.get_problems(GOOD + block))
            self.assertEqual([], check.get_problems(GOOD + "Unmatched `\n" + block))
            self.assert_one_problem(GOOD + block + "`Resolves #4`", "backticks")

    def test_fenced_examples_inside_markdown_containers(self):
        for opening, continuation, fence in (("> ", "> ", "```"),
                                              ("> > ", "> > ", "~~~"),
                                              ("> 1. - > ", ">      > ", "```"),
                                              ("1. ", "   ", "~~~"),
                                              ("- ", "  ", "```"),
                                              ("- > ", "  > ", "~~~"),
                                              ("-\t", "\t", "```"),
                                              ("- Example\n\n    ", "    ", "~~~"),
                                              ("10. Example\n\n    ", "    ", "```")):
            block = (f"{opening}{fence}md\n{continuation}`Closes #1`\n"
                     f"{continuation}Fixes #2, #3\n{continuation}{fence}\n")
            with self.subTest(opening=opening, fence=fence):
                self.assertEqual([], check.get_problems(GOOD + "\n" + block))
                self.assert_one_problem(GOOD + "\n" + block + "\n`Resolves #4`", "backticks")
                self.assert_one_problem(GOOD + "\n" + block + "\nResolve #4, #5", "Repeat")
        self.assert_one_problem(GOOD + "\n> ~~~\n> example\n\n`Fixes #8`", "backticks")
        self.assert_one_problem(GOOD + "\n> - ~~~\n>   example\n> Fixes #1 and #2", "Repeat")

    def test_fences_end_at_a_matching_close_or_the_end_of_the_document(self):
        for fence in ("```", "~~~~"):
            example = f"{fence}md\nFixes #1 and #2\n`Closes #3`"
            with self.subTest(fence=fence):
                self.assertEqual("code", check.get_plain_text(example))
                self.assertEqual([], check.get_problems(GOOD + example))
                for close in (fence + fence[0], "   " + fence, fence + " \t"):
                    block = f"{example}\n{close}\n"
                    self.assertEqual("code\n", check.get_plain_text(block))
                    self.assert_one_problem(GOOD + block + "`Closes #4`", "backticks")
                for inside in ("    " + fence, fence[:-1], fence + " text"):
                    self.assertEqual("code", check.get_plain_text(f"{example}\n{inside}\nFixes #5"))

    def test_inlines_respect_escapes_and_block_boundaries(self):
        self.assert_one_problem(GOOD + "\n### Example `Closes #1` here", "backticks")
        self.assertEqual([], check.get_problems(GOOD + "\\`Closes #1`"))
        self.assert_one_problem(GOOD + "\\\\" + "`Closes #1`", "backticks")
        self.assert_one_problem(GOOD + "\\``Closes #1`", "backticks")
        self.assertEqual([], check.get_problems(GOOD + "\nUnmatched `\n### Closes #1 `\n"))
        self.assertEqual([], check.get_problems(GOOD + "\n### Unmatched `\nCloses #1 `\n"))
        self.assert_one_problem(GOOD + "\n### Unmatched `\n`Closes #1`\n", "backticks")

    def test_only_text_from_an_ai_model_needs_a_review_line(self):
        review = re.search(r"Review: .*\n", GOOD)[0]
        for changed in ("", "Review: later.\n", "Reviewed by Example 2.\n"):
            self.assert_one_problem(GOOD.replace(review, changed), "AI model")
        self.assert_one_problem(GOOD.replace(review, "Preview: 9/10 pages.\n"), "AI model")
        first = GOOD.split("\n")[0]
        for changed in (first.replace("pull request", "PR"), f"*{first}*", f"_{first}_", f"> {first}"):
            with self.subTest(first=changed):
                self.assert_one_problem(GOOD.replace(review, "").replace(first, changed), "AI model")
        person = GOOD.replace(review, "").split("\n", 2)[2]
        self.assertEqual([], check.get_problems(person + "\nThe app asks an AI model who speaks.\n"))
        self.assert_one_problem(person + "\nGenerated with [Claude Code](https://claude.com/claude-code)\n", "AI model")

    def test_long_texts_and_large_changes_only_warn(self):
        long = GOOD.replace("None known.", "word " * check.MAX_WORDS)
        self.assertEqual([], check.get_problems(long))
        self.assertRegex(check.get_warnings(long)[0], r"has \d+ words")
        for line in ("- Closes #{}: a title of several words\n", "- Related: #{}: a title of several words\n"):
            self.assertEqual([], check.get_warnings(GOOD.replace("Closes #12", "".join(map(line.format, range(99))))))
        self.assertIn("words", check.get_warnings(GOOD.replace("Closes #12", "- one two three four\n" * 99))[0])
        self.assertIn("401 lines", check.get_warnings(GOOD, 401)[0])
        self.assertIn("closes an issue even if", check.get_warnings(GOOD + "This doesn't fix #13.")[0])

    def run_main(self, *args, **env):
        output = io.StringIO()
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "", **env}), contextlib.redirect_stdout(output):
            return check.main([*args]), output.getvalue()

    def test_the_text_can_be_in_any_language(self):
        body = GOOD
        for old, new in (("A long book no longer stops at a dash.", "长书不再在破折号处停止。"), ("Closes #12", "- Closes #12: 标题"),
                         ("None known.", "まだ見つかっていません。"), ("test_dash", "нет")):
            body = body.replace(old, new)
        self.assertEqual([], check.get_problems(body))

    def test_the_exit_code_blocks_only_on_a_missing_part(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "text.md")
            path.write_text(GOOD.split("\n", 2)[2], encoding="utf-8-sig")  # Windows programs put a mark in front.
            with mock.patch.object(check, "get_app_lines", return_value=9999) as count:
                self.assertEqual(0, self.run_main("--body", str(path))[0])
                result, output = self.run_main("--body", str(path), "--base", "main")
                self.assertEqual((0, True), (result, "9999 lines" in output))
                count.side_effect = subprocess.CalledProcessError(128, "git")
                self.assertEqual(0, self.run_main("--body", str(path), "--base", "main")[0])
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
        environment = get_isolated_git_environment()
        with tempfile.TemporaryDirectory() as folder:
            def git(*args):
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=", *args],
                               cwd=folder, check=True, capture_output=True, env=environment)
            git("init", "-q")
            git("commit", "-q", "--allow-empty", "-m", "start")
            for name in ("app/a.py", "app/static/b.js", "app/tests/test_a.py", "app/static/c.json", "docs/d.md", "app/static/vendor/f.js"):
                Path(folder, name).parent.mkdir(parents=True, exist_ok=True)
                Path(folder, name).write_text("one\ntwo\n", encoding="utf-8")
            Path(folder, "app/e.png").write_bytes(b"\0\1\2")
            git("add", ".")
            git("commit", "-q", "-m", "change")
            Path(folder, "app/a.py").write_text("one\n", encoding="utf-8")
            git("commit", "-q", "-a", "-m", "remove a line")
            run = subprocess.run
            with mock.patch.object(check.subprocess, "run", lambda *args, **options: run(*args, cwd=folder, env=environment, **options)):
                self.assertEqual(4, check.get_app_lines("HEAD~2", "HEAD~1"))
                self.assertEqual(1, check.get_app_lines("HEAD~1"))

    def test_the_guidelines_name_the_same_limits(self):
        guidelines = (ROOT / ".github/CONTRIBUTING.md").read_text(encoding="utf-8")
        self.assertIn(f"Aim for {check.MAX_WORDS} words or fewer", guidelines)
        self.assertIn(f"fewer than {check.MAX_APP_LINES} changed lines of app code", guidelines)
        for phrase in ("Part of #<number>", "backticks", "Closes #1, #2", "Fixes #1 and #2"):
            self.assertIn(phrase, guidelines)

    def test_the_workflow_reports_on_every_pull_request(self):
        # A required check that never reports, or that never reads the new text, blocks a pull request forever.
        text = (ROOT / ".github/workflows/pr-text.yml").read_text(encoding="utf-8")
        types = re.search(r"(?m)^  pull_request:\n    types: \[(.*)\]\n(?!    )", text)
        self.assertEqual({"opened", "reopened", "edited", "synchronize"}, set(types[1].split(", ")))
        for part in ("\npermissions:\n  contents: read\n\n", "\n    name: pr-text\n", " fetch-depth: 2\n",
                     "\n  group: pr-text-${{ github.event.number || github.run_id }}\n",
                     " run: python tools/check_pr_text.py --event --base HEAD^1\n"):
            self.assertIn(part, text)
        # A skipped job, or one that may fail, looks green to GitHub.
        self.assertEqual(["if: github.event_name == 'pull_request'"], re.findall(r"\bif: .*", text))
        self.assertNotIn("continue-on-error", text)
        self.assertEqual(1, text.count("permissions:"))


if __name__ == "__main__":
    unittest.main()
