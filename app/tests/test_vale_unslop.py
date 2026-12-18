"""Unit tests for tools/vale/check.py, the agent-side unslop prose check.

The first classes need no Vale: they pin which files are checked (translated,
archived, generated and vendored docs are not), which lines count as changed
in a `git diff -U0`, and how a document is cut into the blocks that are linted
alone. The last class runs the pinned Vale binary on the synthetic canaries in
tools/vale/canary/ and skips when it is not installed (tools/vale/install.sh);
CI does not install it, since this check is not a CI gate.
"""

import importlib.util
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CANARY = REPO / "tools" / "vale" / "canary"
STYLE = REPO / "tools" / "vale" / "styles" / "Unslop"


def _load_tool():
    spec = importlib.util.spec_from_file_location("vale_unslop_check", REPO / "tools" / "vale" / "check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_tool()


def _find_vale():
    try:
        return tool.get_vale_binary()
    except tool.CheckError:
        return None


VALE = _find_vale()
GIT_ENV = {key: value for key, value in os.environ.items()
           if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=vale-test", "-c", "user.email=vale-test@example.invalid",
                    "-c", "commit.gpgsign=false", *args],
                   cwd=repo, env=GIT_ENV, check=True, capture_output=True, text=True)


def _make_repo(files):
    root = tempfile.mkdtemp(prefix="vale-unslop-test.")
    _git(root, "init", "-q", "-b", "main")
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


class CheckedPathTests(unittest.TestCase):
    def test_english_docs_are_checked(self):
        for path in ("README.md", "docs/guides/COLAB.md", "docs/wiki/Home.md", "tools/fuzz/README.md"):
            self.assertTrue(tool.is_checked_path(path), path)

    def test_translated_archived_vendored_and_non_markdown_are_not(self):
        for path in ("README_CN.md", "README_JA.md", "README_ES.md", "docs/wiki/Home-JA.md",
                     "docs/guides/COLAB_CN.md", "docs/x.zh-TW.md", "docs/y-ko.md", "docs/z_PT_BR.md",
                     "docs/history/BRIEF.md", "docs/audits/claude_md_rule_audit/FIXED.md",
                     "app/static/vendor/marked-12.0.2/LICENSE.md", "tools/vale/canary/hits.md",
                     "app/app.py", "notes.txt"):
            self.assertFalse(tool.is_checked_path(path), path)

    def test_names_that_only_look_like_language_codes_are_checked(self):
        for path in ("docs/release.md", "docs/cases.md", "docs/guides/CODES.md", "docs/history_notes.md"):
            self.assertTrue(tool.is_checked_path(path), path)

    def test_generated_files_are_not_checked(self):
        self.assertFalse(tool.is_checked_path("RESULTS_INDEX.md", frozenset({"RESULTS_INDEX.md"})))
        self.assertTrue(tool.is_checked_path("RESULTS_INDEX.md"))


DIFF = """diff --git a/docs/a.md b/docs/a.md
index 1111111..2222222 100644
--- a/docs/a.md
+++ b/docs/a.md
@@ -3,0 +4,2 @@ heading
+new line four
+++ a line whose text starts with two plus signs
@@ -10 +11 @@ more
-old ten
+new eleven
@@ -20,2 +21,0 @@ tail
-gone
-gone too
\\ No newline at end of file
diff --git a/docs/old.md b/docs/old.md
deleted file mode 100644
index 3333333..0000000
--- a/docs/old.md
+++ /dev/null
@@ -1,2 +0,0 @@
-was here
-and here
diff --git a/README_CN.md b/README_CN.md
index 4444444..5555555 100644
--- a/README_CN.md
+++ b/README_CN.md
@@ -1 +1 @@
-old
+new
diff --git a/docs/new file.md b/docs/new file.md
new file mode 100644
index 0000000..6666666
--- /dev/null
+++ b/docs/new file.md\t
@@ -0,0 +1,3 @@
+one
+two
+three
"""


class AddedLineTests(unittest.TestCase):
    def test_hunks_give_new_side_line_numbers(self):
        added = tool.parse_added_lines(DIFF)
        self.assertEqual(added["docs/a.md"], {4, 5, 11})
        self.assertEqual(added["docs/new file.md"], {1, 2, 3})
        self.assertEqual(added["README_CN.md"], {1})
        self.assertNotIn("docs/old.md", added)

    def test_selection_drops_unchecked_paths(self):
        selected = tool.select_changed_lines(tool.parse_added_lines(DIFF))
        self.assertEqual(sorted(selected), ["docs/a.md", "docs/new file.md"])

    def test_unreadable_hunk_header_is_an_error_not_an_empty_result(self):
        with self.assertRaises(tool.CheckError):
            tool.parse_added_lines("diff --git a/x.md b/x.md\n+++ b/x.md\n@@ garbage @@\n+x\n")


class GitChangedLineTests(unittest.TestCase):
    def test_only_added_lines_of_checked_files_since_the_merge_base(self):
        root = _make_repo({"docs/guide.md": "Old line — kept.\n\nSecond paragraph.\n",
                           "docs/history/old.md": "History.\n", "README_JA.md": "JA.\n",
                           "RESULTS_INDEX.md": "Index.\n", ".gitattributes": "RESULTS_INDEX.md merge=ours\n"})
        _git(root, "checkout", "-q", "-b", "lane")
        Path(root, "docs/guide.md").write_text("Old line — kept.\n\nSecond paragraph.\nAdded line.\n",
                                               encoding="utf-8")
        Path(root, "docs/history/old.md").write_text("History.\nMore history.\n", encoding="utf-8")
        Path(root, "README_JA.md").write_text("JA.\nMore.\n", encoding="utf-8")
        Path(root, "RESULTS_INDEX.md").write_text("Index.\nRow.\n", encoding="utf-8")
        _git(root, "commit", "-q", "-am", "lane edit")
        Path(root, "docs/guide.md").write_text(
            "Old line — kept.\n\nSecond paragraph.\nAdded line.\nUncommitted line.\n", encoding="utf-8")
        self.assertEqual(tool.get_changed_lines(root, "main"), {"docs/guide.md": {4, 5}})

    def test_main_moving_ahead_does_not_count_its_lines(self):
        root = _make_repo({"docs/guide.md": "Base.\n"})
        _git(root, "checkout", "-q", "-b", "lane")
        Path(root, "docs/lane.md").write_text("Lane text.\n", encoding="utf-8")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "lane")
        _git(root, "checkout", "-q", "main")
        Path(root, "docs/guide.md").write_text("Base.\nMain moved on.\n", encoding="utf-8")
        _git(root, "commit", "-q", "-am", "main")
        _git(root, "checkout", "-q", "lane")
        self.assertEqual(tool.get_changed_lines(root, "main"), {"docs/lane.md": {1}})

    def test_bad_base_ref_is_exit_2(self):
        root = _make_repo({"docs/guide.md": "Base.\n"})
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            self.assertEqual(tool.main(["--changed", "no-such-ref", "--repo", root]), 2)
        self.assertIn("git merge-base", err.getvalue())


class BlockTests(unittest.TestCase):
    def test_blocks_keep_fences_comments_and_front_matter_whole(self):
        lines = ["---", "title: x", "", "---", "Para one", "still one", "", "```", "code", "", "more code",
                 "```", "", "<!-- note", "", "end -->", "", "| a | b |", "|---|---|"]
        self.assertEqual(tool.split_blocks(lines), [(1, 4), (5, 6), (8, 12), (14, 16), (18, 19)])

    def test_tilde_fence_is_not_closed_by_backticks(self):
        lines = ["~~~", "```", "", "x", "~~~", "", "After"]
        self.assertEqual(tool.split_blocks(lines), [(1, 5), (7, 7)])

    def test_groups_take_the_whole_block_and_its_list_item(self):
        lines = ["Intro.", "", "1. Item", "", "    Continued item text.", "", "Other para", "line two"]
        self.assertEqual(tool.select_groups(lines, {5}), [(3, 5)])
        self.assertEqual(tool.select_groups(lines, {8}), [(7, 8)])
        self.assertEqual(tool.select_groups(lines, {1, 5}), [(1, 1), (3, 5)])
        self.assertEqual(tool.select_groups(lines, {2}), [])

    def test_group_text_keeps_line_numbers(self):
        lines = ["a", "", "b", "c"]
        text = tool.build_group_text(lines, (3, 4))
        self.assertEqual(text.splitlines()[2:4], ["b", "c"])
        self.assertEqual(text.splitlines()[:2], ["", ""])

    def test_format_names_the_unslop_rule(self):
        self.assertEqual(tool.format_alert("a.md", 3, 7, "Unslop.Dashes", "unslop 13: dash used."),
                         "a.md:3:7: Unslop.Dashes (unslop 13): dash used.")


def _rules():
    return sorted(path.stem for path in STYLE.glob("*.yml"))


@unittest.skipUnless(VALE, "pinned Vale is not installed (tools/vale/install.sh)")
class ValeCanaryTests(unittest.TestCase):
    def _lint(self, text, changed=None):
        return tool.lint_documents(VALE, {"t.md": (text, changed)})

    def test_every_rule_cites_an_unslop_number(self):
        for rule in _rules():
            text = (STYLE / f"{rule}.yml").read_text(encoding="utf-8")
            self.assertRegex(text, r"(?m)^# unslop \d+:", rule)
            self.assertRegex(text, r'(?m)^message: "unslop \d+:', rule)

    def test_hit_canary_gives_exactly_one_alert_per_rule(self):
        alerts = self._lint((CANARY / "hits.md").read_text(encoding="utf-8"))
        checks = sorted(alert[3] for alert in alerts)
        self.assertEqual(checks, [f"Unslop.{rule}" for rule in _rules()])

    def test_clean_canary_gives_no_alert(self):
        self.assertEqual(self._lint((CANARY / "clean.md").read_text(encoding="utf-8")), [])

    def test_numeric_ranges_and_minus_signs_are_not_dashes(self):
        for text in ("Runs take 30–60 s.\n", "Pages 3 – 5.\n", "Use 1—2 ms.\n", "It is 5 - 3.\n"):
            self.assertEqual(self._lint(text), [], text)
        self.assertEqual(len(self._lint("Pages A–J were read.\n")), 1)

    def test_changed_run_ignores_old_violation_on_untouched_line(self):
        text = "Old line — old dash.\n\nNew clean line.\n\nNew line — new dash.\n"
        self.assertEqual([alert[1] for alert in self._lint(text, {3, 5})], [5])
        self.assertEqual(self._lint(text, {3}), [])

    def test_changed_run_ignores_old_violation_in_the_same_paragraph(self):
        text = "Old line — old dash.\nNew clean line.\nNew line — new dash.\n"
        self.assertEqual([alert[1] for alert in self._lint(text, {2, 3})], [3])
        self.assertEqual(self._lint(text, {2}), [])

    def test_alert_stays_on_its_line_when_a_block_opens_with_a_code_span(self):
        # Vale 3.32 cannot find a block that opens with a code span in the
        # source, so it anchors a punctuation match at the first place the
        # block's first word appears in the file. Linted whole, this file puts
        # line 4's dash on line 1's numeric range.
        text = "0.95–1.05x.\n\n`check/x_0.wav`\nA–J\n128\n"
        self.assertEqual([alert[1] for alert in self._lint(text)], [4])
        with tempfile.TemporaryDirectory() as scratch:
            whole = Path(scratch) / "whole.md"
            whole.write_text(text, encoding="utf-8")
            self.assertEqual([alert[1] for alert in tool.run_vale(VALE, [str(whole)], scratch)], [1])

    def test_changed_mode_end_to_end(self):
        root = _make_repo({"docs/guide.md": "Old — dash.\n", "README_CN.md": "Old.\n"})
        _git(root, "checkout", "-q", "-b", "lane")
        Path(root, "docs/guide.md").write_text("Old — dash.\n\nAdditionally, a new line.\n", encoding="utf-8")
        Path(root, "README_CN.md").write_text("Old.\n\nNew — dash.\n", encoding="utf-8")
        _git(root, "commit", "-q", "-am", "lane")
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(["--changed", "main", "--repo", root]), 1)
        self.assertEqual(out.getvalue().splitlines(),
                         ["docs/guide.md:3:1: Unslop.AIWords (unslop 7): AI word 'Additionally'."])

    def test_text_mode_exit_codes(self):
        with tempfile.TemporaryDirectory() as scratch:
            body = Path(scratch) / "body.md"
            body.write_text("A plain body.\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(["--text", str(body)]), 0)
            body.write_text("A body — with a dash.\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(["--text", str(body)]), 1)


if __name__ == "__main__":
    unittest.main()
