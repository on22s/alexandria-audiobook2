"""Unit tests for tools/vale/check.py, the agent-side prose check.

Tests pin which files are checked (translated, archived, generated and vendored
docs are not), which lines count as changed in a `git diff -U0`, how a document
is cut into blocks and parsed via the pinned markdown-it-py wheels, the line
offset added to Vale's numbers, the independent scanner, the merge of the two,
the block-quote mask, and the sha256 pins on Vale and the wheels. Vale itself
is replaced by a stub where a test needs one.

Classes that parse Markdown skip when the pinned markdown-it-py wheels are not
installed, and the last class runs the pinned Vale binary on synthetic text and
skips when it is not installed (tools/vale/install.sh). Linux CI runs
tools/vale/install.sh before the unit suite so none of these tests skip there.
"""

import hashlib
import importlib.util
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from hypothesis import example, given, strategies as st

from tests.hypothesis_profile import ACTIVE_SETTINGS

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


def _find_markdown_it():
    try:
        return tool.get_markdown_wheels()
    except tool.CheckError:
        return None


MARKDOWN_IT = _find_markdown_it()
VALE = _find_vale() if MARKDOWN_IT else None
X86_64_VALE = bool(VALE) and platform.machine().lower() == "x86_64"
INSTALL_SCRIPT_RUNS = os.name != "nt" and all(shutil.which(name) for name in ("bash", "tar", "sha256sum"))
GIT_ENV = {key: value for key, value in os.environ.items()
           if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=vale-test", "-c", "user.email=vale-test@example.invalid",
                    "-c", "commit.gpgsign=false", *args],
                   cwd=repo, env=GIT_ENV, check=True, capture_output=True, text=True)


def _make_repo(test, files):
    root = tempfile.mkdtemp(prefix="vale-unslop-test.")
    test.addCleanup(shutil.rmtree, root, ignore_errors=True)
    _git(root, "init", "-q", "-b", "main")
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _deep_block(depth, dash_line="Beta - terse, sparsely attributed"):
    """Synthetic text: filler paragraphs, then a block at line depth + 1 that opens with a code span."""
    filler = []
    for index in range(depth // 2):
        filler += [f"Filler paragraph {index} is plain.", ""]
    block = ["`run_eval__a3b-iq3xxs-mix2_full-local-9070xt-lite-low-schema-20260917.json`.",
             f"The two hard books are Alpha and {dash_line}",
             "dialogue - the same shape the other tool showed (Gamma its low book at",
             "92.1). Higher than its four-book 88.0: the short books are the harder"]
    return "\n".join(filler + block) + "\n", len(filler) + 1


def _every_file(path):
    return True


class CheckedPathTests(unittest.TestCase):
    def test_english_docs_are_checked(self):
        for path in ("README.md", "docs/guides/COLAB.md", "docs/wiki/Home.md", "tools/fuzz/README.md"):
            self.assertTrue(tool.is_checked_path(path, _every_file), path)

    def test_translated_archived_vendored_and_non_markdown_are_not(self):
        for path in ("README_CN.md", "README_JA.md", "README_ES.md", "docs/wiki/Home-JA.md",
                     "docs/guides/COLAB_CN.md", "docs/x-es.md", "docs/y.ja.md", "docs/history/BRIEF.md", "docs/audits/claude_md_rule_audit/FIXED.md",
                     "app/static/vendor/marked-12.0.2/LICENSE.md", "tools/vale/canary/hits.md",
                     "app/app.py", "notes.txt"):
            self.assertFalse(tool.is_checked_path(path, _every_file), path)

    def test_names_that_only_look_like_language_codes_are_checked(self):
        for path in ("docs/release.md", "docs/cases.md", "docs/guides/CODES.md", "docs/history_notes.md"):
            self.assertTrue(tool.is_checked_path(path, _every_file), path)

    def test_a_language_suffix_is_a_translation_only_beside_its_base(self):
        present = {"README.md", "docs/wiki/Home.md", "docs/x.md"}
        for path, base in (("README_CN.md", "README.md"), ("docs/wiki/Home-JA.md", "docs/wiki/Home.md"),
                           ("docs/x-es.md", "docs/x.md")):
            self.assertFalse(tool.is_checked_path(path, present.__contains__), path)
            self.assertTrue(tool.is_checked_path(path, (present - {base}).__contains__), path)
        for path in ("docs/how-to-fix-it.md", "docs/ship-it.md", "x/opt-in-de.md", "docs/hand_it.md"):
            self.assertTrue(tool.is_checked_path(path, present.__contains__), path)

    def test_only_the_repos_locales_are_translations(self):
        # A suffix this repo never translates into is part of an English name,
        # even beside a doc with the shorter name.
        present = {"docs/ship.md", "x/opt-in.md", "docs/x.md", "docs/y.md", "docs/z.md", "docs/n.md"}
        for path in ("docs/ship-it.md", "x/opt-in-de.md", "docs/x.zh-TW.md", "docs/y-ko.md", "docs/z_PT_BR.md",
                     "docs/n-fr.md"):
            self.assertTrue(tool.is_checked_path(path, present.__contains__), path)
        for path in ("docs/ship-CN.md", "docs/ship_es.md", "docs/ship.JA.md"):
            self.assertFalse(tool.is_checked_path(path, present.__contains__), path)

    def test_generated_files_are_not_checked(self):
        self.assertFalse(tool.is_checked_path("RESULTS_INDEX.md", _every_file, frozenset({"RESULTS_INDEX.md"})))
        self.assertTrue(tool.is_checked_path("RESULTS_INDEX.md", _every_file))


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
        selected = tool.select_changed_lines(tool.parse_added_lines(DIFF), _every_file)
        self.assertEqual(sorted(selected), ["docs/a.md", "docs/new file.md"])

    def test_unreadable_hunk_header_is_an_error_not_an_empty_result(self):
        with self.assertRaises(tool.CheckError):
            tool.parse_added_lines("diff --git a/x.md b/x.md\n+++ b/x.md\n@@ garbage @@\n+x\n")


class GitChangedLineTests(unittest.TestCase):
    def test_only_added_lines_of_checked_files_since_the_merge_base(self):
        root = _make_repo(self, {"docs/guide.md": "Old line — kept.\n\nSecond paragraph.\n",
                                 "docs/history/old.md": "History.\n", "README_JA.md": "JA.\n",
                                 "README.md": "Base of the translation.\n",
                                 "RESULTS_INDEX.md": "Index.\n",
                                 ".gitattributes": "RESULTS_INDEX.md merge=ours\n"})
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
        root = _make_repo(self, {"docs/guide.md": "Base.\n"})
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
        root = _make_repo(self, {"docs/guide.md": "Base.\n"})
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            self.assertEqual(tool.main(["--changed", "no-such-ref", "--repo", root]), 2)
        self.assertIn("git merge-base", err.getvalue())

    def test_temp_repos_are_removed(self):
        roots = []

        class Probe(unittest.TestCase):
            def runTest(self):
                roots.append(_make_repo(self, {"a.md": "A.\n"}))

        result = unittest.TestResult()
        Probe().run(result)
        self.assertTrue(result.wasSuccessful(), result.errors)
        self.assertFalse(Path(roots[0]).exists())


# (line, what Vale is given): every run of 3+ backticks on a prose line, with
# the code span it opens or sits in, becomes "C" letters of the same width.
GUARD = tool.GROUP_GUARD + "\n"
LONG_BACKTICK_MASKS = [
    ("```x``` is crucial.", "CCCCCCC is crucial."),
    ("Note ```x``` is crucial.", "Note CCCCCCC is crucial."),
    ("In `a` and ```b``` it is crucial.", "In `a` and CCCCCCC it is crucial."),
    ("- - ```x``` is crucial.", "- - CCCCCCC is crucial."),
    ("- [ ] ```x``` is crucial.", "- [ ] CCCCCCC is crucial."),
    ("[^1]: ```x``` is crucial.", "[^1]: CCCCCCC is crucial."),
    ("> - ```x``` is crucial.", "> - CCCCCCC is crucial."),
    ("```a `b`\nc``` is crucial.", "CCCCCCCC\nCCCC is crucial."),
    ("> a ```b\n> c``` is crucial.", "> a CCCC\n> CCCC is crucial."),
    ("Note ````x```` is crucial.", "Note CCCCCCCCC is crucial."),
    ("```x```` is crucial.", "CCCxCCCC is crucial."),
    ("Note ``` is crucial.", "Note CCC is crucial."),
    ("Note `a ``` b` is crucial.", "Note CCCCCCCCC is crucial."),
    ("```x is `y` crucial", "CCCx is `y` crucial"),
    ("````a```b```` crucial", "CCCCCCCCCCCCC crucial"),
    ("[a](https://x.example/```) is crucial.", "[a](https://x.example/CCC) is crucial."),
    ("Note ``x`` and `y` are crucial.", "Note ``x`` and `y` are crucial."),
    ("```python", "```python"),
    # Round 7's misreads (R7-1): lines CommonMark calls prose are masked too.
    ("The plan held and\n    ``` is crucial.", "The plan held and\n    CCC is crucial."),
    ("The plan held and\n\t```x is crucial.", "The plan held and\n\tCCCx is crucial."),
    ("- The plan held and\n      ``` is crucial.", "- The plan held and\n      CCC is crucial."),
    ("[a]: ```x``` is crucial.", "[a]: CCCCCCC is crucial."),
    ("Note <!-- x\ny --> ```z``` is crucial.", "Note <!-- x\ny --> CCCCCCC is crucial."),
    ("- a\n  ```\n  code\nNote ```x``` is crucial.", "- a\n  ```\n  code\nNote CCCCCCC is crucial."),
    # A span never pairs across a block boundary (R7-2), and an escaped
    # backtick opens nothing.
    ("Type ``` to open it.\n> The plan is crucial ``` here.", "Type CCC to open it.\n> The plan is crucial CCC here."),
    ("Type ``` to open it\n===\nThe plan is crucial ``` here.",
     "Type CCC to open it\n===\nThe plan is crucial CCC here."),
    ("Type ``` to open it\n## The plan is crucial ``` here.", "Type CCC to open it\n## The plan is crucial CCC here."),
    ("- Type ``` to open it\n- The plan is crucial ``` here.", "- Type CCC to open it\n- The plan is crucial CCC here."),
    ("Type \\``` and the plan - held ```.", "Type \\CCC and the plan - held CCC."),
    ("Type \\\\```x``` is crucial.", "Type \\\\CCCCCCC is crucial."),
]

# (lines, read_markdown kinds): markdown-it-py CommonMark + GFM table classification.
READER_CASES = [
    (["The plan held and", "    ``` is crucial."], "PP"),
    (["The plan held and", "\t``` is crucial."], "PP"),
    (["- The plan held and", "      ``` is crucial."], "PP"),
    (["[a]: ```x``` is crucial.", "[b]: /x is crucial."], "PP"),
    (["[a]: https://x.example", "[b]: <y.md> 'T'", "[c]: z (T)"], "DDD"),
    (["Note <!-- x", "y --> is crucial."], "PP"),
    (["<!-- x", "y -->", "Next."], "HHP"),
    (["> <!-- x", "", "Next."], "H_P"),
    (["- a", "  ```", "  code", "Note is crucial."], "PFKP"),
    (["> ```", "> code", "", "Note."], "FK_P"),
    (["- a", "  ```", "", "  code", "  ```", "After."], "PFKKFP"),
    (["Text.", "", "    code", "", "    more"], "P_K_K"),
    (["- a", "", "      code", "", "  b"], "P_K_P"),
    (["- a", "", "    b"], "P_P"),
    (["1. a", "", "       code"], "P_K"),
    (["[^1]: First.", "", "    Second paragraph."], "P_P"),
    (["> a", ">", ">     code"], "PBK"),
    (["Title", "===", "    after"], "PRK"),
    (["===", "Text"], "PP"),
    (["Para.", "", "---", "The plan held", "---"], "P_RPR"),
    (["| a |", "|---|", "    cell"], "PRK"),
    (["## Head", "    text"], "PK"),
    (["```x``` is crucial."], "P"),
    (["    ```", "    code"], "KK"),
    (["  ```", "  code", "  ```"], "FKF"),
    (["````", "```", "code", "````", "After."], "FKKFP"),
    (["Text.", "", "\tcode", "", "- a", "", "\tb"], "P_K_P_P"),
    (["<!-- x", "y --> after"], "HH"),
    # #3448: HTML block start (types 1-6) interrupts a paragraph; type 7 (<span>) does not.
    (["The ``` plan is crucial.", "<div>", "x ``` y", "</div>"], "PHHH"),
    (["The ``` plan is crucial.", "<span>", "x ``` y", "</span>"], "PPPP"),
    # #3451: indented code immediately after an HTML comment block.
    (["<!-- x -->", "    The plan - held."], "HK"),
]
READER_KINDS = {"P": "prose", "F": "fence", "K": "code", "H": "html", "D": "definition", "R": "rule",
                "B": "break", "_": "blank"}


@unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
class BlockTests(unittest.TestCase):
    def test_blocks_keep_fences_and_comments_whole(self):
        # Front matter is not special: Vale never reads it as front matter
        # (GROUP_GUARD), and it lints the values as text anyway.
        lines = ["---", "title: x", "", "---", "Para one", "still one", "", "```", "code", "", "more code",
                 "```", "", "<!-- note", "", "end -->", "", "| a | b |", "|---|---|", "", "- a", "  ```",
                 "", "  x", "  ```", "", "> ```", ">", "> y", "> ```"]
        self.assertEqual(tool.split_blocks(lines), [(1, 2), (4, 6), (8, 12), (14, 16), (18, 19), (21, 25),
                                                    (27, 30)])

    def test_tilde_fence_is_not_closed_by_backticks(self):
        lines = ["~~~", "```", "", "x", "~~~", "", "After"]
        self.assertEqual(tool.split_blocks(lines), [(1, 5), (7, 7)])

    def test_fence_with_an_info_string_does_not_close_a_fence(self):
        lines = ["```", "x", "", "```python", "y", "```", "", "After"]
        self.assertEqual(tool.split_blocks(lines), [(1, 6), (8, 8)])

    def test_a_line_opening_code_span_is_not_a_fence(self):
        # CommonMark: a backtick fence's info string holds no backtick.
        lines = ["```x``` is crucial.", "", "Next para.", "", "Last para."]
        self.assertEqual(tool.split_blocks(lines), [(1, 1), (3, 3), (5, 5)])
        self.assertEqual(tool.get_prose_mask(lines), [True, False, True, False, True])
        for line in ("```x```", "- ```x``` y", "> ```x``` y", "1. ```` a`b ```` y"):
            self.assertEqual(tool.read_markdown([line])[0][0], "prose", line)
        for line in ("```", "```python", "~~~ a`b", "````"):
            self.assertEqual(tool.read_markdown([line])[0][0], "fence", line)

    def test_the_reader_calls_a_line_code_only_when_sure(self):
        for lines, kinds in READER_CASES:
            self.assertEqual("".join({value: key for key, value in READER_KINDS.items()}[kind]
                                     for kind, _, _, _ in tool.read_markdown(lines)), kinds, lines)

    def test_a_paragraph_ends_at_every_commonmark_block_boundary(self):
        # A code span cannot pair across these lines (R7-2).
        for text, runs in (("Type a\n> b", [[1], [2]]), ("> a\n>> b", [[1], [2]]), ("Type a\n===\nb", [[1], [3]]),
                           ("Type a\n---\nb", [[1], [3]]), ("a\n# b\nc", [[1], [2], [3]]),
                           ("- a\n- b", [[1], [2]]), ("a\n\nb", [[1], [3]]), ("a\n<!-- x -->\nb", [[1], [3]]),
                           ("> a\nlazy b", [[1, 2]]), ("- a\nlazy b", [[1, 2]]), ("a\n    b", [[1, 2]]),
                           ("  a\n1.", [[1, 2]]), ("- a\n   b\n  2. c", [[1, 2, 3]])):
            lines = text.split("\n")
            self.assertEqual(tool.get_runs(lines, tool.get_prose_mask(lines)), runs, text)

    def test_a_thematic_break_over_a_setext_heading_is_not_front_matter(self):
        # R7-3: Vale reads a group that opens with "---" as YAML front matter
        # unless something else comes first.
        for lines, group in ((["---", "The plan held", "---"], (1, 3)),
                             (["Para.", "", "---", "The plan held", "---"], (3, 5))):
            text, offset = tool.build_group_text(lines, group)
            self.assertTrue(text.startswith(tool.GROUP_GUARD + "\n---\n"), text)
            self.assertEqual(offset + 2, group[0])

    def test_group_text_masks_every_long_backtick_run_at_the_same_width(self):
        # Vale 3.32 lints nothing after a run of 3+ backticks on its line.
        for line, masked in LONG_BACKTICK_MASKS:
            self.assertEqual(tool.build_group_text(line.split("\n"), (1, line.count("\n") + 1)),
                             (GUARD + masked + "\n", -1), line)

    def test_a_real_fence_keeps_its_backticks(self):
        for lines in (["```", "```x``` inside a fence", "```"], ["~~~", "```x``` inside a fence", "~~~"],
                      ["```python", "x = 1", "```"], ["- item", "", "  ```", "  ```x``` y", "  ```"],
                      ["> ```", "> ```x``` y", "> ```"]):
            self.assertEqual(tool.build_group_text(lines, (1, len(lines))),
                             (GUARD + "\n".join(lines) + "\n", -1), lines)

    def test_code_spans_give_their_places_on_each_line(self):
        self.assertEqual(tool.get_code_spans(["> a ```b", "> c``` d"]),
                         [("```b\nc```", [(0, 5), (0, 6), (0, 7), (0, 8), (1, 3), (1, 4), (1, 5), (1, 6)])])
        self.assertEqual(tool.get_code_spans(["a ```` b ``` c `d`"]),
                         [("`d`", [(0, 16), (0, 17), (0, 18)])])

    def test_a_tab_indented_block_takes_its_list_item(self):
        lines = ["Intro.", "", "- Item", "", "\tMore text.", "", "\tAnd more."]
        self.assertEqual(tool.select_groups(lines, {5}), [(3, 5)])
        self.assertEqual(tool.select_groups(lines, {7}), [(3, 7)])

    def test_groups_take_the_whole_block_and_its_list_item(self):
        lines = ["Intro.", "", "1. Item", "", "    Continued item text.", "", "Other para", "line two"]
        self.assertEqual(tool.select_groups(lines, {5}), [(3, 5)])
        self.assertEqual(tool.select_groups(lines, {8}), [(7, 8)])
        self.assertEqual(tool.select_groups(lines, {1, 5}), [(1, 1), (3, 5)])
        self.assertEqual(tool.select_groups(lines, {2}), [])

    def test_group_text_is_not_padded_and_carries_its_offset(self):
        lines = ["a", "", "b", "c"]
        self.assertEqual(tool.build_group_text(lines, (1, 1)), (GUARD + "a\n", -1))
        self.assertEqual(tool.build_group_text(lines, (3, 4)), (GUARD + "b\nc\n", 1))
        deep = ["x"] * 500
        text, offset = tool.build_group_text(deep, (450, 451))
        self.assertEqual(text, GUARD + "x\nx\n")
        self.assertEqual(offset + 2, 450)

    def test_format_names_the_unslop_rule(self):
        self.assertEqual(tool.format_alert("a.md", 3, 7, "Unslop.Dashes", "unslop 13: dash used."),
                         "a.md:3:7: Unslop.Dashes (unslop 13): dash used.")


class RuleFileTests(unittest.TestCase):
    def test_every_rule_cites_an_unslop_number(self):
        rules = sorted(STYLE.glob("*.yml"))
        self.assertEqual(len(rules), 11)
        for path in rules:
            text = path.read_text(encoding="utf-8")
            self.assertRegex(text, r"(?m)^# unslop \d+:", path.stem)
            self.assertRegex(text, r'(?m)^message: "unslop \d+:', path.stem)

    def test_install_script_pins_the_same_binaries_as_the_check(self):
        script = (REPO / "tools" / "vale" / "install.sh").read_text(encoding="utf-8")
        pinned = set(re.findall(r"BIN_SHA256=([0-9a-f]{64})", script))
        self.assertEqual(pinned, set(tool.VALE_BINARY_SHA256.values()))
        self.assertIn(f"VERSION={tool.VALE_VERSION}", script)
        for wheel, sha in tool.MARKDOWN_IT_WHEELS:
            self.assertIn(wheel, script)
            self.assertIn(sha, script)

    def test_scanner_messages_match_their_rule_files(self):
        for check, message in tool.SCANNER_MESSAGES.items():
            text = (STYLE / f"{check.split('.')[1]}.yml").read_text(encoding="utf-8")
            number = message.split(":")[0]
            self.assertIn(f'message: "{number}:', text, check)


def _scan(text, wanted=None):
    lines = text.splitlines()
    wanted = set(range(1, len(lines) + 1)) if wanted is None else wanted
    return [(line, check.split(".")[1]) for line, _, check, _ in tool.scan_lines(lines, wanted)]


# One line per scanned token and exception: (text, expected (line, rule) hits).
SCANNER_CASES = [
    ("The build failed — the cache.", [(1, "Dashes")]),
    ("The build failed – the cache.", [(1, "Dashes")]),
    ("The build failed—the cache.", [(1, "Dashes")]),
    ("The build failed -- the cache.", [(1, "Dashes")]),
    ("The build - the cache.", [(1, "Dashes")]),
    ("- `app/tts.py` - the engine.", [(1, "Dashes")]),
    ("After `make` - the cache.", [(1, "Dashes")]),
    ("- Engine (v2) - the engine.", [(1, "Dashes")]),
    ("- [link](https://x.example/a-b) - the engine.", [(1, "Dashes")]),
    ("- **Bold** - the engine.", [(1, "Dashes")]),
    ("[^1]: The footnote — dash.", [(1, "Dashes")]),
    ("| build | it failed — stale |", [(1, "Dashes")]),
    ("A line ending in a number 0.6 —\ncontinues here.", [(1, "Dashes")]),
    ("A line ending in a word -\ncontinues here.", [(1, "Dashes")]),
    ("Pages A – J and a–, –b, word–.", [(1, "Dashes")] * 4),
    ("Pages A–J, Aug–Sep, p10–p90, Heading1–Heading9, 119–end, P42a–f and Mann–Whitney.", []),
    ("Runs take 30–60 s, pages 3 – 5, 1—2 ms and 1–~595.", []),
    ("The deployment—not the build.", [(1, "Dashes")]),
    ("It is 5 - 3, x - 1, x - y, and (a - b).", [(1, "Dashes")] * 4),
    ("It is 5 - 3.\nIt is n - 1)\nIt is x - y = z\nIt is n - 1\nitems.", [(1, "Dashes"), (2, "Dashes"),
                                                                       (3, "Dashes"), (4, "Dashes")]),
    ("It is `5 - 3`, `n - 1` and `x - y = z`.", []),
    ("It is n -\n1 items.", [(1, "Dashes")]),
    ("The plan ― then, the plan⸺then, the plan⸻then and the plan ﹘ then.", [(1, "Dashes")] * 4),
    ("The plan ‒ then.", [(1, "Dashes")]),
    ("Call 555‒1234, pages 3 ‒ 5.", []),
    ("Pages 1―2 and 1⸺2.", [(1, "Dashes")] * 2),
    ("| seed | ― |\n|---|---|", []),
    ("| a | 5 - 3 | n - 1 |\n|---|---|---|", [(1, "Dashes")] * 2),
    ("| a | `5 - 3` | `n - 1` |\n|---|---|---|", []),
    ("| a | 5 - 3 days |\n|---|---|", [(1, "Dashes")]),
    ("## Step 1 - install", [(1, "Dashes")]),
    ("Phase 2 - the plan.", [(1, "Dashes")]),
    ("Engine: v2 - the engine.", [(1, "Dashes")]),
    ('He said "go" - then.', [(1, "Dashes")]),
    ("He said 'go' - then.", [(1, "Dashes")]),
    ("Alpha  -  beta.", [(1, "Dashes")]),
    ("Alpha\t-\tbeta.", [(1, "Dashes")]),
    ("Take a - the best.", [(1, "Dashes")]),
    ("Run it with -v, -1, (-3) and = -5.", []),
    ("Use a = - b, and x + - y.", [(1, "Dashes")] * 2),
    ("The plan ‐ then, the plan ‑ then, the plan ﹣ then and the plan － then.", [(1, "Dashes")] * 4),
    ("A well‐known, non‑breaking, a﹣b and a－b word, and ‐then.", []),
    ("The plan ‐\nthen we left.", [(1, "Dashes")]),
    ("We left\n- then came back.", []),
    ("| a | - |\n|---|---|", []),
    ("| seed | — |", []),
    ("A well-known, re-run word with --option and -v flags.", []),
    ("A long--option word.", [(1, "Dashes")]),
    ("<!-- note --> - an HTML block line, not a dash.", []),
    ("Open Setup → Script.", [(1, "Arrows")]),
    ("Tags go A ← B, A ⇒ B, A ⇐ B and A ⟶ B.", [(1, "Arrows")] * 4),
    ("Tags go A ↔ B, A ➜ B, A ⇔ B, A ⟵ B, A ⟷ B and A ➔ B.", [(1, "Arrows")] * 6),
    ("Tags go A -> B.", [(1, "Arrows")]),
    ("Tags go A => B.", [(1, "Arrows")]),
    ("Tags go A --> B.", [(1, "Arrows")]),
    ("Tags go A <- B.", [(1, "Arrows")]),
    ("Tags go A <-> B.", [(1, "Arrows")]),
    ("Tags go A->B.", [(1, "Arrows")]),
    ("Tags go A<-B.", [(1, "Arrows")]),
    ("Tags go A<->B and back.", [(1, "Arrows")]),
    ("Keep x<-1, a <= b, a >= b and i->1 as they are.", []),
    ("The importer’s “cold” cache, ‘tags’.", [(1, "CurlyQuotes")] * 5),
    ("Inline code is skipped: `a — b -> c “q”`.", []),
    ("A code span that wraps `x — y\n-> z` across a line.", []),
    ("<!-- a comment — with a dash -> here -->", []),
    ("<!-- a comment\nthat runs — on -->\nAfter it.", []),
    # A title must be quoted, so this is a paragraph to CommonMark and Vale.
    ("[ref]: https://x.example/a — b", [(1, "Dashes")]),
    # #3450: link titles (inline, image and reference definitions) are prose.
    ('[ref]: https://x.example/a "A — b"', [(1, "Dashes")]),
    ("[ref]: <https://x.example/a> 'A — b'", [(1, "Dashes")]),
    ('[ref]: https://x.example/a "A, b"', []),
    ("[ref]: https://x.example/a-b", []),
    ('[a](b.md "The plan — held")', [(1, "Dashes")]),
    ("[a](b.md 'The plan — held')", [(1, "Dashes")]),
    ("[a](b.md (The plan — held))", [(1, "Dashes")]),
    ('![alt](b.png "The plan — held")', [(1, "Dashes")]),
    ('[a](b.md "The plan, held")', []),
    # #3451: indented code after an HTML comment block is code, not prose.
    ("<!-- x -->\n    The plan - held.", []),
    # Autolinks (non-http too) are URLs, not prose.
    ("See <mailto:a--b@example.com> and <https://x.example/a--b>.", []),
    ("```text\nfenced — code -> and “quotes”\n```", []),
    ("> ```\n> fenced — in a quote\n> ```", []),
    ("Text.\n\n    indented — code block", []),
    ("Text.\n\n\tindented — code block", []),
    ("````text\n```\nfenced — code\n````", []),
    ("- Item.\n\n    Continued — item text.", [(3, "Dashes")]),
    # Vale lints front matter values as text, so the scanner reads them too.
    ("---\ntitle: front — matter\n---\nBody.", [(2, "Dashes")]),
    ("> Quoted — dash.", [(1, "Dashes")]),
]


# CommonMark 0.31, 5.2: only "-", "+" and "*" are bullet markers, and a list
# item interrupts a paragraph only when it does not start empty and, if
# ordered, starts at 1. Vale 3.32 agrees on each. (text, Dashes lines.)
LIST_START_CASES = [
    ("We left\n\u2010 then came back.", [2]), ("We left\n\u2011 then came back.", [2]),
    ("We left\n\ufe63 then came back.", [2]), ("We left\n\uff0d then came back.", [2]),
    ("We left\n- then came back.", []),
    ("It is n -\n1.", [1]), ("The plan held -\n2. then we left.", [1]), ("The plan held -\n+", [1]),
    ("The plan held -\n1. then we left.", []), ("The plan held -\n01. then we left.", []),
    ("The plan held -\n- then we left.", []), ("- The plan held -\n  2. then we left.", [1]),
    ("1. The plan held -\n2.", []),
    # An ordered item starting at 0 cannot interrupt either.
    ("The plan held -\n0. then we left.", [1]),
    # Inside an item, a line indented to its content is in the item (R7-6 G8).
    ("- a\n   b -\n  2. then", [2]),
    # A paragraph indented 1 to 3 spaces outside a list (R7-4).
    ("  The plan held -\n1.", [1]), (" The plan held -\n1.", [1]), ("   The plan held -\n1.", [1]),
    ("  The plan held -\n2. then we left.", [1]), ("  The plan held -\n  2. then we left.", [1]),
    ("  The plan held -\n1. then we left.", []), ("  The plan held -\n- then we left.", []),
    # A new list after a list item ends that item.
    ("- The plan held -\n1.", []), ("- The plan held -\n2. then we left.", []),
    ("> The plan held -\n> 1.", [1]), ("> The plan held -\n> 2. then we left.", [1]),
]
# A no-break space next to a hyphen, literal or as an HTML entity, is a space.
NBSP_DASHES = ["The plan&nbsp;- held.", "The plan -&nbsp;held.", "The plan&#160;- held.",
               "The plan\u00a0- held.", "The plan -\u00a0held.", "The plan\u00a0-\u00a0held.",
               "The plan&nbsp;-- held.", "Plan&nbsp;— then.", "Pages A&nbsp;–&nbsp;J.", "The plan&#x00A0;- held.",
               "The plan&#XA0;- held.", "The plan&#0160;- held."]
# Entity names are case-sensitive: "&NBSP;" is literal text, not a space (R7-5).
NBSP_NOT_DASHES = ["Use&nbsp;--flag here.", "Use\u00a0-v here.", "Pages 5&nbsp;–&nbsp;6.", "Pages 5\u00a0—\u00a06.",
                   "The plan&NBSP;- held.", "The plan&Nbsp;- held."]


@unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
class ScannerTests(unittest.TestCase):
    def test_each_token_and_exception(self):
        for text, expected in SCANNER_CASES:
            self.assertEqual(_scan(text), expected, text)

    def test_list_starts_follow_commonmark(self):
        for text, lines in LIST_START_CASES:
            self.assertEqual(_scan(text), [(line, "Dashes") for line in lines], text)

    def test_a_no_break_space_is_a_space(self):
        for text in NBSP_DASHES:
            self.assertEqual(_scan(text), [(1, "Dashes")], text)
        for text in NBSP_NOT_DASHES:
            self.assertEqual(_scan(text), [], text)
        self.assertEqual([alert[1] for alert in tool.scan_lines(["The plan&nbsp;- held."], {1})], [15])

    def test_an_escaped_backtick_opens_no_code_span(self):
        self.assertEqual(_scan("Type \\``` and then the plan - held ```."), [(1, "Dashes")])
        self.assertEqual(_scan("Type \\\\``` and then the plan - held ```."), [])
        self.assertEqual(tool.get_code_spans(["a \\``` b ```"]), [])

    def test_only_wanted_lines_are_reported(self):
        text = "Old — dash.\nNew — dash.\n\nOther — dash."
        self.assertEqual(_scan(text, {2}), [(2, "Dashes")])

    def test_columns_point_at_the_mark(self):
        alerts = tool.scan_lines(["After `make` - the -> cache “q”."], {1})
        self.assertEqual([(column, check) for _, column, check, _ in alerts],
                         [(14, "Unslop.Dashes"), (20, "Unslop.Arrows"), (29, "Unslop.CurlyQuotes"),
                          (31, "Unslop.CurlyQuotes")])

    def test_deep_block_lines_are_found_by_the_scanner(self):
        text, first = _deep_block(200)
        self.assertEqual(_scan(text), [(first + 1, "Dashes"), (first + 2, "Dashes")])

    def test_columns_after_escapes_entities_html_and_table_cells(self):
        # L3 / S3: table cell with escaped pipe keeps exact source column.
        cases = [
            ("| a | b |\n| --- | --- |\n| `x \\| y` then - more | ok |", [(3, 17, "Unslop.Dashes")]),
            ("| a | b |\n| --- | --- |\n| `x \\| y \\| z` then — more | ok |", [(3, 22, "Unslop.Dashes")]),
            ("| a | b |\n| --- | --- |\n| `x \\| y` ok | ok - z |", [(3, 20, "Unslop.Dashes")]),
            # H11: next_cursor must advance past len(escaped), not len(cline), so cell 2 does not rematch cell 1.
            ("| a | b |\n| --- | --- |\n| `a \\| b \\| c \\| d \\| e \\| f` x - y | x - y |",
             [(3, 34, "Unslop.Dashes"), (3, 42, "Unslop.Dashes")]),
            # S8: table row cursor resets on each tr_open under a wider header.
            ("| first cell long text | b |\n| --- | --- |\n| x - y | z |", [(3, 5, "Unslop.Dashes")]),
            # S13: inline HTML tag is skipped so column lands on prose after it.
            ('A <span class="note">b - c</span> d.', [(1, 24, "Unslop.Dashes")]),
            # S4: entities of several lengths (including >8 chars) keep exact columns.
            ("A &amp;a - bad.", [(1, 10, "Unslop.Dashes")]),
            ("A &mdash; B - bad.", [(1, 3, "Unslop.Dashes"), (1, 13, "Unslop.Dashes")]),
            ("A &#x0000026; B - bad.", [(1, 17, "Unslop.Dashes")]),
            ("A &longrightarrow; B - bad.", [(1, 3, "Unslop.Arrows"), (1, 22, "Unslop.Dashes")]),
            # M1 (S9, S6, S5) + L1: link titles with angle dest, paren ref, indent, escapes, entities.
            ('See [x](<a b.png> "Angle - title") now.', [(1, 26, "Unslop.Dashes")]),
            ("See [x][r].\n\n[r]: https://a.b (Paren - title)", [(3, 25, "Unslop.Dashes")]),
            ('See [x](https://a.b "first\n   second - part") now.', [(2, 11, "Unslop.Dashes")]),
            ('See [x](https://a.b "first\n          second - part") now.', [(2, 18, "Unslop.Dashes")]),
            ("See [x][r].\n\n[r]: https://a.b (first\n   second - part)", [(4, 11, "Unslop.Dashes")]),
            ('See [x](https://a.b "He said \\"hi\\" - bad") now.', [(1, 37, "Unslop.Dashes")]),
            # H5: long run of escaped backslashes (>8 extra chars) requires the escape branch.
            ('See [x](https://a.b "A \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\ - bad") now.', [(1, 43, "Unslop.Dashes")]),
            ('See [x](https://a.b "A &amp; B - title") now.', [(1, 32, "Unslop.Dashes")]),
            ('See [x](https://a.b "A &#x0000026; B - title") now.', [(1, 38, "Unslop.Dashes")]),
            ('See [x](https://a.b "A &longrightarrow; B - title") now.',
             [(1, 24, "Unslop.Arrows"), (1, 43, "Unslop.Dashes")]),
        ]
        for text, expected in cases:
            lines = tool.split_lines(text)
            alerts = tool.scan_lines(lines, set(range(1, len(lines) + 1)))
            self.assertEqual([(a[0], a[1], a[2]) for a in alerts], expected, text)

    def test_pinned_wheel_wins_when_older_markdown_it_is_on_sys_path(self):
        # L2 / S1: pinned 4.4.0 wheel must win over an older markdown_it on sys.path,
        # and a pre-imported older markdown_it must be refused with exit 2.
        vale_home = str(tool.get_vale_home())
        check_path = str(REPO / "tools" / "vale" / "check.py")
        with tempfile.TemporaryDirectory() as scratch:
            fake_site = Path(scratch) / "fake_site"
            (fake_site / "markdown_it").mkdir(parents=True)
            (fake_site / "markdown_it" / "__init__.py").write_text(
                '__version__ = "4.2.0"\nclass MarkdownIt:\n'
                '    def __init__(self, *a, **k): pass\n'
                '    def enable(self, *a, **k): return self\n',
                encoding="utf-8",
            )
            env = dict(os.environ, AA2_VALE_HOME=vale_home,
                       PYTHONPATH=f"{fake_site}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
            env.pop("ARGV0", None)
            probe_ok = (
                "import importlib.util, os, sys; "
                f"spec = importlib.util.spec_from_file_location('chk', {check_path!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "m.get_markdown_parser(); "
                "import markdown_it, mdurl; "
                "print(markdown_it.__version__, os.path.realpath(markdown_it.__file__), "
                "os.path.realpath(mdurl.__file__))"
            )
            res = subprocess.run([sys.executable, "-c", probe_ok], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            ver, mdit_file, mdurl_file = res.stdout.strip().split(" ", 2)
            self.assertEqual(ver, tool.MARKDOWN_IT_VERSION)
            self.assertTrue(mdit_file.startswith(os.path.realpath(MARKDOWN_IT[0]) + os.sep), mdit_file)
            self.assertTrue(mdurl_file.startswith(os.path.realpath(MARKDOWN_IT[1]) + os.sep), mdurl_file)

            probe_preloaded = (
                "import importlib.util, io, sys; "
                "import markdown_it; "
                f"spec = importlib.util.spec_from_file_location('chk', {check_path!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "sys.stdin = io.TextIOWrapper(io.BytesIO(b'Plain.\\n')); "
                "sys.exit(m.main(['--text', '-']))"
            )
            res2 = subprocess.run([sys.executable, "-c", probe_preloaded], env=env, capture_output=True, text=True)
            self.assertEqual(res2.returncode, 2, res2.stdout + res2.stderr)
            self.assertIn("not the pinned", res2.stderr)

    def test_column_mapping_mutant_regressions(self):
        # #3475: kill N7 (prose pipe), N11 (indented resync > 1), N10 (multi-char entity), N5 (escaped dash).
        cases = [
            # N7: unescaped pipe in prose must not be treated as an escaped table pipe.
            (["Use `a|b` then x - y here."], {1}, [(1, 18, "Unslop.Dashes")]),
            # N11: indented continuation line resyncs more than 1 position past the newline.
            (["First line", "    second - line."], {2}, [(2, 12, "Unslop.Dashes")]),
            (["- First line", "    second - line."], {2}, [(2, 12, "Unslop.Dashes")]),
            # N10: &NotEqualTilde; decodes to 2 code points; advance by len(unescaped), not 1.
            (['See [x](https://a.b "&NotEqualTilde; B - title") now.'], {1}, [(1, 40, "Unslop.Dashes")]),
            (['[x](https://a.b "&NotEqualTilde; B - title")'], {1}, [(1, 36, "Unslop.Dashes")]),
            # N5: escaped dash maps to the dash column, not the backslash column.
            (["A \\- b here."], {1}, [(1, 4, "Unslop.Dashes")]),
        ]
        for lines, wanted, expected in cases:
            alerts = tool.scan_lines(lines, wanted)
            self.assertEqual([(a[0], a[1], a[2]) for a in alerts], expected, lines)

    def test_unmapped_title_line_raises_check_error(self):
        # #3476: a link title line that fails column mapping must raise CheckError, never skip silently.
        source = 'See [x](https://a.b "B - title") now.'
        line_col = [(0, i + 1) for i in range(len(source))]
        with mock.patch.object(tool, "_map_decoded_chars", return_value=([("B", (0, 22))], 25)):
            with self.assertRaisesRegex(tool.CheckError, "could not map link title line"):
                tool._split_title_lines(source, 21, "B - title", line_col)
        with mock.patch.object(tool, "_map_decoded_chars",
                               return_value=([("B", (0, 22)), ("x", None)], 25)):
            with self.assertRaisesRegex(tool.CheckError, "could not map link title line"):
                tool._split_title_lines(source, 21, "Bx", line_col)
        with mock.patch.object(tool, "_map_decoded_chars",
                               return_value=([("B", (0, 22)), ("x", (0, 23)), ("y", (0, 24))], 25)):
            with self.assertRaisesRegex(tool.CheckError, "could not map link title line"):
                tool._split_title_lines(source, 21, "Bx", line_col)
        with self.assertRaisesRegex(tool.CheckError, "source position"):
            tool._split_title_lines('See [x](https://a.b "a\nb")', 21, "a\nb", line_col[:23])
        with self.assertRaisesRegex(tool.CheckError, "source position"):
            tool._split_title_lines('See [x](https://a.b "a\n  x")', 21, "a\nb", line_col[:23])
        with self.assertRaisesRegex(tool.CheckError, "source position"):
            tool._split_title_lines(source, 21, "B - title", line_col[:21])
        with self.assertRaisesRegex(tool.CheckError, "source position"):
            tool._split_title_lines(source, 21, "B - title", line_col[:20])
        # End-to-end via main(): exits 2 with a message on stderr.
        real_map = tool._map_decoded_chars

        def _short_title_map(decoded, src, pos, lc):
            if decoded == "B - title":
                return [("B", (0, 22))], 25
            return real_map(decoded, src, pos, lc)

        with tempfile.TemporaryDirectory() as scratch:
            body = Path(scratch) / "body.md"
            body.write_text(source + "\n", encoding="utf-8")
            stderr = io.StringIO()
            with mock.patch.object(tool, "get_vale_binary", return_value=Path("vale")), \
                    mock.patch.object(tool, "_map_decoded_chars", side_effect=_short_title_map), \
                    redirect_stderr(stderr):
                rc = tool.main(["--text", str(body)])
            self.assertEqual(rc, 2)
            self.assertIn("could not map link title line", stderr.getvalue())

    def test_get_markdown_parser_restores_sys_path(self):
        # #3478: wheel paths must not remain on sys.path after load, on success or error,
        # while repeated calls return the same working parser and keep pre-existing entries.
        vale_home = str(tool.get_vale_home())
        check_path = str(REPO / "tools" / "vale" / "check.py")
        env = dict(os.environ, AA2_VALE_HOME=vale_home)
        env.pop("ARGV0", None)
        probe_clean = (
            "import importlib.util, json, sys; "
            f"spec = importlib.util.spec_from_file_location('chk', {check_path!r}); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "wheels = list(m.get_markdown_wheels()); "
            "before = list(sys.path); "
            "p1 = m.get_markdown_parser(); "
            "after1 = list(sys.path); "
            "p2 = m.get_markdown_parser(); "
            "after2 = list(sys.path); "
            "tokens = p2.parse('A - B'); "
            "print(json.dumps({'same_after1': after1 == before, 'same_after2': after2 == before, "
            "'wheels_present': [w for w in wheels if w in after1], "
            "'same_parser': p1 is p2, 'has_tokens': bool(tokens)}))"
        )
        res = subprocess.run([sys.executable, "-c", probe_clean], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        import json
        data = json.loads(res.stdout)
        self.assertTrue(data["same_after1"], data)
        self.assertTrue(data["same_after2"], data)
        self.assertEqual(data["wheels_present"], [], data)
        self.assertTrue(data["same_parser"], data)
        self.assertTrue(data["has_tokens"], data)

        # Pre-existing wheel entry stays on sys.path while the newly inserted wheel is removed.
        probe_preexisting = (
            "import importlib.util, json, sys; "
            f"spec = importlib.util.spec_from_file_location('chk', {check_path!r}); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "wheels = list(m.get_markdown_wheels()); "
            "sys.path.insert(0, wheels[1]); "
            "before = list(sys.path); "
            "m.get_markdown_parser(); "
            "print(json.dumps({'same': sys.path == before, 'has_w0': wheels[0] in sys.path, "
            "'has_w1': wheels[1] in sys.path}))"
        )
        res_pre = subprocess.run([sys.executable, "-c", probe_preexisting], env=env, capture_output=True, text=True)
        self.assertEqual(res_pre.returncode, 0, res_pre.stderr)
        pre_data = json.loads(res_pre.stdout)
        self.assertTrue(pre_data["same"], pre_data)
        self.assertFalse(pre_data["has_w0"], pre_data)
        self.assertTrue(pre_data["has_w1"], pre_data)

        # Error path (preloaded wrong markdown_it) also restores sys.path.
        with tempfile.TemporaryDirectory() as scratch:
            fake_site = Path(scratch) / "fake_site"
            (fake_site / "markdown_it").mkdir(parents=True)
            (fake_site / "markdown_it" / "__init__.py").write_text('__version__ = "4.2.0"\n', encoding="utf-8")
            err_env = dict(env, PYTHONPATH=f"{fake_site}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
            probe_err = (
                "import importlib.util, json, sys, markdown_it; "
                f"spec = importlib.util.spec_from_file_location('chk', {check_path!r}); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "wheels = list(m.get_markdown_wheels()); "
                "before = list(sys.path); "
                "raised = False\n"
                "try:\n    m.get_markdown_parser()\n"
                "except m.CheckError:\n    raised = True\n"
                "print(json.dumps({'raised': raised, 'same': sys.path == before, "
                "'wheels_present': [w for w in wheels if w in sys.path]}))"
            )
            res_err = subprocess.run([sys.executable, "-c", probe_err], env=err_env, capture_output=True, text=True)
            self.assertEqual(res_err.returncode, 0, res_err.stderr)
            err_data = json.loads(res_err.stdout)
            self.assertTrue(err_data["raised"], err_data)
            self.assertTrue(err_data["same"], err_data)
            self.assertEqual(err_data["wheels_present"], [], err_data)


# The spaced-hyphen and "--" allowlist: (entry, text it passes, nearest prose
# shape it flags). Everything else is a dash by default.
DASH_ALLOWLIST = [
    ("list marker", "- item one\n- - nested item", "Item - then the rest."),
    ("command flag -x", "Run it with -v.", "Plan - v."),
    ("command flag --flag", '--verbose is on, and so is ("--flag") or \'--quiet\'.', "The plan--then we left."),
    ("command flag after a space", "Pass --dry-run first.", "The plan -- then we left."),
    ("negative number", "It is -1, = -5 and (-3).", "The cache shrank - 40% of it."),
    ("maths in a code span", "It is `5 - 3`, `n - 1` and `x - y = z`.", "It is 5 - 3."),
    ("table cell", "| a | - |\n|---|---|", "| a | b - then |\n|---|---|"),
    ("table rule", "| a | b |\n| -- | - |\n| c | d |", "| a | b -- then |\n|---|---|"),
]
# Round 3's silent shapes: a spaced hyphen before a code span, a quote, a
# parenthesis or bold, and a "--" after a word.
# There is no arithmetic exception: maths in prose is a dash, and in a code
# span neither reader looks (MATHS_IN_PROSE, MATHS_IN_CODE).
MATHS_IN_PROSE = ["It is 5 - 3.", "Use n - 1 items.", "So x - y = z.", "It is 5 - 3", "It is n - 1)",
                  "It is 40% - 10%.", "Use a = - b.", "It is x + - y.", "It is 5 - 3, done."]
MATHS_IN_CODE = ["It is `5 - 3`.", "Use `n - 1` items.", "So `x - y = z`.", "It is `40% - 10%`, `a = - b`."]
DASH_DEFAULT_CASES = ["The file - `app.py` holds it.", 'He said - "go" now.', "The cache - (mostly) cold.",
                      "The cache - **was** cold.", "**88.9** - the rest.", "The plan-- then we left.",
                      '"go"--then.', "The plan -\nthen we left.", "The plan --\nthen we left.",
                      # Round 4's leaks, kept after the arithmetic exception was removed.
                      "Option B - I'm not sure it is cheaper.", "Plan A - I'd say it works.",
                      "It rose 40% - e.g. on GOALS.", "Rule 9 - e.g. the GPU lock.", "Choose B - x marks it.",
                      "Plan B - o the other one.", "It took 2 - 3 s.", "It is n - 1 items.",
                      "Use a = - b and so on.", "It is x - y `code`.",
                      # Round 5's leaks: punctuation, then prose, after the right side
                      # (R5-1), and a line wrap right after it (R5-2).
                      "Rule 9 - I, for one, follow it.", "Plan B - I, at least, prefer it.", "In 2024 - I; we left.",
                      "Phase 2 - A: the parser is next.", "Plan B - 2. Then we ship.",
                      "We picked Plan B - I\nthink it is fine.", "Rule 9 - 2\ndays of work.",
                      "In 2024 - a\nyear went by.",
                      # R5-3: hyphen characters with a space on each side.
                      "The plan \u2010 then we left.", "The plan \u2011 then.", "The plan \ufe63 then.",
                      "The plan \uff0d then."]


# An unspaced "--" with a digit on each side is a range; with a word on one side it is a dash.
DIGIT_DOUBLE_HYPHEN_RANGES = ["Gains of 35--37% held.", "Scores 0--5/20.", "Lines 1--~595."]
DIGIT_DOUBLE_HYPHEN_DASHES = ["Phase 2--the plan held.", "The plan--3 days."]


@unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
class DashAllowlistTests(unittest.TestCase):
    def test_each_allowlist_entry_passes_and_its_nearest_prose_is_flagged(self):
        for entry, passes, flagged in DASH_ALLOWLIST:
            self.assertEqual(_scan(passes), [], entry)
            self.assertEqual(_scan(flagged), [(1, "Dashes")], entry)

    def test_other_spaced_hyphens_and_double_hyphens_are_dashes(self):
        for text in DASH_DEFAULT_CASES:
            self.assertEqual(_scan(text), [(1, "Dashes")], text)

    def test_maths_in_prose_is_a_dash_and_in_a_code_span_is_not(self):
        for text in MATHS_IN_PROSE:
            self.assertEqual(_scan(text), [(1, "Dashes")] * text.count(" - "), text)
        for text in MATHS_IN_CODE:
            self.assertEqual(_scan(text), [], text)

    def test_the_scanner_alone_reads_a_digit_double_hyphen_as_a_range(self):
        for text in DIGIT_DOUBLE_HYPHEN_RANGES:
            self.assertEqual(_scan(text), [], text)
        for text in DIGIT_DOUBLE_HYPHEN_DASHES:
            self.assertEqual(_scan(text), [(1, "Dashes")], text)


class MergeTests(unittest.TestCase):
    DASH = "unslop 13: dash."

    def test_agreeing_alerts_are_reported_once_and_unmarked(self):
        vale = [(3, 7, "Unslop.Dashes", self.DASH)]
        scan = [(3, 8, "Unslop.Dashes", self.DASH)]
        self.assertEqual(tool.merge_alerts(vale, scan), vale)

    def test_alert_vale_dropped_is_reported_and_marked(self):
        scan = [(3, 8, "Unslop.Dashes", self.DASH)]
        self.assertEqual(tool.merge_alerts([], scan), [(3, 8, "Unslop.Dashes", self.DASH + " [scanner only]")])

    def test_alert_vale_moved_to_another_line_is_reported_on_both(self):
        vale = [(2, 5, "Unslop.Dashes", self.DASH), (2, 9, "Unslop.Dashes", self.DASH)]
        scan = [(2, 5, "Unslop.Dashes", self.DASH), (3, 4, "Unslop.Dashes", self.DASH)]
        self.assertEqual(tool.merge_alerts(vale, scan),
                         [(2, 5, "Unslop.Dashes", self.DASH), (2, 9, "Unslop.Dashes", self.DASH + " [Vale only]"),
                          (3, 4, "Unslop.Dashes", self.DASH + " [scanner only]")])

    def test_unscanned_rules_pass_through(self):
        vale = [(1, 1, "Unslop.AIWords", "unslop 7: x.")]
        self.assertEqual(tool.merge_alerts(vale, []), vale)

    def test_col1_vale_fallback_uses_scanner_column_for_entity(self):
        # #3477: replace Vale's col-1 fallback (plus footnote shift) only when source has an entity.
        vale = [(1, 1, "Unslop.Dashes", self.DASH)]
        scan = [(1, 3, "Unslop.Dashes", self.DASH)]
        self.assertEqual(tool.merge_alerts(vale, scan, ["A &mdash; B here."]), scan)
        # Without source lines, do not rewrite col 1.
        self.assertEqual(tool.merge_alerts(vale, scan), vale)
        # Non-entity scanner alert at col 3 leaves Vale's col 1 alone.
        self.assertEqual(tool.merge_alerts(vale, scan, ["A — B here."]), vale)
        # Literal entity text that html.unescape does not decode is not treated as an entity.
        self.assertEqual(tool.merge_alerts(vale, scan, ["A &zzzzz; B."]), vale)
        # Footnote continuation shift (shift=4): Vale reports col 5 (1+4).
        self.assertEqual(
            tool.merge_alerts([(1, 5, "Unslop.Dashes", self.DASH)],
                              [(1, 7, "Unslop.Dashes", self.DASH)],
                              ["    A &mdash; B."], [4]),
            [(1, 7, "Unslop.Dashes", self.DASH)],
        )
        # When Vale returns two alerts and scanner has one entity, do not mark the matched one [Vale only].
        self.assertEqual(
            tool.merge_alerts([(1, 1, "Unslop.Dashes", self.DASH), (1, 12, "Unslop.Dashes", self.DASH)],
                              [(1, 3, "Unslop.Dashes", self.DASH)],
                              ["A &mdash; B here."]),
            [(1, 3, "Unslop.Dashes", self.DASH), (1, 12, "Unslop.Dashes", self.DASH + " [Vale only]")],
        )
        # Multiple entities where Vale emits only one col-1 alert: first moves, second stays [scanner only].
        self.assertEqual(
            tool.merge_alerts([(1, 1, "Unslop.Dashes", self.DASH)],
                              [(1, 3, "Unslop.Dashes", self.DASH), (1, 19, "Unslop.Dashes", self.DASH)],
                              ["A &mdash; B and C &mdash; D."]),
            [(1, 3, "Unslop.Dashes", self.DASH), (1, 19, "Unslop.Dashes", self.DASH + " [scanner only]")],
        )
        # When Vale's col-1 alert genuinely agrees with scanner's col-1 alert, leave it untouched.
        self.assertEqual(
            tool.merge_alerts([(1, 1, "Unslop.Dashes", self.DASH)],
                              [(1, 1, "Unslop.Dashes", self.DASH), (1, 11, "Unslop.Dashes", self.DASH)],
                              ["— A and B &mdash; C."]),
            [(1, 1, "Unslop.Dashes", self.DASH), (1, 11, "Unslop.Dashes", self.DASH + " [scanner only]")],
        )
        # Two col-1 Vale fallbacks consume distinct unmatched entity alerts in order.
        self.assertEqual(
            tool.merge_alerts([(1, 1, "Unslop.Dashes", self.DASH), (1, 1, "Unslop.Dashes", self.DASH)],
                              [(1, 3, "Unslop.Dashes", self.DASH), (1, 19, "Unslop.Dashes", self.DASH)],
                              ["A &mdash; B and C &mdash; D."]),
            [(1, 3, "Unslop.Dashes", self.DASH), (1, 19, "Unslop.Dashes", self.DASH)],
        )
        # Line 2 of 3, even entity column (col 4), and tab footnote shift=1 kill boundary/bit-op mutants.
        self.assertEqual(
            tool.merge_alerts([(2, 1, "Unslop.Dashes", self.DASH)],
                              [(2, 4, "Unslop.Dashes", self.DASH)],
                              ["intro", "AB &mdash; C", "outro"], [0, 0, 0]),
            [(2, 4, "Unslop.Dashes", self.DASH)],
        )
        self.assertEqual(
            tool.merge_alerts([(2, 2, "Unslop.Dashes", self.DASH)],
                              [(2, 4, "Unslop.Dashes", self.DASH)],
                              ["[^1]: first", "\tA &mdash; B", "outro"], [0, 1, 0]),
            [(2, 4, "Unslop.Dashes", self.DASH)],
        )
        # Line 2 agreeing col-1 alert stays untouched even when another entity sits later on the line.
        self.assertEqual(
            tool.merge_alerts([(2, 1, "Unslop.Dashes", self.DASH)],
                              [(2, 1, "Unslop.Dashes", self.DASH), (2, 11, "Unslop.Dashes", self.DASH)],
                              ["intro", "— A and B &mdash; C.", "outro"]),
            [(2, 1, "Unslop.Dashes", self.DASH), (2, 11, "Unslop.Dashes", self.DASH + " [scanner only]")],
        )
        # A Vale alert past col 1 is never rewritten to an unmatched entity.
        self.assertEqual(
            tool.merge_alerts([(2, 5, "Unslop.Dashes", self.DASH)],
                              [(2, 11, "Unslop.Dashes", self.DASH)],
                              ["intro", "A B C D E &mdash; F.", "outro"]),
            [(2, 5, "Unslop.Dashes", self.DASH)],
        )
        # Already-matched entity column is excluded from unmatched_entities.
        self.assertEqual(
            tool.merge_alerts([(1, 1, "Unslop.Dashes", self.DASH), (1, 2, "Unslop.Dashes", self.DASH)],
                              [(1, 2, "Unslop.Dashes", self.DASH), (1, 11, "Unslop.Dashes", self.DASH)],
                              ["A&mdash;B &mdash; C."]),
            [(1, 2, "Unslop.Dashes", self.DASH), (1, 11, "Unslop.Dashes", self.DASH)],
        )
        # Fewer Vale alerts than scanner alerts does not mark an unmatched non-col-1 Vale alert [Vale only].
        self.assertEqual(
            tool.merge_alerts([(1, 5, "Unslop.Dashes", self.DASH)],
                              [(1, 3, "Unslop.Dashes", self.DASH), (1, 19, "Unslop.Dashes", self.DASH)],
                              ["A B C D E F."]),
            [(1, 3, "Unslop.Dashes", self.DASH + " [scanner only]"), (1, 5, "Unslop.Dashes", self.DASH)],
        )
        # Unsorted scanned_alerts still rewrite Vale's col-1 fallback to the earliest entity column.
        self.assertEqual(
            tool.merge_alerts([(1, 1, "Unslop.Dashes", self.DASH)],
                              [(1, 19, "Unslop.Dashes", self.DASH), (1, 3, "Unslop.Dashes", self.DASH)],
                              ["A &mdash; B and C &mdash; D."]),
            [(1, 3, "Unslop.Dashes", self.DASH), (1, 19, "Unslop.Dashes", self.DASH + " [scanner only]")],
        )


@unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
class BlockQuoteMaskTests(unittest.TestCase):
    def test_quoted_lines_and_lazy_continuations_are_blanked(self):
        text = "Intro — dash.\n\n> 2026-12-18 02:40:11 - INFO - started\n> ERROR - cache miss\nlazy - line\n\nAfter."
        self.assertEqual(tool.mask_block_quotes(text).splitlines(),
                         ["Intro — dash.", "", "", "", "", "", "After."])

    def test_quotes_inside_fences_are_left_alone(self):
        text = "```\n> not a quote\n```\n"
        self.assertEqual(tool.mask_block_quotes(text), text)

    def test_an_indented_quote_is_blanked(self):
        text = "Body.\n\n  > log - INFO - x\n   > more - log\n"
        self.assertEqual(tool.mask_block_quotes(text).splitlines(), ["Body.", "", "", ""])

    def test_github_alert_blocks_are_the_authors_text(self):
        for marker in ("[!NOTE]", "[!TIP]", "[!IMPORTANT]", "[!WARNING]", "[!CAUTION]", "[!note]"):
            text = f"> {marker}\n> This change — breaks old configs.\n\n> A quoted log - INFO - x\n"
            self.assertEqual(tool.mask_block_quotes(text).splitlines(),
                             [f"> {marker}", "> This change — breaks old configs.", "", ""], marker)
        text = "> Quoted.\n> [!NOTE]\n> Still a quote — x.\n"
        self.assertEqual(tool.mask_block_quotes(text).splitlines(), ["", "", ""])
        # Text after the marker makes it an ordinary quote on GitHub.
        text = "> [!NOTE] see the log\n> 02:40:11 - INFO - x\n"
        self.assertEqual(tool.mask_block_quotes(text).splitlines(), ["", ""])

    def test_a_marker_line_alone_splits_a_quote_and_ends_lazy_continuation(self):
        text = "> [!NOTE]\n> First — part.\n>\n> Second — part.\n\n> Log - x\n>\nAfter - it.\n"
        self.assertEqual(tool.mask_block_quotes(text).splitlines(),
                         ["> [!NOTE]", "> First — part.", ">", "> Second — part.", "", "", ">", "After - it."])

    def test_conflict_markers_in_a_footnotes_later_paragraph_are_left_alone(self):
        for indent in ("    ", "\t"):
            text = "[^1]: First line.\n\n" + "".join(indent + line + "\n" for line in (
                "<<<<<<< HEAD", "> Ours", "=======", "> Theirs", ">>>>>>> topic", "After it.", "> log - x", "lazy - line"))
            expected = text.splitlines()
            for quoted in (3, 5, 8, 9):
                expected[quoted] = ""
            self.assertEqual(tool.mask_block_quotes(text).splitlines(), expected)
        # Outside a footnote the same indent makes a code block, not a quote.
        code = "Body.\n\n    > log - x\n    >>>>>>> example\n"
        self.assertEqual(tool.mask_block_quotes(code), code)

    @ACTIVE_SETTINGS
    @given(st.lists(st.one_of(
        st.sampled_from(["", "<<<<<<< HEAD", "=======", ">>>>>>> topic", "> log - x", "> [!NOTE]", "```", "- item", "Text."]),
        st.text("<>=-#` \ta", max_size=12)), max_size=8))
    @example([">>>>>>> topic", "After it."])
    @example(["> log - x", "=======", "After it."])
    def test_a_footnotes_later_text_is_masked_like_the_same_text_outside_one(self, lines):
        def indent(rows):
            return ["    " + row if row else row for row in rows]
        outside = tool.mask_block_quotes("\n".join(["First line.", "", *lines])).split("\n")
        inside = tool.mask_block_quotes("\n".join(["[^1]: First line.", "", *indent(lines)])).split("\n")
        self.assertEqual(inside[2:], indent(outside[2:]))


@unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
class StubbedValeTests(unittest.TestCase):
    """The runner's own logic with Vale replaced, so CI covers it."""

    def test_vale_line_numbers_get_the_group_offset(self):
        text, first = _deep_block(450)
        seen = []

        def fake_run_vale(binary, files, cwd):
            files = [name for name in files if name.endswith(".block")]
            seen.extend(Path(name).read_text(encoding="utf-8") for name in files)
            return [(files[-1], 3, 5, "Unslop.Dashes", "unslop 13: dash.")]

        with mock.patch.object(tool, "run_vale", fake_run_vale):
            alerts = tool.lint_documents("vale", {"t.md": (text, None)}, scan=False)
        self.assertEqual(alerts, [("t.md", first + 1, 5, "Unslop.Dashes", "unslop 13: dash.")])
        self.assertLess(len(seen[-1].splitlines()), 10)

    def test_vale_alerts_in_unchanged_paragraphs_are_dropped(self):
        text = "Old — dash.\n\nNew line.\n"

        def fake_run_vale(binary, files, cwd):
            files = [name for name in files if name.endswith(".block")]
            return [(files[0], 1, 5, "Unslop.Dashes", "unslop 13: dash."),
                    (files[-1], 2, 1, "Unslop.AIWords", "unslop 7: word.")]

        with mock.patch.object(tool, "run_vale", fake_run_vale):
            alerts = tool.lint_documents("vale", {"t.md": (text, {3})}, scan=False)
        self.assertEqual(alerts, [("t.md", 3, 1, "Unslop.AIWords", "unslop 7: word.")])

    def test_an_alert_is_kept_when_another_line_of_its_paragraph_changed(self):
        # Vale puts a phrase that wraps ("serves" / "as the index") on the line
        # it starts; only the second line changed.
        text = "Intro.\n\nThis file serves\nas the index.\n\n- Item one serves\n- Item two.\n"

        def fake_run_vale(binary, files, cwd):
            files = [name for name in files if name.endswith(".block")]
            return [(files[0], 2, 11, "Unslop.ServesAs", "unslop 23: phrase."),
                    (files[-1], 2, 3, "Unslop.ServesAs", "unslop 23: phrase.")]  # line 6, its own item

        with mock.patch.object(tool, "run_vale", fake_run_vale):
            alerts = tool.lint_documents("vale", {"t.md": (text, {4, 7})}, scan=False)
        self.assertEqual(alerts, [("t.md", 3, 11, "Unslop.ServesAs", "unslop 23: phrase.")])

    def test_the_scanner_reports_the_whole_changed_paragraph(self):
        lines = tool.split_lines("Old — dash.\nNew line.\n\nOther — dash.\n- Item — dash.\n- New item.\n")
        wanted = tool.get_paragraph_lines(lines, {2, 6})
        self.assertEqual(wanted, {1, 2, 6})
        self.assertEqual([alert[0] for alert in tool.scan_lines(lines, wanted)], [1])

    def test_a_marker_line_alone_ends_a_paragraph_in_a_quote(self):
        for gap in (">", "> ", ">  ", "> >", "  >"):
            text = f"> Old note — stale.\n{gap}\n> Second quote paragraph is plain.\n"
            lines = tool.split_lines(text)
            self.assertEqual(tool.get_runs(lines, tool.get_prose_mask(lines)), [[1], [3]], repr(gap))
            self.assertEqual(tool.get_paragraph_lines(lines, {3}), {3}, repr(gap))
            with mock.patch.object(tool, "run_vale", return_value=[]):
                self.assertEqual(tool.lint_documents("vale", {"t.md": (text, {3})}), [], repr(gap))
        lines = tool.split_lines("> One — a.\n> two.\n")
        self.assertEqual(tool.get_paragraph_lines(lines, {2}), {1, 2})

    def test_a_line_under_a_table_row_does_not_join_the_row(self):
        lines = tool.split_lines("| a | b |\n|---|---|\n| c | changed |\nOld — dash.\n")
        self.assertEqual(tool.get_runs(lines, tool.get_prose_mask(lines)), [[1], [3], [4]])
        self.assertEqual(tool.get_paragraph_lines(lines, {3}), {3})
        with mock.patch.object(tool, "run_vale", return_value=[]):
            self.assertEqual(tool.lint_documents("vale", {"t.md": ("\n".join(lines) + "\n", {3})}), [])

    def test_a_heading_does_not_join_the_paragraph_under_it(self):
        lines = tool.split_lines("## Heading — old\nChanged line.\nMore — old.\n")
        self.assertEqual(tool.get_runs(lines, tool.get_prose_mask(lines)), [[1], [2, 3]])
        self.assertEqual(tool.get_paragraph_lines(lines, {2}), {2, 3})
        self.assertEqual([alert[0] for alert in tool.scan_lines(lines, {2, 3})], [3])

    def test_changed_mode_fails_when_vale_drops_the_only_alert(self):
        text, first = _deep_block(200, dash_line="Beta, terse, sparsely attributed")
        root = _make_repo(self, {"docs/deep.md": text})
        Path(root, "docs/deep.md").write_text(text.replace("Beta, terse", "Beta - terse"), encoding="utf-8")
        out = io.StringIO()
        with mock.patch.object(tool, "get_vale_binary", return_value="vale"), \
                mock.patch.object(tool, "run_vale", return_value=[]), \
                redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(["--changed", "HEAD", "--repo", root]), 1)
        # Line first + 2 is an old dash in the same paragraph, so it is reported too.
        self.assertEqual(out.getvalue().splitlines(),
                         [f"docs/deep.md:{first + 1}:39: Unslop.Dashes (unslop 13): dash used as punctuation; "
                          "use a period or a comma. [scanner only]",
                          f"docs/deep.md:{first + 2}:10: Unslop.Dashes (unslop 13): dash used as punctuation; "
                          "use a period or a comma. [scanner only]"])

    def test_text_mode_reports_a_dash_only_the_scanner_finds(self):
        with mock.patch.object(tool, "get_vale_binary", return_value="vale"), \
                mock.patch.object(tool, "run_vale", return_value=[]):
            alerts = tool.check_text("A paragraph - with a dash.\n", "body.md")
        self.assertEqual(alerts, [("body.md", 1, 13, "Unslop.Dashes",
                                   tool.SCANNER_MESSAGES["Unslop.Dashes"] + " [scanner only]")])

    def test_line_numbers_ignore_form_feeds_and_other_line_breaks(self):
        for mark in ("\f", "\v", "\x1c", "\x85", "\u2028", "\u2029", "\r"):
            text = f"Intro {mark} text.\n\nSecond.\nThird — dash.\n"
            seen = []

            def fake_run_vale(binary, files, cwd, seen=seen):
                seen.extend(Path(name).read_bytes().decode("utf-8") for name in files)
                return []

            with mock.patch.object(tool, "run_vale", fake_run_vale):
                alerts = tool.lint_documents("vale", {"t.md": (text, None)})
            self.assertEqual([alert[1] for alert in alerts], [4], repr(mark))
            self.assertNotIn(mark, "".join(seen), repr(mark))
        diff = "diff --git a/f.md b/f.md\n+++ b/f.md\n@@ -0,0 +1,3 @@\n+a\fb\n+c\u2028d\r\n+e\n"
        self.assertEqual(tool.parse_added_lines(diff), {"f.md": {1, 2, 3}})

    def test_unchanged_heading_above_changed_line_is_dropped(self):
        # #3451 (J12): an alert on an unchanged heading in the same group is dropped.
        text = "# The plan is crucial\nThe plan is plain.\n"

        def fake_run_vale(binary, files, cwd):
            return [(files[0], 2, 15, "Unslop.AIWords", "unslop 7: AI word 'crucial'.")]

        with mock.patch.object(tool, "run_vale", fake_run_vale):
            self.assertEqual(tool.lint_documents("vale", {"t.md": (text, {2})}), [])

    def test_text_mode_skips_quoted_logs(self):
        body = "A plain body.\n\n> 2026-12-18 02:40:11 - INFO - importer started\n> ERROR - cache miss\n"
        with mock.patch.object(tool, "get_vale_binary", return_value="vale"), \
                mock.patch.object(tool, "run_vale", return_value=[]):
            self.assertEqual(tool.check_text(body, "body.md"), [])


class ValeBinaryTests(unittest.TestCase):
    def test_a_binary_that_only_claims_the_pinned_version_is_refused_unrun(self):
        with tempfile.TemporaryDirectory() as scratch:
            marker = Path(scratch) / "ran"
            fake = Path(scratch) / "vale"
            fake.write_text(f"#!/bin/sh\ntouch '{marker}'\necho 'vale version {tool.VALE_VERSION}'\n",
                            encoding="utf-8")
            fake.chmod(0o755)
            with mock.patch.dict(os.environ, {"AA2_VALE_BIN": str(fake)}):
                with self.assertRaises(tool.CheckError):
                    tool.get_vale_binary()
            self.assertFalse(marker.exists())

    def test_a_machine_without_a_pinned_build_is_refused_unrun(self):
        with tempfile.TemporaryDirectory() as scratch:
            marker = Path(scratch) / "ran"
            fake = Path(scratch) / "vale"
            fake.write_text(f"#!/bin/sh\ntouch '{marker}'\n", encoding="utf-8")
            fake.chmod(0o755)
            with mock.patch.dict(os.environ, {"AA2_VALE_BIN": str(fake)}), \
                    mock.patch.object(tool.platform, "machine", return_value="riscv64"):
                with self.assertRaisesRegex(tool.CheckError, "no pinned Vale"):
                    tool.get_vale_binary()
            self.assertFalse(marker.exists())

    def test_missing_binary_is_an_error(self):
        with mock.patch.dict(os.environ, {"AA2_VALE_BIN": os.path.join(tempfile.gettempdir(), "no-such-vale")}):
            with self.assertRaises(tool.CheckError):
                tool.get_vale_binary()

    def test_vale_exiting_nonzero_is_an_error_not_an_empty_result(self):
        # The Python interpreter rejects Vale's flags and exits 2, as a broken Vale would.
        with tempfile.TemporaryDirectory() as scratch:
            page = Path(scratch) / "a.md"
            page.write_text("A — b.\n", encoding="utf-8")
            with self.assertRaises(tool.CheckError):
                tool.run_vale(sys.executable, [str(page)], scratch)

    def test_a_binary_that_differs_only_after_its_first_mebibyte_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            good, bad = Path(scratch) / "good", Path(scratch) / "bad"
            body = b"\0" * (1 << 20) + b"tail"
            good.write_bytes(body)
            bad.write_bytes(body[:-1] + b"X")
            self.assertEqual(tool.get_file_sha256(good), hashlib.sha256(body).hexdigest())
            pins = {"x86_64": tool.get_file_sha256(good)}
            with mock.patch.object(tool, "VALE_BINARY_SHA256", pins), \
                    mock.patch.object(tool.platform, "machine", return_value="x86_64"):
                with mock.patch.dict(os.environ, {"AA2_VALE_BIN": str(bad)}):
                    with self.assertRaisesRegex(tool.CheckError, "not the pinned"):
                        tool.get_vale_binary()
                with mock.patch.dict(os.environ, {"AA2_VALE_BIN": str(good)}):
                    self.assertEqual(tool.get_vale_binary(), good)

    def test_sha256_diff_only_after_first_8_hex_digits_is_refused(self):
        # #3451 (J4): full 64-hex-digit comparison, not a prefix match.
        with tempfile.TemporaryDirectory() as scratch:
            binary = Path(scratch) / "vale"
            binary.write_bytes(b"fake-vale-binary")
            actual = tool.get_file_sha256(binary)
            bad_pin = actual[:-1] + ("0" if actual[-1] != "0" else "1")
            self.assertEqual(actual[:8], bad_pin[:8])
            with mock.patch.object(tool, "VALE_BINARY_SHA256", {"x86_64": bad_pin}), \
                    mock.patch.object(tool.platform, "machine", return_value="x86_64"), \
                    mock.patch.dict(os.environ, {"AA2_VALE_BIN": str(binary)}):
                with self.assertRaisesRegex(tool.CheckError, "not the pinned"):
                    tool.get_vale_binary()

    def test_markdown_wheels_require_exact_pinned_sha256(self):
        with tempfile.TemporaryDirectory() as scratch:
            home = Path(scratch)
            with mock.patch.dict(os.environ, {"AA2_VALE_HOME": str(home)}):
                with self.assertRaisesRegex(tool.CheckError, "not installed"):
                    tool.get_markdown_wheels()
            py_dir = home / "python"
            py_dir.mkdir()
            pins = []
            for name, _ in tool.MARKDOWN_IT_WHEELS:
                wheel = py_dir / name
                wheel.write_bytes(f"wheel:{name}".encode("utf-8"))
                pins.append((name, tool.get_file_sha256(wheel)))
            with mock.patch.dict(os.environ, {"AA2_VALE_HOME": str(home)}), \
                    mock.patch.object(tool, "MARKDOWN_IT_WHEELS", tuple(pins)):
                self.assertEqual(len(tool.get_markdown_wheels()), len(pins))
            # Flip the last hex digit of the first wheel's pin: must be refused.
            first_name, first_sha = pins[0]
            bad_sha = first_sha[:-1] + ("0" if first_sha[-1] != "0" else "1")
            bad_pins = ((first_name, bad_sha),) + tuple(pins[1:])
            with mock.patch.dict(os.environ, {"AA2_VALE_HOME": str(home)}), \
                    mock.patch.object(tool, "MARKDOWN_IT_WHEELS", bad_pins):
                with self.assertRaisesRegex(tool.CheckError, "not the pinned"):
                    tool.get_markdown_wheels()
                with self.assertRaisesRegex(tool.CheckError, "has sha256"):
                    tool.get_markdown_parser()

    def test_preloaded_wrong_markdown_it_or_mdurl_is_refused(self):
        # L2: cached wrong markdown_it or mdurl in sys.modules is refused with CheckError.
        with tempfile.TemporaryDirectory() as scratch:
            home = Path(scratch)
            py_dir = home / "python"
            py_dir.mkdir()
            pins = []
            for name, _ in tool.MARKDOWN_IT_WHEELS:
                wheel = py_dir / name
                wheel.write_bytes(f"wheel:{name}".encode("utf-8"))
                pins.append((name, tool.get_file_sha256(wheel)))
            fake_mdurl = mock.MagicMock(__file__=str(home / "site" / "mdurl" / "__init__.py"))
            good_mdit = mock.MagicMock(__version__=tool.MARKDOWN_IT_VERSION,
                                       __file__=str(py_dir / pins[0][0] / "markdown_it" / "__init__.py"))
            good_mdurl = mock.MagicMock(__file__=str(py_dir / pins[1][0] / "mdurl" / "__init__.py"))
            bad_ver = mock.MagicMock(__version__="4.2.0",
                                     __file__=str(py_dir / pins[0][0] / "markdown_it" / "__init__.py"))
            bad_path = mock.MagicMock(__version__=tool.MARKDOWN_IT_VERSION,
                                      __file__=str(home / "site" / "markdown_it" / "__init__.py"))
            spoof_path = mock.MagicMock(__version__=tool.MARKDOWN_IT_VERSION,
                                        __file__=str(py_dir / (pins[0][0] + ".evil") / "markdown_it" / "__init__.py"))
            for mdit_mod, mdurl_mod, pattern in (
                (bad_ver, good_mdurl, "not the pinned"),
                (bad_path, good_mdurl, "not the pinned"),
                (spoof_path, good_mdurl, "not the pinned"),
                (good_mdit, fake_mdurl, "loaded mdurl"),
            ):
                with mock.patch.dict(os.environ, {"AA2_VALE_HOME": str(home)}), \
                        mock.patch.object(tool, "MARKDOWN_IT_WHEELS", tuple(pins)), \
                        mock.patch.object(tool, "_MARKDOWN_PARSER", None), \
                        mock.patch.dict(sys.modules, {"markdown_it": mdit_mod, "mdurl": mdurl_mod}):
                    with self.assertRaisesRegex(tool.CheckError, pattern):
                        tool.get_markdown_parser()

    def test_sha256_of_a_file(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "f"
            path.write_bytes(b"abc")
            self.assertEqual(tool.get_file_sha256(path),
                             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


class FootnoteTests(unittest.TestCase):
    """Vale 3.32 skips footnote definitions, so they are handed to it as paragraphs."""

    TEXT = ("Body.[^1]\n\n[^note]: A plain note.\n    Lazy line.\n\n    Second paragraph.\n\n"
            "Back in the body.\n    Not a footnote line.\n")

    def test_marker_becomes_letters_and_later_paragraphs_lose_one_indent(self):
        lines, shifts = tool.get_footnotes_as_paragraphs(self.TEXT.splitlines())
        self.assertEqual(lines[2], "FFFFFFF  A plain note.")
        self.assertEqual(lines[3], "Lazy line.")
        self.assertEqual(lines[5], "Second paragraph.")
        self.assertEqual(lines[7:], ["Back in the body.", "    Not a footnote line."])
        self.assertEqual(shifts, [0, 0, 0, 4, 0, 4, 0, 0, 0])

    def test_a_footnote_in_any_container_is_rewritten(self):
        for line in ("> [^1]: A crucial note.", "- [^2]: A crucial item.", "[^3]:Crucially it works.",
                     "  [^4]: A crucial note.", "  > [^5]: A crucial note.", "> - [^6]:A crucial item.",
                     "1. [^7]: A crucial item."):
            rewritten = tool.get_footnotes_as_paragraphs([line])[0][0]
            self.assertNotIn("[^", rewritten, line)
            self.assertEqual(len(rewritten), len(line), line)
            self.assertRegex(rewritten, r"^[\s>\-1.]*F+ (?! *F)", line)
        self.assertEqual(tool.get_footnotes_as_paragraphs(["[^3]:Crucially."])[0], ["FFFF Crucially."])

    def test_later_paragraphs_keep_their_container(self):
        for text, later, shift in (("> [^1]: A plain note.\n>\n>     More crucial text.", "> More crucial text.", 4),
                                   ("> > [^1]: A note.\n> >\n> >     More crucial text.", "> > More crucial text.", 4),
                                   ("- [^2]: An item.\n\n      More crucial text.", "  More crucial text.", 4),
                                   ("1. [^2]: An item.\n\n       More crucial text.", "   More crucial text.", 4),
                                   ("  [^4]: A note.\n\n      More crucial text.", "  More crucial text.", 4)):
            lines, shifts = tool.get_footnotes_as_paragraphs(text.split("\n"))
            self.assertEqual((lines[2], shifts[2]), (later, shift), text)
        lines, shifts = tool.get_footnotes_as_paragraphs("> [^1]: A note.\n>\n> Not indented.".split("\n"))
        self.assertEqual((lines[2], shifts[2]), ("> Not indented.", 0))
        self.assertEqual(tool.get_footnotes_as_paragraphs(["Text [^1]: not a definition."])[0],
                         ["Text [^1]: not a definition."])

    @unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
    def test_vale_sees_the_rewritten_footnote_and_columns_are_given_back(self):
        seen = []

        def fake_run_vale(binary, files, cwd):
            seen.extend(Path(name).read_text(encoding="utf-8") for name in files)
            return [(files[0], 2, 3, "Unslop.AIWords", "unslop 7: word.")]

        with mock.patch.object(tool, "run_vale", fake_run_vale):
            alerts = tool.lint_documents("vale", {"t.md": (self.TEXT, {6})}, scan=False)
        self.assertIn("\nSecond paragraph.", seen[0])
        self.assertNotIn("[^note]", "".join(seen))
        self.assertEqual(alerts, [("t.md", 6, 7, "Unslop.AIWords", "unslop 7: word.")])


class ChangedPathTests(unittest.TestCase):
    def test_c_quoted_paths_are_unquoted(self):
        self.assertEqual(tool.get_unquoted_path('"b/a \\"q\\".md"'), 'b/a "q".md')
        self.assertEqual(tool.get_unquoted_path('"b/t\\tx\\\\y\\303\\251.md"'), "b/t\tx\\yé.md")
        self.assertEqual(tool.get_unquoted_path("b/plain.md"), "b/plain.md")
        with self.assertRaises(tool.CheckError):
            tool.get_unquoted_path('"b/bad\\q.md"')

    def test_quoted_header_gives_the_real_path(self):
        diff = 'diff --git "a/a \\"q\\".md" "b/a \\"q\\".md"\n+++ "b/a \\"q\\".md"\n@@ -1 +1 @@\n+x\n'
        self.assertEqual(tool.parse_added_lines(diff), {'a "q".md': {1}})

    def _run_changed(self, root):
        out = io.StringIO()
        with mock.patch.object(tool, "get_vale_binary", return_value="vale"), \
                mock.patch.object(tool, "run_vale", return_value=[]), \
                redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = tool.main(["--changed", "HEAD", "--repo", root])
        return code, out.getvalue()

    @unittest.skipIf(os.name == "nt", "Windows file names cannot hold a double quote")
    @unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
    def test_a_file_name_with_a_quote_is_checked(self):
        root = _make_repo(self, {'a "q".md': "Plain.\n"})
        Path(root, 'a "q".md').write_text("Plain — dash.\n", encoding="utf-8")
        code, out = self._run_changed(root)
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith('a "q".md:1:7: Unslop.Dashes'), out)

    @unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
    def test_mixed_and_upper_case_extensions_are_checked(self):
        root = _make_repo(self, {"NOTE.Md": "Plain.\n", "docs/X.MD": "Plain.\n"})
        Path(root, "NOTE.Md").write_text("Plain — dash.\n", encoding="utf-8")
        Path(root, "docs/X.MD").write_text("Plain — dash.\n", encoding="utf-8")
        self.assertEqual(tool.get_changed_lines(root, "HEAD"), {"NOTE.Md": {1}, "docs/X.MD": {1}})
        code, out = self._run_changed(root)
        self.assertEqual((code, [line.split(":")[0] for line in out.splitlines()]), (1, ["NOTE.Md", "docs/X.MD"]))

    @unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
    def test_untracked_markdown_is_checked_and_ignored_markdown_is_not(self):
        root = _make_repo(self, {"a.md": "Plain.\n", "README.md": "Base.\n", ".gitignore": "ignored.md\n"})
        Path(root, "new.md").write_text("Line one.\nNew — dash.\n", encoding="utf-8")
        Path(root, "ignored.md").write_text("Ignored — dash.\n", encoding="utf-8")
        Path(root, "README_CN.md").write_text("Translated — dash.\n", encoding="utf-8")
        Path(root, "docs").mkdir()
        Path(root, "docs/ship-it.md").write_text("Ship — it.\n", encoding="utf-8")
        self.assertEqual(tool.get_changed_lines(root, "HEAD"), {"new.md": None, "docs/ship-it.md": None})
        code, out = self._run_changed(root)
        self.assertEqual((code, [line.split(":")[:2] for line in out.splitlines()]),
                         (1, [["docs/ship-it.md", "1"], ["new.md", "2"]]))

    def test_a_language_suffix_without_its_base_is_checked(self):
        root = _make_repo(self, {"notes-es.md": "Plain.\n", "guide.md": "Base.\n", "guide-JA.md": "Alt.\n",
                                 "ship.md": "Base.\n", "ship-it.md": "Plain.\n"})
        for name in ("notes-es.md", "guide-JA.md", "ship-it.md"):
            Path(root, name).write_text("Plain — dash.\n", encoding="utf-8")
        self.assertEqual(tool.get_changed_lines(root, "HEAD"), {"notes-es.md": {1}, "ship-it.md": {1}})

    @unittest.skipUnless(MARKDOWN_IT, "pinned markdown-it-py is not installed (tools/vale/install.sh)")
    def test_a_form_feed_or_lone_cr_does_not_move_line_numbers(self):
        root = _make_repo(self, {"a.md": "One \f page.\n\nPlain.\n"})
        Path(root, "a.md").write_bytes("One \f page.\nTwo \r cr.\nThree — dash.\n\nPlain.\n".encode("utf-8"))
        self.assertEqual(tool.get_changed_lines(root, "HEAD"), {"a.md": {2, 3}})
        code, out = self._run_changed(root)
        self.assertEqual((code, [line.split(":")[:2] for line in out.splitlines()]), (1, [["a.md", "3"]]))

    @unittest.skipIf(os.name == "nt", "needs a symlink")
    def test_a_changed_path_that_is_not_a_file_is_exit_2(self):
        root = _make_repo(self, {"a.md": "Plain.\n"})
        os.symlink("no-such-target.md", Path(root, "link.md"))
        _git(root, "add", "link.md")
        code, out = self._run_changed(root)
        self.assertEqual((code, out), (2, ""))


@unittest.skipUnless(INSTALL_SCRIPT_RUNS, "install.sh needs bash, tar and sha256sum")
class InstallScriptTests(unittest.TestCase):
    """tools/vale/install.sh, offline: uname and curl are faked on PATH.

    A copy of the script gets test pins in place of the real ones, so a
    small fake release exercises every branch. Its other lines are the real
    script's, so a change to them reaches these tests.
    """

    BINARY = b"#!/bin/sh\necho fake vale\n"
    MDIT_WHEEL = b"fake-markdown-it-py-wheel"
    MDURL_WHEEL = b"fake-mdurl-wheel"

    def setUp(self):
        self.scratch = tempfile.mkdtemp(prefix="vale-install-test.")
        self.addCleanup(shutil.rmtree, self.scratch, ignore_errors=True)
        root = Path(self.scratch)
        self.home = root / "home"
        self.curl_log = root / "curl.log"
        tools = root / "bin"
        tools.mkdir()
        (tools / "uname").write_text('#!/bin/sh\n[ "$1" = -s ] && echo Linux || echo "$FAKE_ARCH"\n',
                                     encoding="utf-8")
        (tools / "curl").write_text(
            '#!/bin/sh\necho "$@" >> "$CURL_LOG"\n'
            'while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; url=$1; shift; done\n'
            'case "$url" in\n'
            '  *.tar.gz) src="$FAKE_TARBALL" ;;\n'
            '  *markdown_it_py*) src="$FAKE_MDIT_WHL" ;;\n'
            '  *mdurl*) src="$FAKE_MDURL_WHL" ;;\n'
            '  *) exit 22 ;;\n'
            'esac\n'
            '[ -f "$src" ] || exit 22\ncat "$src" > "$out"\n', encoding="utf-8")
        for tool_file in tools.iterdir():
            tool_file.chmod(0o755)
        self.path = f"{tools}{os.pathsep}{os.environ.get('PATH', '')}"
        self.tarball = root / "release.tar.gz"
        source = root / "vale"
        source.write_bytes(self.BINARY)
        with tarfile.open(self.tarball, "w:gz") as archive:
            archive.add(source, arcname="vale")
        source.unlink()
        self.mdit_whl = root / "markdown_it.whl"
        self.mdit_whl.write_bytes(self.MDIT_WHEEL)
        self.mdurl_whl = root / "mdurl.whl"
        self.mdurl_whl.write_bytes(self.MDURL_WHEEL)

    def _script(self, tarball_sha, binary_sha, mdit_sha=None, mdurl_sha=None):
        mdit_sha = mdit_sha or hashlib.sha256(self.MDIT_WHEEL).hexdigest()
        mdurl_sha = mdurl_sha or hashlib.sha256(self.MDURL_WHEEL).hexdigest()
        text = (REPO / "tools" / "vale" / "install.sh").read_text(encoding="utf-8")
        text, tarball_pins = re.subn(r"(?<![A-Z_])SHA256=[0-9a-f]{64}", f"SHA256={tarball_sha}", text)
        text, binary_pins = re.subn(r"BIN_SHA256=[0-9a-f]{64}", f"BIN_SHA256={binary_sha}", text)
        text, mdit_pins = re.subn(r"MARKDOWN_IT_SHA256=[0-9a-f]{64}", f"MARKDOWN_IT_SHA256={mdit_sha}", text)
        text, mdurl_pins = re.subn(r"MDURL_SHA256=[0-9a-f]{64}", f"MDURL_SHA256={mdurl_sha}", text)
        self.assertEqual((tarball_pins, binary_pins, mdit_pins, mdurl_pins), (2, 2, 1, 1))
        script = Path(self.scratch) / "install.sh"
        script.write_text(text, encoding="utf-8")
        return script

    def _run(self, script, arch="x86_64"):
        environment = dict(GIT_ENV, PATH=self.path, FAKE_ARCH=arch, FAKE_TARBALL=str(self.tarball),
                           FAKE_MDIT_WHL=str(self.mdit_whl), FAKE_MDURL_WHL=str(self.mdurl_whl),
                           CURL_LOG=str(self.curl_log), AA2_VALE_HOME=str(self.home), HOME=self.scratch)
        return subprocess.run(["bash", str(script)], env=environment, capture_output=True, text=True)

    def _good(self):
        return self._script(tool.get_file_sha256(self.tarball), hashlib.sha256(self.BINARY).hexdigest())

    def _curl_calls(self):
        return len(self.curl_log.read_text().splitlines()) if self.curl_log.exists() else 0

    def _installed(self):
        return self.home / tool.VALE_VERSION / "vale"

    def _installed_wheel(self, index=0):
        return self.home / "python" / tool.MARKDOWN_IT_WHEELS[index][0]

    def _leftovers(self):
        return sorted(path.name for path in self.home.glob(".install.*")) if self.home.exists() else []

    def test_fresh_install_then_reuse_without_download(self):
        script = self._good()
        first = self._run(script)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(self._installed().read_bytes(), self.BINARY)
        self.assertEqual(self._installed_wheel(0).read_bytes(), self.MDIT_WHEEL)
        self.assertEqual(self._installed_wheel(1).read_bytes(), self.MDURL_WHEEL)
        second = self._run(script)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("already installed", second.stdout)
        self.assertEqual(self._curl_calls(), 3)
        self.assertEqual(self._leftovers(), [])

    def test_a_planted_binary_with_another_hash_is_replaced(self):
        self._installed().parent.mkdir(parents=True)
        self._installed().write_bytes(b"#!/bin/sh\necho vale version 3.32.0\n")
        result = self._run(self._good())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self._curl_calls(), 3)
        self.assertEqual(self._installed().read_bytes(), self.BINARY)

    def test_a_planted_wheel_with_another_hash_is_replaced(self):
        # M1 / S14: an existing wheel whose sha256 does not match the pin is redownloaded.
        self._installed().parent.mkdir(parents=True)
        self._installed().write_bytes(self.BINARY)
        self._installed_wheel(0).parent.mkdir(parents=True)
        self._installed_wheel(0).write_bytes(b"corrupt-markdown-it-wheel")
        self._installed_wheel(1).write_bytes(b"corrupt-mdurl-wheel")
        result = self._run(self._good())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self._curl_calls(), 2)
        self.assertEqual(self._installed_wheel(0).read_bytes(), self.MDIT_WHEEL)
        self.assertEqual(self._installed_wheel(1).read_bytes(), self.MDURL_WHEEL)

    def test_a_wheel_with_the_wrong_hash_is_refused_and_leaves_nothing(self):
        result = self._run(self._script(tool.get_file_sha256(self.tarball),
                                        hashlib.sha256(self.BINARY).hexdigest(), mdit_sha="0" * 64))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self._installed_wheel(0).exists())
        self.assertEqual(self._leftovers(), [])

    def test_a_download_with_the_wrong_hash_is_refused_and_leaves_nothing(self):
        result = self._run(self._script("0" * 64, hashlib.sha256(self.BINARY).hexdigest()))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self._installed().exists())
        self.assertEqual(self._leftovers(), [])

    def test_a_binary_with_the_wrong_hash_inside_a_good_download_is_refused(self):
        result = self._run(self._script(tool.get_file_sha256(self.tarball), "0" * 64))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._curl_calls(), 1)
        self.assertFalse(self._installed().exists())
        self.assertEqual(self._leftovers(), [])

    def test_a_machine_without_a_pinned_build_is_exit_2_before_any_download(self):
        result = self._run(self._good(), arch="riscv64")
        self.assertEqual(result.returncode, 2)
        self.assertIn("no pinned Vale build", result.stderr)
        self.assertEqual(self._curl_calls(), 0)
        self.assertFalse(self.home.exists())

    def test_the_real_pins_refuse_the_fake_release(self):
        result = self._run(REPO / "tools" / "vale" / "install.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self._installed().exists())

    @unittest.skipUnless(X86_64_VALE, "needs the pinned x86_64 Vale")
    def test_the_real_pins_reuse_the_real_binary(self):
        self._installed().parent.mkdir(parents=True)
        shutil.copyfile(VALE, self._installed())
        self._installed_wheel(0).parent.mkdir(parents=True)
        for index, wheel_path in enumerate(MARKDOWN_IT):
            shutil.copyfile(wheel_path, self._installed_wheel(index))
        result = self._run(REPO / "tools" / "vale" / "install.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self._curl_calls(), 0)


def _rules():
    return sorted(path.stem for path in STYLE.glob("*.yml"))


# One line per Vale token or exception: (text, expected rules), linted by Vale alone.
VALE_TOKEN_CASES = [
    ("Additionally, tags load.", ["AIWords"]), ("A crucial step.", ["AIWords"]),
    ("Crucially, it loads.", ["AIWords"]), ("We delve in.", ["AIWords"]), ("It delves in.", ["AIWords"]),
    ("It delved in.", ["AIWords"]), ("Delving in.", ["AIWords"]), ("It will enhance tags.", ["AIWords"]),
    ("It enhances tags.", ["AIWords"]), ("Tags enhanced.", ["AIWords"]), ("Enhancing tags.", ["AIWords"]),
    ("Foster reuse.", ["AIWords"]), ("It fosters reuse.", ["AIWords"]), ("It fostered reuse.", ["AIWords"]),
    ("Fostering reuse.", ["AIWords"]), ("The landscape changed.", ["AIWords"]),
    ("The landscapes changed.", ["AIWords"]), ("A pivotal fix.", ["AIWords"]), ("We showcase it.", ["AIWords"]),
    ("It showcases tags.", ["AIWords"]), ("It showcased tags.", ["AIWords"]), ("Showcasing tags.", ["AIWords"]),
    ("A testament to care.", ["AIWords"]), ("The vibrant palette.", ["AIWords"]),
    ("It underscores the risk.", ["AIWords"]), ("This underscored how it fails.", ["AIWords"]),
    ("The Vibrant tag, an enhancement label, an underscore character.", []),
    ("It serves as the index.", ["ServesAs"]), ("They serve as the index.", ["ServesAs"]),
    ("It served as the index.", ["ServesAs"]), ("Serving as the index.", ["ServesAs"]),
    ("It stands as the record.", ["ServesAs"]), ("They stand as the record.", ["ServesAs"]),
    ("It boasts a seed.", ["ServesAs"]), ("The new design features a cache.", []),
    ("It is not just faster, but smaller.", ["NotJust"]), ("It is not only fast but small.", ["NotJust"]),
    ("It is not merely a rename but a rewrite.", ["NotJust"]),
    ('Rule 12 is "Verify Functionality, Not Just Return Values" (every piece, but tests first).', []),
    ("The build failed — the cache.", ["Dashes"]), ("The build failed – the cache.", ["Dashes"]),
    ("The build failed -- the cache.", ["Dashes"]), ("The build - the cache.", ["Dashes"]),
    ("After `make` - the cache.", ["Dashes"]), ("Engine (v2) - the engine.", ["Dashes"]),
    ("Runs take 30–60 s.", []), ("It is 5 - 3.", ["Dashes"]), ("It is `5 - 3`.", []),
    ("## Step 1 - install", ["Dashes"]), ("Phase 2 - the plan.", ["Dashes"]),
    ("Engine: v2 - the engine.", ["Dashes"]), ('He said "go" - then.', ["Dashes"]),
    ("He said “go” - then.", ["CurlyQuotes", "CurlyQuotes", "Dashes"]), ("Alpha  -  beta.", ["Dashes"]),
    ("Alpha\t-\tbeta.", ["Dashes"]), ("Take a - the best.", ["Dashes"]),
    ("It is x - 1, x - y, and (a - b).", ["Dashes"] * 3), ("Run it with -v, -1, (-3) and = -5.", []),
    ("Use a = - b, and x + - y.", ["Dashes"] * 2), ("It is x - y = z.", ["Dashes"]), ("It is n - 1)", ["Dashes"]),
    ("The plan \u2010 then.", ["Dashes"]), ("The plan \u2011 then.", ["Dashes"]), ("The plan \ufe63 then.", ["Dashes"]),
    ("The plan \uff0d then.", ["Dashes"]), ("A well\u2010known, non\u2011breaking, a\ufe63b, a\uff0db word.", []),
    ("We shipped in 2024 - i.e. the old base.", ["Dashes", "Latin"]), ("Option B - I'm not sure.", ["Dashes"]),
    ("The plan ― then.", ["Dashes"]), ("The plan⸺then.", ["Dashes"]), ("The plan⸻then.", ["Dashes"]),
    ("The plan ﹘ then.", ["Dashes"]), ("The plan ‒ then.", ["Dashes"]), ("Call 555‒1234.", []),
    ("Pages 1―2.", ["Dashes"]),
    ("Pages A–J, Aug–Sep, p10–p90, Heading1–Heading9, 119–end, P42a–f and Mann–Whitney.", []),
    ("Lines 1–~595 and 3 – 5.", []), ("The deployment—not the build.", ["Dashes"]),
    ("Pages A – J.", ["Dashes"]), ("A word– next.", ["Dashes"]), ("A word –next.", ["Dashes"]),
    ("Pages (–5).", ["Dashes"]), ("Pages x–.", ["Dashes"]), ("Pages 5 – x.", ["Dashes"]),
    ("The importer’s cache.", ["CurlyQuotes"]), ("The “cold” cache.", ["CurlyQuotes", "CurlyQuotes"]),
    ("I hope this helps.", ["Chatbot"]), ("Hope this helps.", ["Chatbot"]), ("Let me know if it fails.", ["Chatbot"]),
    ("Feel free to ask.", ["Chatbot"]), ("Happy to help.", ["Chatbot"]),
    ("Great question.", ["Praise"]), ("Good question.", ["Praise"]), ("Excellent question.", ["Praise"]),
    ("You're absolutely right.", ["Praise"]), ("You are absolutely right.", ["Praise"]),
    ("You’re absolutely right.", ["CurlyQuotes", "Praise"]), ("Excellent point.", ["Praise"]),
    ("Run it in order to load.", ["Filler"]), ("It is important to note that it loads.", ["Filler"]),
    ("It's important to note that it loads.", ["Filler"]), ("It is worth noting that it loads.", ["Filler"]),
    ("It's worth noting that it loads.", ["Filler"]), ("It should be noted that it loads.", ["Filler"]),
    ("Needless to say, it loads.", ["Filler"]), ("At the end of the day, it loads.", ["Filler"]),
    ("A substrate.", ["MetaphorNouns"]), ("A wedge.", ["MetaphorNouns"]), ("A nexus.", ["MetaphorNouns"]),
    ("A ratchet.", ["MetaphorNouns"]), ("Two ratchets.", ["MetaphorNouns"]), ("The north star.", ["MetaphorNouns"]),
    ("A flywheel.", ["MetaphorNouns"]), ("Some scaffolding.", ["MetaphorNouns"]),
    ("The test harness, a paradigm, a scaffold arm.", []),
    ("Utilize it.", ["PlainWord"]), ("It utilizes it.", ["PlainWord"]), ("It utilized it.", ["PlainWord"]),
    ("Utilizing it.", ["PlainWord"]), ("Utilise it.", ["PlainWord"]), ("It utilises it.", ["PlainWord"]),
    ("It utilised it.", ["PlainWord"]), ("Utilising it.", ["PlainWord"]), ("It leverages it.", ["PlainWord"]),
    ("It leveraged it.", ["PlainWord"]), ("Leveraging it.", ["PlainWord"]), ("We leverage the cache.", ["PlainWord"]),
    ("We leverage it daily.", ["PlainWord"]), ("We leverage them daily.", ["PlainWord"]),
    ("Equal leverage on the crossover.", []),
    ("Open Setup → Script.", ["Arrows"]), ("A ← B.", ["Arrows"]), ("A ⇒ B.", ["Arrows"]), ("A ⇐ B.", ["Arrows"]),
    ("A ⟶ B.", ["Arrows"]), ("A ⟵ B.", ["Arrows"]), ("A ⟷ B.", ["Arrows"]), ("A ↔ B.", ["Arrows"]),
    ("A ⇔ B.", ["Arrows"]), ("A ➜ B.", ["Arrows"]), ("A ➔ B.", ["Arrows"]), ("Tags go A -> B.", ["Arrows"]),
    ("Tags go A => B.", ["Arrows"]), ("Tags go A --> B.", ["Arrows"]), ("Tags go A <- B.", ["Arrows"]),
    ("Tags go A <-> B.", ["Arrows"]), ("Tags go A->B.", ["Arrows"]), ("Tags go A<-B.", ["Arrows"]),
    ("Tags go A<->B.", ["Arrows"]), ("Keep x<-1, a <= b and i->1.", []),
]


# One sentence per rule, placed in a footnote definition: (sentence, rule).
FOOTNOTE_CASES = [
    ("A crucial note.", "AIWords"), ("It serves as the index.", "ServesAs"),
    ("It is not just faster, but smaller.", "NotJust"), ("Hope this helps.", "Chatbot"),
    ("Great question.", "Praise"), ("Run it in order to load.", "Filler"), ("A flywheel.", "MetaphorNouns"),
    ("Utilize it.", "PlainWord"), ("The build — the cache.", "Dashes"), ("Open Setup → Script.", "Arrows"),
    ("The importer’s cache.", "CurlyQuotes"),
]


@unittest.skipUnless(VALE, "pinned Vale is not installed (tools/vale/install.sh)")
class ValeCanaryTests(unittest.TestCase):
    def _lint(self, text, changed=None, scan=True):
        return tool.lint_documents(VALE, {"t.md": (text, changed)}, scan=scan)

    def test_each_vale_token_alone(self):
        for text, expected in VALE_TOKEN_CASES:
            alerts = self._lint(text + "\n", scan=False)
            self.assertEqual(sorted(alert[3].split(".")[1] for alert in alerts), sorted(expected), text)

    def test_hit_canary_gives_exactly_one_alert_per_rule(self):
        alerts = self._lint((CANARY / "hits.md").read_text(encoding="utf-8"))
        checks = sorted(alert[3] for alert in alerts)
        self.assertEqual(checks, [f"Unslop.{rule}" for rule in _rules()])

    def test_clean_canary_gives_no_alert(self):
        self.assertEqual(self._lint((CANARY / "clean.md").read_text(encoding="utf-8")), [])

    def test_alexandria_canary_reports_each_check_at_its_source(self):
        canary = CANARY / "alexandria.md"
        alerts = self._lint(canary.read_text(encoding="utf-8"))
        self.assertEqual([a[1:4] for a in alerts], [
            (5, 18, "Alexandria.Consistency"), (7, 10, "Alexandria.Terms"),
            (9, 8, "Alexandria.DoubledWord"), (11, 8, "Alexandria.Redundancy"),
            (13, 11, "Alexandria.Acronyms"), (15, 10, "Vale.Terms"), (17, 7, "Vale.Avoid"),
            (19, 2, "Alexandria.MergeConflictMarkers"), (21, 2, "Alexandria.MergeConflictMarkers"),
            (23, 2, "Alexandria.MergeConflictMarkers"), (25, 12, "Alexandria.OptionalPlurals"),
            (27, 18, "Alexandria.Spacing"), (29, 12, "Alexandria.WeakVerbs"),
            (31, 12, "Alexandria.PlainWords"), (33, 18, "Alexandria.Latin"),
        ])
        for alert in alerts:
            self.assertEqual(tool.format_alert(*alert),
                             f"t.md:{alert[1]}:{alert[2]}: {alert[3]}: {alert[4]}")
        # The config also works on ordinary Markdown outside the grouped runner.
        direct = tool.run_vale(VALE, [str(canary), str(CANARY / "hits.md")], REPO)
        self.assertEqual(sorted(a[3] for a in direct),
                         sorted([a[3] for a in alerts] + [f"Unslop.{rule}" for rule in _rules()]))

    def test_alexandria_terms_and_suggestions(self):
        cases = {
            "Terms": {"take-code identity": "audio-take fingerprint", "take code identity": "audio-take fingerprint",
                      "take code hash": "audio-take fingerprint", "take-code SHA-256": "audio-take fingerprint",
                      "Readalong": "read-along"},
            "Redundancy": {"revert back": "revert", "past history": "history",
                           "end result": "result", "free gift": "gift"},
            "Acronyms": {"ISBN number": "ISBN", "PIN number": "PIN", "RAM memory": "RAM", "URL locator": "URL"},
        }
        for rule, swaps in cases.items():
            text = "\n\n".join(f"Check {word}." for word in swaps)
            alerts = self._lint(text)
            self.assertEqual([a[1:4] for a in alerts],
                             [(i * 2 + 1, 7, f"Alexandria.{rule}") for i in range(len(swaps))])
            for alert, (word, replacement) in zip(alerts, swaps.items(), strict=True):
                self.assertIn(f"Use '{replacement}' instead of '{word}'.", alert[4])
        self.assertEqual(self._lint("Keep myreadalong, readalongs and take_code_identity."), [])

    def test_alexandria_vocabulary_checks_case_including_phrases(self):
        names = ["Alexandria Audiobook", "Qwen3-TTS", "LM Studio", "VoiceLab", "Pinokio",
                 "EPUB", "M4B", "LoRA", "WAV", "FFmpeg"]
        self.assertEqual(self._lint(", ".join(names)), [])
        alerts = self._lint("\n\n".join(name.lower() for name in names))
        self.assertEqual([a[3:] for a in alerts],
                         [("Vale.Terms", f"Use '{name}' instead of '{name.lower()}'.") for name in names])

    def test_alexandria_repetition_stops_at_punctuation_code_links_and_block_boundaries(self):
        text = ("The the book and and its cover belong to\nto you.\n\n"
                "We had had a note that that was true. Go, go. First. First again.\n\n"
                "Word\n\nWord\n\nThe `name` the, the https://example.test the, the <https://x.test> the.\n\n"
                "| Title | Title |\n|---|---|\n| Side | Side |\n")
        self.assertEqual([a[1:4] for a in self._lint(text)],
                         [(1, col, "Alexandria.DoubledWord") for col in (1, 14, 39)])
        self.assertEqual([a[1:4] for a in self._lint("The&nbsp;the.\n\nGo&#10;go.")],
                         [(1, 1, "Alexandria.DoubledWord"), (3, 1, "Alexandria.DoubledWord")])
        self.assertEqual(
            self._lint("The report remains opt-in in the response. A read-only only flag, "
                       "built-in in mode, stand-in in tests and mixed-case case all pass."),
            [],
        )
        for hyphen in "\u2010\u2011":
            self.assertEqual(self._lint(f"The report remains opt{hyphen}in in the response."), [], ascii(hyphen))

    def test_alexandria_spelling_compares_paragraphs_in_each_file(self):
        pairs = [("Gray", "grey"), ("e-book", "ebook"), ("canceled", "cancelled"), ("voice-over", "voiceover")]
        for first, second in pairs:
            with self.subTest(first):
                book = f"{first}.\n\nOther text.\n\n{second}.\n"
                for changed, number in ((None, 5), ({1, 5}, 5), ({1}, 1), ({5}, 5)):
                    alerts = self._lint(book, changed)
                    self.assertEqual([a[1:4] for a in alerts], [(number, 1, "Alexandria.Consistency")])
                self.assertEqual(self._lint(book, {3}), [])
                self.assertEqual(tool.lint_documents(VALE, {"a.md": (first, None), "b.md": (second, None)}), [])
        repeated = "Gray.\n\nGrey. Grey again.\n\nGray.\n\nGrey.\n"
        self.assertEqual([a[1:4] for a in self._lint(repeated)],
                         [(3, 1, "Alexandria.Consistency"), (3, 7, "Alexandria.Consistency"),
                          (7, 1, "Alexandria.Consistency")])

    def test_alexandria_maps_wrapped_and_marked_up_prose_to_markdown(self):
        text = ("# Gray\n\n- Use **take code**\n  hash.\n\n"
                "[link](path \"A grey box\")\n\n"
                "See [readalong](readalong.md) &amp; **epub**.\n\n"
                "[^n]: A readalong.\n")
        self.assertEqual([a[1:4] for a in self._lint(text)],
                         [(3, 9, "Alexandria.Terms"), (6, 16, "Alexandria.Consistency"),
                          (8, 6, "Alexandria.Terms"), (8, 39, "Vale.Terms"), (10, 9, "Alexandria.Terms")])
        self.assertEqual([a[1:4] for a in self._lint(text, {4})], [(3, 9, "Alexandria.Terms")])

    def test_alexandria_paths_and_generated_api_names_do_not_set_spelling(self):
        text = ("See readalong/, ./readalong, readalong.md, .epub, report.m4b, C:\\grey\\readalong.js, "
                "/api/voices?format=wav#wav and www.example.test/x?name=epub&y=LMStudio.\n\n"
                "The ffmpeg executable is missing from PATH. Run ffmpeg -version. Use --lora male-lora-01.\n\n"
                "<!-- api-reference-start -->\n\n"
                "Additionally, readalong sidecar and grey voicelab.\n\n"
                "<!-- api-reference-end -->\n\nGray.\n\nReadalong.\n")
        self.assertEqual([a[1:4] for a in self._lint(text)],
                         [(7, 1, "Unslop.AIWords"), (13, 1, "Alexandria.Terms")])
        # A bare host can be followed by a query or a fragment with no slash between them.
        self.assertEqual(self._lint("See www.example.test?format=epub or www.example.test#epub now."), [])
        for sample in ("<!-- api-reference-start -->\n\nReadalong.\n",
                       "```\n<!-- api-reference-start -->\n```\n\nReadalong.\n\n<!-- api-reference-end -->\n"):
            self.assertEqual([a[3] for a in self._lint(sample)], ["Alexandria.Terms"])

    def test_alexandria_changed_mode_uses_unchanged_spelling_and_skips_untouched_errors(self):
        old = "A gray page.\n\nOld readalong.\n\nA gray cover.\n"
        root = _make_repo(self, {"book.md": old})
        Path(root, "book.md").write_text(old.replace("gray page", "grey page"), encoding="utf-8")
        Path(root, "new.md").write_text("A grey page.\n\nA gray cover.\n", encoding="utf-8")
        self.assertEqual([a[:4] for a in tool.check_changed(root, "HEAD")],
                         [("book.md", 1, 3, "Alexandria.Consistency"), ("new.md", 3, 3, "Alexandria.Consistency")])

    def test_alexandria_conflict_markers_keep_their_context_across_changed_blocks(self):
        rule = "Alexandria.MergeConflictMarkers"
        text = "<<<<<<< HEAD\nFirst.\n\nAnother line\n=======\nSecond.\n\n>>>>>>> topic\n"
        self.assertEqual([a[1:4] for a in self._lint(text)], [(1, 1, rule), (5, 1, rule), (8, 1, rule)])
        for number in (1, 5, 8):
            self.assertEqual([a[1:4] for a in self._lint(text, {number})], [(number, 1, rule)])
        self.assertEqual(self._lint(text, {6}), [])
        for marker in ("<<<<<<< HEAD", "=======", ">>>>>>> topic"):
            self.assertEqual([a[1:4] for a in tool.check_text(marker, "body")], [(1, 1, rule)])
        fn_conflict = ("Body.[^1]\n\n[^1]: First line.\n\n"
                       "    <<<<<<< HEAD\n    Ours\n    =======\n    Theirs\n    >>>>>>> topic\n")
        self.assertEqual([a[1:4] for a in self._lint(fn_conflict)],
                         [(5, 5, rule), (7, 5, rule), (9, 5, rule)])
        self.assertEqual([a[1:4] for a in self._lint(fn_conflict, {7})], [(7, 5, rule)])
        self.assertEqual([a[1:4] for a in tool.check_text(fn_conflict, "body")],
                         [(5, 5, rule), (7, 5, rule), (9, 5, rule)])
        quoted = "<<<<<<< HEAD\n> Left\n=======\n> Right\n>>>>>>> topic\nUse file(s)."
        self.assertEqual([a[1:4] for a in tool.check_text(quoted, "body")],
                         [(1, 1, rule), (3, 1, rule), (5, 1, rule), (6, 5, "Alexandria.OptionalPlurals")])

    def test_alexandria_conflict_examples_and_headings_are_not_markers(self):
        clean = ("Title\n=======\n\n  A longer\n  heading\n  ===========\n\n"
                 "======\n\n<<<<<<<example\n\nInline >>>>>>> end\n\n"
                 "    <<<<<<< example\n    =======\n    >>>>>>> example\n\n"
                 "<!--\n<<<<<<< hidden\n=======\n>>>>>>> hidden\n-->\n\n"
                 "A `multi-line\n<<<<<<< HEAD\nexample`.\n\n"
                 "[example](demo \">>>>>>> branch\")\n\n"
                 "[example](demo \"first line\n<<<<<<< HEAD\nlast line\")\n\n"
                 "Body.[^1]\n\n[^1]: First line.\n\n    Title\n    =======\n\n"
                 "    A `multi-line\n    <<<<<<< HEAD\n    example`.\n\n"
                 "~~~\n<<<<<<< HEAD\n~~~\n\nReal title\n=======\n\n~~~\n>>>>>>> topic\n~~~")
        self.assertEqual(self._lint(clean), [])
        self.assertEqual(tool.check_text(clean, "body"), [])
        title = ("Body.[^1]\n\n[^1]: First line.\n\n"
                 "    [example](demo \"first line\n    <<<<<<< HEAD\n    last line\")\n")
        self.assertEqual(self._lint(title), [])
        self.assertEqual(tool.check_text(title, "body"), [])
        # Ignoring a raw marker must not suppress prose on the same line or in a title.
        text = "`x` e.g. here.\n\n[example](demo \"Try i.e. here.\")"
        self.assertEqual([a[1:4] for a in self._lint(text)],
                         [(1, 5, "Alexandria.Latin"), (3, 21, "Alexandria.Latin")])
        # An unrelated heading after a stray marker is still a heading.
        for text in ("<<<<<<< HEAD\n\nTitle\n=======\n",
                     "<<<<<<< HEAD\n\nTitle\n========\n\n>>>>>>> main\n",
                     "<<<<<<< HEAD\n\nTitle\n=======\n\n>>>>>>>> wide\n"):
            self.assertEqual(self._lint(text, {4}), [])
        # A mismatch, a new opener or a quoted example breaks the pairing.
        for text, underline in (
            ("<<<<<<< HEAD\n>>>>>>>> mismatch\n\nTitle\n=======\n\n>>>>>>> tail\n", 5),
            ("<<<<<<< first\nTitle\n=======\n\n<<<<<<< second\nOther\n=======\nEnd\n>>>>>>> second\n", 3),
            ("A `multi-line\n<<<<<<< HEAD\nexample`.\n\nTitle\n=======\n\n>>>>>>> end\n", 6),
        ):
            self.assertEqual(self._lint(text, {underline}), [])

    def test_alexandria_optional_plurals_distinguish_nouns_and_calls(self):
        alerts = self._lint("User(s), file(s), book(s) and chapter(s).")
        self.assertEqual([a[1:4] for a in alerts],
                         [(1, col, "Alexandria.OptionalPlurals") for col in (1, 10, 19, 31)])
        self.assertEqual(self._lint("Try fn(s), len(s), print(s), read_file(s), getUser(s) or obj.file(s). "
                                    "Call user(s) or return file(s). Select a book (short or long). "
                                    "A user (s) can select file(size) and book(s, t)."), [])

    def test_alexandria_sentence_spacing_checks_each_mark_once(self):
        for mark in ".?!":
            with self.subTest(mark):
                text = f"Done{mark}Next step.\n\nDone{mark}  Next step.\n\nDone{mark} Next step."
                self.assertEqual([a[1:4] for a in self._lint(text)],
                                 [(1, 5, "Alexandria.Spacing"), (3, 5, "Alexandria.Spacing")])
                self.assertEqual([a[1] for a in self._lint(text, {3})], [3])
        self.assertEqual([a[2] for a in self._lint("One.Two!Three?Four.")], [4, 8, 14])
        self.assertEqual([a[2] for a in self._lint("Why?I asked.  A pause.")], [4, 12])
        clean = ("Mr. Green and Dr. Smith used v1.0. The result was 3.14. Wait...  Ready?\n\n"
                 "U.S.A. vs. U.K. Mr.Smith, Mrs.Jones and Prof.Adams.\n\n"
                 "Open check.py, app/Main.Test, Title.Pdf, book.Epub or README.MD.\n\n"
                 "Read Guide.Pdf first.\n\n"
                 "Hard break.  \nNext line.\n\n"
                 "Use https://localhost/x.Next?Next=1&mode=e.g. or www.example.test/abc!Next.\n\n"
                 "[Click](https://example.test/foo.Next) or <https://example.test/?Next=Yes>.")
        self.assertEqual(self._lint(clean), [])

    def test_alexandria_plain_language_and_latin_suggestions_do_not_duplicate_unslop(self):
        for rule, pairs in (
            ("WeakVerbs", [("make a decision", "decide"), ("give consideration to", "consider"),
                           ("perform an analysis", "analyze"), ("conduct an analysis", "analyze")]),
            ("PlainWords", [("utilization", "use"), ("utilisation", "use"),
                            ("prior to", "before"), ("subsequent to", "after")]),
            ("Latin", [("e.g.", "for example"), ("i.e.", "that is"), ("E.g.", "for example")]),
        ):
            text = "\n\n".join(f"Try {word}, here." for word, _ in pairs)
            self.assertEqual([a[1:] for a in self._lint(text)],
                             [(2 * i + 1, 5, f"Alexandria.{rule}", f"Use '{plain}' instead of '{word}'.")
                              for i, (word, plain) in enumerate(pairs)])
        self.assertEqual([a[3] for a in self._lint("Utilize or utilise the file. Leverage the cache.")],
                         ["Unslop.PlainWord"] * 3)
        self.assertEqual(self._lint("Size vs. speed, etc. File e.g.txt. See https://host/?name=i.e. "
                                    "or https://host/?name=e.g. and `e.g.`."), [])
        self.assertEqual([a[1:4] for a in self._lint("We make a\ndecision.\n", {2})],
                         [(1, 4, "Alexandria.WeakVerbs")])

    def test_numeric_ranges_and_minus_signs_are_not_dashes(self):
        for text in ("Runs take 30–60 s.\n", "Pages 3 – 5.\n", "Use 1—2 ms.\n", "It is `5 - 3`.\n",
                     "Pages A–J were read.\n", "Lines 1–~595.\n", "| seed | — |\n|---|---|\n| a | – |\n",
                     "Gains of 35--37% held.\n", "Scores 0--5/20.\n", "Lines 1--~595.\n"):
            self.assertEqual(self._lint(text), [], text)
        self.assertEqual(len(self._lint("Pages A – J were read.\n")), 1)
        for text in ("Phase 2--the plan held.\n", "The plan--3 days.\n", "Gains 35 -- 37% held.\n", "It is 5 - 3.\n"):
            self.assertEqual(len(self._lint(text)), 1, text)

    def test_vale_alone_reads_a_digit_double_hyphen_as_a_range(self):
        for text in DIGIT_DOUBLE_HYPHEN_RANGES:
            self.assertEqual(self._lint(text + "\n", scan=False), [], text)
        for text in DIGIT_DOUBLE_HYPHEN_DASHES:
            self.assertEqual([alert[3] for alert in self._lint(text + "\n", scan=False)], ["Unslop.Dashes"], text)
            # Both readers agree, so the union carries no mark.
            self.assertNotIn("only]", " ".join(alert[4] for alert in self._lint(text + "\n")), text)

    def test_each_rule_in_a_footnote(self):
        for sentence, rule in FOOTNOTE_CASES:
            first = f"Body.[^1]\n\n[^1]: {sentence}\n"
            later = f"Body.[^1]\n\n[^1]: Plain.\n\n    {sentence}\n"
            for text, line, column in ((first, 3, 7), (later, 5, 5)):
                alerts = self._lint(text, {line}, scan=False)
                self.assertEqual(sorted({alert[3] for alert in alerts}), [f"Unslop.{rule}"], text)
                self.assertGreaterEqual(min(alert[2] for alert in alerts), column, text)

    def test_each_allowlist_entry_passes_vale_and_its_nearest_prose_is_flagged(self):
        for entry, passes, flagged in DASH_ALLOWLIST:
            self.assertEqual(self._lint(passes + "\n", scan=False), [], entry)
            self.assertEqual([alert[3] for alert in self._lint(flagged + "\n", scan=False)],
                             ["Unslop.Dashes"], entry)
        for text in DASH_DEFAULT_CASES:
            expected = ["Unslop.Dashes"] + ["Alexandria.Latin"] * text.count("e.g.")
            self.assertEqual([alert[3] for alert in self._lint(text + "\n", scan=False)], expected, text)

    def test_maths_in_prose_is_a_dash_to_vale_and_in_a_code_span_is_not(self):
        for text in MATHS_IN_PROSE:
            self.assertEqual([alert[3] for alert in self._lint(text + "\n", scan=False)],
                             ["Unslop.Dashes"] * text.count(" - "), text)
        for text in MATHS_IN_CODE:
            self.assertEqual(self._lint(text + "\n", scan=False), [], text)

    def test_round_5_leaks_fail_the_changed_check_deep_in_a_file(self):
        # Score5's reproductions: one changed line after 300 filler lines.
        filler = "".join(f"Filler line {n}.\n\n" for n in range(150))
        for case in DASH_DEFAULT_CASES[-12:]:
            text = filler + case + "\n"
            line = filler.count("\n") + 1
            alerts = self._lint(text, {line})
            self.assertEqual([(alert[1], alert[3]) for alert in alerts], [(line, "Unslop.Dashes")], case)
            self.assertNotIn("only]", alerts[0][4], case)

    def test_every_rule_is_linted_after_a_long_backtick_run_anywhere_on_its_line(self):
        # Score6's shapes, plus a run that opens nothing and one inside a short code span.
        shapes = ["```x``` {}", "- ```x``` {}", "Plain text.\n```x``` {}", "> ```x``` {}", "Note ```x``` {}",
                  "- - ```x``` {}", "- > ```x``` {}", "1. - ```x``` {}", "- [ ] ```x``` {}", "[^1]: ```x``` {}",
                  "```a `b`\nc``` {}", "Note ````x```` {}", "```x```` {}", "Note ``` {}", "Note `a ``` b` {}",
                  "In `a` and ```b``` {}"]
        for sentence, rule in FOOTNOTE_CASES:
            for shape in shapes:
                text = "Body.[^1]\n\n" + shape.format(sentence) + "\n"
                line = text.count("\n")
                alerts = self._lint(text, {line}, scan=False)
                self.assertEqual(sorted({(alert[1], alert[3]) for alert in alerts}), [(line, f"Unslop.{rule}")], text)

    def test_every_rule_is_linted_where_round_7_read_code(self):
        # Score7's shapes (R7-1, R7-2): CommonMark reads each sentence as prose.
        shapes = ["The plan held and\n    ``` {}", "The plan held and\n    ```x {}", "The plan held and\n\t``` {}",
                  "- The plan held and\n      ``` {}", "[a]: ```x``` {}", "Note <!-- x\ny --> ```z``` {}",
                  "- a\n  ```\n  code\nNote ```x``` {}", "Type ``` to open it.\n> {} ``` here.",
                  "Type ``` to open it\n===\n{} ``` here.", "Type \\``` and {} ```."]
        for sentence, rule in FOOTNOTE_CASES:
            for shape in shapes:
                text = "Body.\n\n" + shape.format(sentence) + "\n"
                line = text.count("\n")
                alerts = self._lint(text, {line}, scan=False)
                self.assertEqual(sorted({(alert[1], alert[3]) for alert in alerts}), [(line, f"Unslop.{rule}")], text)

    def test_text_after_a_comment_blocks_end_is_masked_and_linted(self):
        # CommonMark calls the line raw HTML, so the scanner skips it, but
        # Vale lints the text after "-->": the mask covers every line but code.
        text = "Body.\n\n<!-- x\ny --> ```z``` is crucial.\n"
        self.assertEqual([(alert[1], alert[3]) for alert in self._lint(text, {4}, scan=False)], [(4, "Unslop.AIWords")])
        alerts = self._lint("Body.\n\n<!-- x\ny --> then — it held.\n", {4})
        self.assertEqual([(alert[1], alert[3]) for alert in alerts], [(4, "Unslop.Dashes")])
        self.assertIn("[Vale only]", alerts[0][4])

    def test_a_thematic_break_over_a_setext_heading_is_linted(self):
        # R7-3: Vale 3.32 read this as front matter and exited 2.
        for text, line in (("---\nThe plan - held\n---\n", 2), ("Para.\n\n---\nThe plan - held\n---\n", 4),
                           ("Para.\n\n---\nNote: the plan - held.\n---\n", 4),
                           ("---\ntitle: T\n---\nThe plan - held.\n", 4)):
            for changed in (None, {line}):
                alerts = self._lint(text, changed)
                self.assertEqual([(alert[1], alert[3]) for alert in alerts], [(line, "Unslop.Dashes")], text)
                self.assertNotIn("only]", alerts[0][4], text)
            out = io.StringIO()
            with mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(text.encode()))), \
                    redirect_stdout(out), redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(["--text", "-"]), 1, text)

    def test_a_long_backtick_run_deep_in_a_file_fails_the_changed_check(self):
        filler = "".join(f"Filler line {n}.\n\n" for n in range(150))
        for shape in ("- - ```x``` is crucial.", "- [ ] ```x``` is crucial.", "[^1]: ```x``` is crucial.",
                      "Note ```x``` is crucial.", "```a `b`\nc``` is crucial.", "The plan held and\n    ``` is crucial.",
                      "[a]: ```x``` is crucial.", "Note <!-- x\ny --> ```z``` is crucial.",
                      "- a\n  ```\n  code\nNote ```x``` is crucial.", "Type ``` to open it.\n> The plan is crucial ``` here.",
                      "Type ``` to open it\n===\nThe plan is crucial ``` here."):
            text = filler + shape + "\n"
            line = text.count("\n")
            alerts = self._lint(text, {line})
            self.assertEqual([(alert[1], alert[3]) for alert in alerts], [(line, "Unslop.AIWords")], shape)

    def test_code_in_a_long_code_span_is_still_skipped(self):
        for text in ("Note ```a crucial — b``` held.\n", "Note `a ``` crucial` held.\n",
                     "Note ```a crucial\nb — c``` held.\n", "- ```a crucial b``` held.\n"):
            self.assertEqual(self._lint(text), [], text)

    def test_a_real_fence_is_still_skipped(self):
        for text in ("```\nA crucial note — here.\n```\n", "```python\nA crucial note.\n```\n",
                     "- item\n\n  ```\n  A crucial note.\n  ```\n", "> ```\n> A crucial note.\n> ```\n",
                     "~~~\n```x``` A crucial note.\n~~~\n"):
            self.assertEqual(self._lint(text), [], text)

    def test_list_starts_follow_commonmark_in_vale(self):
        for text, lines in LIST_START_CASES:
            alerts = self._lint(text + "\n", scan=False)
            self.assertEqual([(alert[1], alert[3]) for alert in alerts], [(line, "Unslop.Dashes") for line in lines],
                             text)

    def test_a_no_break_space_is_a_space_to_vale(self):
        for text in NBSP_DASHES:
            self.assertEqual([alert[3] for alert in self._lint(text + "\n", scan=False)], ["Unslop.Dashes"], text)
            self.assertNotIn("only]", " ".join(alert[4] for alert in self._lint(text + "\n")), text)
        for text in NBSP_NOT_DASHES:
            self.assertEqual(self._lint(text + "\n"), [], text)

    def test_a_tab_indented_list_continuation_is_linted_with_its_item(self):
        text = "- item\n\n\tMore crucial text.\n"
        self.assertEqual([(alert[1], alert[3]) for alert in self._lint(text, {3})], [(3, "Unslop.AIWords")])

    def test_a_footnote_in_a_quote_a_list_indented_or_without_a_space_is_linted(self):
        for line, column in (("> [^1]: A crucial note.", 11), ("- [^2]: A crucial item.", 11),
                             ("[^3]:Crucially it works.", 6), ("  [^4]: A crucial note.", 11),
                             ("  > [^5]: A crucial note.", 13)):
            text = f"Body.[^1]\n\n{line}\n"
            alerts = self._lint(text, {3}, scan=False)
            self.assertEqual([(alert[1], alert[2], alert[3]) for alert in alerts],
                             [(3, column, "Unslop.AIWords")], line)

    def test_a_footnotes_later_paragraph_in_a_container_is_linted(self):
        for footnote in ("> [^1]: A plain note.\n>\n>     More crucial text.",
                         "- [^2]: A plain item.\n\n      More crucial text."):
            text = f"Body.[^1]\n\n{footnote}\n"
            alerts = self._lint(text, {5}, scan=False)
            self.assertEqual([(alert[1], alert[2], alert[3]) for alert in alerts], [(5, 12, "Unslop.AIWords")],
                             footnote)

    def test_text_mode_checks_github_alert_blocks(self):
        body = "> [!NOTE]\n> This crucial change — breaks old configs.\n\n> 02:40:11 - INFO - log\n"
        alerts = tool.check_text(body, "body.md")
        self.assertEqual(sorted((alert[1], alert[3]) for alert in alerts),
                         [(2, "Unslop.AIWords"), (2, "Unslop.Dashes")])

    def test_vale_line_numbers_after_a_form_feed(self):
        text = "Intro \f text.\n\nSecond.\nThird — dash.\n"
        self.assertEqual([(alert[1], alert[3]) for alert in self._lint(text, scan=False)], [(4, "Unslop.Dashes")])

    def test_changed_run_ignores_old_violation_on_untouched_line(self):
        text = "Old line — old dash.\n\nNew clean line.\n\nNew line — new dash.\n"
        self.assertEqual([alert[1] for alert in self._lint(text, {3, 5})], [5])
        self.assertEqual(self._lint(text, {3}), [])

    def test_changed_run_reports_old_violation_in_a_changed_paragraph(self):
        text = "Old line — old dash.\nNew clean line.\nNew line — new dash.\n\nOther — old dash.\n"
        self.assertEqual([alert[1] for alert in self._lint(text, {2, 3})], [1, 3])
        self.assertEqual([alert[1] for alert in self._lint(text, {2})], [1, 3])
        self.assertEqual([alert[1] for alert in self._lint(text, {5})], [5])

    def test_a_phrase_across_a_line_wrap_is_kept_when_only_its_second_line_changed(self):
        for first, second, rule in (("This file serves", "as the index.", "ServesAs"),
                                    ("Run it in order", "to load tags.", "Filler"),
                                    ("The fix is not just", "faster, but smaller.", "NotJust"),
                                    ("We leverage", "the cache.", "PlainWord")):
            text = f"Intro.\n\n{first}\n{second}\n\nOther paragraph.\n"
            alerts = self._lint(text, {4}, scan=False)
            self.assertEqual([(alert[1], alert[3]) for alert in alerts], [(3, f"Unslop.{rule}")], text)
            self.assertEqual(self._lint(text, {6}), [], text)

    def test_alert_stays_on_its_line_when_a_block_opens_with_a_code_span(self):
        # Vale 3.32 cannot find a block that opens with a code span in the
        # source, so it anchors a punctuation match at the first place the
        # block's first word appears in the file. Linted whole, this file puts
        # line 4's dash on line 1's numeric range.
        text = "0.95–1.05x.\n\n`check/x_0.wav`\nA – J\n128\n"
        self.assertEqual([alert[1] for alert in self._lint(text, scan=False)], [4])
        with tempfile.TemporaryDirectory() as scratch:
            whole = Path(scratch) / "whole.md"
            whole.write_text(text, encoding="utf-8")
            self.assertEqual([alert[1] for alert in tool.run_vale(VALE, [str(whole)], scratch)], [1])

    def test_deep_block_keeps_its_lines_in_vale_alone(self):
        # With 200 or more blank lines of padding, Vale 3.32 moved line 2's
        # dash into the code span on line 1 (and dropped it from 400 on).
        for depth in (200, 450):
            text, first = _deep_block(depth)
            self.assertEqual([alert[1] for alert in self._lint(text, scan=False)], [first + 1, first + 2], depth)
            with tempfile.TemporaryDirectory() as scratch:
                padded = Path(scratch) / "padded.md"
                lines = text.splitlines()
                padded.write_text("\n" * (first - 1) + "\n".join(lines[first - 1:]) + "\n", encoding="utf-8")
                moved = [alert[1] for alert in tool.run_vale(VALE, [str(padded)], scratch)]
                self.assertNotEqual(moved, [first + 1, first + 2], depth)

    def test_deep_block_changed_line_fails_the_check(self):
        text, first = _deep_block(200, dash_line="Beta, terse, sparsely attributed")
        root = _make_repo(self, {"docs/deep.md": text})
        Path(root, "docs/deep.md").write_text(text.replace("Beta, terse", "Beta - terse"), encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(["--changed", "HEAD", "--repo", root]), 1)
        # first + 2 holds an old dash in the same paragraph as the changed line.
        self.assertEqual([line.split(":")[1] for line in out.getvalue().splitlines()],
                         [str(first + 1), str(first + 2)])
        self.assertNotIn("only]", out.getvalue())

    def test_changed_mode_end_to_end(self):
        root = _make_repo(self, {"docs/guide.md": "Old — dash.\n", "README_CN.md": "Old.\n",
                                 "README.md": "Base.\n"})
        _git(root, "checkout", "-q", "-b", "lane")
        Path(root, "docs/guide.md").write_text("Old — dash.\n\nAdditionally, a new line.\n", encoding="utf-8")
        Path(root, "README_CN.md").write_text("Old.\n\nNew — dash.\n", encoding="utf-8")
        _git(root, "commit", "-q", "-am", "lane")
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(["--changed", "main", "--repo", root]), 1)
        self.assertEqual(out.getvalue().splitlines(),
                         ["docs/guide.md:3:1: Unslop.AIWords (unslop 7): AI word 'Additionally'."])

    def test_a_users_own_vale_config_cannot_change_text_or_changed_mode(self):
        # #4428: Vale also merges in a user's own config, and a rule set to NO there was off here too.
        hits = (CANARY / "hits.md").read_text(encoding="utf-8")
        root = _make_repo(self, {"README.md": "Base.\n", "xdg/vale/.vale.ini": (
            "MinAlertLevel = error\n[*.md]\nUnslop.Praise = NO\n[*.block]\nUnslop.Praise = NO\n")})
        _git(root, "checkout", "-q", "-b", "lane")
        Path(root, "README.md").write_text(hits, encoding="utf-8")
        _git(root, "commit", "-q", "-am", "lane")
        modes = (["--text", str(CANARY / "hits.md")], ["--changed", "main", "--repo", root])

        def run(argv):
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                return tool.main(argv), out.getvalue()
        plain = [run(argv) for argv in modes]
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(Path(root, "xdg"))}):
            # The planted config works: Vale without --no-global loses the rule.
            control = subprocess.run([str(VALE), f"--config={tool.CONFIG}", "--output=JSON", "--no-exit",
                                      str(CANARY / "hits.md")], capture_output=True, text=True, check=True).stdout
            self.assertIn("Unslop.Chatbot", control)
            self.assertNotIn("Unslop.Praise", control)
            self.assertEqual([run(argv) for argv in modes], plain)
        for code, out in plain:
            self.assertEqual(code, 1)
            self.assertIn("Unslop.Praise", out)

    def test_html_block_start_ends_paragraph_so_backticks_cannot_pair_across_it(self):
        # #3448: CommonMark HTML blocks (types 1-6) interrupt paragraphs.
        for tag in ("<div>", "<details>", "<p>", "<pre>"):
            text = f"The ``` plan is crucial.\n{tag}\nx ``` y\n"
            alerts = self._lint(text, {1})
            self.assertEqual([(a[1], a[3]) for a in alerts], [(1, "Unslop.AIWords")], tag)
        dash_text = "The ``` plan - held.\n<div>\nx ``` y\n</div>\n"
        alerts = self._lint(dash_text, {1})
        self.assertEqual([(a[1], a[3]) for a in alerts], [(1, "Unslop.Dashes")])
        self.assertNotIn("only]", alerts[0][4])
        for container in ("> The ``` plan is crucial.\n> <div>\n> x ``` y\n",
                          "- The ``` plan is crucial.\n  <div>\n  x ``` y\n"):
            alerts = self._lint(container, {1})
            self.assertEqual([(a[1], a[3]) for a in alerts], [(1, "Unslop.AIWords")], container)
        # Type 7 HTML (<span>) cannot interrupt a paragraph, so the code span pairs.
        self.assertEqual(self._lint("The ``` plan is crucial.\n<span>\nx ``` y\n</span>\n", {1}), [])

    def test_issue_number_or_pipe_continuation_keeps_paragraph_for_wrapped_phrase(self):
        # #3449: #NNN and non-table | continue the paragraph instead of splitting it.
        for text in ("It is not just\n#2601 that broke, but more.\n",
                     "It is not just the\n| pipe that broke, but more.\n"):
            alerts = self._lint(text, {2})
            self.assertEqual([(a[1], a[3]) for a in alerts], [(1, "Unslop.NotJust")], text)
        # A real ATX heading or table ends the paragraph.
        self.assertEqual(self._lint("It is not just\n# Heading that broke, but more.\n", {2}), [])
        self.assertEqual(self._lint("It is not just\n| a | b |\n|---|---|\n| c | d |\n", {2}), [])

    def test_link_titles_are_checked_by_both_vale_and_scanner_with_columns(self):
        # #3450: inline, image and reference link titles are prose.
        for text, line, col in (('[a](b.md "The plan — held")\n', 1, 20),
                                ("[a](b.md 'The plan — held')\n", 1, 20),
                                ("[a](b.md (The plan — held))\n", 1, 20),
                                ('![alt](b.png "The plan — held")\n', 1, 24),
                                ('[a][r]\n\n[r]: b.md "The plan — held"\n', 3, 21)):
            alerts = self._lint(text, {line})
            self.assertEqual([(a[1], a[2], a[3]) for a in alerts], [(line, col, "Unslop.Dashes")], text)
            self.assertNotIn("only]", alerts[0][4], text)
        word_alerts = self._lint('[a](b.md "A crucial plan")\n', {1})
        self.assertEqual([(a[1], a[2], a[3]) for a in word_alerts], [(1, 13, "Unslop.AIWords")])
        self.assertEqual(self._lint('[a](b.md "The plan, held")\n', {1}), [])
        self.assertEqual(self._lint('Plain line.\n\n[a](b.md "The plan — held")\n', {1}), [])

    def test_link_title_escapes_entities_angle_dest_and_multiline_columns(self):
        # L1 + M1 (S5, S6, S9) + S4: both Vale and scanner report exact source columns.
        for text, line, col, rule in (
            ('See [x](<a b.png> "Angle - title") now.\n', 1, 26, "Unslop.Dashes"),
            ("See [x][r].\n\n[r]: https://a.b (Paren - title)\n", 3, 25, "Unslop.Dashes"),
            ('See [x](https://a.b "first\n   second - part") now.\n', 2, 11, "Unslop.Dashes"),
            ('See [x](https://a.b "first\n    second - part") now.\n', 2, 12, "Unslop.Dashes"),
            ('See [x](https://a.b "He said \\"hi\\" - bad") now.\n', 1, 37, "Unslop.Dashes"),
            ('See [x](https://a.b "A &amp; B - title") now.\n', 1, 32, "Unslop.Dashes"),
            ('See [x](https://a.b "A &#x0000026; B - title") now.\n', 1, 38, "Unslop.Dashes"),
            ('See [x](https://a.b "A &amp; crucial plan") now.\n', 1, 30, "Unslop.AIWords"),
        ):
            alerts = self._lint(text, {line})
            self.assertEqual([(a[1], a[2], a[3]) for a in alerts], [(line, col, rule)], text)
            self.assertNotIn("only]", alerts[0][4], text)

    def test_round_8_surviving_mutants_are_killed(self):
        # #3451: indented code after comment block; unchanged heading above changed line.
        self.assertEqual(self._lint("<!-- x -->\n    The plan - held.\n"), [])
        self.assertEqual(self._lint("# The plan is crucial\nThe plan is plain.\n", {2}), [])

    def test_text_mode_exit_codes_and_quoted_logs(self):
        with tempfile.TemporaryDirectory() as scratch:
            body = Path(scratch) / "body.md"
            body.write_text("A plain body.\n\n> 2026-12-18 02:40:11 - INFO - importer started\n"
                            "> ERROR - cache miss on tags\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(["--text", str(body)]), 0)
            body.write_text("A body — with a dash.\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(["--text", str(body)]), 1)

    def test_entity_dashes_and_arrows_report_exact_columns(self):
        # #3477: Vale reports col 1 for entity dashes/arrows in body text; merge_alerts uses scanner col.
        for text, expected in (
            ("A &mdash; B here.\n", [(1, 3, "Unslop.Dashes", False)]),
            ("A &#8212; B here.\n", [(1, 3, "Unslop.Dashes", False)]),
            ("A &#x2014; B here.\n", [(1, 3, "Unslop.Dashes", False)]),
            ("A &ndash; B here.\n", [(1, 3, "Unslop.Dashes", False)]),
            ("A &rarr; B here.\n", [(1, 3, "Unslop.Arrows", False)]),
            ("A &mdash; B and C - D here.\n", [(1, 3, "Unslop.Dashes", False), (1, 19, "Unslop.Dashes", False)]),
            ("A &mdash; B and C &mdash; D here.\n", [(1, 3, "Unslop.Dashes", False), (1, 19, "Unslop.Dashes", True)]),
            ("[^1]: first para.\n\n    A &mdash; B here.\n", [(3, 7, "Unslop.Dashes", False)]),
        ):
            lines = tool.split_lines(text)
            alerts = self._lint(text, set(range(1, len(lines) + 1)))
            got = [(a[1], a[2], a[3], "only]" in a[4]) for a in alerts]
            self.assertEqual(got, expected, text)

    def test_n10_multi_char_entity_title_reports_exact_column(self):
        # #3475 N10: full lint path reports 1:40 Unslop.Dashes (not silent drop).
        alerts = self._lint('See [x](https://a.b "&NotEqualTilde; B - title") now.\n', {1})
        self.assertEqual([(a[1], a[2], a[3]) for a in alerts], [(1, 40, "Unslop.Dashes")])
        self.assertNotIn("only]", alerts[0][4])

    def test_newline_html_entity_in_link_title_keeps_line_and_column(self):
        # #3540: newline entities must advance inside title bounds without dropping text
        # or jumping past the closing delimiter onto the next line.
        cases = (
            ('See [x](https://a.b "a&#10;b - c") now.\n', {1}, [(1, 30, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#x0a;b - c") now.\n', {1}, [(1, 31, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&NewLine;b - c") now.\n', {1}, [(1, 34, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#13;&#10;b - c") now.\n', {1}, [(1, 35, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#10;    b - c") now.\n', {1}, [(1, 34, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#10;&#32;&#32;b - c") now.\n', {1}, [(1, 40, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#10;\n   b - c") now.\n', {1, 2}, [(2, 6, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#10;   &#10;b - c") now.\n', {1}, [(1, 38, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n&#32;\nb - c") now.\n', {1, 2, 3}, [(3, 3, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n&#32;&#32;\nb - c") now.\n', {1, 2, 3}, [(3, 3, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n\t&#10;b - c") now.\n', {1, 2}, [(2, 9, "Unslop.Dashes")]),
            ('See [x][r].\n\n[r]: https://a.b "a\n&#32;\nb - c"\n', {3, 4, 5}, [(5, 3, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n    &#32;\nb - c") now.\n', {1, 2, 3}, [(3, 3, "Unslop.Dashes")]),
            ('See [x][r].\n\n[r]: https://a.b "a\n    &#32;\nb - c"\n', {3, 4, 5}, [(5, 3, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n&#9;&#9;b\nc - d") now.\n', {1, 2, 3}, [(3, 3, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n&#32;&#10;b - c") now.\n', {1, 2}, [(2, 13, "Unslop.Dashes")]),
            ('See [x][r].\n\n[r]: https://a.b "a\n&#32;&#10;b - c"\n', {3, 4}, [(4, 13, "Unslop.Dashes")]),
            (
                'See [x](https://a.b "a\n&#32;&#32;&#32;b - c&#10;d - e") now.\n',
                {1, 2},
                [(2, 18, "Unslop.Dashes"), (2, 28, "Unslop.Dashes")],
            ),
            ('See [x](https://a.b "a\n&#9;&#9;b - c") now.\n', {1, 2}, [(2, 11, "Unslop.Dashes")]),
            ('See [x](https://a.b "a\n&#x20;&#x20;b - c") now.\n', {1, 2}, [(2, 15, "Unslop.Dashes")]),
            ('See [x](https://a.b "a&#10;b - c")\nand next line here.\n', {1, 2}, [(1, 30, "Unslop.Dashes")]),
            ('See [x](https://a.b "a \\"q\\"&#10;b - c") now.\n', {1}, [(1, 36, "Unslop.Dashes")]),
            ('See [x][r].\n\n[r]: https://a.b "a&#10;b - c"\n', {3}, [(3, 27, "Unslop.Dashes")]),
        )
        for text, wanted, expected in cases:
            with self.subTest(text=text):
                alerts = self._lint(text, wanted)
                self.assertEqual([(a[1], a[2], a[3]) for a in alerts], expected, text)
                self.assertNotIn("only]", alerts[0][4], text)
        # Direct error paths: never scan past title end or accept missing opener/closer.
        multi = 'See [x](https://a.b "axb")\nand next line.'
        multi_lc = [(0, i + 1) for i in range(26)] + [(1, i + 1) for i in range(14)]
        with self.assertRaisesRegex(tool.CheckError, "link title newline"):
            tool._split_title_lines(multi, 21, "a\nb", multi_lc)
        with self.assertRaisesRegex(tool.CheckError, "link title newline"):
            tool._split_title_lines('See [x](https://a.b "a&newline;b")', 21, "a\nb", multi_lc)
        with self.assertRaisesRegex(tool.CheckError, "link title opener"):
            tool._split_title_lines('See [x](https://a.b "ab")', 0, "ab", multi_lc)
        with self.assertRaisesRegex(tool.CheckError, "closing delimiter"):
            tool._split_title_lines('See [x](https://a.b "ab)', 21, "ab", multi_lc)
        with self.assertRaisesRegex(tool.CheckError, "source position"):
            tool._split_title_lines('See [x](https://a.b "a&#10;   b")', 21, "a\n   b", multi_lc[:27])
        self.assertEqual(
            tool._split_title_lines('See [x](https://a.b "a&#10;   ")', 21, "a\n   ", multi_lc[:27]),
            [(1, 22, "a", (22,))],
        )
        self.assertEqual(tool._advance_title_newline('See [x](https://a.b "a\n   ")', 22, 24), 24)
        # A case-sensitive non-newline entity inside a single-line title does not break splitting.
        self.assertEqual(self._lint('See [x](https://a.b "a&newline;b, c") now.\n', {1}), [])

    def test_reference_link_label_with_escaped_closing_bracket_colon_keeps_title(self):
        # #3541: backslash escapes inside reference labels must not stop _find_ref_title_positions early.
        cases = (
            ('See [x][a\\]:b].\n\n[a\\]:b]: https://a.b "B - title"\n', 3, 25),
            ('See [x][a\\\\].\n\n[a\\\\]: https://a.b "B - title"\n', 3, 23),
            ('See [x][a\\\\\\]:b].\n\n[a\\\\\\]:b]: https://a.b "B - title"\n', 3, 27),
            ('See [x][a\\]:b].\n\n[a\n\\]:b]: https://a.b "B - title"\n', 4, 23),
        )
        for text, line, col in cases:
            with self.subTest(text=text):
                alerts = self._lint(text, {line})
                self.assertEqual([(a[1], a[2], a[3]) for a in alerts], [(line, col, "Unslop.Dashes")], text)
                self.assertNotIn("only]", alerts[0][4], text)
        self.assertEqual(tool._find_ref_label_end("no brackets here"), -1)
        self.assertEqual(tool._find_ref_label_end("[a\\]:b"), -1)
        self.assertEqual(tool._find_ref_label_end("[a]"), -1)
        self.assertEqual(tool._find_ref_label_end("[a\\"), -1)

    def test_symlinked_vale_home_runs_check_sh(self):
        # #3475 N12: symlinked AA2_VALE_HOME must resolve via realpath and exit 1 (not 2).
        real_home = tool.get_vale_home()
        check_sh = REPO / "tools" / "vale" / "check.sh"
        with tempfile.TemporaryDirectory() as scratch:
            link_home = Path(scratch) / "vale-link"
            os.symlink(str(real_home), link_home)
            body = Path(scratch) / "body.md"
            body.write_text("A - B here.\n", encoding="utf-8")
            env = dict(os.environ, AA2_VALE_HOME=str(link_home))
            env.pop("ARGV0", None)
            runner = [shutil.which("bash"), str(check_sh)] if os.name == "nt" else [str(check_sh)]
            res = subprocess.run([*runner, "--text", str(body)], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            self.assertIn(":1:3: Unslop.Dashes", res.stdout)


if __name__ == "__main__":
    unittest.main()
