"""Unit tests for `tools/vale/check.py --ui`, the opt-in check of UI copy and user guides (#4421).

The first class needs no Vale: it pins which files --ui reads, that a file Vale
would skip without a word is refused, and which arguments each mode gives Vale.
The second runs the pinned Vale on the
ui-* canaries and on planted copies of the real catalog and page. It skips when
Vale is not installed; Linux CI installs it (tools/vale/install.sh).
"""

import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from tests.test_vale_unslop import CANARY, REPO, VALE, tool

UI_STYLE = REPO / "tools" / "vale" / "styles" / "AlexandriaUI"


def _make_tree(test, files):
    root = Path(tempfile.mkdtemp(prefix="vale-ui-test."))
    test.addCleanup(shutil.rmtree, root, ignore_errors=True)
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _run_main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = tool.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class UiModeTests(unittest.TestCase):
    TREE = ("app/static/i18n/ui.en.json", "app/static/index.html", "README.md",
            "docs/guides/lora.md", "docs/wiki/Home.md")

    def test_default_files_are_the_english_catalog_the_pages_and_the_english_guides(self):
        skipped = ("app/static/i18n/ui.ja.json", "app/static/vendor/lib/demo.html", "README_CN.md",
                   "docs/guides/lora_ES.md", "docs/wiki/Home-JA.md", "docs/history/old.md", "GOALS.md")
        root = _make_tree(self, dict.fromkeys(self.TREE + skipped + ("app/static/player.html",), "x\n"))
        self.assertCountEqual(tool.get_ui_files(root),
                              ["app/static/i18n/ui.en.json", "app/static/index.html", "app/static/player.html",
                               "README.md", "docs/guides/lora.md", "docs/wiki/Home.md"])

    def test_default_files_are_sorted_regular_files(self):
        root = _make_tree(self, dict.fromkeys(self.TREE + ("app/static/b.html", "docs/wiki/API.md"), "x\n") | {
            "app/static/folder.html/inner.js": "x\n", "docs/guides/folder.md/inner.js": "x\n"})
        real_glob = Path.glob
        with mock.patch.object(tool.Path, "glob", lambda path, pattern: sorted(real_glob(path, pattern), reverse=True)):
            self.assertEqual(tool.get_ui_files(root),
                             ["app/static/i18n/ui.en.json", "app/static/b.html", "app/static/index.html", "README.md",
                              "docs/guides/lora.md", "docs/wiki/API.md", "docs/wiki/Home.md"])

    def test_a_folder_named_like_a_file_is_exit_2(self):
        for suffix in tool.UI_SUFFIXES:
            root = _make_tree(self, {f"fake{suffix}/inner.js": "x\n"})
            with mock.patch.object(tool, "run_vale", side_effect=AssertionError("Vale ran")):
                code, out, err = _run_main("--ui", str(root / f"fake{suffix}"))
                self.assertEqual((code, out), (2, ""), suffix)
                self.assertIn(f"fake{suffix}", err)
                with self.assertRaisesRegex(tool.CheckError, "folder"):
                    tool.check_ui(root, [f"fake{suffix}"])

    def test_a_source_that_matches_nothing_is_an_error(self):
        for missing in self.TREE:
            root = _make_tree(self, dict.fromkeys(set(self.TREE) - {missing}, "x\n"))
            with self.subTest(missing), self.assertRaisesRegex(tool.CheckError, "no file matches"):
                tool.get_ui_files(root)

    def test_every_default_file_of_this_repo_has_a_config_section(self):
        files = tool.get_ui_files(REPO)
        self.assertIn("app/static/i18n/ui.en.json", files)
        self.assertIn("app/static/readalong-player.html", files)
        sections = re.findall(r"(?m)^\[\*(\.\w+)\]$", tool.UI_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(sorted(sections), sorted(tool.UI_SUFFIXES))
        self.assertLessEqual({Path(name).suffix for name in files}, set(sections))

    def test_a_file_type_vale_would_skip_silently_is_exit_2(self):
        for name in ("app.js", "notes.txt", "page.HTML", "README"):
            with mock.patch.object(tool, "run_vale", side_effect=AssertionError("Vale ran")):
                code, out, err = _run_main("--ui", "ok.json", name)
            self.assertEqual((code, out), (2, ""), name)
            self.assertIn(repr(name), err)

    def test_ui_excludes_the_other_modes(self):
        for other in (["--text", "body.md"], ["--changed", "main"]):
            with self.assertRaises(SystemExit) as stop, redirect_stderr(io.StringIO()):
                tool.main(["--ui", "a.json", *other])
            self.assertEqual(stop.exception.code, 2)

    def test_every_mode_passes_its_own_config_and_ignores_the_users(self):
        done = subprocess.CompletedProcess([], 0, stdout="{}", stderr="")
        with mock.patch.object(tool.subprocess, "run", return_value=done) as run:
            tool.run_vale("vale", ["a.block"], "/work")
            with mock.patch.object(tool, "get_vale_binary", return_value="vale"):
                tool.check_ui("/work", ["a.json"])
        plain, ui = (call.args[0] for call in run.call_args_list)
        self.assertEqual(plain, ["vale", f"--config={tool.CONFIG}", "--no-global", "--output=JSON", "--no-exit",
                                 "a.block"])
        self.assertEqual(ui, ["vale", f"--config={tool.UI_CONFIG}", "--no-global", "--output=JSON", "--no-exit",
                              "a.json"])

    def test_the_two_configs_share_no_style_and_download_nothing(self):
        default = tool.CONFIG.read_text(encoding="utf-8")
        ui = tool.UI_CONFIG.read_text(encoding="utf-8")
        self.assertNotIn("AlexandriaUI", default)
        self.assertEqual(set(re.findall(r"(?m)^BasedOnStyles = (.+)$", ui)), {"AlexandriaUI"})
        self.assertNotRegex(ui, r"(?m)^\s*Packages")

    def test_the_licence_names_the_source_of_every_rule(self):
        notice = (UI_STYLE / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Permission is hereby granted, free of charge", notice)
        for path in sorted(UI_STYLE.glob("*.yml")):
            self.assertRegex(notice, rf"\b{path.stem}\b", path.stem)


# (text, expected rules) for each branch of a copy rule, linted as one catalog string.
COPY_CASES = [
    ("Are you sure? This can't be undone.", ["AreYouSure"]), ("Remove it, are you sure?", ["AreYouSure"]),
    ("Make sure it is saved.", []),
    ("You have selected the wrong file.", ["Blame"]), ("You gave a bad path.", ["Blame"]),
    ("You forgot to add a name.", ["Blame"]), ("You didn't enter a name.", ["Blame"]),
    ("You did not select a voice.", ["Blame"]), ("This is a user error.", ["Blame"]),
    ("It is your fault.", ["Blame"]), ("You selected 3 voices.", []),
    ("Tap here for help.", ["ClickHere"]), ("Click here to retry.", ["ClickTo"]),
    ("You can click to open it.", ["ClickTo"]), ("Tap to play.", ["ClickTo"]),
    ("Press the button to start.", ["ClickTo"]), ("Then (click to open).", ["ClickTo"]),
    ("Right-click to open the menu.", []), ("Double-click to edit the chunk.", []), ("Long-press to drag.", []),
    ("Click Save to keep it.", []),
    ("Please, wait.", ["Please"]), ("The render runs; please wait.", ["Please"]),
    ("Try again later, please.", ["Please"]), ("Retry please", ["Please"]), ("A pleasing voice.", []),
    ("Successfully saved.", ["Successfully"]), ("It was successfully saved.", ["Successfully"]),
    ("Sent successfully", ["Successfully"]),
    ("Saved, successfully.", ["Successfully"]), ("A successful render.", []),
    ("Oops!", ["Vague"]), ("An internal error has occurred.", ["Vague"]),
    ("An unexpected error occurred.", ["Vague"]), ("An unknown error", ["Vague"]),
    ("Something went wrong while loading.", ["Vague"]), ("Something went wrong. Check the log.", []),
    ("Two colours.", ["Spelling"]), ("Colour for the tag.", ["Spelling"]),
    ("The labour cost.", ["Spelling"]), ("An off-centre crop.", ["Spelling"]),
    ("It recognised the name.", ["Spelling"]), ("We organise takes.", ["Spelling"]),
    ("It recognized the color and the center.", []),
]
# The same for the page rules, linted as one paragraph of a page.
PAGE_CASES = [
    ('<a href="x">Read more</a>', ["LinkGeneric"]), ('<a href="x"> here. </a>', ["LinkGeneric"]),
    ('<a href="x">this page</a>', ["LinkGeneric"]), ('<a href="x">Tap here</a>', ["ClickHere"]),
    ('<a href="x">This document</a>', ["LinkText"]), ('<a href="x">this article!</a>', ["LinkText"]),
    ('<a href="x">Read more about voices</a>', []), ('<a href="x">this article on pacing</a>', []),
    ("The grey box.", ["Sensory"]), ("Red button.", ["Sensory"]),
    ("The round icon.", ["Sensory"]), ("It is on the left side.", ["Sensory"]),
    ("Look in the right-hand panel.", ["Sensory"]), ("The bottom-left corner.", ["Sensory"]),
    ("The Red Room, on the left bank.", []),
]


@unittest.skipUnless(VALE, "pinned Vale is not installed (tools/vale/install.sh)")
class UiValeTests(unittest.TestCase):
    def _lint(self, *paths):
        """Return [(path, line, column, rule)] and require every rule to be an AlexandriaUI one."""
        alerts = tool.check_ui(REPO, [str(path) for path in paths])
        self.assertLessEqual({alert[3].split(".")[0] for alert in alerts}, {"AlexandriaUI"})
        return [(*alert[:3], alert[3].split(".")[1]) for alert in alerts]

    def test_hit_canaries_give_one_alert_per_defect_at_its_source(self):
        expected = {
            "ui-hits.json": [
                (5, 14, "AreYouSure"), (6, 15, "Blame"), (7, 26, "ClickHere"), (8, 12, "ClickTo"), (9, 16, "Please"),
                (10, 33, "Successfully"), (11, 15, "Vague"), (12, 25, "Spelling"), (15, 14, "Please"),
                (19, 8, "Please"), (22, 14, "Please"), (23, 34, "Please")],
            "ui-hits.html": [
                (10, 4, "AreYouSure"), (11, 4, "Blame"), (12, 36, "ClickHere"), (13, 4, "ClickTo"), (14, 9, "Please"),
                (15, 23, "Successfully"), (16, 4, "Vague"), (17, 11, "Spelling"), (18, 38, "LinkGeneric"),
                (19, 44, "LinkText"), (20, 14, "Sensory"), (21, 5, "HeadingSkip"), (22, 16, "TableHeader")],
            "ui-hits.md": [
                (3, 5, "HeadingSkip"), (5, 1, "AltEmpty"), (7, 14, "ClickHere"), (9, 16, "LinkGeneric"),
                (11, 19, "LinkText"), (13, 11, "Sensory"), (15, 8, "Spelling"), (20, 1, "ClickHereTo")],
        }
        found = set()
        for name, want in expected.items():
            with self.subTest(name):
                self.assertEqual([alert[1:] for alert in self._lint(CANARY / name)], want)
            found.update(rule for _, _, rule in want)
        self.assertEqual(found, {path.stem for path in UI_STYLE.glob("*.yml")})

    def test_clean_canaries_give_no_alert(self):
        self.assertEqual(self._lint(*(CANARY / f"ui-clean{suffix}" for suffix in tool.UI_SUFFIXES)), [])

    def test_each_branch_of_the_copy_rules(self):
        root = _make_tree(self, {"t.json": json.dumps({str(i): text for i, (text, _) in enumerate(COPY_CASES)},
                                                      indent=0)})
        by_line = {}
        for _, line, _, rule in self._lint(root / "t.json"):
            by_line.setdefault(line, []).append(rule)
        for index, (text, rules) in enumerate(COPY_CASES):
            self.assertEqual(by_line.get(index + 2, []), rules, text)

    def test_each_branch_of_the_page_rules(self):
        root = _make_tree(self, {"t.html": "\n".join(f"<p>{text}</p>" for text, _ in PAGE_CASES) + "\n"})
        by_line = {}
        for _, line, _, rule in self._lint(root / "t.html"):
            by_line.setdefault(line, []).append(rule)
        for index, (text, rules) in enumerate(PAGE_CASES):
            self.assertEqual(by_line.get(index + 1, []), rules, text)

    def test_click_here_to_gives_one_alert_in_every_format(self):
        texts = ["Click here to download the release.", "Tap here to open settings."]
        root = _make_tree(self, {
            "t.json": json.dumps(dict(enumerate(texts)), indent=0),
            "t.html": "".join(f"<p>{text}</p>\n<p><a href='a'>{text}</a></p>\n" for text in texts),
            "t.md": "[Click here to download](a.md)\n\n" + "\n\n".join(texts) + "\n\nWrapped: click here\nto save.\n"})
        found = [(Path(path).suffix, line, rule) for path, line, _, rule in
                 self._lint(*(root / f"t{suffix}" for suffix in tool.UI_SUFFIXES))]
        self.assertEqual(found, [(".html", line, "ClickTo") for line in (1, 2, 3, 4)]
                         + [(".json", line, "ClickTo") for line in (2, 3)]
                         + [(".md", line, "ClickHereTo") for line in (1, 3, 5, 7)])
        self.assertTrue(tool.check_ui(root, ["t.md"])[2][4].startswith("'Tap here' says where to click"))

    def test_each_skipped_heading_level(self):
        pairs = [(upper, lower) for upper in range(1, 6) for lower in range(upper + 1, 7)]
        root = _make_tree(self, {f"{upper}{lower}.html": f"<h{upper}>Upper</h{upper}>\n<h{lower}>Lower</h{lower}>\n"
                                 for upper, lower in pairs})
        alerts = self._lint(*(root / f"{upper}{lower}.html" for upper, lower in pairs))
        self.assertEqual([(Path(alert[0]).stem, *alert[1:]) for alert in alerts],
                         [(f"{upper}{lower}", 2, 5, "HeadingSkip") for upper, lower in pairs if lower > upper + 1])

    def test_every_string_of_the_real_catalog_is_read_at_its_line(self):
        catalog = json.loads((REPO / tool.UI_SOURCES[0]).read_text(encoding="utf-8"))

        def plant(node):
            return {key: plant(value) for key, value in node.items()} if isinstance(node, dict) \
                else node + " Tap here."
        text = json.dumps(plant(catalog), ensure_ascii=False, indent=2)
        alerts = self._lint(_make_tree(self, {"ui.en.json": text}) / "ui.en.json")
        planted = [number for number, line in enumerate(text.split("\n"), 1) if "Tap here." in line]
        self.assertGreater(len(planted), 6000)
        self.assertEqual([line for _, line, _, rule in alerts if rule == "ClickHere"], planted)

    def test_translated_text_nodes_of_the_real_page_are_read(self):
        # Vale never reads a <pre>. The catalog holds the one translated <pre>.
        lines = (REPO / "app/static/index.html").read_text(encoding="utf-8").split("\n")
        planted = []
        for index, line in enumerate(lines):
            node = re.search(r"data-i18n=[^>]*>([^<>]*[A-Za-z][^<>]*)</", line)
            if node and "<pre" not in line:
                lines[index] = f"{line[:node.end(1)]} Tap here.{line[node.end(1):]}"
                planted.append(index + 1)
        alerts = self._lint(_make_tree(self, {"index.html": "\n".join(lines)}) / "index.html")
        self.assertGreater(len(planted), 1000)
        self.assertEqual([line for _, line, _, rule in alerts if rule == "ClickHere"], planted)

    def test_exit_codes_and_output(self):
        root = _make_tree(self, {"hit.json": '{"a": "Click to download."}\n', "ok.json": '{"a": "Download."}\n',
                                 "broken.json": '{"a": "Please wait."\n'})
        hit = root / "hit.json"
        self.assertEqual(_run_main("--ui", str(hit)), (
            1, f"{hit}:1:8: AlexandriaUI.ClickTo: Start with the action: 'Click to download' should be 'Download'.\n",
            "vale-unslop: 1 alert(s)\n"))
        self.assertEqual(_run_main("--ui", str(root / "ok.json")), (0, "", ""))
        # A named file is relative to the current directory, whatever --repo says. The repo path is deeper
        # than the current one: from a shallow path, enough ".." parts reach "/" and find the file anyway.
        deep = root.joinpath(*["deep"] * len(Path.cwd().parts))
        deep.mkdir(parents=True)
        self.assertEqual(_run_main("--ui", os.path.relpath(hit), "--repo", str(deep))[0], 1)
        for name in ("broken.json", "absent.json"):
            code, out, err = _run_main("--ui", str(root / "ok.json"), str(root / name))
            self.assertEqual((code, out), (2, ""), name)
            self.assertIn(name, err)

    def test_without_files_the_repos_own_sources_are_read(self):
        root = _make_tree(self, dict.fromkeys(UiModeTests.TREE, "Fine.\n") | {
            "app/static/i18n/ui.en.json": '{"a": "Please wait."}\n', "docs/wiki/Home.md": "A [link](x.md).\n"})
        subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
        code, out, _ = _run_main("--ui", "--repo", str(root / "docs"))
        self.assertEqual(code, 1)
        self.assertEqual([line.split(": ")[:2] for line in out.splitlines()],
                         [["app/static/i18n/ui.en.json:1:8", "AlexandriaUI.Please"],
                          ["docs/wiki/Home.md:1:4", "AlexandriaUI.LinkGeneric"]])

    def test_a_users_own_vale_config_cannot_silence_the_check(self):
        home = _make_tree(self, {"vale/.vale.ini": "MinAlertLevel = error\n[*.json]\nAlexandriaUI.Please = NO\n"})
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(home)}):
            self.assertEqual(len(self._lint(CANARY / "ui-hits.json")), 12)

    def test_the_text_mode_never_reports_a_ui_rule(self):
        for name in ("ui-hits.md", "ui-clean.md"):
            self.assertEqual(tool.check_text((CANARY / name).read_text(encoding="utf-8"), name), [], name)


if __name__ == "__main__":
    unittest.main()
