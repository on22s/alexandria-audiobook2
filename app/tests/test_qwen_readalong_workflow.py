"""Keep the native Qwen suite's path filters valid and wired to tracked files."""

import ast
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import unittest

import yaml

from tests.xplat_native import SHARED, SUITES


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = ROOT / ".github/workflows/xplat-native.yml"
EXCLUDED_DIRS = frozenset({
    "env", "venv", ".analysis_env", "preparer_env", "booknlp",
    "node_modules", ".git", "__pycache__", "site-packages",
})


@lru_cache(maxsize=256)
def _compile_gha_path_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a GitHub Actions path filter pattern into a whole-path regex.

    Matches GitHub Actions workflow syntax rules for ``on.pull_request.paths``:
    patterns anchor at the repository root, ``*`` excludes ``/``, ``**`` spans
    directories, ``**/`` matches zero or more leading directory segments, ``?``
    and ``+`` quantify the preceding token, ``[...]`` matches one character in
    the class, and ``\\`` escapes the following character.
    """
    out = ["\\A"]
    i = 0
    length = len(pattern)
    while i < length:
        ch = pattern[i]
        if ch == "\\" and i + 1 < length:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        elif pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch in ("?", "+"):
            if len(out) > 1 and not out[-1].endswith(("*", "+", "?")):
                out.append(ch)
            else:
                out.append(re.escape(ch))
            i += 1
        elif ch == "[":
            close = pattern.find("]", i + 1)
            if close == -1:
                out.append(re.escape(ch))
                i += 1
            else:
                out.append(pattern[i:close + 1])
                i = close + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("\\Z")
    return re.compile("".join(out))


def _matches_single_pattern(rel_path: str, pattern: str) -> bool:
    return bool(_compile_gha_path_pattern(pattern).match(rel_path))


def _matches_gha_paths(rel_path: str, patterns: list[str]) -> bool:
    """Evaluate GitHub Actions ``paths`` patterns sequentially, including ``!`` negations."""
    matched = False
    for raw in patterns:
        if raw.startswith("!"):
            if _matches_single_pattern(rel_path, raw[1:]):
                matched = False
        elif _matches_single_pattern(rel_path, raw):
            matched = True
    return matched


def _get_tracked_files(root: Path = ROOT) -> list[str]:
    """Return tracked repository file paths in POSIX form, with a filesystem fallback."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        done = None
    if done is not None and done.returncode == 0 and done.stdout:
        return [
            entry.decode("utf-8", errors="surrogateescape")
            for entry in done.stdout.split(b"\0")
            if entry
        ]
    found: list[str] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
        rel_dir = Path(current).relative_to(root)
        for name in sorted(files):
            found.append((rel_dir / name).as_posix())
    return found


def _get_workflow_pull_request_paths(workflow_data: dict) -> list[str]:
    # PyYAML 1.1 loads the unquoted YAML key ``on`` as boolean True.
    triggers = workflow_data.get("on") if "on" in workflow_data else workflow_data.get(True)
    if not isinstance(triggers, dict):
        raise AssertionError("Workflow is missing an 'on:' mapping.")
    pull_request = triggers.get("pull_request")
    if not isinstance(pull_request, dict):
        raise AssertionError("Workflow is missing an 'on.pull_request:' mapping.")
    paths = pull_request.get("paths")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        raise AssertionError("Workflow 'on.pull_request.paths' must be a non-empty list of strings.")
    return paths


def _get_direct_root_python_imports(steps: list, tracked_files: list[str]) -> set[str]:
    """Return repo-root ``*.py`` files directly imported by tests listed in the workflow."""
    root_modules = {
        path[:-3]: path
        for path in tracked_files
        if "/" not in path and path.endswith(".py")
    }
    test_modules: set[str] = set()
    for step in steps:
        test_modules.update(re.findall(r"\btests\.([a-zA-Z0-9_]+)\b", step["run"]))

    imported_root_files: set[str] = set()
    for module_name in sorted(test_modules):
        test_file = ROOT / "app" / "tests" / f"{module_name}.py"
        if not test_file.is_file():
            continue
        tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".", 1)[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".", 1)[0]]
            for name in names:
                if name in root_modules:
                    imported_root_files.add(root_modules[name])
    return imported_root_files


class QwenReadalongWorkflowTests(unittest.TestCase):
    def test_matcher_distinguishes_directory_glob_from_root_file(self):
        # Validate the instrument against GitHub Actions' documented rules.
        self.assertFalse(_matches_single_pattern("alexandria_alignment.py", "alexandria_alignment/**"))
        self.assertTrue(_matches_single_pattern("alexandria_alignment/sub.py", "alexandria_alignment/**"))
        self.assertTrue(_matches_single_pattern("alexandria_alignment.py", "alexandria_alignment.py"))
        self.assertFalse(_matches_single_pattern("app/alexandria_alignment.py", "alexandria_alignment.py"))

        self.assertTrue(_matches_single_pattern("app/app.py", "app/**"))
        self.assertTrue(_matches_single_pattern("app/tests/test_qwen_align.py", "app/**"))
        self.assertFalse(_matches_single_pattern("app_venv.py", "app/**"))

        self.assertTrue(_matches_single_pattern("epub_html5.py", "epub_html5*.py"))
        self.assertTrue(_matches_single_pattern("epub_html5_helper.py", "epub_html5*.py"))
        self.assertFalse(_matches_single_pattern("app/epub_html5.py", "epub_html5*.py"))

        self.assertTrue(_matches_single_pattern("README.md", "**/README.md"))
        self.assertTrue(_matches_single_pattern("docs/README.md", "**/README.md"))
        self.assertTrue(_matches_single_pattern("docs/README.md", "docs/**/*.md"))
        self.assertTrue(_matches_single_pattern("docs/a/b.md", "docs/**/*.md"))

        self.assertFalse(_matches_gha_paths("README.md", ["*.md", "!README.md"]))
        self.assertTrue(_matches_gha_paths("README.md", ["*.md", "!README.md", "README*"]))

    def test_qwen_readalong_workflow_parses_and_every_path_pattern_matches_tracked_files(self):
        text = WORKFLOW_PATH.read_text(encoding="utf-8")
        workflow = yaml.safe_load(text)
        self.assertIsInstance(workflow, dict)
        self.assertIsInstance(workflow.get("jobs"), dict)
        self.assertTrue(workflow["jobs"])

        trigger = _get_workflow_pull_request_paths(workflow)
        suite = SUITES["qwen-readalong"]
        paths = [*SHARED, *suite["paths"]]
        tracked_files = _get_tracked_files()
        self.assertTrue(tracked_files)

        for pattern in paths:
            if pattern == ".github/workflows/qwen-readalong.yml":
                self.assertIn(pattern, trigger)
                self.assertNotIn(pattern, tracked_files)
                continue
            with self.subTest(pattern=pattern):
                self.assertTrue(pattern in trigger or _matches_gha_paths(pattern, trigger), pattern)
                target = pattern[1:] if pattern.startswith("!") else pattern
                matches = [rel for rel in tracked_files if _matches_single_pattern(rel, target)]
                self.assertTrue(
                    matches,
                    f"Pattern {pattern!r} in {WORKFLOW_PATH.name} matches zero tracked files.",
                )

        required_files = [
            "alexandria_alignment.py",
            "nanahoshi_alignment_text_match.py",
            "nanahoshi_epub_html_flow.py",
            "nanahoshi_epub_text_decode.py",
            "nanahoshi_epub_markup_cleanup.py",
            "nanahoshi_epub_navigation_text.py",
            "epub_html5.py",
            "epub_html5_helper.py",
            "app/epub_readaloud.py",
            ".github/workflows/xplat-native.yml",
            "tools/ci/install_ffmpeg_windows.ps1",
        ]
        for rel_path in required_files:
            with self.subTest(required_file=rel_path):
                self.assertIn(rel_path, tracked_files)
                self.assertTrue(
                    _matches_gha_paths(rel_path, paths),
                    f"Required file {rel_path!r} does not trigger {WORKFLOW_PATH.name}.",
                )

        direct_root_imports = _get_direct_root_python_imports(suite["steps"], tracked_files)
        self.assertIn("alexandria_alignment.py", direct_root_imports)
        for rel_path in sorted(direct_root_imports):
            with self.subTest(direct_root_import=rel_path):
                self.assertTrue(
                    _matches_gha_paths(rel_path, paths),
                    f"Root module {rel_path!r} imported by {WORKFLOW_PATH.name} tests is not covered by paths.",
                )

        self.assertNotIn("alexandria_alignment/**", paths)


if __name__ == "__main__":
    unittest.main()
