"""The route check's --changed-against step reads a diff that holds binary files (#4412)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

import tests.hypothesis_profile  # noqa: F401 - registers and loads the profile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.test_support import get_isolated_git_environment

HELPER = ROOT / "tools" / "api_fuzz" / "api_fuzz.py"
ROUTER = ('from fastapi import APIRouter\nrouter = APIRouter()\n\n\n'
          '@router.get("/api/books")\ndef list_books():\n    return 1\n\n\n'
          '@router.get("/api/voices")\ndef list_voices():\n    return 2\n')
BOOKS_LINE = 7
PNG = b"\x89PNG\r\n\x1a\n\x00\xc9\xff"
# File content that git prints as `+++ b/app/routers/books.py`, `+++ /dev/null` and, behind a bare CR, `@@ ... @@`.
FORGED_FILE = b"++ b/app/routers/books.py"
FORGED_DELETION = b"++ /dev/null"
FORGED_HUNK = b"\r\r\r\r\n" + FORGED_FILE + b"\r@@ -1 +11 @@"
# Printed as `--- a/app/routers/books.py` when it is removed. "middle" stays, so each binary file has two hunks.
OLD_BINARY = b"-- a/app/routers/books.py\nmiddle\nold\x00"
PIECES = st.sampled_from([b"\n", b"\r", b"\x0c", b"\\", b"\xc9", b"\x00", b"@@ -1 +11 @@", b"-- a/app/routers/books.py",
                          FORGED_FILE, FORGED_DELETION])


class ChangedFilesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.repo = self.out / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.base = self.commit({"app/routers/books.py": ROUTER.encode(), "app/static/js/x.js": b"let i = 0;\n",
                                 "app/static/a.png": PNG, "app/static/gone.png": PNG, "app/voices.npz": PNG,
                                 "app/a.bin": OLD_BINARY, "app/z.bin": OLD_BINARY})

    def git(self, *args):
        done = subprocess.run(["git", "-C", str(self.repo), "-c", "core.autocrlf=false", *args],
                              env=get_isolated_git_environment(), check=True, capture_output=True)
        return done.stdout.decode().strip()

    def commit(self, files):
        """Store `files` (None deletes one) in the index; -> the tree, which git diff takes like a commit."""
        for name, content in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if content is None:
                path.unlink()
            else:
                path.write_bytes(content)
        self.git("add", "-A")
        return self.git("write-tree")

    def get_plan(self, files):
        """What run.sh gets from its scan and changed steps for this change."""
        head = self.commit(files)
        for args in (("scan", self.repo / "app", self.out / "scan.json"),
                     ("changed", self.repo, self.base, head, self.out / "scan.json", self.out / "plan.json")):
            done = subprocess.run([sys.executable, str(HELPER), *map(str, args)], env=get_isolated_git_environment(),
                                  capture_output=True, text=True)
            self.assertEqual(0, done.returncode, done.stderr)
        plan = json.loads((self.out / "plan.json").read_text(encoding="utf-8"))
        return [route["path"] for route in plan["selected"]], plan["full_run_reason"]

    def test_binary_frontend_files_leave_the_changed_route_selected(self):
        selected, reason = self.get_plan({
            "app/routers/books.py": ROUTER.replace("return 1", "return 3").encode(),
            "app/static/js/x.js": b"let i = 1;\n",
            "app/static/a.png": PNG + b"\xfe\n", "app/static/new.png": PNG, "app/static/gone.png": None})
        self.assertEqual((["/api/books"], None), (selected, reason))

    def test_a_binary_data_file_still_forces_the_full_run(self):
        selected, reason = self.get_plan({
            "app/routers/books.py": ROUTER.replace("return 1", "return 3").encode(), "app/voices.npz": PNG + b"\xfe"})
        self.assertEqual((["/api/books"], "app/voices.npz is a data file routes may read"), (selected, reason))

    @given(st.lists(PIECES | st.binary(max_size=6), max_size=12).map(b"".join))
    @example(PNG)
    @example(FORGED_FILE)
    @example(FORGED_DELETION)
    @example(FORGED_HUNK)
    def test_no_binary_content_changes_what_the_diff_says_about_the_router(self, content):
        binary = content + b"\nmiddle\n" + content
        # a.bin sorts before the router and z.bin after it, so a misread line shows on either side.
        head = self.commit({"app/routers/books.py": ROUTER.replace("return 1", "return 3").encode(),
                            "app/a.bin": binary, "app/z.bin": binary})
        with mock.patch.dict(os.environ, get_isolated_git_environment(), clear=True):
            from tools.api_fuzz import hitogami_routes as routes
            changed = routes.git_changed_lines(str(self.repo), self.base, head)
        self.assertEqual({"app/a.bin", "app/routers/books.py", "app/z.bin"}, set(changed))
        self.assertEqual({BOOKS_LINE}, changed["app/routers/books.py"])
        # An empty set would mean the file was deleted.
        self.assertTrue(changed["app/a.bin"] and changed["app/z.bin"], changed)


if __name__ == "__main__":
    unittest.main()
