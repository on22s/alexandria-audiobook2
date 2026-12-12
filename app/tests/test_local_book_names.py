"""Check tracked paths and contents without printing private matches."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.test_support import get_isolated_git_environment

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ".local_books.tsv"


def count_tracked_matches(root):
    names = set()
    for row in (root / MAPPING).read_bytes().splitlines():
        key, value = row.split(b"\t", 1)
        if not key or not value:
            raise ValueError("Invalid local book mapping")
        names.update(value.lower().split(b"|"))
    if not names or b"" in names:
        raise ValueError("Empty local book mapping or path")
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root,
                                    env=get_isolated_git_environment()).split(b"\0")
    hits = 0
    for raw in filter(None, paths):
        path = root / os.fsdecode(raw)
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        data = data.lower()
        hits += any(name in raw.lower() or name in data for name in names)
    return hits


class LocalBookNameTests(unittest.TestCase):
    def test_local_names_stay_out_of_tracked_files(self):
        # Linux CI rejects unittest skips. Check the ignore rule everywhere
        # and omit only the private scan on checkouts without local data.
        subprocess.run(["git", "check-ignore", "-q", MAPPING], cwd=ROOT,
                       env=get_isolated_git_environment(), check=True)
        if (ROOT / MAPPING).exists():
            self.assertEqual(0, count_tracked_matches(ROOT))

    def test_tracked_names_include_paths_and_json_but_exclude_local_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(b"local_book_a\tSample Orbit\nlocal_book_b\tToy [2]\n")
            (root / "Sample Orbit.txt").touch()
            (root / "record.json").write_bytes(b'{"book":"TOY [2]"}')
            (root / "safe").write_bytes(b"local_book_a")
            subprocess.run(["git", "add", "safe"], cwd=root, env=env, check=True)
            self.assertEqual(0, count_tracked_matches(root))
            subprocess.run(["git", "add", "record.json", "Sample Orbit.txt"],
                           cwd=root, env=env, check=True)
            self.assertEqual(2, count_tracked_matches(root))
