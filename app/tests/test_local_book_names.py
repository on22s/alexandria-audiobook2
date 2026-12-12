"""Check tracked paths and contents without printing private matches."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from tests.test_support import get_isolated_git_environment

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ".local_books.tsv"


def normalize_name(data):
    return re.sub(r"[\s_-]+", " ", data.decode("utf-8", "surrogateescape").lower()).strip()


def count_tracked_matches(root, *, titles_only=False):
    names = set()
    for row in (root / MAPPING).read_bytes().splitlines():
        key, value = row.split(b"\t", 1)
        if not key or not value:
            raise ValueError("Invalid local book mapping")
        if titles_only and not re.fullmatch(rb"local_book_[a-d](?:_alias)?", key):
            continue
        for part in value.split(b"|"):
            name = part.replace(b"\\", b"/").rsplit(b"/", 1)[-1]
            names.add(normalize_name(name))
            if key.endswith(b"_pair") or name != part:
                names.add(normalize_name(os.path.splitext(name)[0]))
    if not names or "" in names:
        raise ValueError("Empty local book mapping or path")
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root,
                                    env=get_isolated_git_environment()).split(b"\0")
    hits = 0
    for raw in filter(None, paths):
        path = root / os.fsdecode(raw)
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        data = normalize_name(data)
        filename = normalize_name(raw)
        hits += any(name in filename or name in data for name in names)
    return hits


class LocalBookNameTests(unittest.TestCase):
    def test_local_names_stay_out_of_tracked_files(self):
        # Linux CI rejects unittest skips. Check the ignore rule everywhere
        # and omit only the private scan on checkouts without local data.
        subprocess.run(["git", "check-ignore", "-q", MAPPING], cwd=ROOT,
                       env=get_isolated_git_environment(), check=True)
        if (ROOT / MAPPING).exists():
            self.assertEqual(0, count_tracked_matches(ROOT, titles_only=True))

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

    def test_normalized_titles_stems_and_upload_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_book_a\tSample  Orbit\n"
                b"local_book_b_pair\tBlue_Moon.wav|Silver-Trail.epub\n"
                b"collect_7\t$APP/uploads/Outer Rim.txt\n")
            records = {
                "prefix_SAMPLE__Orbit_suffix.json": b"",
                "dash": b"sample-orbit",
                "lines": b"sample \r\n\t orbit",
                "mixed": b"sample_ -\t__orbit",
                "audio": b"blue moon",
                "source": b"silver trail",
                "upload": b"/elsewhere/Outer Rim.txt",
                "key": b"outer_rim",
                "safe": b"SampleOrbital local_book_a $APP/uploads/Other.txt",
            }
            for name, data in records.items():
                (root / name).write_bytes(data)
            subprocess.run(["git", "add", "--", *records], cwd=root, env=env, check=True)
            self.assertEqual(8, count_tracked_matches(root))
            self.assertEqual(4, count_tracked_matches(root, titles_only=True))
