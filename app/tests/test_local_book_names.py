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
    text = data.decode("utf-8", "surrogateescape")
    # Split CamelCase before lowercasing so TitleVol3 reads as "title vol 3".
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).lower().replace("&", " and ")
    return re.sub(r"[\W_]+", " ", text).strip()


def count_tracked_matches(root):
    names = set()
    pilot_tags = set()
    series_tags = set()
    for row in (root / MAPPING).read_bytes().splitlines():
        key, value = row.split(b"\t", 1)
        if not key or not value:
            raise ValueError("Invalid local book mapping")
        if key.startswith(b"local_tag_"):
            # A tag like item18 must not match a JSON field "item": 18.
            series_tags.add(normalize_name(value))
            continue
        if key.startswith(b"local_pilot_"):
            # These one-word labels can also occur in unrelated prose.
            pilot_tags.add(normalize_name(value))
            continue
        for part in value.split(b"|"):
            name = part.replace(b"\\", b"/").rsplit(b"/", 1)[-1]
            names.add(normalize_name(name))
            if key.endswith(b"_pair") or key.startswith(b"local_dataset_") or name != part:
                names.add(normalize_name(os.path.splitext(name)[0]))
    if not (names or pilot_tags or series_tags) or "" in names | pilot_tags | series_tags:
        raise ValueError("Empty local book mapping or path")
    # Slugs can omit the conjunction entirely. Keep the spelled-out form too.
    names |= {name.replace(" and ", " ") for name in names}
    # Bound on letters only. Digits can mark a volume at either end.
    letter = r"[^\W\d_]"
    patterns = {}
    for name in names:
        compact = name.replace(" ", "")
        body = " ?".join(map(re.escape, compact)) if len(compact) >= 7 else re.escape(name)
        patterns.setdefault(compact, []).append(re.compile(rf"(?<!{letter}){body}(?!{letter})"))
    for name in series_tags:
        patterns.setdefault(name.replace(" ", ""), []).append(
            re.compile(rf"(?<!{letter}){re.escape(name)}(?!{letter})"))
    for name in pilot_tags:
        patterns.setdefault(name.replace(" ", ""), []).append(
            re.compile(rf"(?<!{letter}){re.escape(name)} s[0-9]{{8}}"))
    # Most tracked bytes are unrelated experiment data. Only normalize the
    # punctuation and CamelCase boundaries of plausible matches.
    prefixes = re.compile("|".join(re.escape(k[:8]) for k in patterns))

    def matches(raw):
        text = raw.decode("utf-8", "surrogateescape").lower().replace("&", " and ")
        compact = re.sub(r"[\W_]+", "", text)
        if not prefixes.search(compact):
            return False
        text = normalize_name(raw)
        return any(key in compact and any(pattern.search(text) for pattern in group)
                   for key, group in patterns.items())

    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root,
                                    env=get_isolated_git_environment()).split(b"\0")
    hits = 0
    for raw in filter(None, paths):
        path = root / os.fsdecode(raw)
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        hits += matches(raw) or matches(data)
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

    def test_normalized_titles_stems_and_upload_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_book_a\tSample  Orbit\n"
                b"local_book_a_alias\tLion's Sun & Moon\n"
                b"local_book_d\tRock and Reed\n"
                b"local_book_b\tBig Fern\n"
                b"local_book_c_alias\tOx Cart\n"
                b"local_book_c\tToy [2]\n"
                b"local_book_b_pair\tBlue_Moon.wav|Silver-Trail.epub\n"
                b"collect_7\t$APP/uploads/Outer Rim.txt\n")
            records = {
                "prefix_SAMPLE__Orbit_suffix.json": b"",
                "dash": b"sample-orbit",
                "lines": b"sample \r\n\t orbit",
                "mixed": b"sample_ -\t__orbit",
                "dropped": b"lions sun moon",
                "separated": b"lion_s_sun__moon",
                "conjunction": b"lions_sun_and_moon",
                "joined": b"LionsSunMoon",
                "prefix_LionsSunAndMoon_suffix.json": b"",
                "punctuation": b"lion.s/sun&moon",
                "reverse": b"rock&reed",
                "digits_after": b"sampleorbit03",
                "digits_before": b"03sampleorbit",
                "camel_digit": b"SampleOrbit2",
                "camel_volume": b"SampleOrbitVol3",
                "camel_prefix": b"tightGateSampleOrbit",
                "seven_joined": b"bigfern",
                "short": b"toy.2",
                "audio": b"blue moon",
                "source": b"silver trail",
                "upload": b"/elsewhere/Outer Rim.txt",
                "key": b"outer_rim",
            }
            for name, data in records.items():
                (root / name).write_bytes(data)
            subprocess.run(["git", "add", "--", *records], cwd=root, env=env, check=True)
            self.assertEqual(len(records), count_tracked_matches(root))
            (root / "safe").write_bytes(b"SampleOrbital resampleorbit oxcart toy2 local_book_a $APP/uploads/Other.txt")
            subprocess.run(["git", "add", "safe"], cwd=root, env=env, check=True)
            self.assertEqual(len(records), count_tracked_matches(root))

    def test_tracked_symlink_target_and_new_mapping_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(['git', 'init', '-q'], cwd=root, env=env, check=True)
            (root / MAPPING).write_text('local_source_001\tOrbit Sample\nlocal_dataset_001\tPilot_Rain.zip\n'
                                        'local_series_001\tMoonbeam\nlocal_tag_01\titem18\n'
                                        'local_pilot_01\tSample\n')
            (root / 'data').write_text('pilot_rain')
            (root / 'tag').write_text('moonbeam12')
            subprocess.run(['git', 'add', 'data', 'tag'], cwd=root, env=env, check=True)
            (root / 'series').write_text('item18')
            (root / 'pilot').write_text('sample_s20260905')
            (root / 'control').write_text('{"item": 18, "sample": true}')
            subprocess.run(['git', 'add', 'series', 'pilot', 'control'], cwd=root, env=env, check=True)
            self.assertEqual(4, count_tracked_matches(root))
            if os.name == 'posix':
                with self.subTest(kind='symlink'):
                    (root / 'link').symlink_to('missing/Orbit Sample')
                    subprocess.run(['git', 'add', 'link'], cwd=root, env=env, check=True)
                    self.assertEqual(5, count_tracked_matches(root))
