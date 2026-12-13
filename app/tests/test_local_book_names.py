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
    text = text.casefold().replace("&", " and ")
    return re.sub(r"[\W_]+", " ", text).strip()


def count_tracked_matches(root):
    # Explicit rows also cover single words and names shorter than a pair.
    titles = set()
    pairs = set()
    common_pairs = set()
    path_characters = set()
    names = set()
    headwords = set()
    pilot_tags = set()
    series_tags = set()
    for row in (root / MAPPING).read_bytes().splitlines():
        key, value = row.split(b"\t", 1)
        if not key or not value:
            raise ValueError("Invalid local book mapping")
        if key.startswith(b"local_title_"):
            titles.add(normalize_name(value))
            continue
        if key.startswith(b"local_common_pair_"):
            # Reviewed phrases in unrelated prose. Never exempt a whole name.
            common_pairs.add(normalize_name(value))
            continue
        if key.startswith(b"local_path_character_"):
            path_characters.add(normalize_name(value).replace(" ", "").encode())
            continue
        if key.startswith(b"local_tag_"):
            # A tag like item18 must not match a JSON field "item": 18.
            series_tags.add(normalize_name(value))
        if key.startswith(b"local_pilot_"):
            # These one-word labels can also occur in unrelated prose.
            pilot_tags.add(normalize_name(value))
        if key.startswith(b"local_series_lexicon_"):
            headwords.add(value.decode("utf-8").casefold())
        for part in value.split(b"|"):
            name = part.replace(b"\\", b"/").rsplit(b"/", 1)[-1]
            stem = re.sub(rb"\.(mp3|m4b|wav|epub|txt|zip|json)$", b"", name, flags=re.I)
            words = normalize_name(stem).split()
            # A leading number or short colon prefix can be the title
            # on its own, before the rest of a catalog filename.
            if words and words[0].isdigit():
                titles.add(words[0])
            if (len(words) >= 2 and len(words[0]) <= 3 and words[0].isalpha()
                    and stem.decode("utf-8", "surrogateescape").casefold().startswith(words[0] + ":")):
                titles.add(" ".join(words[:2]))
            for first, second in zip(words, words[1:], strict=False):
                if len(first) >= 4 and len(second) >= 4 and not first.isdigit() and not second.isdigit():
                    pairs.add(first + " " + second)
            if key.startswith((b"local_tag_", b"local_pilot_")):
                continue
            names.add(normalize_name(name))
            if (key.endswith(b"_pair") or key.startswith(b"local_dataset_")
                    or key.startswith((b"local_audio_", b"local_epub_", b"local_reading_")) or name != part):
                names.add(normalize_name(os.path.splitext(name)[0]))
    if (not (titles or names or pilot_tags or series_tags or path_characters)
            or "" in titles | names | pilot_tags | series_tags | common_pairs or b"" in path_characters):
        raise ValueError("Empty local book mapping or path")
    # A pair of year-like numbers alone is not a name.
    names = {name for name in names if not re.fullmatch(r"\d{4} \d{4}", name)}
    names |= pairs - common_pairs
    # Slugs can omit the conjunction entirely. Keep the spelled-out form too.
    names |= {name.replace(" and ", " ") for name in names}
    # Short numeric tags need the number attached. Otherwise a common
    # three-letter abbreviation followed by a count looks like a book.
    short = {n for n in names if len(n) <= 4 and re.fullmatch(r"[a-z]+\d+", n)}
    names -= short
    compact = {name.replace(" ", "").encode() for name in names}
    tags = [(tag.replace(" ", "").encode(), re.compile(r"[\s_-]*".join(map(re.escape, tag.replace(" ", "")))))
            for tag in series_tags]
    tags.extend((tag.replace(" ", "").encode(), re.compile(re.escape(tag) + r"[\s_-]*s[0-9]{8}"))
                for tag in pilot_tags)
    tags.extend((tag.encode(), re.compile(re.sub(r"(?<=\D)(?=\d)", "[-_]*", tag))) for tag in short)

    for title in titles:
        # Underscores delimit slugs. Require the catalog marker after
        # numeric titles so ordinary quantities do not trigger the guard.
        pattern = r"[\W_]*".join(map(re.escape, title.split()))
        end = "--" if title.isdigit() else r"(?![^\W_])"
        key = title.replace(" ", "")
        tags.append((key.encode(), re.compile(r"(?<![^\W_])" + pattern + end)))

    def matches(raw, *, lexicon=False):
        text = raw.decode("utf-8", "surrogateescape").casefold()
        if lexicon:
            # Dictionary headwords can also be series names. Keep checking
            # every other field, including examples and model prose.
            for word in headwords:
                text = text.replace(f'"term": "{word}"', '')
        if "base64," in text:
            text = re.sub(r"data:image/[a-z0-9.+-]+;base64,[a-z0-9+/=]+", "", text)
        joined = re.sub(r"[\W_]+", "", text.replace("&", " and ")).encode()
        if any(name in joined for name in compact):
            return True
        return any(key in joined and pattern.search(text) for key, pattern in tags)

    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root,
                                    env=get_isolated_git_environment()).split(b"\0")
    hits = 0
    for raw in filter(None, paths):
        path = root / os.fsdecode(raw)
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        lexicon = path.name.startswith(("lexicon_", "respelling_")) and path.suffix == ".json"
        if path_characters:
            filename = normalize_name(raw).replace(" ", "").encode()
            if any(character in filename for character in path_characters):
                hits += 1
                continue
        hits += matches(raw) or matches(data, lexicon=lexicon)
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
                "compound": b"SampleOrbital",
                "prefix": b"resampleorbit",
                "short_joined": b"oxcart",
                "short_number": b"toy2",
            }
            for name, data in records.items():
                (root / name).write_bytes(data)
            subprocess.run(["git", "add", "--", *records], cwd=root, env=env, check=True)
            self.assertEqual(len(records), count_tracked_matches(root))
            (root / "safe").write_bytes(b"Sample other orbit local_book_a $APP/uploads/Other.txt")
            subprocess.run(["git", "add", "safe"], cwd=root, env=env, check=True)
            self.assertEqual(len(records), count_tracked_matches(root))

    def test_private_parts_match_in_filenames_and_prose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_audio_001\tPilot Blue Sun.mp3\n"
                b"local_series_lexicon_101\tMoonbeam\n"
                b"local_series_102\tAda Example\n"
                b"local_tag_01\titem18\n")
            records = {
                "moonbeamatari.mp3": "",
                "prose": "The model mentioned Moonbeam in its answer.",
                "joined": "prefixMOONBEAMsuffix",
                "author": "byADA_- ExampleVolume",
                "stem": "prepilot-BLUE_sunpost",
                "tag": "xITEM18suffix",
                "split": "beforeitem-18after",
                "lexicon_name.json": '{"term": "Ada Example"}',
                "lexicon_example.json": '{"term": "Moonbeam", "note": "also Moonbeam"}',
            }
            for name, content in records.items():
                (root / name).write_text(content)
            (root / "lexicon_words.json").write_text('{"term": "Moonbeam"}')
            (root / "control").write_text('{"item": 18, "moon": "blue"}')
            subprocess.run(["git", "add", "--", *records, "control", "lexicon_words.json"],
                           cwd=root, env=env, check=True)
            self.assertEqual(len(records), count_tracked_matches(root))

    def test_short_title_boundaries_in_prose_and_slugs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_text(
                "local_source_001\tAb:Zeta Moonfall Story Vol 3.epub\n"
                "local_dataset_001\t47 Fortyseven Vol 2.zip\n"
                "local_title_001\tOx Fern\n"
                "local_title_002\t53\n"
                "local_source_002\t星:灯台 Pilot Vol 3.epub\n", encoding="utf-8")
            (root / "record").touch()
            subprocess.run(["git", "add", "record"], cwd=root, env=env, check=True)
            for value, expected in (
                ("Ab:Zeta judges", 1), ("test_abzeta_retry", 1), ("AB-ZETA", 1),
                ("星_灯台", 1), ("星灯台", 1), ("前星灯台", 0),
                ("47-- (two readers)", 1), ("53--", 1), ("ox_fern", 1), ("OxFern", 1),
                ("cab zeta", 0), ("ab zetabyte", 0), ("box fern", 0), ("ox ferns", 0),
                ("147--", 0), ("x53--", 0), ("47 items and 53 items", 0),
            ):
                with self.subTest(value=value):
                    (root / "record").write_text(value, encoding="utf-8")
                    self.assertEqual(expected, count_tracked_matches(root))

    def test_short_title_rule_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_text(
                "local_source_001\tAbc:Zeta Moonfall Story Vol 3.epub\n"
                "local_dataset_001\t147 Fortyseven Vol 2.zip\n"
                "local_title_001\t53\n"
                "local_book_a\t12 34\n", encoding="utf-8")
            (root / "record").touch()
            subprocess.run(["git", "add", "record"], cwd=root, env=env, check=True)
            for value, expected in (
                ("Abc:Zeta judges", 1), ("147--", 1), ("12 34", 1),
                ("53-", 0), ("147-", 0),
            ):
                with self.subTest(value=value):
                    (root / "record").write_text(value, encoding="utf-8")
                    self.assertEqual(expected, count_tracked_matches(root))
            (root / MAPPING).write_text("local_title_001\t--\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                count_tracked_matches(root)

    def test_number_pairs_are_not_partial_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_book_a\t1234 5678\n"
                b"local_dataset_001\tDemo 2345 6789 Archive.zip\n")
            (root / "report").touch()
            subprocess.run(["git", "add", "report"], cwd=root, env=env, check=True)
            for pair in (b"1234 5678", b"2345 6789"):
                with self.subTest(pair=pair):
                    (root / "report").write_bytes(pair)
                    self.assertEqual(0, count_tracked_matches(root))

    def test_path_character_in_parent_directory_counts_once_per_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_path_character_001\tExampleton\nlocal_book_a\tCopper Orbit\n")
            folder = root / "Exampleton"
            folder.mkdir()
            record = folder / "record"
            record.touch()
            subprocess.run(["git", "add", "Exampleton/record"], cwd=root, env=env, check=True)
            self.assertEqual(1, count_tracked_matches(root))
            record.write_bytes(b"Copper Orbit")
            self.assertEqual(1, count_tracked_matches(root))

    def test_partial_names_in_comments_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_dataset_001\tEarly Silver Lantern Pilot.zip\n"
                b"local_dataset_002\tCloudlet.zip\n"
                b"local_audio_001\tCover.wav|Late Copper Orbit North.mp3\n"
                b"local_tag_02\tExtra Azure Comet\n"
                b"local_book_a\tExtra Dawn Reed.epub\n")
            records = {
                "comment.sh": b"# Recorded SILVER\n# Lantern here",
                "prefixCopper_OrbitSuffix.txt": b"",
                "tag": b"azure-comet",
                "single": b"cloudlet",
                "minimum": b"dawn reed",
                "first": b"EarlySilver",
                "last": b"lantern pilot",
            }
            for name, content in records.items():
                (root / name).write_bytes(content)
            (root / "control").write_bytes(b"silver other lantern, copper north, pilot.zip, reed epub")
            subprocess.run(["git", "add", "--", *records, "control"], cwd=root, env=env, check=True)
            self.assertEqual(len(records), count_tracked_matches(root))

    def test_common_pairs_do_not_exempt_whole_names_or_other_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(
                b"local_book_a\tEarly Silver Lantern\n"
                b"local_book_b\tCopper Orbit\n"
                b"local_common_pair_1\tEarly Silver\n"
                b"local_common_pair_2\tCopper Orbit\n"
                b"local_path_character_001\tExampleton\n")
            (root / "safe").write_bytes(b"early silver, Exampleton")
            subprocess.run(["git", "add", "safe"], cwd=root, env=env, check=True)
            self.assertEqual(0, count_tracked_matches(root))
            (root / "full").write_bytes(b"copper_orbit")
            (root / "partial").write_bytes(b"silver lantern")
            (root / "report_Exampleton.json").touch()
            subprocess.run(["git", "add", "full", "partial", "report_Exampleton.json"],
                           cwd=root, env=env, check=True)
            self.assertEqual(3, count_tracked_matches(root))

    def test_exclusions_preserve_names_outside_headwords_and_image_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(b"local_series_lexicon_001\tMoonbeam\n")
            image = b'<img src="data:image/png;base64,Moonbeam">'
            (root / "respelling_words.json").write_bytes(b'{"term": "Moonbeam"}')
            (root / "image").write_bytes(image)
            subprocess.run(["git", "add", "respelling_words.json", "image"], cwd=root, env=env, check=True)
            self.assertEqual(0, count_tracked_matches(root))
            records = {
                "other.json": b'{"term": "Moonbeam"}',
                "lexicon_words.json": b'{"note": "Moonbeam"}',
                "page": image + b"Moonbeam",
            }
            for expected, (name, content) in enumerate(records.items(), 1):
                with self.subTest(name=name):
                    (root / name).write_bytes(content)
                    subprocess.run(["git", "add", name], cwd=root, env=env, check=True)
                    self.assertEqual(expected, count_tracked_matches(root))

    def test_short_id_needs_attached_digits_or_a_slug_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = get_isolated_git_environment()
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            (root / MAPPING).write_bytes(b"local_series_001\tab12\n")
            for text in ("ab12", "ab-12", "ab_12", "ab 12"):
                with self.subTest(text=text):
                    (root / "record").write_text(text)
                    subprocess.run(["git", "add", "record"], cwd=root, env=env, check=True)
                    self.assertEqual(int(text != "ab 12"), count_tracked_matches(root))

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
