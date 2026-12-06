"""Speaker-name properties fed by realistic synthetic names in many scripts.

The hand-written word list in ``test_property_speaker_identity`` covers the
Unicode rules one letter at a time. These properties run the same rules, and the
callers built on them, over whole names as people write them: Turkish and
Vietnamese diacritics, honorifics such as ``Prof.`` and ``Dr.``, Indic vowel
signs and conjuncts, Thai, Arabic, Hebrew, CJK, kana and Hangul. The names come
from ``fixtures/faker_names.json``, which ``tools/generate_faker_names.py`` drew
once from a pinned Faker. They are synthetic, not book text. The suite never
imports Faker, so a Faker release cannot change what these tests see.

Two open bugs are excluded case by case, never by whole name or whole script.
``OpenBugTests`` checks that EACH excluded case still fails, so a fix for one
name or one script turns it red and that case's exclusion has to go:

* #2665: a dotless ``ı`` (Turkish, Azerbaijani) changes the identity key when
  the name is uppercased. Only the ``upper`` and ``swapcase`` spellings of
  those names are excluded; the names stay in every property.
* #2666: ``find_nicknames`` cuts abugida names at vowel signs, so unrelated
  lines count as name co-occurrence. The groups that fail today are frozen in
  ``OPEN_2666_GROUPS``; every other group, Tamil and Thai included, is tested.

Deterministic and bounded for CI: ``tests/hypothesis_profile.py``.
"""
import contextlib
import importlib.util
import io
import itertools
import json
import sys
import tempfile
import types
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from hypothesis import assume, given, strategies as st

from tests import hypothesis_profile
from tests.test_chunk_sentence_boundaries import chunk_texts, place_at_tts_cap
import find_nicknames
import qwen_align
from repair_voice_config import find_splits
from silent_word_characters import remove_silent_word_characters
from speaker_identity import (_CANDRABINDU_ANUSVARA, _identity_key, _is_identity_mark,
                              get_normalized_speaker_label, resolve_speaker_label)

REPO = Path(__file__).resolve().parent.parent.parent
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "faker_names.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
NAMES = FIXTURE["names"]
ALL_NAMES = sorted({name for pool in NAMES.values() for name in pool})
COMPANY_BASES = FIXTURE["company_bases"]

# Unicode name prefixes of the letters each pool must be written in.
SCRIPT_LETTERS = {
    "latin_diacritic": ("LATIN",), "latin_plain": ("LATIN",), "cyrillic": ("CYRILLIC",),
    "greek": ("GREEK",), "devanagari": ("DEVANAGARI",), "bengali": ("BENGALI",),
    "gujarati": ("GUJARATI",), "oriya": ("ORIYA",), "tamil": ("TAMIL",),
    "sinhala": ("SINHALA",), "thai": ("THAI",), "hebrew": ("HEBREW",),
    "arabic": ("ARABIC",), "georgian": ("GEORGIAN",), "armenian": ("ARMENIAN",),
    "cjk": ("CJK", "HIRAGANA", "KATAKANA"), "kana": ("KATAKANA", "HIRAGANA"),
    "hangul": ("HANGUL",),
}

# #2665: these spellings of a name with a dotless ı get another identity key.
DOTLESS_I = "ı"
OPEN_2665_KEY_SPELLINGS = frozenset({"upper", "swapcase"})
OPEN_2665_RESOLVE_SPELLINGS = frozenset({"upper"})

# #2666: (script, speaker a, speaker b, name c, name d) groups for which the line
# "c and d met." counts as co-occurrence of a and b today. Frozen from the
# fixture; OpenBugTests fails as soon as any one of them stops failing.
OPEN_2666_GROUPS = frozenset({
    ('bengali', 'অভি তালুকদার', 'সুরভি খান', 'মিলা আলি', 'মোস্তাফিজ'),
    ('devanagari', 'अमृता', 'आनन्दा डी’सोउज़ाजी', 'अमोल', 'अवन्ती चतुर्वेदीजी'),
    ('devanagari', 'अमृता', 'इन्द्र', 'अवन्ती चतुर्वेदीजी', 'आनन्दा डी’सोउज़ाजी'),
    ('gujarati', 'અંકિતા ચૌધરી', 'દિનેશ', 'ગુપ્તા', 'મુકેશ'),
    ('gujarati', 'અંકિતા ચૌધરી', 'શર્મા', 'દિનેશ', 'મુકેશ'),
    ('gujarati', 'અંકિતા ચૌધરી', 'શ્રી માન શેખર પટેલ', 'મુકેશ', 'શર્મા'),
    ('gujarati', 'ગુપ્તા', 'મુકેશ', 'શ્રી માન શેખર પટેલ', 'શ્વેતા'),
    ('oriya', 'ଗୌତମ', 'ପ୍ରିୟଦର୍ଶୀ ଘଡ଼େଇ', 'ବିଭୂତିଭୂଷଣ', 'ଶ୍ରୀ ଅଖିଳ ଗମାଙ୍ଗ'),
    ('oriya', 'ଗୌତମ', 'ସତ୍ୟନାରାୟଣ', 'ଶ୍ରୀ ଅଖିଳ ଗମାଙ୍ଗ', 'ସାମନ୍ତରାୟ'),
    ('oriya', 'ଚକ୍ରବର୍ତ୍ତୀ', 'ଶ୍ରୀ ଅଖିଳ ଗମାଙ୍ଗ', 'ପ୍ରିୟଦର୍ଶୀ ଘଡ଼େଇ', 'ବିଭୂତିଭୂଷଣ'),
    ('oriya', 'ଚକ୍ରବର୍ତ୍ତୀ', 'ସତ୍ୟନାରାୟଣ', 'ବିଭୂତିଭୂଷଣ', 'ଶ୍ରୀ ଅଖିଳ ଗମାଙ୍ଗ'),
    ('sinhala', 'ඉන්දිකා', 'මියුරු', 'සමරවීර', 'සශිකා හෙට්ටිආරච්චි'),
})

_ANUSVARA_TO_CANDRABINDU = {}
for _candrabindu, _anusvara in _CANDRABINDU_ANUSVARA.items():
    _ANUSVARA_TO_CANDRABINDU.setdefault(_anusvara, _candrabindu)


def is_open_2665(name, spelling, open_spellings):
    return DOTLESS_I in name and spelling in open_spellings


def get_whole_tokens(name):
    """Casefolded words of ``name``, keeping combining marks with their letter."""
    tokens, current = set(), ""
    for char in remove_silent_word_characters(name).casefold() + " ":
        if (char.isalpha() or (current and unicodedata.category(char) in ("Mn", "Mc", "Me"))
                or (current and char == "'")):
            current += char
        else:
            if current.strip("'"):
                tokens.add(current.strip("'"))
            current = ""
    return tokens


def get_key_variants(name):
    """Re-encodings and case changes of ``name`` that must keep its identity key."""
    variants = {"lower": name.lower(), "upper": name.upper(), "casefold": name.casefold(),
                "title": name.title(), "swapcase": name.swapcase(),
                "NFD": unicodedata.normalize("NFD", name), "NFC": unicodedata.normalize("NFC", name)}
    if unicodedata.normalize("NFKC", name) == variants["NFC"]:
        variants["NFKC"] = unicodedata.normalize("NFKC", name)
    return variants


def get_name_variants(name):
    """Spellings of ``name`` that must resolve to it: re-encodings, case, mark order,
    nasal signs, accents."""
    variants = {"NFD": unicodedata.normalize("NFD", name), "upper": name.upper(),
                "lower": name.lower()}
    # Thai, Lao and Indic marks can be typed in either order after a letter;
    # speaker_identity sorts each run so both orders are one speaker.
    reordered = get_reversed_mark_runs(name)
    if reordered != unicodedata.normalize("NFC", name):
        variants["mark order"] = reordered
    nasal = "".join(_ANUSVARA_TO_CANDRABINDU.get(char, _CANDRABINDU_ANUSVARA.get(char, char))
                    for char in name)
    if nasal != name:
        variants["nasal sign"] = nasal
    letters = [char for char in name if char.isalpha()]
    if letters and all(unicodedata.name(unicodedata.normalize("NFD", char)[0], "")
                       .startswith(("LATIN", "GREEK", "CYRILLIC")) for char in letters):
        variants["accents dropped"] = "".join(
            char for char in unicodedata.normalize("NFD", name)
            if unicodedata.category(char) != "Mn")
    return variants


def get_reversed_mark_runs(name):
    """``name`` with each run of identity marks typed in the reverse order."""
    out, run = [], []
    for char in unicodedata.normalize("NFC", name):
        if _is_identity_mark(char):
            run.append(char)
            continue
        out.extend(reversed(run))
        out.append(char)
        run = []
    out.extend(reversed(run))
    return "".join(out)


def get_cooccurrence(speakers, line):
    entries = [{"speaker": speaker, "text": "Hello."} for speaker in speakers]
    entries.append({"speaker": "NARRATOR", "text": line})
    return find_nicknames.collect_context(entries)[2]


def build_nickname_groups(per_script=12):
    """(script, a, b, c, d): speakers a, b and two other names sharing no word with them."""
    groups = []
    for script, pool in sorted(NAMES.items()):
        pool = [name for name in pool if get_normalized_speaker_label(name) == name]
        found = 0
        for a, b in itertools.combinations(pool, 2):
            if found == per_script:
                break
            speakers = get_whole_tokens(a) | get_whole_tokens(b)
            if (not find_nicknames._name_tokens(a) or not find_nicknames._name_tokens(b)
                    or set(find_nicknames._name_tokens(a)) & set(find_nicknames._name_tokens(b))
                    or get_whole_tokens(a) & get_whole_tokens(b)):
                continue
            others = [name for name in pool if name not in (a, b)
                      and not get_whole_tokens(name) & (speakers | {"and", "met"})]
            if len(others) >= 2:
                groups.append((script, a, b, others[found % len(others)],
                               others[(found + 1) % len(others)]))
                found += 1
    return groups


NICKNAME_GROUPS = build_nickname_groups()
TESTED_NICKNAME_GROUPS = [group for group in NICKNAME_GROUPS if group not in OPEN_2666_GROUPS]
COMPANY_SUFFIXES = ("Co.", "Inc.", "Ltd.", "Corp.")  # "Bros." is a known leftover: #2658


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_faker_names_under_test", REPO / "tools" / "generate_faker_names.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FixtureTests(unittest.TestCase):
    def test_each_pool_is_written_in_its_script(self):
        # The locale code is not evidence: every name must use its pool's letters.
        self.assertEqual(set(SCRIPT_LETTERS), set(NAMES))
        for script, pool in NAMES.items():
            self.assertGreaterEqual(len(pool), 8, script)
            for name in pool:
                with self.subTest(script=script, name=name):
                    self.assertTrue(any(unicodedata.name(char, "").startswith(SCRIPT_LETTERS[script])
                                        for char in name if char.isalpha()))
        self.assertTrue(any(len(unicodedata.normalize("NFD", name)) > len(name)
                            for name in NAMES["latin_diacritic"]))

    def test_no_two_names_share_an_identity_key(self):
        # The pinned draw holds no intended fold such as José/Jose, so a key
        # that merges any two of these names over-folds: it would make two
        # people one speaker. This is what catches a key that collapses names.
        by_key = {}
        for name in ALL_NAMES:
            by_key.setdefault(_identity_key(name), []).append(name)
        self.assertEqual([], [names for names in by_key.values() if len(names) > 1])

    def test_nickname_groups_cover_every_script(self):
        # Every script, Tamil and Thai included, keeps groups in the tested set.
        self.assertEqual(set(NAMES), {group[0] for group in TESTED_NICKNAME_GROUPS})


class OpenBugTests(unittest.TestCase):
    """Each excluded case still fails. When one passes, drop that case's exclusion."""

    def test_2665_each_excluded_dotless_i_spelling_still_fails(self):
        dotless = [name for name in ALL_NAMES if DOTLESS_I in name]
        self.assertTrue(dotless)
        for name in dotless:
            key_variants = get_key_variants(name)
            for spelling in sorted(OPEN_2665_KEY_SPELLINGS):
                with self.subTest(name=name, key_spelling=spelling):
                    self.assertNotEqual(_identity_key(name), _identity_key(key_variants[spelling]))
            name_variants = get_name_variants(name)
            for spelling in sorted(OPEN_2665_RESOLVE_SPELLINGS):
                with self.subTest(name=name, resolve_spelling=spelling):
                    self.assertNotEqual(name, resolve_speaker_label(name_variants[spelling], [name]))

    def test_2666_each_frozen_group_still_fabricates_cooccurrence(self):
        # A group missing from NICKNAME_GROUPS means the fixture or the grouping
        # changed: refreeze OPEN_2666_GROUPS from the failing groups.
        self.assertTrue(OPEN_2666_GROUPS)
        self.assertLessEqual(OPEN_2666_GROUPS, set(NICKNAME_GROUPS))
        for group in sorted(OPEN_2666_GROUPS):
            with self.subTest(group=group):
                self.assertTrue(get_cooccurrence(group[1:3], f"{group[3]} and {group[4]} met."))


class IdentityKeyTests(unittest.TestCase):
    @given(st.sampled_from(ALL_NAMES))
    def test_re_encodings_and_case_share_one_key(self, name):
        expected = _identity_key(name)
        for spelling, variant in get_key_variants(name).items():
            if is_open_2665(name, spelling, OPEN_2665_KEY_SPELLINGS):
                continue
            self.assertEqual(expected, _identity_key(variant), f"{spelling}: {variant!r}")


class ResolutionTests(unittest.TestCase):
    def test_every_spelling_of_every_fixture_name_resolves_to_it(self):
        # The property below draws a few label sets; this walks every name, so
        # the rare spellings (mark order, nasal sign) are always reached.
        spellings = set()
        for name in ALL_NAMES:
            for spelling, variant in get_name_variants(name).items():
                if is_open_2665(name, spelling, OPEN_2665_RESOLVE_SPELLINGS):
                    continue
                spellings.add(spelling)
                with self.subTest(name=name, spelling=spelling):
                    self.assertEqual(name, resolve_speaker_label(variant, [name]))
        self.assertLessEqual({"mark order", "nasal sign", "accents dropped"}, spellings)

    @given(st.lists(st.sampled_from(ALL_NAMES), min_size=2, max_size=6, unique=True))
    def test_every_spelling_of_a_label_resolves_to_it(self, labels):
        for label in labels:
            self.assertEqual(label, resolve_speaker_label(label, labels))
            for spelling, variant in get_name_variants(label).items():
                if is_open_2665(label, spelling, OPEN_2665_RESOLVE_SPELLINGS):
                    continue
                self.assertEqual(label, resolve_speaker_label(variant, labels),
                                 f"{spelling}: {variant!r}")

    @given(st.lists(st.sampled_from(ALL_NAMES), min_size=1, max_size=6, unique=True))
    def test_find_splits_groups_each_name_with_its_other_spelling(self, names):
        config, expected = {}, []
        for index, name in enumerate(names):
            config[name] = {"type": "custom", "voice": f"voice-{index}-a"}
        for index, name in enumerate(names):
            variant = name.upper() if name.upper() != name else unicodedata.normalize("NFD", name)
            if variant in config or get_normalized_speaker_label(variant) != variant:
                continue
            config[variant] = {"type": "custom", "voice": f"voice-{index}-b"}
            expected.append(sorted((name, variant)))
        assume(expected)
        with contextlib.redirect_stdout(io.StringIO()):
            splits = find_splits(config, {}, {})
        self.assertEqual(sorted(expected), sorted(sorted(split["keys"]) for split in splits))


class NicknameEvidenceTests(unittest.TestCase):
    # These walk every group: a sample of 216 groups missed a change that broke
    # one script's names (#2671). The full walk takes a few hundredths of a second.

    def test_a_line_naming_both_speakers_is_evidence(self):
        for group in NICKNAME_GROUPS:
            _script, a, b, _c, _d = group
            line = f"{a} and {b} met."
            with self.subTest(group=group):
                self.assertEqual([line], get_cooccurrence((a, b), line))

    def test_a_line_naming_one_speaker_is_not_evidence(self):
        # Co-occurrence needs two different speakers; one named twice is still one.
        for group in NICKNAME_GROUPS:
            _script, a, b, _c, _d = group
            for speaker in (a, b):
                for template in ("{0} met.", "{0} met {0} again."):
                    with self.subTest(group=group, speaker=speaker, template=template):
                        self.assertEqual([], get_cooccurrence((a, b), template.format(speaker)))

    def test_a_line_naming_neither_speaker_is_not_evidence(self):
        # OPEN_2666_GROUPS are excluded; OpenBugTests keeps them failing on purpose.
        for group in TESTED_NICKNAME_GROUPS:
            _script, a, b, c, d = group
            with self.subTest(group=group):
                self.assertEqual([], get_cooccurrence((a, b), f"{c} and {d} met."))


class CompanyJunctionTests(unittest.TestCase):
    @given(st.sampled_from(COMPANY_BASES), st.sampled_from(COMPANY_SUFFIXES),
           st.sampled_from(("And", "and", "&")), st.sampled_from(("stop", "nostop")))
    def test_a_company_suffix_before_and_is_never_a_sentence_cut(self, base, suffix, joiner, mode):
        # #2546 with names from many scripts in place of "Vale". The junction
        # sits at offset 480 under the default 500-character cap.
        left = f"They hired {base} {suffix}"
        prior, source = place_at_tts_cap(left, f"{joiner} Sons supplied copper wire by the crate.",
                                         mode)
        ends = [end for _start, end in qwen_align.split_sentences(
            source, accept_ambiguous_starts=True)]
        self.assertNotIn(len(prior + left), ends)
        # The earlier sentence end takes the cut, or the bounded word cut when
        # the window has none. TTS text reads "&" as "and".
        cut = len(prior) if mode == "stop" else source.rindex(" ", 0, 500) + 1
        self.assertEqual(source[:cut].replace("&", "and"), chunk_texts(source, 500)[0])

    @given(st.sampled_from(COMPANY_BASES), st.sampled_from(COMPANY_SUFFIXES))
    def test_a_company_suffix_before_a_sentence_starter_ends_the_sentence(self, base, suffix):
        # #2495: the same suffixes do end a TTS sentence when a new one starts.
        left = f"They hired {base} {suffix}"
        ends = [end for _start, end in qwen_align.split_sentences(
            f"{left} The crew left at dawn.", accept_ambiguous_starts=True)]
        self.assertIn(len(left), ends)


class GeneratorTests(unittest.TestCase):
    """tools/generate_faker_names.py, run without Faker: these tests never import it."""

    def setUp(self):
        self.generator = load_generator()
        self.output = io.StringIO()

    def run_main(self, *argv):
        with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output):
            return self.generator.main(list(argv))

    def test_the_pin_is_a_fixture_requirement_that_ci_does_not_install(self):
        self.assertEqual(REPO / "app" / "requirements-fixtures.txt", self.generator.REQUIREMENTS)
        self.assertEqual(FIXTURE["faker"], self.generator.get_pinned_version())
        test_requirements = (REPO / "app" / "requirements-test.txt").read_text(encoding="utf-8")
        self.assertNotRegex(test_requirements, r"(?im)^\s*faker\b")
        for workflow in sorted((REPO / ".github" / "workflows").glob("*.yml")):
            with self.subTest(workflow=workflow.name):
                self.assertNotIn("requirements-fixtures", workflow.read_text(encoding="utf-8"))

    def test_a_wrong_faker_version_has_its_own_exit_code(self):
        fake = types.ModuleType("faker")
        fake.VERSION, fake.Faker = "0.0.0", object
        with mock.patch.dict(sys.modules, {"faker": fake}):
            self.assertEqual(self.generator.EXIT_WRONG_FAKER, self.run_main("--check"))
        self.assertIn("0.0.0", self.output.getvalue())

    def test_a_missing_faker_has_the_wrong_faker_exit_code(self):
        with mock.patch.dict(sys.modules, {"faker": None}):
            self.assertEqual(self.generator.EXIT_WRONG_FAKER, self.run_main("--check"))

    def test_a_stale_fixture_exits_1_and_a_current_one_0(self):
        self.assertEqual((1, 3), (self.generator.EXIT_STALE, self.generator.EXIT_WRONG_FAKER))
        with mock.patch.object(self.generator, "build_fixture", return_value=dict(FIXTURE, seed=0)):
            self.assertEqual(self.generator.EXIT_STALE, self.run_main("--check"))
        with mock.patch.object(self.generator, "build_fixture", return_value=FIXTURE):
            self.assertEqual(0, self.run_main("--check"))

    def test_the_fixture_is_written_with_lf_line_ends_on_every_platform(self):
        # Write as Windows does: text mode with no newline argument turns "\n"
        # into "\r\n". .gitattributes keeps the committed fixture LF on checkout.
        real_write_text = Path.write_text

        def write_text_as_windows(path, data, encoding=None, errors=None, newline=None):
            data = data.replace("\n", "\r\n" if newline is None else newline or "\n")
            return real_write_text(path, data, encoding=encoding, errors=errors, newline="")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "faker_names.json"
            with mock.patch.object(self.generator, "build_fixture", return_value=FIXTURE), \
                    mock.patch.object(self.generator, "FIXTURE", target), \
                    mock.patch.object(Path, "write_text", write_text_as_windows):
                self.assertEqual(0, self.run_main())
            written = target.read_bytes()
        self.assertNotIn(b"\r", written)
        self.assertEqual(FIXTURE_PATH.read_bytes(), written)


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual({
            "IdentityKeyTests.test_re_encodings_and_case_share_one_key",
            "ResolutionTests.test_every_spelling_of_a_label_resolves_to_it",
            "ResolutionTests.test_find_splits_groups_each_name_with_its_other_spelling",
            "CompanyJunctionTests.test_a_company_suffix_before_and_is_never_a_sentence_cut",
            "CompanyJunctionTests.test_a_company_suffix_before_a_sentence_starter_ends_the_sentence",
        }, set(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
