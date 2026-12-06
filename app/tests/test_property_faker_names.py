"""Speaker-name properties fed by realistic synthetic names in many scripts.

The hand-written word list in ``test_property_speaker_identity`` covers the
Unicode rules one letter at a time. These properties run the same rules, and the
callers built on them, over whole names as people write them: Turkish and
Vietnamese diacritics, honorifics such as ``Prof.`` and ``Dr.``, Indic vowel
signs and conjuncts, Thai, Arabic, Hebrew, CJK, kana and Hangul. The names come
from ``fixtures/faker_names.json``, which ``tools/generate_faker_names.py`` drew
once from a pinned Faker. They are synthetic, not book text. The suite never
imports Faker, so a Faker release cannot change what these tests see.

Two properties exclude a known open bug. ``OpenBugTests`` checks that each
excluded case still fails, so the exclusion is removed when the bug is fixed:

* #2665: a dotless ``ı`` (Turkish, Azerbaijani) changes the identity key when
  the name is uppercased.
* #2666: ``find_nicknames`` cuts abugida names at vowel signs, so unrelated
  lines count as name co-occurrence.

Deterministic and bounded for CI: ``tests/hypothesis_profile.py``.
"""
import contextlib
import io
import itertools
import json
import sys
import unicodedata
import unittest
from pathlib import Path

from hypothesis import assume, given, strategies as st

from tests import hypothesis_profile
from tests.test_chunk_sentence_boundaries import chunk_texts, place_at_tts_cap
import find_nicknames
import qwen_align
from repair_voice_config import find_splits
from silent_word_characters import remove_silent_word_characters
from speaker_identity import (_CANDRABINDU_ANUSVARA, _identity_key, get_normalized_speaker_label,
                              resolve_speaker_label)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "faker_names.json")
                     .read_text(encoding="utf-8"))
NAMES = FIXTURE["names"]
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

# #2665: excluded from the key and resolve properties until it is fixed.
DOTLESS_I = "ı"
KEY_NAMES = sorted({name for pool in NAMES.values() for name in pool if DOTLESS_I not in name})

# #2666: scripts whose names find_nicknames splits at vowel signs.
NICKNAME_SPLIT_SCRIPTS = frozenset({"devanagari", "bengali", "gujarati", "oriya", "tamil",
                                    "sinhala", "thai"})

_ANUSVARA_TO_CANDRABINDU = {}
for _candrabindu, _anusvara in _CANDRABINDU_ANUSVARA.items():
    _ANUSVARA_TO_CANDRABINDU.setdefault(_anusvara, _candrabindu)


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


def get_name_variants(name):
    """Spellings of ``name`` that must resolve to it: re-encodings, case, nasal signs, accents."""
    variants = {"NFD": unicodedata.normalize("NFD", name), "upper": name.upper(),
                "lower": name.lower()}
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
COMPANY_SUFFIXES = ("Co.", "Inc.", "Ltd.", "Corp.")  # "Bros." is a known leftover: #2658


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

    def test_nickname_groups_cover_every_script(self):
        self.assertEqual(set(NAMES), {group[0] for group in NICKNAME_GROUPS})


class OpenBugTests(unittest.TestCase):
    """The excluded cases still fail. When one of these fails, drop its exclusion."""

    def test_2665_dotless_i_still_changes_the_key_when_uppercased(self):
        dotless = [name for pool in NAMES.values() for name in pool if DOTLESS_I in name]
        self.assertTrue(dotless)
        for name in dotless:
            with self.subTest(name=name):
                self.assertNotEqual(_identity_key(name), _identity_key(name.upper()))

    def test_2666_abugida_names_still_fabricate_cooccurrence(self):
        failing = {group[0] for group in NICKNAME_GROUPS
                   if get_cooccurrence(group[1:3], f"{group[3]} and {group[4]} met.")}
        self.assertTrue(failing)
        self.assertLessEqual(failing, NICKNAME_SPLIT_SCRIPTS)


class IdentityKeyTests(unittest.TestCase):
    @given(st.sampled_from(KEY_NAMES))
    def test_re_encodings_and_case_share_one_key(self, name):
        expected = _identity_key(name)
        variants = [name.lower(), name.upper(), name.casefold(), name.title(), name.swapcase(),
                    unicodedata.normalize("NFD", name), unicodedata.normalize("NFC", name)]
        if unicodedata.normalize("NFKC", name) == unicodedata.normalize("NFC", name):
            variants.append(unicodedata.normalize("NFKC", name))
        for variant in variants:
            self.assertEqual(expected, _identity_key(variant), repr(variant))


class ResolutionTests(unittest.TestCase):
    @given(st.lists(st.sampled_from(KEY_NAMES), min_size=2, max_size=6, unique=True))
    def test_every_spelling_of_a_label_resolves_to_it(self, labels):
        keys = [_identity_key(label) for label in labels]
        for label in labels:
            if keys.count(_identity_key(label)) != 1:
                continue  # an intended fold (José/Jose): main's key decides, see speaker_identity
            self.assertEqual(label, resolve_speaker_label(label, labels))
            for kind, variant in get_name_variants(label).items():
                self.assertEqual(label, resolve_speaker_label(variant, labels),
                                 f"{kind}: {variant!r}")

    @given(st.lists(st.sampled_from(KEY_NAMES), min_size=1, max_size=6, unique=True))
    def test_find_splits_groups_each_name_with_its_other_spelling(self, names):
        keys = [_identity_key(name) for name in names]
        names = [name for name, key in zip(names, keys) if keys.count(key) == 1]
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
    @given(st.sampled_from(NICKNAME_GROUPS))
    def test_a_line_naming_both_speakers_is_evidence(self, group):
        _script, a, b, _c, _d = group
        line = f"{a} and {b} met."
        self.assertEqual([line], get_cooccurrence((a, b), line))

    @given(st.sampled_from([group for group in NICKNAME_GROUPS
                            if group[0] not in NICKNAME_SPLIT_SCRIPTS]))
    def test_a_line_naming_neither_speaker_is_not_evidence(self, group):
        # #2666 scripts are excluded; OpenBugTests keeps them failing on purpose.
        _script, a, b, c, d = group
        self.assertEqual([], get_cooccurrence((a, b), f"{c} and {d} met."))


class CompanyJunctionTests(unittest.TestCase):
    @given(st.sampled_from(COMPANY_BASES), st.sampled_from(COMPANY_SUFFIXES),
           st.sampled_from(("And", "and", "&")), st.sampled_from(("stop", "nostop")))
    def test_a_company_suffix_before_and_is_never_a_tts_cut(self, base, suffix, joiner, mode):
        # #2546 with names from many scripts in place of "Vale". The junction
        # sits at offset 480 under the default 500-character cap.
        left = f"They hired {base} {suffix}"
        prior, source = place_at_tts_cap(left, f"{joiner} Sons supplied copper wire by the crate.",
                                         mode)
        ends = [end for _start, end in qwen_align.split_sentences(
            source, accept_ambiguous_starts=True)]
        self.assertNotIn(480, ends)
        # The earlier sentence end takes the cut, or the bounded word cut when
        # the window has none. TTS text reads "&" as "and".
        cut = len(prior) if mode == "stop" else source.rindex(" ", 0, 500) + 1
        self.assertEqual(source[:cut].replace("&", "and"), chunk_texts(source, 500)[0])


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual({
            "IdentityKeyTests.test_re_encodings_and_case_share_one_key",
            "ResolutionTests.test_every_spelling_of_a_label_resolves_to_it",
            "ResolutionTests.test_find_splits_groups_each_name_with_its_other_spelling",
            "NicknameEvidenceTests.test_a_line_naming_both_speakers_is_evidence",
            "NicknameEvidenceTests.test_a_line_naming_neither_speaker_is_not_evidence",
            "CompanyJunctionTests.test_a_company_suffix_before_and_is_never_a_tts_cut",
        }, set(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
