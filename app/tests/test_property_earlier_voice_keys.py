"""An earlier voice stays with its owner when two rows of a cast have names that look alike (#3777, #4792).

`_get_offer_key_lookup` compares MAY with MÁY by spelling only if the usual key stands for two rows. The rows can be in the
cast of today or only in the cast that the builder saved, in any order. If the cast has one name in both Unicode forms,
the exact spelling decides, but the script may still write it in another case or with soft hyphens.
"""
import sys
import unicodedata
import unittest

from hypothesis import example, given, strategies as st

from routers import voice_library
from tests import hypothesis_profile
from tests.test_earlier_voice_offers import OLD, SEPARATED, YARD, dropped, row
from paul_cast_parsing import _DESCRIPTION_JOIN_REASON

PAIRS = (("MÁY", "MAY"), ("RENÉ", "RENE"), ("MR. SMITH", "MR SMITH"), ("ANN ABELL", "ANNA BELL"), ("AN NA", "ANNA"),
         ("RENE\u0301", "REN\u00c9"))
ACCENTED = ("RENÉ", "MÁY", "ZOË", "ÉLODIE", "ŻANETA", "ЙОСИФ", "ガク")
SILENT = ("", "\u00ad", "\u2060")


def get_offers(rows, built, speakers, records):
    document = {"cast": rows, "provenance": {"built_cast": built, "dropped_aliases": records}}
    return [(offer["name"], offer["speakers"]) for offer in voice_library.get_earlier_voices(document, {YARD: OLD}, speakers)]


def get_record(name, reason):
    return dropped(name, YARD, reason) if reason == _DESCRIPTION_JOIN_REASON else dropped(YARD, name, reason)


@st.composite
def script_spellings(draw, name):
    """-> `name` as a script can write it: another case, spaces around it, and characters that nobody sees."""
    text = draw(st.sampled_from([name, name.title(), name.lower()]))
    gaps = draw(st.lists(st.sampled_from(SILENT), min_size=len(text), max_size=len(text)))
    return draw(st.sampled_from(["", " "])) + "".join(letter + gap for letter, gap in zip(text, gaps, strict=True))


class EarlierVoiceKeyProperties(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)

    @example(PAIRS[0], False, SEPARATED[0], [3, 0, 1, 2], [0, 1, 2])
    @example(PAIRS[-1], False, SEPARATED[0], [3, 0, 1, 2], [0, 1, 2])
    @given(st.sampled_from(PAIRS), st.booleans(), st.sampled_from(SEPARATED), st.permutations(range(4)), st.permutations(range(3)))
    def test_two_names_that_look_alike_only_in_the_saved_build_stay_two_people(self, pair, swap, reason, built_order, order):
        """MABEL was MAY, and JUNE was MÁY. Then the user moves JUNE's silent name to the man in the yard, and MABEL is gone.

        He is still the man of the build, so his voice is on offer to TOM. If MÁY counted as MABEL, he would be her."""
        junes, mabels = pair[::-1] if swap else pair
        built = [row("TOM"), row(YARD), row("MABEL", mabels), row("JUNE", junes)]
        rows = [row("TOM"), row(YARD, junes), row("JUNE")]
        self.assertEqual([(YARD, ["TOM"])], get_offers(
            [rows[index] for index in order], [built[index] for index in built_order], ["TOM"], [get_record("TOM", reason)]))

    @example("RENÉ", False, "Re\u00adné", False, False)
    @given(st.sampled_from(ACCENTED), st.booleans(), st.data(), st.booleans(), st.booleans())
    def test_each_unicode_form_of_a_name_keeps_its_own_row(self, name, decompose, data, reverse, in_build_only):
        """The cast has the name in both forms, for two people. The script writes the first one in its own way."""
        forms = [unicodedata.normalize(form, name) for form in ("NFC", "NFD")]
        owner, other = forms[::-1] if decompose else forms
        speaker = data if isinstance(data, str) else data.draw(script_spellings(owner))
        rows = [row("TOM"), row(owner, YARD), row(other, "ROBIN")]
        built = rows
        if in_build_only:
            rows = rows[:2]
        self.assertEqual([(YARD, [speaker])], get_offers(rows[::-1] if reverse else rows, built, ["TOM", speaker, "ROBIN"], []))
        if not in_build_only:
            self.assertEqual([], get_offers(rows[::-1] if reverse else rows, built, ["TOM", other, "ROBIN"], []))


if __name__ == "__main__":
    unittest.main()
