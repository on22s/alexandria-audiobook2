"""Issue #2392: an uncased-script narrator was rejected by is_narrator_attested.

The gate upper-cased the source and required ``(?<!\\w)<name>(?!\\w)``. Uncased
scripts have no upper-case form, and in unspaced scripts (CJK) the adjacent
characters are word characters, so the lookarounds never matched. #2330 fixed
the same bug class for the roster and Pass 2 gates; this reuses that shared
occurrence logic for narrator admission while leaving the cased rule alone.

All text here is synthetic (Rule 27); every case is CPU-only.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from narrator_prompt import is_narrator_attested
from pass_quality import (NAME_ATTESTATION_ATTESTED,
                          NAME_ATTESTATION_UNATTESTED,
                          NAME_ATTESTATION_UNVERIFIABLE,
                          UNCASED_MIN_NAME_ATTESTATIONS,
                          get_name_attestation_verdict, get_uncased_name_attestation_verdict)
import ruijerd_batch_script_jobs
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

LONG_FILLER = "The road went on through the quiet valley. " * 150


class IssueSyntheticControlTest(unittest.TestCase):
    """The exact table in #2392, with each observed value pinned."""

    def test_issue_2392_control_table(self):
        latin = "Taro walked. Taro laughed. Taro spoke. Taro looked."
        cjk_spaced = "太郎 は 歩いた。 太郎 は 笑った。 太郎 は 言った。"
        cjk_unspaced = ("太郎は歩いた。太郎は笑った。太郎は言った。"
                        "太郎は見た。太郎は座った。")
        ko_unspaced = "민수는 걸었다. 민수는 웃었다. 민수는 말했다."
        zh_unspaced = "王明走了。王明笑了。王明说了。"

        rows = (
            ("latin", "Taro", latin),
            ("cjk_spaced", "太郎", cjk_spaced),
            ("cjk_unspaced_three", "太郎", "太郎は歩いた。太郎は笑った。太郎は言った。"),
            ("cjk_unspaced", "太郎", cjk_unspaced),
            ("ko_unspaced", "민수", ko_unspaced),
            ("zh_unspaced", "王明", zh_unspaced),
        )
        for label, name, source in rows:
            with self.subTest(label=label):
                self.assertTrue(is_narrator_attested(name, source))
                # Narrator admission agrees with the shared gate: an uncased
                # name at the threshold is attested, not merely accepted.
                self.assertEqual(NAME_ATTESTATION_ATTESTED,
                                 get_name_attestation_verdict(name, source))

    def test_absent_and_below_threshold_uncased_names_are_refused(self):
        below = "太郎は歩いた。太郎は笑った。"
        absent = "太郎は歩いた。太郎は笑った。太郎は言った。"
        self.assertEqual(NAME_ATTESTATION_UNVERIFIABLE,
                         get_name_attestation_verdict("太郎", below))
        self.assertEqual(NAME_ATTESTATION_UNATTESTED,
                         get_name_attestation_verdict("花子", absent))
        # The narrator gate refuses BOTH bands, so neither is seeded into the
        # roster - the unverifiable band is not "close enough".
        self.assertFalse(is_narrator_attested("太郎", below))
        self.assertFalse(is_narrator_attested("花子", absent))

    def test_cased_policy_is_unchanged(self):
        # Case-insensitive, whole-name, flexible whitespace, word boundaries.
        self.assertTrue(is_narrator_attested(
            "ALEXIS IVANOVITCH",
            "Alexis   Ivanovitch entered. alexis ivanovitch spoke. "
            "ALEXIS IVANOVITCH left."))
        self.assertFalse(is_narrator_attested(
            "ALEXIS IVANOVITCH", "Alexis entered. Alexis spoke. Alexis left."))
        # A cased name embedded in an unrelated longer word is not a mention.
        self.assertFalse(is_narrator_attested(
            "Taro", "Tarot cards. Tarot deck. Tarot reading."))
        self.assertTrue(is_narrator_attested(
            "TARO", "Taro walked. TARO laughed. taro spoke."))

    def test_mixed_script_names_keep_the_cased_rule(self):
        # A name containing any cased letter is not "uncased": the whole exact
        # label must appear, so the Latin part cannot be dropped.
        source = "太郎 walked. 太郎 spoke. 太郎 left."
        self.assertFalse(is_narrator_attested("太郎A", source))
        self.assertTrue(is_narrator_attested(
            "太郎A", "太郎a walked. 太郎a spoke. 太郎a left."))


class UncasedBoundaryTest(unittest.TestCase):
    """The shared Arabic, Hebrew and Devanagari boundaries apply verbatim."""

    def test_proclitic_prefixes_count_and_embedded_substrings_do_not(self):
        cases = (
            ("ar_ok", "أحمد", "قال وأحمد ولأحمد وبأحمد."),
            ("ar_inside", "أحمد", "هذا أحمدي وهذا محمدأحمد وهذا بفأحمد."),
            ("he_ok", "דוד", "אמר ודוד ולדוד בדוד."),
            ("he_inside", "דוד", ("הוא דודי וזה מידוד. " * 5)),
            ("hi_ok", "राम", "राम ने कहा। राम हँसा। राम बोला।"),
            ("hi_inside", "राम", "रामायण की कथा। रामेश्वर गए। अभिरराम बोला।"),
        )
        for label, name, source in cases:
            with self.subTest(label=label):
                expected = label.endswith("_ok")
                self.assertEqual(expected,
                                 is_narrator_attested(name, source + LONG_FILLER))

    def test_korean_particles_attest_a_name(self):
        source = ("민수가 왔다. 민수에게도 말했다. 민수씨는 웃었다. "
                  "민수님도 웃었다.")
        self.assertEqual(NAME_ATTESTATION_ATTESTED,
                         get_name_attestation_verdict("민수", source))
        self.assertTrue(is_narrator_attested("민수", source))

    def test_uncased_verdict_defers_cased_names_and_rejects_empty_text(self):
        for flexible in (True, False):
            self.assertIsNone(get_uncased_name_attestation_verdict(
                "Mira", "Mira " * 3, 3, flexible_whitespace=flexible))
            self.assertEqual(NAME_ATTESTATION_UNATTESTED, get_uncased_name_attestation_verdict(
                "王明", "", 3, flexible_whitespace=flexible))

    def test_multiword_narrator_allows_whitespace_inside_the_name(self):
        name = "अहमद खान"
        for gap in ("\n", "\t", "  ", "\u3000"):
            with self.subTest(gap=gap):
                source = f"अहमद{gap}खान आया। अहमद खान गया। अहमद खान हँसा।"
                self.assertTrue(is_narrator_attested(name, source))
                self.assertFalse(is_narrator_attested(name, source, minimum=4))
                self.assertEqual(NAME_ATTESTATION_UNVERIFIABLE,
                                 get_name_attestation_verdict(name, source))

    def test_cjk_compound_occurrences_are_a_known_shared_limit(self):
        # Pinned, not endorsed: the shared rule counts a name inside an
        # unrelated compound, so three such compounds admit 太郎 as a narrator
        # exactly as they admit it to the roster and Pass 2. Raising the
        # narrator bar alone would diverge from those gates.
        compound_only = "桃太郎が来た。金太郎も来た。浦島太郎だ。"
        self.assertEqual(NAME_ATTESTATION_ATTESTED,
                         get_name_attestation_verdict("太郎", compound_only))
        self.assertTrue(is_narrator_attested("太郎", compound_only))


class NarratorAdmissionPolicyTest(unittest.TestCase):
    """Narrator-specific guards that the shared verdict does not supply."""

    def test_silent_characters_fold_on_both_sides(self):
        source = "王\u00ad明来了。王\u00ad明笑了。王\u00ad明走了。"
        self.assertTrue(is_narrator_attested("王明", source))
        self.assertTrue(is_narrator_attested(
            "王\u00ad明", "王明来了。王明笑了。王明走了。"))

    def test_one_uncased_character_is_never_enough(self):
        # The existing len < 2 guard, and the shared single-letter rule behind
        # it: 他 occurs three times here and still cannot be a narrator name.
        source = "他说了什么。他人很好。他走了。"
        self.assertFalse(is_narrator_attested("他", source))
        # A single letter plus a combining mark has length 2; the shared
        # single-letter rule still refuses it rather than counting three hits.
        self.assertFalse(is_narrator_attested("कि", "कि कि कि"))

    def test_custom_minimum_is_honoured_and_keeps_the_shared_floor(self):
        cased = "Alexis spoke. Alexis left."
        self.assertTrue(is_narrator_attested("Alexis", cased, minimum=2))
        self.assertFalse(is_narrator_attested("Alexis", cased, minimum=3))

        uncased = "太郎は歩いた。太郎は笑った。太郎は言った。"
        self.assertTrue(is_narrator_attested("太郎", uncased, minimum=3))
        self.assertFalse(is_narrator_attested("太郎", uncased, minimum=4))
        # A caller cannot lower an uncased name below the shared floor: two
        # literal occurrences in an unspaced script are indistinguishable from
        # two unrelated compounds.
        self.assertFalse(is_narrator_attested(
            "太郎", "太郎は歩いた。太郎は笑った。", minimum=2))
        self.assertFalse(is_narrator_attested(
            "太郎", "太郎は歩いた。" * (UNCASED_MIN_NAME_ATTESTATIONS - 1),
            minimum=1))

    def test_blank_and_placeholder_inputs_keep_their_previous_answers(self):
        for name in ("", "   ", None, "A"):
            with self.subTest(name=name):
                self.assertFalse(is_narrator_attested(name, "Alexis Alexis Alexis"))
        for name in ("Alexis", "太郎"):
            for source in ("", None):
                with self.subTest(name=name, source=source):
                    self.assertFalse(is_narrator_attested(name, source))


class BatchScriptNarratorAdmissionTest(unittest.TestCase):
    """One production path: the saved-source batch route validates the narrator
    while preparing the job, before dispatch, and refuses a bad one."""

    def test_uncased_narrator_is_admitted_from_a_saved_source(self):
        from routers import script as script_router

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.txt"
            path.write_text(
                "太郎は歩いた。太郎は笑った。太郎は言った。太郎は見た。",
                encoding="utf-8")
            request = script_router.BatchScriptRequest(tasks=[
                script_router.BatchScriptTask(
                    filename="book.txt", first_person_narrator="太郎")])
            with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={}):
                jobs = script_router.get_prepared_batch_script_jobs(request)
                self.assertEqual("太郎", jobs[0]["first_person_narrator"])
                text, _normalizations = ruijerd_batch_script_jobs.get_validated_batch_script_source(
                    jobs[0])
                self.assertIn("太郎", text)

                absent = script_router.BatchScriptRequest(tasks=[
                    script_router.BatchScriptTask(
                        filename="book.txt", first_person_narrator="花子")])
                from fastapi import HTTPException
                with self.assertRaises(HTTPException) as refused:
                    script_router.get_prepared_batch_script_jobs(absent)
                self.assertEqual(400, refused.exception.status_code)
                self.assertIn("at least three times", refused.exception.detail)

    def test_wrapped_multiword_narrator_is_admitted_from_a_saved_source(self):
        from routers import script as script_router

        for name in ("अहमद खान", "김 민수", "王 明", "نور علي", "דוד לוי"):
            for gap in ("\n", "\t", "  ", "\u3000"):
                with self.subTest(name=name, gap=gap), tempfile.TemporaryDirectory() as tmp:
                    text = (name.replace(" ", gap) + ". ") * 3
                    self.assertEqual(NAME_ATTESTATION_UNATTESTED,
                                     get_name_attestation_verdict(name, text))
                    (Path(tmp) / "book.txt").write_text(text, encoding="utf-8")
                    request = script_router.BatchScriptRequest(tasks=[
                        script_router.BatchScriptTask(filename="book.txt", first_person_narrator=name)])
                    with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", tmp), \
                         patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={}):
                        jobs = script_router.get_prepared_batch_script_jobs(request)
                        ruijerd_batch_script_jobs.get_validated_batch_script_source(jobs[0])
                    self.assertEqual(name, jobs[0]["first_person_narrator"])


if __name__ == "__main__":
    unittest.main()
