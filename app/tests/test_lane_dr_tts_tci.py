"""Regression and property tests for #4654 speech normalization and CUDA device follow-ups."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import delivery_review
import device_utils
import orsted_chunk_builder as ocb
import project_scope_partition
import qwen_align_worker as worker
import qwen_runtime
from speech_policy import ELONGATION_HINT, extract_delivery_cues
from speech_text import (
    SAVED_SPEECH_READINGS,
    get_speech_normalization,
    get_speech_preparation,
    normalize_for_speech,
)
from tests.test_qwen_align_worker_safety import _fake_worker_modules, _write_test_wav


class SharedHypothesisProfileTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 4)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


class LegacyTildeGroupingTests(unittest.TestCase):
    """#4654 item 1: legacy saved books with merged tilde ranges match in find_stored_chunk_grouping."""

    @staticmethod
    def _entry(text, speaker="NARRATOR", **extra):
        return {"speaker": speaker, "instruct": "", "text": text, **extra}

    def test_find_stored_chunk_grouping_matches_legacy_tilde_range_layouts(self):
        cases = (
            ("plain_tilde", [self._entry("He waited 3~5 days."), self._entry("She stayed.")], "He waited 35 days."),
            ("currency_tilde", [self._entry("It costs $3~$5."), self._entry("She stayed.")], "It costs $3$5."),
            ("percent_tilde", [self._entry("It grew 3%~5%."), self._entry("She stayed.")], "It grew 3 percent 5 percent."),
            ("spaced_tilde", [self._entry("He waited 3 ~ 5 days."), self._entry("She stayed.")], "He waited 3 5 days."),
            ("fullwidth_tilde", [self._entry("Read pages 3～5 tonight."), self._entry("She stayed.")], "Read pages 35 tonight."),
            ("mixed_percent_tilde", [self._entry("It grew 3 percent ~ 5%."), self._entry("She stayed.")], "It grew 3 percent 5 percent."),
            ("spaced_percent_tilde", [self._entry("It grew 3 %~5 %."), self._entry("She stayed.")], "It grew 3 percent 5 percent."),
            ("nbsp_percent_tilde", [self._entry("It grew 3\u00a0%~5\u00a0%."), self._entry("She stayed.")], "It grew 3 percent 5 percent."),
            ("spaced_degree_tilde", [self._entry("It was 3 °~5 °."), self._entry("She stayed.")], "It was 3 degrees 5 degrees."),
            ("struck_in_tilde_range", [self._entry("He waited 3 ~ ~~old~~ 5 days."), self._entry("She stayed.")], "He waited 3 5 days."),
        )
        for label, script, expected_legacy_text in cases:
            with self.subTest(label=label):
                saved = ocb.group_into_chunks(script, include_source_indices=True, keep_number_ranges=False)
                current = ocb.group_into_chunks(script, include_source_indices=True)
                self.assertEqual(2, len(saved))
                self.assertEqual(expected_legacy_text, saved[0]["text"])
                self.assertEqual(ELONGATION_HINT, saved[0]["instruct"])
                self.assertEqual("She stayed.", saved[1]["text"])
                self.assertNotEqual(saved, current)

                profile, groups = ocb.find_stored_chunk_grouping(script, saved, lambda a, b: a == b)
                self.assertIsNotNone(profile)
                self.assertFalse(profile.get("keep_number_ranges", True))
                self.assertEqual(saved, groups)
                self.assertEqual(saved, ocb.group_into_chunks(script, include_source_indices=True, **profile))

    def test_legacy_tilde_grouping_combines_with_strikethrough_signs_and_spoken_headings(self):
        # Combined with pre-#4343 strikethrough and pre-#3768 breaks.
        script = [
            self._entry("He ~~ran~~ waited 3~5 days."),
            self._entry("It was─a lamp."),
            self._entry("She stayed.", speaker="ANN"),
        ]
        saved = ocb.group_into_chunks(
            script,
            include_source_indices=True,
            contextual_breaks=False,
            strip_struck_text=False,
            keep_number_ranges=False,
        )
        profile, groups = ocb.find_stored_chunk_grouping(script, saved, lambda a, b: a == b)
        self.assertIsNotNone(profile)
        self.assertFalse(profile.get("keep_number_ranges", True))
        self.assertFalse(profile.get("strip_struck_text", True))
        self.assertIs(False, profile.get("contextual_breaks", True))
        self.assertEqual(saved, groups)

        # Pre-#4343 book where the only tilde range lives inside struck text.
        struck_range_script = [
            self._entry("He waited ~~3~5~~ days."),
            self._entry("She stayed.", speaker="ANN"),
        ]
        saved_struck_range = ocb.group_into_chunks(
            struck_range_script,
            include_source_indices=True,
            strip_struck_text=False,
            keep_number_ranges=False,
        )
        profile, groups = ocb.find_stored_chunk_grouping(
            struck_range_script, saved_struck_range, lambda a, b: a == b
        )
        self.assertIsNotNone(profile)
        self.assertFalse(profile.get("keep_number_ranges", True))
        self.assertFalse(profile.get("strip_struck_text", True))
        self.assertEqual(saved_struck_range, groups)

        # Spoken narrator entry with leading titled chapter heading forwards keep_number_ranges
        # to both heading and body recursive calls in split_on_unspeakable.
        heading_script = [
            self._entry("Chapter 1: Days 3~5\n\nHe waited 3~5 days.", spoken=True),
            self._entry("She stayed.", speaker="ANN"),
        ]
        saved_heading = ocb.group_into_chunks(
            heading_script, include_source_indices=True, keep_number_ranges=False
        )
        self.assertEqual("Chapter 1: Days 35", saved_heading[0]["text"])
        self.assertEqual("He waited 35 days.", saved_heading[1]["text"])
        profile, groups = ocb.find_stored_chunk_grouping(
            heading_script, saved_heading, lambda a, b: a == b
        )
        self.assertIsNotNone(profile)
        self.assertFalse(profile.get("keep_number_ranges", True))
        self.assertEqual(saved_heading, groups)

    def test_scope_partition_and_delivery_retry_accept_legacy_tilde_chunks(self):
        script = [
            self._entry("He waited 3~5 days.", speaker="NARRATOR"),
            self._entry("I am old.", speaker="ANN", instruct_unchecked=True),
        ]
        legacy_groups = ocb.group_into_chunks(script, include_source_indices=True, keep_number_ranges=False)
        rows = [
            {
                **{k: v for k, v in row.items() if k != "source_entry_indices"},
                "id": index,
                "uid": f"row-{index}",
                "status": "done",
                "audio_path": f"{index}.wav",
            }
            for index, row in enumerate(legacy_groups)
        ]
        plan = project_scope_partition.get_scope_partition(script, rows, 1)
        self.assertEqual(1, plan["chunk_start"])

        updated_script = [script[0], {**script[1], "instruct": "Softly.", "instruct_unchecked": False}]
        retried = delivery_review.get_delivery_retry_chunks(script, updated_script, rows)
        self.assertEqual(2, len(retried))
        self.assertEqual("done", retried[0]["status"])
        self.assertEqual("He waited 35 days.", retried[0]["text"])
        self.assertEqual("pending", retried[1]["status"])
        self.assertEqual("Softly.", retried[1]["instruct"])

    def test_non_range_scripts_do_not_try_legacy_tilde_grouping(self):
        for text in ("Plain prose.", "Oh~ really?", "He ~~ran~~ left.", "5~ people"):
            with self.subTest(text=text):
                script = [self._entry(text)]
                saved = ocb.group_into_chunks(script, include_source_indices=True)
                mismatch = [{**saved[0], "text": "Something else entirely."}]
                tried = []
                profile, groups = ocb.find_stored_chunk_grouping(
                    script, mismatch, lambda a, b, seen=tried: seen.append(a) or False
                )
                self.assertIsNone(profile)
                self.assertIsNone(groups)
                # Plain / elongation-only scripts try only the single current policy (strikethrough tries 2).
                expected_attempts = 2 if "~~" in text else 1
                self.assertEqual(expected_attempts, len(tried))

    @given(
        first=st.integers(0, 999),
        second=st.integers(0, 999),
        tildes=st.sampled_from(("~", "～", " ~ ")),
    )
    @example(first=3, second=5, tildes="~")
    @example(first=3, second=5, tildes=" ~ ")
    def test_property_legacy_tilde_chunks_always_reconstruct(self, first, second, tildes):
        script = [self._entry(f"Count {first}{tildes}{second} items.")]
        saved = ocb.group_into_chunks(script, include_source_indices=True, keep_number_ranges=False)
        profile, groups = ocb.find_stored_chunk_grouping(script, saved, lambda a, b: a == b)
        self.assertIsNotNone(profile)
        self.assertEqual(saved, groups)
        self.assertEqual(saved, ocb.group_into_chunks(script, include_source_indices=True, **profile))


class ExtendedTildeRangeTests(unittest.TestCase):
    """#4654 item 2: currency, percentage, and spaced tilde ranges keep a range separator."""

    def test_currency_percent_and_spaced_tilde_ranges_extract_cleanly(self):
        cases = (
            ("It costs $3~$5.", "It costs $3-$5.", []),
            ("It costs $3 ~ $5.", "It costs $3-$5.", []),
            ("It costs $3.50~$4.50.", "It costs $3.50-$4.50.", []),
            ("It costs $3.50 ~ $4.50.", "It costs $3.50-$4.50.", []),
            ("It costs £3~£5.", "It costs £3-£5.", []),
            ("It costs €10~€20.", "It costs €10-€20.", []),
            ("It costs ¥500～¥1,000.", "It costs ¥500-¥1,000.", []),
            ("It costs US$3~US$5.", "It costs US$3-US$5.", []),
            ("It costs MX$3~MX$5.", "It costs MX$3-MX$5.", []),
            ("It costs US$3.50~$4.50.", "It costs US$3.50-$4.50.", []),
            ("It costs $3~$5~$7.", "It costs $3-$5-$7.", []),
            ("It costs 3€~5€.", "It costs 3€-5€.", []),
            ("It grew 3%~5%.", "It grew 3% - 5%.", []),
            ("It grew 3% ~ 5%.", "It grew 3% - 5%.", []),
            ("It grew 3.5%~4.5%.", "It grew 3.5% - 4.5%.", []),
            ("It grew 0.5%~.8%.", "It grew 0.5% - .8%.", []),
            ("It grew 3 percent ~ 5%.", "It grew 3 percent - 5%.", []),
            ("It grew 3 %~5 %.", "It grew 3 % - 5 %.", []),
            ("It grew 3\u00a0%~5\u00a0%.", "It grew 3\u00a0% - 5\u00a0%.", []),
            ("It grew 3\u202f%~5\u202f%.", "It grew 3\u202f% - 5\u202f%.", []),
            ("It grew 3 % ~ 5 percent.", "It grew 3 % - 5 percent.", []),
            ("It grew 3 percent ~ 5 %.", "It grew 3 percent - 5 %.", []),
            ("It was 3 °~5 °.", "It was 3 ° - 5 °.", []),
            ("It was 3\u00a0°~5\u00a0°.", "It was 3\u00a0° - 5\u00a0°.", []),
            ("It grew 3%~5%~7%.", "It grew 3% - 5% - 7%.", []),
            ("It grew 100%~1,000%.", "It grew 100% - 1,000%.", []),
            ("It grew 3％～5％.", "It grew 3％-5％.", []),
            ("It was 3°~5°.", "It was 3° - 5°.", []),
            ("It was 3 degrees ~ 5°.", "It was 3 degrees - 5°.", []),
            ("It is -5~-1 degrees.", "It is -5 - -1 degrees.", []),
            ("It is \u22125~\u22121 degrees.", "It is \u22125 - \u22121 degrees.", []),
            ("It is -$5~-$1.", "It is -$5 - -$1.", []),
            ("It is \u2212$5~\u2212$1.", "It is \u2212$5 - \u2212$1.", []),
            ("It is -5°~-1°.", "It is -5° - -1°.", []),
            ("It is -5%~-1%.", "It is -5% - -1%.", []),
            ("He waited 3 ~ 5 days.", "He waited 3-5 days.", []),
            ("He waited 3 ～ 5 days.", "He waited 3-5 days.", []),
            ("He waited 3~ 5 days.", "He waited 3-5 days.", []),
            ("He waited 3 ~5 days.", "He waited 3-5 days.", []),
            ("Count 1 ~ 2 ~ 3.", "Count 1-2-3.", []),
            ("Oh~ $3~$5.", "Oh $3-$5.", [ELONGATION_HINT]),
            ("Oh~ 3 ~ 5 days.", "Oh 3-5 days.", [ELONGATION_HINT]),
            ("Oh~ 3%~5%.", "Oh 3% - 5%.", [ELONGATION_HINT]),
        )
        for source, expected_text, expected_hints in cases:
            with self.subTest(source=source):
                self.assertEqual((expected_text, expected_hints), extract_delivery_cues(source))
                self.assertEqual((expected_text, []), extract_delivery_cues(expected_text))

    def test_currency_percent_and_spaced_tilde_ranges_normalize_and_chunk_consistently(self):
        cases = (
            ("It costs $3~$5.", "It costs $3-$5."),
            ("It costs $3 ~ $5.", "It costs $3-$5."),
            ("It costs $3.50~$4.50.", "It costs 3 dollars and 50 cents to 4 dollars and 50 cents."),
            ("It costs $3.50 ~ $4.50.", "It costs 3 dollars and 50 cents to 4 dollars and 50 cents."),
            ("It costs US$3.50~$4.50.", "It costs 3 US dollars and 50 cents to 4 dollars and 50 cents."),
            ("It costs £3~£5.", "It costs £3-£5."),
            ("It grew 3%~5%.", "It grew 3 percent to 5 percent."),
            ("It grew 3% ~ 5%.", "It grew 3 percent to 5 percent."),
            ("It grew 3.5%~4.5%.", "It grew 3.5 percent - 4.5 percent."),
            ("It grew 0.5%~.8%.", "It grew 0.5 percent -.8 percent."),
            ("It grew 3 percent ~ 5%.", "It grew 3 percent to 5 percent."),
            ("It grew 3 %~5 %.", "It grew 3 percent to 5 percent."),
            ("It grew 3\u00a0%~5\u00a0%.", "It grew 3 percent to 5 percent."),
            ("It grew 3\u202f%~5\u202f%.", "It grew 3 percent to 5 percent."),
            ("It grew 3 % ~ 5 percent.", "It grew 3 percent to 5 percent."),
            ("It grew 3 percent ~ 5 %.", "It grew 3 percent to 5 percent."),
            ("It grew 3%\u00a0–\u00a05%.", "It grew 3 percent to 5 percent."),
            ("It grew 3%\u2009–\u20095%.", "It grew 3 percent to 5 percent."),
            ("It grew 3\u00a0%–5\u00a0%.", "It grew 3 percent to 5 percent."),
            ("It grew 3\u00a0percent\u00a0–\u00a05\u00a0percent.", "It grew 3 percent to 5 percent."),
            ("It grew 3\u00a0percent\u00a0~\u00a05\u00a0percent.", "It grew 3 percent to 5 percent."),
            ("It was 3 °~5 °.", "It was 3 degrees - 5 degrees."),
            ("It grew 100%~1,000%.", "It grew 100 percent - 1,000 percent."),
            ("It grew 3%–5%.5", "It grew 3 percent to 5 percent.5."),
            ("It grew 3%~5%.5", "It grew 3 percent to 5 percent.5."),
            ("Rates rose 3%–5%,2 then stabilized.", "Rates rose 3 percent to 5 percent,2 then stabilized."),
            ("It fell 5%~3%.", "It fell 5 percent - 3 percent."),
            ("It grew 3%~5%~7%.", "It grew 3 percent - 5 percent - 7 percent."),
            ("It was 3°~5°.", "It was 3 degrees - 5 degrees."),
            ("It was 3 degrees ~ 5°.", "It was 3 degrees - 5 degrees."),
            ("It is -5~-1 degrees.", "It is -5 - -1 degrees."),
            ("It is \u22125~\u22121 degrees.", "It is -5 - -1 degrees."),
            ("It is -$5~-$1.", "It is -$5 - -$1."),
            ("It is \u2212$5~\u2212$1.", "It is -$5 - -$1."),
            ("It is -5°~-1°.", "It is -5 degrees - -1 degrees."),
            ("It is \u22125°~\u22121°.", "It is -5 degrees - -1 degrees."),
            ("It is -5%~-1%.", "It is -5 percent - -1 percent."),
            ("It is \u22125%~\u22121%.", "It is -5 percent - -1 percent."),
            ("He waited 3 ~ 5 days.", "He waited 3 to 5 days."),
            ("He waited 3 ～ 5 days.", "He waited 3 to 5 days."),
            ("Count 3 ~ 5.", "Count 3-5."),
            ("He waited 3 ~ 5%.", "He waited 3 to 5 percent."),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual({"text": expected, "instruct": None}, get_speech_preparation(source))
                self.assertEqual(expected, normalize_for_speech(expected))
                chunks = ocb.group_into_chunks([{"speaker": "NARRATOR", "text": source, "instruct": ""}])
                self.assertEqual(1, len(chunks))
                self.assertEqual("", chunks[0]["instruct"])
                self.assertEqual(
                    {"text": expected, "instruct": ""},
                    get_speech_preparation(chunks[0]["text"], chunks[0]["instruct"]),
                )

    def test_non_range_tildes_and_existing_conventions_are_not_broken(self):
        # Non-ranges must remain elongation cues (or untouched).
        for source, expected, hints in (
            ("Room 3~\n5 minutes later.", "Room 3\n5 minutes later.", [ELONGATION_HINT]),
            ("Item 3~ BUS$5.", "Item 3 BUS$5.", [ELONGATION_HINT]),
            ("Item $3~$abc.", "Item $3$abc.", [ELONGATION_HINT]),
            ("Item 3%~$5.", "Item 3%$5.", [ELONGATION_HINT]),
            ("Item 3°~$5.", "Item 3°$5.", [ELONGATION_HINT]),
            ("Rate 3 percent ~ 5 degrees.", "Rate 3 percent  5 degrees.", [ELONGATION_HINT]),
            ("Rate 3 percent ~ 5 percentage.", "Rate 3 percent  5 percentage.", [ELONGATION_HINT]),
            ("%~5% 3", "%5% 3", [ELONGATION_HINT]),
            (" %~5% 3", " %5% 3", [ELONGATION_HINT]),
            ("°~5° 3", "°5° 3", [ELONGATION_HINT]),
            (" °~5° 3", " °5° 3", [ELONGATION_HINT]),
            ("It grew 3 %~5 °.", "It grew 3 %5 °.", [ELONGATION_HINT]),
            ("It grew 3 %~5.", "It grew 3 %5.", [ELONGATION_HINT]),
            ("Rate 3%~5°.", "Rate 3%5°.", [ELONGATION_HINT]),
            ("Rate 3%~5.", "Rate 3%5.", [ELONGATION_HINT]),
            ("Temp 3°~5.", "Temp 3°5.", [ELONGATION_HINT]),
            ("She gave 100%~ 200 times.", "She gave 100% 200 times.", [ELONGATION_HINT]),
            ("Press 3~1\ufe0f\u20e3.", "Press 31\ufe0f\u20e3.", [ELONGATION_HINT]),
            ("Press 3~1\ufe0e\u20e3.", "Press 31\ufe0e\u20e3.", [ELONGATION_HINT]),
            ("Press 3~.1\ufe0f\u20e3.", "Press 3.1\ufe0f\u20e3.", [ELONGATION_HINT]),
            ("Press 3~-abc.", "Press 3-abc.", [ELONGATION_HINT]),
            ("Press 3~--5.", "Press 3--5.", [ELONGATION_HINT]),
            ("She gave 100 percent~ 200 times.", "She gave 100 percent 200 times.", [ELONGATION_HINT]),
            ("5~ people", "5 people", [ELONGATION_HINT]),
            ("~5 people", "5 people", [ELONGATION_HINT]),
            ("B~5", "B5", [ELONGATION_HINT]),
            ("It costs $~~50~~40 now.", "It costs $40 now.", []),
        ):
            with self.subTest(source=source):
                self.assertEqual((expected, hints), extract_delivery_cues(source))
                direct = get_speech_preparation(source)
                chunks = ocb.group_into_chunks([{"speaker": "NARRATOR", "text": source, "instruct": ""}])
                if len(chunks) == 1:
                    chunked = get_speech_preparation(chunks[0]["text"], chunks[0]["instruct"])
                    self.assertEqual(" ".join(direct["text"].split()), chunked["text"])
                    self.assertEqual(direct["instruct"] or "", chunked["instruct"] or "")

        # Existing ranges, contractions, dates, and codes stay intact.
        for source, expected in (
            ("Don't wait until 7/4/1776.", "Don't wait until 7/4/1776."),
            ("ISBN 978-0-000-00000-2.", "ISBN 978-0-000-00000-2."),
            ("The 2000 - 2001 season was long.", "The 2000 - 2001 season was long."),
            ("It cost $5-$10.", "It cost $5-$10."),
            ("It cost $1.50 - $2.00.", "It cost 1 dollar and 50 cents - 2 dollars."),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, normalize_for_speech(source))

    def test_percent_range_verbalization_direct_and_legacy_guard(self):
        from speech_numbers import verbalize_numbers

        self.assertEqual("It grew 3% to 5%.", verbalize_numbers("It grew 3%-5%.")[0])
        self.assertEqual("It grew 3% to 5%.", verbalize_numbers("It grew 3% - 5%.")[0])
        self.assertEqual("It grew 3% to 5%.", verbalize_numbers("It grew 3 % - 5 %.")[0])
        self.assertEqual("It grew 3% to 5%.", verbalize_numbers("It grew 3\u00a0%\u00a0-\u00a05\u00a0%.")[0])
        self.assertEqual("It grew 3 percent to 5 percent.", verbalize_numbers("It grew 3\u00a0percent\u00a0–\u00a05\u00a0percent.")[0])
        self.assertEqual("It grew 3 percent to 5 percent.", verbalize_numbers("It grew 3 percent - 5 percent.")[0])
        self.assertEqual("It grew 3 percent to 5 percent.", verbalize_numbers("It grew 3 percent -5 percent.")[0])
        self.assertEqual("It grew 3% to 5%.5.", verbalize_numbers("It grew 3% - 5%.5.")[0])
        self.assertEqual(
            "Rates rose 3 percent to 5 percent,2.",
            verbalize_numbers("Rates rose 3 percent - 5 percent,2.")[0],
        )
        for unchanged in (
            "It fell 5% - 3%.",
            "It grew 3% - 5% - 7%.",
            "It grew 3% – 5%\u00a0–\u00a07%.",
            "It grew 1%\u00a0–\u00a03% – 5%.",
            "It grew 3 percent - 5 percent - 7 percent.",
            "It grew 3 percent – 5 percent\u00a0–\u00a07 percent.",
            "It grew 1 percent\u00a0–\u00a03 percent – 5 percent.",
            "It grew 3.5% - 4.5%.",
            "It grew 03% - 05%.",
            "It grew 3% - 5%/year.",
            "It grew 3% - 5%s.",
            "It grew 3 percent - 5 percentage.",
        ):
            with self.subTest(unchanged=unchanged):
                self.assertEqual((unchanged, []), verbalize_numbers(unchanged))
        # Legacy mode leaves percent-percent ranges unchanged for saved-take matching.
        self.assertEqual(
            ("It grew 3 percent -5 percent.", []),
            verbalize_numbers("It grew 3 percent -5 percent.", read_legacy_amounts=True),
        )
        # EPUB footnotes after percent ranges must stay synced between EPUB and chunked TTS.
        import io
        import zipfile
        import epub_readaloud

        for body_html, texts in (
            (
                "<p>It grew 3%–5%.<sup>5</sup></p><p>Later it grew 10%–20%.</p>",
                ("It grew 3%–5%.5", "Later it grew 10%–20%."),
            ),
            (
                "<p>Rates rose 3%–5%,<sup>2</sup> then stabilized.</p><p>Later it grew 10%~20%.</p>",
                ("Rates rose 3%–5%,2 then stabilized.", "Later it grew 10%~20%."),
            ),
            (
                "<p>It grew 3 %~5 %.</p><p>Later it grew 10%–20%.</p>",
                ("It grew 3 %~5 %.", "Later it grew 10%–20%."),
            ),
            (
                "<p>It grew 3&#160;%~5&#160;%.</p><p>Later it grew 10%–20%.</p>",
                ("It grew 3\u00a0%~5\u00a0%.", "Later it grew 10%–20%."),
            ),
            (
                "<p>It grew 3&#8239;%~5&#8239;%.</p><p>Later it grew 10%–20%.</p>",
                ("It grew 3\u202f%~5\u202f%.", "Later it grew 10%–20%."),
            ),
            (
                "<p>It grew 3 % ~ 5 percent.</p><p>Later it grew 10%–20%.</p>",
                ("It grew 3 % ~ 5 percent.", "Later it grew 10%–20%."),
            ),
        ):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:'
                    'opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/'
                    'content.opf"/></rootfiles></container>',
                )
                zf.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0" encoding="UTF-8"?><package xmlns="http://www.idpf.org/'
                    '2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://'
                    'purl.org/dc/elements/1.1/"><dc:identifier id="id">urn:test:4654</dc:identifier>'
                    '<dc:title>Test</dc:title><dc:language>en</dc:language></metadata>'
                    '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
                    'properties="nav"/><item id="c0" href="ch0.xhtml" media-type="application/xhtml+xml"/>'
                    '</manifest><spine><itemref idref="c0"/></spine></package>',
                )
                zf.writestr(
                    "OEBPS/nav.xhtml",
                    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub='
                    '"http://www.idpf.org/2007/ops"><head><title>Nav</title></head><body><nav '
                    'epub:type="toc"><ol><li><a href="ch0.xhtml">Ch 1</a></li></ol></nav></body></html>',
                )
                zf.writestr(
                    "OEBPS/ch0.xhtml",
                    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head>'
                    f'<title>Ch 1</title></head><body>{body_html}</body></html>',
                )
            script = [{"speaker": "NARRATOR", "text": text, "instruct": ""} for text in texts]
            chunks = ocb.group_into_chunks(script)
            entries = [
                {
                    "index": idx,
                    "prepared_text": get_speech_preparation(ch["text"], ch["instruct"])["text"],
                    "start_frame": idx * 24000,
                    "end_frame": (idx + 1) * 24000,
                    "sample_rate": 24000,
                }
                for idx, ch in enumerate(chunks)
            ]
            out_bytes, report = epub_readaloud._build_epub_readaloud(
                retained_epub_bytes=buf.getvalue(),
                audio_bytes=b"ID3" + b"\x00" * 64,
                audio_filename="book.mp3",
                script_entries=entries,
            )
            self.assertTrue(out_bytes)
            self.assertTrue(report)

    def test_legacy_speech_readings_preserve_prior_outputs_for_new_tilde_ranges(self):
        for source, legacy in (
            ("It costs $3~$5.", "It costs $3$5."),
            ("It grew 3%~5%.", "It grew 3 percent 5 percent."),
            ("He waited 3 ~ 5 days.", "He waited 3 5 days."),
        ):
            self.assertNotEqual(legacy, get_speech_normalization(source)["text"])
            for reading in (*SAVED_SPEECH_READINGS, False):
                with self.subTest(source=source, reading=reading):
                    self.assertEqual(legacy, get_speech_normalization(source, reading)["text"])

    @given(
        first=st.integers(1, 999),
        second=st.integers(1, 999),
        currency=st.sampled_from(("$", "£", "€", "¥", "US$", "CA$")),
        sep=st.sampled_from(("~", "～", " ~ ", " ～ ")),
    )
    @example(first=3, second=5, currency="$", sep="~")
    @example(first=3, second=5, currency="US$", sep=" ~ ")
    def test_property_currency_tilde_ranges_never_merge_and_are_idempotent(
        self, first, second, currency, sep
    ):
        source = f"Cost {currency}{first}{sep}{currency}{second}."
        cleaned, hints = extract_delivery_cues(source)
        self.assertEqual(f"Cost {currency}{first}-{currency}{second}.", cleaned)
        self.assertEqual([], hints)
        self.assertEqual((cleaned, []), extract_delivery_cues(cleaned))
        spoken = normalize_for_speech(source)
        self.assertEqual(spoken, normalize_for_speech(spoken))
        self.assertNotIn(f"{first}{currency}{second}", spoken)

    @given(
        first=st.integers(1, 90),
        delta=st.integers(1, 9),
        sep=st.sampled_from(("~", "～", " ~ ")),
    )
    @example(first=3, delta=2, sep="~")
    def test_property_percent_tilde_ranges_never_merge_endpoints(self, first, delta, sep):
        second = first + delta
        source = f"Rate {first}%{sep}{second}%."
        spoken = normalize_for_speech(source)
        self.assertEqual(f"Rate {first} percent to {second} percent.", spoken)
        self.assertEqual(spoken, normalize_for_speech(spoken))
        chunks = ocb.group_into_chunks([{"speaker": "NARRATOR", "text": source, "instruct": ""}])
        self.assertEqual("", chunks[0]["instruct"])
        self.assertEqual(spoken, normalize_for_speech(chunks[0]["text"]))


class UnicodeMinusTests(unittest.TestCase):
    """#4654 item 3: standalone, leading, and spaced U+2212 positions stay as ASCII '-'."""

    def test_standalone_leading_and_spaced_unicode_minus_matches_ascii_hyphen(self):
        cases = (
            ("−$50", "-$50."),
            ("It lost −$50.", "It lost -$50."),
            ("It cost −$1.50.", "It cost -1 dollar and 50 cents."),
            ("It lost −US$50.", "It lost -US$50."),
            ("It lost −MX$50.", "It lost -MX$50."),
            ("It lost −£500.", "It lost -£500."),
            ("It lost −€3.50.", "It lost -€3.50."),
            ("(−$50)", "(-$50)."),
            ("−50 degrees", "-50 degrees."),
            ("It was −50 degrees.", "It was -50 degrees."),
            ("It was −50°C.", "It was -50 degrees C."),
            ("Change of −3.5%.", "Change of -3.5 percent."),
            ("Drop of −.5.", "Drop of -.5."),
            ("(−50)", "(-50)."),
            ("“−50”", "“-50”."),
            ("Values −50,−20.", "Values -50,-20."),
            ("Value：−50，−20；−10.", "Value：-50，-20；-10."),
            ("｛−50｝ 《−20》 〈−10〉.", "｛-50｝ 《-20》 〈-10〉."),
            ("Temp ≤−10°C.", "Temp at most -10 degrees C."),
            ("Balance ≥−$50.", "Balance at least -$50."),
            ("Value ≈−$1.50.", "Value approximately -1 dollar and 50 cents."),
            ("Range 5→−10.", "Range 5 right arrow -10."),
            ("Factor ×−2.", "Factor times -2."),
            ("£ −500", "£ -500."),
            ("It lost £ −500.", "It lost £ -500."),
            ("A balance of $ −50.", "A balance of $ -50."),
            ("A balance of US$ −50.", "A balance of US$ -50."),
            ("It lost £−500 million.", "It lost £-500 million."),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result["text"])
                self.assertIn({"type": "normalized_minus_sign"}, result["transformations"])
                self.assertEqual(expected, normalize_for_speech(source.replace("\u2212", "-")))
                self.assertEqual(expected, normalize_for_speech(expected))
                chunks = ocb.group_into_chunks([{"speaker": "NARRATOR", "text": source, "instruct": ""}])
                self.assertEqual(1, len(chunks))
                self.assertEqual(expected, get_speech_preparation(chunks[0]["text"], chunks[0]["instruct"])["text"])

    def test_non_negative_sign_unicode_minus_stays_dropped(self):
        for source, expected in (
            ("5 − 3", "5 3."),
            ("£−abc", "£ abc."),
            ("x−5", "x 5."),
            ("x =−5", "x 5."),
            ("5−3", "5 3."),
            ("−$abc", "$abc."),
            ("−BUS$50", "BUS$50."),
            ("−−50", "50."),
            ("−1\ufe0f\u20e3", "1."),
            ("−1\ufe0e\u20e3", "1."),
            ("−.1\ufe0f\u20e3", ".1."),
            ("It lost £−$50.", "It lost £ $50."),
        ):
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result["text"])
                self.assertNotIn({"type": "normalized_minus_sign"}, result["transformations"])

    def test_legacy_speech_readings_preserve_dropped_unicode_minus(self):
        for source, legacy in (
            ("−$50", "$50."),
            ("−50 degrees", "50 degrees."),
            ("It lost £ −500.", "It lost £ 500."),
        ):
            self.assertNotEqual(legacy, get_speech_normalization(source)["text"])
            for reading in (*SAVED_SPEECH_READINGS, False):
                with self.subTest(source=source, reading=reading):
                    self.assertEqual(legacy, get_speech_normalization(source, reading)["text"])

    @given(
        prefix=st.sampled_from(("", "It was ", "(", "“", "£ ", "$ ", "Value: ")),
        currency=st.sampled_from(("", "$", "£", "€", "US$")),
        amount=st.integers(0, 99999),
        suffix=st.sampled_from(("", " degrees.", " left.", "%")),
    )
    @example(prefix="", currency="$", amount=50, suffix="")
    @example(prefix="", currency="", amount=50, suffix=" degrees.")
    @example(prefix="£ ", currency="", amount=500, suffix="")
    def test_property_unicode_minus_matches_ascii_hyphen(self, prefix, currency, amount, suffix):
        # Avoid meaningless double-currency strings like "£ −$50".
        if prefix.strip() in ("£", "$") and currency:
            currency = ""
        source = f"{prefix}\u2212{currency}{amount}{suffix}"
        ascii_source = source.replace("\u2212", "-")
        self.assertEqual(normalize_for_speech(ascii_source), normalize_for_speech(source))


class CudaDeviceValidationTests(unittest.TestCase):
    """#4654 items 4 & 5: CUDA device index 1-3 digit bound and leading-zero rejection."""

    def test_device_utils_rejects_leading_zeros_and_overlong_indices(self):
        for bad in (
            "cuda:00",
            "cuda:01",
            "cuda:007",
            "cuda:010",
            "CUDA:01",
            " cuda:01 ",
            "cuda:1000",
            "cuda:" + "9" * 4301,
            "cuda:²",
        ):
            with self.subTest(device=bad[:16]):
                self.assertFalse(device_utils.is_numbered_cuda_device(bad.strip().lower()))
                with self.assertRaisesRegex(ValueError, "^Unsupported device"):
                    device_utils.normalize_device(bad)
        self.assertFalse(device_utils.is_numbered_cuda_device("cuda:0\n"))

        for good, canonical, index in (
            ("cuda:0", "cuda:0", 0),
            ("cuda:1", "cuda:1", 1),
            ("CUDA:9 ", "cuda:9", 9),
            ("cuda:10", "cuda:10", 10),
            ("cuda:127", "cuda:127", 127),
            ("cuda:999", "cuda:999", 999),
        ):
            with self.subTest(device=good):
                self.assertTrue(device_utils.is_numbered_cuda_device(canonical))
                self.assertEqual(canonical, device_utils.normalize_device(good))
                self.assertEqual(index, device_utils.get_cuda_device_index(canonical))

    def test_qwen_runtime_rejects_leading_zero_cuda_devices(self):
        metadata = {"capability": [8, 6], "free_bytes": 6 * 1024**3, "total_bytes": 8 * 1024**3}
        for bad in ("cuda:00", "cuda:01", "CUDA:01", "cuda:007"):
            with self.subTest(device=bad):
                self.assertEqual("cpu", qwen_runtime.get_qwen_device_selection([{"device": bad, **metadata}])[0])

    def test_qwen_align_worker_enforces_digit_cap_and_rejects_leading_zeros(self):
        # Verify worker remains standalone and does not import device_utils.
        worker_source = Path(worker.__file__).read_text(encoding="utf-8")
        self.assertNotIn("device_utils", worker_source)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            wav_path = root / "row.wav"
            _write_test_wav(wav_path)
            result_path = root / "result.json"

            for bad_device in ("cuda:1000", "cuda:" + "9" * 4301, "cuda:01", "cuda:00", "cuda:007", "cuda:0\n"):
                with self.subTest(bad_device=bad_device[:16]):
                    job_path = root / "job.json"
                    job_path.write_text(
                        json.dumps({
                            "model_dir": str(model_dir),
                            "device": bad_device,
                            "dtype": "bfloat16",
                            "language": "English",
                            "rows": [{"id": "r0", "wav_path": str(wav_path), "text": "Hello.", "duration_sec": 0.1}],
                        }),
                        encoding="utf-8",
                    )
                    with patch.dict(sys.modules, _fake_worker_modules()):
                        rc = worker._run_main(str(job_path), str(result_path))
                    self.assertEqual(1, rc)
                    doc = json.loads(result_path.read_text(encoding="utf-8"))
                    self.assertFalse(doc["ok"])
                    self.assertEqual("job device is invalid.", doc["error"])

            # Valid canonical devices pass device validation and reach from_pretrained.
            seen_devices = []

            def fake_load(_dir, *, dtype, device_map, local_files_only):
                seen_devices.append(device_map)
                raise RuntimeError("stop after device validation")

            for good_device, dtype in (("cpu", "float32"), ("cuda:0", "bfloat16"), ("cuda:127", "bfloat16"), ("cuda:999", "bfloat16")):
                with self.subTest(good_device=good_device):
                    job_path = root / "job.json"
                    job_path.write_text(
                        json.dumps({
                            "model_dir": str(model_dir),
                            "device": good_device,
                            "dtype": dtype,
                            "language": "English",
                            "rows": [{"id": "r0", "wav_path": str(wav_path), "text": "Hello.", "duration_sec": 0.1}],
                        }),
                        encoding="utf-8",
                    )
                    with patch.dict(sys.modules, _fake_worker_modules(from_pretrained=fake_load)):
                        rc = worker._run_main(str(job_path), str(result_path))
                    self.assertEqual(1, rc)
                    doc = json.loads(result_path.read_text(encoding="utf-8"))
                    self.assertIn("stop after device validation", doc["error"])
            self.assertEqual(["cpu", "cuda:0", "cuda:127", "cuda:999"], seen_devices)

    @given(digits=st.text("0123456789", min_size=1, max_size=6))
    @example(digits="0")
    @example(digits="00")
    @example(digits="01")
    @example(digits="127")
    @example(digits="999")
    @example(digits="1000")
    def test_property_cuda_index_validation_matches_canonical_rule(self, digits):
        expected = 1 <= len(digits) <= 3 and (digits == "0" or not digits.startswith("0"))
        device = f"cuda:{digits}"
        self.assertEqual(expected, device_utils.is_numbered_cuda_device(device))
        if expected:
            self.assertEqual(device, device_utils.normalize_device(device))
        else:
            with self.assertRaises(ValueError):
                device_utils.normalize_device(device)


if __name__ == "__main__":
    unittest.main()
