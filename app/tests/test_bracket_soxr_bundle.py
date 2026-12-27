"""Regression tests for #3514, #3515, and #3547 (BRACKET-SOXR bundle)."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from bracket_html import get_html_lines, get_html_tag
from bracket_roles import get_bracket_paragraphs
from pass_quality import iter_chunk_quote_analyses
import review_script as rs
import sound_design_decode as decoder
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


class ReviewBracketSystemTraitTests(unittest.TestCase):
    """#3514: system bracket rows are never donors or receivers of character traits."""

    def test_system_bracket_row_is_skipped_as_donor_so_character_system_has_no_conflict(self):
        char_system = {
            "speaker": "SYSTEM",
            "text": "I am an AI character.",
            "speaker_gender": "female",
            "speaker_age_group": "adult",
            "speaker_ageless": False,
            "spoken": True,
        }
        bracket_system = {
            "speaker": "SYSTEM",
            "text": "[Level up]",
            "bracket_role": "system",
        }
        original = {
            "speaker": "ALICE",
            "text": "Welcome back.",
            "speaker_gender": "male",
            "speaker_age_group": "child",
            "spoken": True,
        }
        edited = {**original, "speaker": "SYSTEM"}

        for ref, batch in (([char_system, bracket_system], []), ([], [char_system, bracket_system])):
            with self.subTest(in_ref=bool(ref)):
                bound, warning = rs.get_review_speaker_bound_entry(edited, [original], ref, batch)
                self.assertIsNone(warning)
                self.assertEqual("female", bound.get("speaker_gender"))
                self.assertEqual("adult", bound.get("speaker_age_group"))
                self.assertIs(False, bound.get("speaker_ageless"))
                self.assertIs(True, bound.get("spoken"))

    def test_character_does_not_inherit_stale_traits_from_system_bracket_row(self):
        polluted_bracket = {
            "speaker": "SYSTEM",
            "text": "[Quest complete]",
            "bracket_role": "system",
            "speaker_gender": "male",
            "speaker_age_group": "elder",
            "speaker_ageless": True,
            "spoken": True,
        }
        original = {
            "speaker": "ALICE",
            "text": "Hello.",
            "speaker_gender": "female",
        }
        edited = {**original, "speaker": "SYSTEM"}
        bound, warning = rs.get_review_speaker_bound_entry(edited, [original], [polluted_bracket], [polluted_bracket])
        self.assertIsNotNone(warning)
        self.assertEqual("review_speaker_metadata_unresolved", warning["code"])
        for field in rs.REVIEW_SPEAKER_FIELDS:
            self.assertNotIn(field, bound)

    def test_system_bracket_row_never_receives_character_traits_and_strips_disallowed_ones(self):
        char_system = {
            "speaker": "SYSTEM",
            "text": "Watch out.",
            "speaker_gender": "female",
            "speaker_age_group": "adult",
            "speaker_ageless": False,
            "spoken": True,
        }
        original_changed = {
            "speaker": "ALICE",
            "text": "[HP restored]",
            "bracket_role": "system",
            "speaker_gender": "male",
            "speaker_age_group": "child",
            "speaker_ageless": True,
            "spoken": True,
        }
        entry = {**original_changed, "speaker": "SYSTEM"}
        snapshot = dict(entry)
        bound, warning = rs.get_review_speaker_bound_entry(
            entry, [original_changed], [char_system], [char_system],
            explicit_annotations={"speaker_gender": "female", "spoken": True},
        )
        self.assertIsNone(warning)
        self.assertEqual(snapshot, entry)
        self.assertEqual("SYSTEM", bound["speaker"])
        self.assertEqual("system", bound["bracket_role"])
        for field in ("speaker_gender", "speaker_age_group", "speaker_ageless", "spoken"):
            self.assertNotIn(field, bound)

    def test_system_bracket_row_keeps_non_conflicting_spoken_false(self):
        entry = {
            "speaker": "SYSTEM",
            "text": "[Saved]",
            "bracket_role": "system",
            "spoken": False,
            "speaker_gender": "female",
            "alpha_flag": True,
            "zeta_flag": True,
        }
        bound, warning = rs.get_review_speaker_bound_entry(
            entry,
            [{"speaker": "SYSTEM", "text": "[Saved]", "bracket_role": "system"}],
            [],
            [],
        )
        self.assertIsNone(warning)
        self.assertIs(False, bound.get("spoken"))
        self.assertIs(True, bound.get("alpha_flag"))
        self.assertIs(True, bound.get("zeta_flag"))
        self.assertNotIn("speaker_gender", bound)

        # Non-interned 'spoken' key with True is still stripped; non-bool int 1 is preserved.
        dynamic_spoken = "".join(["spo", "ken"])
        self.assertIsNot(dynamic_spoken, "spoken")
        entry_dyn = {"speaker": "SYSTEM", "text": "[Saved]", "bracket_role": "system", dynamic_spoken: True}
        bound_dyn, warn_dyn = rs.get_review_speaker_bound_entry(entry_dyn, [entry_dyn], [], [])
        self.assertIsNone(warn_dyn)
        self.assertNotIn("spoken", bound_dyn)

        entry_int = {"speaker": "SYSTEM", "text": "[Saved]", "bracket_role": "system", "spoken": 1}
        bound_int, warn_int = rs.get_review_speaker_bound_entry(entry_int, [entry_int], [], [])
        self.assertIsNone(warn_int)
        self.assertEqual(1, bound_int.get("spoken"))

    def test_donor_lookup_ignores_rows_missing_speaker_key_for_speaker_named_none(self):
        speakerless = {"text": "Silent cue.", "speaker_gender": "male"}
        original = {"speaker": "ALICE", "text": "Hi.", "speaker_gender": "female"}
        edited = {**original, "speaker": "None"}
        bound, warning = rs.get_review_speaker_bound_entry(edited, [original], [speakerless], [speakerless])
        self.assertIsNotNone(warning)
        self.assertEqual("review_speaker_metadata_unresolved", warning["code"])
        self.assertNotIn("speaker_gender", bound)

    def test_labelled_entries_end_to_end_system_bracket_and_system_character(self):
        batch = [
            {
                "speaker": "SYSTEM",
                "text": "I run this ship.",
                "instruct": "calm",
                "speaker_gender": "female",
                "speaker_age_group": "adult",
                "spoken": True,
            },
            {
                "speaker": "ALICE",
                "text": "Standing by.",
                "instruct": "steady",
                "speaker_gender": "male",
                "spoken": True,
            },
            {
                "speaker": "ALICE",
                "text": "[Alert]",
                "instruct": "flat",
                "bracket_role": "system",
                "speaker_gender": "male",
                "spoken": True,
            },
        ]
        ordered = [
            {"speaker": "SYSTEM", "instruct": "calm"},
            {"speaker": "SYSTEM", "instruct": "steady"},
            {"speaker": "SYSTEM", "instruct": "flat"},
        ]
        bound, warnings = rs.get_review_labelled_entries(batch, ordered)
        self.assertEqual([], warnings)
        # Row 1 (ordinary character corrected to SYSTEM) inherits character SYSTEM traits.
        self.assertEqual("female", bound[1].get("speaker_gender"))
        self.assertEqual("adult", bound[1].get("speaker_age_group"))
        # Row 2 (system bracket row) keeps speaker SYSTEM and drops character traits.
        self.assertEqual("SYSTEM", bound[2]["speaker"])
        self.assertEqual("system", bound[2]["bracket_role"])
        for field in ("speaker_gender", "speaker_age_group", "speaker_ageless", "spoken"):
            self.assertNotIn(field, bound[2])

    def test_main_prints_no_duplicate_message_only_when_speakers_merged_is_zero(self):
        import generate_script
        import script_selection_binding

        rows = [
            {"speaker": "NARRATOR", "text": "The door opened.", "instruct": "calm"},
            {"speaker": "MARA", "text": "Hello.", "instruct": "warm"},
        ]

        def run_main(mode, merged_count):
            buf = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                if mode == "active":
                    script_path = data_dir / "annotated_script.json"
                    aliases_path = data_dir / "character_aliases.json"
                    voices_path = data_dir / "voice_config.json"
                else:
                    script_path = data_dir / "standalone.json"
                    aliases_path = data_dir / "standalone_aliases.json"
                    voices_path = data_dir / "standalone_voices.json"
                aliases_path.write_text("{}", encoding="utf-8")
                voices_path.write_text(json.dumps({"MARA": {"voice": "v1"}}), encoding="utf-8")
                script_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

                response = SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(rows, ensure_ascii=False)),
                        finish_reason="stop",
                    )],
                    usage=None,
                )
                client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=response))),
                    close=Mock(),
                )

                def fake_dedupe(_client, _model, _entries, **_kw):
                    if merged_count > 0:
                        return rs.DedupeResult({"MARA": "MARA VANE"}, merged_count, [(1, "speaker", "MARA VANE")])
                    return rs.DedupeResult({}, 0, [])

                with ExitStack() as stack:
                    stack.enter_context(redirect_stdout(buf))
                    stack.enter_context(patch.object(rs, "get_runtime_data_dir", return_value=str(data_dir)))
                    for name, value in {
                        "load_app_config": {"generation": {"review_batch_size": 10}},
                        "get_active_llm_config": {},
                        "ensure_ideal_settings": (False, {}, "fixture settings"),
                        "get_current_status": {"loaded": False},
                        "make_run_client": client,
                        "wait_for_vram_headroom": True,
                        "ensure_cached_or_benchmarked_concurrency": 1,
                    }.items():
                        stack.enter_context(patch.object(rs, name, return_value=value))
                    stack.enter_context(patch.object(rs, "dedupe_speakers", side_effect=fake_dedupe))
                    if mode == "active":
                        stack.enter_context(patch.object(
                            script_selection_binding, "publish_controlled_script_edit", return_value=1))
                    stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(data_dir / "response.log")))
                    argv = [
                        "review", "--input", str(script_path),
                        "--dedupe-speakers",
                        "--alias-registry", str(aliases_path),
                        "--remap-voice-config", str(voices_path),
                    ]
                    stack.enter_context(patch.object(sys, "argv", argv))
                    rs.main()
            return buf.getvalue()

        for mode in ("active", "standalone"):
            with self.subTest(mode=mode, merged=0):
                out = run_main(mode, 0)
                self.assertIn("No duplicate character names found.", out.splitlines())
                self.assertNotIn("Merged ", out)
            with self.subTest(mode=mode, merged=1):
                out = run_main(mode, 1)
                self.assertIn("Merged 1 alias label(s), updating 1 entries.", out.splitlines())
                self.assertNotIn("No duplicate character names found.", out)


class BracketHtmlDeclarationAndBrTests(unittest.TestCase):
    """#3515: non-greedy declarations and bare <br> inside HTML blocks."""

    def test_declarations_do_not_swallow_intervening_text_or_second_declaration(self):
        for text in (
            "<!-- a --> text <!-- b -->",
            "<!-- a --><!-- b -->",
            "<!DOCTYPE html> text <!DOCTYPE html>",
            "<!doctype html> text <!doctype html>",
            '<?xml version="1.0"?> text <?xml version="1.0"?>',
            '<!ENTITY a "1"> text <!ENTITY b "2">',
            "<![CDATA[a]]> text <![CDATA[b]]>",
            "<!-->",
            "<!--->",
        ):
            with self.subTest(text=text):
                self.assertIsNone(get_html_tag(text))

        for valid in (
            "<!-- single comment -->",
            "<!-- multi\nline -->",
            "<!-- a -- b -->",
            "<!---->",
            "<!DOCTYPE html>",
            "<!doctype html>",
            '<?xml version="1.0" encoding="utf-8"?>',
            '<?xml version="1.0" ? extra ?>',
            '<!ENTITY copy "&#169;">',
            "<![CDATA[hello]]>",
            "<![CDATA[a ] b ]]>",
            "<![CDATA[a ]]]>",
        ):
            with self.subTest(valid=valid):
                self.assertEqual(("!", {}), get_html_tag(valid))

        # In line classification, two comments with text between are story,
        # while two adjacent comments on one line remain markup.
        self.assertEqual([{}], get_html_lines(["<!-- a --> text <!-- b -->"]))
        self.assertEqual([{0: "markup"}], get_html_lines(["<!-- a --><!-- b -->"]))

    def test_declaration_regex_has_no_catastrophic_backtracking(self):
        for payload in (
            "<!--" + "-" * 50000 + "x",
            "<![CDATA[" + "]" * 50000 + "x",
            "<?xml " + "?" * 50000 + "x",
            "<!DOCTYPE " + "a" * 50000 + "<x>",
        ):
            start = time.monotonic()
            self.assertIsNone(get_html_tag(payload))
            self.assertLess(time.monotonic() - start, 1.0)

    def test_bare_void_tags_adjacent_to_paired_blocks_are_markup(self):
        for source in (
            "<p>\n<br>\n</p>",
            "<p>\n<br/>\n</p>",
            "<div>\n<br />\n</div>",
            "<p>\n<hr>\n</p>",
            "<p>\n<br>\n<br>\n</p>",
        ):
            with self.subTest(source=source):
                lines = get_html_lines([source])[0]
                self.assertTrue(lines)
                self.assertTrue(all(v == "markup" for v in lines.values()), lines)
                for role in ("speech", "system"):
                    analysis = next(iter_chunk_quote_analyses([source], bracket_roles={"angle": role}))
                    self.assertEqual([], analysis["html_hints"])
                    self.assertEqual([], get_bracket_paragraphs(source, analysis, {"angle": role}))

        # Void tag immediately after opening or before closing of a paired block,
        # including non-zero even/odd indices to pin exact +/- 1 neighbour indexing.
        self.assertEqual({0: "markup", 4: "markup", 15: "markup"}, get_html_lines(["<p>\n<br>\nText.\n</p>"])[0])
        self.assertEqual({0: "markup", 10: "markup", 15: "markup"}, get_html_lines(["<p>\nText.\n<br>\n</p>"])[0])
        self.assertEqual(
            [{}, {0: "markup"}, {0: "markup"}, {}, {0: "markup"}],
            get_html_lines(["Intro.", "<p>", "<br>", "Text.", "</p>"]),
        )
        self.assertEqual(
            [{}, {}, {0: "markup"}, {0: "markup"}, {}, {0: "markup"}],
            get_html_lines(["One.", "Two.", "<p>", "<br>", "Text.", "</p>"]),
        )
        self.assertEqual(
            [{}, {0: "markup"}, {}, {0: "markup"}, {0: "markup"}],
            get_html_lines(["One.", "<p>", "Text.", "<br>", "</p>"]),
        )
        self.assertEqual(
            [{}, {}, {0: "markup"}, {}, {0: "markup"}, {0: "markup"}],
            get_html_lines(["One.", "Two.", "<p>", "Text.", "<br>", "</p>"]),
        )

    def test_standalone_media_src_rule_is_preserved(self):
        self.assertEqual([{0: "markup"}], get_html_lines(['<audio src="tone.ogg">']))
        self.assertEqual([{0: "markup"}], get_html_lines(['<video src="clip.mp4">']))
        self.assertEqual([{0: "story"}], get_html_lines(["<audio>"]))
        self.assertEqual([{0: "story"}], get_html_lines(["<video>"]))
        self.assertEqual([{0: "story"}], get_html_lines(['<img src="cover.png">']))

    def test_non_void_or_parent_required_tags_inside_blocks_keep_existing_classification(self):
        # Non-void <Menu> inside <p>...</p> stays borderline, not markup.
        self.assertEqual({0: "markup", 4: "borderline", 11: "markup"}, get_html_lines(["<p>\n<Menu>\n</p>"])[0])
        # Void tag with required parent (<input> needs <form>) stays borderline inside <div>...</div>.
        self.assertEqual({0: "markup", 6: "borderline", 14: "markup"}, get_html_lines(["<div>\n<input>\n</div>"])[0])
        # Standalone <br> stays story.
        self.assertEqual([{0: "story"}], get_html_lines(["<br>"]))
        # Trailing/leading bare <br> outside a paired block stays borderline.
        self.assertEqual(
            [{0: "markup"}, {}, {0: "markup"}, {0: "borderline"}],
            get_html_lines(["<p>", "Text.", "</p>", "<br>"]),
        )
        self.assertEqual(
            [{0: "borderline"}, {0: "markup"}, {}, {0: "markup"}],
            get_html_lines(["<br>", "<p>", "Text.", "</p>"]),
        )


class SoundDesignSoxrShortCueTests(unittest.TestCase):
    """#3547: pad and trim ultra-short high-rate cues on soxr as well as swr3."""

    def _decode(self, root, source, output="asset.pcm", **options):
        return decoder.decode_sound_design_asset(
            root, source, output,
            source_limit=1024**2, pcm_limit=options.pop("pcm_limit", 1024**2), **options,
        )

    def test_ultra_short_high_rate_cues_succeed_on_soxr_and_swr3(self):
        resamplers = ["swr3"] + (["soxr"] if decoder.get_sound_design_resampler() == "soxr" else [])
        cases = [
            (96000, 1, 1),
            (96000, 2, 1),
            (192000, 1, 1),
            (192000, 2, 1),
            (192000, 3, 1),
            (192000, 4, 1),
        ]
        for resampler in resamplers:
            for rate, count, expected_frames in cases:
                for channels in (1, 2):
                    with self.subTest(resampler=resampler, rate=rate, frames=count, channels=channels), \
                            tempfile.TemporaryDirectory() as directory, \
                            patch.object(decoder, "get_sound_design_resampler", return_value=resampler):
                        root = Path(directory).resolve()
                        sample = np.full((count, channels), 100_000_000, dtype="<i4")
                        if channels == 1:
                            sample = sample[:, 0]
                        sf.write(root / "tiny.wav", sample, rate, subtype="PCM_32")
                        result = self._decode(root, "tiny.wav")
                        raw = (root / "asset.pcm").read_bytes()
                        pcm = np.frombuffer(raw, dtype="<i4")
                        self.assertEqual((expected_frames, 24000, channels),
                                         (result["frames"], result["frame_rate"], result["channels"]))
                        self.assertEqual(f"{decoder.CONVERSION}:{resampler}", result["conversion"])
                        self.assertEqual(expected_frames * channels * 4, len(raw))
                        self.assertTrue(np.any(pcm != 0))

    def test_soxr_pads_only_when_rounded_target_frames_is_zero(self):
        run = decoder._run_owned_check

        def capture_filter(resampler, rate, count):
            calls = []

            def fake(command, cancel_check, timeout, *, output_limit=0, consume_output=None, **options):
                calls.append(command)
                if command[0] == "ffprobe":
                    return run(command, cancel_check, timeout, output_limit=output_limit, **options)
                frames = max(1, (count * decoder.TARGET_RATE * 2 + rate) // (2 * rate)) if "-af" in command else count
                consume_output(bytes(frames * 8))
                return b""

            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                sf.write(root / "s.wav", np.zeros(count, dtype="<i4"), rate, subtype="PCM_32")
                with patch.object(decoder, "get_sound_design_resampler", return_value=resampler), \
                        patch.object(decoder, "_run_owned_check", side_effect=fake):
                    self._decode(root, "s.wav")
            resampling = [cmd for cmd in calls if cmd[0] == "ffmpeg" and "-af" in cmd][-1]
            return resampling[resampling.index("-af") + 1]

        soxr_base = decoder.get_sound_design_filter("soxr", decoder.TARGET_RATE)
        soxr_padded = f"aformat=sample_fmts=dbl,apad=pad_len=4096,{soxr_base},atrim=end_sample=1"
        for rate, count in ((96000, 1), (192000, 1), (192000, 2), (192000, 3)):
            with self.subTest(padded=True, rate=rate, count=count):
                self.assertEqual(soxr_padded, capture_filter("soxr", rate, count))
        for rate, count in ((96000, 2), (192000, 4), (48000, 1), (48000, 48000), (44100, 44100)):
            with self.subTest(padded=False, rate=rate, count=count):
                self.assertEqual(soxr_base, capture_filter("soxr", rate, count))

        swr_base = decoder.get_sound_design_filter("swr3", decoder.TARGET_RATE)
        dynamic_swr3 = "".join(["swr", "3"])
        self.assertIsNot(dynamic_swr3, "swr3")
        self.assertEqual(
            f"aformat=sample_fmts=dbl,apad=pad_len=4096,{swr_base},atrim=end_sample=1",
            capture_filter("swr3", 192000, 3),
        )
        self.assertEqual(
            f"aformat=sample_fmts=dbl,apad=pad_len=4096,{swr_base},atrim=end_sample=24000",
            capture_filter(dynamic_swr3, 48000, 48000),
        )

    def test_normal_rate_cues_preserve_length_and_waveform_on_both_resamplers(self):
        resamplers = ["swr3"] + (["soxr"] if decoder.get_sound_design_resampler() == "soxr" else [])
        for rate in (24000, 44100, 48000):
            signal = 0.25 * np.sin(np.arange(rate) * 2 * np.pi * 440 / rate)
            expected = 0.25 * np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000)
            for resampler in (["none"] if rate == 24000 else resamplers):
                with self.subTest(rate=rate, resampler=resampler), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    sf.write(root / "normal.wav", signal, rate, subtype="PCM_32")
                    with patch.object(decoder, "get_sound_design_resampler", return_value=resampler):
                        result = self._decode(root, "normal.wav")
                    self.assertEqual((24000, 24000), (result["frames"], result["frame_rate"]))
                    actual = np.frombuffer((root / "asset.pcm").read_bytes(), dtype="<i4") / 2147483648
                    np.testing.assert_allclose(actual[100:-100], expected[100:-100], rtol=0, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
