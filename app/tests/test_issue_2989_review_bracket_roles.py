"""Review bracket_role preservation (#2989) and excluded bracket counts (#2988).

All fixtures are synthetic (Rule 27).
"""
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bracket_roles as br
import review_script as rs
import three_pass_generate as tp
from generate_script import LLMGenParams


def _synthetic_book():
    return [
        {"speaker": "NARRATOR", "text": "The goblin tilted its head.", "instruct": "calm"},
        {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
        {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
        {"speaker": "NARRATOR", "text": "It was the only word it knew.", "instruct": "calm"},
        {"speaker": "MARA", "text": "Stay back,", "instruct": "sharp"},
        {"speaker": "NARRATOR", "text": "Mara said.", "instruct": "calm"},
    ]


def _book_with_character_named_system():
    return [
        {"speaker": "NARRATOR", "text": "The console flickered.", "instruct": "calm"},
        {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
        {"speaker": "SYSTEM", "text": "You cannot leave yet.", "instruct": "cold"},
        {"speaker": "THE SYSTEM", "text": "Try again.", "instruct": "cold"},
        {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
    ]


class ReviewBracketRolePreservationTests(unittest.TestCase):
    def test_classic_review_keeps_system_and_speech_roles_and_logs_warning(self):
        book = _synthetic_book()
        reply = [
            {"speaker": "NARRATOR", "text": "The goblin tilted its head.", "instruct": "calm"},
            {"speaker": "NARRATOR", "text": "【Level up】", "instruct": "crisp"},
            {"speaker": "NARRATOR", "text": "[Hello?]", "instruct": "raspy"},
            {"speaker": "NARRATOR", "text": "It was the only word it knew.", "instruct": "calm"},
            {"speaker": "MARA", "text": "Stay back,", "instruct": "sharp"},
            {"speaker": "NARRATOR", "text": "Mara said.", "instruct": "calm"},
        ]
        buf = io.StringIO()
        with patch.object(rs, "call_llm_for_entries", return_value=copy.deepcopy(reply)):
            with redirect_stdout(buf):
                out = rs.review_batch(None, "fake", copy.deepcopy(book), 1, 1, LLMGenParams())
        self.assertEqual("SYSTEM", out[1]["speaker"])
        self.assertEqual("system", out[1]["bracket_role"])
        self.assertEqual("crisp", out[1]["instruct"])
        self.assertEqual("GOBLIN", out[2]["speaker"])
        self.assertEqual("speech", out[2]["bracket_role"])
        self.assertIn("review_bracket_role_preserved", buf.getvalue())
        self.assertIn("Bracket system row kept speaker SYSTEM", buf.getvalue())
        self.assertIn("Bracket speech row kept speaker GOBLIN", buf.getvalue())

    def test_labels_only_review_keeps_system_and_speech_roles_and_blocks_conflicting_annotations(self):
        book = _synthetic_book()
        reply = [
            {"n": 0, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 1, "speaker": "MARA", "instruct": "flat", "type": "SPOKEN", "spoken": True},
            {"n": 2, "speaker": "NARRATOR", "instruct": "raspy", "type": "NARRATOR", "spoken": False},
            {"n": 3, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 4, "speaker": "MARA", "instruct": "sharp"},
            {"n": 5, "speaker": "NARRATOR", "instruct": "calm"},
        ]
        buf = io.StringIO()
        with patch.object(rs, "call_llm_for_entries", return_value=copy.deepcopy(reply)):
            with redirect_stdout(buf):
                out = rs.review_batch(
                    None, "fake", copy.deepcopy(book), 1, 1, LLMGenParams(review_labels_only=True))
        self.assertEqual("SYSTEM", out[1]["speaker"])
        self.assertEqual("system", out[1]["bracket_role"])
        self.assertNotIn("type", out[1])
        self.assertNotIn("spoken", out[1])
        self.assertEqual("GOBLIN", out[2]["speaker"])
        self.assertEqual("speech", out[2]["bracket_role"])
        self.assertNotIn("type", out[2])
        self.assertNotIn("spoken", out[2])
        self.assertIn("review_bracket_role_preserved", buf.getvalue())

    def test_speech_bracket_row_allows_character_correction_and_keeps_bracket_role(self):
        book = _synthetic_book()
        reply = [
            {"n": 0, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 1, "speaker": "SYSTEM", "instruct": "flat"},
            {"n": 2, "speaker": "MARA", "instruct": "quiet"},
            {"n": 3, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 4, "speaker": "MARA", "instruct": "sharp"},
            {"n": 5, "speaker": "NARRATOR", "instruct": "calm"},
        ]
        buf = io.StringIO()
        with patch.object(rs, "call_llm_for_entries", return_value=copy.deepcopy(reply)):
            with redirect_stdout(buf):
                out = rs.review_batch(
                    None, "fake", copy.deepcopy(book), 1, 1, LLMGenParams(review_labels_only=True))
        self.assertEqual("MARA", out[2]["speaker"])
        self.assertEqual("speech", out[2]["bracket_role"])
        self.assertEqual("quiet", out[2]["instruct"])
        self.assertNotIn("review_bracket_role_preserved", buf.getvalue())

    def test_classic_review_merge_across_system_bracket_row_keeps_system_speaker(self):
        book = _synthetic_book()
        reply = [
            {"speaker": "NARRATOR", "text": "The goblin tilted its head. 【Level up】", "instruct": "calm"},
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy"},
            {"speaker": "NARRATOR", "text": "It was the only word it knew.", "instruct": "calm"},
            {"speaker": "MARA", "text": "Stay back,", "instruct": "sharp"},
            {"speaker": "NARRATOR", "text": "Mara said.", "instruct": "calm"},
        ]
        bound, quality = rs.get_review_source_binding(copy.deepcopy(book), reply)
        self.assertTrue(quality["passed"])
        self.assertEqual("SYSTEM", bound[1]["speaker"])
        self.assertEqual("system", bound[1]["bracket_role"])
        self.assertTrue(any(w["code"] == "review_bracket_role_preserved" for w in quality["warnings"]))

    def test_character_named_system_without_bracket_role_can_still_be_corrected_by_review(self):
        book = _book_with_character_named_system()
        reply = [
            {"n": 0, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 1, "speaker": "THE SYSTEM", "instruct": "flat"},
            {"n": 2, "speaker": "THE SYSTEM", "instruct": "cold"},
            {"n": 3, "speaker": "THE SYSTEM", "instruct": "cold"},
            {"n": 4, "speaker": "GOBLIN", "instruct": "raspy"},
        ]
        bound, warnings = rs.get_review_labelled_entries(copy.deepcopy(book), reply)
        # Bracket-system row stays SYSTEM and warns.
        self.assertEqual("SYSTEM", bound[1]["speaker"])
        self.assertEqual("system", bound[1]["bracket_role"])
        self.assertEqual(1, len(warnings))
        self.assertEqual("review_bracket_role_preserved", warnings[0]["code"])
        # Ordinary character named SYSTEM (no bracket_role) can be corrected to THE SYSTEM.
        self.assertEqual("THE SYSTEM", bound[2]["speaker"])
        self.assertNotIn("bracket_role", bound[2])

    def test_dedupe_excludes_system_bracket_rows_when_no_character_named_system(self):
        book = _synthetic_book()
        seen_prompts = []

        def fake_dedupe(_client, _model, _sys, user_prompt, _params, **_kw):
            seen_prompts.append(user_prompt)
            return {"SYSTEM": "MARA"}

        with patch.object(rs, "call_llm_for_object", side_effect=fake_dedupe):
            mapping, renamed, changes = rs.dedupe_speakers(None, "fake", copy.deepcopy(book))
        self.assertEqual({}, mapping)
        self.assertEqual(0, renamed)
        self.assertEqual([], changes)
        self.assertEqual(1, len(seen_prompts))
        self.assertNotIn('"SYSTEM"', seen_prompts[0])
        self.assertNotIn("【Level up】", seen_prompts[0])

    def test_dedupe_renames_character_named_system_without_touching_bracket_system_row(self):
        book = _book_with_character_named_system()
        seen_prompts = []

        def fake_dedupe(_client, _model, _sys, user_prompt, _params, **_kw):
            seen_prompts.append(user_prompt)
            return {"SYSTEM": "THE SYSTEM"}

        with patch.object(rs, "call_llm_for_object", side_effect=fake_dedupe):
            mapping, renamed, changes = rs.dedupe_speakers(None, "fake", copy.deepcopy(book))
        self.assertEqual({"SYSTEM": "THE SYSTEM"}, mapping)
        self.assertEqual(1, renamed)
        self.assertEqual([(2, "speaker", "THE SYSTEM")], changes)
        self.assertNotIn("【Level up】", seen_prompts[0])
        self.assertIn("You cannot leave yet.", seen_prompts[0])

    def test_remapped_voice_config_keeps_system_entry_when_preserved(self):
        cfg = {"SYSTEM": {"voice": "sys_v"}, "GOBLIN": {"voice": "gob_v"}}
        remapped, moved = rs._remapped_voice_config(
            cfg, {"SYSTEM": "THE SYSTEM"}, keep_sources=("SYSTEM",))
        self.assertEqual(1, moved)
        self.assertIn("SYSTEM", remapped)
        self.assertIn("THE SYSTEM", remapped)
        self.assertEqual({"voice": "sys_v"}, remapped["SYSTEM"])
        self.assertEqual({"voice": "sys_v"}, remapped["THE SYSTEM"])
        # Original input dict is untouched (Rule 17), and copied dict is not aliased.
        self.assertNotIn("THE SYSTEM", cfg)
        self.assertIsNot(remapped["SYSTEM"], remapped["THE SYSTEM"])
        remapped["THE SYSTEM"]["voice"] = "changed"
        self.assertEqual("sys_v", remapped["SYSTEM"]["voice"])

    def test_remapped_voice_config_reports_zero_moved_on_noop_keep_sources_overlap(self):
        cfg = {
            "SYSTEM": {"voice": "sys_v", "extra": 1},
            "THE SYSTEM": {"voice": "char_v", "extra": 2},
        }
        remapped, moved = rs._remapped_voice_config(
            cfg, {"SYSTEM": "THE SYSTEM"}, keep_sources=("SYSTEM",))
        self.assertEqual(0, moved)
        self.assertEqual(cfg, remapped)
        # When an overlapping target is missing a key, filling it counts as moved=1.
        partial_cfg = {
            "SYSTEM": {"voice": "sys_v", "extra": 1},
            "THE SYSTEM": {"voice": "char_v"},
        }
        remapped_partial, moved_partial = rs._remapped_voice_config(
            partial_cfg, {"SYSTEM": "THE SYSTEM"}, keep_sources=("SYSTEM",))
        self.assertEqual(1, moved_partial)
        self.assertEqual(1, remapped_partial["THE SYSTEM"]["extra"])

    def test_speech_bracket_row_blocks_narration_and_narrative_variants(self):
        book = [
            {"speaker": "GOBLIN", "text": "[First?]", "instruct": "raspy", "bracket_role": "speech"},
            {"speaker": "GOBLIN", "text": "[Second?]", "instruct": "raspy", "bracket_role": "speech"},
        ]
        reply = [
            {"n": 0, "speaker": "NARRATION", "instruct": "raspy"},
            {"n": 1, "speaker": "  narrative  ", "instruct": "raspy"},
        ]
        bound, warnings = rs.get_review_labelled_entries(copy.deepcopy(book), reply)
        self.assertEqual(["GOBLIN", "GOBLIN"], [r["speaker"] for r in bound])
        self.assertEqual(2, len(warnings))
        self.assertTrue(all(w["code"] == "review_bracket_role_preserved" for w in warnings))

    def test_main_dedupe_remap_preserves_system_voice_config_when_bracket_system_row_present(self):
        import generate_script
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "book.json"
            aliases_path = Path(tmp) / "aliases.json"
            voices_path = Path(tmp) / "voices.json"
            rows = _book_with_character_named_system()
            script_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            aliases_path.write_text("{}", encoding="utf-8")
            voices_path.write_text(json.dumps({"SYSTEM": {"voice": "sys_v"}}), encoding="utf-8")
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
                return rs.DedupeResult(
                    {"SYSTEM": "THE SYSTEM"},
                    1,
                    [(2, "speaker", "THE SYSTEM")],
                )

            with ExitStack() as stack:
                stack.enter_context(redirect_stdout(io.StringIO()))
                values = {
                    "load_app_config": {"generation": {"review_batch_size": 10}},
                    "get_active_llm_config": {},
                    "ensure_ideal_settings": (False, {}, "fixture settings"),
                    "get_current_status": {"loaded": False},
                    "make_run_client": client,
                    "wait_for_vram_headroom": True,
                    "ensure_cached_or_benchmarked_concurrency": 1,
                }
                for name, value in values.items():
                    stack.enter_context(patch.object(rs, name, return_value=value))
                stack.enter_context(patch.object(rs, "dedupe_speakers", side_effect=fake_dedupe))
                stack.enter_context(patch.object(
                    generate_script, "get_response_log_path",
                    return_value=str(Path(tmp) / "response.log"),
                ))
                argv = [
                    "review", "--input", str(script_path),
                    "--dedupe-speakers",
                    "--alias-registry", str(aliases_path),
                    "--remap-voice-config", str(voices_path),
                ]
                stack.enter_context(patch.object(sys, "argv", argv))
                rs.main()

            updated_voices = json.loads(voices_path.read_text(encoding="utf-8"))
            self.assertEqual({"voice": "sys_v"}, updated_voices.get("SYSTEM"))
            self.assertEqual({"voice": "sys_v"}, updated_voices.get("THE SYSTEM"))

    def test_review_batch_appends_bracket_role_rule_only_when_batch_has_bracket_rows(self):
        seen_sys = []

        def fake_call(_client, _model, sys_prompt, _user_prompt, _params, **_kw):
            seen_sys.append(sys_prompt)
            return None

        plain_batch = [{"speaker": "NARRATOR", "text": "The hall was quiet.", "instruct": "calm"}]
        bracket_batch = _synthetic_book()
        speech_only_batch = [
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
        ]
        with patch.object(rs, "call_llm_for_entries", side_effect=fake_call):
            rs.review_batch(None, "fake", plain_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", plain_batch, 1, 1, LLMGenParams(review_labels_only=True))
            rs.review_batch(None, "fake", bracket_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", bracket_batch, 1, 1, LLMGenParams(review_labels_only=True))
            rs.review_batch(None, "fake", speech_only_batch, 1, 1, LLMGenParams())
        # Plain batches leave the default review contract and prompt unchanged.
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[0])
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[1])
        # Batches with system or speech bracket_role rows append the rule.
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[2])
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[3])
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[4])

    def test_fingerprint_changes_for_bracket_books_and_rejects_pre_fix_checkpoint_and_receipt(self):
        cfg = {
            "llm_mode": "local",
            "llm_local": {
                "base_url": "http://127.0.0.1:1234/v1",
                "api_key": "sk-test",
                "model_name": "fake-model",
            },
            "generation": {"review_batch_size": 2, "merge_narrators": False},
        }
        args = SimpleNamespace(
            context_window=0,
            context_chars=0,
            labels_only=False,
            force_review=False,
            review_pass="forward",
            dedupe_speakers=False,
            alias_registry=None,
            remap_voice_config=None,
        )
        params = LLMGenParams()
        plain_entries = [
            {"speaker": "NARRATOR", "text": "The hall grew cold.", "instruct": "calm"},
            {"speaker": "MARA", "text": "Stay back.", "instruct": "sharp"},
        ]
        bracket_entries = [
            {"speaker": "NARRATOR", "text": "The hall grew cold.", "instruct": "calm"},
            {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
            {"speaker": "MARA", "text": "Stay back.", "instruct": "sharp"},
        ]
        speech_only_entries = [
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
        ]

        fp_default = rs.get_completed_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=())
        fp_plain = rs.get_completed_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=plain_entries)
        fp_bracket = rs.get_completed_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=bracket_entries)
        fp_speech_only = rs.get_completed_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=speech_only_entries)

        # Plain books without bracket_role rows keep the exact default fingerprint.
        self.assertEqual(fp_default, fp_plain)
        # Books with system or speech bracket_role rows get a distinct fingerprint.
        self.assertNotEqual(fp_plain, fp_bracket)
        self.assertEqual(fp_bracket, fp_speech_only)

        # A checkpoint or receipt saved under the pre-fix (plain) fingerprint must be rejected.
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.json")
            out_path = os.path.join(tmp, "out.json")
            corrupted_batch1 = [
                {"speaker": "NARRATOR", "text": "The hall grew cold.", "instruct": "calm"},
                {"speaker": "NARRATOR", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
            ]
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump(bracket_entries, f, ensure_ascii=False)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(corrupted_batch1, f, ensure_ascii=False)
            source_sha = rs._entries_fingerprint(bracket_entries)
            out_sha = rs._entries_fingerprint(corrupted_batch1)
            stats = {
                "text_changed": 0, "speaker_changed": 1, "instruct_changed": 0,
                "annotations_changed": 0, "entries_changed": 1, "entries_added": 0,
                "entries_removed": 0, "batches_failed": 0, "batches_skipped_vram": 0,
                "unreviewed_rows": 0,
            }
            accounting = rs.get_review_runtime_accounting(
                None, source_sha, len(bracket_entries), stats, [], [], 0)
            rs.save_checkpoint(
                out_path,
                completed_batches=1,
                total_batches=2,
                batch_size=2,
                context_window=0,
                all_corrected=corrupted_batch1,
                total_stats=stats,
                previous_tail=corrupted_batch1[-2:],
                batch_lengths=[2],
                failed_batches=[],
                source_sha256=source_sha,
                source_offsets=[2],
                execution_sha256=fp_plain,
                settings_fingerprint=fp_plain,
                accounting=accounting,
                batch_outcomes=["ok"],
            )
            windows = rs.get_review_entry_windows(bracket_entries, cfg["generation"])
            loaded = rs.load_checkpoint(
                out_path,
                total_batches=2,
                batch_size=2,
                context_window=0,
                entries=bracket_entries,
                execution_sha256=fp_bracket,
                input_sha256=source_sha,
                input_entries=bracket_entries,
                review_windows=windows,
            )
            self.assertIsNone(loaded)

            rs.save_completed_review_receipt(
                in_path, out_path, source_sha, out_sha, fp_plain, review_pass="forward")
            sfp_bracket = rs.get_review_settings_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", None, bracket_entries)
            companions = rs.get_review_companion_identity(args)
            matched, _reason, *_ = rs.get_reusable_review_completion(
                in_path, out_path, source_sha, out_sha, fp_bracket, (), "forward", companions,
                settings_fingerprint=sfp_bracket, output_entry_count=len(corrupted_batch1))
            self.assertFalse(matched)

    def test_rejected_speaker_traits_do_not_leak_onto_system_or_wipe_speech_traits(self):
        book = [
            {"speaker": "SYSTEM", "text": "【Quest cleared】", "instruct": "flat", "bracket_role": "system"},
            {
                "speaker": "GOBLIN",
                "text": "[Who goes there?]",
                "instruct": "raspy",
                "bracket_role": "speech",
                "speaker_gender": "male",
                "speaker_age_group": "adult",
                "speaker_ageless": False,
            },
            {"speaker": "MARA", "text": "Stay back.", "instruct": "sharp"},
            {"speaker": "GOBLIN", "text": "[Over here.]", "instruct": "raspy", "bracket_role": "speech"},
        ]
        reply = [
            {
                "n": 0, "speaker": "MARA", "instruct": "flat",
                "type": "SPOKEN", "spoken": True,
                "speaker_gender": "female", "speaker_age_group": "young_adult", "speaker_ageless": False,
            },
            {
                "n": 1, "speaker": "NARRATOR", "instruct": "raspy",
                "type": "NARRATOR", "spoken": False,
                "speaker_gender": None, "speaker_age_group": None, "speaker_ageless": None,
            },
            {
                "n": 2, "speaker": "MARA", "instruct": "sharp",
                "speaker_gender": "female", "speaker_age_group": "young_adult", "speaker_ageless": False,
            },
            {
                "n": 3, "speaker": "MARA", "instruct": "quiet",
                "speaker_gender": "female", "speaker_age_group": "young_adult", "speaker_ageless": False,
            },
        ]
        bound, warnings = rs.get_review_labelled_entries(copy.deepcopy(book), reply)
        # Rejected speaker on system row must not stamp character traits onto SYSTEM.
        self.assertEqual("SYSTEM", bound[0]["speaker"])
        for field in rs.REVIEW_SPEAKER_FIELDS:
            self.assertNotIn(field, bound[0])
        # Rejected NARRATOR on speech row must not wipe GOBLIN's existing traits.
        self.assertEqual("GOBLIN", bound[1]["speaker"])
        self.assertEqual("male", bound[1].get("speaker_gender"))
        self.assertEqual("adult", bound[1].get("speaker_age_group"))
        self.assertIs(False, bound[1].get("speaker_ageless"))
        # Control: normal speaker and accepted character-to-character speech correction still get traits.
        self.assertEqual("MARA", bound[2]["speaker"])
        self.assertEqual("female", bound[2].get("speaker_gender"))
        self.assertEqual("young_adult", bound[2].get("speaker_age_group"))
        self.assertIs(False, bound[2].get("speaker_ageless"))
        self.assertEqual("MARA", bound[3]["speaker"])
        self.assertEqual("speech", bound[3].get("bracket_role"))
        self.assertEqual("female", bound[3].get("speaker_gender"))
        self.assertEqual("young_adult", bound[3].get("speaker_age_group"))
        self.assertEqual(2, len(warnings))


class ExcludedBracketParagraphCountTests(unittest.TestCase):
    def test_counts_html_markup_inside_quotation_and_ornaments_separately(self):
        chunk = "\n\n".join([
            "The hall was dark.",
            "<div>",
            "</div>",
            "<!-- comment -->",
            "<!-- -->",
            '<div id="broken>',
            "[...]",
            "【…】",
            "“Wait here.",
            "[Hello?]",
            "I will return.”",
            "[Over here.]",
            "【Level up】",
            "<MENU>",
        ])
        roles = br.get_bracket_roles({
            "square": "speech",
            "angle": "speech",
            "lenticular": "system",
            "double_angle": "narration",
        })
        analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=roles))
        kept = br.get_bracket_paragraphs(chunk, analysis, roles)
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        # Kept: [Over here.], 【Level up】, <MENU>
        self.assertEqual(3, len(kept))
        # HTML markup: <div>, </div>, <!-- comment -->, <!-- -->, <div id="broken> = 5
        self.assertEqual(5, excluded["html_markup"])
        # Ornaments: [...], 【…】 = 2
        self.assertEqual(2, excluded["ornament"])
        # Inside quotation: [Hello?] = 1
        self.assertEqual(1, excluded["inside_quotation"])
        self.assertEqual(8, excluded["total"])

    def test_narration_shapes_and_none_roles_count_zero_excluded(self):
        chunk = '<div>\n\n</div>\n\n<div id="a" id="b">\n\n[...]\n\n【…】'
        analysis_none = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=None))
        self.assertEqual(
            {"html_markup": 0, "inside_quotation": 0, "ornament": 0, "total": 0},
            br.get_excluded_bracket_paragraph_counts(chunk, analysis_none, None),
        )
        # Only lenticular configured: HTML angle tags, damaged tags, and square ornaments are ignored.
        roles = br.get_bracket_roles({"lenticular": "system"})
        analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=roles))
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        self.assertEqual(0, excluded["html_markup"])
        self.assertEqual(1, excluded["ornament"])
        self.assertEqual(1, excluded["total"])

    def test_html_with_empty_comments_counts_as_html_markup_not_ornament(self):
        roles = br.get_bracket_roles({"angle": "speech"})
        cases = [
            ("Intro.\n\n<div>\n<!-- -->\n</div>\n\nEnd.", 3),
            ("Intro.\n\n<div><!-- --></div>\n\nEnd.", 1),
            ("Intro.\n\n<!-- --> <!-- -->\n\nEnd.", 1),
            ("Intro.\n\n<!-- -->.\n\nEnd.", 1),
        ]
        for chunk, expected_html in cases:
            with self.subTest(chunk=chunk):
                analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=roles))
                self.assertEqual([], br.get_bracket_paragraphs(chunk, analysis, roles))
                excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
                self.assertEqual(expected_html, excluded["html_markup"])
                self.assertEqual(0, excluded["ornament"])
                self.assertEqual(expected_html, excluded["total"])

    def test_multiline_angle_paragraph_counts_line_ornaments_and_damaged_tags(self):
        chunk = 'Intro.\n\n<Hello>\n<...>\n\n<div>\n<div id="broken>\n</div>\n\nEnd.'
        roles = br.get_bracket_roles({"angle": "speech"})
        analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=roles))
        kept = br.get_bracket_paragraphs(chunk, analysis, roles)
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        self.assertEqual([], kept)
        self.assertEqual(3, excluded["html_markup"])
        self.assertEqual(1, excluded["ornament"])
        self.assertEqual(4, excluded["total"])

    def test_damaged_tags_and_empty_comments_inside_quotations_count_as_inside_quotation(self):
        chunk = '“Wait here.\n\n<div>\n\n<!-- -->\n\n<div id="broken>\n\nI will return.”\n\n</div>'
        roles = br.get_bracket_roles({"angle": "speech"})
        analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=roles))
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        self.assertEqual(3, excluded["inside_quotation"])
        self.assertEqual(1, excluded["html_markup"])
        self.assertEqual(0, excluded["ornament"])
        self.assertEqual(4, excluded["total"])


if __name__ == "__main__":
    unittest.main()
