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
import cliff_review_checkpoint
import review_script as rs
import cliff_speaker_dedupe
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
import three_pass_generate as tp
from generate_script import LLMGenParams
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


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

        with patch.object(cliff_speaker_dedupe, "call_llm_for_object", side_effect=fake_dedupe):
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

        with patch.object(cliff_speaker_dedupe, "call_llm_for_object", side_effect=fake_dedupe):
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
        # When an existing target is a non-dict (e.g. None), replacing it counts as moved=1.
        nondict_cfg = {"SYSTEM": {"voice": "sys_v"}, "THE SYSTEM": None}
        remapped_nondict, moved_nondict = rs._remapped_voice_config(
            nondict_cfg, {"SYSTEM": "THE SYSTEM"}, keep_sources=("SYSTEM",))
        self.assertEqual(1, moved_nondict)
        self.assertEqual({"voice": "sys_v"}, remapped_nondict["THE SYSTEM"])
        self.assertEqual({"voice": "sys_v"}, remapped_nondict["SYSTEM"])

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
                stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp) / "response.log")))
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
        system_only_batch = [
            {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
        ]
        speech_only_batch = [
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
        ]
        unknown_role_batch = [
            {"speaker": "NARRATOR", "text": "The hall was quiet.", "instruct": "calm", "bracket_role": "other"},
        ]
        with patch.object(rs, "call_llm_for_entries", side_effect=fake_call):
            rs.review_batch(None, "fake", plain_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", plain_batch, 1, 1, LLMGenParams(review_labels_only=True))
            rs.review_batch(None, "fake", bracket_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", bracket_batch, 1, 1, LLMGenParams(review_labels_only=True))
            rs.review_batch(None, "fake", system_only_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", speech_only_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", unknown_role_batch, 1, 1, LLMGenParams())
        # Plain and unknown-role batches leave the default review contract and prompt unchanged.
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[0])
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[1])
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[6])
        # Batches with system or speech bracket_role rows append the rule.
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[2])
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[3])
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[4])
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[5])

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
        system_only_entries = [
            {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
        ]
        speech_only_entries = [
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
        ]
        unknown_role_entries = [
            {"speaker": "NARRATOR", "text": "The hall grew cold.", "instruct": "calm", "bracket_role": "other"},
        ]

        captured_identities = []
        orig_identity = rs.get_run_fingerprint_identity

        def spy_identity(identity):
            captured_identities.append(copy.deepcopy(identity))
            return orig_identity(identity)

        with patch.object(cliff_review_checkpoint, "get_run_fingerprint_identity", side_effect=spy_identity):
            fp_default = rs.get_completed_review_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", entries=())
            fp_plain = rs.get_completed_review_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", entries=plain_entries)
            fp_unknown = rs.get_completed_review_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", entries=unknown_role_entries)
            fp_bracket = rs.get_completed_review_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", entries=bracket_entries)
            fp_system_only = rs.get_completed_review_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", entries=system_only_entries)
            fp_speech_only = rs.get_completed_review_fingerprint(
                cfg, cfg["llm_local"], params, args, None, "fake-model", entries=speech_only_entries)

        # Plain and unknown-role books omit review_bracket_role_rule and keep the default fingerprint.
        self.assertEqual(fp_default, fp_plain)
        self.assertEqual(fp_default, fp_unknown)
        for plain_id in captured_identities[:3]:
            self.assertNotIn("review_bracket_role_rule", plain_id)
        # System-only, speech-only, and combined bracket books bind review_bracket_role_rule.
        self.assertNotEqual(fp_plain, fp_bracket)
        self.assertEqual(fp_bracket, fp_system_only)
        self.assertEqual(fp_bracket, fp_speech_only)
        for bracket_id in captured_identities[3:]:
            self.assertEqual(rs.REVIEW_BRACKET_ROLE_RULE, bracket_id.get("review_bracket_role_rule"))

        # Legacy fingerprint must also bind review_bracket_role_rule for bracket books only.
        legacy_default = rs.get_legacy_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=())
        legacy_plain = rs.get_legacy_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=plain_entries)
        legacy_bracket = rs.get_legacy_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=bracket_entries)
        legacy_system_only = rs.get_legacy_review_fingerprint(
            cfg, cfg["llm_local"], params, args, None, "fake-model", entries=system_only_entries)
        self.assertEqual(legacy_default, legacy_plain)
        self.assertNotEqual(legacy_plain, legacy_bracket)
        self.assertEqual(legacy_bracket, legacy_system_only)

        # Changing REVIEW_BRACKET_ROLE_RULE changes bracket digests (current and legacy) but not plain digests.
        with patch_family((rs, cliff_review_checkpoint), "REVIEW_BRACKET_ROLE_RULE", "altered bracket rule"):
            self.assertEqual(
                fp_plain,
                rs.get_completed_review_fingerprint(
                    cfg, cfg["llm_local"], params, args, None, "fake-model", entries=plain_entries),
            )
            self.assertNotEqual(
                fp_bracket,
                rs.get_completed_review_fingerprint(
                    cfg, cfg["llm_local"], params, args, None, "fake-model", entries=bracket_entries),
            )
            self.assertEqual(
                legacy_plain,
                rs.get_legacy_review_fingerprint(
                    cfg, cfg["llm_local"], params, args, None, "fake-model", entries=plain_entries),
            )
            self.assertNotEqual(
                legacy_bracket,
                rs.get_legacy_review_fingerprint(
                    cfg, cfg["llm_local"], params, args, None, "fake-model", entries=bracket_entries),
            )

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

    def test_rejected_narrator_does_not_leak_or_clear_type_and_accepted_system_drops_traits(self):
        book = [
            {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
            {
                "speaker": "GOBLIN",
                "text": "[Second?]",
                "instruct": "raspy",
                "bracket_role": "speech",
                "type": "SPOKEN",
                "spoken": True,
                "speaker_gender": "male",
                "speaker_age_group": "adult",
                "speaker_ageless": False,
            },
            {"speaker": "SYSTEM", "text": "【Skill gained】", "instruct": "flat", "bracket_role": "system"},
            {"speaker": "MARA", "text": "Stay back.", "instruct": "sharp"},
        ]
        reply = [
            # 1) Rejected NARRATOR on SYSTEM must not stamp type="NARRATOR" onto SYSTEM.
            {"n": 0, "speaker": "NARRATOR", "instruct": "flat", "type": "NARRATOR", "spoken": False},
            # 2) Rejected NARRATOR with type=None on speech must not clear type="SPOKEN".
            {"n": 1, "speaker": "NARRATOR", "instruct": "raspy", "type": None, "spoken": None},
            # 3) Accepted speaker="SYSTEM" must not attach character traits to SYSTEM bracket rows.
            {
                "n": 2, "speaker": "SYSTEM", "instruct": "flat",
                "speaker_gender": "female", "speaker_age_group": "young_adult", "speaker_ageless": True,
            },
            # Control: normal speaker still gets its type and character traits.
            {
                "n": 3, "speaker": "MARA", "instruct": "sharp",
                "type": "SPOKEN", "spoken": True,
                "speaker_gender": "female", "speaker_age_group": "young_adult", "speaker_ageless": False,
            },
        ]
        bound, warnings = rs.get_review_labelled_entries(copy.deepcopy(book), reply)
        with self.subTest("rejected_narrator_on_system_drops_type"):
            self.assertEqual("SYSTEM", bound[0]["speaker"])
            self.assertNotIn("type", bound[0])
            self.assertNotIn("spoken", bound[0])
        with self.subTest("rejected_narrator_null_type_on_speech_preserves_type"):
            self.assertEqual("GOBLIN", bound[1]["speaker"])
            self.assertEqual("SPOKEN", bound[1].get("type"))
            self.assertIs(True, bound[1].get("spoken"))
            self.assertEqual("male", bound[1].get("speaker_gender"))
        with self.subTest("accepted_system_drops_character_traits"):
            self.assertEqual("SYSTEM", bound[2]["speaker"])
            self.assertNotIn("speaker_gender", bound[2])
            self.assertNotIn("speaker_age_group", bound[2])
            self.assertNotIn("speaker_ageless", bound[2])
        with self.subTest("control_normal_speaker_keeps_type_and_traits"):
            self.assertEqual("MARA", bound[3]["speaker"])
            self.assertEqual("SPOKEN", bound[3].get("type"))
            self.assertIs(True, bound[3].get("spoken"))
            self.assertEqual("female", bound[3].get("speaker_gender"))
            self.assertEqual("young_adult", bound[3].get("speaker_age_group"))
            self.assertIs(False, bound[3].get("speaker_ageless"))
        self.assertEqual(2, len(warnings))

    def test_accepted_bracket_rows_strip_only_conflicting_type_and_spoken(self):
        sys_orig = [{"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"}]
        # Accepted SYSTEM with conflicting SPOKEN / spoken=True plus character traits strips all of them.
        sys_entry = {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat"}
        _bound, ann_conflict, warn = rs.get_review_bracket_role_bound_entry(
            sys_entry, sys_orig,
            {"type": "SPOKEN", "spoken": True, "speaker_gender": "female",
             "speaker_age_group": "adult", "speaker_ageless": True},
        )
        self.assertIsNone(warn)
        self.assertEqual({}, ann_conflict)
        # Accepted SYSTEM with non-conflicting NARRATOR / spoken=False retains type and spoken.
        _bound, ann_ok, warn = rs.get_review_bracket_role_bound_entry(
            sys_entry, sys_orig,
            {"type": "NARRATOR", "spoken": False, "speaker_gender": "female"},
        )
        self.assertIsNone(warn)
        self.assertEqual({"type": "NARRATOR", "spoken": False}, ann_ok)

        speech_orig = [{"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"}]
        speech_entry = {"speaker": "MARA", "text": "[Hello?]", "instruct": "quiet"}
        # Accepted character on speech row strips conflicting type="NARRATOR" and spoken=False, keeps traits.
        _bound, ann_sp_conflict, warn = rs.get_review_bracket_role_bound_entry(
            speech_entry, speech_orig,
            {"type": "NARRATOR", "spoken": False, "speaker_gender": "female"},
        )
        self.assertIsNone(warn)
        self.assertEqual({"speaker_gender": "female"}, ann_sp_conflict)
        # Accepted character on speech row retains type="SPOKEN", spoken=True, and traits.
        _bound, ann_sp_ok, warn = rs.get_review_bracket_role_bound_entry(
            speech_entry, speech_orig,
            {"type": "SPOKEN", "spoken": True, "speaker_gender": "female"},
        )
        self.assertIsNone(warn)
        self.assertEqual({"type": "SPOKEN", "spoken": True, "speaker_gender": "female"}, ann_sp_ok)

    def test_bracket_role_bound_entry_edge_cases_mixed_roles_and_narrator_originals(self):
        # Mixed roles in original_entries must not force bracket-role binding.
        # Use two valid roles so set iteration order cannot depend on PYTHONHASHSEED.
        mixed_orig = [
            {"speaker": "SYSTEM", "text": "【Level up】", "bracket_role": "system"},
            {"speaker": "GOBLIN", "text": "[Hello?]", "bracket_role": "speech"},
        ]
        mixed_entry = {"speaker": "NARRATOR", "text": "【Level up】 [Hello?]", "instruct": "calm"}
        bound, ann, warn = rs.get_review_bracket_role_bound_entry(
            mixed_entry, mixed_orig, {"type": "NARRATOR"})
        self.assertEqual("NARRATOR", bound["speaker"])
        self.assertEqual({"type": "NARRATOR"}, ann)
        self.assertIsNone(warn)

        # Speech row with earlier NARRATOR or blank original restores the first real character speaker.
        speech_proposed = {"speaker": "NARRATOR", "text": "[Hello?]", "instruct": "raspy"}
        bound_nar, ann_nar, warn_nar = rs.get_review_bracket_role_bound_entry(
            speech_proposed,
            [
                {"speaker": "NARRATOR", "bracket_role": "speech"},
                {"speaker": "GOBLIN", "bracket_role": "speech"},
            ],
            {"type": "NARRATOR", "spoken": False},
        )
        self.assertEqual("GOBLIN", bound_nar["speaker"])
        self.assertEqual({}, ann_nar)
        self.assertEqual("review_bracket_role_preserved", warn_nar["code"])

        bound_blank, ann_blank, warn_blank = rs.get_review_bracket_role_bound_entry(
            speech_proposed,
            [
                {"speaker": "   ", "bracket_role": "speech"},
                {"speaker": "GOBLIN", "bracket_role": "speech"},
            ],
            {"type": "NARRATOR"},
        )
        self.assertEqual("GOBLIN", bound_blank["speaker"])
        self.assertEqual({}, ann_blank)
        self.assertEqual("review_bracket_role_preserved", warn_blank["code"])

        # Speech row whose originals are all NARRATOR cannot invent a speaker and does not warn.
        bound_none, ann_none, warn_none = rs.get_review_bracket_role_bound_entry(
            speech_proposed,
            [{"speaker": "NARRATOR", "bracket_role": "speech"}],
            {"type": "NARRATOR", "spoken": False},
        )
        self.assertEqual("NARRATOR", bound_none["speaker"])
        self.assertEqual({}, ann_none)
        self.assertIsNone(warn_none)

    def test_main_active_and_saved_review_pass_voice_remapper_preserving_system(self):
        import generate_script
        import script_selection_binding

        plain_rows = [
            {"speaker": "NARRATOR", "text": "The console flickered.", "instruct": "calm"},
            {"speaker": "SYSTEM", "text": "You cannot leave yet.", "instruct": "cold"},
            {"speaker": "THE SYSTEM", "text": "Try again.", "instruct": "cold"},
        ]

        def run_main_and_capture(mode, rows):
            captured = []
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                aliases_path = data_dir / "character_aliases.json"
                aliases_path.write_text("{}", encoding="utf-8")
                if mode == "active":
                    script_path = data_dir / "annotated_script.json"
                    voices_path = data_dir / "voice_config.json"
                    pub_attr = "publish_controlled_script_edit"
                else:
                    saved_dir = data_dir / "scripts"
                    saved_dir.mkdir()
                    script_path = saved_dir / "book.json"
                    voices_path = saved_dir / "book.voice_config.json"
                    pub_attr = "publish_saved_script_edit"
                script_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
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
                        [(1, "speaker", "THE SYSTEM")],
                    )

                def fake_publish(*_a, **kw):
                    captured.append(kw.get("remap_voice_config"))
                    return 1

                with ExitStack() as stack:
                    stack.enter_context(redirect_stdout(io.StringIO()))
                    stack.enter_context(patch.object(rs, "get_runtime_data_dir", return_value=str(data_dir)))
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
                    stack.enter_context(patch.object(script_selection_binding, pub_attr, side_effect=fake_publish))
                    stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(data_dir / "response.log")))
                    argv = [
                        "review", "--input", str(script_path),
                        "--dedupe-speakers",
                        "--alias-registry", str(aliases_path),
                        "--remap-voice-config", str(voices_path),
                    ]
                    stack.enter_context(patch.object(sys, "argv", argv))
                    rs.main()
            self.assertEqual(1, len(captured))
            self.assertTrue(callable(captured[0]))
            return captured[0]

        for mode in ("active", "saved"):
            with self.subTest(mode=mode, kind="with_bracket_system"):
                remapper = run_main_and_capture(mode, _book_with_character_named_system())
                remapped, moved = remapper({"SYSTEM": {"voice": "sys_v"}}, {"SYSTEM": "THE SYSTEM"})
                self.assertEqual(1, moved)
                self.assertEqual({"voice": "sys_v"}, remapped.get("SYSTEM"))
                self.assertEqual({"voice": "sys_v"}, remapped.get("THE SYSTEM"))
            with self.subTest(mode=mode, kind="plain_control"):
                remapper = run_main_and_capture(mode, plain_rows)
                remapped, moved = remapper({"SYSTEM": {"voice": "sys_v"}}, {"SYSTEM": "THE SYSTEM"})
                self.assertEqual(1, moved)
                self.assertNotIn("SYSTEM", remapped)
                self.assertEqual({"voice": "sys_v"}, remapped.get("THE SYSTEM"))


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
        chunk = 'Intro.\n\n<Hello>\n<...>\n\n  <div>\n  <div id="broken>\n  </div>\n\nEnd.'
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

    def test_mixed_non_html_and_damaged_tag_with_empty_comment(self):
        roles = br.get_bracket_roles({"angle": "speech"})
        # Non-HTML angle span paired with empty comment is ornament, not html_markup.
        mixed_chunk = "Intro.\n\n<Hello><!-- -->\n\nEnd."
        mixed_analysis = tp.get_segment_analysis(mixed_chunk, LLMGenParams(bracket_roles=roles))
        mixed_excluded = br.get_excluded_bracket_paragraph_counts(mixed_chunk, mixed_analysis, roles)
        self.assertEqual(0, mixed_excluded["html_markup"])
        self.assertEqual(1, mixed_excluded["ornament"])
        self.assertEqual(1, mixed_excluded["total"])

        # Empty comment paired with damaged HTML tag and surrounding punctuation reaches per-span check
        # with start > 0 and counts as html_markup, not ornament.
        damaged_chunk = "Intro.\n\n.<!-- --><div id=a id=b>.\n\nEnd."
        damaged_analysis = tp.get_segment_analysis(damaged_chunk, LLMGenParams(bracket_roles=roles))
        damaged_excluded = br.get_excluded_bracket_paragraph_counts(damaged_chunk, damaged_analysis, roles)
        self.assertEqual(1, damaged_excluded["html_markup"])
        self.assertEqual(0, damaged_excluded["ornament"])
        self.assertEqual(1, damaged_excluded["total"])

    def test_excluded_counts_forwards_system_rows_and_auto_quote_roles(self):
        import pass_quality
        chunk = '【Status: "Open】\n\n[...]\n\nEnd.'
        roles = br.get_bracket_roles({"square": "speech", "lenticular": "system"})
        analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=roles))
        # Without system_rows, the unclosed quote inside the SYSTEM row puts both rows inside_quotation.
        without_sys = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        self.assertEqual(2, without_sys["inside_quotation"])
        self.assertEqual(0, without_sys["ornament"])

        system_rows = [{"type": "SYSTEM", "text": '【Status: "Open】'}]
        seen_calls = []
        orig_sqa = pass_quality.get_system_quote_analysis

        def spy_sqa(source, entries, base_analysis, *, auto_quote_roles=False, first=None):
            seen_calls.append((entries, auto_quote_roles))
            return orig_sqa(source, entries, base_analysis, auto_quote_roles=auto_quote_roles, first=first)

        with patch_family(PASS_QUALITY_FAMILY, "get_system_quote_analysis", side_effect=spy_sqa):
            with_sys = br.get_excluded_bracket_paragraph_counts(
                chunk, analysis, roles, system_rows=system_rows, auto_quote_roles=True)
        self.assertEqual(0, with_sys["inside_quotation"])
        self.assertEqual(1, with_sys["ornament"])
        self.assertEqual(1, len(seen_calls))
        self.assertEqual(system_rows, seen_calls[0][0])
        self.assertIs(True, seen_calls[0][1])

    def test_excluded_counts_unnormalized_partial_roles_dict_defaults_other_shapes_to_narration(self):
        chunk = "<div>\n\n[...]\n\n【…】"
        partial_roles = {"lenticular": "system"}
        analysis = tp.get_segment_analysis(chunk, LLMGenParams(bracket_roles=br.get_bracket_roles(partial_roles)))
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, partial_roles)
        self.assertEqual(0, excluded["html_markup"])
        self.assertEqual(1, excluded["ornament"])
        self.assertEqual(1, excluded["total"])


if __name__ == "__main__":
    unittest.main()
