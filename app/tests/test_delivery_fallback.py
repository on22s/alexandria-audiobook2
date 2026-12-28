import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import project
import three_pass_generate as tp
from generate_script import LLMGenParams
from tests.test_three_pass_generate import _client_returning
from tests.test_support import intercept_book_publications
from tests.refactor_patch_helpers import get_project_family, patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY


class DeliveryFallbackTests(unittest.TestCase):
    def setUp(self):
        self.params = LLMGenParams(max_tokens=500, temperature=0.1)
        self.rows = [
            {"speaker": "NARRATOR", "text": "The room was cold."},
            {"speaker": "NARRATOR", "text": "The lamps flickered."},
        ]
        self.bad = [{"n": 0, "head": "wrong frozen text", "instruct": ""}]

    def test_exhaustion_marks_defaults_without_mutating_inputs(self):
        original = copy.deepcopy(self.rows)
        out = tp.instruct_batch(_client_returning([self.bad] * 10), "m",
                                self.rows, self.params, max_retries=1)
        self.assertEqual(original, self.rows)
        self.assertEqual([True, True], [row.get("instruct_unchecked") for row in out])
        self.assertEqual([tp.default_instruct(row) for row in original],
                         [row["instruct"] for row in out])
        self.assertEqual([row["text"] for row in original], [row["text"] for row in out])

    def test_validated_success_clears_prior_marker_only(self):
        prior = dict(self.rows[0], instruct_unchecked=True, extra="preserved")
        good = [{"n": 0, "head": prior["text"], "instruct": "Quiet, measured."}]
        out = tp.instruct_batch(_client_returning([good]), "m", [prior], self.params)
        self.assertNotIn("instruct_unchecked", out[0])
        self.assertEqual("Quiet, measured.", out[0]["instruct"])
        self.assertEqual("preserved", out[0]["extra"])
        self.assertIs(True, prior["instruct_unchecked"])

    def test_adaptive_split_marks_only_exhausted_leaf(self):
        good = [{"n": 0, "head": self.rows[0]["text"], "instruct": "Quiet, measured."}]
        # Only force the native runtime split decision; calls, validation and
        # leaf fallback remain real. Outer failure followed by one good leaf.
        with patch_family(THREE_PASS_FAMILY, "get_exhausted_runtime_batch_ranges",
                          side_effect=[[(0, 1), (1, 2)], None]):
            out = tp.instruct_batch(_client_returning([self.bad, good, self.bad]),
                                    "m", self.rows, self.params, max_retries=0)
        self.assertNotIn("instruct_unchecked", out[0])
        self.assertIs(True, out[1].get("instruct_unchecked"))
        self.assertEqual("Quiet, measured.", out[0]["instruct"])
        self.assertEqual(tp.default_instruct(self.rows[1]), out[1]["instruct"])

    def test_native_run_manifest_and_checkpoint_record_exact_fallback_rows(self):
        source = "The room was cold. The lamps flickered. ..."
        segmented = [{"type": "NARRATOR", "text": row["text"]} for row in self.rows]
        segmented.append({"type": "NARRATOR", "text": "..."})
        with tempfile.TemporaryDirectory() as tmp, patch_family(
                THREE_PASS_FAMILY, "segment_chunk_adaptively", return_value=segmented):
            output = str(Path(tmp) / "book.json")
            out = tp.run_three_pass(_client_returning([self.bad] * 20), "m", source,
                                    self.params, chunk_size=6000, output_path=output)
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
            self.assertEqual("complete", manifest["status"])
            self.assertEqual({"count": 2, "entries": [1, 2]}, manifest.get("delivery_review"))
            self.assertIs(True, out[0].get("instruct_unchecked"))
            self.assertIs(True, out[1].get("instruct_unchecked"))
            self.assertNotIn("instruct_unchecked", out[2])
            from generation_checkpoint_deltas import load_generation_delta_checkpoint
            checkpoint = load_generation_delta_checkpoint(tp.three_pass_checkpoint_path(output))
            self.assertEqual([True, True, None],
                             [row.get("instruct_unchecked") for row in checkpoint["annotated"]])

    def test_targeted_retry_calls_only_pass3_with_original_neighbors(self):
        rows = [dict(self.rows[0], instruct="Already approved."),
                dict(self.rows[1], instruct="Neutral, even narration.", instruct_unchecked=True),
                {"speaker": "NARRATOR", "text": "He went outside.", "instruct": "Keep this."}]
        original = copy.deepcopy(rows)
        client = _client_returning([[
            {"n": 0, "head": rows[1]["text"], "instruct": "Soft, hesitant."}]])
        with patch_family(THREE_PASS_FAMILY, "instruct_batch", wraps=tp.instruct_batch) as instruct, \
                patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=AssertionError("pass1 called")), \
                patch_family(THREE_PASS_FAMILY, "attribute_batch", side_effect=AssertionError("pass2 called")):
            out = tp.retry_delivery_instructions(client, "m", rows, self.params)
        self.assertEqual(original, rows)
        self.assertEqual(original[0], out[0])
        self.assertEqual(original[2], out[2])
        self.assertEqual("Soft, hesitant.", out[1]["instruct"])
        self.assertNotIn("instruct_unchecked", out[1])
        self.assertEqual([rows[1]], instruct.call_args.args[2])
        self.assertEqual([{"previous_context": rows[0], "next_context": rows[2]}],
                         instruct.call_args.kwargs["neighbor_contexts"])

    def test_targeted_retry_exhaustion_retains_warning_and_cancellation_stops_calls(self):
        rows = [dict(self.rows[0], instruct=tp.default_instruct(self.rows[0]),
                     instruct_unchecked=True)]
        original = copy.deepcopy(rows)
        out = tp.retry_delivery_instructions(_client_returning([self.bad] * 10),
                                             "m", rows, self.params)
        self.assertEqual(original, out)
        with patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=AssertionError("called after cancellation")):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                tp.retry_delivery_instructions(None, "m", rows, self.params,
                    cancel_check=lambda: (_ for _ in ()).throw(RuntimeError("cancelled")))
        self.assertEqual(original, rows)

    def test_unreachable_provider_cannot_report_a_successful_delivery_retry(self):
        from types import SimpleNamespace
        rows = [dict(self.rows[0], instruct=tp.default_instruct(self.rows[0]),
                     instruct_unchecked=True)]
        original = copy.deepcopy(rows)
        attempts = []
        requests = []
        def unavailable(**kwargs):
            requests.append(kwargs)
            raise ConnectionError('offline fixture')
        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=unavailable)))
        with self.assertRaisesRegex(RuntimeError, 'LLM unavailable'):
            tp.retry_delivery_instructions(client, 'm', rows, self.params,
                                           attempt_observer=attempts.append)
        self.assertTrue(requests)
        self.assertTrue(attempts)
        self.assertTrue(all(attempt['outcome'] == 'api_error' for attempt in attempts))
        self.assertEqual(original, rows)

    def test_native_review_narrator_merging_preserves_fallback_metadata(self):
        from review_script import merge_consecutive_narrators
        checked = dict(self.rows[0], instruct='Neutral.')
        unchecked = dict(self.rows[1], instruct='Neutral.', instruct_unchecked=True)
        for rows in ([checked, unchecked], [unchecked, checked]):
            original = copy.deepcopy(rows)
            merged, count = merge_consecutive_narrators(rows)
            self.assertEqual(0, count)
            self.assertEqual(original, merged)
            self.assertEqual(original, rows)
        rows = [dict(checked, instruct_unchecked=True), unchecked]
        merged, count = merge_consecutive_narrators(rows)
        self.assertEqual(1, count)
        self.assertEqual(1, tp.get_delivery_review_info(merged)['count'])
        self.assertIs(True, merged[0]['instruct_unchecked'])
        self.assertEqual(rows[0]['text'] + ' ' + rows[1]['text'], merged[0]['text'])

    def test_native_regrouping_preserves_unaffected_audio_and_detaches_changed_rows(self):
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        rows = [dict(row, instruct="Neutral, even narration.", instruct_unchecked=True)
                for row in self.rows]
        rows.append({"speaker": "ELENA", "text": "Wait for me.", "instruct": "Firm."})
        chunks = [dict(row, id=i, uid=f"uid-{i}", status="done", audio_path=f"audio-{i}.wav")
                  for i, row in enumerate(group_into_chunks(rows))]
        original = copy.deepcopy(chunks)
        updated = [dict(rows[0], instruct="Quiet."), dict(rows[1], instruct="Tense."), rows[2]]
        out = get_delivery_retry_chunks(rows, updated, chunks)
        self.assertEqual(3, len(out))
        self.assertEqual(dict(chunks[1], id=2), out[2])
        self.assertEqual([None, None], [row["audio_path"] for row in out[:2]])
        self.assertEqual(["pending", "pending"], [row["status"] for row in out[:2]])
        self.assertTrue(all(row["uid"] not in {"uid-0", "uid-1"} for row in out[:2]))
        self.assertEqual(original, chunks)
        for edited in ([dict(chunks[0], text="Editor correction."), chunks[1]],
                       list(reversed(chunks)),
                       [dict(chunks[0], character_style="Warm"), chunks[1]]):
            with self.assertRaisesRegex(ValueError, "Editor"):
                get_delivery_retry_chunks(rows, updated, edited)
        self.assertIsNone(get_delivery_retry_chunks(rows, updated, None))
        # Recognise current and historical canonical layouts, even when a
        # manual re-chunk happens to match one: keep the actual stored takes.
        for texts in (("One.", "Two.", "Three."), ("汉" * 220 + "。",) * 3):
            before = [dict(speaker="NARRATOR", text=text, instruct="Neutral.",
                           instruct_unchecked=True, **({"spoken": False} if i != 1 else {}))
                      for i, text in enumerate(texts)]
            for cjk_limits in (True, False):
                for coalesce_unlocated in (True, False):
                    with self.subTest(cjk_limits=cjk_limits, coalesce_unlocated=coalesce_unlocated,
                                      text=texts[0][:10]):
                        stored = [dict(row, id=i, uid=f"native-{i}", status="done",
                                       audio_path=f"voicelines/native-{i}.wav")
                                  for i, row in enumerate(group_into_chunks(
                                      before, cjk_limits=cjk_limits,
                                      coalesce_unlocated=coalesce_unlocated))]
                        original = copy.deepcopy(stored)
                        self.assertEqual(stored, get_delivery_retry_chunks(before, before, stored))
                        self.assertEqual(original, stored)
                        edited = copy.deepcopy(stored)
                        edited[0]["text"] = "Editor correction."
                        with self.assertRaisesRegex(ValueError, "Editor text or delivery changed"):
                            get_delivery_retry_chunks(before, before, edited)
        # Distinct instructions can make the old layout match every profile.
        # Current-first selection then gives deterministic regrouping on retry.
        before = [dict(speaker="NARRATOR", text=text, instruct=str(i), instruct_unchecked=True,
                       **({"spoken": False} if i != 1 else {}))
                  for i, text in enumerate(("One.", "Two.", "Three."))]
        stored = [dict(row, id=i, uid=f"ambiguous-{i}", status="done", audio_path=f"audio-{i}.wav")
                  for i, row in enumerate(group_into_chunks(before, coalesce_unlocated=False))]
        after = [dict(row, instruct="Neutral.") for row in before]
        regrouped = get_delivery_retry_chunks(before, after, stored)
        self.assertEqual(["One. Two. Three."], [row["text"] for row in regrouped])
        self.assertEqual(("pending", None), (regrouped[0]["status"], regrouped[0]["audio_path"]))
        self.assertNotIn(regrouped[0]["uid"], {row["uid"] for row in stored})

    def test_legacy_long_paragraph_layout_survives_delivery_retry(self):
        # #2476 F2: a chunks.json written before sentence cuts must still be
        # recognised. The legacy profile reproduces main's exact boundaries;
        # UIDs, audio and pauses survive, and a changed row still refuses.
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        text = (
            "The rain fell hard against the window while the old house settled "
            "and the wind pushed at every shutter. Mara counted the drops on the "
            "glass and waited for the storm to pass before she lit the lamp. "
            "Then she left the room without a word, and the door closed behind "
            "her. Outside the road turned to mud and the last cart of the day "
            "rolled slowly toward the village, its wheels throwing water. "
            "Nobody followed her that night, and the house stayed quiet until "
            "morning. " * 3)
        before = [dict(speaker="NARRATOR", text=text, instruct="Neutral.",
                       instruct_unchecked=True)]
        legacy = group_into_chunks(before, include_source_indices=True,
                                   sentence_cuts=False)
        current = group_into_chunks(before, include_source_indices=True)
        self.assertEqual([495, 499, 397], [len(row["text"]) for row in legacy])
        self.assertNotEqual([row["text"] for row in legacy],
                            [row["text"] for row in current])
        stored = [dict(row, id=i, uid=f"legacy-{i}", status="done",
                       audio_path=f"voicelines/legacy-{i}.wav")
                  for i, row in enumerate(legacy)]
        original = copy.deepcopy(stored)
        with patch_family(get_project_family(), 'group_into_chunks', wraps=group_into_chunks) as grouped:
            retried = get_delivery_retry_chunks(before, before, stored)
        trials_to_legacy = next(
            index for index, profile in enumerate(project.get_chunk_grouping_profiles(before), 1)
            if not profile['sentence_cuts'])
        self.assertEqual(trials_to_legacy, grouped.call_count)
        self.assertEqual([row["text"] for row in stored],
                         [row["text"] for row in retried])
        self.assertEqual([row["uid"] for row in stored],
                         [row["uid"] for row in retried])
        self.assertEqual([row["audio_path"] for row in stored],
                         [row["audio_path"] for row in retried])
        self.assertEqual([row.get("pause_after") for row in stored],
                         [row.get("pause_after") for row in retried])
        self.assertEqual(original, stored)
        edited = copy.deepcopy(stored)
        edited[1]["text"] = "Editor correction."
        with self.assertRaisesRegex(ValueError, "Editor text or delivery changed"):
            get_delivery_retry_chunks(before, before, edited)

    def test_edited_long_layout_is_refused_after_one_grouping(self):
        # #2496: an edited stored chunk cannot match any grouping profile, so
        # delivery retry must not regroup the whole script once per profile.
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        text = (
            "The rain fell hard against the window while the old house settled "
            "and the wind pushed at every shutter. Mara counted the drops on the "
            "glass and waited for the storm to pass before she lit the lamp. "
            "Then she left the room without a word, and the door closed behind "
            "her. Outside the road turned to mud and the last cart of the day "
            "rolled slowly toward the village, its wheels throwing water. "
            "Nobody followed her that night, and the house stayed quiet until "
            "morning. " * 3)
        before = [dict(speaker="NARRATOR", text="Prelude.", instruct="Neutral.",
                       instruct_unchecked=True),
                  dict(speaker="ALICE", text=text, instruct="Neutral.",
                       instruct_unchecked=True)]
        stored = [dict(row, id=i, uid=f"edited-{i}", status="done",
                       audio_path=f"voicelines/edited-{i}.wav")
                  for i, row in enumerate(group_into_chunks(
                      before, include_source_indices=True))]
        self.assertEqual(stored, get_delivery_retry_chunks(before, before, stored))
        edited = copy.deepcopy(stored)
        edited[-1]["text"] = "Editor correction."
        calls = []
        new_grouping = project.group_into_chunks

        def counted(*args, **kwargs):
            calls.append(kwargs)
            return new_grouping(*args, **kwargs)

        with patch_family(get_project_family(), "group_into_chunks", counted):
            with self.assertRaisesRegex(ValueError, "Editor text or delivery changed"):
                get_delivery_retry_chunks(before, before, edited)
        self.assertEqual(1, len(calls))

    def test_pre_2495_sentence_layout_survives_delivery_retry(self):
        # #2495: a chunks.json written after #2465, before terminal clock and
        # company abbreviations were accepted, cut at the last space. That
        # exact layout still needs a matching profile; current builds prefer
        # the abbreviation boundary.
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        text = "word " * 97 + "roads at 5 p.m. The door closed."
        before = [dict(speaker="NARRATOR", text=text, instruct="Neutral.",
                       instruct_unchecked=True)]
        legacy = group_into_chunks(before, include_source_indices=True,
                                   terminal_abbreviations=False)
        current = group_into_chunks(before, include_source_indices=True)
        self.assertEqual([496, 21], [len(row["text"]) for row in legacy])
        self.assertEqual([500, 16], [len(row["text"]) for row in current])
        self.assertNotEqual([row["text"] for row in legacy],
                            [row["text"] for row in current])
        stored = [dict(row, id=i, uid=f"pre-2495-{i}", status="done",
                       audio_path=f"voicelines/pre-2495-{i}.wav")
                  for i, row in enumerate(legacy)]
        original = copy.deepcopy(stored)
        retried = get_delivery_retry_chunks(before, before, stored)
        self.assertEqual([row["text"] for row in stored],
                         [row["text"] for row in retried])
        self.assertEqual([row["uid"] for row in stored],
                         [row["uid"] for row in retried])
        self.assertEqual([row["audio_path"] for row in stored],
                         [row["audio_path"] for row in retried])
        self.assertEqual(original, stored)
        edited = copy.deepcopy(stored)
        edited[0]["text"] = "Editor correction."
        with self.assertRaisesRegex(ValueError, "Editor text or delivery changed"):
            get_delivery_retry_chunks(before, before, edited)

    def test_a_layout_cut_inside_a_quotation_survives_delivery_retry(self):
        # #2491 and #2685: a book saved before them has cuts inside quotations
        # and company names. The retry keeps those cuts, uids and audio.
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        fill = "He walked along the lane until the light went. "
        before = [dict(speaker="NARRATOR", text=text, instruct="Neutral.", instruct_unchecked=True) for text in (
            fill * 10 + '"I will not go back there. Not for them. Not for anyone in that house." He left.',
            fill * 9 + "The sign over the door of the shop said Vale Bros.", "And Sons, in gold letters. " + fill)]
        saved = group_into_chunks(before, include_source_indices=True, keep_together=False)
        self.assertNotEqual(saved, group_into_chunks(before, include_source_indices=True))
        stored = [dict(row, id=i, uid=f"former-{i}", status="done", audio_path=f"voicelines/former-{i}.wav")
                  for i, row in enumerate(saved)]
        self.assertEqual(stored, get_delivery_retry_chunks(before, before, stored))
        edited = copy.deepcopy(stored)
        edited[0]["text"] = "Editor correction."
        with self.assertRaisesRegex(ValueError, "Editor text or delivery changed"):
            get_delivery_retry_chunks(before, before, edited)

    def test_source_mapping_retains_native_speech_splits_and_default_output(self):
        from project import group_into_chunks
        entries = [dict(self.rows[0], instruct="Neutral."),
                   {"speaker": "NARRATOR", "text": "..."},
                   {"speaker": "ELENA", "text": "Go. 😀 Come back.", "instruct": "Firm."}]
        original = copy.deepcopy(entries)
        ordinary = group_into_chunks(entries, max_chars=12)
        indexed = group_into_chunks(entries, max_chars=12, include_source_indices=True)
        self.assertEqual(ordinary, [{key: value for key, value in row.items()
                                    if key != "source_entry_indices"} for row in indexed])
        self.assertEqual([0], indexed[0]["source_entry_indices"])
        self.assertTrue(all(row["source_entry_indices"] == [2]
                            for row in indexed if row["speaker"] == "ELENA"))
        self.assertEqual(original, entries)

    def test_reconciliation_refuses_changed_frozen_or_unaffected_rows_without_chunks(self):
        from delivery_review import get_delivery_retry_chunks
        before = [dict(self.rows[0], instruct="Approved."),
                  dict(self.rows[1], instruct="Neutral.", instruct_unchecked=True)]
        for after in ([dict(before[0], instruct="Unexpected."), before[1]],
                      [before[0], dict(before[1], text="Rewritten.")],
                      [before[0], dict(before[1], speaker="ELENA")],
                      before[:1]):
            with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
                get_delivery_retry_chunks(before, after, None)

    def test_native_shared_params_keep_selected_profile_prompts_and_retry_policy(self):
        config = {"llm_mode": "remote", "llm": {"model_name": "stale", "api_retry_limit": 99},
                  "llm_remote": {"model_name": "m", "api_retry_limit": 2,
                                 "on_api_exhaustion": "fail", "retry_max_delay_seconds": 9,
                                 "structured_output": "auto", "provider_extra_body": {"keep": True}},
                  "generation": {"max_tokens": 24000, "temperature": 0.4,
                                 "three_pass_instruct_temperature": 0.12}}
        original = copy.deepcopy(config)
        with patch_family(THREE_PASS_FAMILY, "resolve_three_pass_prompt", side_effect=[("split", "source"),
                                                                        ("delivery", "rows")]):
            params = tp.get_three_pass_run_params(config, {"context_length": 32768}, "high")
        self.assertEqual(original, config)
        self.assertEqual(24000, params.max_tokens)
        self.assertEqual(24000, params.hard_max_tokens)
        self.assertEqual(32768, params.context_length)
        self.assertEqual(2, params.api_retry_limit)
        self.assertEqual(9, params.retry_max_delay_seconds)
        self.assertEqual("fail", params.on_api_exhaustion)
        self.assertEqual("high", params.reasoning_effort)
        self.assertEqual(0.12, params.instruct_temperature)
        self.assertEqual(("delivery", "rows"), (params.instruct_system_prompt,
                                                 params.instruct_user_prompt_template))
        self.assertEqual({"keep": True}, params.provider_extra_body)

    def test_publication_updates_native_checkpoint_manifest_and_chunks_atomically(self):
        from delivery_review import ensure_delivery_review_snapshot, apply_delivery_retry
        from generation_checkpoint_deltas import load_generation_delta_checkpoint
        from project import ProjectManager, group_into_chunks
        segmented = [{"type": "NARRATOR", "text": row["text"]} for row in self.rows]
        with tempfile.TemporaryDirectory() as tmp, patch_family(
                THREE_PASS_FAMILY, "segment_chunk_adaptively", return_value=segmented):
            root = Path(tmp)
            output = str(root / "annotated_script.json")
            rows = tp.run_three_pass(_client_returning([self.bad] * 20), "m",
                                    " ".join(row["text"] for row in self.rows),
                                    self.params, chunk_size=6000, output_path=output)
            Path(output).write_text(json.dumps(rows))
            chunks = [dict(row, id=i, uid=f"uid-{i}", status="done", audio_path="prior.wav")
                      for i, row in enumerate(group_into_chunks(rows))]
            ProjectManager(tmp).save_chunks(chunks)
            (root / "prior.wav").write_bytes(b"prior rendered artifact")
            snapshot = ensure_delivery_review_snapshot(tmp)
            after = [dict(row, instruct=f"Validated direction {i}.") for i, row in enumerate(rows)]
            for row in after:
                row.pop("instruct_unchecked")
            result = apply_delivery_retry(tmp, snapshot, after)
            self.assertEqual({"count": 0, "entries": []}, result)
            self.assertEqual(after, json.loads(Path(output).read_text()))
            self.assertEqual(after, load_generation_delta_checkpoint(tp.three_pass_checkpoint_path(output))["annotated"])
            self.assertEqual(result, json.loads(Path(tp.three_pass_manifest_path(output)).read_text())["delivery_review"])
            self.assertEqual([None, None], [row["audio_path"] for row in ProjectManager(tmp).load_chunks()])
            self.assertEqual(b"prior rendered artifact", (root / "prior.wav").read_bytes())
            from book_state_transaction import JOURNAL
            from generation_checkpoint_shards import get_generation_checkpoint_artifacts
            self.assertFalse((root / JOURNAL).exists())
            self.assertEqual([tp.three_pass_checkpoint_path(output)],
                             get_generation_checkpoint_artifacts(tp.three_pass_checkpoint_path(output)))

    def test_stale_book_script_or_editor_and_cancel_refuse_without_publication(self):
        from delivery_review import ensure_delivery_review_snapshot, apply_delivery_retry
        from project import ProjectManager, group_into_chunks
        for changed in ("state.json", "annotated_script.json", "chunks.json", "cancel"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = [dict(self.rows[0], instruct="Neutral.", instruct_unchecked=True)]
                (root / "annotated_script.json").write_text(json.dumps(rows))
                ProjectManager(tmp).save_chunks([dict(group_into_chunks(rows)[0],
                    id=0, uid="retained", status="done", audio_path="old.wav")])
                snapshot = ensure_delivery_review_snapshot(tmp)
                after = [dict(self.rows[0], instruct="Quiet.")]
                if changed == "state.json":
                    (root / changed).write_text('{"active_book_id":"another book"}')
                elif changed == "annotated_script.json":
                    (root / changed).write_text(json.dumps([dict(rows[0], text="Editor correction.")]))
                elif changed == "chunks.json":
                    chunks = json.loads((root / changed).read_text())
                    chunks[0]["instruct"] = "Manual direction."
                    (root / changed).write_text(json.dumps(chunks))
                before = {p.name: p.read_bytes() for p in root.glob("*.json")}
                cancel = (lambda: True) if changed == "cancel" else None
                with self.assertRaises((ValueError, RuntimeError)):
                    apply_delivery_retry(tmp, snapshot, after, cancel_check=cancel)
                self.assertEqual(before, {p.name: p.read_bytes() for p in root.glob("*.json")})


class DeliveryRetryDirectionTests(unittest.TestCase):
    """A pass-3 fallback row retried in a Step-3 direction mode (#2294)."""

    ROWS = [{"speaker": "ALICE", "text": "Hello there.", "instruct": "Calm."},
            {"speaker": "BOB", "text": "Come in.",
             "instruct": "Natural, in-character delivery.", "instruct_unchecked": True}]

    def retry(self, mode, gap, rows=None, replies=None):
        rows = self.ROWS if rows is None else rows
        params = LLMGenParams(system_prompt="s", user_prompt_template="{batch}",
                              max_tokens=800, temperature=0.0, structured_output="off",
                              delivery_direction=mode)
        reply = self.reply(mode, gap)
        payloads = replies if replies is not None else [[reply]]
        return tp.retry_delivery_instructions(
            _client_returning(payloads), "m", rows, params)

    @staticmethod
    def reply(mode, gap, n=0, head="Come in."):
        if mode == "off":
            return {"n": n, "head": head, "instruct": "Soft."}
        if mode == "gaps":
            return {"n": n, "head": head, "instruct": "Soft.", "gap": gap}
        return {"n": n, "head": head, "answers": None, "action": "invite",
                "delivery": "soft", "gap": gap}

    def test_every_mode_and_gap_publishes_its_retried_fallback_row(self):
        from delivery_review import get_delivery_retry_chunks
        expected_instruct = {"off": "Soft.", "gaps": "Soft.",
                             "directed": "Invite: soft.", "action_only": "Invite."}
        for mode in ("off", "gaps", "directed", "action_only"):
            for gap in ("normal", "beat", "cut_off", "trailing"):
                with self.subTest(mode=mode, gap=gap):
                    after = self.retry(mode, gap)
                    self.assertEqual(0, tp.get_delivery_review_info(after)["count"])
                    self.assertEqual(expected_instruct[mode], after[1]["instruct"])
                    self.assertNotIn("instruct_unchecked", after[1])
                    self.assertEqual(("BOB", "Come in."),
                                     (after[1]["speaker"], after[1]["text"]))
                    self.assertEqual((tp.GAP_PAUSE_MS.get(gap) if mode != "off" else None),
                                     after[0].get("pause_after"))
                    self.assertIsNone(get_delivery_retry_chunks(self.ROWS, after, None))

    def test_adjacent_first_and_last_fallback_rows_get_only_their_derived_pauses(self):
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "A", "text": "One.", "instruct": "Plain.",
                 "instruct_unchecked": True},
                {"speaker": "A", "text": "Two.", "instruct": "Plain.",
                 "instruct_unchecked": True},
                {"speaker": "B", "text": "Three.", "instruct": "Plain."},
                {"speaker": "B", "text": "Four.", "instruct": "Plain.",
                 "instruct_unchecked": True}]
        original = copy.deepcopy(rows)
        replies = [[self.reply("directed", "normal", n=0, head="One."),
                    self.reply("directed", "beat", n=1, head="Two."),
                    self.reply("directed", "cut_off", n=2, head="Four.")]]
        after = self.retry("directed", "normal", rows=rows, replies=replies)
        self.assertEqual(original, rows)
        self.assertEqual(0, tp.get_delivery_review_info(after)["count"])
        self.assertEqual(900, after[0]["pause_after"])
        self.assertEqual(60, after[2]["pause_after"])
        self.assertNotIn("pause_after", after[1])
        self.assertNotIn("pause_after", after[3])
        self.assertEqual({key: value for key, value in original[2].items() if key != "pause_after"},
                         {key: value for key, value in after[2].items() if key != "pause_after"})
        self.assertIsNone(get_delivery_retry_chunks(rows, after, None))

    def test_a_retry_that_still_exhausts_one_row_publishes_the_others(self):
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "A", "text": "Same.", "instruct": "Plain.",
                 "instruct_unchecked": True},
                {"speaker": "A", "text": "Same.", "instruct": "Plain.",
                 "instruct_unchecked": True}]
        bad = [{"n": 0, "head": "Same.", "instruct": ""}]
        replies = [[self.reply("gaps", "normal", head="Same.")]] + [bad] * 5
        after = self.retry("gaps", "normal", rows=rows, replies=replies)
        self.assertEqual({"count": 1, "entries": [2]}, tp.get_delivery_review_info(after))
        self.assertEqual({"gap": "normal"}, after[0]["direction"])
        self.assertIs(True, after[1].get("instruct_unchecked"))
        self.assertIsNone(get_delivery_retry_chunks(rows, after, None))

    def test_a_derived_pause_keeps_the_neighbours_finished_audio(self):
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        after = self.retry("directed", "beat")
        stored = [dict(row, id=index, uid=f"uid-{index}", status="done",
                       audio_path=f"audio-{index}.wav")
                  for index, row in enumerate(group_into_chunks(self.ROWS))]
        original = copy.deepcopy(stored)
        out = get_delivery_retry_chunks(self.ROWS, after, stored)
        self.assertEqual(900, out[0]["pause_after"])
        self.assertEqual(("uid-0", "done", "audio-0.wav"),
                         (out[0]["uid"], out[0]["status"], out[0]["audio_path"]))
        self.assertEqual(("pending", None), (out[1]["status"], out[1]["audio_path"]))
        self.assertNotEqual("uid-1", out[1]["uid"])
        self.assertEqual(original, stored)

    def test_unaffected_and_frozen_rows_are_still_refused(self):
        from delivery_review import get_delivery_retry_chunks
        before = [dict(self.ROWS[0], pause_after=250),
                  dict(self.ROWS[1], uid="uid-1", source_span=[0, 1], spoken=False)]
        refused = [
            [dict(before[0], pause_after=900), before[1]],
            [{key: value for key, value in before[0].items() if key != "pause_after"}, before[1]],
            [dict(before[0], pause_after=250), dict(before[1], uid="uid-2")],
            [dict(before[0], pause_after=250), dict(before[1], source_span=[0, 2])],
            [dict(before[0], pause_after=250), dict(before[1], spoken=True)],
            [dict(before[0], pause_after=250), dict(before[1], text="Rewritten.")],
            [before[0], dict(before[1], pause_after=900)],
        ]
        refused.append(before + [dict(self.ROWS[1])])
        for after in refused:
            with self.subTest(after=after[1]):
                with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
                    get_delivery_retry_chunks(before, after, None)
        # A pause only the following retried row's gap derives is allowed.
        unpaused = [self.ROWS[0], dict(self.ROWS[1], direction={"gap": "beat"})]
        allowed = [dict(unpaused[0], pause_after=900), unpaused[1]]
        self.assertIsNone(get_delivery_retry_chunks(unpaused, allowed, None))
        # The same value is refused when the following gap does not derive it.
        for after in ([dict(unpaused[0], pause_after=900),
                       dict(unpaused[1], direction={"gap": "normal"})],
                      [dict(unpaused[0], pause_after=60), unpaused[1]],
                      [dict(unpaused[0], pause_after=900),
                       dict(unpaused[1], direction={"gap": "beat"}, text="Rewritten.")]):
            with self.subTest(refused=after[0]):
                with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
                    get_delivery_retry_chunks(unpaused, after, None)

    def test_an_off_retry_accepts_an_unmaterialised_unflagged_gap_pause(self):
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "ALICE", "text": "One.", "instruct": "Plain."},
                {"speaker": "BOB", "text": "Two.", "instruct": "Natural.",
                 "instruct_unchecked": True, "direction": {"gap": "beat"}}]
        after = self.retry("off", "beat", rows=rows)
        # Off mode never runs apply_gap_pauses, so the derived pause is absent
        # even though a following unflagged gap would derive one.
        self.assertNotIn("pause_after", after[0])
        self.assertIsNone(get_delivery_retry_chunks(rows, after, None))
        # The same retry with a pause the gap does not derive is refused.
        wrong = [dict(after[0], pause_after=60), after[1]]
        with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
            get_delivery_retry_chunks(rows, wrong, None)
        # And materialising the pause apply_gap_pauses does derive is allowed.
        materialised = [dict(after[0], pause_after=900), after[1]]
        self.assertIsNone(get_delivery_retry_chunks(rows, materialised, None))

    def test_a_pause_derived_from_an_unflagged_following_gap_is_allowed(self):
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "ALICE", "text": "One.", "instruct": "Plain.",
                 "instruct_unchecked": True},
                {"speaker": "BOB", "text": "Two.", "instruct": "Plain.",
                 "direction": {"gap": "beat"}}]
        after = self.retry("directed", "normal", rows=rows)
        self.assertEqual(900, after[0]["pause_after"])
        self.assertIsNone(get_delivery_retry_chunks(rows, after, None))
        wrong = [dict(after[0], pause_after=60), after[1]]
        with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
            get_delivery_retry_chunks(rows, wrong, None)

    def test_malformed_values_the_gap_rule_reads_are_refused_cleanly(self):
        """A value apply_gap_pauses cannot read is a ValueError, never a crash."""
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "ALICE", "text": "One.", "instruct": "Plain."},
                {"speaker": "BOB", "text": "Two.", "instruct": "Plain.",
                 "instruct_unchecked": True}]
        # The second row's direction is read as its pair's "current" row,
        # whether it is unchanged or newly written by the retry.
        for value in (["beat"], "beat", 5, {"gap": ["beat"]}, {"gap": {"ms": 900}}):
            for before, after in (
                    ([rows[0], dict(rows[1], direction=value)],
                     [rows[0], dict(rows[1], direction=value)]),
                    ([rows[0], rows[1]],
                     [rows[0], dict(rows[1], direction=value)])):
                with self.subTest(direction=value):
                    with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
                        get_delivery_retry_chunks(before, after, None)
        # A pause is read only when the following row's gap derives one.
        for value in ("abc", [1], {"ms": 1}):
            rows_with_pause = [dict(rows[0], pause_after=value),
                               dict(rows[1], direction={"gap": "beat"})]
            with self.subTest(pause=value):
                with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
                    get_delivery_retry_chunks(rows_with_pause, rows_with_pause, None)

    def test_malformed_values_no_rule_reads_are_left_as_on_main(self):
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "ALICE", "text": "One.", "instruct": "Plain."},
                {"speaker": "BOB", "text": "Two.", "instruct": "Plain.",
                 "instruct_unchecked": True}]
        # The first row is never a pair's "current" row and the last row is
        # never its "previous" row, so these values are never read.
        for value in (["beat"], "beat", 5, {"gap": ["beat"]}, {"gap": {"ms": 900}}):
            unchanged = [dict(rows[0], direction=value), rows[1]]
            with self.subTest(direction=value):
                self.assertIsNone(get_delivery_retry_chunks(unchanged, unchanged, None))
        for value in ("abc", [1], {"ms": 1}):
            unchanged = [rows[0], dict(rows[1], pause_after=value)]
            with self.subTest(pause=value):
                self.assertIsNone(get_delivery_retry_chunks(unchanged, unchanged, None))
        # A changed or newly written value is still refused by the comparison,
        # even in a position the gap rule never reads.
        with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
            get_delivery_retry_chunks(rows, [dict(rows[0], pause_after="abc"), rows[1]], None)
        with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
            get_delivery_retry_chunks(rows, [dict(rows[0], direction=["beat"]), rows[1]], None)

    def test_row_comparison_is_type_exact_not_dict_equality(self):
        from delivery_review import get_delivery_retry_chunks
        rows = [{"speaker": "ALICE", "text": "One.", "instruct": "Plain."},
                {"speaker": "BOB", "text": "Two.", "instruct": "Plain."}]
        for before, after in (
                # True == 1 under dict equality; a pause must not change type.
                ([dict(rows[0], pause_after=1), rows[1]],
                 [dict(rows[0], pause_after=True), rows[1]]),
                # A missing key is not the same as an explicit None.
                ([rows[0], rows[1]],
                 [dict(rows[0], pause_after=None), rows[1]]),
                # An int marker is not the True marker that makes a row retryable.
                ([dict(rows[0], instruct_unchecked=1), rows[1]],
                 [dict(rows[0], instruct_unchecked=True), rows[1]])):
            with self.subTest(before=before[0], after=after[0]):
                with self.assertRaisesRegex(ValueError, "frozen or unaffected"):
                    get_delivery_retry_chunks(before, after, None)

    def test_row_comparison_is_canonical_json_not_insertion_order(self):
        from delivery_review import get_delivery_retry_chunks
        before = [{"speaker": "ALICE", "text": "One.", "instruct": "Plain."},
                  {"speaker": "BOB", "text": "Two.", "instruct": "Plain.",
                   "instruct_unchecked": True}]
        after = [{"instruct": "Plain.", "text": "One.", "speaker": "ALICE"},
                 {"instruct": "Plain.", "instruct_unchecked": True,
                  "text": "Two.", "speaker": "BOB"}]
        self.assertIsNone(get_delivery_retry_chunks(before, after, None))

    def test_an_editor_chunk_pause_is_never_lost_or_changed(self):
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        rows = [{"speaker": "ALICE", "text": "Hello.", "instruct": "Calm.",
                 "pause_after": 500},
                {"speaker": "BOB", "text": "Come in.", "instruct": "Natural.",
                 "instruct_unchecked": True}]
        after = self.retry("directed", "beat", rows=rows)
        self.assertEqual(500, after[0]["pause_after"])
        stored = [dict(group, id=index, uid=f"uid-{index}", status="done",
                       audio_path=f"audio-{index}.wav")
                  for index, group in enumerate(group_into_chunks(rows))]
        out = get_delivery_retry_chunks(rows, after, stored)
        self.assertEqual(500, out[0]["pause_after"])
        self.assertEqual(("uid-0", "done", "audio-0.wav"),
                         (out[0]["uid"], out[0]["status"], out[0]["audio_path"]))
        # A chunk-only pause edit is not silently overwritten: the snapshot no
        # longer matches the script, so the retry refuses rather than drop it.
        unpaused = [copy.deepcopy(rows[0]), copy.deepcopy(rows[1])]
        unpaused[0].pop("pause_after", None)
        after_unpaused = self.retry("directed", "beat", rows=unpaused)
        edited = copy.deepcopy(stored)
        edited[0]["pause_after"] = 500
        with self.assertRaisesRegex(ValueError, "Editor text or delivery changed"):
            get_delivery_retry_chunks(unpaused, after_unpaused, edited)

    def test_a_pause_that_breaks_a_combined_take_never_reuses_it(self):
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        rows = [{"speaker": "NARRATOR", "text": "One.", "instruct": "Plain."},
                {"speaker": "NARRATOR", "text": "Two.", "instruct": "Plain.",
                 "instruct_unchecked": True}]
        stored = [dict(group, id=0, uid="combined", status="done",
                       audio_path="combined.wav")
                  for group in group_into_chunks(rows)]
        self.assertEqual(1, len(stored))
        after = self.retry("directed", "beat", rows=rows)
        self.assertEqual(900, after[0]["pause_after"])
        out = get_delivery_retry_chunks(rows, after, stored)
        self.assertEqual(["One.", "Two."], [row["text"] for row in out])
        self.assertEqual([("pending", None), ("pending", None)],
                         [(row["status"], row["audio_path"]) for row in out])
        self.assertNotIn("combined", {row["uid"] for row in out})


class DeliveryReviewApiTests(unittest.TestCase):
    def test_actual_get_and_owned_post_retry_clear_only_delivery_marker(self):
        import core
        from routers import script
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from project import ProjectManager, group_into_chunks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"speaker": "NARRATOR", "text": "The room was cold.",
                     "instruct": "Neutral, even narration.", "instruct_unchecked": True}]
            (root / "annotated_script.json").write_text(json.dumps(rows))
            (root / "config.json").write_text(json.dumps({"llm": {"model_name": "m"},
                                                        "generation": {"max_tokens": 500}}))
            ProjectManager(tmp).save_chunks([dict(group_into_chunks(rows)[0], id=0,
                uid="original", status="done", audio_path="old.wav")])
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False
            client = _client_returning([[{"n": 0, "head": rows[0]["text"], "instruct": "Quiet, measured."}]])
            with patch.object(core, "process_state", state), patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state), \
                    patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}), \
                    patch.object(core, "acquire_gpu_lock", return_value=None), \
                    patch.object(core, "llm_is_on_this_gpu", return_value=True), \
                    patch.object(core, "RUN_HISTORY_DIR", str(root / "runs")), \
                    patch.object(core, "DATA_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings", return_value=(None, {"context_length": 32768}, "CPU fixture")), \
                    patch("llm_provider.make_run_client", return_value=client), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=AssertionError("pass1 called")), \
                    patch_family(THREE_PASS_FAMILY, "attribute_batch", side_effect=AssertionError("pass2 called")):
                app = FastAPI()
                app.add_middleware(core.TaskClaimMiddleware)
                app.include_router(script.router)
                with TestClient(app) as http:
                    review = http.get("/api/annotated_script/delivery_review")
                    self.assertEqual(200, review.status_code)
                    info = review.json()
                    self.assertEqual([1], info["entries"])
                    self.assertEqual(rows[0]["text"], info["rows"][0]["text"])
                    response = http.post("/api/annotated_script/delivery_review/retry",
                                         json={"snapshot": info["snapshot"]})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertFalse(state["script"]["running"])
                    self.assertEqual({}, core._task_claims)
                    saved = json.loads((root / "annotated_script.json").read_text())
                    self.assertEqual("Quiet, measured.", saved[0]["instruct"])
                    self.assertNotIn("instruct_unchecked", saved[0])
                    receipt = json.loads(Path(tp.three_pass_manifest_path(str(root / "annotated_script.json"))).read_text())
                    self.assertEqual("delivery_retry_only", receipt["status"])
                    record = receipt["delivery_retries"][-1]
                    self.assertEqual([1], record["entries"])
                    self.assertEqual(info["snapshot"], record["source_snapshot"])
                    self.assertEqual("m", record["model_binding"]["primary_model"])
                    self.assertEqual(500, record["configured_params"]["max_tokens"])
                    self.assertEqual(64, len(record["prompt_sha256"]))
                    self.assertEqual(rows[0]["text"], saved[0]["text"])
                    self.assertIsNone(ProjectManager(tmp).load_chunks()[0]["audio_path"])
                    stale = http.post("/api/annotated_script/delivery_review/retry",
                                      json={"snapshot": info["snapshot"]})
                    self.assertEqual(409, stale.status_code)
                    self.assertEqual(409, http.post("/api/annotated_script/delivery_review/cancel",
                         json={"claim_id": response.json()["claim_id"]}).status_code)

    def test_directed_retry_route_publishes_and_keeps_the_neighbour_audio(self):
        import core
        from routers import script
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from project import ProjectManager, group_into_chunks
        rows = [{"speaker": "ALICE", "text": "Hello there.", "instruct": "Calm."},
                {"speaker": "BOB", "text": "Come in.",
                 "instruct": "Natural, in-character delivery.", "instruct_unchecked": True}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotated_script.json").write_text(json.dumps(rows))
            (root / "config.json").write_text(json.dumps({
                "llm": {"model_name": "m"}, "generation": {
                    "max_tokens": 500, "three_pass_delivery_direction": "directed"}}))
            stored = [dict(row, id=index, uid=f"uid-{index}", status="done",
                           audio_path="prior.wav")
                      for index, row in enumerate(group_into_chunks(rows))]
            ProjectManager(tmp).save_chunks(stored)
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False
            client = _client_returning([[
                {"n": 0, "head": rows[1]["text"], "answers": None, "action": "invite",
                 "delivery": "soft", "gap": "beat"}]])
            with patch.object(core, "process_state", state), patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state), \
                    patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}), \
                    patch.object(core, "acquire_gpu_lock", return_value=None), \
                    patch.object(core, "llm_is_on_this_gpu", return_value=True), \
                    patch.object(core, "RUN_HISTORY_DIR", str(root / "runs")), \
                    patch.object(core, "DATA_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings", return_value=(None, {"context_length": 32768}, "CPU fixture")), \
                    patch("llm_provider.make_run_client", return_value=client), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=AssertionError("pass1 called")), \
                    patch_family(THREE_PASS_FAMILY, "attribute_batch", side_effect=AssertionError("pass2 called")):
                app = FastAPI()
                app.add_middleware(core.TaskClaimMiddleware)
                app.include_router(script.router)
                with TestClient(app) as http:
                    review = http.get("/api/annotated_script/delivery_review")
                    self.assertEqual(200, review.status_code)
                    info = review.json()
                    self.assertEqual([2], info["entries"])
                    self.assertTrue(info["retry_available"])
                    response = http.post("/api/annotated_script/delivery_review/retry",
                                         json={"snapshot": info["snapshot"]})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertFalse(state["script"]["running"])
                    self.assertNotIn("Error:", "\n".join(state["script"]["logs"]))
                    saved = json.loads((root / "annotated_script.json").read_text())
                    self.assertEqual(900, saved[0]["pause_after"])
                    self.assertEqual({"answers": None, "action": "invite", "delivery": "soft",
                                      "gap": "beat"}, saved[1]["direction"])
                    self.assertEqual("Invite: soft.", saved[1]["instruct"])
                    self.assertNotIn("instruct_unchecked", saved[1])
                    chunks = ProjectManager(tmp).load_chunks()
                    self.assertEqual(("uid-0", "done", "prior.wav", 900),
                                     (chunks[0]["uid"], chunks[0]["status"],
                                      chunks[0]["audio_path"], chunks[0]["pause_after"]))
                    self.assertEqual(("pending", None),
                                     (chunks[1]["status"], chunks[1]["audio_path"]))
                    receipt = json.loads(Path(tp.three_pass_manifest_path(
                        str(root / "annotated_script.json"))).read_text())
                    self.assertEqual({"count": 0, "entries": []},
                                     receipt["delivery_retries"][-1]["remaining"])

    def test_cancelled_blocked_provider_retains_real_claim_until_worker_exits(self):
        import asyncio
        import threading
        import core
        from routers import script
        from fastapi import BackgroundTasks, HTTPException
        from types import SimpleNamespace
        entered, release = threading.Event(), threading.Event()
        rows = [{"speaker": "NARRATOR", "text": "The room was cold.",
                 "instruct": "Neutral.", "instruct_unchecked": True}]
        native_client = _client_returning([[{"n": 0, "head": rows[0]["text"], "instruct": "Quiet."}]])
        native_create = native_client.chat.completions.create

        def create(**kwargs):
            entered.set()
            if not release.wait(5):
                raise AssertionError("Controlled provider must be released")
            return native_create(**kwargs)

        native_client.chat.completions.create = create
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            script_path.write_text(json.dumps(rows))
            original = script_path.read_bytes()
            (root / "config.json").write_text(json.dumps({"llm": {"model_name": "m"},
                                                        "generation": {"max_tokens": 500}}))
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False
            with patch.object(core, "process_state", state), patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state), \
                    patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}), \
                    patch.object(core, "acquire_gpu_lock", return_value=None), \
                    patch.object(core, "llm_is_on_this_gpu", return_value=True), \
                    patch.object(core, "RUN_HISTORY_DIR", str(root / "runs")), \
                    patch.object(core, "DATA_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings", return_value=(None, {"context_length": 32768}, "CPU fixture")), \
                    patch("llm_provider.make_run_client", return_value=native_client):
                review = script.ensure_delivery_review_response()
                tasks = BackgroundTasks()
                started = script.start_delivery_retry(tasks, script.DeliveryRetryRequest(snapshot=review["snapshot"]))
                failures = []

                def worker():
                    try:
                        asyncio.run(tasks())
                    except BaseException as exc:
                        failures.append(exc)

                thread = threading.Thread(target=worker, daemon=True)
                thread.start()
                try:
                    self.assertTrue(entered.wait(2), "native provider call must start")
                    claim = started["claim_id"]
                    self.assertTrue(asyncio.run(script.get_delivery_retry_status(claim))["running"])
                    self.assertFalse(asyncio.run(script.get_delivery_retry_status("wrong-claim"))["running"])
                    with self.assertRaises(HTTPException):
                        asyncio.run(script.cancel_delivery_review(script.DeliveryRetryCancelRequest(claim_id="wrong-claim")))
                    self.assertFalse(state["script"].get("cancel"))
                    asyncio.run(script.cancel_delivery_review(script.DeliveryRetryCancelRequest(claim_id=claim)))
                    self.assertTrue(state["script"]["running"])
                    self.assertEqual(claim, core._task_claims["script"]["id"])
                    with self.assertRaises(HTTPException):
                        core.check_global_gpu_lock("audio")
                    self.assertEqual(original, script_path.read_bytes())
                finally:
                    release.set()
                    thread.join(3)
                self.assertFalse(thread.is_alive(), "worker must exit after controlled provider release")
                self.assertEqual([], failures)
                self.assertFalse(state["script"]["running"])
                self.assertEqual({}, core._task_claims)
                self.assertEqual(original, script_path.read_bytes())
                self.assertFalse(asyncio.run(script.get_delivery_retry_status(started["claim_id"]))["running"])

    def test_failed_publication_rolls_back_script_chunks_manifest_and_checkpoint(self):
        import book_state_transaction as transaction
        from delivery_review import ensure_delivery_review_snapshot, apply_delivery_retry
        from project import ProjectManager, group_into_chunks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"speaker": "NARRATOR", "text": "The room was cold.",
                     "instruct": "Neutral.", "instruct_unchecked": True}]
            output = root / "annotated_script.json"
            output.write_text(json.dumps(rows))
            manifest = Path(tp.three_pass_manifest_path(str(output)))
            manifest.write_text(json.dumps({"status": "complete", "delivery_review": {"count": 1, "entries": [1]}}))
            checkpoint = Path(tp.three_pass_checkpoint_path(str(output)))
            checkpoint.write_text(json.dumps({"annotated": rows, "stage": "done"}))
            ProjectManager(tmp).save_chunks([dict(group_into_chunks(rows)[0], id=0,
                uid="prior", status="done", audio_path="prior.wav")])
            snapshot = ensure_delivery_review_snapshot(tmp)
            before = {path.name: path.read_bytes() for path in root.glob('*.json')}
            failures = []

            def fail_one_publish(target):
                if Path(target) == manifest and not failures:
                    failures.append('injected manifest publish failure')
                    raise OSError(failures[-1])

            with intercept_book_publications(transaction, before=fail_one_publish):
                with self.assertRaisesRegex(OSError, 'manifest publish failure'):
                    apply_delivery_retry(tmp, snapshot, [dict(rows[0], instruct='Quiet.')])
            self.assertEqual(['injected manifest publish failure'], failures)
            self.assertEqual(before, {path.name: path.read_bytes() for path in root.glob('*.json')})
            self.assertFalse((root / transaction.JOURNAL).exists())
            self.assertEqual([], list(root.glob('.book-switch-*')))

    def test_journal_only_change_rejects_stale_retry_and_fresh_retry_keeps_latest_audio(self):
        from chunk_status_journal import ChunkStatusJournal, get_chunk_status_journal_path
        from delivery_review import ensure_delivery_review_snapshot, apply_delivery_retry
        from project import ProjectManager, group_into_chunks
        from utils import file_lock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"speaker": "NARRATOR", "text": "The room was cold.",
                     "instruct": "Neutral.", "instruct_unchecked": True},
                    {"speaker": "ELENA", "text": "Wait for me.", "instruct": "Firm."}]
            (root / "annotated_script.json").write_text(json.dumps(rows))
            chunks_path = root / "chunks.json"
            ProjectManager(tmp).save_chunks([dict(row, id=i, uid=f"uid-{i}",
                status="done", audio_path=f"original-{i}.wav")
                for i, row in enumerate(group_into_chunks(rows))])
            original_chunk_bytes = chunks_path.read_bytes()
            journal = ChunkStatusJournal(str(chunks_path), {"active_book_id": None, "book_generation": None})
            with file_lock(str(chunks_path)):
                journal.apply_update("uid-1", {"audio_path": "latest.wav"})
            stale = ensure_delivery_review_snapshot(tmp)
            with file_lock(str(chunks_path)):
                journal.apply_update("uid-1", {"audio_path": "newer.wav"})
            self.assertEqual(original_chunk_bytes, chunks_path.read_bytes())
            after = [dict(rows[0], instruct="Quiet."), rows[1]]
            after[0].pop("instruct_unchecked")
            with self.assertRaisesRegex(ValueError, "changed during delivery retry"):
                apply_delivery_retry(tmp, stale, after)
            fresh = ensure_delivery_review_snapshot(tmp)
            apply_delivery_retry(tmp, fresh, after)
            chunks = ProjectManager(tmp).load_chunks()
            self.assertEqual("uid-1", chunks[1]["uid"])
            self.assertEqual("newer.wav", chunks[1]["audio_path"])
            self.assertEqual("done", chunks[1]["status"])
            self.assertIsNone(chunks[0]["audio_path"])
            self.assertFalse(Path(get_chunk_status_journal_path(str(chunks_path))).exists())
