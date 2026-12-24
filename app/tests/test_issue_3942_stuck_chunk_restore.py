"""#3942: Interrupted re-render restores proven intact audio to 'done', else 'pending'."""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import app as app_module
from publication_chunks import get_interrupted_chunk_status
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests import test_take_publication as publication_cases

_HELPER = publication_cases.TakePublicationTests()


def _publish_proven_row(root, manager, index=0):
    engine = _HELPER.engine("custom")
    Path(manager.config_path).write_text(
        json.dumps({"tts": {**engine.get_model_settings(),
                            "synthesis_recovery": engine._synthesis_recovery}}),
        encoding="utf-8",
    )
    manager.invalidate_config_cache()
    voices = {"NARRATOR": {"type": "custom", "voice": "Ryan", "seed": 42}}
    Path(manager.voice_config_path).write_text(json.dumps(voices), encoding="utf-8")
    chunk = manager.load_chunks()[index]
    parent, admitted = _HELPER.admission(manager, engine, chunk, voices)
    pcm, _, synthesis, observed = _HELPER.render(
        root, engine, parent, chunk, category="custom",
    )
    manager._publish_generated_chunk_audio(
        {**chunk, "_synthesis_receipt": synthesis, "_speech_input": observed},
        str(pcm),
        "NARRATOR",
        recovery_parent=parent,
        publication_admission=admitted,
    )
    return manager.load_chunks()[index], engine


class InterruptedRerenderRestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._seed_stack = _HELPER.fixture(False)
        cls._seed_root, cls._seed_manager, _, _ = cls._seed_stack.__enter__()
        with _HELPER.owner():
            published, _ = _publish_proven_row(cls._seed_root, cls._seed_manager)
            cls._seed_published = copy.deepcopy(published)
            cls._seed_audio = (cls._seed_root / published["audio_path"]).read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls._seed_stack.__exit__(None, None, None)
    def test_interrupted_rerender_with_proven_intact_audio_restores_done(self):
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            published, _ = _publish_proven_row(root, manager)
            original_bytes = (root / published["audio_path"]).read_bytes()
            rows = manager.load_chunks()
            rows[0]["status"] = "generating"
            manager.save_chunks(rows)

            with patch.object(app_module, "project_manager", manager):
                count = app_module.reset_stuck_chunks()

            self.assertEqual(1, count)
            after = manager.load_chunks()[0]
            self.assertEqual("done", after["status"])
            self.assertEqual(published["audio_path"], after["audio_path"])
            self.assertEqual(published["audio_revision"], after["audio_revision"])
            self.assertEqual(original_bytes, (root / after["audio_path"]).read_bytes())

            # Second restart is idempotent and writes nothing.
            with patch.object(app_module, "project_manager", manager), \
                 patch.object(manager, "save_chunks") as save_mock:
                self.assertEqual(0, app_module.reset_stuck_chunks())
                save_mock.assert_not_called()

    def test_unproven_or_damaged_or_mismatched_generating_chunks_stay_pending(self):
        def mutate_model(root, manager, rows):
            cfg = json.loads(Path(manager.config_path).read_text(encoding="utf-8"))
            cfg["tts"]["language"] = "Japanese"
            Path(manager.config_path).write_text(json.dumps(cfg), encoding="utf-8")
            manager.invalidate_config_cache()

        def mutate_truncated(root, manager, rows):
            wav = root / rows[0]["audio_path"]
            raw = wav.read_bytes()
            wav.write_bytes(raw[:len(raw) // 2])

        def mutate_corrupt_header_same_size(root, manager, rows):
            wav = root / rows[0]["audio_path"]
            raw = wav.read_bytes()
            wav.write_bytes(b"XXXX" + raw[4:])

        def mutate_different_voice(root, manager, rows):
            Path(manager.voice_config_path).write_text(
                json.dumps({"NARRATOR": {"type": "custom", "voice": "Eric", "seed": 42}}),
                encoding="utf-8",
            )

        def mutate_different_book(root, manager, rows):
            (root / "state.json").write_text(
                json.dumps({"active_book_id": "other-book", "book_generation": "two"}),
                encoding="utf-8",
            )

        cases = (
            ("no_audio_path", lambda r, m, rows: rows[0].update(audio_path=None, take_publication=None)),
            ("no_take_publication", lambda r, m, rows: rows[0].pop("take_publication", None)),
            ("missing_file", lambda r, m, rows: (r / rows[0]["audio_path"]).unlink()),
            ("empty_file", lambda r, m, rows: (r / rows[0]["audio_path"]).write_bytes(b"")),
            ("truncated_file", mutate_truncated),
            ("corrupt_same_size", mutate_corrupt_header_same_size),
            ("changed_text", lambda r, m, rows: rows[0].update(text="A different line altogether.")),
            ("changed_instruct", lambda r, m, rows: rows[0].update(instruct="whispering softly")),
            ("changed_voice", mutate_different_voice),
            ("changed_model_setting", mutate_model),
            ("prior_error", lambda r, m, rows: rows[0].update(error="Previous render failed")),
            ("speech_verification_failure", lambda r, m, rows: rows[0].update(
                speech_verification_failure={"status": "corroborated_content_difference"})),
            ("speech_verification_difference", lambda r, m, rows: rows[0].update(
                speech_verification={"status": "corroborated_content_difference"})),
            ("different_book_token", mutate_different_book),
            ("escaping_audio_path", lambda r, m, rows: rows[0].update(audio_path="../outside.wav")),
        )
        for label, mutate in cases:
            with self.subTest(case=label), \
                 _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
                _publish_proven_row(root, manager)
                rows = manager.load_chunks()
                rows[0]["status"] = "generating"
                mutate(root, manager, rows)
                manager.save_chunks(rows)
                with patch.object(app_module, "project_manager", manager):
                    count = app_module.reset_stuck_chunks()
                self.assertEqual(1, count)
                self.assertEqual("pending", manager.load_chunks()[0]["status"])

    def test_crash_points_during_rerender_write_sequence(self):
        """Stop at each write step of re-rendering a finished line."""
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            published, _ = _publish_proven_row(root, manager)
            audio_file = root / published["audio_path"]
            original_bytes = audio_file.read_bytes()

            # Crash point 1: immediately after status='generating' persisted to journal.
            manager._update_chunk_fields_by_uid(
                published["uid"], expected_chunk=published, status="generating", error=None,
            )
            with patch.object(app_module, "project_manager", manager):
                self.assertEqual(1, app_module.reset_stuck_chunks())
            self.assertEqual("done", manager.load_chunks()[0]["status"])
            self.assertEqual(original_bytes, audio_file.read_bytes())

            # Crash point 2: half-written temp WAV beside intact old recording.
            manager._update_chunk_fields_by_uid(
                published["uid"], expected_chunk=manager.load_chunks()[0], status="generating",
            )
            partial_temp = root / "chunk_0_interrupted.wav"
            partial_temp.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
            with patch.object(app_module, "project_manager", manager):
                self.assertEqual(1, app_module.reset_stuck_chunks())
            self.assertEqual("done", manager.load_chunks()[0]["status"])
            self.assertEqual(original_bytes, audio_file.read_bytes())

            # Crash point 3: half-written staged render file in voicelines/.
            manager._update_chunk_fields_by_uid(
                published["uid"], expected_chunk=manager.load_chunks()[0], status="generating",
            )
            staged = root / "voicelines" / ".render-deadbeef.wav"
            staged.write_bytes(b"RIFF\x00\x00")
            with patch.object(app_module, "project_manager", manager):
                self.assertEqual(1, app_module.reset_stuck_chunks())
            self.assertEqual("done", manager.load_chunks()[0]["status"])
            self.assertEqual(original_bytes, audio_file.read_bytes())

            # Crash point 4: old audio file itself was truncated on disk -> must become pending.
            manager._update_chunk_fields_by_uid(
                published["uid"], expected_chunk=manager.load_chunks()[0], status="generating",
            )
            audio_file.write_bytes(original_bytes[:16])
            with patch.object(app_module, "project_manager", manager):
                self.assertEqual(1, app_module.reset_stuck_chunks())
            self.assertEqual("pending", manager.load_chunks()[0]["status"])

    def test_corrupt_voice_config_fails_closed_to_pending_without_crashing(self):
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            _publish_proven_row(root, manager)
            rows = manager.load_chunks()
            rows[0]["status"] = "generating"
            manager.save_chunks(rows)
            Path(manager.voice_config_path).write_text("{corrupt", encoding="utf-8")
            with patch.object(app_module, "project_manager", manager):
                count = app_module.reset_stuck_chunks()
            self.assertEqual(1, count)
            self.assertEqual("pending", manager.load_chunks()[0]["status"])

    def test_valid_audio_must_still_pass_decoder_even_when_receipt_is_present(self):
        """validate_generated_audio runs even if proof checks passed."""
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            _publish_proven_row(root, manager)
            rows = manager.load_chunks()
            rows[0]["status"] = "generating"
            manager.save_chunks(rows)
            with patch("publication_chunks.validate_generated_audio",
                       side_effect=ValueError("truncated frame")):
                self.assertEqual("pending", get_interrupted_chunk_status(manager, rows, 0))

    @given(
        kinds=st.lists(
            st.sampled_from((
                "proven_generating",
                "unproven_generating",
                "missing_audio_generating",
                "truncated_audio_generating",
                "wrong_text_generating",
                "error_generating",
                "already_done",
                "already_pending",
                "already_error",
            )),
            min_size=1,
            max_size=4,
        ),
        restarts=st.integers(min_value=1, max_value=3),
    )
    @example(kinds=["proven_generating"], restarts=2)
    @example(kinds=["unproven_generating", "proven_generating", "truncated_audio_generating"], restarts=2)
    @example(kinds=["error_generating", "wrong_text_generating"], restarts=1)
    def test_property_mixed_chunk_states_across_restarts(self, kinds, restarts):
        root = self._seed_root
        manager = self._seed_manager
        published = self._seed_published
        base_audio = self._seed_audio
        rows = []
        expected_statuses = []
        for idx, kind in enumerate(kinds):
            row = copy.deepcopy(published)
            row["id"] = idx
            row["uid"] = published["uid"] if idx == 0 else f"uid-{idx}"
            if idx > 0 and row.get("take_publication"):
                row["take_publication"] = copy.deepcopy(row["take_publication"])
                row["take_publication"]["uid"] = row["uid"]
            rel = published["audio_path"] if idx == 0 else f"voicelines/row_{idx}.wav"
            (root / rel).write_bytes(base_audio)
            row["audio_path"] = rel
            if kind == "proven_generating":
                if idx == 0:
                    row["status"] = "generating"
                    expected_statuses.append("done")
                else:
                    row["status"] = "generating"
                    row["take_publication"] = None
                    expected_statuses.append("pending")
            elif kind == "unproven_generating":
                row["status"] = "generating"
                row["take_publication"] = None
                expected_statuses.append("pending")
            elif kind == "missing_audio_generating":
                row["status"] = "generating"
                (root / rel).unlink()
                expected_statuses.append("pending")
            elif kind == "truncated_audio_generating":
                row["status"] = "generating"
                (root / rel).write_bytes(base_audio[:12])
                expected_statuses.append("pending")
            elif kind == "wrong_text_generating":
                row["status"] = "generating"
                row["text"] = "Edited text after render."
                expected_statuses.append("pending")
            elif kind == "error_generating":
                row["status"] = "generating"
                row["error"] = "Prior error"
                expected_statuses.append("pending")
            elif kind == "already_done":
                row["status"] = "done"
                expected_statuses.append("done")
            elif kind == "already_pending":
                row["status"] = "pending"
                expected_statuses.append("pending")
            else:
                row["status"] = "error"
                row["error"] = "Failed"
                expected_statuses.append("error")
            rows.append(row)
        manager.save_chunks(rows)

        for attempt in range(restarts):
            with patch.object(app_module, "project_manager", manager):
                count = app_module.reset_stuck_chunks()
            if attempt > 0:
                self.assertEqual(0, count)
            loaded = manager.load_chunks()
            self.assertEqual(expected_statuses, [r["status"] for r in loaded])


if __name__ == "__main__":
    unittest.main()
