"""A restarted page batch may reuse only the exact finished dataset (#3987)."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

from hypothesis import example, given, strategies as st

import alexandria_zip_publication as publication
from routers import preparer
from tests import hypothesis_profile  # noqa: F401
from tests import test_preparer_batch_settings as batches


class BatchCompletionTests(batches.RouteCase):
    def setUp(self):
        super().setUp()
        self.outputs = self.root / "outputs"
        self.state = self.state["batch_preparer"]
        self.volumes = 1
        self.stop_at = None
        self.after_publish = lambda audio: None

    def run_book(self, command, _folder, _state, *, env=None, **options):
        """Use the real ZIP publisher. Stand in only for audio processing."""
        audio = Path(command[command.index("--audio") + 1])
        if audio.name == self.stop_at:
            _state["cancel"] = True
            return -15, []
        output = Path(command[command.index("--output") + 1])
        names = [output.name] if self.volumes == 1 else [
            f"{output.stem}_vol{i+1:02d}.zip" for i in range(self.volumes)]
        with publication.apply_zip_volume_set(output, names) as stage:
            for name in names:
                with ZipFile(stage / name, "w") as archive:
                    archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\n')
                    archive.writestr("train/clip.wav", audio.read_bytes())
        self.after_publish(audio)
        return super().run_book(command, _folder, _state, env=env, **options)

    def start(self, books=("one",), *, payload=b"first", upload=True, channel=None, **settings):
        self.runs.clear()
        tasks = [{"audio_filename": f"{book}.wav", "output_filename": f"voice_dataset_{book}.zip",
                  "audio_channel": channel} for book in books]
        request = {**batches.SETTINGS, **settings, "tasks": tasks}
        if upload:
            answer = self.client.post("/api/preparer/batch/upload_start",
                                      data={"config_json": json.dumps(request)},
                                      files=[("audio_files", (task["audio_filename"], payload, "audio/wav"))
                                             for task in tasks])
        else:
            answer = self.client.post("/api/preparer/batch/start", json=request)
        self.assertEqual(200, answer.status_code, answer.text)
        self.assertEqual(["cancelled" if task["audio_filename"] == self.stop_at
                          else "failed" if self.exit_codes.get(task["audio_filename"]) else "done" for task in tasks],
                         [task["status"] for task in self.state["tasks"]], self.state["logs"])
        return [cmd[3] for cmd, _, _ in self.runs]

    def test_stop_after_one_then_reupload_and_restart_from_stored_audio(self):
        self.stop_at = "two.wav"
        books = ("one", "two")
        self.assertEqual(["voice_dataset_one.zip"], self.start(books))
        first = self.outputs / "voice_dataset_one.zip"
        original = first.read_bytes()
        self.stop_at = None
        self.assertEqual(["voice_dataset_two.zip"], self.start(books))
        self.assertIn("Skipping", "\n".join(self.state["logs"]))
        self.assertEqual([], self.start(books, upload=False, resume=True, hf_token="new credential"))
        self.assertEqual(original, first.read_bytes())
        self.assertEqual([first.name, "voice_dataset_two.zip"], sorted(p.name for p in self.outputs.glob("*.zip")))
        receipt = (self.outputs / (first.name + ".batch.json")).read_text()
        for private in ("token", "model.gguf", str(self.root), "first"):
            self.assertNotIn(private, receipt + "\n".join(self.state["logs"]))

    def test_each_processing_setting_and_effective_channel_matter(self):
        self.stack.enter_context(patch.object(preparer, "ensure_preparer_speaker_packages"))
        self.stack.enter_context(patch.object(os, "fsync"))
        self.assertEqual(["voice_dataset_one.zip"], self.start())
        for name, value in batches.CHANGED.items():
            if name in ("force", "resume", "hf_token"):
                continue
            with self.subTest(setting=name):
                self.assertEqual(1, len(self.start(**{name: value})))
                self.assertEqual([], self.start(**{name: value}))
        self.assertEqual([], self.start(channel="left", audio_channel="right"))
        self.assertEqual(1, len(self.start(channel="right")))
        self.assertEqual(1, len(self.start(force=True)))
        self.assertIn("--force", self.runs[0][0])

    @example(original=b"first", retry=b"first")
    @example(original=b"first", retry=b"other")
    @given(original=st.binary(min_size=1, max_size=50), retry=st.binary(min_size=1, max_size=50))
    def test_reupload_reuses_only_equal_bytes(self, original, retry):
        with tempfile.TemporaryDirectory() as outputs, patch.object(preparer, "PREPARER_OUTPUT_DIR", outputs), \
                patch.object(os, "fsync"):
            self.assertEqual(["voice_dataset_one.zip"], self.start(payload=original))
            expected = [] if original == retry else ["voice_dataset_one_1.zip"]
            self.assertEqual(expected, self.start(payload=retry))
            self.assertEqual([], self.start(payload=retry))

    def test_invalid_evidence_preserves_the_original_and_makes_a_new_dataset(self):
        for case in ("missing", "short", "corrupt", "replaced", "no record", "invalid", "duplicate", "no manifest"):
            with self.subTest(case=case):
                name = case.replace(" ", "_")
                first = self.outputs / f"voice_dataset_{name}.zip"
                self.start([name])
                receipt = Path(str(first) + ".batch.json")
                if case == "missing":
                    first.unlink()
                elif case == "short":
                    first.write_bytes(first.read_bytes()[:-10])
                elif case == "corrupt":
                    first.write_bytes(first.read_bytes().replace(b"first", b"other"))
                elif case == "replaced":
                    with ZipFile(first, "a") as archive:
                        archive.writestr("extra", b"changed")
                elif case == "no record":
                    receipt.unlink()
                elif case == "invalid":
                    receipt.write_bytes(b"{")
                elif case == "duplicate":
                    receipt.write_bytes(b'{"audio_sha256":"wrong",' + receipt.read_bytes()[1:])
                else:
                    Path(str(first) + publication.MANIFEST_SUFFIX).unlink()
                before = first.read_bytes() if first.exists() else None
                self.assertEqual([first.stem + "_1.zip"], self.start([name]))
                self.assertEqual(before, first.read_bytes() if first.exists() else None)
                self.assertEqual([], self.start([name]))

    def test_all_volumes_must_match_even_when_an_earlier_name_becomes_free(self):
        self.volumes = 2
        first = self.outputs / "voice_dataset_one.zip"
        first.write_bytes(b"older unrelated dataset")
        self.assertEqual(["voice_dataset_one_1.zip"], self.start())
        first.unlink()
        self.assertEqual([], self.start())
        (self.outputs / "voice_dataset_one_1_vol02.zip").unlink()
        self.assertEqual([first.name], self.start())
        self.assertEqual([], self.start())

    def test_failed_child_and_changed_input_cannot_leave_a_completion(self):
        self.exit_codes["one.wav"] = 2
        self.after_publish = lambda audio: audio.write_bytes(b"other") if audio.name == "two.wav" else None
        self.start(["one", "two"])
        self.assertEqual([], list(self.outputs.glob("*.batch.json")))
        self.exit_codes.clear()
        self.after_publish = lambda audio: None
        self.assertEqual(["voice_dataset_one_1.zip", "voice_dataset_two_1.zip"], self.start(["one", "two"]))

    def test_receipt_write_failure_keeps_the_zip_and_continues_the_batch(self):
        replace = Path.replace

        def stop_receipt(source, target):
            if str(target).endswith("one.zip.batch.json"):
                raise OSError("receipt write failed")
            return replace(source, target)

        with patch.object(Path, "replace", stop_receipt), self.assertLogs(preparer.logger, "WARNING"):
            self.assertEqual(["voice_dataset_one.zip", "voice_dataset_two.zip"], self.start(["one", "two"]))
        self.assertFalse((self.outputs / "voice_dataset_one.zip.batch.json").exists())
        self.assertIn("could not save", "\n".join(self.state["logs"]))
        self.assertEqual(["voice_dataset_one_1.zip"], self.start(["one", "two"]))
