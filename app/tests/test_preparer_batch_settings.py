"""A batch from the Preparer page runs every book with the settings of a single start (#3963).

The page is the real index.html and app-kishirika-preparer.js, the server is the real route. Only the Preparer is a stand-in.
"""
from contextlib import ExitStack
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import alexandria_zip_publication as publication
import core
from routers import preparer
from tests import test_preparer_batch_uploads as batch_uploads
from tests.test_preparer_kept_work import KeptWorkCase

STATIC = Path(__file__).resolve().parent.parent / "static"
NO_MODEL = "Enter the path of the primary GGUF model under Advanced. The Preparer needs it for every book."
# These belong to one book. Everything else of a single start must also hold for a batch.
ONE_BOOK = {"audio_filename", "output_filename", "source_filename", "source_threshold", "keep_unaligned",
            "source_start", "source_start_text", "no_auto_anchor"}
SETTINGS = {"model": "model.gguf", "enrich_with_llm": True, "llm_model_path": "llm.gguf", "hf_token": "token",
            "enrich_speaker_attribution": True, "enrich_emotional_tone": True}
# Another value for each setting. A new setting needs a line here, and it must change the start of every book.
CHANGED = {
    "lang": "ja", "min_confidence": 0.5, "min_snr": 10, "audio_channel": "left", "model": "other.gguf",
    "fallback_model": "small.gguf", "chunk_size": 7.5, "min_chunk_duration": 3.0, "batch_size": 3, "resume": True,
    "force": True, "enrich_with_llm": False, "allow_cpu_fallback": True, "llm_model_path": "other-llm.gguf",
    "enrich_speaker_attribution": False, "enrich_narration_style": True, "enrich_emotional_tone": False,
    "diarize": True, "auto_detect_speakers": True, "hf_token": "other token"}


class RouteCase(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        api = batch_uploads.PreparerBatchUploadTests().setup_api(self.root, stack)
        self.client, self.uploads, _, self.state, self.claim, _ = api
        self.state["preparer"] = {"running": False, "cancel": False, "logs": []}
        self.runs, self.exit_codes = [], {}
        for name, value in (("BASE_DIR", str(self.root / "app")), ("ROOT_DIR", str(self.root)),
                            ("_stream_subprocess_to_logs", self.run_book)):
            stack.enter_context(patch.object(preparer, name, value))
        self.stack = stack

    def run_book(self, command, _folder, _state, *, env=None, **_options):
        """Stand in for the Preparer. Keep what the server starts, and the audio that the Preparer would read."""
        audio = command[command.index("--audio") + 1]
        self.runs.append(([os.path.basename(part) if os.path.isabs(part) else part for part in command[3:]],
                          (env or {}).get("HF_TOKEN"), Path(audio).read_bytes()))
        return self.exit_codes.get(os.path.basename(audio), 0), []

    def post_single(self, name, settings):
        config = {**settings, "audio_filename": name, "output_filename": Path(name).stem + ".zip"}
        return self.client.post("/api/preparer/start", data={"config_json": json.dumps(config)},
                                files={"audio_file": (name, name.encode(), "audio/wav")})

    def post_batch(self, names, settings, uploads=None):
        tasks = [{"audio_filename": name, "output_filename": Path(name).stem + ".zip"} for name in names]
        return self.client.post("/api/preparer/batch/upload_start",
                                data={"config_json": json.dumps({**settings, "tasks": tasks})},
                                files=[("audio_files", (name, name.encode(), "audio/wav")) for name in uploads or names])

    def get_runs(self, names, settings, *, batch):
        self.runs.clear()
        for answer in ([self.post_batch(names, settings)] if batch else
                       [self.post_single(name, settings) for name in names]):
            self.assertEqual(200, answer.status_code, answer.text)
        return list(self.runs)


class PreparerBatchRouteTests(RouteCase):
    def test_every_book_gets_the_complete_command(self):
        names = ["one.wav", "two.wav"]
        settings = {**SETTINGS, **CHANGED, "enrich_with_llm": True, "enrich_emotional_tone": True, "resume": False,
                    "diarize": False}
        expected = [
            (["--audio", f"{name}.wav", "--output", f"{name}.zip", "--lang", "ja", "--min-confidence", "0.5",
              "--min-snr", "10", "--chunk-size", "7.5", "--min-chunk-duration", "3.0", "--batch-size", "3",
              "--audio-channel", "left", "--force", "--model", "other.gguf", "--fallback-model", "small.gguf",
              "--enrich-with-llm", "--allow-cpu-fallback", "--llm-model-path", "other-llm.gguf",
              "--enrich-narration-style", "--enrich-emotional-tone", "--auto-detect-speakers"],
             "other token", f"{name}.wav".encode()) for name in ("one", "two")]
        self.assertEqual(expected, self.get_runs(names, settings, batch=True))
        self.assertEqual(expected, self.get_runs(names, settings, batch=False))
        self.assertEqual(["done", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])

    def test_a_new_setting_of_a_single_start_must_also_reach_a_batch(self):
        single, batch = (set(model.model_fields) for model in (preparer.PreparerConfig, preparer.BatchPreparerRequest))
        self.assertEqual(ONE_BOOK, single - batch, "A batch does not know this setting of a single start")
        self.assertEqual({"tasks"}, batch - single)
        self.assertEqual(batch - {"tasks", "skip_annotation"}, set(CHANGED), "Give the new setting another value above")
        # A task has its own channel, so that this one is only the fallback for clients without a channel per book.
        self.stack.enter_context(patch.object(preparer, "_has_unfinished_work", return_value=True))
        plain = self.get_runs(["one.wav"], SETTINGS, batch=True)
        self.assertEqual(plain, self.get_runs(["one.wav"], SETTINGS, batch=False))
        for name, value in CHANGED.items():
            with self.subTest(setting=name):
                changed = self.get_runs(["one.wav"], {**SETTINGS, name: value}, batch=True)
                self.assertNotEqual(plain, changed, "The Preparer never sees this setting")
                self.assertEqual(changed, self.get_runs(["one.wav"], {**SETTINGS, name: value}, batch=False))

    def test_without_a_model_nothing_is_uploaded_or_started(self):
        save = self.stack.enter_context(patch.object(preparer, "_save_upload_limited"))
        for settings in ({}, {"model": None}, {"model": ""}, {"model": "  "}):
            tasks = {"tasks": [{"audio_filename": "one.wav", "output_filename": "one.zip"}]}
            answers = (self.post_single("one.wav", settings), self.post_batch(["one.wav"], settings),
                       self.client.post("/api/preparer/batch/start", json={**settings, **tasks}))
            for answer in answers:
                with self.subTest(settings=settings, url=str(answer.url)):
                    self.assertEqual((400, NO_MODEL), (answer.status_code, answer.json()["detail"]))
        with self.assertRaises(core.AppError) as refused:
            preparer.ensure_preparer_settings(preparer.PreparerSettings())
        self.assertEqual("error.preparer.missing_model", refused.exception.message_key)
        save.assert_not_called()
        self.claim.assert_not_called()
        self.assertEqual(([], []), (self.runs, list(self.uploads.iterdir())))

    def test_a_batch_refuses_the_settings_that_a_single_start_refuses(self):
        self.stack.enter_context(patch.dict(os.environ, HF_TOKEN=""))
        for settings in ({"skip_annotation": True}, {"enrich_with_llm": True}, {"diarize": True},
                         {"enrich_with_llm": True, "llm_model_path": "llm.gguf"}):
            with self.subTest(settings=settings):
                single, batch = (self.post_single("one.wav", {"model": "model.gguf", **settings}),
                                 self.post_batch(["one.wav"], {"model": "model.gguf", **settings}))
                self.assertEqual((400, single.json()), (batch.status_code, batch.json()))
        self.assertEqual([], self.runs)

    def test_one_bad_book_does_not_stop_the_others_or_change_their_settings(self):
        self.exit_codes["two.wav"] = 2
        runs = self.get_runs(["one.wav", "two.wav", "three.wav"], SETTINGS, batch=True)
        self.assertEqual(["done", "failed", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertEqual(1, len({tuple(command[4:]) for command, _, _ in runs}))
        self.assertIn("--model", runs[-1][0])

    def test_a_new_batch_does_not_replace_a_dataset_of_several_volumes(self):
        """The volumes have other names than the dataset. Every page batch before #3963 failed, so nobody saw this."""
        outputs, parts = self.root / "outputs", ["vol01", "vol02"]

        def run(command, *arguments, **options):
            output = command[command.index("--output") + 1]
            names = [os.path.basename(output).replace(".zip", f"_{part}.zip") for part in parts]
            with publication.apply_zip_volume_set(output, names) as stage:
                for name in names:
                    (stage / name).write_bytes(name.encode())
            return self.run_book(command, *arguments, **options)

        def get_names(*books):
            return [command[3] for command, _, _ in self.get_runs(books, SETTINGS, batch=True)]

        self.stack.enter_context(patch.object(preparer, "_stream_subprocess_to_logs", run))
        # The volumes of "one_2" are on its valid manifest, so "one" is free.
        self.assertEqual(["one_2.zip", "one.zip"], get_names("one_2.wav", "one.wav"))
        self.assertEqual(["two.zip"], get_names("two.wav"))
        parts[:] = ["Alice", "Bob"]
        self.assertEqual(["two_1.zip", "three.zip"], get_names("two.wav", "three.wav"))
        self.assertEqual(["three_1.zip"], get_names("three.wav"))
        self.assertEqual(12, len(list(outputs.glob("*.zip"))), "a finished dataset is gone")
        # The user takes a dataset away. Its name is free again.
        for path in [*outputs.glob("three_Alice.zip"), *outputs.glob("three_Bob.zip"), *outputs.glob("three_1*")]:
            path.unlink()
        self.assertEqual(["three.zip"], get_names("three.wav"))

    def test_a_dataset_without_a_volume_list_or_an_extension_is_not_replaced(self):
        outputs = self.root / "outputs"
        outputs.mkdir(exist_ok=True)

        def get_name(output):
            self.runs.clear()
            tasks = [{"audio_filename": "one.wav", "output_filename": output}]
            answer = self.client.post("/api/preparer/batch/upload_start",
                                      data={"config_json": json.dumps({**SETTINGS, "tasks": tasks})},
                                      files=[("audio_files", ("one.wav", b"one", "audio/wav"))])
            self.assertEqual(200, answer.status_code, answer.text)
            return self.runs[0][0][3]

        # Another dataset has a valid list of its own, so its name does not count.
        for name in ("old_SPEAKER_00.zip", "book_two.zip", "mine_vol01", "bookshelf_vol01.zip"):
            (outputs / name).write_bytes(b"{}")
        (outputs / "book_two.zip.volumes.json").write_text(
            json.dumps({"volumes": ["book_two.zip"]}), encoding="utf-8"
        )
        self.assertEqual(["old_1.zip", "book.zip", "mine_1"], [get_name(name) for name in ("old.zip", "book.zip", "mine")])

    def test_manifested_sibling_volumes_do_not_block_shorter_dataset_name(self):
        outputs = self.root / "outputs"
        outputs.mkdir(exist_ok=True)
        sibling = outputs / "voice_dataset_book_2.zip"
        sibling_volumes = ["voice_dataset_book_2_vol01.zip", "voice_dataset_book_2_vol02.zip"]
        with publication.apply_zip_volume_set(sibling, sibling_volumes) as stage:
            for name in sibling_volumes:
                (stage / name).write_bytes(name.encode())

        # Sibling volumes owned by book_2 do not block book, while book_2 still collides with itself.
        runs = self.get_runs(
            ["voice_dataset_book.wav", "voice_dataset_book_2.wav"], SETTINGS, batch=True
        )
        self.assertEqual(["voice_dataset_book.zip", "voice_dataset_book_2_1.zip"], [cmd[3] for cmd, _, _ in runs])

        # Verify real publication succeeds for both single-zip and multi-volume voice_dataset_book.zip.
        book_output = outputs / "voice_dataset_book.zip"
        for new_names in (["voice_dataset_book.zip"], ["voice_dataset_book_vol01.zip", "voice_dataset_book_vol02.zip"]):
            with publication.apply_zip_volume_set(book_output, new_names) as stage:
                for name in new_names:
                    (stage / name).write_bytes(b"book")
            for name in sibling_volumes:
                self.assertEqual(name.encode(), (outputs / name).read_bytes())

        # Valid empty-on-disk manifest for "story.zip" plus a valid sibling "story_2.zip" leaves "story.zip" free.
        (outputs / "story.zip.volumes.json").write_text(json.dumps({"volumes": ["story.zip"]}), encoding="utf-8")
        with publication.apply_zip_volume_set(outputs / "story_2.zip", ["story_2.zip"]) as stage:
            (stage / "story_2.zip").write_bytes(b"two")
        self.assertEqual(["story.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["story.wav"], SETTINGS, batch=True)])

    def test_direct_volume_collision_claimed_name_pending_journal_and_ambiguity_block_name(self):
        outputs = self.root / "outputs"
        outputs.mkdir(exist_ok=True)

        # A dataset named one_vol01.zip blocks one.zip because multi-volume one.zip would collide with it.
        with publication.apply_zip_volume_set(outputs / "one_vol01.zip", ["one_vol01.zip"]) as stage:
            (stage / "one_vol01.zip").write_bytes(b"v1")

        # Another process holds a pending publication for two.zip.
        (outputs / "two.zip.volumes.pending.json").write_bytes(b"{}")
        self.stack.enter_context(publication._ensure_locks(outputs / "two.zip"))

        # Another valid manifest claims three_2.zip even after three_2.zip itself was deleted.
        (outputs / "three.zip.volumes.json").write_text(
            json.dumps({"volumes": ["three_2.zip"]}), encoding="utf-8"
        )

        # Conflicting manifests claiming four_2_vol01.zip fail closed for both owners
        # and also drop uncontested volumes listed by an ambiguous owner.
        (outputs / "four_2_vol01.zip").write_bytes(b"dup")
        (outputs / "four_2_vol02.zip").write_bytes(b"uncontested")
        (outputs / "four.zip.volumes.json").write_text(
            json.dumps({"volumes": ["four_2_vol01.zip"]}), encoding="utf-8"
        )
        (outputs / "four_2.zip.volumes.json").write_text(
            json.dumps({"volumes": ["four_2_vol01.zip", "four_2_vol02.zip"]}), encoding="utf-8"
        )
        _, inv_owners = preparer._get_preparer_output_inventory(str(outputs))
        self.assertNotIn("four_2_vol02.zip", inv_owners)

        # Corrupt prefix manifests and conflicting pending journals must fail closed
        # to match alexandria_zip_publication.get_zip_archive_family.
        with tempfile.TemporaryDirectory() as extra_tmp:
            extra = Path(extra_tmp)
            (extra / "sib_2_vol01.zip").write_bytes(b"1")
            (extra / "sib_2.zip.volumes.json").write_text(
                json.dumps({"volumes": ["sib_2_vol01.zip"]}), encoding="utf-8"
            )
            (extra / "sib_2_vol01.zip.volumes.json").write_bytes(b"{bad")
            ef, eo = preparer._get_preparer_output_inventory(str(extra))
            self.assertTrue(preparer._is_output_name_used("sib.zip", ef, eo))
            (extra / "sib_2_vol01.zip.volumes.json").unlink()
            (extra / "sib_2_vol01.zip.volumes.pending.json").write_bytes(b"{}")
            ef, eo = preparer._get_preparer_output_inventory(str(extra))
            self.assertTrue(preparer._is_output_name_used("sib.zip", ef, eo))
            (extra / "sib_2_vol01.zip.volumes.pending.json").unlink()
            (extra / "sib_2.zip.volumes.pending.json").write_bytes(b"{}")
            (extra / "other.zip.volumes.json").write_bytes(b"{bad")
            ef, eo = preparer._get_preparer_output_inventory(str(extra))
            self.assertFalse(preparer._is_output_name_used("sib.zip", ef, eo))
            self.assertTrue(preparer._is_output_name_used("sib_2.zip", ef, eo))
        with tempfile.TemporaryDirectory() as extra_tmp:
            extra = Path(extra_tmp)
            (extra / "nest_2_sub_vol01.zip").write_bytes(b"1")
            (extra / "nest_2_sub.zip.volumes.json").write_text(
                json.dumps({"volumes": ["nest_2_sub_vol01.zip"]}), encoding="utf-8"
            )
            (extra / "nest_2.zip.volumes.json").write_bytes(b"{bad")
            ef, eo = preparer._get_preparer_output_inventory(str(extra))
            self.assertTrue(preparer._is_output_name_used("nest.zip", ef, eo))

        # Calling _is_output_name_used without volume_owners fails closed for sibling prefixes.
        self.assertTrue(
            preparer._is_output_name_used("book.zip", {"book_2_vol01.zip", "book_2.zip.volumes.json"})
        )

        runs = self.get_runs(
            ["one.wav", "two.wav", "three_2.wav", "four.wav", "four_2.wav"], SETTINGS, batch=True
        )
        self.assertEqual(
            ["one_1.zip", "two_1.zip", "three_2_1.zip", "four_1.zip", "four_2_1.zip"],
            [cmd[3] for cmd, _, _ in runs],
        )

    def test_corrupt_hostile_and_unreadable_manifests_fail_closed(self):
        invalid_payloads = {
            "empty": b"",
            "missing_volumes": b"{}",
            "malformed_json": b"{not-json",
            "deep_array": b"[" * 100_000,
            "deep_object": b'{"a":' * 5_000 + b"1" + b"}" * 5_000,
            "invalid_utf8": b"\xff\xfe",
            "list_root": b'["book_2_vol01.zip"]',
            "empty_volumes": b'{"volumes": []}',
            "unhashable_volume": b'{"volumes": [{}]}',
            "non_string_volume": b'{"volumes": [123]}',
            "duplicate_volume": b'{"volumes": ["book_2_vol01.zip", "book_2_vol01.zip"]}',
            "duplicate_json_key": b'{"volumes": ["book_2.zip"], "volumes": ["book_2_vol01.zip"]}',
            "nonfinite_constant": b'{"volumes": ["book_2_vol01.zip"], "nan": NaN}',
            "path_traversal": b'{"volumes": ["../book_2_vol01.zip"]}',
            "backslash_entry": b'{"volumes": ["book_2\\\\vol01.zip"]}',
            "nul_entry": b'{"volumes": ["book_2\\u0000_vol01.zip"]}',
            "wrong_suffix": b'{"volumes": ["book_2_vol01.zip", "book_2_vol02.txt"]}',
            "out_of_family": b'{"volumes": ["other_vol01.zip"]}',
        }

        def fresh_outputs():
            outputs = self.root / "outputs"
            if outputs.exists():
                for child in list(outputs.iterdir()):
                    if child.is_dir() and not child.is_symlink():
                        child.rmdir()
                    else:
                        child.unlink()
            outputs.mkdir(exist_ok=True)
            return outputs

        for label, payload in invalid_payloads.items():
            with self.subTest(kind=label):
                outputs = fresh_outputs()
                (outputs / "book_2_vol01.zip").write_bytes(b"zip")
                (outputs / "book_2.zip.volumes.json").write_bytes(payload)
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])

        # Corrupt manifest for book.zip itself with no ZIP files present still fails closed.
        with self.subTest(kind="corrupt_own_manifest_only"):
            outputs = fresh_outputs()
            (outputs / "book.zip.volumes.json").write_bytes(b"{bad")
            self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])

        # Unrelated manifest claiming book_2_vol01.zip must be rejected by family-prefix validation.
        with self.subTest(kind="unrelated_manifest_claiming_sibling"):
            outputs = fresh_outputs()
            (outputs / "book_2_vol01.zip").write_bytes(b"zip")
            (outputs / "other.zip.volumes.json").write_text(
                json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8"
            )
            self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])

        # Oversized manifest fails closed (real >1 MiB file, patched limit, and growing file past fstat).
        with self.subTest(kind="oversized_manifest"):
            outputs = fresh_outputs()
            (outputs / "book_2_vol01.zip").write_bytes(b"zip")
            manifest = outputs / "book_2.zip.volumes.json"
            # Real file exceeding the default 1 MiB cap.
            padding = " " * (preparer._MAX_VOLUME_MANIFEST_BYTES + 64)
            manifest.write_text('{"volumes": ["book_2_vol01.zip"]' + padding + "}", encoding="utf-8")
            self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
            # Smaller valid manifest accepted at exact max_bytes and rejected when _MAX_VOLUME_MANIFEST_BYTES is lower.
            manifest.write_text(json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8")
            exact_payload = manifest.read_bytes()
            self.assertEqual(
                exact_payload,
                preparer._read_regular_file_bounded(str(manifest), max_bytes=len(exact_payload)),
            )
            with patch.object(preparer, "_MAX_VOLUME_MANIFEST_BYTES", 8):
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
            # Simulate a regular file growing past max_bytes between lstat/fstat and read.
            small_stat = SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_size=4, st_dev=1, st_ino=1, st_file_attributes=0)
            with patch.object(preparer.os, "lstat", return_value=small_stat), \
                    patch.object(preparer.os, "fstat", return_value=small_stat):
                self.assertIsNone(preparer._read_regular_file_bounded(str(manifest), max_bytes=8))
            # Simulate fstat exceeding max_bytes on a tiny file after lstat passed (must reject before reading).
            tiny = outputs / "tiny.volumes.json"
            tiny.write_bytes(b"tiny")
            big_stat = SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_size=99, st_dev=1, st_ino=1, st_file_attributes=0)
            with patch.object(preparer.os, "lstat", return_value=small_stat), \
                    patch.object(preparer.os, "fstat", return_value=big_stat), \
                    patch.object(preparer.os, "fdopen", side_effect=AssertionError("must not read past fstat limit")):
                self.assertIsNone(preparer._read_regular_file_bounded(str(tiny), max_bytes=8))

        # Directory in place of manifest fails closed.
        with self.subTest(kind="manifest_directory"):
            outputs = fresh_outputs()
            (outputs / "book_2_vol01.zip").write_bytes(b"zip")
            (outputs / "book_2.zip.volumes.json").mkdir()
            self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])

        # Symlink manifest fails closed (real symlink when OS allows, plus ELOOP and Windows reparse point guards).
        with self.subTest(kind="manifest_symlink_and_reparse"):
            outputs = fresh_outputs()
            (outputs / "book_2_vol01.zip").write_bytes(b"zip")
            target = self.root / "outside_manifest.json"
            target.write_text(json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8")
            manifest = outputs / "book_2.zip.volumes.json"
            try:
                os.symlink(target, manifest)
            except OSError:
                manifest.write_bytes(target.read_bytes())
            else:
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
                manifest.unlink()
                manifest.write_bytes(target.read_bytes())

            # Exercise O_NOFOLLOW ELOOP on os.open (TOCTOU swap after lstat).
            seen_flags = []
            real_open = os.open

            def fail_eloop(path, flags, *args, **kwargs):
                if str(path).endswith("book_2.zip.volumes.json"):
                    seen_flags.append(flags)
                    raise OSError(40, "Too many levels of symbolic links")
                return real_open(path, flags, *args, **kwargs)

            with patch.object(preparer.os, "open", side_effect=fail_eloop):
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
            self.assertTrue(seen_flags)
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags[0] & os.O_NONBLOCK)

            # Exercise Windows FILE_ATTRIBUTE_REPARSE_POINT guard.
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
            reparse_stat = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600, st_size=32, st_dev=1, st_ino=1, st_file_attributes=reparse_flag
            )
            with patch.object(preparer.stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, create=True), \
                    patch.object(preparer.os, "lstat", return_value=reparse_stat):
                self.assertIsNone(preparer._read_regular_file_bounded(str(manifest)))

            # Exercise Windows no-O_NOFOLLOW identity checks (st_ino == 0, cross-device,
            # mixed zero/non-zero, swap-and-swap-back fstat mismatch, non-regular and reparse after_info).
            payload = manifest.read_bytes()

            def mk_stat(dev, ino, mode=stat.S_IFREG | 0o600, attrs=0):
                return SimpleNamespace(
                    st_mode=mode, st_size=len(payload), st_dev=dev, st_ino=ino, st_file_attributes=attrs
                )

            class _OsWithoutNoFollow:
                def __getattr__(self, attr):
                    if attr == "O_NOFOLLOW":
                        raise AttributeError(attr)
                    return getattr(os, attr)

            with patch.object(preparer, "os", _OsWithoutNoFollow()), \
                    patch.object(preparer.stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, create=True):
                for lseq, fstat_obj, expected in (
                    ([mk_stat(1, 42), mk_stat(1, 42)], mk_stat(1, 42), payload),
                    ([mk_stat(1, 0), mk_stat(1, 0)], mk_stat(1, 0), payload),
                    ([mk_stat(1, 0), mk_stat(2, 0)], mk_stat(1, 0), None),
                    ([mk_stat(1, 0), mk_stat(1, 0)], mk_stat(2, 0), None),
                    ([mk_stat(1, 0), mk_stat(1, 42)], mk_stat(1, 0), None),
                    ([mk_stat(1, 0), mk_stat(1, 0)], mk_stat(1, 42), None),
                    ([mk_stat(1, 42), mk_stat(1, 0)], mk_stat(1, 42), None),
                    ([mk_stat(1, 42), mk_stat(1, 0)], mk_stat(1, 0), None),
                    ([mk_stat(1, 42), mk_stat(1, 42)], mk_stat(1, 99), None),
                    ([mk_stat(1, 0), mk_stat(1, 0, mode=stat.S_IFIFO | 0o600)], mk_stat(1, 0), None),
                    ([mk_stat(1, 0), mk_stat(1, 0, attrs=reparse_flag)], mk_stat(1, 0), None),
                ):
                    with patch.object(preparer.os, "lstat", side_effect=lseq, create=True), \
                            patch.object(preparer.os, "fstat", return_value=fstat_obj, create=True), \
                            patch.object(
                                preparer.os,
                                "open",
                                side_effect=lambda p, _f: real_open(p, os.O_RDONLY),
                                create=True,
                            ):
                        self.assertEqual(expected, preparer._read_regular_file_bounded(str(manifest)))

            # Symlinked volume listed in a valid manifest and broken unmanifested symlink both fail closed.
            outputs = fresh_outputs()
            vol_target = self.root / "outside_vol.zip"
            vol_target.write_bytes(b"zip")
            vol_link = outputs / "book_2_vol01.zip"
            (outputs / "book_2.zip.volumes.json").write_text(
                json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8"
            )
            try:
                os.symlink(vol_target, vol_link)
            except OSError:
                vol_link.write_bytes(b"zip")
                with patch.object(preparer, "_is_entry_symlink_or_reparse", return_value=True):
                    ef, eo = preparer._get_preparer_output_inventory(str(outputs))
                    self.assertTrue(preparer._is_output_name_used("book.zip", ef, eo))
            else:
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
                # Symlinked dataset owner drops its listed volumes from volume_owners too.
                outputs = fresh_outputs()
                (outputs / "book_2_vol01.zip").write_bytes(b"zip")
                os.symlink(vol_target, outputs / "book_2.zip")
                (outputs / "book_2.zip.volumes.json").write_text(
                    json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8"
                )
                ef, eo = preparer._get_preparer_output_inventory(str(outputs))
                self.assertNotIn("book_2_vol01.zip", eo)
                self.assertTrue(preparer._is_output_name_used("book.zip", ef, eo))
                outputs = fresh_outputs()
                os.symlink(self.root / "missing_target.zip", outputs / "book_vol01.zip")
                ef, eo = preparer._get_preparer_output_inventory(str(outputs))
                self.assertTrue(preparer._is_output_name_used("book.zip", ef, eo))
            if hasattr(os, "mkfifo"):
                outputs = fresh_outputs()
                os.mkfifo(outputs / "book_vol01.zip")
                ef, eo = preparer._get_preparer_output_inventory(str(outputs))
                self.assertTrue(preparer._is_output_name_used("book.zip", ef, eo))

        # FIFO manifest fails closed without blocking (real FIFO on POSIX + fstat TOCTOU mock on all platforms).
        with self.subTest(kind="manifest_fifo"):
            outputs = fresh_outputs()
            (outputs / "book_2_vol01.zip").write_bytes(b"zip")
            manifest = outputs / "book_2.zip.volumes.json"
            if hasattr(os, "mkfifo"):
                os.mkfifo(manifest)
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
                manifest.unlink()
            manifest.write_text(json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8")
            fifo_stat = SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_size=0, st_dev=1, st_ino=2, st_file_attributes=0)
            with patch.object(preparer.os, "fstat", return_value=fifo_stat):
                self.assertIsNone(preparer._read_regular_file_bounded(str(manifest)))

        # Unreadable manifest fails closed (PermissionError on os.open + real chmod 000 on non-root POSIX).
        with self.subTest(kind="manifest_unreadable"):
            outputs = fresh_outputs()
            (outputs / "book_2_vol01.zip").write_bytes(b"zip")
            manifest = outputs / "book_2.zip.volumes.json"
            manifest.write_text(json.dumps({"volumes": ["book_2_vol01.zip"]}), encoding="utf-8")
            real_open = os.open

            def deny_manifest(path, flags, *args, **kwargs):
                if str(path).endswith("book_2.zip.volumes.json"):
                    raise PermissionError(13, "Permission denied", path)
                return real_open(path, flags, *args, **kwargs)

            with patch.object(preparer.os, "open", side_effect=deny_manifest):
                self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
            if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
                manifest.chmod(0o000)
                try:
                    self.assertEqual(["book_1.zip"], [cmd[3] for cmd, _, _ in self.get_runs(["book.wav"], SETTINGS, batch=True)])
                finally:
                    manifest.chmod(0o600)

    def test_failed_task_does_not_leak_output_name_into_subsequent_batch_items(self):
        # Failed longer-name task does not block shorter-name task; succeeded task still prevents reuse.
        self.exit_codes["one_2.wav"] = 2
        runs = self.get_runs(["one_2.wav", "one.wav", "one.mp3"], SETTINGS, batch=True)
        self.assertEqual(["one_2.zip", "one.zip", "one_1.zip"], [cmd[3] for cmd, _, _ in runs])

        # Failed task with identical target name does not force the next task to _1.
        self.exit_codes.clear()
        self.exit_codes["same.wav"] = 2
        runs_same = self.get_runs(["same.wav", "same.mp3"], SETTINGS, batch=True)
        self.assertEqual(["same.zip", "same.zip"], [cmd[3] for cmd, _, _ in runs_same])

        # Pre-subprocess read failure (_has_unfinished_work OSError) does not leak candidate either.
        self.exit_codes.clear()

        def fail_first_audio(audio_path):
            if audio_path.endswith("err.wav"):
                raise PermissionError(13, "Permission denied", audio_path)
            return False

        with patch.object(preparer, "_has_unfinished_work", side_effect=fail_first_audio), \
                self.assertLogs(preparer.logger, "ERROR"):
            runs_err = self.get_runs(["err.wav", "err.mp3"], {**SETTINGS, "resume": True}, batch=True)
        self.assertEqual(["err.zip"], [cmd[3] for cmd, _, _ in runs_err])

        # Succeeded task without disk output still protects direct _vol collision while keeping shorter names free.
        self.assertEqual(
            ["alpha_2.zip", "alpha.zip"],
            [cmd[3] for cmd, _, _ in self.get_runs(["alpha_2.wav", "alpha.wav"], SETTINGS, batch=True)],
        )
        self.assertEqual(
            ["beta_vol01.zip", "beta_1.zip"],
            [cmd[3] for cmd, _, _ in self.get_runs(["beta_vol01.wav", "beta.wav"], SETTINGS, batch=True)],
        )

    def test_case_insensitive_manifest_ownership_matches_windows_normcase(self):
        outputs = self.root / "outputs"
        outputs.mkdir(exist_ok=True)
        (outputs / "Book_2_VOL01.ZIP").write_bytes(b"zip")
        (outputs / "Book_2.ZIP.volumes.json").write_text(
            json.dumps({"volumes": ["Book_2_VOL01.ZIP"]}), encoding="utf-8"
        )
        (outputs / "own_vol01.zip").write_bytes(b"zip")
        (outputs / "own.zip.volumes.json").write_text(
            json.dumps({"volumes": ["own_vol01.zip"]}), encoding="utf-8"
        )
        # Case-colliding duplicate volumes in a manifest fail closed on case-insensitive filesystems.
        (outputs / "dup_2_vol01.zip").write_bytes(b"zip")
        (outputs / "dup_2.zip.volumes.json").write_text(
            json.dumps({"volumes": ["dup_2_vol01.zip", "dup_2_VOL01.zip"]}), encoding="utf-8"
        )
        with patch.object(preparer, "_get_preparer_name_key", side_effect=lambda value: value.lower()):
            runs = self.get_runs(["book.wav", "Book_2.wav", "Own.wav", "dup.wav"], SETTINGS, batch=True)
        self.assertEqual(["book.zip", "Book_2_1.zip", "Own_1.zip", "dup_1.zip"], [cmd[3] for cmd, _, _ in runs])

        # Exact-case mismatches rejected by alexandria_zip_publication must fail closed under Windows normcase.
        for label, files_map in (
            ("json_prefix_case_mismatch", {
                "Case_2_vol01.zip": b"zip",
                "case_2.zip.volumes.json": json.dumps({"volumes": ["Case_2_vol01.zip"]}).encode("utf-8"),
            }),
            ("json_suffix_case_mismatch", {
                "case_2_vol01.ZIP": b"zip",
                "case_2.zip.volumes.json": json.dumps({"volumes": ["case_2_vol01.ZIP"]}).encode("utf-8"),
            }),
            ("upper_manifest_suffix", {
                "case_2_vol01.zip": b"zip",
                "case_2.zip.VOLUMES.JSON": json.dumps({"volumes": ["case_2_vol01.zip"]}).encode("utf-8"),
            }),
            ("disk_case_mismatch", {
                "case_2_Sub_vol01.zip": b"zip",
                "case_2_sub.zip.volumes.json": json.dumps({"volumes": ["case_2_sub_vol01.zip"]}).encode("utf-8"),
            }),
        ):
            with self.subTest(case_mismatch=label), tempfile.TemporaryDirectory() as extra_tmp:
                extra = Path(extra_tmp)
                for fname, content in files_map.items():
                    (extra / fname).write_bytes(content)
                with patch.object(preparer, "_get_preparer_name_key", side_effect=lambda value: value.lower()):
                    ef, eo = preparer._get_preparer_output_inventory(str(extra))
                    self.assertTrue(preparer._is_output_name_used("case.zip", ef, eo))

    def test_a_stop_while_the_zips_are_published_does_not_lock_the_book(self):
        """The volumes that are already in place look like another dataset, and no name beside them can be published."""
        output, replace = self.root / "outputs/one.zip", os.replace
        output.parent.mkdir(exist_ok=True)

        def stop(source, target):
            replace(source, target)
            if "volumes-stage" in str(source):
                raise SystemExit

        names = ["one_vol01.zip", "one_vol02.zip"]
        with patch.object(os, "replace", stop), patch.object(publication, "_recover_publication", side_effect=SystemExit), \
                self.assertRaises(publication.ZipPublicationError):
            with publication.apply_zip_volume_set(output, names) as stage:
                for name in names:
                    (stage / name).write_bytes(b"half")
        self.assertTrue((output.parent / "one_vol01.zip").exists())
        self.assertEqual("one.zip", self.get_runs(["one.wav"], SETTINGS, batch=True)[0][0][3])
        self.assertEqual([], [path.name for path in output.parent.iterdir() if not path.name.endswith(".lock")])

    def test_every_book_starts_with_a_settled_folder(self):
        """A stop can also come while an earlier book of the same batch is published."""
        outputs, run_book, replace = self.root / "outputs", self.run_book, os.replace
        outputs.mkdir(exist_ok=True)

        def stop_publication(name):
            """The new ZIP is not in place yet, and nobody undoes the move."""
            def stop(source, target):
                replace(source, target)
                if "volumes-stage" in str(target):
                    raise SystemExit

            with patch.object(os, "replace", stop), self.assertRaises(publication.ZipPublicationError), \
                    patch.object(publication, "_recover_publication", side_effect=SystemExit):
                with publication.apply_zip_volume_set(outputs / name, [name]) as stage:
                    (stage / name).write_bytes(b"new")

        for name in ("one.zip", "zoo.zip"):
            with publication.apply_zip_volume_set(outputs / name, [name]) as stage:
                (stage / name).write_bytes(b"old " + name.encode())
        # The first record is damaged and the lock of the second one cannot be opened. The third one can be repaired.
        (outputs / "bad.zip.volumes.pending.json").write_bytes(b"")
        (outputs / "locked.zip.volumes.pending.json").write_bytes(b"{}")
        (outputs / ".locked.zip.volumes.lock").mkdir()
        stop_publication("zoo.zip")
        self.assertFalse((outputs / "zoo.zip").exists())
        seen = []

        def run(command, *arguments, **options):
            seen.append({path.name: path.read_bytes() for path in outputs.glob("*.zip")})
            if len(seen) == 1:
                stop_publication("one.zip")
            return run_book(command, *arguments, **options)

        self.stack.enter_context(patch.object(preparer, "_stream_subprocess_to_logs", run))
        with self.assertLogs(preparer.logger, "ERROR") as logs:
            self.get_runs(["new.wav", "two.wav"], SETTINGS, batch=True)
        self.assertEqual([{"one.zip": b"old one.zip", "zoo.zip": b"old zoo.zip"}] * 2, seen)
        self.assertEqual(["done", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertIn("Invalid ZIP publication journal", "\n".join(logs.output))

    def test_a_long_name_keeps_its_ending(self):
        """secure_filename() cuts a name at 150 bytes, which is about 44 Chinese characters."""
        for name in ("书" * 60, "a long title " * 12):
            with self.subTest(name=name):
                for batch in (True, False):
                    output = self.get_runs([name + ".wav"], SETTINGS, batch=batch)[0][0][3]
                    self.assertRegex(output, r"_[0-9a-f]{8}\.zip\Z")
                    self.assertLess(len(output.encode()), 160)
                (self.root / "outputs").mkdir(exist_ok=True)
                (self.root / "outputs" / output).write_bytes(b"finished")
                self.assertEqual(output.replace(".zip", "_1.zip"),
                                 self.get_runs([name + ".wav"], SETTINGS, batch=True)[0][0][3])
        self.assertEqual("short.zip", preparer._get_dataset_file_name("short.zip"))
        for ending in (".zip", ".ZIP", ".zip ", ".zip."):
            self.assertRegex(preparer._get_dataset_file_name("书" * 60 + ending), r"_[0-9a-f]{8}\.zip\Z")
        self.assertEqual("mine", preparer._get_dataset_file_name("mine"))
        self.assertEqual("", preparer._get_dataset_file_name(""))

    def test_a_book_that_cannot_be_read_stops_only_itself(self):
        def check(audio_path):
            if audio_path.endswith("two.wav"):
                raise PermissionError(13, "Permission denied", audio_path)
            return True

        self.stack.enter_context(patch.object(preparer, "_has_unfinished_work", check))
        with self.assertLogs(preparer.logger, "ERROR"):
            runs = self.get_runs(["one.wav", "two.wav", "three.wav"], {**SETTINGS, "resume": True}, batch=True)
        self.assertEqual(["one.wav", "three.wav"], [command[1] for command, _, _ in runs])
        self.assertEqual(["done", "failed", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertNotIn(str(self.root), "\n".join(self.state["batch_preparer"]["logs"]))

    def test_a_second_tab_cannot_change_a_running_batch(self):
        second = []
        run_book = self.run_book

        def run(*arguments, **options):
            if not second:   # the first book runs
                second.extend([self.post_batch(["two.wav"], {**SETTINGS, "force": True}),
                               self.post_batch(["two.wav"], {}), self.post_single("two.wav", SETTINGS)])
            return run_book(*arguments, **options)

        self.stack.enter_context(patch.object(preparer, "_stream_subprocess_to_logs", run))
        runs = self.get_runs(["one.wav", "two.wav"], {**SETTINGS, "chunk_size": 7.5}, batch=True)
        self.assertEqual([400, 400, 400], [answer.status_code for answer in second], [a.text for a in second])
        self.assertEqual([(True, False)] * 2, [("7.5" in command, "--force" in command) for command, _, _ in runs])

    def test_a_model_that_is_gone_stops_the_batch_before_the_next_book(self):
        checked = []

        def check(*paths):
            checked.append({label: path for path, label in paths})
            return preparer.HTTPException(400, "The model is gone") if len(checked) == 2 else None

        self.stack.enter_context(patch.object(preparer, "_revalidate_voicelab_paths", side_effect=check))
        books = ["one.wav", "two.wav", "three.wav"]
        self.assertEqual(1, len(self.get_runs(books, {**SETTINGS, "fallback_model": "small.gguf"}, batch=True)))
        self.assertEqual(["done", "failed", "pending"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertEqual(("model.gguf", "small.gguf", "llm.gguf"),
                         tuple(checked[0][name] for name in ("model", "fallback_model", "llm_model_path")))
        self.assertIn("Aborted: The model is gone", self.state["batch_preparer"]["logs"])

    def test_file_names_with_spaces_quotes_and_other_alphabets(self):
        names = ["my book (1).wav", 'the "old" mill.wav', "it's 100% & more.wav", "a%22b.wav", "книга один.wav",
                 "本を読む.wav", "本を書く.wav", "-rf --force.wav"]
        runs = self.get_runs(names, SETTINGS, batch=True)
        self.assertEqual([name.encode() for name in names], [audio for _, _, audio in runs])
        self.assertEqual([preparer.secure_filename(name) for name in names], [command[1] for command, _, _ in runs])
        self.assertTrue(all("--force" not in command[4:] for command, _, _ in runs))
        self.assertEqual([command for command, _, _ in runs],
                         [command for command, _, _ in self.get_runs(names, SETTINGS, batch=False)])
        for task, upload in (('the "old" mill.wav', "the old mill.wav"), ("книга один.wav", "книга два.wav"),
                             ("a%22b.wav", "a%b.wav")):
            with self.subTest(task=task):
                self.assertEqual(400, self.post_batch([task], SETTINGS, [upload]).status_code)


class PreparerBatchResumeTests(KeptWorkCase):
    """--resume stops a book without unfinished work, and a batch can have both kinds of books."""

    def test_only_books_with_unfinished_work_get_resume(self):
        app = self.project / "app"
        self.stop_book(self.one, "clip of one", folder=app)
        self.stop_book(self.three, "clip of three", folder=self.project)
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            client, uploads, captures, state, _, _ = batch_uploads.PreparerBatchUploadTests().setup_api(Path(folder), stack)
            stack.enter_context(patch.multiple(preparer, BASE_DIR=str(app), ROOT_DIR=str(self.project)))
            books = [self.one, self.two, self.three]
            for book in books:
                (uploads / book.name).write_bytes(book.read_bytes())
            request = {"model": "model.gguf", "resume": True, "tasks": [
                {"audio_filename": book.name, "output_filename": book.stem + ".zip"} for book in books]}
            for resume, expected in ((True, [True, False, True]), (False, [False] * 3)):
                captures.clear()
                answer = client.post("/api/preparer/batch/start", json={**request, "resume": resume})
                self.assertEqual(200, answer.status_code, answer.text)
                self.assertEqual(expected, ["--resume" in command for _, _, command in captures])
                notes = [line for line in state["batch_preparer"]["logs"] if "No unfinished work" in line]
                self.assertEqual(["[2] No unfinished work for this book. It starts from the beginning."] * resume, notes)
        self.assertEqual({"clip of one"}, self.get_clips(app))


class PageControls(HTMLParser):
    """Collect the controls of the Preparer page, and whether each one is visible in batch mode and for one book."""
    VOID = {"input", "br", "hr", "img", "meta", "link", "source", "wbr"}

    def __init__(self):
        super().__init__()
        self.open, self.controls = [], {}
        self.feed((STATIC / "index.html").read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        areas = [area for _, area in self.open if area]
        name = attrs.get("id") or ""
        if tag == "option" and self.controls and self.open[-1][0] == "select":
            control = self.controls.get(self.select)
            if control is not None:
                control["options"].append(attrs.get("value", ""))
                if "selected" in attrs:
                    control["value"] = attrs.get("value", "")
        if tag in ("input", "select", "textarea"):
            self.select = name
            if name.startswith("prep-"):
                self.controls[name] = {"type": attrs.get("type", tag), "value": attrs.get("value", ""),
                                       "checked": "checked" in attrs, "options": [],
                                       "one_book": "one" in areas, "only_batch": "batch" in areas}
        if tag not in self.VOID:
            area = ("one" if name == "prep-single-area" or "prep-single-only" in (attrs.get("class") or "").split()
                    else "batch" if name == "prep-batch-area" else None)
            self.open.append((tag, area))

    def handle_endtag(self, tag):
        while self.open and self.open.pop()[0] != tag:
            pass


PAGE = r'''
const fs=require('fs'),path=require('path'),vm=require('vm');
const folder=process.argv[1],controls=JSON.parse(process.argv[2]);
const source=fs.readFileSync(path.join(folder,'app-kishirika-preparer.js'),'utf8'),core=fs.readFileSync(path.join(folder,'app-core.js'),'utf8');
const elements={},hidden=[{style:{}},{style:{}}];
const element=(id,extra={})=>({id,style:{},value:'',checked:false,files:[],setAttribute(){},removeAttribute(){},appendChild(){},...extra});
for(const [id,control] of Object.entries(controls)){elements[id]=element(id,{value:control.value||control.options[0]||'',checked:control.checked});}
const feedback=[],opened=[],toasts=[];let sent=[],accept=true;
const context={console,FormData,File,
 document:{getElementById:id=>elements[id]||(elements[id]=element(id)),querySelectorAll:selector=>selector==='.prep-single-only'?hidden:[],
  createElement:()=>element('',{firstElementChild:{appendChild(){}}})},
 t:(_key,text)=>text,escapeHtml:String,getTaskLabel:String,taskStatusLabel:String,createTaskLogRenderer:()=>()=>{},notifyJobDone(){},
 createUiMessageNode:(_tag,key,text)=>({key,text}),setFieldFeedback:(id,node)=>{if(node){feedback.push([id,node.key,node.text]);}},
 openConfigField:field=>opened.push(field.id),showToast:text=>toasts.push(text),showActionError:text=>toasts.push(text),
 API:{_handleError:async response=>{if(!response.ok){throw Error('refused');}}},
 createAudioChannelPicker:()=>({getSelection:()=>({channel:'left',token:null}),dispose(){},setDisabled(){}}),
 polls:[],_startPolling:(name,_fetch,options)=>context.polls.push(options),
 fetch:async(url,options)=>{const form=options.body;sent.push({url,config:JSON.parse(form.get('config_json')),files:[...form.values()].filter(v=>typeof v!=='string').map(f=>f.name)});return {ok:accept,json:async()=>({})};}};
context.window=context;vm.createContext(context);
const run=(code)=>vm.runInContext(code,context);
run(core.slice(core.indexOf('function getNumFieldValue('),core.indexOf('// "2000, 4000, 6000"')));
const begin=source.indexOf('let prepBatchQueue =');run(source.slice(begin,source.indexOf('// List/download the dataset ZIPs',begin)));
context._applyPreparerProgress=()=>{};context.loadPreparerOutputs=()=>{};
const books=['one.wav','two.wav'].map(name=>new File([name],name));
elements['prep-audio-file'].files=[books[0]];context.preparerChannelPicker=context.createAudioChannelPicker();
elements['prep-batch-files'].files=books;context.onPrepBatchFilesChange();
const start=async batch=>{elements['prep-batch-mode'].checked=batch;sent=[];await context.startPreparer();run('_applyPreparerControls(null)');return sent;};
(async()=>{const answer=await(async()=>{BODY})();console.log(JSON.stringify(answer));})().catch(error=>{console.error(error);process.exitCode=1;});
'''


class PreparerBatchPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controls = PageControls().controls

    def run_page(self, body):
        from tests.frontend_source import build_frontend_js_dir
        result = subprocess.run(["node", "-e", PAGE.replace("BODY", body), str(build_frontend_js_dir(STATIC)), json.dumps(self.controls)],
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)
        return json.loads(result.stdout)

    def test_the_page_sends_every_setting_of_a_single_start_for_a_batch(self):
        single, batch = self.run_page("elements['prep-model'].value='m.gguf';return [await start(false),await start(true)];")
        self.assertEqual([["/api/preparer/start", ["one.wav"]], ["/api/preparer/batch/upload_start", ["one.wav", "two.wav"]]],
                         [[sent["url"], sent["files"]] for sent in single + batch])
        single, batch = single[0]["config"], batch[0]["config"]
        self.assertEqual(set(preparer.PreparerConfig.model_fields), set(single), "The page and the server know other settings")
        self.assertEqual(["left", "left"], [task["audio_channel"] for task in batch["tasks"]])
        # The channel is chosen for each book.
        shared = {name: value for name, value in single.items() if name not in ONE_BOOK | {"audio_channel"}}
        self.assertEqual(shared, {name: value for name, value in batch.items() if name != "tasks"})

    def test_every_control_that_a_batch_shows_changes_the_batch(self):
        not_settings = {"prep-batch-mode", "prep-audio-file", "prep-batch-files"}
        names = sorted(set(self.controls) - not_settings)
        self.assertGreater(len(names), 20)
        found = self.run_page(r'''
elements['prep-model'].value='m.gguf';const answer={plain:[(await start(false))[0].config,(await start(true))[0].config]};
for(const id of Object.keys(controls)){
 const node=elements[id],{type,options}=controls[id],before={value:node.value,checked:node.checked,files:node.files},changed={...before};
 if(type==='checkbox'){changed.checked=!node.checked;}else if(type==='file'){changed.files=[new File(['x'],'source.txt')];}
 else{changed.value=type==='number'?'3':options.find(option=>option!==node.value)||'changed';}
 answer[id]=[];for(const batch of [false,true]){Object.assign(node,changed);answer[id].push((await start(batch))[0].config);}
 Object.assign(node,before);
}
return answer;''')
        for name in names:
            with self.subTest(control=name):
                single, batch = (changed != plain for changed, plain in zip(found[name], found["plain"], strict=True))
                self.assertTrue(single, "A single start ignores this control")
                self.assertEqual(not self.controls[name]["one_book"], batch,
                                 "In batch mode, show the controls that count and only those")

    def test_without_a_model_the_page_sends_nothing(self):
        for value in ("", "  "):
            for batch in (False, True):
                with self.subTest(value=value, batch=batch):
                    answer = self.run_page(f'''
elements['prep-model'].value={json.dumps(value)};const first=await start({json.dumps(batch)});
const refused={{sent:first.length,feedback:[...feedback],opened:[...opened],files:elements['prep-batch-files'].files.length}};
elements['prep-model'].value='m.gguf';feedback.length=0;return {{...refused,next:(await start({json.dumps(batch)})).length,after:feedback}};''')
                    self.assertEqual({"sent": 0, "feedback": [["prep-model", "error.preparer.missing_model", NO_MODEL]],
                                      "opened": ["prep-model"], "files": 2, "next": 1, "after": []}, answer)

    def test_start_over_counts_for_one_accepted_batch(self):
        answer = self.run_page(r'''
elements['prep-model'].value='m.gguf';elements['prep-force'].checked=true;accept=false;const states=[];
for(const next of [false,true,true]){accept=next;const [{config}]=await start(true);states.push([config.force,elements['prep-force'].checked]);}
return states;''')
        self.assertEqual([[True, True], [True, False], [False, False]], answer)

    def test_batch_mode_hides_what_belongs_to_one_book(self):
        answer = self.run_page(r'''
const states=[];for(const batch of [true,false]){elements['prep-batch-mode'].checked=batch;context.togglePrepBatchMode();
 states.push([elements['prep-single-area'].style.display,elements['prep-batch-area'].style.display,hidden.map(node=>node.style.display)]);}
return states;''')
        self.assertEqual([["none", "block", ["none", "none"]], ["block", "none", ["", ""]]], answer)
        one_book = {name for name, control in self.controls.items() if control["one_book"]}
        self.assertEqual({"prep-audio-file", "prep-source-file", "prep-source-threshold", "prep-keep-unaligned",
                          "prep-source-start", "prep-source-start-text", "prep-no-auto-anchor", "prep-output"}, one_book)

    def test_the_refusal_is_the_same_text_on_the_page_and_the_server(self):
        source = (STATIC / "js/app-kishirika-preparer.js").read_text(encoding="utf-8")
        self.assertEqual([NO_MODEL], re.findall(r"'error\.preparer\.missing_model', '([^']+)'", source))
        for language in ("en", "zh-CN", "ja", "es-419"):
            catalog = json.loads((STATIC / f"i18n/ui.{language}.json").read_text(encoding="utf-8"))
            self.assertTrue(catalog.get("messages", catalog).get("error.preparer.missing_model"), language)


if __name__ == "__main__":
    unittest.main()
