"""Designed delivery clips for Designer clone voices (#2688 phase 2a).

Synthetic voices, text and audio only (Rule 27). The engine is a recording
stub that writes a short tone whose pitch follows the description and seed, so
a pinned seed reproduces bytes without a model. No GPU, model or listening
claim follows from these fixtures: they pin which voices may design a clip, that
the render goes through the Designer worker's GPU claim, how a frozen clip is
published, catalogued and bound, and the clip-file lifecycle.
"""
from contextlib import ExitStack, contextmanager
import copy
import errno
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
import uuid
import wave
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import audio_validation
import core
import delivery_clips
from core import AppError, handle_app_error
from delivery_clip_design import (get_delivery_design_description, get_design_availability, get_designed_row,
                                  get_validated_delivery_phrase, is_child_voice, is_delivery_clip_filename)
from delivery_clips import get_delivery_clip_problems
from json_depth import CONFIG_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH
from routers import lora as lora_routes
from routers import voice_design
from routers import voices as voice_routes
import pursena_lora_catalog
from tests import hypothesis_profile  # noqa: F401 - use the shared CI profile
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from speaker_traits import CHILD_AGE_GROUPS, UNANCHORED_AGES
from tests.test_delivery_clips import delivery_book
from tests.test_support import can_symlink, create_test_symlink_or_skip
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.refactor_patch_helpers import patch_target


SEED = 733
ROW_ID = "ada_1"
NEUTRAL = "designed_voices/ada_1.wav"
DESCRIPTION = "A calm synthetic narrator."
SAMPLE = "A plain synthetic sample."
WHISPER_DESCRIPTION = "A calm synthetic narrator, whispering softly."


def write_tone(path, description, seed):
    """A 0.2 s tone; its pitch follows (description, seed), so a pinned seed reproduces bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hz = 180 + int(hashlib.sha256(f"{description}|{seed}".encode()).hexdigest()[:4], 16) % 400
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * hz * i / 24000)))
                                    for i in range(4800)))


class RecordingEngine:
    def __init__(self, directory, language="English", garbage=False):
        self.directory = Path(directory)
        self._language = language
        self.garbage = garbage
        self.calls = []

    def generate_voice_design(self, description, sample_text, language=None, seed=-1, **kwargs):
        self.calls.append({"description": description, "sample_text": sample_text,
                           "language": language, "seed": seed})
        output = self.directory / f"preview_{uuid.uuid4().hex[:8]}.wav"
        if self.garbage:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"not a wave file")
        else:
            write_tone(output, description, seed)
        return str(output), 24000


def designed_row(**extra):
    return {"id": ROW_ID, "name": "Ada", "description": DESCRIPTION, "sample_text": SAMPLE,
            "filename": "ada_1.wav", "seed": SEED, "language": "English", **extra}


def designed_voice(**extra):
    return {"type": "clone", "ref_audio": NEUTRAL, "ref_text": SAMPLE, "seed": 41, **extra}


def listing(root):
    """The Designer folder's files, without file_lock's lock files."""
    return sorted(name for name in os.listdir(root / "designed_voices") if not name.endswith(".lock"))


class DesignBook:
    """A real book plus a Designer folder holding one seeded designed voice."""

    def __init__(self, stack, voices, speakers, rows, done):
        self.root, self.manager = stack.enter_context(delivery_book({}, speakers, done=done))
        self.designed = self.root / "designed_voices"
        self.manifest = self.designed / "manifest.json"
        self.config = Path(self.manager.voice_config_path)
        write_tone(self.designed / "ada_1.wav", DESCRIPTION, SEED)
        (self.designed / "previews").mkdir()
        (self.root / "scripts").mkdir()  # core creates it at import
        self.manifest.write_text(json.dumps(rows if rows is not None else [designed_row()]))
        self.config.write_text(json.dumps(voices))
        self.state = copy.deepcopy(core.process_state)
        for row in self.state.values():
            row["running"] = False
        for target, name, value in (
                (core, "process_state", self.state), (core, "_task_claims", {}), (core, "_gpu_leases", {}),
                (core, "DATA_DIR", str(self.root)), (core, "llm_is_on_this_gpu", lambda *a, **k: True),
                (core, "SCRIPTS_DIR", str(self.root / "scripts")),
                (core, "VOICE_LIBRARY_PATH", str(self.root / "voice_library.json")),
                # The clip-file sweep reads through the LoRA delete's reference snapshot.
                (pursena_lora_catalog, "VOICE_CONFIG_PATH", str(self.config)),
                (pursena_lora_catalog, "SCRIPTS_DIR", str(self.root / "scripts")),
                (pursena_lora_catalog, "VOICE_LIBRARY_PATH", str(self.root / "voice_library.json")),
                (voice_design, "DESIGNED_VOICES_DIR", str(self.designed)),
                (voice_design, "DESIGNED_VOICES_MANIFEST", str(self.manifest))):
            stack.enter_context(patch_target(target, name, value))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "DESIGNED_VOICES_DIR", str(self.designed)))
        self.engine = RecordingEngine(self.designed / "previews")
        stack.enter_context(patch.object(voice_design.project_manager, "get_engine",
                                         side_effect=lambda: self.engine))
        app = FastAPI()
        app.include_router(voice_routes.router)
        app.include_router(voice_design.router)
        app.add_exception_handler(AppError, handle_app_error)
        self.client = stack.enter_context(TestClient(app, raise_server_exceptions=False))
        self.token = voice_routes._ensure_voice_snapshot()["book_token"]
        stack.callback(self.release_claims)

    @staticmethod
    def release_claims():
        for name, owner in list(core._task_claims.items()):
            core.release_gpu_task_claim(name, owner["id"])

    def rows(self):
        return json.loads(self.manifest.read_text())

    def voices(self):
        return json.loads(self.config.read_text())

    def preview(self, clip="whisper", speaker="ALICE", **body):
        return self.client.post(f"/api/voices/{speaker}/delivery_clips/{clip}/preview",
                                json={"book_token": self.token, **body})

    def preview_file(self, clip="whisper", **body):
        response = self.preview(clip, **body)
        assert response.status_code == 200, response.text
        return response.json()["preview_file"]

    def freeze(self, preview_file, clip="whisper", speaker="ALICE", **body):
        return self.client.post(f"/api/voices/{speaker}/delivery_clips/{clip}/freeze",
                                json={"book_token": self.token, "preview_file": preview_file, **body})

    def delete(self, clip="whisper", speaker="ALICE", **params):
        return self.client.delete(f"/api/voices/{speaker}/delivery_clips/{clip}",
                                  params={"book_token": self.token, **params})


@contextmanager
def design_book(voices=None, speakers=("ALICE",) * 4, rows=None, done=False):
    with ExitStack() as stack:
        yield DesignBook(stack, {"ALICE": designed_voice()} if voices is None else voices,
                         list(speakers), rows, done)


def assignment(index, clip="whisper"):
    return {"from_index": index, "from_uid": f"u{index}", "clip": clip}


class DescriptionTests(unittest.TestCase):
    def test_description_builder_follows_the_w1_recipe(self):
        # Plan test 1.
        for description in ("A calm synthetic narrator.", "A calm synthetic narrator!",
                            "A calm synthetic narrator?", "A calm synthetic narrator",
                            "A calm synthetic narrator.   ", "A calm synthetic narrator \n"):
            with self.subTest(description=description):
                self.assertEqual(WHISPER_DESCRIPTION, get_delivery_design_description(description, "whisper"))
        self.assertEqual("A calm synthetic narrator, shouting angrily.",
                         get_delivery_design_description(DESCRIPTION, "shout"))
        self.assertEqual("A calm synthetic narrator, speaking in a soft, breathy whisper.",
                         get_delivery_design_description(DESCRIPTION, "whisper",
                                                         "speaking in a soft, breathy whisper"))
        # Only one final mark goes.
        self.assertEqual("Wait.., whispering softly.", get_delivery_design_description("Wait...", "whisper"))
        for phrase in ("", "   ", "x" * 201, "two\nlines", "two\rlines", "two lines", 5):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                get_validated_delivery_phrase(phrase)
        self.assertEqual("x" * 200, get_validated_delivery_phrase("x" * 200))

    def test_phrase_validation_refuses_at_the_route_before_any_render(self):
        with design_book() as book:
            for phrase in ("", "x" * 201, "two\nlines"):
                with self.subTest(phrase=phrase[:10]):
                    self.assertEqual(422, book.preview(phrase=phrase).status_code)
            self.assertEqual([], book.engine.calls)


class AvailabilityTests(unittest.TestCase):
    def test_child_age_groups_are_their_own_constant(self):
        self.assertEqual(("infant", "toddler", "young_child", "child"), CHILD_AGE_GROUPS)
        self.assertEqual(set(UNANCHORED_AGES), set(CHILD_AGE_GROUPS))  # same values, separate names

    def test_availability_reasons(self):
        resolve = lambda value: os.path.normpath(value)
        voice = designed_voice()
        cases = {
            "not_clone": ({"type": "custom", "voice": "Ryan"}, designed_row()),
            "not_designed": (voice, None),
            "seed_unknown": (voice, {k: v for k, v in designed_row().items() if k != "seed"}),
        }
        for reason, (subject, row) in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual((False, reason), get_design_availability(subject, row, max_seed=2**64 - 1))
        for seed in (-1, True, 2**64, "733", 7.0):
            with self.subTest(seed=seed):
                self.assertEqual((False, "seed_unknown"),
                                 get_design_availability(voice, designed_row(seed=seed), max_seed=2**64 - 1))
        for change in ({"description": ""}, {"sample_text": "  "}, {"id": "../x"}, {"id": ""}, {"language": 3}):
            with self.subTest(change=change):
                self.assertEqual((False, "design_incomplete"),
                                 get_design_availability(voice, designed_row(**change), max_seed=2**64 - 1))
        for seed in (0, SEED, 2**64 - 1):
            self.assertEqual((True, None), get_design_availability(voice, designed_row(seed=seed),
                                                                   max_seed=2**64 - 1))
        self.assertEqual(designed_row(), get_designed_row(voice, [designed_row(id="b", filename="b.wav"),
                                                                 designed_row()], resolve))
        self.assertIsNone(get_designed_row({"type": "clone", "ref_audio": "clone_voices/ada_1.wav"},
                                           [designed_row()], resolve))

    def test_preview_refuses_voices_that_cannot_design_a_clip_without_rendering(self):
        # Plan test 2.
        with tempfile.TemporaryDirectory() as outside:
            manual = os.path.join(outside, "ada_1.wav")
            write_tone(manual, DESCRIPTION, SEED)
            cases = (
                ("custom voice", {"type": "custom", "voice": "Ryan"}, None, "error.voice.delivery_clip_not_clone"),
                ("clone upload", designed_voice(ref_audio="clone_voices/ada_1.wav"), None,
                 "error.voice.delivery_clip_not_designed"),
                ("manual absolute path", designed_voice(ref_audio=manual), None,
                 "error.voice.delivery_clip_not_designed"),
                ("no seed", designed_voice(), {k: v for k, v in designed_row().items() if k != "seed"},
                 "error.voice.delivery_clip_seed_unknown"),
                ("random seed", designed_voice(), designed_row(seed=-1), "error.voice.delivery_clip_seed_unknown"),
                ("no sample text", designed_voice(), designed_row(sample_text=""),
                 "error.voice.delivery_clip_design_incomplete"),
            )
            for label, voice, row, key in cases:
                with self.subTest(label), design_book({"ALICE": voice}, rows=[row or designed_row()]) as book:
                    response = book.preview()
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual(key, response.json()["message_key"])
                    self.assertEqual([], book.engine.calls)
                    self.assertNotIn("voice_design", core._task_claims)
                    for clip in ("whisper", "shout"):
                        self.assertEqual(key, book.freeze("x.wav", clip).json()["message_key"])

    def test_book_token_and_version_are_checked_before_rendering(self):
        with design_book() as book:
            response = book.client.post("/api/voices/ALICE/delivery_clips/whisper/preview",
                                        json={"book_token": "f" * 64})
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("safety.voice.book_changed_before_save", response.json()["message_key"])
            response = book.preview(version_id="missing")
            self.assertEqual(404, response.status_code, response.text)
            self.assertEqual("error.voice.version_not_found", response.json()["message_key"])
            self.assertEqual(404, book.preview(speaker="NOBODY").status_code)
            self.assertEqual(422, book.preview("sigh").status_code)
            self.assertEqual([], book.engine.calls)


class ChildGuardTests(unittest.TestCase):
    def test_child_shout_needs_confirmation(self):
        # Plan test 3: (age source, clip, confirm) -> expected status.
        child_entry = {"ALICE": designed_voice(age_group="child")}
        toddler_version = {"ALICE": designed_voice(versions={"young": designed_voice(
            reference_age_group="toddler", age_group="adult")})}
        # A mood or gender state of a child voice has no age_group of its own; it keeps the child's.
        ageless_state = {"ALICE": designed_voice(age_group="child", versions={"upset": designed_voice()})}
        cases = []
        for label, voices, rows, version in (
                ("entry age_group child", child_entry, None, None),
                ("version reference_age_group toddler", toddler_version, None, "young"),
                ("row age_group young_child", None, [designed_row(age_group="young_child")], None),
                ("ageless state of a child entry", ageless_state, None, "upset")):
            cases += [(label, voices, rows, version, "shout", False, 422),
                      (label, voices, rows, version, "shout", True, 200),
                      (label, voices, rows, version, "whisper", False, 200)]
        for age in ("teen", "unknown", "adult"):
            cases.append((f"entry {age}", {"ALICE": designed_voice(age_group=age)}, None, None, "shout", False, 200))
        # A state with an age of its own uses it (a time skip past childhood).
        grown_state = {"ALICE": designed_voice(age_group="child", versions={"grown": designed_voice(age_group="adult")})}
        cases.append(("adult state of a child entry", grown_state, None, "grown", "shout", False, 200))
        # Score-2 N-A: an "unknown" age is no age of its own, so the state keeps the child's.
        unknown_state = {"ALICE": designed_voice(age_group="child", versions={"upset": designed_voice(age_group="unknown")})}
        cases += [("unknown state of a child entry", unknown_state, None, "upset", "shout", False, 422),
                  ("unknown state of a child entry", unknown_state, None, "upset", "shout", True, 200)]
        for label, voices, rows, version, clip, confirm, status in cases:
            with self.subTest(label, clip=clip, confirm=confirm), design_book(voices, rows=rows) as book:
                body = {"confirm_child_shout": confirm, **({"version_id": version} if version else {})}
                response = book.preview(clip, **body)
                self.assertEqual(status, response.status_code, response.text)
                if status == 422:
                    self.assertEqual("error.voice.delivery_clip_child_shout_unconfirmed",
                                     response.json()["message_key"])
                    self.assertEqual([], book.engine.calls)
                    response = book.freeze("x.wav", clip, **body)
                    self.assertEqual("error.voice.delivery_clip_child_shout_unconfirmed",
                                     response.json()["message_key"])
                else:
                    self.assertEqual(1, len(book.engine.calls))

    def test_an_adult_voice_with_a_child_state_is_guarded_for_that_state_only(self):
        voices = {"ALICE": designed_voice(age_group="adult", versions={"kid": designed_voice(age_group="child")})}
        with design_book(voices) as book:
            self.assertEqual(200, book.preview("shout").status_code)
            response = book.preview("shout", version_id="kid")
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_child_shout_unconfirmed", response.json()["message_key"])
        self.assertFalse(is_child_voice({"age_group": "teen"}, {"reference_age_group": "unknown"}, {}))
        self.assertTrue(is_child_voice({}, {"reference_age_group": "Young Child"}, None))
        self.assertTrue(is_child_voice({}, {"age_group": "child"}, None))
        self.assertFalse(is_child_voice({"age_group": "adult"}, {"age_group": "child"}, None))
        self.assertTrue(is_child_voice({"age_group": "unknown"}, {"age_group": "child"}, None))
        self.assertTrue(is_child_voice({"age_group": " Unknown "}, {"age_group": "toddler"}, None))
        self.assertFalse(is_child_voice({"age_group": "unknown"}, {"age_group": "unknown"}, None))


class PreviewAdmissionTests(unittest.TestCase):
    def test_the_render_takes_the_designer_gpu_claim(self):
        # Plan test 4 and the brief's lock check.
        with design_book() as book:
            files = listing(book.root)
            owner = core.claim_gpu_task("audio")
            try:
                response = book.preview()
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual("error.task.gpu_busy", response.json()["message_key"])
                self.assertEqual([], book.engine.calls)
            finally:
                core.release_gpu_task_claim("audio", owner)
            owner = core.claim_gpu_task("voice_design")
            try:
                response = book.preview()
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual("error.task.already_running", response.json()["message_key"])
                self.assertEqual([], book.engine.calls)
            finally:
                core.release_gpu_task_claim("voice_design", owner)
            response = book.preview()
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([{"description": WHISPER_DESCRIPTION, "sample_text": SAMPLE, "language": "English",
                               "seed": SEED}], book.engine.calls)
            body = response.json()
            self.assertEqual({"audio_url": f"/designed_voices/previews/{body['preview_file']}",
                              "preview_file": body["preview_file"], "description": WHISPER_DESCRIPTION,
                              "seed": SEED, "language": "English", "clip": "whisper"}, body)
            receipt = voice_design._load_preview_receipt(body["preview_file"])
            self.assertEqual((SEED, "English", WHISPER_DESCRIPTION, SAMPLE),
                             (receipt["seed"], receipt["language"], receipt["description"], receipt["sample_text"]))
            self.assertNotIn("voice_design", core._task_claims)
            self.assertFalse(book.state["voice_design"]["running"])
            self.assertEqual(files, listing(book.root))  # a preview publishes nothing

    def test_a_row_without_language_lets_the_engine_choose_and_records_it(self):
        with design_book(rows=[{k: v for k, v in designed_row().items() if k != "language"}]) as book:
            book.engine._language = "Chinese"
            response = book.preview()
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual("Chinese", response.json()["language"])
            preview = response.json()["preview_file"]
            self.assertIsNone(book.engine.calls[0]["language"])
            self.assertEqual(200, book.freeze(preview).status_code)
            self.assertEqual("Chinese", book.rows()[0]["delivery_clips"]["whisper"]["language"])

    def test_preview_response_reports_dispatched_language_instead_of_neutral_voice_language(self):
        cases = (
            ("neutral-english-dispatched-spanish", "English", "Spanish"),
            ("neutral-none-dispatched-auto", None, "Auto"),
            ("neutral-english-dispatched-none", "English", None),
        )
        for label, neutral_language, dispatched_language in cases:
            row = designed_row() if neutral_language is not None else {k: v for k, v in designed_row().items() if k != "language"}
            if neutral_language is not None:
                row["language"] = neutral_language
            with self.subTest(case=label), design_book(rows=[row]) as book:
                def fake_external(engine, *, description, sample_text, language, language_hint, seed, previews_dir,
                                  _dispatched=dispatched_language, _previews=book.designed / "previews"):
                    output = _previews / f"preview_{uuid.uuid4().hex[:8]}.wav"
                    write_tone(output, description, seed)
                    return str(output), _dispatched

                with patch("external_tts_design.is_external_design_engine", return_value=True), \
                        patch("external_tts_design.generate_external_design", side_effect=fake_external):
                    response = book.preview()
                self.assertEqual(200, response.status_code, response.text)
                body = response.json()
                self.assertEqual(dispatched_language, body["language"])
                receipt = voice_design._load_preview_receipt(body["preview_file"])
                self.assertEqual(dispatched_language, receipt["language"])

    def test_external_preview_local_os_errors_return_local_500_without_leaking_paths(self):
        from tests.test_external_design_preview import FakeClient, FakeExternalEngine, make_report
        with design_book() as book:
            audio_src = book.root / "src.wav"
            write_tone(audio_src, "Synthetic tone", 7)
            secret_path = str(book.root / "private-delivery.wav")
            real_makedirs = os.makedirs
            previews_dir = os.path.normpath(str(book.designed / "previews"))

            def fail_previews_makedirs(error):
                def _makedirs(path, *args, **kwargs):
                    if os.path.normpath(os.fspath(path)) == previews_dir:
                        raise error
                    return real_makedirs(path, *args, **kwargs)
                return _makedirs

            for label, target in (
                ("makedirs", "external_tts_design.os.makedirs"),
                ("sf-write", "soundfile.write"),
                ("os-replace", "external_tts_design.os.replace"),
            ):
                eacces = PermissionError(errno.EACCES, "denied", secret_path)
                enospc = OSError(errno.ENOSPC, "fixture disk full")
                if label == "makedirs":
                    eacces = fail_previews_makedirs(eacces)
                    enospc = fail_previews_makedirs(enospc)
                with self.subTest(case=label):
                    engine = FakeExternalEngine(FakeClient(make_report(), str(audio_src)))
                    with patch.object(voice_design.project_manager, "get_engine", return_value=engine), \
                            patch(target, side_effect=eacces):
                        response = book.preview()
                    self.assertEqual(500, response.status_code, response.text)
                    body = response.json()
                    self.assertNotEqual("error.voice.design.external_failed", body.get("message_key"))
                    self.assertNotIn("External", body["detail"])
                    self.assertNotIn("TTS server", body["detail"])
                    self.assertNotIn("private-delivery.wav", response.text)
                    self.assertNotIn(str(book.root), response.text)
                with self.subTest(case=label + "-enospc"):
                    engine = FakeExternalEngine(FakeClient(make_report(), str(audio_src)))
                    with patch.object(voice_design.project_manager, "get_engine", return_value=engine), \
                            patch(target, side_effect=enospc):
                        response = book.preview()
                    self.assertEqual(507, response.status_code, response.text)
                    self.assertEqual("error.voice.disk_full", response.json()["message_key"])


class VoiceStorageTests(unittest.TestCase):
    def assert_manifest_conflict(self, response):
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual({"detail": "Voice manifest is unreadable or corrupt; repair it before making changes."},
                         response.json())

    def test_an_invalid_sibling_row_allows_preview_but_blocks_freeze(self):
        with design_book(rows=[designed_row(), {"duration_s": math.nan}]) as book:
            before = book.manifest.read_bytes(), book.config.read_bytes()
            self.assert_manifest_conflict(book.freeze(book.preview_file()))
            self.assertEqual(before, (book.manifest.read_bytes(), book.config.read_bytes()))

    def test_freeze_refuses_a_manifest_that_changed_after_staging(self):
        cases = {"nonfinite": json.dumps([designed_row(duration_s=math.nan)]).encode(),
                 "deep": b'[{"extra":' + b"[" * 200 + b"0" + b"]" * 200 + b"}]"}
        if can_symlink():
            cases["symlink"] = json.dumps([designed_row()]).encode()
        for fault, raw in cases.items():
            with self.subTest(fault=fault), design_book() as book:
                self.assert_conflict_after_staging(book, raw, symlink=fault == "symlink")

    def assert_conflict_after_staging(self, book, raw, *, symlink):
        preview = book.preview_file()
        before = book.config.read_bytes(), listing(book.root)
        target = book.root / "outside.json" if symlink else book.manifest
        validate = audio_validation.validate_generated_audio

        def change_manifest(*args, **kwargs):
            result = validate(*args, **kwargs)
            target.write_bytes(raw)
            if symlink:
                book.manifest.unlink()
                book.manifest.symlink_to(target)
            return result

        with patch.object(audio_validation, "validate_generated_audio", side_effect=change_manifest):
            response = book.freeze(preview)
        self.assert_manifest_conflict(response)
        self.assertEqual(raw, target.read_bytes())
        if symlink:
            self.assertEqual(target, book.manifest.readlink())
        self.assertEqual(before, (book.config.read_bytes(), listing(book.root)))

    @given(depth=st.integers(min_value=STATE_MAX_JSON_DEPTH, max_value=1500))
    @example(depth=STATE_MAX_JSON_DEPTH)
    @example(depth=STATE_MAX_JSON_DEPTH + 1)
    @example(depth=200)
    @example(depth=CONFIG_MAX_JSON_DEPTH + 1)
    def test_freeze_checks_manifest_depth_before_staging(self, depth):
        with design_book() as book:
            preview = book.preview_file()
            # The outer list and the second row account for two levels.
            nested = "[" * (depth - 2) + "0" + "]" * (depth - 2)
            raw = ('[' + json.dumps(designed_row()) + ',{"extra":' + nested + '}]').encode()
            book.manifest.write_bytes(raw)
            before = book.config.read_bytes(), listing(book.root)
            if depth == STATE_MAX_JSON_DEPTH:
                response = book.freeze(preview)
                self.assertEqual(200, response.status_code, response.text)
                self.assertIn("whisper", book.rows()[0]["delivery_clips"])
            else:
                with patch_family(VOICE_ROUTE_MODULES, "_stage_delivery_clip") as stage:
                    self.assert_manifest_conflict(book.freeze(preview))
                stage.assert_not_called()
                self.assertEqual(raw, book.manifest.read_bytes())
                self.assertEqual(before, (book.config.read_bytes(), listing(book.root)))

    def test_delete_preserves_the_design_when_manifest_publication_fails(self):
        with design_book() as book:
            wav = book.root / NEUTRAL
            before = book.manifest.read_bytes(), wav.read_bytes()
            for method, error, status, key in (
                    ("file_lock", TimeoutError("private path"), 409, "error.voice.design.busy"),
                    ("_save_manifest", OSError(errno.ENOSPC, "private path"), 507, "error.voice.disk_full")):
                with self.subTest(method=method), patch.object(voice_design, method, side_effect=error):
                    response = book.client.delete(f"/api/voice_design/{ROW_ID}")
                    self.assertEqual(before, (book.manifest.read_bytes(), wav.read_bytes()))
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual(key, response.json()["message_key"])
                    self.assertNotIn("private path", response.text)

    def test_failed_receipt_removes_only_the_new_preview(self):
        with design_book() as book:
            kept = book.engine.directory / book.preview_file()
            before = kept.read_bytes()
            for action in (book.preview, lambda: book.client.post("/api/voice_design/preview", json={
                    "description": DESCRIPTION, "sample_text": SAMPLE})):
                for method, error, status, key in (
                        ("file_lock", TimeoutError("private path"), 409, "error.voice.design.busy"),
                        ("atomic_json_write", OSError(errno.ENOSPC, "private path"), 507, "error.voice.disk_full")):
                    with self.subTest(action=action, method=method), patch.object(voice_design, method, side_effect=error):
                        response = action()
                        self.assertEqual(status, response.status_code, response.text)
                        self.assertEqual(key, response.json()["message_key"])
                        self.assertNotIn("private path", response.text)
                        self.assertEqual([kept], list(book.engine.directory.iterdir()))
                        self.assertEqual(before, kept.read_bytes())
                        self.assertNotIn("voice_design", core._task_claims)

    def test_book_busy_uses_the_fault_detail_and_key(self):
        import book_state_transaction as books
        fault = SimpleNamespace(status_code=409, detail="Synthetic retry.", key="error.synthetic.retry", values={})
        with design_book() as book, patch.object(books, "get_book_fault_response", return_value=fault), \
                patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", side_effect=TimeoutError("private path")):
            response = book.preview()
            self.assertEqual(409, response.status_code)
            self.assertEqual({"detail": fault.detail, "message_key": fault.key}, response.json())

    def test_config_writes_report_busy_and_full_without_publishing(self):
        import voice_config_store
        from book_state_transaction import BOOK_STATE_BUSY_DETAIL
        with design_book({"ALICE": {"type": "custom", "voice": "Ryan"}}) as book:
            before = book.config.read_bytes()
            guards = {"book_token": book.token, "revision": voice_routes._ensure_voice_snapshot()["revision"]}
            voices = {"ALICE": {"type": "custom", "voice": "Serena"}}
            suggestion = {"adapter_id": "synthetic", "book_id": "book"}
            cases = (
                ("/api/save_voice_config", voices, guards),
                ("/api/voice_config/save", {"voices": voices, **guards}, {}),
                ("/api/voice_config/seed_unseeded", guards, {}),
                ("/api/suggest_voices/apply", {"character": "ALICE", "suggestion": suggestion}, {}),
                ("/api/suggest_voices/apply_bulk", {"suggestions": {"ALICE": suggestion}}, {}),
                ("/api/persona/recover", {"speaker": "ALICE", "persona_json": json.dumps({
                    "description": DESCRIPTION, "ref_text": SAMPLE})}, {}),
            )
            for url, body, params in cases:
                for module, method, error, status, key in (
                        (voice_routes, "ensure_book_state", TimeoutError("private path"), 409, "error.book.busy"),
                        (voice_config_store, "atomic_json_write", OSError(errno.ENOSPC, "private path"),
                         507, "error.voice.disk_full")):
                    with self.subTest(url=url, method=method), ExitStack() as stack:
                        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates",
                                                         return_value=[{"adapter_id": "synthetic", "type": "lora"}]))
                        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={"ALICE": 4}))
                        failed = stack.enter_context(
                            patch_family(VOICE_ROUTE_MODULES, method, side_effect=error)
                            if module is voice_routes else patch.object(module, method, side_effect=error)
                        )
                        response = book.client.post(url, json=body, params=params)
                        self.assertTrue(failed.called, response.text)
                        self.assertEqual(status, response.status_code, response.text)
                        self.assertEqual(key, response.json()["message_key"])
                        if status == 409:
                            self.assertEqual(BOOK_STATE_BUSY_DETAIL, response.json()["detail"])
                        self.assertNotIn("private path", response.text)
                        self.assertEqual(before, book.config.read_bytes())

    def test_read_worker_timeouts_return_the_same_key_as_lock_entry(self):
        from book_state_transaction import BOOK_STATE_BUSY_DETAIL
        with design_book() as book:
            guards = {"book_token": book.token, "revision": voice_routes._ensure_voice_snapshot()["revision"]}
            for method, action in (
                    ("_ensure_voice_snapshot", lambda: book.client.get("/api/voice_config/snapshot")),
                    ("_ensure_single_voice_preview", lambda: book.client.post(
                        "/api/voice_config/single-voice-preview", json={"source_speaker": "ALICE", **guards}))):
                with self.subTest(method=method), patch.object(voice_routes, method, side_effect=TimeoutError("private")):
                    response = action()
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual({"detail": BOOK_STATE_BUSY_DETAIL, "message_key": "error.book.busy"},
                                     response.json())

    def test_state_design_and_suggestion_admission_report_busy(self):
        with design_book() as book, patch_family(VOICE_ROUTE_MODULES, "ensure_book_state",
                                                 side_effect=TimeoutError("private path")):
            for response in (book.client.get("/api/voices/ALICE/design_lines",
                                              params={"version_id": "state", "book_token": book.token}),
                             book.client.post("/api/suggest_voices", json={})):
                with self.subTest(url=response.url):
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual("error.book.busy", response.json()["message_key"])


    def test_book_timeout_is_retryable_before_preview_or_voice_mutation(self):
        from book_state_transaction import BOOK_STATE_BUSY_DETAIL
        with design_book() as book:
            preview = book.preview_file()
            original = book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)
            with patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", side_effect=TimeoutError("private path")):
                for action in (book.preview, lambda: book.freeze(preview), book.delete,
                               lambda: book.client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                                   "book_token": book.token, "ref_audio": NEUTRAL, "ref_text": SAMPLE})):
                    with self.subTest(action=action):
                        response = action()
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertEqual({"detail": BOOK_STATE_BUSY_DETAIL, "message_key": "error.book.busy"},
                                         response.json())
            self.assertEqual(1, len(book.engine.calls))
            self.assertEqual(original, (book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)))

    def test_freeze_reports_manifest_timeout_and_full_disk_after_cleanup(self):
        import voice_manifest
        with design_book() as book:
            preview = book.preview_file()
            original = book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)
            for target, method, error, status, key in (
                    (voice_routes, "file_lock", TimeoutError(), 409, "error.voice.design.busy"),
                    (voice_manifest, "get_bounded_asset_file_info", TimeoutError(), 409, "error.voice.design.busy"),
                    (voice_manifest, "get_bounded_asset_file_info", OSError(errno.ENOSPC, "private path"), 507, "error.voice.disk_full"),
                    (delivery_clips, "get_voice_asset_sha256", TimeoutError(), 409, "error.voice.design.busy"),
                    (voice_routes, "_save_manifest", OSError(errno.ENOSPC, "private path"), 507, "error.voice.disk_full"),
                    (voice_routes.shutil, "copy2", OSError(errno.ENOSPC, "private path"), 507, "error.voice.disk_full")):
                with self.subTest(method=method), patch_family(VOICE_ROUTE_MODULES, method, side_effect=error) if target is voice_routes and method in {"file_lock", "_save_manifest"} else patch.object(target, method, side_effect=error):
                    response = book.freeze(preview)
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual(key, response.json()["message_key"])
                    self.assertNotIn("private path", response.text)
                    self.assertEqual(original, (book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)))


class FreezeTests(unittest.TestCase):
    def test_freeze_publishes_catalogues_and_binds_the_preview(self):
        # Plan test 5.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices, done=True) as book:
            preview = book.preview_file()
            preview_bytes = (book.designed / "previews" / preview).read_bytes()
            sha = hashlib.sha256(preview_bytes).hexdigest()
            neutral_sha = hashlib.sha256((book.designed / "ada_1.wav").read_bytes()).hexdigest()
            before = book.manager.load_chunks()
            response = book.freeze(preview)
            self.assertEqual(200, response.status_code, response.text)
            name = f"ada_1__whisper__{sha[:12]}.wav"
            self.assertEqual(preview_bytes, (book.designed / name).read_bytes())
            self.assertEqual({"filename": name, "description": WHISPER_DESCRIPTION, "phrase": "whispering softly",
                              "seed": SEED, "language": "English", "sha256": sha, "for_sha256": neutral_sha},
                             book.rows()[0]["delivery_clips"]["whisper"])
            record = book.voices()["ALICE"]["delivery_clips"]["whisper"]
            self.assertEqual({"ref_audio": "designed_voices/" + name, "ref_text": SAMPLE, "sha256": sha,
                              "for_ref_audio": NEUTRAL, "for_ref_sha256": neutral_sha, "source": "design",
                              "design_row": ROW_ID, "design_description": WHISPER_DESCRIPTION,
                              "design_seed": SEED}, record)
            self.assertEqual({"status": "saved", "speaker": "ALICE", "clip": "whisper",
                              "delivery_clips": {"whisper": record}},
                             {k: v for k, v in response.json().items() if k != "revision"})
            after = book.manager.load_chunks()
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), after))
            self.assertEqual([1], [i for i in range(4) if after[i] != before[i]])
            self.assertEqual("pending", after[1]["status"])

    def test_a_version_freezes_against_its_own_reference(self):
        voices = {"ALICE": {"type": "custom", "voice": "Ryan",
                            "versions": {"designed": designed_voice(age_group="adult")}}}
        with design_book(voices) as book:
            self.assertEqual("error.voice.delivery_clip_not_clone", book.preview()
                             .json()["message_key"])
            preview = book.preview_file(version_id="designed")
            response = book.freeze(preview, version_id="designed")
            self.assertEqual(200, response.status_code, response.text)
            saved = book.voices()["ALICE"]
            self.assertNotIn("delivery_clips", saved)
            self.assertEqual("design", saved["versions"]["designed"]["delivery_clips"]["whisper"]["source"])

    def test_freeze_refusals_leave_no_file_and_no_record(self):
        # Plan test 6: one case per freeze refusal in section 2.4.
        def no_receipt(book):
            write_tone(book.designed / "previews" / "legacy.wav", WHISPER_DESCRIPTION, SEED)
            return "legacy.wav", {}
        def other_phrase(book):
            return book.preview_file(phrase="murmuring"), {}
        def other_seed(book):
            preview = book.preview_file()
            book.manifest.write_text(json.dumps([designed_row(seed=SEED + 1)]))
            return preview, {}
        def other_language(book):
            preview = book.preview_file()
            voice_design._write_preview_receipt(preview, book.designed / "previews" / preview, seed=SEED,
                                                language="Chinese", description=WHISPER_DESCRIPTION,
                                                sample_text=SAMPLE)
            return preview, {}
        def changed_bytes(book):
            preview = book.preview_file()
            write_tone(book.designed / "previews" / preview, "other", 1)
            return preview, {}
        def missing_preview(book):
            preview = book.preview_file()
            (book.designed / "previews" / preview).unlink()
            return preview, {}
        def unusable_audio(book):
            book.engine.garbage = True
            return book.preview_file(), {}
        def edit_row_after_staging(book, **change):
            # The row is edited after the preview's checks, before the catalogue write.
            preview = book.preview_file()
            real = audio_validation.validate_generated_audio
            def validate(*args, **kwargs):
                result = real(*args, **kwargs)
                book.manifest.write_text(json.dumps([designed_row(**change)]))
                return result
            return preview, {"patch": patch.object(audio_validation, "validate_generated_audio", side_effect=validate)}
        def edited_row(book):
            return edit_row_after_staging(book, sample_text="An edited synthetic sample.")
        def edited_language(book):
            return edit_row_after_staging(book, language="Chinese")
        def deleted_row(book):
            # Score-2 N-D (S05): the row is deleted, not edited, before the catalogue write.
            preview = book.preview_file()
            real = audio_validation.validate_generated_audio
            def validate(*args, **kwargs):
                result = real(*args, **kwargs)
                book.manifest.write_text("[]")
                return result
            return preview, {"patch": patch.object(audio_validation, "validate_generated_audio", side_effect=validate)}
        def name_taken(book):
            preview = book.preview_file()
            sha = hashlib.sha256((book.designed / "previews" / preview).read_bytes()).hexdigest()
            (book.designed / f"ada_1__whisper__{sha[:12]}.wav").write_bytes(b"other bytes")
            return preview, {}
        def manifest_save_fails(book):
            return book.preview_file(), {"patch": patch_family(VOICE_ROUTE_MODULES, "_save_manifest",
                                                               side_effect=OSError("synthetic write failure"))}
        cases = (
            (no_receipt, 400, "error.voice.design.seed_unverified"),
            (other_phrase, 400, "error.voice.design.inputs_changed"),
            (other_seed, 400, "error.voice.design.seed_mismatch"),
            (other_language, 409, "error.voice.delivery_clip_language_changed"),
            (changed_bytes, 400, "error.voice.design.preview_changed"),
            (missing_preview, 404, "error.voice.delivery_clip_preview_missing"),
            (unusable_audio, 422, "error.voice.delivery_clip_audio_invalid"),
            (edited_row, 409, "error.voice.delivery_clip_design_changed"),
            (edited_language, 409, "error.voice.delivery_clip_design_changed"),
            (deleted_row, 409, "error.voice.delivery_clip_design_changed"),
            (name_taken, 409, "error.voice.delivery_clip_name_taken"),
            (manifest_save_fails, 500, None),
        )
        for setup, status, key in cases:
            with self.subTest(setup.__name__), design_book() as book, ExitStack() as stack:
                preview, extra = setup(book)
                files, rows, voices = listing(book.root), book.manifest.read_bytes(), book.config.read_bytes()
                if "patch" in extra:
                    stack.enter_context(extra["patch"])
                response = book.freeze(preview)
                self.assertEqual(status, response.status_code, response.text)
                if key is not None:
                    self.assertEqual(key, response.json()["message_key"])
                self.assertEqual(files, listing(book.root))
                if setup not in (edited_row, edited_language, deleted_row):
                    self.assertEqual(rows, book.manifest.read_bytes())
                self.assertFalse(any("delivery_clips" in row for row in json.loads(book.manifest.read_text())))
                self.assertEqual(voices, book.config.read_bytes())

    def test_a_clip_file_is_never_overwritten(self):
        # Plan test 7 (#2703 item 4).
        with design_book() as book:
            first_preview = book.preview_file()
            self.assertEqual(200, book.freeze(first_preview).status_code)
            first = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            first_bytes, first_mtime = first.read_bytes(), first.stat().st_mtime_ns
            second_preview = book.preview_file(phrase="murmuring")
            response = book.freeze(second_preview, phrase="murmuring")
            self.assertEqual(200, response.status_code, response.text)
            second = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            self.assertNotEqual(first, second)
            self.assertEqual((first_bytes, first_mtime), (first.read_bytes(), first.stat().st_mtime_ns))
            self.assertEqual("designed_voices/" + second.name,
                             book.voices()["ALICE"]["delivery_clips"]["whisper"]["ref_audio"])
            # The same preview frozen again reuses its own file.
            self.assertEqual(200, book.freeze(first_preview).status_code)
            self.assertEqual((first_bytes, first_mtime), (first.read_bytes(), first.stat().st_mtime_ns))
            self.assertEqual(first.name, book.rows()[0]["delivery_clips"]["whisper"]["filename"])
            # A different file under the next clip's name is refused, not replaced.
            third_preview = book.preview_file(phrase="breathing")
            sha = hashlib.sha256((book.designed / "previews" / third_preview).read_bytes()).hexdigest()
            taken = book.designed / f"ada_1__whisper__{sha[:12]}.wav"
            taken.write_bytes(b"other bytes")
            response = book.freeze(third_preview, phrase="breathing")
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(b"other bytes", taken.read_bytes())

    def test_freeze_names_a_reference_that_the_reader_refuses(self):
        cases = ["missing", "too large"]
        if can_symlink():
            cases.append("link")
        for label in cases:
            with self.subTest(label), design_book() as book:
                preview = book.preview_file()
                reference = book.designed / "ada_1.wav"
                size = reference.stat().st_size
                if label == "missing":
                    reference.unlink()
                elif label == "link":
                    target = reference.rename(book.designed / "other.wav")
                    reference.symlink_to(target)
                else:  # Only the reference crosses the limit. The preview still fits.
                    with reference.open("ab") as audio:
                        audio.write(b"x")
                before = book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)
                with patch("voice_manifest.MAX_VOICE_ASSET_BYTES", size), \
                        patch_family(VOICE_ROUTE_MODULES, "_publish_delivery_clip", wraps=voice_routes._publish_delivery_clip) as publish:
                    response = book.freeze(preview)
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual("error.voice.delivery_clip_reference_unreadable", response.json()["message_key"])
                publish.assert_not_called()
                self.assertEqual(before, (book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)))

    def test_freeze_checks_preview_size_before_decoding_or_saving(self):
        with design_book() as book:
            preview = book.preview_file()
            path = book.designed / "previews" / preview
            reference = book.designed / "ada_1.wav"
            with wave.open(str(reference), "wb") as audio:
                audio.setparams((1, 2, 24000, 0, "NONE", ""))
                audio.writeframes(b"\x00\x10" * 1200)
            size = path.stat().st_size
            self.assertLess(reference.stat().st_size, size)
            before = book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)
            copy_preview = voice_routes.shutil.copy2

            def copy_grown_preview(source, staging):
                copied = copy_preview(source, staging)
                with Path(staging).open("ab") as audio:
                    audio.write(b"x")
                return copied

            with patch.object(audio_validation, "validate_generated_audio",
                              wraps=audio_validation.validate_generated_audio) as decode, \
                    patch.object(voice_design, "_verify_staged_preview", wraps=voice_design._verify_staged_preview) as verify:
                with patch("voice_manifest.MAX_VOICE_ASSET_BYTES", size - 1), \
                        patch.object(voice_routes.shutil, "copy2", wraps=copy_preview) as copy:
                    refused = book.freeze(preview)
                self.assertEqual(422, refused.status_code, refused.text)
                self.assertEqual("error.voice.delivery_clip_unreadable", refused.json()["message_key"])
                copy.assert_not_called()
                verify.assert_not_called()
                decode.assert_not_called()
                self.assertEqual(before, (book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)))
                with patch("voice_manifest.MAX_VOICE_ASSET_BYTES", size):
                    with patch.object(voice_routes.shutil, "copy2", side_effect=copy_grown_preview):
                        refused = book.freeze(preview)
                    self.assertEqual(422, refused.status_code, refused.text)
                    self.assertEqual("error.voice.delivery_clip_unreadable", refused.json()["message_key"])
                    verify.assert_not_called()
                    decode.assert_not_called()
                    self.assertEqual(before, (book.config.read_bytes(), book.manifest.read_bytes(), listing(book.root)))
                    accepted = book.freeze(preview)
                self.assertEqual(200, accepted.status_code, accepted.text)
                verify.assert_called_once()
                decode.assert_called_once()

    def test_two_freezes_of_one_preview_publish_one_file(self):
        # Score-1 L1: both freezes are staged, then both look for the clip file
        # before either has written it. Neither may write over the other's file.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices) as book:
            preview = book.preview_file()
            staged, checked = threading.Barrier(2), threading.Barrier(2)
            real_validate, real_lexists = audio_validation.validate_generated_audio, os.path.lexists
            writes = []
            def is_clip(path):
                return "__whisper__" in os.fspath(path) and not os.fspath(path).endswith(".tmp")
            def meet(barrier):
                try:
                    barrier.wait(timeout=5)
                except threading.BrokenBarrierError:
                    pass
            def validate(*args, **kwargs):
                result = real_validate(*args, **kwargs)
                meet(staged)
                return result
            def lexists(path):
                result = real_lexists(path)
                if is_clip(path):
                    meet(checked)
                return result
            def spy(real):
                def write(src, dst, *args, **kwargs):
                    existed = is_clip(dst) and real_lexists(dst)
                    real(src, dst, *args, **kwargs)
                    if is_clip(dst):
                        writes.append(existed)
                return write
            statuses = []
            with patch.object(audio_validation, "validate_generated_audio", side_effect=validate), \
                    patch.object(os.path, "lexists", side_effect=lexists), \
                    patch.object(os, "replace", side_effect=spy(os.replace)), \
                    patch.object(os, "link", side_effect=spy(os.link)):
                threads = [threading.Thread(target=lambda: statuses.append(book.freeze(preview).status_code))
                           for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=60)
            self.assertEqual([200, 200], sorted(statuses))
            self.assertEqual([False], writes)  # one write, onto a name no file had
            clips = [name for name in listing(book.root) if "__whisper__" in name]
            self.assertEqual(1, len(clips))
            self.assertEqual(clips[0], book.rows()[0]["delivery_clips"]["whisper"]["filename"])
            self.assertEqual("designed_voices/" + clips[0], book.voices()["ALICE"]["delivery_clips"]["whisper"]["ref_audio"])
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))

    def test_a_file_that_appears_just_before_publication_is_not_overwritten(self):
        # #2703 item 4: a writer outside the manifest lock (another app process, a
        # manual copy) creates the clip's name just before this freeze publishes it.
        with design_book() as book:
            preview = book.preview_file()
            foreign = []
            def spy(real):
                def write(src, dst, *args, **kwargs):
                    if "__whisper__" in os.fspath(dst) and not foreign:
                        Path(dst).write_bytes(b"another writer's bytes")
                        foreign.append(Path(dst))
                    return real(src, dst, *args, **kwargs)
                return write
            with patch.object(os, "replace", side_effect=spy(os.replace)), \
                    patch.object(os, "link", side_effect=spy(os.link)):
                response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_name_taken", response.json()["message_key"])
            self.assertEqual(b"another writer's bytes", foreign[0].read_bytes())
            self.assertNotIn("delivery_clips", book.rows()[0])
            self.assertNotIn("delivery_clips", book.voices()["ALICE"])

    def test_a_failed_freeze_keeps_the_clip_file_another_freeze_bound(self):
        # Score-1 L1: freeze A publishes the file; freeze B of the same preview
        # starts; then A's catalogue write fails. B's clip must survive A's rollback.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices) as book:
            preview = book.preview_file()
            other, done, calls = {}, threading.Event(), []
            def run_other():
                other["status"] = book.freeze(preview).status_code
                done.set()
            real_save = voice_routes._save_manifest
            def save(*args):
                calls.append(1)
                if len(calls) == 1:
                    other["thread"] = threading.Thread(target=run_other)
                    other["thread"].start()
                    done.wait(timeout=2)  # B blocks on the manifest lock; A fails either way
                    raise OSError("synthetic write failure")
                return real_save(*args)
            with patch_family(VOICE_ROUTE_MODULES, "_save_manifest", side_effect=save):
                first = book.freeze(preview)
                other["thread"].join(timeout=60)
            self.assertEqual(500, first.status_code, first.text)
            self.assertEqual(200, other.get("status"))
            record = book.voices()["ALICE"]["delivery_clips"]["whisper"]
            self.assertTrue((book.root / record["ref_audio"]).is_file())
            self.assertEqual(record["ref_audio"],
                             "designed_voices/" + book.rows()[0]["delivery_clips"]["whisper"]["filename"])
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))

    def test_a_failed_catalogue_write_removes_only_a_file_it_created_and_no_row_names(self):
        # Score-1 L1 and L4 (mutant K03).
        with design_book({"ALICE": designed_voice(), "BOB": designed_voice()}, speakers=("ALICE", "BOB")) as book:
            first = book.preview_file()
            self.assertEqual(200, book.freeze(first).status_code)
            reused = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            # A re-freeze moves the catalogue on; the first file stays, and BOB binds it.
            self.assertEqual(200, book.freeze(book.preview_file(phrase="murmuring"), phrase="murmuring").status_code)
            response = book.client.post("/api/voices/BOB/delivery_clips/whisper", json={
                "book_token": book.token, "ref_audio": "designed_voices/" + reused.name, "ref_text": SAMPLE})
            self.assertEqual(200, response.status_code, response.text)
            with patch_family(VOICE_ROUTE_MODULES, "_save_manifest", side_effect=OSError("synthetic write failure")):
                self.assertEqual(500, book.freeze(first).status_code)
            self.assertTrue(reused.is_file())  # this freeze reused it, so it is not this freeze's to remove
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
        real_save = voice_routes._save_manifest
        def saved_then_failed(path, manifest):
            real_save(path, manifest)
            raise OSError("synthetic failure after the write")
        def unreadable_then_failed(path, manifest):
            Path(path).write_text("{not json")
            raise OSError("synthetic failure that damaged the manifest")
        for failure in (saved_then_failed, unreadable_then_failed):
            with self.subTest(failure.__name__), design_book() as book:
                preview = book.preview_file()
                with patch_family(VOICE_ROUTE_MODULES, "_save_manifest", side_effect=failure):
                    self.assertEqual(500, book.freeze(preview).status_code)
                clips = [name for name in listing(book.root) if "__whisper__" in name]
                self.assertEqual(1, len(clips))  # created here, but a row may name it: kept
                if failure is saved_then_failed:
                    self.assertEqual(clips[0], book.rows()[0]["delivery_clips"]["whisper"]["filename"])

    def test_freeze_publishes_without_hard_links(self):
        # Score-2 L-A: FAT, exFAT and some network shares refuse os.link with one of
        # these. The freeze still publishes, and still never replaces a file.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        for code in (errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EINVAL, None):
            with self.subTest(errno.errorcode.get(code, "no errno")), design_book(voices) as book:
                preview = book.preview_file()
                preview_bytes = (book.designed / "previews" / preview).read_bytes()
                real_replace, replaced = os.replace, []
                def replace(src, dst, *args, **kwargs):
                    if "__whisper__" in os.fspath(dst):
                        replaced.append(os.path.exists(dst) and os.path.getsize(dst))
                    return real_replace(src, dst, *args, **kwargs)
                with patch.object(os, "link", side_effect=OSError(code, "synthetic: no hard links")), \
                        patch.object(os, "replace", side_effect=replace):
                    response = book.freeze(preview)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual([0], replaced)  # only onto this call's empty reservation
                    clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
                    self.assertEqual(preview_bytes, clip.read_bytes())
                    self.assertEqual("designed_voices/" + clip.name,
                                     book.voices()["ALICE"]["delivery_clips"]["whisper"]["ref_audio"])
                    self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
                    self.assertEqual([], [name for name in listing(book.root) if name.endswith(".tmp")])
                    # The same preview again reuses the file without writing it.
                    self.assertEqual(200, book.freeze(preview).status_code)
                    self.assertEqual([0], replaced)
                    self.assertEqual(preview_bytes, clip.read_bytes())
                    # Another file under the next clip's name is refused, not replaced.
                    third = book.preview_file(phrase="breathing")
                    sha = hashlib.sha256((book.designed / "previews" / third).read_bytes()).hexdigest()
                    taken = book.designed / f"ada_1__whisper__{sha[:12]}.wav"
                    taken.write_bytes(b"other bytes")
                    response = book.freeze(third, phrase="breathing")
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual("error.voice.delivery_clip_name_taken", response.json()["message_key"])
                    self.assertEqual(b"other bytes", taken.read_bytes())
                    self.assertEqual([0], replaced)

    def test_without_hard_links_a_file_that_appears_before_the_reservation_is_kept(self):
        # Score-2 L-A: the outside writer of the round-2 test, on the reserved-name path.
        with design_book() as book:
            preview = book.preview_file()
            real_open, foreign = os.open, []
            def open_(path, flags, *args, **kwargs):
                if "__whisper__" in os.fspath(path) and flags & os.O_EXCL and not foreign:
                    Path(path).write_bytes(b"another writer's bytes")
                    foreign.append(Path(path))
                return real_open(path, flags, *args, **kwargs)
            with patch.object(os, "link", side_effect=OSError(errno.EPERM, "synthetic: no hard links")), \
                    patch.object(os, "open", side_effect=open_):
                response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_name_taken", response.json()["message_key"])
            self.assertEqual(b"another writer's bytes", foreign[0].read_bytes())
            self.assertNotIn("delivery_clips", book.rows()[0])
            self.assertNotIn("delivery_clips", book.voices()["ALICE"])

    def test_two_freezes_without_hard_links_publish_one_file_and_replace_none(self):
        # Score-2 L-A: the round-2 race, on the reserved-name path. A freeze writes
        # only into the empty name it reserved itself.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices) as book:
            preview = book.preview_file()
            staged = threading.Barrier(2)
            real_validate, real_open, real_replace = audio_validation.validate_generated_audio, os.open, os.replace
            reserved, writes, violations = {}, [], []
            def is_clip(path):
                return "__whisper__" in os.fspath(path) and not os.fspath(path).endswith(".tmp")
            def validate(*args, **kwargs):
                result = real_validate(*args, **kwargs)
                try:
                    staged.wait(timeout=5)
                except threading.BrokenBarrierError:
                    pass
                return result
            def open_(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if is_clip(path) and flags & os.O_EXCL:
                    reserved[threading.get_ident()] = os.fspath(path)
                return fd
            def replace(src, dst, *args, **kwargs):
                if is_clip(dst):
                    writes.append(os.fspath(dst))
                    if reserved.get(threading.get_ident()) != os.fspath(dst) or os.path.getsize(dst) != 0:
                        violations.append(os.fspath(dst))
                return real_replace(src, dst, *args, **kwargs)
            statuses = []
            with patch.object(os, "link", side_effect=OSError(errno.EPERM, "synthetic: no hard links")), \
                    patch.object(audio_validation, "validate_generated_audio", side_effect=validate), \
                    patch.object(os, "open", side_effect=open_), patch.object(os, "replace", side_effect=replace):
                threads = [threading.Thread(target=lambda: statuses.append(book.freeze(preview).status_code))
                           for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=60)
            self.assertEqual([200, 200], sorted(statuses))
            self.assertEqual((1, []), (len(writes), violations))
            clips = [name for name in listing(book.root) if "__whisper__" in name]
            self.assertEqual(1, len(clips))
            self.assertEqual(clips[0], book.rows()[0]["delivery_clips"]["whisper"]["filename"])
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))

    def test_a_failed_replace_removes_only_its_own_empty_reservation(self):
        # Score-3 L-2 (mutant H01) and N-4 (mutant H04). A replace that fails after the
        # reservation (a Windows sharing violation) removes the empty file it reserved,
        # so a retry publishes. A file with bytes under the name is never removed.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        for foreign in (None, b"another writer's bytes"):
            with self.subTest(foreign=foreign), design_book(voices) as book:
                preview = book.preview_file()
                real_replace, names = os.replace, []
                def replace(src, dst, *args, **kwargs):
                    if "__whisper__" in os.fspath(dst) and not os.fspath(dst).endswith(".tmp"):
                        names.append(os.path.basename(dst))
                        if foreign is not None:
                            Path(dst).write_bytes(foreign)  # an outside writer in the gap
                        raise PermissionError(errno.EACCES, "synthetic sharing violation")
                    return real_replace(src, dst, *args, **kwargs)
                with patch.object(os, "link", side_effect=OSError(errno.EPERM, "synthetic: no hard links")), \
                        patch.object(os, "replace", side_effect=replace):
                    response = book.freeze(preview)
                self.assertEqual(500, response.status_code, response.text)
                self.assertEqual(1, len(names))
                self.assertNotIn("delivery_clips", book.rows()[0])
                self.assertNotIn("delivery_clips", book.voices()["ALICE"])
                self.assertEqual([], [name for name in listing(book.root) if name.endswith(".tmp")])
                if foreign is None:
                    self.assertFalse((book.designed / names[0]).exists())
                    response = book.freeze(preview)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(names[0], book.rows()[0]["delivery_clips"]["whisper"]["filename"])
                    self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
                else:
                    self.assertEqual(foreign, (book.designed / names[0]).read_bytes())

    def test_an_empty_file_a_crash_left_under_the_clip_name_is_replaced(self):
        # Score-3 N-2: a crash between the reservation and the replace leaves an
        # empty file under the clip's name. Under the manifest lock no freeze is in
        # that gap, so an empty file no catalogue names holds no bytes to lose.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links), design_book(voices) as book, ExitStack() as stack:
                if not hard_links:
                    stack.enter_context(patch.object(
                        os, "link", side_effect=OSError(errno.EPERM, "synthetic: no hard links")))
                preview = book.preview_file()
                data = (book.designed / "previews" / preview).read_bytes()
                leftover = book.designed / f"ada_1__whisper__{hashlib.sha256(data).hexdigest()[:12]}.wav"
                leftover.write_bytes(b"")
                with self.assertLogs("AlexandriaUI", logging.WARNING) as logs:
                    response = book.freeze(preview)
                self.assertEqual(200, response.status_code, response.text)
                self.assertIn(leftover.name, "\n".join(logs.output))
                self.assertEqual(data, leftover.read_bytes())
                self.assertEqual(leftover.name, book.rows()[0]["delivery_clips"]["whisper"]["filename"])
                self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
                self.assertEqual([], [name for name in listing(book.root) if name.endswith(".tmp")])
        # An empty file that a catalogue names is not a crash leftover: it is refused, not replaced.
        with design_book() as book:
            preview = book.preview_file()
            data = (book.designed / "previews" / preview).read_bytes()
            name = f"ada_1__whisper__{hashlib.sha256(data).hexdigest()[:12]}.wav"
            (book.designed / name).write_bytes(b"")
            book.manifest.write_text(json.dumps([designed_row(), designed_row(
                id="eve_2", filename="eve_2.wav", delivery_clips={"whisper": {"filename": name}})]))
            response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_name_taken", response.json()["message_key"])
            self.assertEqual(b"", (book.designed / name).read_bytes())

    def test_a_link_to_an_empty_file_under_the_clip_name_is_not_replaced(self):
        # Score-3 N-2: only a regular empty file is a crash leftover.
        with design_book() as book:
            preview = book.preview_file()
            data = (book.designed / "previews" / preview).read_bytes()
            empty = book.designed / "empty.wav"
            empty.write_bytes(b"")
            link = book.designed / f"ada_1__whisper__{hashlib.sha256(data).hexdigest()[:12]}.wav"
            create_test_symlink_or_skip(link, empty)
            response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_name_taken", response.json()["message_key"])
            self.assertTrue(os.path.islink(link))
            self.assertEqual(b"", empty.read_bytes())

    def test_a_freeze_waits_for_the_manifest_lock_before_reusing_a_file(self):
        # Score-2 L-C (mutant S03). Without the lock, freeze B reuses the file freeze A
        # just published, then A's failed catalogue write removes it before B
        # catalogues and binds it. With the lock, B publishes after A's rollback.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices) as book:
            preview = book.preview_file()
            other, a_done, b_moved = {}, threading.Event(), threading.Event()
            real_lock, real_publish = voice_routes.file_lock, voice_routes._publish_delivery_clip
            real_save = voice_routes._save_manifest
            manifest_locks, publishes, saves = [], [], []
            @contextmanager
            def lock(path, *args, **kwargs):
                if os.fspath(path) == str(book.manifest):
                    manifest_locks.append(1)
                    if len(manifest_locks) == 2:
                        b_moved.set()  # B is about to wait for A's lock
                with real_lock(path, *args, **kwargs):
                    yield
            def publish(*args):
                created = real_publish(*args)
                publishes.append(created)
                if len(publishes) == 2:
                    b_moved.set()
                    a_done.wait(timeout=10)  # B holds between its publish and its catalogue write
                return created
            def run_other():
                other["status"] = book.freeze(preview).status_code
            def save(*args):
                saves.append(1)
                if len(saves) == 1:
                    other["thread"] = threading.Thread(target=run_other)
                    other["thread"].start()
                    b_moved.wait(timeout=10)
                    raise OSError("synthetic write failure")
                return real_save(*args)
            with patch_family(VOICE_ROUTE_MODULES, "file_lock", lock), \
                    patch_family(VOICE_ROUTE_MODULES, "_publish_delivery_clip", side_effect=publish), \
                    patch_family(VOICE_ROUTE_MODULES, "_save_manifest", side_effect=save):
                first = book.freeze(preview)
                a_done.set()
                other["thread"].join(timeout=60)
            self.assertEqual(500, first.status_code, first.text)
            self.assertEqual(200, other.get("status"))
            self.assertEqual([True, True], publishes)  # B published again after A's rollback
            record = book.voices()["ALICE"]["delivery_clips"]["whisper"]
            self.assertTrue((book.root / record["ref_audio"]).is_file())
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))

    def test_a_staging_file_that_cannot_be_removed_does_not_fail_the_freeze(self):
        # Score-2 N-C: the clip is published and catalogued; the hidden staging file
        # only costs disk, so the freeze binds and returns 200.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices) as book:
            preview = book.preview_file()
            real_remove = os.remove
            def remove(path, *args, **kwargs):
                if os.fspath(path).endswith(".tmp") and "__whisper." in os.fspath(path):
                    raise PermissionError(errno.EACCES, "synthetic: held by a scanner")
                return real_remove(path, *args, **kwargs)
            with patch.object(os, "remove", side_effect=remove), \
                    self.assertLogs("AlexandriaUI", logging.WARNING) as logs:
                response = book.freeze(preview)
                self.assertEqual(200, response.status_code, response.text)
            self.assertIn("staging file", "\n".join(logs.output))
            record = book.voices()["ALICE"]["delivery_clips"]["whisper"]
            self.assertTrue((book.root / record["ref_audio"]).is_file())
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
            self.assertEqual(1, len([name for name in listing(book.root) if name.endswith(".tmp")]))

    def test_a_symlink_with_the_clip_s_bytes_is_refused_not_reused(self):
        # Score-2 N-D (mutant S01): a reused clip must be a regular file.
        with design_book() as book:
            preview = book.preview_file()
            preview_bytes = (book.designed / "previews" / preview).read_bytes()
            target = book.root / "elsewhere.wav"
            target.write_bytes(preview_bytes)
            link = book.designed / f"ada_1__whisper__{hashlib.sha256(preview_bytes).hexdigest()[:12]}.wav"
            create_test_symlink_or_skip(link, target)
            response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_name_taken", response.json()["message_key"])
            self.assertTrue(link.is_symlink())
            self.assertNotIn("delivery_clips", book.rows()[0])
            self.assertNotIn("delivery_clips", book.voices()["ALICE"])

    def test_a_preview_file_outside_the_previews_folder_is_refused_with_a_key(self):
        # Score-1 N3.
        with design_book() as book:
            book.preview_file()
            files = listing(book.root)
            for name in ("../ada_1.wav", "../../voice_config.json", "/etc/passwd", ".."):
                with self.subTest(name):
                    response = book.freeze(name)
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertEqual("error.voice.delivery_clip_preview_path", response.json()["message_key"])
            self.assertEqual(files, listing(book.root))

    def test_a_refused_bind_keeps_the_catalogue_clip_and_the_voice_config(self):
        # Plan test 8, second half: the book token changes between the calls,
        # or the voice stops being that designed voice.
        with design_book() as book:
            preview = book.preview_file()
            real_token = voice_routes.get_book_snapshot_token
            calls = []
            def token(snapshot):
                calls.append(1)
                return real_token(snapshot) if len(calls) == 1 else "f" * 64
            voices = book.config.read_bytes()
            with patch_family(VOICE_ROUTE_MODULES, "get_book_snapshot_token", side_effect=token):
                response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("safety.voice.book_changed_before_save", response.json()["message_key"])
            entry = book.rows()[0]["delivery_clips"]["whisper"]
            self.assertTrue((book.designed / entry["filename"]).is_file())
            self.assertEqual(voices, book.config.read_bytes())
        with design_book() as book:
            preview = book.preview_file()
            real = voice_routes._save_delivery_clip_catalogue
            def catalogue(*args):
                saved = real(*args)
                book.config.write_text(json.dumps({"ALICE": designed_voice(ref_audio="clone_voices/other.wav")}))
                return saved
            with patch_family(VOICE_ROUTE_MODULES, "_save_delivery_clip_catalogue", side_effect=catalogue):
                response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_design_changed", response.json()["message_key"])
            self.assertTrue((book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]).is_file())
            self.assertNotIn("delivery_clips", book.voices()["ALICE"])


class RegisterReuseTests(unittest.TestCase):
    def test_a_catalogue_clip_is_reused_with_its_provenance_until_the_neutral_changes(self):
        # Plan test 9.
        voices = {"ALICE": designed_voice(), "BOB": designed_voice(seed=7)}
        with design_book(voices, speakers=("ALICE", "BOB")) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            name = "designed_voices/" + book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            response = book.client.post("/api/voices/BOB/delivery_clips/whisper", json={
                "book_token": book.token, "ref_audio": name, "ref_text": SAMPLE})
            self.assertEqual(200, response.status_code, response.text)
            record = book.voices()["BOB"]["delivery_clips"]["whisper"]
            self.assertEqual(("design", ROW_ID, WHISPER_DESCRIPTION, SEED),
                             (record["source"], record["design_row"], record["design_description"],
                              record["design_seed"]))
            write_tone(book.designed / "ada_1.wav", DESCRIPTION, SEED + 1)  # rewritten in place
            voices = book.config.read_bytes()
            response = book.client.post("/api/voices/BOB/delivery_clips/shout", json={
                "book_token": book.token, "ref_audio": name, "ref_text": SAMPLE})
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_catalogue_stale", response.json()["message_key"])
            self.assertEqual(voices, book.config.read_bytes())
            # An ordinary clip file is still registered as before.
            write_tone(book.root / "clone_voices" / "plain.wav", "plain", 1)
            response = book.client.post("/api/voices/BOB/delivery_clips/shout", json={
                "book_token": book.token, "ref_audio": "clone_voices/plain.wav", "ref_text": SAMPLE})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual("register", book.voices()["BOB"]["delivery_clips"]["shout"]["source"])


class BindValidationTests(unittest.TestCase):
    def test_a_clip_bound_to_a_stale_character_state_is_refused(self):
        # Score-2 N-D (mutant S22): the bind runs the shared voice-write checks, so a
        # clip cannot be added to a state version whose script source changed.
        state_id = "state_" + "0" * 24
        voices = {"ALICE": designed_voice(versions={state_id: {"persona_state": {"segment": "gone"}}})}
        with design_book(voices) as book:
            write_tone(book.root / "clone_voices" / "plain.wav", "plain", 1)
            original = book.config.read_bytes()
            response = book.client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                "book_token": book.token, "version_id": state_id, "ref_audio": "clone_voices/plain.wav",
                "ref_text": SAMPLE})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn("State source changed", response.json()["detail"])
            self.assertEqual(original, book.config.read_bytes())


class DesignerLifecycleTests(unittest.TestCase):
    def designer_save(self, book, name, seed):
        response = book.client.post("/api/voice_design/preview", json={
            "description": DESCRIPTION, "sample_text": SAMPLE, "language": "English", "seed": seed})
        self.assertEqual(200, response.status_code, response.text)
        return book.client.post("/api/voice_design/save", json={
            "name": name, "description": DESCRIPTION, "sample_text": SAMPLE, "voice_id": ROW_ID,
            "preview_file": response.json()["audio_url"].rsplit("/", 1)[-1]})

    def test_designer_save_reports_a_busy_manifest(self):
        with design_book() as book:
            original = book.manifest.read_bytes()
            lock = voice_design.file_lock
            def busy(path):
                if path == str(book.manifest):
                    raise TimeoutError("private path")
                return lock(path)
            with patch.object(voice_design, "file_lock", busy):
                response = self.designer_save(book, "Ada", SEED)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.design.busy", response.json()["message_key"])
            self.assertEqual(original, book.manifest.read_bytes())

    def test_an_edit_keeps_clips_only_while_the_design_is_unchanged(self):
        # Plan test 10, first two cases.
        with design_book() as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
            clips = book.rows()[0]["delivery_clips"]
            files = [book.designed / entry["filename"] for entry in clips.values()]
            response = self.designer_save(book, "Ada renamed", SEED)  # same bytes: a rename
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(("Ada renamed", clips), (book.rows()[0]["name"], book.rows()[0]["delivery_clips"]))
            self.assertTrue(all(path.is_file() for path in files))
            response = self.designer_save(book, "Ada redesigned", SEED + 1)
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn("delivery_clips", book.rows()[0])
            self.assertFalse(any(path.exists() for path in files))
            self.assertTrue((book.designed / "ada_1.wav").is_file())

    def designer_edit(self, book, waveform=None, **change):
        """An Edit saved from a preview with a receipt. The preview has the neutral's
        bytes, or a tone made from ``waveform`` = (description, seed)."""
        fields = {"description": DESCRIPTION, "sample_text": SAMPLE, "seed": SEED, "language": "English", **change}
        name = f"edit_{uuid.uuid4().hex[:8]}.wav"
        path = book.designed / "previews" / name
        if waveform is None:
            path.write_bytes((book.designed / "ada_1.wav").read_bytes())
        else:
            write_tone(path, *waveform)
        voice_design._write_preview_receipt(name, path, **fields)
        return book.client.post("/api/voice_design/save", json={
            "name": "Ada", "description": fields["description"], "sample_text": fields["sample_text"],
            "voice_id": ROW_ID, "preview_file": name})

    def test_an_edit_drops_clips_only_when_the_neutral_waveform_changes(self):
        # Owner decision 3, score-1 L3 and L4 (mutants K08, K09, K10): the bytes decide.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        for label, change in (("description", {"description": "A calm synthetic narrator, retitled."}),
                              ("sample text", {"sample_text": "Another plain synthetic sample."}),
                              ("seed", {"seed": SEED + 1}), ("language", {"language": "Chinese"})):
            with self.subTest(f"{label} only"), design_book(voices) as book:
                self.assertEqual(200, book.freeze(book.preview_file()).status_code)
                clips = book.rows()[0]["delivery_clips"]
                response = self.designer_edit(book, **change)
                self.assertEqual(200, response.status_code, response.text)
                row = book.rows()[0]
                self.assertEqual(change, {key: row[key] for key in change})
                self.assertEqual(clips, row["delivery_clips"])
                self.assertTrue((book.designed / clips["whisper"]["filename"]).is_file())
                self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
        for label, change in (("audio only", {}), ("audio and language", {"language": "Chinese"})):
            with self.subTest(label), design_book(voices) as book:
                self.assertEqual(200, book.freeze(book.preview_file()).status_code)
                clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
                response = self.designer_edit(book, waveform=("A different synthetic take.", 5), **change)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual((DESCRIPTION, SAMPLE, SEED),
                                 tuple(book.rows()[0][key] for key in ("description", "sample_text", "seed")))
                self.assertNotIn("delivery_clips", book.rows()[0])
                self.assertFalse(clip.exists())
                self.assertIn(1, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))

    def test_an_edit_that_fails_to_save_keeps_the_clips(self):
        with design_book() as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            with patch.object(voice_design, "_save_manifest", side_effect=OSError("synthetic write failure")):
                self.assertEqual(500, self.designer_save(book, "Ada", SEED + 1).status_code)
            self.assertIn("delivery_clips", book.rows()[0])
            self.assertTrue(clip.is_file())

    def test_deleting_the_designed_voice_removes_its_clips_and_bound_lines_refuse(self):
        # Plan test 10, last two cases.
        from routers import editor
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices, speakers=("ALICE",) * 3) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            other = book.designed / "other__whisper__000000000000.wav"
            other.write_bytes(b"another voice's clip")
            response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(clip.exists())
            self.assertFalse((book.designed / "ada_1.wav").exists())
            self.assertTrue(other.is_file())
            app = FastAPI(); app.include_router(editor.router)
            app.add_exception_handler(AppError, handle_app_error)
            with patch_family(get_editor_family(), "project_manager", book.manager), \
                    patch_family(get_editor_family(), "check_global_gpu_lock"), \
                    patch_family(get_editor_family(), "load_app_config", return_value={}), \
                    patch_family(get_editor_family(), "register_claimed_background_task") as schedule, \
                    TestClient(app) as client:
                response = client.post("/api/generate_batch", json={"indices": [0, 1]})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn("chunk 1 (ALICE whisper: the clip file is missing or unreadable)", response.json()["detail"])
            schedule.assert_not_called()


    def freeze_three_files(self, book):
        """Whisper frozen twice (the first file superseded) and shout once; -> the three files."""
        self.assertEqual(200, book.freeze(book.preview_file()).status_code)
        first = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
        self.assertEqual(200, book.freeze(book.preview_file(phrase="murmuring"), phrase="murmuring").status_code)
        self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
        clips = book.rows()[0]["delivery_clips"]
        return first, book.designed / clips["whisper"]["filename"], book.designed / clips["shout"]["filename"]

    def test_deleting_the_designed_voice_removes_every_file_it_froze_that_no_other_voice_reads(self):
        # Score-2 N-B. BOB is another clone voice with its own neutral; a saved book
        # and a library cast hold clip records too. A record bound to the deleted
        # neutral refuses once it is gone, so it keeps no file.
        voices = {"ALICE": designed_voice(), "BOB": {"type": "clone", "ref_audio": "designed_voices/alice.wav",
                                                      "ref_text": SAMPLE}}
        with design_book(voices, speakers=("ALICE", "BOB")) as book:
            superseded, whisper, old_shout = self.freeze_three_files(book)
            self.assertEqual(200, book.freeze(book.preview_file("shout", phrase="yelling"), "shout",
                                              phrase="yelling").status_code)
            shout = book.designed / book.rows()[0]["delivery_clips"]["shout"]["filename"]
            self.assertTrue(superseded.is_file() and old_shout.is_file())
            response = book.client.post("/api/voices/BOB/delivery_clips/whisper", json={
                "book_token": book.token, "ref_audio": "designed_voices/" + whisper.name, "ref_text": SAMPLE})
            self.assertEqual(200, response.status_code, response.text)
            (book.root / "scripts").mkdir(exist_ok=True)
            (book.root / "scripts" / "other.voice_config.json").write_text(json.dumps({
                "CAROL": designed_voice(delivery_clips={
                    "whisper": {"ref_audio": "designed_voices/" + superseded.name, "for_ref_audio": NEUTRAL}}),
                "FRANK": {"type": "clone", "ref_audio": "clone_voices/frank.wav", "delivery_clips": {
                    "shout": {"ref_audio": "designed_voices/" + old_shout.name,
                              "for_ref_audio": "clone_voices/frank.wav"}}}}))
            (book.root / "voice_library.json").write_text(json.dumps({"casts": {"cast": {"DAVE": {"config": {
                "type": "clone", "ref_audio": "clone_voices/dave.wav",
                "delivery_clips": {"shout": {"ref_audio": "designed_voices/" + shout.name,
                                             "for_ref_audio": "clone_voices/dave.wav"}}}}}}}))
            other_row = book.designed / "ada_1__shout__000000000000.wav"  # another row's neutral
            other_row.write_bytes(b"another designed voice")
            rows = book.rows() + [designed_row(id="eve_2", filename=other_row.name)]
            book.manifest.write_text(json.dumps(rows))
            response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(superseded.exists())  # only a record bound to the deleted neutral names it
            self.assertTrue(whisper.is_file())  # BOB, in the active book, reads it
            self.assertTrue(old_shout.is_file())  # FRANK, in a saved book, reads it
            self.assertTrue(shout.is_file())  # the library's DAVE reads it
            self.assertTrue(other_row.is_file())  # a remaining row lists it
            self.assertFalse((book.designed / "ada_1.wav").exists())

    def test_voice_delete_keeps_every_clip_file_when_a_book_cannot_be_read(self):
        # Score-2 N-B: an unreadable document must not read as "nobody uses it" (Rule 21).
        # Score-3 L-2 (mutant H05): that holds for a document that cannot be opened
        # (an OSError, here a folder under its name) as well as one that cannot be parsed.
        for damaged in ("scripts/other.voice_config.json", "voice_library.json", "voice_config.json"):
            for damage in ("not json", "folder"):
                with self.subTest(damaged=damaged, damage=damage), design_book() as book:
                    files = self.freeze_three_files(book)
                    path = book.root / damaged
                    if damage == "folder":
                        path.unlink(missing_ok=True)
                        path.mkdir()
                    else:
                        path.write_text("{not json")
                    with self.assertLogs("AlexandriaUI", logging.WARNING) as logs:
                        response = book.client.delete(f"/api/voice_design/{ROW_ID}")
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertTrue(all(path.is_file() for path in files))
                    self.assertEqual([], book.rows())
                    self.assertIn("Kept the delivery clip files of ada_1", "\n".join(logs.output))

    def test_voice_delete_keeps_every_clip_file_when_the_folder_cannot_be_listed(self):
        # Score-3 N-4 (mutant H06): an OSError in the sweep keeps the files and the
        # delete, which has already happened, still returns 200.
        with design_book() as book:
            files = self.freeze_three_files(book)
            real_listdir = os.listdir
            def listdir(path=".", *args, **kwargs):
                if os.fspath(path) == str(book.designed):
                    raise PermissionError(errno.EACCES, "synthetic: cannot list")
                return real_listdir(path, *args, **kwargs)
            with patch.object(os, "listdir", side_effect=listdir), \
                    self.assertLogs("AlexandriaUI", logging.WARNING) as logs:
                response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([], book.rows())
            self.assertTrue(all(path.is_file() for path in files))
            self.assertIn("Kept the delivery clip files of ada_1", "\n".join(logs.output))

    def test_voice_delete_reads_every_saved_book(self):
        # Score-3 L-2 (mutant H11): the book that still reads a file sorts after another.
        with design_book() as book:
            superseded, whisper, shout = self.freeze_three_files(book)
            (book.root / "scripts" / "a.voice_config.json").write_text(json.dumps({"CAROL": designed_voice()}))
            (book.root / "scripts" / "b.voice_config.json").write_text(json.dumps({
                "FRANK": {"type": "clone", "ref_audio": "clone_voices/frank.wav", "delivery_clips": {
                    "whisper": {"ref_audio": "designed_voices/" + superseded.name,
                                "for_ref_audio": "clone_voices/frank.wav"}}}}))
            response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual((True, False, False), (superseded.is_file(), whisper.exists(), shout.exists()))

    def test_a_designer_row_whose_file_name_is_not_text_does_not_fail_a_delete(self):
        # Score-3 N-1: that row can name no file. It is skipped and logged, and the
        # delete of another row still sweeps that row's files and returns 200.
        rows = [designed_row(), {"id": "zed_1", "name": "Zed", "filename": ["odd"], "description": "x",
                                 "sample_text": "y", "delivery_clips": {"whisper": {"filename": 7}}}]
        with design_book(rows=rows) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            with self.assertLogs("AlexandriaUI", logging.WARNING) as logs:
                response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(["zed_1"], [row["id"] for row in book.rows()])
            self.assertFalse(clip.exists())
            self.assertIn("'zed_1'", "\n".join(logs.output))

    def test_the_sweep_takes_only_this_row_s_clip_names_that_nothing_else_reads(self):
        # Score-3 N-4 (mutants H07, H10, H12, H13).
        self.assertTrue(is_delivery_clip_filename(ROW_ID, "ada_1__whisper__0123456789ab.wav"))
        for name in ("ada_1__whisper__0123456789ab.wav.bak", "ada_1__shout__0123456789ab.wav~",
                     "ada_1__whisper__0123456789abc.wav", "ada_1__murmur__0123456789ab.wav",
                     "ada_12__whisper__0123456789ab.wav", "xada_1__whisper__0123456789ab.wav"):
            with self.subTest(name):
                self.assertFalse(is_delivery_clip_filename(ROW_ID, name))
        with design_book() as book:
            superseded, whisper, shout = self.freeze_three_files(book)
            backup = book.designed / (whisper.name + ".bak")
            backup.write_bytes(b"a user's copy")
            listed = book.designed / "ada_1__shout__0123456789ab.wav"
            listed.write_bytes(b"another row's catalogue clip")
            book.manifest.write_text(json.dumps(book.rows() + [designed_row(
                id="eve_2", filename="eve_2.wav", delivery_clips={"shout": {"filename": listed.name}})]))
            # A saved book from Windows spells the deleted neutral with a backslash: still released.
            (book.root / "scripts" / "win.voice_config.json").write_text(json.dumps({
                "CAROL": designed_voice(ref_audio="designed_voices\\ada_1.wav", delivery_clips={
                    "whisper": {"ref_audio": "designed_voices/" + superseded.name,
                                "for_ref_audio": "designed_voices\\ada_1.wav"}})}))
            response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(superseded.exists())  # only records bound to the deleted neutral name it
            self.assertFalse(whisper.exists())
            self.assertTrue(backup.is_file())  # not a clip name
            self.assertTrue(listed.is_file())  # a remaining row's catalogue lists it

    def test_the_sweep_never_removes_a_link_under_a_clip_name(self):
        # Score-3 N-4 (mutant H13).
        with design_book() as book:
            files = self.freeze_three_files(book)
            target = book.designed / "elsewhere.wav"
            target.write_bytes(b"a file the link points at")
            link = book.designed / "ada_1__whisper__abcdefabcdef.wav"
            create_test_symlink_or_skip(link, target)
            response = book.client.delete(f"/api/voice_design/{ROW_ID}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(any(path.exists() for path in files))
            self.assertTrue(os.path.islink(link))
            self.assertTrue(target.is_file())

    def test_a_register_during_the_sweep_waits_and_then_finds_the_file_gone(self):
        # Score-3 N-3, the scorer's forced ordering: BOB registers the row's clip file
        # after the sweep read the books and before it removes the file. The sweep
        # holds the book locks, so the register waits, finds the file gone and refuses;
        # no voice is left naming a missing file.
        voices = {"ALICE": designed_voice(), "BOB": {"type": "clone", "ref_audio": "designed_voices/bob.wav",
                                                      "ref_text": SAMPLE}}
        with design_book(voices, speakers=("ALICE", "BOB", "ALICE", "BOB")) as book:
            write_tone(book.designed / "bob.wav", "bob", 1)
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            at_lock, outcome = threading.Event(), {}
            real_ensure, real_replace = voice_routes.ensure_book_state, os.replace
            @contextmanager
            def ensure(*args, **kwargs):
                at_lock.set()
                with real_ensure(*args, **kwargs):
                    yield
            def register():
                try:
                    outcome["result"] = voice_routes._bind_delivery_clip(
                        "BOB", "whisper", SimpleNamespace(version_id=None, book_token=book.token),
                        "designed_voices/" + clip.name, SAMPLE)
                except Exception as error:
                    outcome["error"] = error
            registrar = threading.Thread(target=register)
            def replace(path, *args, **kwargs):
                # The first step of a delete: the file gets another name (#3837).
                if os.path.basename(os.fspath(path)) == clip.name and not registrar.is_alive() and not outcome:
                    registrar.start()
                    self.assertTrue(at_lock.wait(timeout=10))
                    registrar.join(timeout=1)  # without the book locks, the register completes here
                return real_replace(path, *args, **kwargs)
            with patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", ensure), \
                    patch.object(os, "replace", side_effect=replace):
                response = book.client.delete(f"/api/voice_design/{ROW_ID}")
                registrar.join(timeout=30)
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(registrar.is_alive())
            self.assertFalse(clip.exists())
            self.assertIsInstance(outcome.get("error"), AppError, outcome)
            self.assertNotIn("delivery_clips", book.voices()["BOB"])

    def test_an_edit_with_a_new_waveform_removes_every_file_it_froze_that_no_other_voice_reads(self):
        # Score-2 N-B, the same rule for the Edit that drops the clips (owner decision 3).
        voices = {"ALICE": designed_voice(), "BOB": {"type": "clone", "ref_audio": "designed_voices/alice.wav",
                                                      "ref_text": SAMPLE}}
        with design_book(voices, speakers=("ALICE", "BOB")) as book:
            superseded, whisper, shout = self.freeze_three_files(book)
            response = book.client.post("/api/voices/BOB/delivery_clips/shout", json={
                "book_token": book.token, "ref_audio": "designed_voices/" + shout.name, "ref_text": SAMPLE})
            self.assertEqual(200, response.status_code, response.text)
            # An Edit that keeps the neutral's bytes keeps every file, the superseded one too:
            # books of this voice bound to it still work (mutant S12).
            response = self.designer_edit(book, description="A calm synthetic narrator, retitled.")
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(all(path.is_file() for path in (superseded, whisper, shout)))
            response = self.designer_edit(book, waveform=("A different synthetic take.", 5))
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn("delivery_clips", book.rows()[0])
            self.assertEqual((False, False, True), (superseded.exists(), whisper.exists(), shout.is_file()))
            self.assertTrue((book.designed / "ada_1.wav").is_file())

    def test_an_edit_over_a_missing_neutral_drops_the_clips(self):
        # Score-2 N-D (mutant S10): with no old neutral to compare, the waveform counts as new.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1)])}
        with design_book(voices) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            (book.designed / "ada_1.wav").unlink()
            response = self.designer_edit(book, waveform=(DESCRIPTION, SEED))
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn("delivery_clips", book.rows()[0])
            self.assertFalse(clip.exists())

    def test_a_voice_delete_that_fails_to_save_keeps_the_clip_files(self):
        # Score-2 N-D (mutant S11): files go only after the manifest no longer lists the row.
        with design_book() as book:
            files = self.freeze_three_files(book)
            with patch.object(voice_design, "_save_manifest", side_effect=OSError("synthetic write failure")):
                self.assertEqual(500, book.client.delete(f"/api/voice_design/{ROW_ID}").status_code)
            self.assertTrue(all(path.is_file() for path in files))
            self.assertEqual(ROW_ID, book.rows()[0]["id"])


class DeleteTests(unittest.TestCase):
    def bound_book(self, voices, **kwargs):
        return design_book(voices, **kwargs)

    def test_delete_unbinds_refuses_in_use_and_clears_on_request(self):
        # Plan test 11.
        voices = {"ALICE": designed_voice(delivery_lines=[assignment(1), assignment(2, "shout"), assignment(3)])}
        with design_book(voices, done=True) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
            files = listing(book.root)
            response = book.delete("whisper")
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual({"detail": "Lines using this delivery clip: 2. Remove the clip together with those "
                                        "lines' assignments, or keep it.",
                              "message_key": "error.voice.delivery_clip_in_use", "message_values": {"count": 2}},
                             response.json())
            self.assertIn("whisper", book.voices()["ALICE"]["delivery_clips"])
            rendered = book.manager.load_chunks()
            for row in rendered:
                row.update(status="done", audio_path=f"voicelines/line_{row['id']}.wav")
            book.manager.save_chunks(rendered)
            response = book.delete("whisper", clear_lines="true")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(2, response.json()["cleared_lines"])
            saved = book.voices()["ALICE"]
            self.assertEqual(["shout"], list(saved["delivery_clips"]))
            self.assertEqual([assignment(2, "shout")], saved["delivery_lines"])
            after = book.manager.load_chunks()
            self.assertEqual([1, 3], [i for i in range(4) if after[i] != rendered[i]])
            self.assertEqual(404, book.delete("whisper").status_code)
            self.assertEqual("error.voice.delivery_clip_not_found", book.delete("whisper").json()["message_key"])
            self.assertEqual(409, book.delete("shout").status_code)
            book.config.write_text(json.dumps({"ALICE": {**saved, "delivery_lines": [assignment(9, "shout")]}}))
            response = book.delete("shout")  # an orphaned assignment applies to no line
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(0, response.json()["cleared_lines"])
            self.assertNotIn("delivery_clips", book.voices()["ALICE"])
            self.assertEqual([assignment(9, "shout")], book.voices()["ALICE"]["delivery_lines"])
            self.assertEqual(files, listing(book.root))  # no file is ever deleted

    def test_a_state_clip_delete_counts_only_that_state_s_lines(self):
        state = designed_voice(age_group="adult")
        timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]
        voices = {"ALICE": designed_voice(versions={"older": state}, version_timeline=timeline,
                                          delivery_lines=[assignment(0), assignment(1), assignment(3)])}
        with design_book(voices) as book:
            for version in (None, "older"):
                body = {"version_id": version} if version else {}
                self.assertEqual(200, book.freeze(book.preview_file(**body), **body).status_code)
            files = listing(book.root)
            # Score-2 L-C (mutant S14): line 3 reads the state's own whisper, not the base's.
            self.assertEqual({"count": 2}, book.delete("whisper").json()["message_values"])
            response = book.delete("whisper", version_id="older")
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual({"count": 1}, response.json()["message_values"])
            response = book.delete("whisper", version_id="older", clear_lines="true")
            self.assertEqual(200, response.status_code, response.text)
            saved = book.voices()["ALICE"]
            self.assertEqual([assignment(0), assignment(1)], saved["delivery_lines"])
            self.assertNotIn("delivery_clips", saved["versions"]["older"])
            self.assertIn("whisper", saved["delivery_clips"])
            # Without its own clips the state now reads the base record, so line 3
            # would count against the base clip; lines 0 and 1 already do.
            book.config.write_text(json.dumps({"ALICE": {**saved, "delivery_lines": [assignment(0), assignment(3)]}}))
            self.assertEqual({"count": 2}, book.delete("whisper").json()["message_values"])
            self.assertEqual(404, book.delete("whisper", version_id="missing").status_code)
            self.assertEqual(files, listing(book.root))

    def test_deleting_a_state_s_last_clip_reports_the_lines_that_fall_back_to_the_base(self):
        # Score-1 N2: without clips of its own the state reads its base voice's.
        state = designed_voice(age_group="adult")
        timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]
        voices = {"ALICE": designed_voice(versions={"older": state}, version_timeline=timeline,
                                          delivery_lines=[assignment(1, "shout"), assignment(3, "shout")])}
        with design_book(voices) as book:
            self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
            for clip in ("whisper", "shout"):
                body = {"version_id": "older"}
                self.assertEqual(200, book.freeze(book.preview_file(clip, **body), clip, **body).status_code)
            response = book.delete("whisper", version_id="older")  # the state keeps its shout
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual((0, []), (response.json()["cleared_lines"], response.json()["fallback_lines"]))
            state_shout = book.voices()["ALICE"]["versions"]["older"]["delivery_clips"]["shout"]
            response = book.delete("shout", version_id="older", clear_lines="true")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual((1, []), (response.json()["cleared_lines"], response.json()["fallback_lines"]))
            # Line 3 again, through the state's whisper only: deleting it moves line 3 to the base shout.
            saved = book.voices()["ALICE"]
            saved["versions"]["older"]["delivery_clips"] = {"whisper": state_shout}
            saved["delivery_lines"] = [assignment(1, "shout"), assignment(3, "shout")]
            book.config.write_text(json.dumps({"ALICE": saved}))
            self.assertEqual(["clip_missing"], [problem["reason"] for problem in get_delivery_clip_problems(
                book.voices(), book.manager.load_chunks())[3]])
            response = book.delete("whisper", version_id="older")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual((0, [3]), (response.json()["cleared_lines"], response.json()["fallback_lines"]))
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))
            # A base delete moves no line, even when the base keeps no clip and line 0 asks for another.
            saved = book.voices()["ALICE"]
            saved["delivery_lines"] = [assignment(0, "whisper")] + saved["delivery_lines"]
            book.config.write_text(json.dumps({"ALICE": saved}))
            response = book.delete("shout", clear_lines="true")
            self.assertEqual((2, [], []), (response.json()["cleared_lines"], response.json()["fallback_lines"],
                                           response.json()["refusing_lines"]))

    def test_a_state_s_last_clip_delete_reports_only_lines_the_base_really_serves(self):
        # Score-2 L-B: state "older" (from line 2) owns only whisper, and line 3 asks
        # for shout. Line 3 refused before the delete; afterwards it reads the base
        # voice's shout when the base has one, and otherwise still refuses.
        for base_clips, fallback, refusing in ((("whisper", "shout"), [3], []), (("whisper",), [], [3]),
                                               ((), [], [3])):
            timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]
            voices = {"ALICE": designed_voice(versions={"older": designed_voice(age_group="adult")},
                                              version_timeline=timeline)}
            with self.subTest(base_clips), design_book(voices) as book:
                body = {"version_id": "older"}
                self.assertEqual(200, book.freeze(book.preview_file("whisper", **body), "whisper", **body).status_code)
                for clip in base_clips:
                    self.assertEqual(200, book.freeze(book.preview_file(clip), clip).status_code)
                saved = book.voices()
                saved["ALICE"]["delivery_lines"] = [assignment(3, "shout")]
                book.config.write_text(json.dumps(saved))
                self.assertEqual(["clip_missing"], [problem["reason"] for problem in get_delivery_clip_problems(
                    book.voices(), book.manager.load_chunks())[3]])
                response = book.delete("whisper", version_id="older")
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual((0, fallback, refusing), (response.json()["cleared_lines"],
                                                           response.json()["fallback_lines"],
                                                           response.json()["refusing_lines"]))
                problems = get_delivery_clip_problems(book.voices(), book.manager.load_chunks())
                self.assertEqual([3] if refusing else [], sorted(problems))

    def test_a_state_with_its_own_neutral_does_not_fall_back_to_base_clips(self):
        # Score-3 L-1: state "older" (from line 2) has its own designed neutral (row
        # bea_1) and owns only whisper. The base has whisper and shout for its own
        # neutral. After the delete line 3 reads the base shout, which generation
        # refuses as made for another reference, so it is not a fallback line.
        rows = [designed_row(), designed_row(id="bea_1", name="Bea", filename="bea_1.wav",
                                             description="A brisk synthetic narrator.")]
        timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]
        state = designed_voice(ref_audio="designed_voices/bea_1.wav", age_group="adult")
        voices = {"ALICE": designed_voice(versions={"older": state}, version_timeline=timeline)}
        with design_book(voices, rows=rows) as book:
            write_tone(book.designed / "bea_1.wav", "A brisk synthetic narrator.", SEED)
            body = {"version_id": "older"}
            self.assertEqual(200, book.freeze(book.preview_file(**body), **body).status_code)
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
            saved = book.voices()
            saved["ALICE"]["delivery_lines"] = [assignment(3, "shout"), assignment(1, "shout")]
            book.config.write_text(json.dumps(saved))
            self.assertEqual({3: ["clip_missing"]}, {index: [problem["reason"] for problem in problems]
                                                     for index, problems in get_delivery_clip_problems(
                                                         book.voices(), book.manager.load_chunks()).items()})
            response = book.delete("whisper", version_id="older")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(([], [3]), (response.json()["fallback_lines"], response.json()["refusing_lines"]))
            self.assertEqual(["clip_stale"], [problem["reason"] for problem in get_delivery_clip_problems(
                book.voices(), book.manager.load_chunks())[3]])

    def test_a_base_clip_whose_file_is_gone_is_not_a_fallback(self):
        # Score-3 L-1: generation reads the files too. A base shout record whose file
        # was removed refuses line 3 with file_missing.
        timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]
        voices = {"ALICE": designed_voice(versions={"older": designed_voice(age_group="adult")},
                                          version_timeline=timeline)}
        with design_book(voices) as book:
            body = {"version_id": "older"}
            self.assertEqual(200, book.freeze(book.preview_file(**body), **body).status_code)
            self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
            saved = book.voices()
            saved["ALICE"]["delivery_lines"] = [assignment(3, "shout")]
            book.config.write_text(json.dumps(saved))
            (book.root / saved["ALICE"]["delivery_clips"]["shout"]["ref_audio"]).unlink()
            response = book.delete("whisper", version_id="older")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(([], [3]), (response.json()["fallback_lines"], response.json()["refusing_lines"]))
            self.assertEqual(["file_missing"], [problem["reason"] for problem in get_delivery_clip_problems(
                book.voices(), book.manager.load_chunks())[3]])

    def test_fallback_and_refusing_lines_are_sorted_across_clip_names(self):
        # Score-3 N-4 (mutant H15): lines 2 and 4 ask for shout, line 3 for an unknown
        # clip, so a list built one clip name at a time would not be in line order.
        timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]
        voices = {"ALICE": designed_voice(versions={"older": designed_voice(age_group="adult")},
                                          version_timeline=timeline)}
        for base_shout, fallback, refusing in ((False, [], [2, 3, 4]), (True, [2, 4], [3])):
            with self.subTest(base_shout=base_shout), design_book(voices, speakers=("ALICE",) * 5) as book:
                body = {"version_id": "older"}
                self.assertEqual(200, book.freeze(book.preview_file(**body), **body).status_code)
                if base_shout:
                    self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
                saved = book.voices()
                saved["ALICE"]["delivery_lines"] = [assignment(4, "shout"), assignment(3, "murmur"),
                                                    assignment(2, "shout")]
                # Another voice's refused assignment on line 2 says nothing about ALICE's.
                saved["BOB"] = designed_voice(delivery_lines=[assignment(2)])
                book.config.write_text(json.dumps(saved))
                response = book.delete("whisper", version_id="older")
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual((fallback, refusing),
                                 (response.json()["fallback_lines"], response.json()["refusing_lines"]))

    def test_the_in_use_refusal_reads_correctly_for_one_line(self):
        # Score-1 N1: no "1 lines". English and Spanish put the count after a colon;
        # Japanese and Chinese do not inflect for number.
        with design_book({"ALICE": designed_voice(delivery_lines=[assignment(1)])}) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            response = book.delete("whisper")
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("Lines using this delivery clip: 1. Remove the clip together with those lines' "
                             "assignments, or keep it.", response.json()["detail"])
        catalogs = Path(__file__).parent.parent / "static" / "i18n"
        texts = {locale: json.loads((catalogs / f"ui.{locale}.json").read_text(encoding="utf-8"))[
            "error.voice.delivery_clip_in_use"] for locale in ("en", "es-419", "ja", "zh-CN")}
        self.assertTrue(texts["en"].startswith("Lines using this delivery clip: {count}."))
        self.assertTrue(texts["es-419"].startswith("Líneas que usan este clip de actuación: {count}."))
        for locale in ("ja", "zh-CN"):
            self.assertIn("{count} 行", texts[locale])

    def test_delete_checks_the_book_token_and_malformed_assignments(self):
        with design_book({"ALICE": designed_voice(delivery_lines={"1": "whisper"})}) as book:
            book.config.write_text(json.dumps({"ALICE": designed_voice(delivery_lines=[assignment(1)])}))
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            voices = book.voices()
            voices["ALICE"]["delivery_lines"] = {"1": "whisper"}
            book.config.write_text(json.dumps(voices))
            original = book.config.read_bytes()
            response = book.delete("whisper", clear_lines="true")
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_lines_malformed", response.json()["message_key"])
            response = book.client.delete("/api/voices/ALICE/delivery_clips/whisper",
                                          params={"book_token": "f" * 64})
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("safety.voice.book_changed_before_save", response.json()["message_key"])
            self.assertEqual(422, book.client.delete("/api/voices/ALICE/delivery_clips/whisper").status_code)
            self.assertEqual(original, book.config.read_bytes())
        # Score-2 L-C (mutant S15): a stale token alone, against a well-formed config
        # where the delete would otherwise succeed.
        with design_book() as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            original = book.config.read_bytes()
            response = book.client.delete("/api/voices/ALICE/delivery_clips/whisper",
                                          params={"book_token": "f" * 64})
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("safety.voice.book_changed_before_save", response.json()["message_key"])
            self.assertEqual(original, book.config.read_bytes())
            self.assertEqual(200, book.delete("whisper").status_code)


def _clip_name(book, preview):
    data = (book.designed / "previews" / preview).read_bytes()
    return data, f"ada_1__whisper__{hashlib.sha256(data).hexdigest()[:12]}.wav"


class LockOrderTests(unittest.TestCase):
    def test_a_freeze_holding_the_book_lock_does_not_stall_a_designer_delete(self):
        # The sweep holds the manifest lock and waits for the book lock that a freeze holds.
        # The freeze releases the book lock before it asks for the manifest lock, so both finish
        # at once and the sweep is not skipped. An inverted path would stall both for 10 s and the
        # sweep's fail-safe would quietly keep every file.
        with design_book() as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            preview = book.preview_file("shout")
            f_in_book, d_waiting, has_sound = threading.Event(), threading.Event(), []
            real_require, real_ensure, paused, results = voice_routes._require_script_speaker, \
                pursena_lora_catalog.ensure_book_state, [], {}

            def require(*a, **k):
                if not paused:
                    paused.append(1)
                    f_in_book.set()
                    d_waiting.wait(15)
                    time.sleep(0.3)
                return real_require(*a, **k)

            @contextmanager
            def ensure(*a, **k):
                has_sound.append((book.designed / "ada_1.wav").exists())
                d_waiting.set()
                with real_ensure(*a, **k) as root:
                    yield root

            def delete():
                f_in_book.wait(15)
                results["D"] = book.client.delete("/api/voice_design/ada_1")

            with patch_family(VOICE_ROUTE_MODULES, "_require_script_speaker", side_effect=require), \
                    patch.object(pursena_lora_catalog, "ensure_book_state", ensure), \
                    self.assertNoLogs("AlexandriaUI", logging.WARNING):
                threads = [threading.Thread(target=lambda: results.setdefault("F", book.freeze(preview, "shout"))),
                           threading.Thread(target=delete)]
                start = time.perf_counter()
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(30)
                elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 5)
            self.assertEqual(200, results["D"].status_code, results["D"].text)
            # The freeze reads the list without a lock, just before or just after the delete saves it.
            self.assertIn((results["F"].status_code, results["F"].json()["message_key"]),
                          {(422, "error.voice.delivery_clip_not_designed"),
                           (409, "error.voice.delivery_clip_design_changed")})
            self.assertEqual({True}, set(has_sound))  # the voice is whole while the delete waits
            self.assertEqual([], book.rows())
            self.assertFalse(clip.exists())
            self.assertEqual([], [path.name for path in book.designed.glob("ada_1*.wav")])

    def test_the_manifest_lock_is_never_taken_under_a_book_lock(self):
        # Every manifest-lock acquisition (freeze, Designer delete and its sweep) happens with no
        # book scope held on that thread: the manifest lock stays first in the order.
        held = []
        real_lock = voice_design.file_lock

        def spy(path, *a, **k):
            if os.fspath(path) == voice_design.DESIGNED_VOICES_MANIFEST:
                from book_state_transaction import _held_books
                held.append(tuple(_held_books.get()))
            return real_lock(path, *a, **k)

        with design_book() as book, patch.object(voice_design, "file_lock", side_effect=spy), \
                patch_family(VOICE_ROUTE_MODULES, "file_lock", side_effect=spy):
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            self.assertEqual(200, book.client.delete("/api/voice_design/ada_1").status_code)
        self.assertTrue(held)
        self.assertTrue(all(scopes == () for scopes in held), held)


class CrashLeftoverBoundaryTests(unittest.TestCase):
    def test_a_one_byte_file_under_the_clip_name_is_not_a_leftover(self):
        with design_book() as book:
            preview = book.preview_file()
            _data, name = _clip_name(book, preview)
            (book.designed / name).write_bytes(b"x")
            response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(b"x", (book.designed / name).read_bytes())

    def test_an_empty_folder_under_the_clip_name_is_not_a_leftover(self):
        with design_book() as book:
            preview = book.preview_file()
            _data, name = _clip_name(book, preview)
            (book.designed / name).mkdir()
            response = book.freeze(preview)
            self.assertEqual(409, response.status_code, response.text)
            self.assertTrue((book.designed / name).is_dir())

    def test_a_replaced_leftover_is_removed_when_the_catalogue_write_fails(self):
        with design_book() as book:
            preview = book.preview_file()
            _data, name = _clip_name(book, preview)
            (book.designed / name).write_bytes(b"")
            def failing(path, manifest):
                raise OSError(errno.ENOSPC, "synthetic: disk full")
            with patch_family(VOICE_ROUTE_MODULES, "_save_manifest", side_effect=failing):
                response = book.freeze(preview)
            self.assertEqual(507, response.status_code)
            self.assertEqual("error.voice.disk_full", response.json()["message_key"])
            self.assertFalse((book.designed / name).exists())


class SplitTests(unittest.TestCase):
    timeline = [{"from_index": 2, "from_uid": "u2", "version_id": "older"}]

    def test_an_aliased_speaker_line_falls_back_like_generation(self):
        voices = {"ALICE": designed_voice(versions={"older": designed_voice(age_group="adult")},
                                          version_timeline=self.timeline), "Al": {"alias_of": "ALICE"}}
        with design_book(voices, speakers=("ALICE", "ALICE", "ALICE", "Al", "ALICE")) as book:
            body = {"version_id": "older"}
            self.assertEqual(200, book.freeze(book.preview_file(**body), **body).status_code)
            self.assertEqual(200, book.freeze(book.preview_file("shout"), "shout").status_code)
            saved = book.voices()
            saved["ALICE"]["delivery_lines"] = [assignment(3, "shout")]
            book.config.write_text(json.dumps(saved))
            response = book.delete("whisper", version_id="older")
            self.assertEqual(([3], []), (response.json()["fallback_lines"], response.json()["refusing_lines"]))
            self.assertEqual({}, get_delivery_clip_problems(book.voices(), book.manager.load_chunks()))

    def test_a_state_that_keeps_a_clip_reports_nothing(self):
        voices = {"ALICE": designed_voice(versions={"older": designed_voice(age_group="adult")},
                                          version_timeline=self.timeline)}
        with design_book(voices) as book:
            body = {"version_id": "older"}
            self.assertEqual(200, book.freeze(book.preview_file(**body), **body).status_code)
            self.assertEqual(200, book.freeze(book.preview_file("shout", **body), "shout", **body).status_code)
            saved = book.voices()
            saved["ALICE"]["delivery_lines"] = [assignment(3, "shout")]
            book.config.write_text(json.dumps(saved))
            response = book.delete("whisper", version_id="older")
            self.assertEqual(([], []), (response.json()["fallback_lines"], response.json()["refusing_lines"]))


class SweepFailSafeTests(unittest.TestCase):
    def test_a_saved_book_too_deep_to_parse_keeps_every_file(self):
        with design_book() as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            (book.root / "scripts" / "deep.voice_config.json").write_text("[" * 100000 + "]" * 100000)
            response = book.client.delete("/api/voice_design/ada_1")
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(clip.is_file())

    def test_a_remaining_row_with_a_non_object_clip_entry_does_not_fail_a_delete(self):
        rows = [designed_row(), designed_row(id="zed_1", filename="zed_1.wav", delivery_clips={"whisper": 5})]
        with design_book(rows=rows) as book:
            self.assertEqual(200, book.freeze(book.preview_file()).status_code)
            clip = book.designed / book.rows()[0]["delivery_clips"]["whisper"]["filename"]
            response = book.client.delete("/api/voice_design/ada_1")
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(clip.exists())


if __name__ == "__main__":
    unittest.main()
