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
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
import uuid
import wave
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
import delivery_clips
from core import AppError, handle_app_error
from delivery_clip_design import (get_delivery_design_description, get_design_availability, get_designed_row,
                                  get_validated_delivery_phrase, is_child_voice)
from delivery_clips import get_delivery_clip_problems
from routers import voice_design
from routers import voices as voice_routes
from speaker_traits import CHILD_AGE_GROUPS, UNANCHORED_AGES
from tests.test_delivery_clips import delivery_book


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
        self.manifest.write_text(json.dumps(rows if rows is not None else [designed_row()]))
        self.config.write_text(json.dumps(voices))
        self.state = copy.deepcopy(core.process_state)
        for row in self.state.values():
            row["running"] = False
        for target, name, value in (
                (core, "process_state", self.state), (core, "_task_claims", {}), (core, "_gpu_leases", {}),
                (core, "DATA_DIR", str(self.root)), (core, "llm_is_on_this_gpu", lambda *a, **k: True),
                (voice_design, "DESIGNED_VOICES_DIR", str(self.designed)),
                (voice_design, "DESIGNED_VOICES_MANIFEST", str(self.manifest)),
                (voice_routes, "DESIGNED_VOICES_DIR", str(self.designed))):
            stack.enter_context(patch.object(target, name, value))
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
        cases = []
        for label, voices, rows, version in (
                ("entry age_group child", child_entry, None, None),
                ("version reference_age_group toddler", toddler_version, None, "young"),
                ("row age_group young_child", None, [designed_row(age_group="young_child")], None)):
            cases += [(label, voices, rows, version, "shout", False, 422),
                      (label, voices, rows, version, "shout", True, 200),
                      (label, voices, rows, version, "whisper", False, 200)]
        for age in ("teen", "unknown", "adult"):
            cases.append((f"entry {age}", {"ALICE": designed_voice(age_group=age)}, None, None, "shout", False, 200))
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
            preview = book.preview_file()
            self.assertIsNone(book.engine.calls[0]["language"])
            self.assertEqual(200, book.freeze(preview).status_code)
            self.assertEqual("Chinese", book.rows()[0]["delivery_clips"]["whisper"]["language"])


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
        def edited_row(book):
            preview = book.preview_file()
            real = voice_routes._publish_delivery_clip
            def publish(*args):
                published = real(*args)
                book.manifest.write_text(json.dumps([designed_row(sample_text="An edited synthetic sample.")]))
                return published
            return preview, {"patch": patch.object(voice_routes, "_publish_delivery_clip", side_effect=publish)}
        def name_taken(book):
            preview = book.preview_file()
            sha = hashlib.sha256((book.designed / "previews" / preview).read_bytes()).hexdigest()
            (book.designed / f"ada_1__whisper__{sha[:12]}.wav").write_bytes(b"other bytes")
            return preview, {}
        def manifest_save_fails(book):
            return book.preview_file(), {"patch": patch.object(voice_routes, "_save_manifest",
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
                if setup is not edited_row:
                    self.assertEqual(rows, book.manifest.read_bytes())
                self.assertNotIn("delivery_clips", json.loads(book.manifest.read_text())[0])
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
            with patch.object(voice_routes, "get_book_snapshot_token", side_effect=token):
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
            with patch.object(voice_routes, "_save_delivery_clip_catalogue", side_effect=catalogue):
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


class DesignerLifecycleTests(unittest.TestCase):
    def designer_save(self, book, name, seed):
        response = book.client.post("/api/voice_design/preview", json={
            "description": DESCRIPTION, "sample_text": SAMPLE, "language": "English", "seed": seed})
        self.assertEqual(200, response.status_code, response.text)
        return book.client.post("/api/voice_design/save", json={
            "name": name, "description": DESCRIPTION, "sample_text": SAMPLE, "voice_id": ROW_ID,
            "preview_file": response.json()["audio_url"].rsplit("/", 1)[-1]})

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
            with patch.object(editor, "project_manager", book.manager), \
                    patch.object(editor, "check_global_gpu_lock"), \
                    patch.object(editor, "load_app_config", return_value={}), \
                    patch.object(editor, "register_claimed_background_task") as schedule, \
                    TestClient(app) as client:
                response = client.post("/api/generate_batch", json={"indices": [0, 1]})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn("chunk 1 (ALICE whisper: the clip file is missing)", response.json()["detail"])
            schedule.assert_not_called()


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
            self.assertEqual({"detail": "2 lines use this delivery clip. Remove it together with those lines' "
                                        "assignments, or keep it.",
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
            self.assertEqual(422, book.client.delete("/api/voices/ALICE/delivery_clips/whisper").status_code)
            self.assertEqual(original, book.config.read_bytes())


if __name__ == "__main__":
    unittest.main()
