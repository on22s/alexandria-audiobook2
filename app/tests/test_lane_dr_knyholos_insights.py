"""Regression and property tests for DR-Knyholos-Insights (#4860, #4861, #4862)."""
import asyncio
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
from hypothesis import example, given, strategies as st
import numpy as np

import core
from book_state_transaction import BOOK_STATE_BUSY_DETAIL, BookTransactionError
from epub_publication import get_epub_publication_candidate
from orsted_chapter_headings import (
    UNNUMBERED_CHAPTER_HEADINGS,
    get_chapter_heading_offsets,
    is_keyword_chapter_heading,
    is_numbered_heading,
    is_smart_chapter_text,
    is_titled_chapter_heading,
    is_weak_chapter_heading,
)
from project import ProjectManager, group_into_chunks
from publication_source import get_publication_source_path
from routers import editor, script, scripts_library
from speech_verification import verify_finished_speech
from speech_verification_compare import (
    get_comparison_tokens,
    get_reading_break_positions,
    get_speech_comparison,
)
from speech_verification_receipt import get_pronunciation_ambiguity_regions
from tests import hypothesis_profile  # noqa: F401
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_m4b_cover_admission import image_bytes
from tests.test_upload_publication_source import TEXT as EPUB_TEXT, epub


class SpeechStammerNormalizationTests(unittest.TestCase):
    def test_english_and_russian_stammers_and_drawn_out_dialogue_match_asr(self):
        cases = [
            ("No-o-o!", "No!"),
            ("“No-o-o!”", "No!"),
            ('"D-don’t!"', "Don't!"),
            ('"N-n-no, wait!"', "No, wait!"),
            ("W-what happened?", "What happened?"),
            ("I-I didn’t mean to!", "I didn't mean to!"),
            ("S-s-stop right there, please!", "Stop right there, please!"),
            ("«О-о-ох!»", "Ох!"),
            ("«Н-нет, прошу!»", "Нет, прошу!"),
            ("So-o-o good!", "So good!"),
            ("Ah-h-h, finally!", "Ah, finally!"),
            ("Y-y-yes, I heard you.", "Yes, I heard you."),
            ("St-stop right now!", "Stop right now!"),
            ("N-no-o-o!", "No!"),
            ("С-ст-стой здесь!", "Стой здесь!"),
            ("W-What?!", "What?"),
            ("NO-O-O!", "No!"),
            ("No\u2010o\u2011o!", "No!"),
            ("—W-what happened?—", "What happened?"),
            ("A-a-a!", "A!"),
            ("О-о-о!", "О!"),
            ("No-o!", "No!"),
            ("NO-O!", "No!"),
            ("--No-o-o--", "No"),
            ("Hello--N-n-no!--she cried", "Hello No she cried"),
        ]
        for expected, transcript in cases:
            with self.subTest(expected=expected, transcript=transcript):
                result = get_speech_comparison(expected, transcript)
                self.assertEqual("no_transcript_difference", result["status"])
                self.assertEqual([], result["differences"])
                self.assertEqual(0, result["unmatched_expected"])
                self.assertEqual(0, result["unmatched_observed"])

    def test_non_stammer_hyphenated_compounds_and_reduplications_are_preserved(self):
        compounds = [
            ("well-known", ["well", "known"]),
            ("re-enter", ["re", "enter"]),
            ("e-mail", ["e", "mail"]),
            ("t-shirt", ["t", "shirt"]),
            ("x-ray", ["x", "ray"]),
            ("a-frame", ["a", "frame"]),
            ("mother-in-law", ["mother", "in", "law"]),
            ("twenty-one", ["twenty", "one"]),
            ("co-op", ["co", "op"]),
            ("u-turn", ["u", "turn"]),
            ("c-section", ["c", "section"]),
            ("b-side", ["b", "side"]),
            ("d-day", ["d", "day"]),
            ("D-Day", ["d", "day"]),
            ("a-team", ["a", "team"]),
            ("self-control", ["self", "control"]),
            ("non-stop", ["non", "stop"]),
            ("re-read", ["re", "read"]),
            ("co-chair", ["co", "chair"]),
            ("по-польски", ["по", "польски"]),
            ("Class-S", ["class", "s"]),
            ("CLASS-S", ["class", "s"]),
            ("Model-L", ["model", "l"]),
            ("MODEL-L", ["model", "l"]),
            ("bye-bye", ["bye", "bye"]),
            ("no-no", ["no", "no"]),
            ("r-rated", ["r", "rated"]),
            ("t-test", ["t", "test"]),
            ("T-tests", ["t", "tests"]),
            ("T-tops", ["t", "tops"]),
            ("C-clamps", ["c", "clamps"]),
            ("C-cups", ["c", "cups"]),
            ("B-boys", ["b", "boys"]),
            ("D-Day's", ["d", "day's"]),
            ("S-shape", ["s", "shape"]),
            ("F-flat", ["f", "flat"]),
            ("h-hour", ["h", "hour"]),
            ("в-восьмых", ["в", "восьмых"]),
            ("A-A-1", ["a", "a", "1"]),
            ("1-A-A", ["1", "a", "a"]),
            ("S-S-2", ["s", "s", "2"]),
            ("F-16-c-c", ["f", "16", "c", "c"]),
            ("10-d-done", ["10", "d", "done"]),
            ("ST-stop", ["st", "stop"]),
            ("ST-ST-stop", ["st", "st", "stop"]),
            ("pro-pro-problem", ["pro", "pro", "problem"]),
            ("بَ-ب-ب", ["بَ", "ب", "ب"]),
            ("कि-क-क", ["कि", "क", "क"]),
        ]
        for compound, expected_tokens in compounds:
            with self.subTest(compound=compound):
                self.assertEqual(expected_tokens, get_comparison_tokens(compound))
                spaced = compound.replace("-", " ")
                res = get_speech_comparison(f"We discussed {compound} yesterday.",
                                            f"We discussed {spaced} yesterday.")
                self.assertEqual("no_transcript_difference", res["status"])
                self.assertEqual([], res["differences"])
        deleted = get_speech_comparison("On d-day they arrived early.", "On day they arrived early.")
        self.assertEqual("review", deleted["status"])
        self.assertEqual([["d"]], [r["expected_tokens"] for b in deleted["differences"]
                                   for r in b.get("unambiguous_deletions", [])])
        # Alphanumeric identifiers and pointed words must never silently lose a token.
        id_cmp = get_speech_comparison("Use form A-A-1 today.", "Use form A-1 today.")
        self.assertEqual("review", id_cmp["status"])
        ar_cmp = get_speech_comparison("بَ-ب-ب", "بَ-ب")
        self.assertEqual("review", ar_cmp["status"])
        # Combining marks directly adjacent to hyphen runs stay uncollapsed (valid Arabic/Devanagari).
        self.assertEqual(["ب", "بَ"], get_comparison_tokens("ب-بَ"))
        self.assertEqual(["क", "कि"], get_comparison_tokens("क-कि"))

    def test_real_word_deletion_on_stammered_word_is_still_flagged(self):
        cases = [
            ("W-what happened?", "happened?", ["what"]),
            ("«Н-нет, прошу!»", "Прошу!", ["нет"]),
            ("I-I didn’t mean to!", "didn't mean to!", ["i"]),
            ("S-s-stop right there, please!", "right there, please!", ["stop"]),
        ]
        for expected, transcript, missing in cases:
            with self.subTest(expected=expected):
                result = get_speech_comparison(expected, transcript)
                self.assertEqual("review", result["status"])
                deletions = [row["expected_tokens"]
                             for block in result["differences"]
                             for row in block.get("unambiguous_deletions", [])]
                self.assertEqual([missing], deletions)

    def test_short_stammer_line_avoids_confirmation_pass_and_returns_no_content_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "finished.wav"
            samples = (0.1 * np.sin(np.arange(16000) / 16000 * 2 * np.pi * 300) * 32767).astype("<i2")
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(samples.tobytes())
            clean_acoustic = {
                "status": "ok",
                "voiced_seconds": 0.8,
                "defect_candidates": [],
                "repetition_candidates": [],
            }
            cases = [
                ("No-o-o!", "No."),
                ('"D-don’t!"', "Don't!"),
                ("W-what happened?", "What happened?"),
                ("S-s-stop right there, please!", "Stop right there, please!"),
            ]
            with patch("cpu_asr_scratch.get_cpu_asr_scratch_parent", return_value=root), \
                 patch("speech_verification.get_short_acoustic_evidence", return_value=clean_acoustic), \
                 patch("speech_verification.get_verifier_identity", side_effect=lambda rt, role, cancel: {
                     "role": role,
                     "model": {"sha256": role},
                     "decoder": {"resolved_path": shutil.which("ffmpeg")},
                 }), \
                 patch("speech_verification.transcribe_asr_audio") as transcribe:
                for expected, heard in cases:
                    with self.subTest(expected=expected):
                        transcribe.reset_mock()
                        transcribe.return_value = {"transcription": [{"text": heard}]}
                        report = verify_finished_speech(audio, expected, "English", {}, {})
                        self.assertEqual("no_content_candidate", report["status"], report)
                        self.assertEqual([], report["primary"]["comparison"]["differences"])
                        self.assertNotIn("confirmation", report)
                        self.assertEqual(1, transcribe.call_count)

    def test_reading_break_positions_and_pronunciation_regions_stay_aligned_with_stammers(self):
        source = "W-what... happened?"
        actual = "W-what. happened?"
        positions = get_reading_break_positions(source, actual, [{"type": "collapsed_periods"}])
        self.assertEqual((1,), positions)
        result = get_speech_comparison(actual, "What. Happened?", reading_break_positions=positions)
        self.assertEqual("no_transcript_difference", result["status"])
        self.assertEqual([], result["differences"])
        prep = {"transformations": [{"type": "pronunciation_lexicon",
                                     "substitutions": [{"name": "Aethel", "spoken": "AY thul"}]}]}
        actual_lex = "S-s-stop, AY thul!"
        regions = get_pronunciation_ambiguity_regions(prep, actual_lex)
        self.assertEqual([(1, 3)], regions)
        lex_cmp = get_speech_comparison(actual_lex, "Stop, Ethel!", ambiguous_expected_regions=regions)
        self.assertTrue(any("pronunciation_projection" in b["ambiguity"] for b in lex_cmp["differences"]))

    @given(
        word=st.text(alphabet="bcdfghjklmnpqrstvwxz", min_size=1, max_size=1).flatmap(
            lambda lead: st.text(alphabet="aeiou", min_size=1, max_size=1).flatmap(
                lambda vowel: st.text(alphabet="bcdfghjklmnpqrstvwxz", min_size=2, max_size=5).map(
                    lambda tail: lead + vowel + tail
                )
            )
        ),
        repeats=st.integers(min_value=1, max_value=3),
        drawn=st.integers(min_value=0, max_value=3),
        quote=st.sampled_from(("", '"', "“")),
    )
    @example(word="stop", repeats=2, drawn=0, quote='"')
    @example(word="wait", repeats=1, drawn=2, quote="“")
    def test_property_hyphenated_stammer_and_drawn_out_match_base_word(self, word, repeats, drawn, quote):
        closer = "”" if quote == "“" else quote
        prefix = "-".join([word[0].upper()] + [word[0]] * (repeats - 1))
        suffix = "".join("-" + word[-1] for _ in range(drawn))
        stammered = f"{quote}{prefix}-{word}{suffix}!{closer}"
        result = get_speech_comparison(stammered, f"{word.capitalize()}!")
        self.assertEqual("no_transcript_difference", result["status"])
        self.assertEqual([], result["differences"])

    @given(
        first=st.text(alphabet="abcdefghijklm", min_size=2, max_size=5),
        second=st.text(alphabet="nopqrstuvwxyz", min_size=2, max_size=5),
    )
    @example(first="well", second="known")
    @example(first="self", second="control")
    def test_property_distinct_hyphenated_words_never_collapse(self, first, second):
        self.assertEqual([first, second], get_comparison_tokens(f"{first}-{second}"))


class M4bCoverBookSwitchTests(unittest.TestCase):
    @contextlib.contextmanager
    def workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            uploads = root / "uploads"
            scripts.mkdir()
            uploads.mkdir()
            app = FastAPI()
            app.include_router(editor.router)
            app.include_router(script.router)
            app.include_router(scripts_library.router)
            with patch_family(get_editor_family(), "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(core, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(core, "UPLOADS_DIR", str(uploads)), \
                 patch.object(core, "process_state", {"script": {"running": False}}), \
                 patch.object(core, "_task_claims", {}), \
                 patch.object(core, "_gpu_leases", {}), \
                 patch.object(scripts_library, "DATA_DIR", str(root)), \
                 patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(scripts_library, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(scripts_library, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(scripts_library, "CHUNKS_PATH", str(root / "chunks.json")), \
                 patch.object(scripts_library, "AUDIOBOOK_PATH", str(root / "cloned_audiobook.mp3")), \
                 patch.object(scripts_library, "M4B_PATH", str(root / "audiobook.m4b")), \
                 patch.object(scripts_library, "process_state", {}):
                yield root, scripts, uploads, app

    def test_scripts_load_clears_cover_on_different_book_and_preserves_on_same_book(self):
        with self.workspace() as (root, scripts, _uploads, app), TestClient(app) as client:
            (scripts / "book_a.json").write_text('[{"speaker":"NARRATOR","text":"Book A."}]', encoding="utf-8")
            (scripts / "book_b.json").write_text('[{"speaker":"NARRATOR","text":"Book B."}]', encoding="utf-8")
            load_a = client.post("/api/scripts/load", json={"name": "book_a"})
            self.assertEqual(200, load_a.status_code, load_a.text)

            cover_payload = image_bytes("PNG")
            uploaded = client.post("/api/m4b_cover", files={"file": ("cover.png", cover_payload, "image/png")})
            self.assertEqual(200, uploaded.status_code, uploaded.text)
            cover_path = root / "m4b_cover.jpg"
            self.assertEqual(cover_payload, cover_path.read_bytes())

            preview_a = client.get("/api/m4b_publication").json()
            self.assertTrue(preview_a["uploaded_cover"]["present"])
            cover_sha = preview_a["uploaded_cover"]["sha256"]

            # Reloading the SAME book preserves its uploaded cover.
            reload_a = client.post("/api/scripts/load", json={"name": "book_a"})
            self.assertEqual(200, reload_a.status_code, reload_a.text)
            self.assertTrue(cover_path.exists())
            self.assertEqual(cover_payload, cover_path.read_bytes())

            # Switching to a DIFFERENT saved book clears Book A's uploaded cover.
            load_b = client.post("/api/scripts/load", json={"name": "book_b"})
            self.assertEqual(200, load_b.status_code, load_b.text)
            self.assertFalse(cover_path.exists())

            preview_b = client.get("/api/m4b_publication").json()
            self.assertFalse(preview_b["uploaded_cover"]["present"])
            self.assertIsNone(preview_b["uploaded_cover"]["sha256"])
            stale_preview = client.get("/api/m4b_cover/preview", params={
                "expected_book_token": preview_b["book_token"],
                "sha256": cover_sha,
            })
            self.assertEqual(409, stale_preview.status_code)

    def test_scripts_load_refusal_preserves_existing_cover(self):
        with self.workspace() as (root, scripts, _uploads, app), TestClient(app) as client:
            (scripts / "book_a.json").write_text('[{"speaker":"NARRATOR","text":"Book A."}]', encoding="utf-8")
            (scripts / "book_bad.json").write_text("{not-json", encoding="utf-8")
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "book_a"}).status_code)
            cover_payload = image_bytes("PNG")
            self.assertEqual(200, client.post(
                "/api/m4b_cover", files={"file": ("cover.png", cover_payload, "image/png")}).status_code)
            bad = client.post("/api/scripts/load", json={"name": "book_bad"})
            self.assertEqual(400, bad.status_code)
            self.assertEqual(cover_payload, (root / "m4b_cover.jpg").read_bytes())

    def test_upload_and_select_upload_clear_cover_on_different_book_and_preserve_on_same_book(self):
        with self.workspace() as (root, _scripts, _uploads, app), TestClient(app) as client:
            cover_path = root / "m4b_cover.jpg"
            up_a = client.post("/api/upload", files={"file": ("book_a.txt", b"Alpha story text.", "text/plain")})
            self.assertEqual(200, up_a.status_code, up_a.text)

            cover_a = image_bytes("PNG")
            self.assertEqual(200, client.post(
                "/api/m4b_cover", files={"file": ("a.png", cover_a, "image/png")}).status_code)
            self.assertEqual(cover_a, cover_path.read_bytes())

            # Re-selecting the same upload preserves the uploaded cover.
            reselect_a = client.post("/api/uploads/select", json={"filename": "book_a.txt"})
            self.assertEqual(200, reselect_a.status_code, reselect_a.text)
            self.assertEqual(cover_a, cover_path.read_bytes())

            # Re-uploading identical bytes of the active book preserves the uploaded cover.
            reup_a = client.post("/api/upload", files={"file": ("book_a.txt", b"Alpha story text.", "text/plain")})
            self.assertEqual(200, reup_a.status_code, reup_a.text)
            self.assertTrue(reup_a.json()["reused"])
            self.assertEqual(cover_a, cover_path.read_bytes())

            # Uploading another book with select_active=False does not rotate active book or clear cover.
            up_b_inactive = client.post(
                "/api/upload?select_active=false",
                files={"file": ("book_b.txt", b"Beta story text.", "text/plain")},
            )
            self.assertEqual(200, up_b_inactive.status_code, up_b_inactive.text)
            self.assertEqual(cover_a, cover_path.read_bytes())

            # Selecting book_b switches the active book and clears Book A's cover.
            sel_b = client.post("/api/uploads/select", json={"filename": "book_b.txt"})
            self.assertEqual(200, sel_b.status_code, sel_b.text)
            self.assertFalse(cover_path.exists())

            # Upload a cover for Book B, then upload a new EPUB (Book C) as active.
            cover_b = image_bytes("JPEG")
            self.assertEqual(200, client.post(
                "/api/m4b_cover", files={"file": ("b.jpg", cover_b, "image/jpeg")}).status_code)
            self.assertTrue(cover_path.exists())

            epub_bytes = epub(title="Book C", cover=image_bytes("PNG"))
            up_c = client.post("/api/upload", files={"file": ("book_c.epub", epub_bytes, "application/epub+zip")})
            self.assertEqual(200, up_c.status_code, up_c.text)
            self.assertFalse(cover_path.exists())

            # Book C's publication preview shows no stale uploaded cover, and its EPUB cover resolves cleanly.
            preview_c = client.get("/api/m4b_publication").json()
            self.assertFalse(preview_c["uploaded_cover"]["present"])
            resolve_c = client.post("/api/m4b_publication/resolve", json={
                "expected_book_token": preview_c["book_token"],
                "expected_revision": preview_c["revision"],
                "origin_id": preview_c["candidates"][0]["id"],
                "select_cover": True,
            })
            self.assertEqual(200, resolve_c.status_code, resolve_c.text)
            self.assertIsNotNone(resolve_c.json()["cover_selection"])

            # Verify companion candidate shape still uses EPUB_TEXT digest without interference.
            source_c = Path(up_c.json()["path"])
            companion_c = Path(get_publication_source_path(source_c))
            expected_candidate = get_epub_publication_candidate(
                epub_bytes, filename="book_c.epub", text_sha256=hashlib.sha256(EPUB_TEXT).hexdigest()
            )
            self.assertEqual(expected_candidate["id"], json.loads(companion_c.read_text())["candidates"][0]["id"])

            # Rebind and changed-bytes cover boundaries on book_a.txt with a published binding.
            from book_state_transaction import get_book_operation_token
            from script_selection_binding import BINDING_NAME, make_script_selection_binding
            sel_a = client.post("/api/uploads/select", json={"filename": "book_a.txt"})
            self.assertEqual(200, sel_a.status_code, sel_a.text)
            script_bytes = b'[{"speaker":"NARRATOR","text":"Alpha story text."}]'
            (root / "annotated_script.json").write_bytes(script_bytes)
            src_a = _uploads / "book_a.txt"
            tok_a = get_book_operation_token(root)
            binding = make_script_selection_binding(
                tok_a, hashlib.sha256(src_a.read_bytes()).hexdigest(), script_bytes, source_path=str(src_a)
            )
            (root / BINDING_NAME).write_text(json.dumps(binding), encoding="utf-8")
            state_a = json.loads((root / "state.json").read_text(encoding="utf-8"))
            state_a.pop("script_selection_pending", None)
            (root / "state.json").write_text(json.dumps(state_a), encoding="utf-8")
            self.assertEqual(200, client.post("/api/scripts/save", json={"name": "book_a"}).status_code)
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "book_a"}).status_code)
            self.assertEqual(200, client.post(
                "/api/m4b_cover", files={"file": ("a2.png", cover_a, "image/png")}).status_code)
            # Selecting byte-identical uploads/book_a.txt rebinds the saved script and keeps the cover.
            rebind_a = client.post("/api/uploads/select", json={"filename": "book_a.txt"})
            self.assertEqual(200, rebind_a.status_code, rebind_a.text)
            self.assertEqual(cover_a, cover_path.read_bytes())
            # Modifying uploads/book_a.txt bytes in place invalidates same_bytes and clears the cover.
            src_a.write_bytes(b"Alpha story text modified!")
            changed_a = client.post("/api/uploads/select", json={"filename": "book_a.txt"})
            self.assertEqual(200, changed_a.status_code, changed_a.text)
            self.assertFalse(cover_path.exists())

    def test_upload_and_delete_m4b_cover_coordinate_with_book_state_and_delete_is_idempotent(self):
        with self.workspace() as (root, _scripts, _uploads, app), TestClient(app) as client:
            cover_path = root / "m4b_cover.jpg"
            payload = image_bytes("PNG")

            # Deleting when absent is idempotent.
            absent_del = client.delete("/api/m4b_cover")
            self.assertEqual(200, absent_del.status_code, absent_del.text)
            self.assertEqual({"status": "removed"}, absent_del.json())

            # Upload then delete normally.
            self.assertEqual(200, client.post(
                "/api/m4b_cover", files={"file": ("cover.png", payload, "image/png")}).status_code)
            self.assertTrue(cover_path.exists())
            ok_del = client.delete("/api/m4b_cover")
            self.assertEqual(200, ok_del.status_code, ok_del.text)
            self.assertFalse(cover_path.exists())

            # Concurrent FileNotFoundError on os.remove is suppressed idempotently.
            cover_path.write_bytes(payload)
            with patch.object(editor.os, "remove", side_effect=FileNotFoundError("vanished")):
                racy_del = client.delete("/api/m4b_cover")
            self.assertEqual(200, racy_del.status_code, racy_del.text)
            self.assertEqual({"status": "removed"}, racy_del.json())

            # Busy book-state lock returns 409 without mutating the cover on POST or DELETE.
            cover_path.write_bytes(payload)
            with patch("routers.ariel_batch_audio.ensure_book_state", side_effect=TimeoutError("busy")):
                busy_post = client.post("/api/m4b_cover", files={"file": ("cover.png", image_bytes("JPEG"), "image/jpeg")})
                busy_del = client.delete("/api/m4b_cover")
            self.assertEqual(409, busy_post.status_code, busy_post.text)
            self.assertEqual(409, busy_del.status_code, busy_del.text)
            self.assertEqual(BOOK_STATE_BUSY_DETAIL, busy_post.json()["detail"])
            self.assertEqual(BOOK_STATE_BUSY_DETAIL, busy_del.json()["detail"])
            self.assertEqual(payload, cover_path.read_bytes())

            # Damaged active book transaction returns handled 500 without mutating the cover or leaking paths.
            (root / ".active_book_transaction.json").write_bytes(b"damaged-journal")
            bad_post = client.post("/api/m4b_cover", files={"file": ("cover.png", image_bytes("JPEG"), "image/jpeg")})
            bad_del = client.delete("/api/m4b_cover")
            self.assertEqual(500, bad_post.status_code, bad_post.text)
            self.assertEqual(500, bad_del.status_code, bad_del.text)
            self.assertEqual(BookTransactionError.DETAIL, bad_post.json()["detail"])
            self.assertEqual(BookTransactionError.DETAIL, bad_del.json()["detail"])
            self.assertNotIn(str(root), bad_post.text)
            self.assertNotIn(str(root), bad_del.text)
            self.assertEqual(payload, cover_path.read_bytes())
            (root / ".active_book_transaction.json").unlink()

            # Plain ValueError admission refusal (e.g. aliased/swapped DATA_DIR) maps to 409, never 500.
            with patch("routers.ariel_batch_audio.ensure_book_state",
                       side_effect=ValueError("Book root must be a direct directory without aliased ancestors")):
                alias_post = client.post("/api/m4b_cover", files={"file": ("cover.png", image_bytes("JPEG"), "image/jpeg")})
                alias_del = client.delete("/api/m4b_cover")
            self.assertEqual(409, alias_post.status_code, alias_post.text)
            self.assertEqual(409, alias_del.status_code, alias_del.text)
            self.assertNotIn(str(root), alias_post.text)
            self.assertNotIn(str(root), alias_del.text)
            self.assertEqual(payload, cover_path.read_bytes())

    def test_delete_m4b_cover_runs_book_state_off_event_loop(self):
        with self.workspace() as (root, _scripts, _uploads, app):
            @app.get("/ping")
            async def ping():
                return {"ok": True}

            (root / "m4b_cover.jpg").write_bytes(image_bytes("PNG"))
            entered, release = threading.Event(), threading.Event()
            original = __import__("book_state_transaction").ensure_book_state

            @contextlib.contextmanager
            def paused(*args, **kwargs):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("fixture not released")
                with original(*args, **kwargs) as value:
                    yield value

            async def run():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                    task = asyncio.create_task(client.delete("/api/m4b_cover"))
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                        self.assertEqual(200, (await client.get("/ping")).status_code)
                        self.assertFalse(task.done())
                    finally:
                        release.set()
                        resp = await task
                    self.assertEqual(200, resp.status_code, resp.text)

            with patch("routers.ariel_batch_audio.ensure_book_state", side_effect=paused):
                asyncio.run(run())
            self.assertFalse((root / "m4b_cover.jpg").exists())


class RussianChapterHeadingsTests(unittest.TestCase):
    def test_russian_numbered_headings_recognized(self):
        for heading in (
            "Глава 1",
            "Глава 1.",
            "Глава IV",
            "ГЛАВА XII.",
            "Часть 1",
            "Часть 2",
            "Книга 1",
            "Том 1",
            "Акт 1",
            "Раздел 1",
        ):
            with self.subTest(heading=heading):
                self.assertTrue(is_numbered_heading(heading))
                self.assertTrue(is_keyword_chapter_heading(heading))
                self.assertTrue(is_smart_chapter_text(heading))
                offsets = get_chapter_heading_offsets(f"Текст до.\n\n{heading}\n\nТекст после.")
                self.assertEqual([heading.casefold()], list(offsets.values()))
        for non_heading in ("Главный 1", "Частью 2", "Томный 1", "Глава 1. Утро", "Глава 1. и он пошел дальше."):
            with self.subTest(non_heading=non_heading):
                self.assertFalse(is_numbered_heading(non_heading))

    def test_russian_titled_headings_and_lowercase_sentence_guards(self):
        positives = (
            "Глава 1. Утро",
            "Глава 2: Возвращение",
            "Глава 3 — Буря",
            "Глава 3 - Буря",
            "Глава 3 – Буря",
            "Глава IV. Рассвет",
            "Часть 1. Начало",
            "Книга 2: Путь",
            "Том 1 — Зима",
            "Акт 1: Завязка",
            "Раздел 2. Итоги",
            "Пролог: Пепел",
            "Пролог. Пепел",
            "Эпилог — Тишина",
            "Введение: Основы",
            "Заключение. Итог",
            "Предисловие: От автора",
            "Послесловие. Заметки",
            "Интерлюдия: Сон",
            "Глава первая. Утро",
            "Часть вторая: Буря",
            "Глава 1. «Утро»",
        )
        for text in positives:
            with self.subTest(positive=text):
                self.assertTrue(is_titled_chapter_heading(text))
                self.assertTrue(is_keyword_chapter_heading(text))
                offsets = get_chapter_heading_offsets(f"{text}\n\nНаступило тихое утро в деревне.")
                self.assertEqual({0: text.casefold()}, offsets)

        negatives = (
            "Глава 1. и он пошел дальше.",
            "Глава 1. и он пошел дальше",
            "Глава 2. когда наступило утро",
            "Часть 1: и начался дождь",
            "Пролог — но никто не пришел",
            "Глава 1 - затем они ушли",
            "Глава 1. Утро наступило.",
            "Глава 2: Он ушел!",
            "Глава 3 — Кто там?",
            "Глава 1: Буря —",
            "Глава 1-3",
            "Глава iv. Утро",
            "Глава 1.5",
            "Глава 1. Утро\nПродолжение",
            "Глава 1. " + "Длинное слово " * 10,
            # English period regression guards: must stay False.
            "Chapter 1. He walked away.",
            "Chapter 3. He said it was over",
        )
        for text in negatives:
            with self.subTest(negative=text):
                self.assertFalse(is_titled_chapter_heading(text))

    def test_russian_unnumbered_and_weak_headings(self):
        for heading in ("Пролог", "Эпилог", "Введение", "Заключение", "Предисловие", "Послесловие"):
            with self.subTest(unnumbered=heading):
                self.assertIn(heading.casefold(), UNNUMBERED_CHAPTER_HEADINGS)
                offsets = get_chapter_heading_offsets(f"{heading}\n\nСпокойная ночь опустилась на город.")
                self.assertEqual({0: heading.casefold()}, offsets)
                # Not standalone -> not split as heading.
                inline = get_chapter_heading_offsets(f"Строка выше\n{heading}\nСтрока ниже")
                self.assertEqual({}, inline)

        for weak in (
            "Интерлюдия",
            "Предисловие",
            "Послесловие",
            "Глава первая",
            "Часть вторая",
            "Том первый",
            "Книга третья",
            "Акт второй",
            "Раздел четвёртый",
        ):
            with self.subTest(weak=weak):
                self.assertTrue(is_weak_chapter_heading(weak))

        for prose in ("Том пошёл домой.", "Глава города молчал", "Введение нового правила"):
            with self.subTest(prose=prose):
                self.assertFalse(is_weak_chapter_heading(prose))
                self.assertEqual({}, get_chapter_heading_offsets(prose))

    def test_russian_book_end_to_end_chunk_and_chapter_grouping(self):
        prose = "Утренний туман медленно поднимался над рекой, и тихая дорога вела к старому мосту."
        speech = "«Мы успеем до заката», — тихо сказал путник."
        entries = [
            {"speaker": "NARRATOR", "text": f"Пролог\n\n{prose}", "instruct": ""},
            {"speaker": "NARRATOR", "text": f"Глава 1. Утро\n\n{prose}\n\n{speech}", "instruct": "", "spoken": True},
            {"speaker": "NARRATOR", "text": f"Глава 2: Возвращение\n\n{prose}", "instruct": ""},
            {"speaker": "NARRATOR", "text": f"Глава 3 — Буря\n\n{prose}", "instruct": ""},
            {"speaker": "NARRATOR", "text": f"Глава IV\n\n{prose}", "instruct": ""},
            {"speaker": "NARRATOR", "text": f"Эпилог\n\n{prose}", "instruct": ""},
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            chunks = group_into_chunks(entries)
            groups = ProjectManager(tempfile.gettempdir())._chapter_groups(chunks, False)
        self.assertEqual(
            ["Пролог", "Глава 1. Утро", "Глава 2: Возвращение", "Глава 3 — Буря", "Глава IV", "Эпилог"],
            [title for title, _, _ in groups],
        )

    @given(
        keyword=st.sampled_from(("Глава", "Часть", "Книга", "Том", "Акт", "Раздел")),
        number=st.one_of(st.integers(1, 200).map(str), st.sampled_from(("I", "II", "IV", "IX", "XII"))),
        sep=st.sampled_from((". ", ": ", " — ", " - ")),
        title_word=st.text(alphabet="абвгдежзиклмнопрстуфхцчшщэюя", min_size=3, max_size=12),
    )
    @example(keyword="Глава", number="1", sep=". ", title_word="утро")
    @example(keyword="Глава", number="IV", sep=" — ", title_word="буря")
    def test_property_russian_titled_headings_enforce_case_and_sentence_guards(
        self, keyword, number, sep, title_word
    ):
        titled = f"{keyword} {number}{sep}{title_word.capitalize()}"
        self.assertTrue(is_titled_chapter_heading(titled))
        self.assertFalse(is_titled_chapter_heading(f"{keyword} {number}{sep}{title_word}"))
        for stop in (".", "!", "?"):
            self.assertFalse(is_titled_chapter_heading(titled + stop))
        self.assertFalse(is_titled_chapter_heading(f"Chapter {number}. {title_word.capitalize()}"))


if __name__ == "__main__":
    unittest.main()
