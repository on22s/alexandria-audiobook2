"""AA2 read-along sidecar (#1720) — builder, validator, negative controls."""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from readalong_sidecar import (
    build_readalong_sidecar,
    get_validated_sidecar,
    map_word_spans_to_frames,
    MAX_SIDECAR_BYTES,
)
from tests.refactor_patch_helpers import get_editor_family, patch_family



def _binding():
    return {"audio_sha256": hashlib.sha256(b"exported-mp3").hexdigest(),
            "audio_bytes": 12, "sample_rate": 24000, "channels": 1,
            "sample_width": 2, "frames": 48000}


def _entries():
    return [
        {"index": 0, "section": "sec-0001", "speaker": "Narrator",
         "text": "Hello world.", "start_frame": 0, "end_frame": 24000,
         "pause_frames_after": 240, "status": "missing", "words": None},
        {"index": 1, "section": "sec-0001", "speaker": "Narrator",
         "text": "Second line.", "start_frame": 24240, "end_frame": 48000,
         "pause_frames_after": 0, "status": "missing", "words": None},
    ]


class ReadalongSidecarTests(unittest.TestCase):
    def test_audio_hash_rejects_directory_without_opening_it(self):
        from readalong_sidecar import get_audio_file_sha256
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                get_audio_file_sha256(tmp)

    def test_audio_hash_checks_open_descriptor_version(self):
        import readalong_sidecar as sidecar
        from unittest.mock import patch
        import builtins
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'audio.mp3'
            path.write_bytes(b'original audio')
            original = builtins.open
            mutated = []
            def mutate(stream, limit, check_active=None):
                with original(path, 'wb') as writer:
                    writer.write(b'changed audio with a different size')
                mutated.append(True)
                return 'a' * 64, 13
            with patch('audio_source_io.read_bounded_audio_hash', side_effect=mutate):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    sidecar.get_audio_file_sha256(path)
            self.assertEqual([True], mutated)

    def test_roundtrip_without_text(self):
        doc, raw = build_readalong_sidecar(entries=_entries(), binding=_binding(),
                                           includes_text=False)
        self.assertEqual("aa2-readalong-sidecar", doc["schema"])
        self.assertFalse(doc["includes_text"])
        self.assertTrue(all(e["text"] is None for e in doc["entries"]))
        parsed = get_validated_sidecar(raw, expected_audio_sha256=_binding()["audio_sha256"])
        self.assertEqual(2, len(parsed["entries"]))
        self.assertEqual(1, len(parsed["sections"]))

    def test_roundtrip_with_text_and_words(self):
        entries = _entries()
        entries[0] = {**entries[0], "status": "aligned-estimated",
                      "words": [{"from": 0, "to": 5, "start_frame": 100, "end_frame": 1000}]}
        doc, raw = build_readalong_sidecar(entries=entries, binding=_binding(), includes_text=True)
        self.assertTrue(doc["includes_text"])
        self.assertEqual("Hello world.", doc["entries"][0]["text"])
        get_validated_sidecar(raw)

    def test_wrong_audio_rejected(self):
        _doc, raw = build_readalong_sidecar(entries=_entries(), binding=_binding(), includes_text=False)
        with self.assertRaises(ValueError):
            get_validated_sidecar(raw, expected_audio_sha256=hashlib.sha256(b"other").hexdigest())

    def test_malformed_and_oversized_rejected(self):
        with self.assertRaises(ValueError):
            get_validated_sidecar(b"not json", expected_audio_sha256=None)
        with self.assertRaises(ValueError):
            get_validated_sidecar(b"x" * (MAX_SIDECAR_BYTES + 1))

    def test_corrupted_frames_rejected(self):
        _doc, raw = build_readalong_sidecar(entries=_entries(), binding=_binding(), includes_text=False)
        doc = json.loads(raw)
        doc["entries"][0]["end_frame"] = 999999
        with self.assertRaises(ValueError):
            get_validated_sidecar(json.dumps(doc).encode())

    def test_overlapping_entries_rejected(self):
        _doc, raw = build_readalong_sidecar(entries=_entries(), binding=_binding(), includes_text=False)
        doc = json.loads(raw)
        doc["entries"][1]["start_frame"] = 100
        with self.assertRaises(ValueError):
            get_validated_sidecar(json.dumps(doc).encode())

    def test_forbidden_disclosure_rejected(self):
        _doc, raw = build_readalong_sidecar(entries=_entries(), binding=_binding(), includes_text=False)
        doc = json.loads(raw)
        doc["entries"][0]["audio_path"] = "C:/secret/book.mp3"
        with self.assertRaises(ValueError):
            get_validated_sidecar(json.dumps(doc).encode())

    def test_unsupported_schema_rejected(self):
        with self.assertRaises(ValueError):
            get_validated_sidecar(json.dumps({"schema": "other", "version": 1,
                                              "binding": {"audio_sha256": "0" * 64, "frames": 10},
                                              "entries": []}).encode())

    def test_saturation_ambiguous_never_invents_words(self):
        cached = {"spans": [{"from": 0, "to": 5, "start": 0.0, "end": 1.0},
                            {"from": 6, "to": 11, "start": 0.0, "end": 1.0}],
                  "duration": 2.0}
        words, status = map_word_spans_to_frames(cached, None, (1, 24000, 2), 0, 24000)
        self.assertIsNone(words)
        self.assertEqual("ambiguous", status)

    def test_word_map_bounds(self):
        cached = {"spans": [{"from": 0, "to": 5, "start": 0.25, "end": 1.0}], "duration": 2.0}
        words, status = map_word_spans_to_frames(cached, None, (1, 24000, 2), 1000, 1000 + 48000,
                                                 trim_head_seconds=0.0)
        self.assertEqual("aligned-estimated", status)
        self.assertTrue(words[0]["start_frame"] >= 1000)
        self.assertTrue(words[0]["end_frame"] <= 49000)

    def test_word_map_without_true_trim_is_ambiguous(self):
        cached = {"spans": [{"from": 0, "to": 5, "start": 0.25, "end": 1.0}], "duration": 2.0}
        words, status = map_word_spans_to_frames(cached, None, (1, 24000, 2), 1000, 1000 + 48000)
        self.assertIsNone(words)
        self.assertEqual("ambiguous", status)

    def test_bookmarks_match_each_section_in_multi_section_sidecar(self):
        binding = {**_binding(), "frames": 72000}
        entries = [
            {"index": 0, "section": "sec-0001", "speaker": "Narrator",
             "text": "Opening line.", "start_frame": 0, "end_frame": 12000,
             "pause_frames_after": 0, "status": "chunk-estimated", "words": None},
            {"index": 1, "section": "sec-0001", "speaker": "Narrator",
             "text": "Second line.", "start_frame": 12000, "end_frame": 24000,
             "pause_frames_after": 240, "status": "chunk-estimated", "words": None},
            {"index": 2, "section": "sec-0002", "speaker": "Narrator",
             "text": "Middle line.", "start_frame": 24240, "end_frame": 48000,
             "pause_frames_after": 240, "status": "chunk-estimated", "words": None},
            {"index": 3, "section": "sec-0003", "speaker": "Narrator",
             "text": "Closing line.", "start_frame": 48240, "end_frame": 72000,
             "pause_frames_after": 0, "status": "chunk-estimated", "words": None},
        ]
        doc, raw = build_readalong_sidecar(
            entries=entries, binding=binding, includes_text=True
        )
        parsed = get_validated_sidecar(raw, expected_audio_sha256=binding["audio_sha256"])
        expected_bookmarks = [
            {"id": "bm-0000", "label": "Section 0001",
             "start_frame": 0, "end_frame": 24000, "section": "sec-0001"},
            {"id": "bm-0001", "label": "Section 0002",
             "start_frame": 24240, "end_frame": 48000, "section": "sec-0002"},
            {"id": "bm-0002", "label": "Section 0003",
             "start_frame": 48240, "end_frame": 72000, "section": "sec-0003"},
        ]
        self.assertEqual(expected_bookmarks, doc["bookmarks"])
        self.assertEqual(expected_bookmarks, parsed["bookmarks"])

    def test_bookmarks_match_out_of_order_and_interleaved_sections(self):
        binding = {**_binding(), "frames": 4000}
        entries = [
            {"index": 0, "section": "sec-0010", "speaker": "Narrator",
             "text": None, "start_frame": 0, "end_frame": 1000,
             "pause_frames_after": 0, "status": "missing", "words": None},
            {"index": 1, "section": "sec-0002", "speaker": "Narrator",
             "text": None, "start_frame": 1000, "end_frame": 2000,
             "pause_frames_after": 0, "status": "missing", "words": None},
            {"index": 2, "section": "sec-0010", "speaker": "Narrator",
             "text": None, "start_frame": 2000, "end_frame": 3000,
             "pause_frames_after": 0, "status": "missing", "words": None},
            {"index": 3, "section": "sec-0005", "speaker": "Narrator",
             "text": None, "start_frame": 3000, "end_frame": 4000,
             "pause_frames_after": 0, "status": "missing", "words": None},
        ]
        doc, raw = build_readalong_sidecar(
            entries=entries, binding=binding, includes_text=False
        )
        parsed = get_validated_sidecar(raw, expected_audio_sha256=binding["audio_sha256"])
        expected_bookmarks = [
            {"id": "bm-0000", "label": "Section 0002",
             "start_frame": 1000, "end_frame": 2000, "section": "sec-0002"},
            {"id": "bm-0001", "label": "Section 0005",
             "start_frame": 3000, "end_frame": 4000, "section": "sec-0005"},
            {"id": "bm-0002", "label": "Section 0010",
             "start_frame": 0, "end_frame": 3000, "section": "sec-0010"},
        ]
        self.assertEqual(
            ["sec-0002", "sec-0005", "sec-0010"],
            [section["id"] for section in parsed["sections"]],
        )
        self.assertEqual(expected_bookmarks, doc["bookmarks"])
        self.assertEqual(expected_bookmarks, parsed["bookmarks"])

    def test_bookmarks_single_section_and_short_section_ids(self):
        single_doc, single_raw = build_readalong_sidecar(
            entries=_entries(), binding=_binding(), includes_text=False
        )
        single_parsed = get_validated_sidecar(
            single_raw, expected_audio_sha256=_binding()["audio_sha256"]
        )
        self.assertEqual(
            [{"id": "bm-0000", "label": "Section 0001",
              "start_frame": 0, "end_frame": 48000, "section": "sec-0001"}],
            single_parsed["bookmarks"],
        )
        self.assertEqual(single_doc["bookmarks"], single_parsed["bookmarks"])

        short_ids = ["a", "b2", "c03", "d004", "chapter-9999"]
        binding = {**_binding(), "frames": 5000}
        entries = [
            {"index": i, "section": sid, "speaker": "Narrator",
             "text": None, "start_frame": i * 1000, "end_frame": (i + 1) * 1000,
             "pause_frames_after": 0, "status": "missing", "words": None}
            for i, sid in enumerate(short_ids)
        ]
        doc, raw = build_readalong_sidecar(
            entries=entries, binding=binding, includes_text=False
        )
        parsed = get_validated_sidecar(raw, expected_audio_sha256=binding["audio_sha256"])
        expected_labels = [
            ("a", "Section a"),
            ("b2", "Section b2"),
            ("c03", "Section c03"),
            ("chapter-9999", "Section 9999"),
            ("d004", "Section d004"),
        ]
        self.assertEqual(len(expected_labels), len(parsed["bookmarks"]))
        for i, ((sid, label), section, bookmark) in enumerate(
            zip(expected_labels, parsed["sections"], parsed["bookmarks"], strict=True)
        ):
            self.assertEqual(f"bm-{i:04d}", bookmark["id"])
            self.assertEqual(sid, section["id"])
            self.assertEqual(sid, bookmark["section"])
            self.assertEqual(label, bookmark["label"])
            self.assertEqual(section["start_frame"], bookmark["start_frame"])
            self.assertEqual(section["end_frame"], bookmark["end_frame"])
        self.assertEqual(doc["bookmarks"], parsed["bookmarks"])


class ReadalongExportTimelineTests(unittest.TestCase):
    def test_sidecar_build_binds_to_timeline_frames(self):
        from pydub import AudioSegment
        from project import ProjectManager

        def clip(frames=2400):
            return AudioSegment(data=b"\x00\x20" * frames, sample_width=2, frame_rate=24000, channels=1)

        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            chunks = [{"id": i, "speaker": "Narrator", "text": "Hello world.", "uid": f"u{i}",
                       "audio_path": f"clip{i}.wav", "audio_revision": f"r{i}"} for i in range(2)]
            # Actual source state so the required app receipt can bind.
            (Path(tmp) / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
            book = Path(tmp) / "book.txt"
            book.write_bytes(b"Hello world. Hello world.")
            (Path(tmp) / "state.json").write_text(
                json.dumps({"input_file_path": str(book)}), encoding="utf-8")
            (Path(tmp) / "annotated_script.json").write_text("[]", encoding="utf-8")
            manager._load_chunks_with_audio = lambda **kwargs: (
                [(chunks[0], clip()), (chunks[1], clip())], 0)
            manager._load_pause_defaults = lambda: (10, 10)
            manager.load_chunks = lambda: chunks
            (Path(tmp) / "cloned_audiobook.mp3").write_bytes(b"exported-mp3")
            stale_sha = hashlib.sha256(b"exported-mp3").hexdigest()
            from readalong_export import build_sidecar_export
            ok, msg = build_sidecar_export(manager, lambda: False, includes_text=False,
                                           audio_path=str(Path(tmp) / "cloned_audiobook.mp3"))
            self.assertTrue(ok, msg)
            from readalong_export import get_sidecar_output_path
            raw_sidecar = Path(get_sidecar_output_path(tmp)).read_bytes()
            data = json.loads(raw_sidecar.decode("utf-8"))
            self.assertEqual(2, len(data["entries"]))
            # Fresh-encode authority: binding matches the freshly published
            # MP3 bytes, never the pre-existing stale file.
            fresh_bytes = (Path(tmp) / "cloned_audiobook.mp3").read_bytes()
            self.assertNotEqual(stale_sha, hashlib.sha256(fresh_bytes).hexdigest())
            self.assertEqual(hashlib.sha256(fresh_bytes).hexdigest(),
                             data["binding"]["audio_sha256"])
            get_validated_sidecar(raw_sidecar, expected_audio_sha256=data["binding"]["audio_sha256"])
            # Pause of 10ms at 24000 Hz: fresh-state ratecv rounding gives 238.
            from audio_streaming import get_silence_frame_count
            self.assertEqual(get_silence_frame_count(10, 24000),
                             data["entries"][0]["pause_frames_after"])
            self.assertTrue(data["entries"][1]["start_frame"] >= data["entries"][0]["end_frame"])

    def test_multi_chapter_sidecar_export_binds_distinct_bookmarks_per_chapter(self):
        from pydub import AudioSegment
        from project import ProjectManager
        from readalong_export import build_sidecar_export, get_sidecar_output_path

        def clip(frames=2400):
            return AudioSegment(data=b"\x00\x20" * frames, sample_width=2, frame_rate=24000, channels=1)

        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            texts = [
                "Chapter 1", "First line.",
                "Chapter 2", "Second line.",
                "Chapter 3", "Third line.",
            ]
            chunks = [
                {"id": i, "speaker": "Narrator", "text": text, "uid": f"u{i}",
                 "audio_path": f"clip{i}.wav", "audio_revision": f"r{i}"}
                for i, text in enumerate(texts)
            ]
            (Path(tmp) / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
            book = Path(tmp) / "book.txt"
            book.write_bytes("\n".join(texts).encode("utf-8"))
            (Path(tmp) / "state.json").write_text(
                json.dumps({"input_file_path": str(book)}), encoding="utf-8")
            (Path(tmp) / "annotated_script.json").write_text("[]", encoding="utf-8")
            manager._load_chunks_with_audio = lambda **kwargs: (
                [(chunk, clip()) for chunk in chunks], 0)
            manager._load_pause_defaults = lambda: (10, 10)
            manager.load_chunks = lambda: chunks
            ok, msg = build_sidecar_export(
                manager, lambda: False, includes_text=False,
                audio_path=str(Path(tmp) / "cloned_audiobook.mp3"),
            )
            self.assertTrue(ok, msg)
            raw_sidecar = Path(get_sidecar_output_path(tmp)).read_bytes()
            data = get_validated_sidecar(raw_sidecar)
            self.assertEqual(
                ["sec-0001", "sec-0002", "sec-0003"],
                [section["id"] for section in data["sections"]],
            )
            self.assertEqual(len(data["sections"]), len(data["bookmarks"]))
            for i, (section, bookmark) in enumerate(
                zip(data["sections"], data["bookmarks"], strict=True)
            ):
                self.assertEqual(f"bm-{i:04d}", bookmark["id"])
                self.assertEqual(section["id"], bookmark["section"])
                self.assertEqual(f"Section {section['id'][-4:]}", bookmark["label"])
                self.assertEqual(section["start_frame"], bookmark["start_frame"])
                self.assertEqual(section["end_frame"], bookmark["end_frame"])


def _valid_doc():
    doc, _raw = build_readalong_sidecar(
        entries=_entries(), binding=_binding(), includes_text=False
    )
    return doc


class ReadalongSidecarValidationTests(unittest.TestCase):
    def test_non_string_binding_and_source_digests_raise_value_error(self):
        sha = _binding()["audio_sha256"]
        for bad in (12345, None, True, [sha], {"sha": sha},
                    sha + "\n", "\n" + sha, sha.upper(), sha[:63]):
            doc = _valid_doc()
            doc["binding"]["audio_sha256"] = bad
            with self.assertRaises(ValueError):
                get_validated_sidecar(json.dumps(doc).encode("utf-8"))
            binding = {**_binding(), "audio_sha256": bad}
            with self.assertRaises(ValueError):
                build_readalong_sidecar(entries=_entries(), binding=binding, includes_text=False)

        int64 = int("1" * 64)
        for key in ("book_token", "rows_digest", "source_sha256", "settings_digest"):
            for bad_receipt in (int64, sha + "\n", "\n" + sha, sha.upper()):
                receipt = {
                    "book_token": sha,
                    "rows_digest": sha,
                    "source_sha256": sha,
                    "settings_digest": sha,
                }
                receipt[key] = bad_receipt
                doc = _valid_doc()
                doc["source"] = receipt
                with self.assertRaises(ValueError):
                    get_validated_sidecar(json.dumps(doc).encode("utf-8"))
                with self.assertRaises(ValueError):
                    build_readalong_sidecar(
                        entries=_entries(), binding=_binding(), includes_text=False,
                        source_receipt=receipt,
                    )

    def test_editor_download_maps_non_string_sha_to_http_409(self):
        from fastapi import HTTPException
        from readalong_export import get_sidecar_output_path
        import routers.editor as editor

        doc = _valid_doc()
        doc["binding"]["audio_sha256"] = 12345
        with tempfile.TemporaryDirectory() as tmp:
            Path(get_sidecar_output_path(tmp)).write_bytes(json.dumps(doc).encode("utf-8"))
            with patch_family(get_editor_family(), "DATA_DIR", tmp):
                with self.assertRaises(HTTPException) as caught:
                    editor._validated_sidecar_doc()
        self.assertEqual(409, caught.exception.status_code)

    def test_non_finite_json_numbers_rejected_and_strings_preserved(self):
        for field, bad_val in (
            ("duration_ms", float("nan")),
            ("audio_bytes", float("inf")),
            ("duration_ms", float("-inf")),
        ):
            doc = _valid_doc()
            doc["binding"][field] = bad_val
            with self.assertRaises(ValueError):
                get_validated_sidecar(json.dumps(doc, allow_nan=True).encode("utf-8"))

        doc = _valid_doc()
        doc["extra"] = float("nan")
        with self.assertRaises(ValueError):
            get_validated_sidecar(json.dumps(doc, allow_nan=True).encode("utf-8"))

        base_json = json.dumps(_valid_doc())
        for literal in ("1e400", "-1e400"):
            raw = base_json.replace('"duration_ms": 2000.0', f'"duration_ms": {literal}').encode("utf-8")
            self.assertIn(literal.encode("ascii"), raw)
            with self.assertRaises(ValueError):
                get_validated_sidecar(raw)

        bad_binding = {**_binding(), "audio_bytes": float("nan")}
        with self.assertRaises(ValueError):
            build_readalong_sidecar(entries=_entries(), binding=bad_binding, includes_text=False)

        # Opposite control: quoted strings containing NaN/Infinity remain valid.
        entries = _entries()
        entries[0] = {**entries[0], "speaker": "Infinity", "text": "NaN and -Infinity"}
        doc_ok, raw_ok = build_readalong_sidecar(
            entries=entries, binding=_binding(), includes_text=True
        )
        parsed = get_validated_sidecar(raw_ok, expected_audio_sha256=_binding()["audio_sha256"])
        self.assertEqual("Infinity", parsed["entries"][0]["speaker"])
        self.assertEqual(doc_ok, parsed)

    def test_unhashable_fields_and_bool_version_raise_value_error(self):
        for mutator in (
            lambda d: d.__setitem__("version", True),
            lambda d: d["binding"].__setitem__("audio_bytes", True),
            lambda d: d["binding"].__setitem__("audio_bytes", -1),
            lambda d: d["binding"].__setitem__("duration_ms", False),
            lambda d: d["binding"].__setitem__("duration_ms", 10**500),
            lambda d: d["entries"][0].__setitem__("index", True),
            lambda d: d["entries"][0].__setitem__("index", -1),
            lambda d: d["entries"][0].__setitem__("status", []),
            lambda d: d["entries"][0].__setitem__("section", {}),
            lambda d: d["bookmarks"][0].__setitem__("section", []),
        ):
            doc = _valid_doc()
            mutator(doc)
            with self.assertRaises(ValueError):
                get_validated_sidecar(json.dumps(doc).encode("utf-8"))

        bad_entries = _entries()
        bad_entries[0] = {**bad_entries[0], "status": []}
        with self.assertRaises(ValueError):
            build_readalong_sidecar(entries=bad_entries, binding=_binding(), includes_text=False)
        for bad_b in ({**_binding(), "audio_bytes": True},
                      {**_binding(), "frames": 10**400}):
            entries = _entries()
            if bad_b["frames"] > 48000:
                entries = [{**entries[0], "end_frame": bad_b["frames"]}]
            with self.assertRaises(ValueError):
                build_readalong_sidecar(entries=entries, binding=bad_b, includes_text=False)
        for bad_e in (["bad"], [{**_entries()[0], "index": True}],
                      [{**_entries()[0], "index": None}],
                      [{**_entries()[0], "status": "aligned-estimated", "words": ["bad"]}]):
            with self.assertRaises(ValueError):
                build_readalong_sidecar(entries=bad_e, binding=_binding(), includes_text=False)

    def test_map_word_spans_rejects_booleans_and_preserves_zero_one_ints(self):
        layout = (1, 24000, 2)
        shape = ((1, 24000, 2), 48000)
        good_span = {"from": 0, "to": 5, "start": 0.25, "end": 1.0}
        bool_calls = [
            ({"duration": True, "spans": [good_span]}, 0, 48000, 0.0, 0.0),
            ({"duration": False, "spans": [good_span]}, 0, 48000, 0.0, 0.0),
            ({"duration": 2.0, "spans": [{"from": 0, "to": 5, "start": False, "end": 1.0}]}, 0, 48000, 0.0, 0.0),
            ({"duration": 2.0, "spans": [{"from": 0, "to": 5, "start": 0.0, "end": True}]}, 0, 48000, 0.0, 0.0),
            ({"duration": 2.0, "spans": [{"from": False, "to": 5, "start": 0.25, "end": 1.0}]}, 0, 48000, 0.0, 0.0),
            ({"duration": 2.0, "spans": [{"from": 0, "to": True, "start": 0.25, "end": 1.0}]}, 0, 48000, 0.0, 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, 48000, False, 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, 48000, True, 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, 48000, 0.0, False),
            ({"duration": 2.0, "spans": [good_span]}, 0, 48000, 0.0, True),
            ({"duration": 2.0, "spans": [good_span]}, False, 48000, 0.0, 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, True, 0.0, 0.0),
            # Duplicate boolean spans must still raise ValueError, not return ambiguous.
            ({"duration": 2.0, "spans": [
                {"from": 0, "to": 1, "start": False, "end": True},
                {"from": 2, "to": 3, "start": False, "end": True},
            ]}, 0, 48000, 0.0, 0.0),
        ]
        for cached, start_f, end_f, trim_h, trim_t in bool_calls:
            with self.assertRaises(ValueError):
                map_word_spans_to_frames(
                    cached, shape, layout, start_f, end_f,
                    trim_head_seconds=trim_h, trim_tail_seconds=trim_t,
                )

        # Non-finite duration downgrades to missing instead of crashing or returning frames.
        for bad_dur in (float("nan"), float("inf"), float("-inf"), 10**400):
            words, status = map_word_spans_to_frames(
                {"duration": bad_dur, "spans": [good_span]}, shape, layout, 0, 48000,
                trim_head_seconds=0.0, trim_tail_seconds=0.0,
            )
            self.assertIsNone(words)
            self.assertEqual("missing", status)

        words, status = map_word_spans_to_frames(None, shape, layout, 0, 48000, trim_head_seconds=0.0)
        self.assertIsNone(words)
        self.assertEqual("missing", status)

        # Malformed, unhashable, and overflowing inputs downgrade to ambiguous instead of crashing.
        for bad_cached, s_f, e_f, th in (
            ({"duration": 2.0, "spans": 123}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": ["bad"]}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": [
                {"from": 0, "to": 1, "start": [], "end": 1.0},
                {"from": 1, "to": 2, "start": 1.0, "end": 1.5},
            ]}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": [{"from": None, "to": 1, "start": 0.1, "end": 1.0}]}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": [{"from": 0, "to": float("inf"), "start": 0.1, "end": 1.0}]}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": [{"from": "abc", "to": 1, "start": 0.1, "end": 1.0}]}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": [{"from": 0, "to": 1, "start": 10**400, "end": 1.0}]}, 0, 48000, 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, float("inf"), 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, 10**400, 0.0),
            ({"duration": 2.0, "spans": [good_span]}, 0, 48000, 10**400),
        ):
            words, status = map_word_spans_to_frames(
                bad_cached, shape, layout, s_f, e_f, trim_head_seconds=th, trim_tail_seconds=0.0,
            )
            self.assertIsNone(words)
            self.assertEqual("ambiguous", status)

        # Opposite control: integer 0/1 values remain valid.
        words, status = map_word_spans_to_frames(
            {"duration": 2, "spans": [{"from": 0, "to": 1, "start": 0, "end": 1}]},
            shape, layout, 0, 48000, trim_head_seconds=0, trim_tail_seconds=0,
        )
        self.assertEqual("aligned-estimated", status)
        self.assertEqual(1, len(words))
        self.assertEqual(0, words[0]["start_frame"])
        self.assertEqual(24000, words[0]["end_frame"])


if __name__ == "__main__":
    unittest.main()
