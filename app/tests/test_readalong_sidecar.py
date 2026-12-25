"""AA2 read-along sidecar (#1720) — builder, validator, negative controls."""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st
from tests import hypothesis_profile as _hypothesis_profile

from readalong_sidecar import (
    build_readalong_sidecar,
    get_validated_sidecar,
    map_word_spans_to_frames,
    MAX_SIDECAR_BYTES,
)

_HYPOTHESIS_SETTINGS = _hypothesis_profile.ACTIVE_SETTINGS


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


_JSON_VALUE = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-10**9, 10**9)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=24),
    lambda children: st.lists(children, max_size=4)
    | st.dictionaries(st.text(max_size=12), children, max_size=4),
    max_leaves=10,
)

_NON_STRING_DIGEST = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10**6, 10**6),
    st.just(int("1" * 64)),
    st.floats(allow_nan=False, allow_infinity=False),
    st.lists(st.text(max_size=8), max_size=3),
    st.dictionaries(st.text(max_size=6), st.integers(-10, 10), max_size=2),
)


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
            with patch.object(editor, "DATA_DIR", tmp):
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


class ReadalongSidecarPropertyTests(unittest.TestCase):
    @given(
        target=st.sampled_from([
            "root", "schema", "version", "binding", "binding.audio_sha256",
            "includes_text", "sections", "entries", "entries.0.status",
            "entries.0.section", "bookmarks", "bookmarks.0.section", "source", "extra",
        ]),
        value=_JSON_VALUE,
    )
    @example(target="binding.audio_sha256", value=12345)
    @example(target="entries.0.status", value=[])
    @example(target="bookmarks.0.section", value=[])
    def test_arbitrary_json_never_raises_non_value_error(self, target, value):
        doc = _valid_doc()
        if target == "root":
            payload = value
        elif target == "binding.audio_sha256":
            doc["binding"]["audio_sha256"] = value
            payload = doc
        elif target == "entries.0.status":
            doc["entries"][0]["status"] = value
            payload = doc
        elif target == "entries.0.section":
            doc["entries"][0]["section"] = value
            payload = doc
        elif target == "bookmarks.0.section":
            doc["bookmarks"][0]["section"] = value
            payload = doc
        else:
            doc[target] = value
            payload = doc
        raw = json.dumps(payload).encode("utf-8")
        try:
            parsed = get_validated_sidecar(raw)
        except ValueError:
            return
        self.assertIsInstance(parsed, dict)

    @given(
        field=st.sampled_from([
            "audio_sha256", "book_token", "rows_digest", "source_sha256", "settings_digest",
        ]),
        bad_digest=_NON_STRING_DIGEST,
    )
    @example(field="audio_sha256", bad_digest=12345)
    @example(field="book_token", bad_digest=int("1" * 64))
    def test_malformed_non_string_digests_always_raise_value_error(self, field, bad_digest):
        sha = _binding()["audio_sha256"]
        doc = _valid_doc()
        if field == "audio_sha256":
            doc["binding"]["audio_sha256"] = bad_digest
            with self.assertRaises(ValueError):
                get_validated_sidecar(json.dumps(doc).encode("utf-8"))
            with self.assertRaises(ValueError):
                build_readalong_sidecar(
                    entries=_entries(),
                    binding={**_binding(), "audio_sha256": bad_digest},
                    includes_text=False,
                )
        else:
            receipt = {
                "book_token": sha,
                "rows_digest": sha,
                "source_sha256": sha,
                "settings_digest": sha,
            }
            receipt[field] = bad_digest
            doc["source"] = receipt
            with self.assertRaises(ValueError):
                get_validated_sidecar(json.dumps(doc).encode("utf-8"))
            with self.assertRaises(ValueError):
                build_readalong_sidecar(
                    entries=_entries(), binding=_binding(), includes_text=False,
                    source_receipt=receipt,
                )

    @given(
        slot=st.sampled_from(["duration_ms", "audio_bytes", "extra"]),
        token=st.sampled_from(["NaN", "Infinity", "-Infinity", "1e400", "-1e400"]),
    )
    @example(slot="duration_ms", token="NaN")
    @example(slot="audio_bytes", token="Infinity")
    def test_non_finite_json_tokens_always_raise_value_error(self, slot, token):
        doc = _valid_doc()
        sentinel = "__NON_FINITE_SENTINEL__"
        if slot == "extra":
            doc["extra"] = sentinel
        else:
            doc["binding"][slot] = sentinel
        raw = json.dumps(doc).replace(f'"{sentinel}"', token).encode("utf-8")
        with self.assertRaises(ValueError):
            get_validated_sidecar(raw)

    @given(
        param=st.sampled_from([
            "duration", "start", "end", "from", "to",
            "trim_head_seconds", "trim_tail_seconds",
            "chunk_start_frame", "chunk_end_frame",
        ]),
        flag=st.booleans(),
    )
    @example(param="duration", flag=True)
    @example(param="start", flag=False)
    @example(param="end", flag=True)
    @example(param="trim_head_seconds", flag=False)
    @example(param="trim_tail_seconds", flag=False)
    def test_map_word_spans_always_rejects_bool_parameters(self, param, flag):
        span = {"from": 0, "to": 5, "start": 0.25, "end": 1.0}
        cached = {"duration": 2.0, "spans": [span]}
        kwargs = {"trim_head_seconds": 0.0, "trim_tail_seconds": 0.0}
        start_f, end_f = 0, 48000
        if param == "duration":
            cached["duration"] = flag
        elif param in ("start", "end", "from", "to"):
            span[param] = flag
        elif param in ("trim_head_seconds", "trim_tail_seconds"):
            kwargs[param] = flag
        elif param == "chunk_start_frame":
            start_f = flag
        elif param == "chunk_end_frame":
            end_f = flag
        with self.assertRaises(ValueError):
            map_word_spans_to_frames(
                cached, ((1, 24000, 2), 48000), (1, 24000, 2), start_f, end_f, **kwargs
            )

    @given(
        duration=st.floats(0.05, 10.0, allow_nan=False, allow_infinity=False),
        head_frac=st.floats(0.0, 0.8, allow_nan=False, allow_infinity=False),
        tail_frac=st.floats(0.0, 0.8, allow_nan=False, allow_infinity=False),
        span_fracs=st.lists(
            st.tuples(
                st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
                st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=1,
            max_size=5,
        ),
        chunk_frames=st.integers(1, 50000),
        start_offset=st.integers(0, 10000),
    )
    def test_map_word_spans_valid_frames_stay_bounded(
        self, duration, head_frac, tail_frac, span_fracs, chunk_frames, start_offset
    ):
        head = duration * head_frac
        tail = duration * tail_frac
        spans = [
            {"from": i, "to": i + 1, "start": duration * min(a, b), "end": duration * max(a, b)}
            for i, (a, b) in enumerate(span_fracs)
        ]
        c_start, c_end = start_offset, start_offset + chunk_frames
        words, status = map_word_spans_to_frames(
            {"duration": duration, "spans": spans},
            ((1, 24000, 2), 48000),
            (1, 24000, 2),
            c_start,
            c_end,
            trim_head_seconds=head,
            trim_tail_seconds=tail,
        )
        self.assertIn(status, ("aligned-estimated", "missing", "ambiguous"))
        if status == "aligned-estimated":
            self.assertTrue(words)
            prev_end = c_start
            for word in words:
                self.assertTrue(c_start <= word["start_frame"] < word["end_frame"] <= c_end)
                self.assertGreaterEqual(word["start_frame"], prev_end)
                prev_end = word["end_frame"]

    @given(
        includes_text=st.booleans(),
        frames=st.integers(10, 500),
        n_entries=st.integers(1, 5),
        speaker=st.one_of(st.none(), st.text(alphabet="ABé漢", max_size=20)),
        text=st.text(alphabet="abc defé漢", min_size=1, max_size=30),
        with_receipt=st.booleans(),
        with_settings_digest=st.booleans(),
    )
    def test_build_and_validate_sidecar_roundtrip(
        self, includes_text, frames, n_entries, speaker, text, with_receipt, with_settings_digest
    ):
        sha = _binding()["audio_sha256"]
        step = max(1, frames // n_entries)
        entries = []
        pos = 0
        for i in range(n_entries):
            if pos >= frames:
                break
            end = min(frames, pos + step)
            entries.append({
                "index": i,
                "section": f"sec-{i % 2}",
                "speaker": speaker,
                "text": text if includes_text else None,
                "start_frame": pos,
                "end_frame": end,
                "pause_frames_after": 0,
                "status": "chunk-estimated",
                "words": None,
            })
            pos = end
        binding = {
            "audio_sha256": sha, "audio_bytes": 100,
            "sample_rate": 24000, "channels": 1, "sample_width": 2,
            "frames": frames,
        }
        receipt = None
        if with_receipt:
            receipt = {"book_token": sha, "rows_digest": "b" * 64, "source_sha256": "c" * 64}
            if with_settings_digest:
                receipt["settings_digest"] = "d" * 64
        doc, raw = build_readalong_sidecar(
            entries=entries, binding=binding, includes_text=includes_text, source_receipt=receipt
        )
        parsed = get_validated_sidecar(raw, expected_audio_sha256=sha)
        self.assertEqual(doc, parsed)
        self.assertTrue(math.isfinite(parsed["binding"]["duration_ms"]))


if __name__ == "__main__":
    unittest.main()
