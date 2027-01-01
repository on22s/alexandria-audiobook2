"""Hypothesis property tests for read-along sidecar validation."""
import json
import math
import unittest

from hypothesis import example, given, strategies as st

from readalong_sidecar import (
    build_readalong_sidecar,
    get_validated_sidecar,
    map_word_spans_to_frames,
    MAX_SIDECAR_BYTES,
)
from tests import hypothesis_profile as _hypothesis_profile
from tests.test_readalong_sidecar import _binding, _entries, _valid_doc

_HYPOTHESIS_SETTINGS = _hypothesis_profile.ACTIVE_SETTINGS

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

    @given(
        section_ids=st.lists(
            st.text(
                alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_",
                min_size=1,
                max_size=16,
            ),
            min_size=1,
            max_size=8,
        ),
        includes_text=st.booleans(),
    )
    @example(section_ids=["sec-0001", "sec-0002"], includes_text=False)
    @example(section_ids=["sec-0003", "sec-0001", "sec-0002"], includes_text=True)
    @example(section_ids=["a", "bc", "def", "ghij", "klmno"], includes_text=False)
    def test_bookmarks_always_bind_to_their_own_section(self, section_ids, includes_text):
        sha = _binding()["audio_sha256"]
        step = 100
        entries = [
            {
                "index": i,
                "section": sid,
                "speaker": "Narrator",
                "text": f"Line {i}" if includes_text else None,
                "start_frame": i * step,
                "end_frame": (i + 1) * step,
                "pause_frames_after": 0,
                "status": "chunk-estimated",
                "words": None,
            }
            for i, sid in enumerate(section_ids)
        ]
        binding = {
            "audio_sha256": sha, "audio_bytes": 100,
            "sample_rate": 24000, "channels": 1, "sample_width": 2,
            "frames": len(entries) * step,
        }
        doc, raw = build_readalong_sidecar(
            entries=entries, binding=binding, includes_text=includes_text
        )
        parsed = get_validated_sidecar(raw, expected_audio_sha256=sha)
        self.assertEqual(doc, parsed)
        self.assertEqual(len(parsed["sections"]), len(parsed["bookmarks"]))
        for i, (section, bookmark) in enumerate(
            zip(parsed["sections"], parsed["bookmarks"], strict=True)
        ):
            self.assertEqual(f"bm-{i:04d}", bookmark["id"])
            self.assertEqual(section["id"], bookmark["section"])
            self.assertEqual(f"Section {section['id'][-4:]}", bookmark["label"])
            self.assertEqual(section["start_frame"], bookmark["start_frame"])
            self.assertEqual(section["end_frame"], bookmark["end_frame"])



if __name__ == '__main__':
    unittest.main()
