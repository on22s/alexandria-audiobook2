"""Hypothesis property tests for app/voice_drift.py input-safety contracts (#4184).

Kept in a dedicated module so Windows-CI test suites never import hypothesis at
module load time. Deterministic and bounded via tests/hypothesis_profile.py.
"""
import json
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import voice_drift


_ANY_SCALAR = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10**6, max_value=10**6),
    st.integers(min_value=10**350, max_value=10**410),
    st.integers(min_value=-10**410, max_value=-10**350),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=32),
    st.binary(max_size=16),
)

_ANY_CONFIG_VALUE = st.one_of(
    _ANY_SCALAR,
    st.lists(st.integers(-5, 5), max_size=4),
    st.dictionaries(st.text(alphabet="abc", min_size=1, max_size=4), st.integers(-5, 5), max_size=3),
)

_SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    min_size=1,
    max_size=24,
)

_NUL_TEXT = st.builds(
    lambda a, b: f"{a}\x00{b}",
    st.text(alphabet="abc._-", max_size=8),
    st.text(alphabet="xyz._-", max_size=8),
)

_SURROGATE_TEXT = st.builds(
    lambda a, code, b: f"{a}{chr(code)}{b}",
    st.text(alphabet="abc._-", max_size=6),
    st.integers(min_value=0xD800, max_value=0xDFFF),
    st.text(alphabet="xyz._-", max_size=6),
)

_PATH_LIKE_VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=True, allow_infinity=True),
    st.just(""),
    _SAFE_TEXT,
    _NUL_TEXT,
    _SURROGATE_TEXT,
    st.lists(st.text(alphabet="ab", max_size=4), max_size=3),
    st.dictionaries(st.text(alphabet="ab", min_size=1, max_size=3), st.integers(0, 3), max_size=2),
)

# Weight matched (kind, field) pairs and valid strings so default CI runs hit
# real non-None resolved paths alongside invalid types, NULs, and surrogates.
_REFERENCE_KIND_AND_FIELD = st.sampled_from((
    ("clone", "ref_audio"),
    ("clone", "ref_audio"),
    ("lora", "adapter_path"),
    ("lora", "adapter_path"),
    ("builtin_lora", "adapter_path"),
    ("builtin_lora", "adapter_path"),
    ("clone", "adapter_path"),
    ("lora", "ref_audio"),
))

_REFERENCE_VALUES = st.one_of(
    _SAFE_TEXT,
    _SAFE_TEXT,
    _SAFE_TEXT,
    _PATH_LIKE_VALUES,
)


_RELATIVE_OR_ESCAPING_PATHS = st.one_of(
    st.lists(st.sampled_from(("..", ".", "a", "lora_models", "")), min_size=1, max_size=4).flatmap(
        lambda parts: st.sampled_from(("/".join(parts), "\\".join(parts), "/".join(parts) + "/x.wav"))),
    _PATH_LIKE_VALUES,
)

_ANY_VOICE_ENTRY = st.one_of(
    st.builds(lambda kind_field, path: {"type": kind_field[0], kind_field[1]: path},
              _REFERENCE_KIND_AND_FIELD, _RELATIVE_OR_ESCAPING_PATHS),
    st.builds(lambda name: {"alias_of": name}, st.sampled_from(("BAD", "GOOD", "BAD2", ""))),
    st.builds(lambda key, value: {"type": "clone", "ref_audio": "ref.wav", key: value},
              st.sampled_from(("seed", "description", "style_timeline", "version_timeline", "members")),
              st.one_of(
                  _ANY_CONFIG_VALUE,
                  st.lists(st.fixed_dictionaries({"from_index": _ANY_SCALAR},
                                                 optional={"character_style": _ANY_SCALAR}), max_size=2),
              )),
    _ANY_CONFIG_VALUE,
)


def _is_valid_utf8_path(value):
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _build_nested(levels, use_list=False):
    value = "leaf"
    for _ in range(levels):
        value = [value] if use_list else {"k": value}
    return value


class VoiceDriftPropertyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    @example(raw=10**400)
    @example(raw=-10**400)
    @example(raw=True)
    @example(raw=False)
    @example(raw=float("nan"))
    @example(raw=float("inf"))
    @example(raw=-float("inf"))
    @example(raw="1e400")
    @example(raw=0.0)
    @example(raw=1.0)
    @example(raw=0.5)
    @given(raw=_ANY_CONFIG_VALUE)
    def test_get_drift_threshold_always_returns_valid_open_interval_float(self, raw):
        result = voice_drift.get_drift_threshold({voice_drift.CONFIG_KEY: raw})
        self.assertIs(type(result), float)
        self.assertTrue(math.isfinite(result))
        self.assertGreater(result, 0.0)
        self.assertLess(result, 1.0)

        if isinstance(raw, bool):
            self.assertEqual(voice_drift.DRIFT_MIN_SIMILARITY, result)
        else:
            try:
                expected = float(raw)
            except (TypeError, ValueError, OverflowError):
                expected = None
            if expected is not None and math.isfinite(expected) and 0.0 < expected < 1.0:
                self.assertEqual(expected, result)
            else:
                self.assertEqual(voice_drift.DRIFT_MIN_SIMILARITY, result)

    @example(depth=0, use_list=False)
    @example(depth=98, use_list=False)
    @example(depth=99, use_list=False)
    @example(depth=120, use_list=True)
    @given(depth=st.integers(min_value=0, max_value=140), use_list=st.booleans())
    def test_voice_groups_enforces_exact_depth_boundary(self, depth, use_list):
        chunks = [{"uid": "u1", "speaker": "A", "status": "done", "audio_path": "a.wav"}]
        payload = _build_nested(depth, use_list=use_list)
        # Outer dict (1) -> speaker dict (2) -> payload (depth levels).
        total_depth = 2 + depth
        config = {"A": {"type": "custom", "voice": "Ryan", "character_style": payload}}
        if total_depth <= voice_drift.MAX_VOICE_CONFIG_DEPTH:
            groups, keys = voice_drift.get_drift_voice_groups(chunks, config)
            self.assertEqual(1, len(groups))
            self.assertIn(0, keys)
        else:
            with self.assertRaises(ValueError):
                voice_drift.get_drift_voice_groups(chunks, config)

    @example(kind_field=("clone", "ref_audio"), value="valid.wav")
    @example(kind_field=("lora", "adapter_path"), value="valid_adapter")
    @example(kind_field=("builtin_lora", "adapter_path"), value="builtin_adapter")
    @example(kind_field=("clone", "ref_audio"), value="a\ud800.wav")
    @example(kind_field=("clone", "ref_audio"), value=123)
    @example(kind_field=("clone", "ref_audio"), value="a\x00.wav")
    @example(kind_field=("lora", "adapter_path"), value=123)
    @example(kind_field=("builtin_lora", "adapter_path"), value=False)
    @given(kind_field=_REFERENCE_KIND_AND_FIELD, value=_REFERENCE_VALUES)
    def test_get_reference_for_speaker_never_raises_type_or_nul_error(self, kind_field, value):
        kind, field = kind_field
        cfg = {"A": {"type": kind, field: value}}
        with patch.object(voice_drift, "get_resolved_adapter_path", side_effect=lambda p: p):
            path, label = voice_drift.get_reference_for_speaker(
                "A", cfg, [], None, lambda rel: os.path.join(self.tmp.name, rel),
            )
        self.assertIsInstance(label, str)
        matches_field = (
            (kind == "clone" and field == "ref_audio")
            or (kind in ("lora", "builtin_lora") and field == "adapter_path")
        )
        if matches_field and _is_valid_utf8_path(value):
            self.assertIsInstance(path, str)
            self.assertNotIn("\x00", path)
            path.encode("utf-8")
            self.assertTrue(len(path) > 0)
            if kind in ("lora", "builtin_lora"):
                self.assertTrue(path.endswith("ref_sample.wav"))
        else:
            self.assertIsNone(path)

    @example(ref_audio_path="a\ud800.wav", target_audio_path="b.wav")
    @example(ref_audio_path="a.wav", target_audio_path="b\ud800.wav")
    @example(ref_audio_path=123, target_audio_path="b.wav")
    @example(ref_audio_path="a\x00.wav", target_audio_path="b.wav")
    @example(ref_audio_path="a.wav", target_audio_path=123)
    @example(ref_audio_path="a.wav", target_audio_path="b\x00.wav")
    @given(ref_audio_path=_PATH_LIKE_VALUES, target_audio_path=_PATH_LIKE_VALUES)
    def test_batch_handles_arbitrary_chunk_audio_path_types_without_crashing(
        self, ref_audio_path, target_audio_path
    ):
        chunks = [
            {"uid": "u0", "speaker": "A", "status": "done", "audio_path": ref_audio_path},
            {"uid": "u1", "speaker": "A", "status": "done", "audio_path": target_audio_path},
        ]
        report = voice_drift._check_voice_drift_batch(
            chunks, {"A": {"type": "design"}}, self.tmp.name, sys.executable, 0.45,
            indices=[1], score_pairs=lambda pairs, py: ([0.9] * len(pairs), None),
        )
        self.assertIsNone(report["error"])
        if target_audio_path:
            self.assertEqual(1, len(report["results"]))
        else:
            self.assertEqual([], report["results"])

    @example(bad_voice={"type": "clone", "ref_audio": "../x.wav"}, bad_audio="b.wav")
    @example(bad_voice={"type": "lora", "adapter_path": "../x"}, bad_audio="b.wav")
    @example(bad_voice={"alias_of": "BAD"}, bad_audio="b.wav")
    @example(bad_voice={"type": "clone", "ref_audio": "ref.wav", "seed": float("nan")}, bad_audio="b.wav")
    @example(bad_voice={"type": "clone", "ref_audio": "ref.wav", "seed": b""}, bad_audio="b.wav")
    @example(bad_voice={"type": "clone", "ref_audio": "ref.wav",
                        "style_timeline": [{"from_index": 0, "character_style": 123}]}, bad_audio="b.wav")
    @example(bad_voice={"type": "clone", "ref_audio": "ref.wav"}, bad_audio="../x.wav")
    @example(bad_voice={"type": "clone", "ref_audio": "ref.wav"}, bad_audio=".")
    @given(bad_voice=_ANY_VOICE_ENTRY, bad_audio=_RELATIVE_OR_ESCAPING_PATHS)
    def test_one_bad_line_never_costs_another_line_its_score(self, bad_voice, bad_audio):
        from tts import _resolve_asset_path

        root = os.path.join(os.path.realpath(self.tmp.name), "book")
        os.makedirs(root, exist_ok=True)
        for name in ("ref.wav", "a.wav", "b.wav", "../x.wav"):
            with open(os.path.join(root, name), "wb") as handle:
                handle.write(b"RIFF")
        chunks = [{"uid": f"u{i}", "speaker": speaker, "status": "done", "audio_path": audio}
                  for i, (speaker, audio) in enumerate((("GOOD", "a.wav"), ("BAD", bad_audio), ("GOOD", "a.wav")))]
        config = {"GOOD": {"type": "clone", "ref_audio": "ref.wav"}, "BAD": bad_voice}
        attempted, decoded = [], []

        def fake_decode(src, folder, stem):
            attempted.append(src)
            with voice_drift._open_regular_audio_file(src):
                pass
            decoded.append(src)
            return src

        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": root}), \
             patch.object(voice_drift, "_decode_to_wav", side_effect=fake_decode):
            report = voice_drift.check_voice_drift(
                chunks, config, root, sys.executable, 0.45, resolve_asset_path=_resolve_asset_path,
                score_pairs=lambda pairs, python: ([0.8] * len(pairs), None))
        self.assertIsNone(report["error"])
        rows = {row["uid"]: row for row in report["results"]}
        self.assertEqual((0.8, 0.8), (rows["u0"]["score"], rows["u2"]["score"]))
        for row in report["results"]:
            self.assertNotEqual(row["score"] is None, "error" not in row, row)
        for path in decoded:
            self.assertTrue(os.path.realpath(path).startswith(root + os.sep), path)
        for path in attempted:  # "." names the book folder itself, which the open above refuses
            self.assertTrue((os.path.realpath(path) + os.sep).startswith(root + os.sep), path)
        self.assertNotIn(root, json.dumps(report))

    @example(rate=16000, frames=400)
    @example(rate=16000, frames=639)
    @example(rate=16000, frames=640)
    @example(rate=48000, frames=1917)
    @example(rate=48000, frames=1918)
    @given(rate=st.sampled_from([8000, 16000, 22050, 24000, 44100, 48000]),
           frames=st.integers(min_value=1, max_value=2000))
    def test_only_embeddable_lengths_reach_the_scorer(self, rate, frames):
        from pydub import AudioSegment

        # Exercise the batch with decoded stereo PCM. ECAPA resamples to
        # ceil(frames * 16000 / rate) mono samples before extracting features.
        target = AudioSegment(data=b"\x01\x00" * (2 * frames), sample_width=2, frame_rate=rate, channels=2)
        reference = AudioSegment.silent(duration=100, frame_rate=16000)
        for name in ("target", "ref"):
            with open(os.path.join(self.tmp.name, name), "wb") as handle:
                handle.write(name.encode())
        rows = [{"uid": "u0", "speaker": "A", "status": "done", "audio_path": "target"}]
        voices = {"A": {"type": "clone", "ref_audio": "ref"}}
        calls = []

        def score(pairs, python):
            calls.append(len(pairs))
            return [.8], None

        with patch.object(AudioSegment, "from_file",
                          side_effect=lambda data: target if data.read() == b"target" else reference):
            report = voice_drift.check_voice_drift(rows, voices, self.tmp.name, sys.executable, .45,
                                                   score_pairs=score)
        self.assertIsNone(report["error"])
        row, = report["results"]
        if math.ceil(frames * 16000 / rate) < 640:
            self.assertEqual([], calls)
            self.assertIn("too short", row["error"])
            self.assertIsNone(row["score"])
        else:
            self.assertEqual([1], calls)
            self.assertEqual(.8, row["score"])

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(6, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
