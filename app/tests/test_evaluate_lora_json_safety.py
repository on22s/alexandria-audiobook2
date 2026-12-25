"""JSON safety, depth bounds, and fail-closed tests for tools/voice_lab/evaluate_lora.py (#4132)."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

from tests import hypothesis_profile  # noqa: F401  # registers repo Hypothesis profile
from tests import test_lora_evaluation as lora_fixture
from tests.test_support import (
    SyntheticEvaluationEngine,
    can_symlink,
    get_speechbrain_fetching_modules,
    write_test_serving_adapter,
)

evaluation = lora_fixture.evaluation


def _make_nested_dict(depth: int, leaf=1):
    value = leaf
    for _ in range(depth):
        value = {"a": value}
    return value


def _make_nested_list(depth: int, leaf=1):
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


def _make_nested_json_text(depth: int, container: str = "list") -> str:
    if container == "dict":
        return '{"a":' * depth + "1" + "}" * depth
    return "[" * depth + "1" + "]" * depth


def _build_nested_container(kinds: list[str], positions: list[int], leaf):
    """Build a container tree whose exact container depth equals len(kinds)."""
    value = leaf
    for kind, pos in zip(reversed(kinds), reversed(positions), strict=True):
        if kind == "dict":
            if pos == 0:
                value = {"deep": value, "mid": 1, "tail": "ok"}
            elif pos == 1:
                value = {"head": 1, "deep": value, "tail": "ok"}
            else:
                value = {"head": 1, "mid": 2, "deep": value}
        else:
            if pos == 0:
                value = [value, 1, "ok"]
            elif pos == 1:
                value = [1, value, "ok"]
            else:
                value = [1, 2, value]
    return value


def _fake_speechbrain_modules():
    package = ModuleType("speechbrain")
    package.__path__ = []
    inference = ModuleType("speechbrain.inference")
    inference.__path__ = []
    speaker = ModuleType("speechbrain.inference.speaker")
    speaker.EncoderClassifier = SimpleNamespace(
        from_hparams=Mock(return_value=SimpleNamespace(eval=Mock()))
    )
    return {
        **get_speechbrain_fetching_modules(),
        "torch": ModuleType("torch"),
        "speechbrain": package,
        "speechbrain.inference": inference,
        "speechbrain.inference.speaker": speaker,
    }


def _make_pcm_engine():
    class PcmEngine(SyntheticEvaluationEngine):
        def generate_voice(self, output_path, **_kwargs):
            times = np.arange(8000, dtype=np.float32) / 16000
            sf.write(output_path, 0.1 * np.sin(2 * np.pi * 180 * times), 16000)
            return True

    return PcmEngine


def _make_valid_adapter(root: Path, adapter_id: str = "voice"):
    adapter = root / adapter_id
    write_test_serving_adapter(adapter)
    sf.write(adapter / "ref_sample.wav", np.ones(8000, dtype=np.float32) * 0.1, 16000)
    engine_type = _make_pcm_engine()
    with (
        patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
        patch.object(evaluation, "apply_evaluation_seed"),
    ):
        valid = evaluation.evaluate_adapter({"id": adapter_id}, str(root), engine_type(), object(), "cpu")
    return adapter, valid, engine_type


class EvaluateLoraJsonSafetyTests(unittest.TestCase):
    def test_hypothesis_properties_use_shared_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(found), 3)
        for name, configured in found.items():
            with self.subTest(property=name):
                self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, configured)

    def test_depth_limit_constant_and_nesting_helper_boundaries(self):
        self.assertEqual(100, evaluation.MAX_JSON_DEPTH)
        self.assertFalse(evaluation._json_nesting_exceeds(123))
        self.assertFalse(evaluation._json_nesting_exceeds("text"))
        self.assertFalse(evaluation._json_nesting_exceeds(None))
        self.assertFalse(evaluation._json_nesting_exceeds(_make_nested_dict(100)))
        self.assertTrue(evaluation._json_nesting_exceeds(_make_nested_dict(101)))
        self.assertFalse(evaluation._json_nesting_exceeds(_make_nested_list(100)))
        self.assertTrue(evaluation._json_nesting_exceeds(_make_nested_list(101)))

        # Tuples count as containers when checked in-memory.
        nested_tuple = 1
        for _ in range(100):
            nested_tuple = (nested_tuple,)
        self.assertFalse(evaluation._json_nesting_exceeds(nested_tuple))
        self.assertTrue(evaluation._json_nesting_exceeds((nested_tuple,)))

        # Deep child in first, middle, and last sibling position for both dicts and lists.
        for container in ("dict", "list"):
            for position in (0, 1, 2):
                with self.subTest(container=container, position=position):
                    at_limit = _build_nested_container([container] * 100, [position] * 100, 7)
                    over_limit = _build_nested_container([container] * 101, [position] * 101, 7)
                    self.assertFalse(evaluation._json_nesting_exceeds(at_limit))
                    self.assertTrue(evaluation._json_nesting_exceeds(over_limit))

        # limit=0 boundary and container-only stack (no scalar blowup).
        self.assertFalse(evaluation._json_nesting_exceeds(123, 0))
        self.assertTrue(evaluation._json_nesting_exceeds({}, 0))
        self.assertFalse(evaluation._json_nesting_exceeds({}, 1))
        self.assertTrue(evaluation._json_nesting_exceeds({"a": {}}, 1))
        self.assertFalse(evaluation._json_text_nesting_exceeds('{"s": "' + '\\"' + '[' * 150 + '"}'))
        self.assertTrue(evaluation._json_text_nesting_exceeds('{"s": "\\\\"' + '[' * 101 + ']'))
        self.assertFalse(evaluation._json_text_nesting_exceeds("]" * 5))
        self.assertTrue(evaluation._json_text_nesting_exceeds(_make_nested_json_text(101, "list")))

    def test_load_json_file_accepts_valid_and_rejects_bad_utf8_depth_nonfinite_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "sample.json")

            # Valid edge floats and strings containing escaped quotes/brackets.
            valid_doc = {
                "zero": 0.0,
                "neg_zero": -0.0,
                "tiny": 1e-10,
                "max_finite": 1e308,
                "min_finite": -1e308,
                "brackets": '\\"[{' * 150 + '}]"',
            }
            path.write_text(json.dumps(valid_doc), encoding="utf-8")
            self.assertEqual(valid_doc, evaluation._load_json_file(str(path), expected_type=dict))
            self.assertEqual(valid_doc, evaluation._load_json_file(str(path)))

            # Exact depth 100 succeeds for both dict and list.
            for container, expected_type in (("dict", dict), ("list", list)):
                path.write_text(_make_nested_json_text(100, container), encoding="utf-8")
                loaded = evaluation._load_json_file(str(path), expected_type=expected_type)
                self.assertIsInstance(loaded, expected_type)

            # Invalid UTF-8 bytes raise ValueError, never UnicodeDecodeError.
            for raw in (b"\xff\xfe\x00\x00", b"\x80\x81", b'{"a": "\xe2\x82'):
                with self.subTest(invalid_utf8=raw):
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError) as raised:
                        evaluation._load_json_file(str(path), expected_type=dict)
                    self.assertNotIsInstance(raised.exception, UnicodeDecodeError)

            # UTF-8 BOM, malformed JSON, and 4,301-digit integers raise ValueError.
            for label, raw in (
                ("bom", b'\xef\xbb\xbf{"ok": true}'),
                ("empty", b""),
                ("truncated", b'{"ok":'),
                ("big_int", ('{"n": ' + "9" * 4301 + "}").encode("ascii")),
            ):
                with self.subTest(bad_payload=label):
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        evaluation._load_json_file(str(path), expected_type=dict)

            # Depth 101 and depth 1200+ raise ValueError before calling json.loads.
            for container in ("dict", "list"):
                for depth in (101, 1200):
                    with self.subTest(container=container, depth=depth):
                        path.write_text(_make_nested_json_text(depth, container), encoding="utf-8")
                        with patch.object(evaluation.json, "loads", wraps=json.loads) as loads_spy:
                            with self.assertRaises(ValueError) as raised:
                                evaluation._load_json_file(str(path))
                            loads_spy.assert_not_called()
                        self.assertNotIsInstance(raised.exception, RecursionError)

            # Duplicate object keys and unpaired UTF-16 surrogates raise ValueError;
            # valid decoded surrogate pairs (non-BMP emoji) are accepted.
            for label, raw in (
                ("dup_root_key", b'{"a": 1, "a": 2}'),
                ("dup_nested_key", b'{"outer": {"x": 1, "x": 2}}'),
                ("lone_surrogate_val", b'{"a": "\\ud800"}'),
                ("lone_surrogate_key", b'{"\\ud800": "ok"}'),
                ("lone_surrogate_top", b'"\\udc00"'),
            ):
                with self.subTest(reject_case=label):
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        evaluation._load_json_file(str(path))
            path.write_bytes(b'{"emoji": "\\ud83d\\ude00"}')
            self.assertEqual({"emoji": "\U0001f600"}, evaluation._load_json_file(str(path), expected_type=dict))

            # Byte size limit rejects oversized files and boolean limits cleanly.
            path.write_text('{"ok": true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "size limit"):
                evaluation._load_json_file(str(path), expected_type=dict, max_bytes=4)
            path.write_text("1", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "positive integer"):
                evaluation._load_json_file(str(path), max_bytes=True)

            # Symlinks, directories, and FIFOs fail closed with OSError without blocking.
            target = Path(tmp, "real.json")
            target.write_text('{"ok": true}', encoding="utf-8")
            if can_symlink():
                link = Path(tmp, "link.json")
                link.symlink_to(target)
                with self.assertRaises(OSError):
                    evaluation._load_json_file(str(link), expected_type=dict)
            subdir = Path(tmp, "dir.json")
            subdir.mkdir()
            with self.assertRaises(OSError):
                evaluation._load_json_file(str(subdir), expected_type=dict)
            if hasattr(os, "mkfifo"):
                fifo = Path(tmp, "pipe.json")
                os.mkfifo(fifo)
                with self.assertRaises(OSError):
                    evaluation._load_json_file(str(fifo), expected_type=dict)
            with patch.object(evaluation, "is_link_or_junction", return_value=True):
                with self.assertRaises(OSError):
                    evaluation._load_json_file(str(target), expected_type=dict)

            # Direct RecursionError from json.loads converts to ValueError on Python 3.10 and 3.14.
            path.write_text("{}", encoding="utf-8")
            with patch.object(evaluation.json, "loads", side_effect=RecursionError("deep")):
                with self.assertRaises(ValueError) as raised:
                    evaluation._load_json_file(str(path), expected_type=dict)
                self.assertNotIsInstance(raised.exception, RecursionError)

            # Non-finite floats via both parse_constant and parse_float raise ValueError.
            for token in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
                with self.subTest(nonfinite=token):
                    path.write_text(f'{{"v": {token}}}', encoding="utf-8")
                    with self.assertRaises(ValueError):
                        evaluation._load_json_file(str(path), expected_type=dict)
                    path.write_text(f"[{token}]", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        evaluation._load_json_file(str(path), expected_type=list)

            # Shape validation rejects unexpected top-level types.
            for payload in ("[]", "123", "true", "false", "null", '"str"'):
                with self.subTest(expected_dict_got=payload):
                    path.write_text(payload, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        evaluation._load_json_file(str(path), expected_type=dict)
            for payload in ("{}", "123", "true", "false", "null", '"str"'):
                with self.subTest(expected_list_got=payload):
                    path.write_text(payload, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        evaluation._load_json_file(str(path), expected_type=list)

            # Missing path propagates FileNotFoundError.
            with self.assertRaises(FileNotFoundError):
                evaluation._load_json_file(str(Path(tmp, "missing.json")), expected_type=dict)

    def test_remove_unpublished_probe_audio_handles_corrupt_deep_nonfinite_and_valid_reports(self):
        bad_payloads = [
            ("invalid_utf8", b"\xff\xfe\x00\x00"),
            ("bom", b'\xef\xbb\xbf{"probes": []}'),
            ("truncated", b"{bad"),
            ("big_int", ('{"n": ' + "9" * 4301 + "}").encode("ascii")),
            ("depth_101_list", _make_nested_json_text(101, "list").encode("ascii")),
            ("depth_101_dict", _make_nested_json_text(101, "dict").encode("ascii")),
            ("depth_1200_list", _make_nested_json_text(1200, "list").encode("ascii")),
            ("depth_1200_dict", _make_nested_json_text(1200, "dict").encode("ascii")),
            ("nan", b'{"probes": [{"audio_file": "new.wav", "score": NaN}]}'),
            ("inf", b'{"probes": [{"audio_file": "new.wav", "score": Infinity}]}'),
            ("neg_inf", b'{"probes": [{"audio_file": "new.wav", "score": -Infinity}]}'),
            ("overflow_pos", b'{"probes": [{"audio_file": "new.wav", "score": 1e309}]}'),
            ("overflow_neg", b'{"probes": [{"audio_file": "new.wav", "score": -1e309}]}'),
            ("nondict_list", b"[]"),
            ("nondict_int", b"123"),
            ("nondict_bool", b"true"),
            ("nondict_null", b"null"),
            ("nondict_str", b'"text"'),
            ("probes_missing", b"{}"),
            ("probes_null", b'{"probes": null}'),
            ("probes_dict", b'{"probes": {"bad": {}}}'),
            ("probes_str", b'{"probes": "abc"}'),
            ("probe_not_dict", b'{"probes": [123]}'),
            ("probe_missing_audio_file", b'{"probes": [{}]}'),
            ("probe_audio_file_list", b'{"probes": [{"audio_file": []}]}'),
            ("probe_audio_file_int", b'{"probes": [{"audio_file": 123}]}'),
            ("second_probe_missing_key", b'{"probes": [{"audio_file": "new.wav"}, {}]}'),
            ("second_probe_not_dict", b'{"probes": [{"audio_file": "new.wav"}, "bad"]}'),
        ]
        for label, payload in bad_payloads:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                adapter = Path(tmp)
                (adapter / "evaluation.json").write_bytes(payload)
                unpublished = adapter / "new.wav"
                unpublished.write_bytes(b"unpublished-audio")
                unrelated = adapter / "keep_other.wav"
                unrelated.write_bytes(b"unrelated-audio")
                evaluation.remove_unpublished_probe_audio(
                    {"probes": [{"audio_file": "new.wav"}]},
                    str(adapter),
                )
                self.assertFalse(unpublished.exists())
                self.assertEqual(b"unrelated-audio", unrelated.read_bytes())

        # Direct RecursionError from _load_json_file is also caught cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            unpublished = adapter / "new.wav"
            unpublished.write_bytes(b"unpublished-audio")
            with patch.object(evaluation, "_load_json_file", side_effect=RecursionError("deep")):
                evaluation.remove_unpublished_probe_audio(
                    {"probes": [{"audio_file": "new.wav"}]},
                    str(adapter),
                )
            self.assertFalse(unpublished.exists())

        # Missing evaluation.json removes unpublished probe cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            unpublished = adapter / "new.wav"
            unpublished.write_bytes(b"unpublished-audio")
            evaluation.remove_unpublished_probe_audio(
                {"probes": [{"audio_file": "new.wav"}]},
                str(adapter),
            )
            self.assertFalse(unpublished.exists())

        # Non-FileNotFoundError OSError must propagate without deleting probe audio.
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            kept = adapter / "published.wav"
            kept.write_bytes(b"keep")
            # Non-FileNotFoundError OSError must propagate without deleting probe audio.
            with patch.object(evaluation, "_load_json_file", side_effect=PermissionError("denied")):
                with self.assertRaises(PermissionError):
                    evaluation.remove_unpublished_probe_audio(
                        {"probes": [{"audio_file": "published.wav"}]},
                        str(adapter),
                    )
            self.assertEqual(b"keep", kept.read_bytes())

            if can_symlink():
                target = adapter / "target.json"
                target.write_text(json.dumps({"probes": [{"audio_file": "published.wav"}]}), encoding="utf-8")
                (adapter / "evaluation.json").symlink_to(target)
                with self.assertRaises(OSError):
                    evaluation.remove_unpublished_probe_audio(
                        {"probes": [{"audio_file": "published.wav"}]},
                        str(adapter),
                    )
                self.assertEqual(b"keep", kept.read_bytes())
                (adapter / "evaluation.json").unlink()

        # Valid evaluation.json parity: retain published audio and remove only unpublished audio.
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            (adapter / "evaluation.json").write_text(
                json.dumps({"probes": [{"audio_file": "keep.wav"}]}),
                encoding="utf-8",
            )
            kept = adapter / "keep.wav"
            stale = adapter / "stale.wav"
            kept.write_bytes(b"published")
            stale.write_bytes(b"unpublished")
            evaluation.remove_unpublished_probe_audio(
                {"probes": [{"audio_file": "keep.wav"}, {"audio_file": "stale.wav"}]},
                str(adapter),
            )
            self.assertEqual(b"published", kept.read_bytes())
            self.assertFalse(stale.exists())

    def test_is_complete_evaluation_rejects_corrupt_deep_nonfinite_and_nondict_candidates(self):
        identity = SyntheticEvaluationEngine().get_lora_serving_identity()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter, valid, engine_type = _make_valid_adapter(root)
            candidate = adapter / "candidates" / "epoch_001"
            write_test_serving_adapter(candidate, 2.0)
            sf.write(candidate / "ref_sample.wav", np.ones(8000, dtype=np.float32) * 0.1, 16000)
            with (
                patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
                patch.object(evaluation, "apply_evaluation_seed"),
            ):
                candidate_valid = evaluation.evaluate_adapter(
                    {"id": "voice"},
                    str(root),
                    engine_type(),
                    object(),
                    "cpu",
                    adapter_dir_override=str(candidate),
                )
            valid_with_cand = copy.deepcopy(valid)
            valid_with_cand["candidate_recommendation"] = {
                "recommended": "epoch_001",
                "cleanup": {"status": "complete"},
            }

            # Valid candidate report passes (parity).
            candidate_report = candidate / "evaluation.json"
            candidate_report.write_text(json.dumps(candidate_valid), encoding="utf-8")
            self.assertTrue(
                evaluation.is_complete_evaluation(
                    valid_with_cand,
                    str(adapter),
                    expected_serving_identity=identity,
                )
            )

            # Corrupt, deep, non-finite, and non-dict candidate reports return False cleanly.
            candidate_with_overflow = json.dumps(candidate_valid).replace(
                '"evaluated_at": ', '"evaluated_at": 1e309, "orig_at": '
            )
            candidate_with_nan = json.dumps(candidate_valid).replace(
                '"evaluated_at": ', '"evaluated_at": NaN, "orig_at": '
            )
            bad_candidate_payloads = [
                ("invalid_utf8", b"\xff\xfe\x00\x00"),
                ("bom", b'\xef\xbb\xbf' + json.dumps(candidate_valid).encode("utf-8")),
                ("big_int", ('{"n": ' + "9" * 4301 + "}").encode("ascii")),
                ("depth_101", _make_nested_json_text(101, "dict").encode("ascii")),
                ("depth_1200", _make_nested_json_text(1200, "list").encode("ascii")),
                ("nan", candidate_with_nan.encode("utf-8")),
                ("overflow", candidate_with_overflow.encode("utf-8")),
                ("inf", b'{"v": Infinity}'),
                ("neg_overflow", b'{"v": -1e309}'),
                ("nondict_list", b"[]"),
                ("nondict_int", b"123"),
                ("nondict_bool", b"true"),
                ("nondict_null", b"null"),
            ]
            for label, payload in bad_candidate_payloads:
                with self.subTest(candidate_case=label):
                    candidate_report.write_bytes(payload)
                    self.assertFalse(
                        evaluation.is_complete_evaluation(
                            valid_with_cand,
                            str(adapter),
                            expected_serving_identity=identity,
                        )
                    )

            # In-memory depth-101 dict passed directly returns False without RecursionError.
            deep_result = copy.deepcopy(valid)
            deep_result["extra"] = _make_nested_dict(100)
            self.assertFalse(
                evaluation.is_complete_evaluation(
                    deep_result,
                    str(adapter),
                    expected_serving_identity=identity,
                )
            )

            # Direct RecursionError inside is_complete_evaluation try block returns False.
            with patch.object(evaluation, "get_evidence_error", side_effect=RecursionError("deep")):
                self.assertFalse(
                    evaluation.is_complete_evaluation(
                        valid,
                        str(adapter),
                        expected_serving_identity=identity,
                    )
                )

            # Float version (4.0) and bool/huge-int metric values are rejected.
            float_version = copy.deepcopy(valid)
            float_version["version"] = 4.0
            self.assertFalse(
                evaluation.is_complete_evaluation(
                    float_version, str(adapter), expected_serving_identity=identity
                )
            )
            bool_metric = copy.deepcopy(valid)
            bool_metric["probes"][0]["metrics"]["speaker_similarity"] = True
            self.assertFalse(
                evaluation.is_complete_evaluation(
                    bool_metric, str(adapter), expected_serving_identity=identity
                )
            )
            big_int_metric = copy.deepcopy(valid)
            big_int_metric["probes"][0]["metrics"]["speaker_similarity"] = 10**309
            self.assertFalse(
                evaluation.is_complete_evaluation(
                    big_int_metric, str(adapter), expected_serving_identity=identity
                )
            )

    def test_evaluate_adapter_unobserved_check_rejects_corrupt_deep_nonfinite_and_nondict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter, valid, engine_type = _make_valid_adapter(root)
            report_path = adapter / "evaluation.json"

            # Valid historical report still raises HistoricalEvaluationPreserved (parity).
            report_path.write_text(json.dumps(valid), encoding="utf-8")
            with (
                patch.object(engine_type, "get_lora_serving_identity", return_value=None),
                patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
                patch.object(evaluation, "apply_evaluation_seed"),
            ):
                with self.assertRaises(evaluation.HistoricalEvaluationPreserved):
                    evaluation.evaluate_adapter({"id": "voice"}, str(root), engine_type(), object(), "cpu")

            valid_with_nan = json.dumps(valid).replace('"evaluated_at": ', '"evaluated_at": NaN, "orig_at": ')
            valid_with_overflow = json.dumps(valid).replace(
                '"evaluated_at": ', '"evaluated_at": 1e309, "orig_at": '
            )
            bad_reports = [
                ("invalid_utf8", b"\xff\xfe\x00\x00"),
                ("bom", b'\xef\xbb\xbf' + json.dumps(valid).encode("utf-8")),
                ("truncated", b"{bad"),
                ("big_int", ('{"n": ' + "9" * 4301 + "}").encode("ascii")),
                ("depth_101", _make_nested_json_text(101, "dict").encode("ascii")),
                ("depth_1200", _make_nested_json_text(1200, "list").encode("ascii")),
                ("nan", valid_with_nan.encode("utf-8")),
                ("overflow", valid_with_overflow.encode("utf-8")),
                ("nondict_list", b"[]"),
                ("nondict_int", b"123"),
                ("nondict_bool", b"true"),
                ("nondict_null", b"null"),
            ]
            for label, payload in bad_reports:
                with self.subTest(report_case=label):
                    report_path.write_bytes(payload)
                    before_files = sorted(p.name for p in adapter.iterdir())
                    with (
                        patch.object(engine_type, "get_lora_serving_identity", return_value=None),
                        patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
                        patch.object(evaluation, "apply_evaluation_seed"),
                    ):
                        with self.assertRaisesRegex(ValueError, "--overwrite") as raised:
                            evaluation.evaluate_adapter(
                                {"id": "voice"}, str(root), engine_type(), object(), "cpu"
                            )
                    self.assertNotIsInstance(raised.exception, evaluation.HistoricalEvaluationPreserved)
                    self.assertNotIsInstance(raised.exception, UnicodeDecodeError)
                    self.assertNotIsInstance(raised.exception, RecursionError)
                    self.assertEqual(payload, report_path.read_bytes())
                    self.assertEqual(before_files, sorted(p.name for p in adapter.iterdir()))

            # Broken symlink at evaluation.json must fail closed without --overwrite.
            if can_symlink():
                report_path.unlink()
                report_path.symlink_to(adapter / "missing_target.json")
                with (
                    patch.object(engine_type, "get_lora_serving_identity", return_value=None),
                    patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
                    patch.object(evaluation, "apply_evaluation_seed"),
                ):
                    with self.assertRaises(OSError):
                        evaluation.evaluate_adapter({"id": "voice"}, str(root), engine_type(), object(), "cpu")
                report_path.unlink()

            # Direct RecursionError from _load_json_file maps to the same ValueError refusal.
            report_path.write_text("{}", encoding="utf-8")
            with (
                patch.object(engine_type, "get_lora_serving_identity", return_value=None),
                patch.object(evaluation, "_load_json_file", side_effect=RecursionError("deep")),
                patch.object(evaluation, "apply_evaluation_seed"),
            ):
                with self.assertRaisesRegex(ValueError, "--overwrite") as raised:
                    evaluation.evaluate_adapter({"id": "voice"}, str(root), engine_type(), object(), "cpu")
                self.assertNotIsInstance(raised.exception, evaluation.HistoricalEvaluationPreserved)

    def test_main_rejects_bad_manifest_before_model_init(self):
        bad_manifests = [
            ("invalid_utf8", b"\xff\xfe\x00\x00"),
            ("bom", b'\xef\xbb\xbf[{"id": "voice"}]'),
            ("truncated", b"[{"),
            ("big_int", ('[{"id": "voice", "n": ' + "9" * 4301 + "}]").encode("ascii")),
            ("depth_101", _make_nested_json_text(101, "list").encode("ascii")),
            ("depth_1200", _make_nested_json_text(1200, "list").encode("ascii")),
            ("nan", b'[{"id": "voice", "score": NaN}]'),
            ("inf", b'[{"id": "voice", "score": Infinity}]'),
            ("neg_inf", b'[{"id": "voice", "score": -Infinity}]'),
            ("overflow_pos", b'[{"id": "voice", "score": 1e309}]'),
            ("overflow_neg", b'[{"id": "voice", "score": -1e309}]'),
            ("nonlist_dict", b"{}"),
            ("nonlist_int", b"123"),
            ("nonlist_bool", b"true"),
            ("nonlist_null", b"null"),
            ("nonlist_str", b'"voice"'),
            ("entry_int", b"[123]"),
            ("entry_str", b'["voice"]'),
            ("entry_null", b"[null]"),
            ("entry_list", b"[[]]"),
        ]
        for label, payload in bad_manifests:
            with self.subTest(manifest_case=label), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                models.mkdir()
                manifest = Path(tmp, "manifest.json")
                manifest.write_bytes(payload)
                argv = [
                    "evaluate_lora.py",
                    "--manifest",
                    str(manifest),
                    "--models-dir",
                    str(models),
                    "--config",
                    "unused",
                ]
                with (
                    patch.dict(sys.modules, {"torch": ModuleType("torch")}),
                    patch.object(sys, "argv", argv),
                    patch.object(evaluation, "resolve_device") as resolve_device,
                    patch.object(evaluation, "TTSEngine") as tts_engine,
                ):
                    with self.assertRaises(ValueError) as raised:
                        evaluation.main()
                    self.assertNotIsInstance(raised.exception, UnicodeDecodeError)
                    self.assertNotIsInstance(raised.exception, RecursionError)
                    resolve_device.assert_not_called()
                    tts_engine.assert_not_called()

    def test_main_rebuilds_corrupt_utf8_deep_nonfinite_and_nondict_evaluation_cache(self):
        bad_caches = [
            ("invalid_utf8", b"\xff\xfe\x00\x00"),
            ("bom", b'\xef\xbb\xbf{"version": 4}'),
            ("truncated", b'{"version":'),
            ("big_int", ('{"n": ' + "9" * 4301 + "}").encode("ascii")),
            ("depth_101_dict", _make_nested_json_text(101, "dict").encode("ascii")),
            ("depth_1200_list", _make_nested_json_text(1200, "list").encode("ascii")),
            ("nan", b'{"evaluated_at": NaN}'),
            ("inf", b'{"evaluated_at": Infinity}'),
            ("neg_inf", b'{"evaluated_at": -Infinity}'),
            ("overflow_pos", b'{"evaluated_at": 1e309}'),
            ("overflow_neg", b'{"evaluated_at": -1e309}'),
            ("nondict_list", b"[]"),
            ("nondict_int", b"123"),
            ("nondict_bool", b"true"),
            ("nondict_null", b"null"),
            ("nondict_str", b'"bad"'),
        ]
        for label, payload in bad_caches:
            with self.subTest(cache_case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                adapter, _valid, engine_type = _make_valid_adapter(root)
                cache = adapter / "evaluation.json"
                cache.write_bytes(payload)
                manifest = root / "manifest.json"
                manifest.write_text('[{"id": "voice", "name": "Fixture"}]', encoding="utf-8")
                config = root / "config.json"
                config.write_text("{}", encoding="utf-8")
                argv = [
                    "evaluate_lora.py",
                    "--manifest",
                    str(manifest),
                    "--models-dir",
                    str(root),
                    "--config",
                    str(config),
                    "--device",
                    "cpu",
                ]
                with (
                    patch.dict(sys.modules, _fake_speechbrain_modules()),
                    patch.object(sys, "argv", argv),
                    patch.object(evaluation, "resolve_device", return_value="cpu"),
                    patch.object(evaluation, "TTSEngine", engine_type),
                    patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
                    patch.object(evaluation, "apply_evaluation_seed"),
                    patch.object(evaluation, "evaluate_adapter", wraps=evaluation.evaluate_adapter) as run_eval,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(0, evaluation.main())
                    run_eval.assert_called_once()
                    rebuilt = evaluation._load_json_file(str(cache), expected_type=dict)
                    self.assertEqual("pass", rebuilt["status"])
                    self.assertEqual(
                        "pass",
                        json.loads(manifest.read_text(encoding="utf-8"))[0]["evaluation"]["status"],
                    )
                    run_eval.reset_mock()
                    self.assertEqual(0, evaluation.main())
                    run_eval.assert_not_called()

        # Direct RecursionError when main() reads evaluation.json also rebuilds cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter, _valid, engine_type = _make_valid_adapter(root)
            cache = adapter / "evaluation.json"
            cache.write_text("{}", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text('[{"id": "voice"}]', encoding="utf-8")
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            argv = [
                "evaluate_lora.py",
                "--manifest",
                str(manifest),
                "--models-dir",
                str(root),
                "--config",
                str(config),
                "--device",
                "cpu",
            ]
            real_loader = evaluation._load_json_file

            def raise_on_eval(path, **kwargs):
                if Path(path) == cache:
                    raise RecursionError("deep")
                return real_loader(path, **kwargs)

            with (
                patch.dict(sys.modules, _fake_speechbrain_modules()),
                patch.object(sys, "argv", argv),
                patch.object(evaluation, "resolve_device", return_value="cpu"),
                patch.object(evaluation, "TTSEngine", engine_type),
                patch.object(evaluation, "get_speaker_similarity", return_value=0.9),
                patch.object(evaluation, "apply_evaluation_seed"),
                patch.object(evaluation, "_load_json_file", side_effect=raise_on_eval),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(0, evaluation.main())
            rebuilt = real_loader(str(cache), expected_type=dict)
            self.assertEqual("pass", rebuilt["status"])

    def test_main_skip_and_retained_candidates_guard_malformed_recommendation_fields(self):
        # Parity on valid candidate record retention.
        records = [{"id": "epoch_001"}, {"id": "epoch_002"}, {"id": "incomplete"}]
        self.assertEqual(
            [{"id": "epoch_002"}, {"id": "incomplete"}],
            evaluation.get_retained_candidate_records(
                records, "epoch_002", [{"id": "incomplete", "status": "skipped_incomplete"}]
            ),
        )
        # Malformed candidate lists or skipped records never crash.
        for bad_records in ("not-a-list", None, 123, {"id": "epoch_002"}):
            self.assertEqual([], evaluation.get_retained_candidate_records(bad_records, "epoch_002"))
        for bad_skipped in ("not-a-list", None, 123, {"id": "incomplete"}):
            self.assertEqual(
                [{"id": "epoch_002"}],
                evaluation.get_retained_candidate_records(
                    ["epoch_001", 123, {"id": "epoch_002"}],
                    "epoch_002",
                    bad_skipped,
                ),
            )
        self.assertEqual(
            [{"id": "epoch_002"}],
            evaluation.get_retained_candidate_records(
                records,
                "epoch_002",
                [123, {}, {"id": 99}],
            ),
        )
        # Unhashable and bool/int recommended values never crash or alias integer IDs.
        for bad_recommended in (["bad"], {"a": 1}, True, 1, None, ""):
            self.assertEqual(
                [],
                evaluation.get_retained_candidate_records(
                    [{"id": 1}, {"id": "epoch_002"}],
                    bad_recommended,
                    [],
                ),
            )

        # A not_tested evaluation with a malformed candidate_recommendation skips cleanly in main().
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "pl_voice"
            write_test_serving_adapter(adapter)
            meta_path = adapter / "training_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.update({"language": "auto", "dataset_language": "pl"})
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            for bad_rec in ("not-a-dict", {"recommended": ["bad"]}, {"recommended": True}):
                with self.subTest(bad_rec=bad_rec):
                    not_tested = evaluation.build_not_tested_evaluation(
                        str(adapter), "pl", "No probes", evaluation.get_tts_model_settings({"tts": {"language": "auto"}})
                    )
                    not_tested["candidate_recommendation"] = bad_rec
                    (adapter / "evaluation.json").write_text(json.dumps(not_tested), encoding="utf-8")
                    manifest = root / "manifest.json"
                    manifest.write_text(
                        json.dumps([{"id": "pl_voice", "language": "auto", "dataset_language": "pl"}]),
                        encoding="utf-8",
                    )
                    config = root / "config.json"
                    config.write_text("{}", encoding="utf-8")
                    argv = [
                        "evaluate_lora.py",
                        "--manifest",
                        str(manifest),
                        "--models-dir",
                        str(root),
                        "--config",
                        str(config),
                        "--device",
                        "cpu",
                    ]
                    with (
                        patch.dict(sys.modules, _fake_speechbrain_modules()),
                        patch.object(sys, "argv", argv),
                        patch.object(evaluation, "resolve_device", return_value="cpu"),
                        patch.object(evaluation, "TTSEngine", _make_pcm_engine()),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(0, evaluation.main())
                    saved = json.loads(manifest.read_text(encoding="utf-8"))[0]["evaluation"]
                    self.assertEqual("not_tested", saved["status"])
                    self.assertNotIn("recommended_candidate", saved)

    @given(
        depth=st.integers(min_value=0, max_value=110),
        kinds=st.lists(st.sampled_from(["dict", "list"]), min_size=110, max_size=110),
        positions=st.lists(st.integers(min_value=0, max_value=2), min_size=110, max_size=110),
        leaf=st.one_of(
            st.none(),
            st.booleans(),
            st.integers(min_value=-10**9, max_value=10**9),
            st.floats(allow_nan=False, allow_infinity=False, width=64),
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=24),
        ),
    )
    @example(depth=100, kinds=["dict"] * 110, positions=[0] * 110, leaf=1)
    @example(depth=101, kinds=["dict"] * 110, positions=[2] * 110, leaf=1)
    @example(depth=100, kinds=["list"] * 110, positions=[1] * 110, leaf=0.5)
    @example(depth=101, kinds=["list"] * 110, positions=[2] * 110, leaf=0.5)
    def test_property_load_json_depth_boundary_and_roundtrip(self, depth, kinds, positions, leaf):
        structure = _build_nested_container(kinds[:depth], positions[:depth], leaf)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "prop.json")
            path.write_text(json.dumps(structure, allow_nan=False), encoding="utf-8")
            if depth <= evaluation.MAX_JSON_DEPTH:
                self.assertFalse(evaluation._json_nesting_exceeds(structure))
                loaded = evaluation._load_json_file(str(path))
                self.assertEqual(structure, loaded)
            else:
                self.assertTrue(evaluation._json_nesting_exceeds(structure))
                with self.assertRaises(ValueError) as raised:
                    evaluation._load_json_file(str(path))
                self.assertNotIsInstance(raised.exception, RecursionError)

    @given(
        payload=st.one_of(
            st.binary(min_size=1, max_size=32).map(lambda b: b"\xff" + b),
            st.sampled_from([b"[]", b"123", b"true", b"false", b"null", b'"s"']),
            st.sampled_from(
                [
                    b'{"x": NaN}',
                    b'{"x": Infinity}',
                    b'{"x": -Infinity}',
                    b'{"x": 1e309}',
                    b'{"x": -1e309}',
                ]
            ),
        )
    )
    @example(payload=b"\xff\xfe\x00\x00")
    @example(payload=b'{"x": 1e309}')
    @example(payload=b"[]")
    def test_property_corrupt_or_nondict_evaluation_json_is_safe_in_cleanup_and_loader(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            report = adapter / "evaluation.json"
            report.write_bytes(payload)
            with self.assertRaises(ValueError) as raised:
                evaluation._load_json_file(str(report), expected_type=dict)
            self.assertNotIsInstance(raised.exception, UnicodeDecodeError)
            self.assertNotIsInstance(raised.exception, RecursionError)

            unpublished = adapter / "attempt_probe.wav"
            unpublished.write_bytes(b"stale")
            keep_other = adapter / "keep.wav"
            keep_other.write_bytes(b"keep")
            evaluation.remove_unpublished_probe_audio(
                {"probes": [{"audio_file": "attempt_probe.wav"}]},
                str(adapter),
            )
            self.assertFalse(unpublished.exists())
            self.assertEqual(b"keep", keep_other.read_bytes())

    @given(
        published_ids=st.lists(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8),
            min_size=0,
            max_size=5,
            unique=True,
        ),
        attempt_extra_ids=st.lists(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8),
            min_size=1,
            max_size=5,
            unique=True,
        ),
        score=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    @example(published_ids=["narration", "dialogue"], attempt_extra_ids=["retry"], score=0.9)
    def test_property_valid_probe_cleanup_retains_published_and_removes_unpublished(
        self, published_ids, attempt_extra_ids, score
    ):
        published_names = [f"pub_{name}.wav" for name in published_ids]
        extra_names = [f"new_{name}.wav" for name in attempt_extra_ids]
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp)
            for name in published_names:
                (adapter / name).write_bytes(f"published:{name}".encode("ascii"))
            for name in extra_names:
                (adapter / name).write_bytes(f"unpublished:{name}".encode("ascii"))
            report = {
                "probes": [
                    {"audio_file": name, "metrics": {"speaker_similarity": score}}
                    for name in published_names
                ]
            }
            (adapter / "evaluation.json").write_text(
                json.dumps(report, allow_nan=False), encoding="utf-8"
            )
            attempt = {"probes": [{"audio_file": name} for name in published_names + extra_names]}
            evaluation.remove_unpublished_probe_audio(attempt, str(adapter))
            for name in published_names:
                self.assertEqual(f"published:{name}".encode("ascii"), (adapter / name).read_bytes())
            for name in extra_names:
                self.assertFalse((adapter / name).exists())


if __name__ == "__main__":
    unittest.main()
