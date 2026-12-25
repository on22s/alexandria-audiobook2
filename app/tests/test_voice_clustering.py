import copy
import errno
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
import numpy as np

from tests import hypothesis_profile
import voice_clustering
from voice_clustering import cluster_voices, load_cluster_overrides


class VoiceClusteringTests(unittest.TestCase):
    def canonical(self, labels, clusters):
        return sorted(sorted(labels[index] for index in cluster) for cluster in clusters)

    def test_clustering_is_invariant_to_input_order(self):
        labels = ["b", "a", "c"]
        matrix = np.array([[1, .8, .2], [.8, 1, .3], [.2, .3, 1]])
        expected, _ = cluster_voices(labels, matrix, .45)
        permutation = [2, 0, 1]
        shuffled_labels = [labels[index] for index in permutation]
        shuffled = matrix[np.ix_(permutation, permutation)]
        actual, _ = cluster_voices(shuffled_labels, shuffled, .45)
        self.assertEqual(self.canonical(labels, expected),
                         self.canonical(shuffled_labels, actual))

    def test_complete_link_prevents_similarity_chain_overmerge(self):
        labels = ["a", "b", "c"]
        matrix = np.array([[1, .9, .2], [.9, 1, .9], [.2, .9, 1]])
        clusters, decisions = cluster_voices(labels, matrix, .45)
        self.assertEqual([["a", "b"], ["c"]], self.canonical(labels, clusters))
        self.assertEqual(1, len(decisions))

    def test_manual_merge_and_split_are_persistent_constraints(self):
        labels = ["a", "b", "c"]
        matrix = np.array([[1, .1, .9], [.1, 1, .9], [.9, .9, 1]])
        clusters, decisions = cluster_voices(
            labels, matrix, .45, {"merge": [["a", "b"]], "split": [["b", "c"]]})
        self.assertEqual([["a", "b"], ["c"]], self.canonical(labels, clusters))
        self.assertEqual("manual_merge", decisions[0]["type"])

    def test_conflicting_and_unknown_overrides_fail_loud(self):
        matrix = np.eye(2)
        with self.assertRaisesRegex(ValueError, "conflict"):
            cluster_voices(["a", "b"], matrix, .45,
                           {"merge": [["a", "b"]], "split": [["a", "b"]]})
        with self.assertRaisesRegex(ValueError, "unknown"):
            cluster_voices(["a", "b"], matrix, .45,
                           {"merge": [], "split": [["a", "missing"]]})

    def test_override_file_is_narrator_scoped_and_versioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            path.write_text(json.dumps({
                "version": 1,
                "narrators": {"Narrator": {"merge": [["one", "two"]], "split": []}},
            }), encoding="utf-8")
            self.assertEqual([["one", "two"]],
                             load_cluster_overrides(path, "Narrator")["merge"])
            self.assertEqual({"merge": [], "split": []},
                             load_cluster_overrides(path, "Different"))




class SimilarityMatrixValidationTests(unittest.TestCase):
    def test_nonfinite_or_asymmetric_matrices_are_rejected_before_clustering(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            for position in ((0, 0), (0, 1)):
                with self.subTest(value=value, position=position):
                    matrix = np.array([[1, .8], [.8, 1]])
                    matrix[position] = value
                    with self.assertRaisesRegex(ValueError, "finite"):
                        cluster_voices(["a", "b"], matrix, .45)
        for matrix in (np.array([[1, .9], [.1, 1]]),
                       np.array([[1, .450000001], [.449999999, 1]])):
            with self.subTest(matrix=matrix):
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    cluster_voices(["a", "b"], matrix, .45)

    def test_one_split_member_can_merge_with_an_unrelated_label(self):
        # Finding841 claims this valid override is rejected. Both controls
        # exercise real decision generation and retained cannot-link edges.
        labels = ["a", "b", "c"]
        matrix = np.full((3, 3), .9)
        np.fill_diagonal(matrix, 1)
        before = matrix.copy()
        clusters, decisions = cluster_voices(labels, matrix, .45,
            {"merge": [["a", "c"]], "split": [["a", "b"]]})
        actual = sorted(sorted(labels[index] for index in group) for group in clusters)
        self.assertEqual([["a", "c"], ["b"]], actual)
        self.assertEqual([{"type": "manual_merge", "labels": ["a", "c"]}], decisions)
        np.testing.assert_array_equal(before, matrix)
        with self.assertRaisesRegex(ValueError, "conflict"):
            cluster_voices(labels, matrix, .45,
                {"merge": [["a", "b"]], "split": [["a", "b"]]})


_NARRATOR_TEXT = st.text(min_size=1, max_size=24)
_LABEL_TEXT = st.text(min_size=1, max_size=24)
_MERGE_GROUP = st.lists(_LABEL_TEXT, min_size=2, max_size=4)
_SPLIT_PAIR = st.lists(_LABEL_TEXT, min_size=2, max_size=2)
_NON_DICT_ROOTS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-1000, 1000),
    st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
    st.text(max_size=20),
    st.lists(st.integers(-10, 10), max_size=5),
)
_INVALID_VERSIONS = st.one_of(
    st.booleans(),
    st.none(),
    st.floats(-100, 100, allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
    st.integers(-100, 100).filter(lambda value: value != 1),
    st.lists(st.integers(0, 3), max_size=3),
    st.dictionaries(st.text(max_size=6), st.integers(0, 3), max_size=2),
)
_INVALID_UTF8_BYTES = st.one_of(
    st.just(b"\xff\xfe"),
    st.just(b"\x80"),
    st.just(b"\xc3\x28"),
    st.just(b"\xef\xbb\xbf\xff"),
    st.builds(
        lambda prefix, bad, suffix: prefix + bad + suffix,
        st.sampled_from((b"", b"\xef\xbb\xbf", b'{"version": 1, "narrators": {"')),
        st.sampled_from((b"\x80", b"\xc0\xaf", b"\xe0\x80\x80", b"\xed\xa0\x80", b"\xff")),
        st.binary(max_size=12),
    ),
)


class ClusterOverrideSafetyTests(unittest.TestCase):
    def test_non_dict_root_json_raises_value_error_without_mutating_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            for payload in ("[]", '["a"]', '"x"', "123", "null", "true", "false", "1.5"):
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding="utf-8")
                    before = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, "JSON object"):
                        load_cluster_overrides(path, "Narrator")
                    self.assertEqual(before, path.read_bytes())

    def test_boolean_and_non_integer_versions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            for payload in (
                {"version": True, "narrators": {}},
                {"version": False, "narrators": {}},
                {"version": 1.0, "narrators": {}},
                {"version": "1", "narrators": {}},
                {"version": None, "narrators": {}},
                {"version": 0, "narrators": {}},
                {"version": 2, "narrators": {}},
                {"narrators": {}},
            ):
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "version"):
                        load_cluster_overrides(path, "Narrator")
            path.write_text(json.dumps({"version": 1, "narrators": {}}), encoding="utf-8")
            self.assertEqual({"merge": [], "split": []}, load_cluster_overrides(path, "Narrator"))

    def test_invalid_utf8_bytes_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            for raw in (b"\xff\xfe", b"\x80", b"\xc3\x28", b"\xef\xbb\xbf\xff", b'{"version":1}\xfe'):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, "UTF-8") as ctx:
                        load_cluster_overrides(path, "Narrator")
                    self.assertIs(ValueError, type(ctx.exception))

    def test_utf8_bom_valid_file_matches_plain_utf8_and_bad_bom_fails(self):
        payload = {
            "version": 1,
            "narrators": {
                "Narrator": {"merge": [["voice_a", "voice_b"]], "split": [["voice_b", "voice_c"]]},
                "Other": {"merge": [["voice_x", "voice_y"]], "split": []},
            },
        }
        encoded = json.dumps(payload).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp, "plain.json")
            bom = Path(tmp, "bom.json")
            plain.write_bytes(encoded)
            bom.write_bytes(b"\xef\xbb\xbf" + encoded)
            expected = load_cluster_overrides(plain, "Narrator")
            self.assertEqual(expected, load_cluster_overrides(bom, "Narrator"))
            self.assertEqual({"merge": [], "split": []}, load_cluster_overrides(bom, "Missing"))
            for bad_raw in (b"", b"\xef\xbb\xbf", b"\xef\xbb\xbf\xef\xbb\xbf" + encoded):
                with self.subTest(length=len(bad_raw)):
                    bom.write_bytes(bad_raw)
                    with self.assertRaises(ValueError):
                        load_cluster_overrides(bom, "Narrator")

    def test_deeply_nested_json_raises_value_error_across_python_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            for name, raw in (
                ("depth_1500_list", b"[" * 1500 + b"]" * 1500),
                ("depth_1500_object", b'{"x":' * 1500 + b"0" + b"}" * 1500),
                ("depth_1m_in_valid_envelope",
                 b'{"version":1,"narrators":{},"extra":' + b"[" * 1_000_000 + b"]" * 1_000_000 + b"}"),
            ):
                with self.subTest(name=name):
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        load_cluster_overrides(path, "Narrator")

    def test_nonfinite_json_constants_and_overflow_floats_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            for payload in (
                "NaN",
                "Infinity",
                "-Infinity",
                '{"version": NaN, "narrators": {}}',
                '{"version": 1, "narrators": {}, "extra": NaN}',
                '{"version": 1, "narrators": {}, "extra": Infinity}',
                '{"version": 1, "narrators": {}, "extra": -Infinity}',
                '{"version": 1, "narrators": {}, "extra": 1e999}',
                '{"version": 1, "narrators": {}, "extra": -1e999}',
            ):
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        load_cluster_overrides(path, "Narrator")

    def test_malformed_narrators_and_nested_override_fields_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            bad_documents = (
                {"version": 1},
                {"version": 1, "narrators": None},
                {"version": 1, "narrators": []},
                {"version": 1, "narrators": "Narrator"},
                {"version": 1, "narrators": 123},
                {"version": 1, "narrators": True},
                {"version": 1, "narrators": {"Narrator": None}},
                {"version": 1, "narrators": {"Narrator": []}},
                {"version": 1, "narrators": {"Narrator": "bad"}},
                {"version": 1, "narrators": {"Narrator": {"merge": None, "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": None}}},
                {"version": 1, "narrators": {"Narrator": {"merge": "ab", "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": {}}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [123], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": ["a", "b"], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [[]], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [["only_one"]], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [["a", 1]], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [["a", True]], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [["a", None]], "split": []}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": [123]}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": ["a", "b"]}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": [["only_one"]]}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": [["a", "b", "c"]]}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": [["a", 1]]}}},
                {"version": 1, "narrators": {"Narrator": {"merge": [], "split": [["a", None]]}}},
            )
            for doc in bad_documents:
                with self.subTest(doc=doc):
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_cluster_overrides(path, "Narrator")
            for raw_dup in (
                '{"version": 2, "version": 1, "narrators": {}}',
                '{"version": 1, "version": 2, "narrators": {}}',
                '{"version": 1, "narrators": {"Narrator": {"merge": [["a", "b"]]}, "Narrator": {"merge": []}}}',
            ):
                with self.subTest(raw_dup=raw_dup):
                    path.write_text(raw_dup, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "duplicate key"):
                        load_cluster_overrides(path, "Narrator")

    def test_missing_symlink_nonregular_and_oversized_paths_are_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual({"merge": [], "split": []},
                             load_cluster_overrides(root / "missing.json", "Narrator"))
            self.assertEqual({"merge": [], "split": []},
                             load_cluster_overrides(root / "no_dir" / "missing.json", "Narrator"))

            valid = root / "valid.json"
            valid.write_text(json.dumps({
                "version": 1,
                "narrators": {"Narrator": {"merge": [["a", "b"]], "split": [["b", "c"]]}},
            }), encoding="utf-8")
            self.assertEqual({"merge": [["a", "b"]], "split": [["b", "c"]]},
                             load_cluster_overrides(str(valid), "Narrator"))

            subdir = root / "overrides_dir"
            subdir.mkdir()
            with self.assertRaisesRegex(ValueError, "regular file"):
                load_cluster_overrides(subdir, "Narrator")

            if hasattr(os, "mkfifo"):
                pipe = root / "overrides.fifo"
                os.mkfifo(pipe)
                with self.assertRaisesRegex(ValueError, "regular file"):
                    load_cluster_overrides(pipe, "Narrator")

            try:
                link_valid = root / "link_valid.json"
                link_valid.symlink_to(valid)
                link_broken = root / "link_broken.json"
                link_broken.symlink_to(root / "absent.json")
            except OSError:
                pass
            else:
                for link in (link_valid, link_broken):
                    with self.subTest(link=link.name):
                        with self.assertRaisesRegex(ValueError, "symlink"):
                            load_cluster_overrides(link, "Narrator")

            with patch.object(voice_clustering.os, "lstat",
                              return_value=SimpleNamespace(st_mode=stat.S_IFLNK | 0o777)):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    load_cluster_overrides(valid, "Narrator")

            with patch.object(voice_clustering.os, "open",
                              side_effect=OSError(errno.ELOOP, "Too many levels of symbolic links")):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    load_cluster_overrides(valid, "Narrator")

            with patch.object(voice_clustering.os, "open",
                              side_effect=FileNotFoundError("vanished")):
                self.assertEqual({"merge": [], "split": []},
                                 load_cluster_overrides(valid, "Narrator"))

            emlink = getattr(errno, "EMLINK", -1)
            with patch.object(voice_clustering.os, "open",
                              side_effect=OSError(emlink, "Too many links")):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    load_cluster_overrides(valid, "Narrator")

            real_open = os.open
            seen_flags = []

            def record_open(target, flags):
                seen_flags.append(flags)
                return real_open(target, flags)

            with patch.object(voice_clustering.os, "open", side_effect=record_open):
                load_cluster_overrides(valid, "Narrator")
            self.assertEqual(1, len(seen_flags))
            for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
                if hasattr(os, flag_name):
                    self.assertTrue(seen_flags[0] & getattr(os, flag_name), flag_name)

            binary_flags = []
            fake_binary = 1 << 25
            with (
                patch.object(voice_clustering.os, "O_BINARY", fake_binary, create=True),
                patch.object(voice_clustering.os, "open",
                             side_effect=lambda _t, flags: (binary_flags.append(flags), 97)[1]),
                patch.object(voice_clustering.os, "fstat",
                             return_value=SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_size=0)),
                patch.object(voice_clustering.os, "close"),
            ):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    load_cluster_overrides(valid, "Narrator")
            self.assertEqual(1, len(binary_flags))
            self.assertTrue(binary_flags[0] & fake_binary)

            # Verify fallback when O_NOFOLLOW/O_NONBLOCK are absent (Windows).
            saved_attrs = {}
            for flag_name in ("O_NOFOLLOW", "O_NONBLOCK"):
                if hasattr(voice_clustering.os, flag_name):
                    saved_attrs[flag_name] = getattr(voice_clustering.os, flag_name)
                    delattr(voice_clustering.os, flag_name)
            try:
                self.assertEqual({"merge": [["a", "b"]], "split": [["b", "c"]]},
                                 load_cluster_overrides(valid, "Narrator"))
                with self.assertRaisesRegex(ValueError, "regular file"):
                    load_cluster_overrides(subdir, "Narrator")
                if hasattr(os, "mkfifo"):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        load_cluster_overrides(pipe, "Narrator")
            finally:
                for flag_name, value in saved_attrs.items():
                    setattr(voice_clustering.os, flag_name, value)

            # Verify lstat->open non-regular race rejects and closes descriptor.
            closed_fds = []
            with (
                patch.object(voice_clustering.os, "lstat",
                             return_value=SimpleNamespace(st_mode=stat.S_IFREG | 0o600)),
                patch.object(voice_clustering.os, "open", return_value=99),
                patch.object(voice_clustering.os, "fstat",
                             return_value=SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_size=0)),
                patch.object(voice_clustering.os, "close", side_effect=closed_fds.append),
            ):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    load_cluster_overrides(valid, "Narrator")
            self.assertEqual([99], closed_fds)

            valid_bytes = valid.read_bytes()
            with patch.object(voice_clustering, "MAX_CLUSTER_OVERRIDES_BYTES", len(valid_bytes)):
                self.assertEqual({"merge": [["a", "b"]], "split": [["b", "c"]]},
                                 load_cluster_overrides(valid, "Narrator"))

            with patch.object(voice_clustering, "MAX_CLUSTER_OVERRIDES_BYTES", 32):
                closed_oversized = []
                with (
                    patch.object(voice_clustering.os, "open", return_value=98),
                    patch.object(voice_clustering.os, "fstat",
                                 return_value=SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_size=33)),
                    patch.object(voice_clustering.os, "close", side_effect=closed_oversized.append),
                    patch.object(voice_clustering.os, "fdopen",
                                 side_effect=AssertionError("must reject oversized st_size before reading")),
                ):
                    with self.assertRaisesRegex(ValueError, "exceeds"):
                        load_cluster_overrides(valid, "Narrator")
                self.assertEqual([98], closed_oversized)

                read_sizes = []
                real_fdopen = os.fdopen

                class SpyStream:
                    def __init__(self, inner):
                        self._inner = inner

                    def __enter__(self):
                        self._inner.__enter__()
                        return self

                    def __exit__(self, *args):
                        return self._inner.__exit__(*args)

                    def read(self, size=-1):
                        read_sizes.append(size)
                        return self._inner.read(size)

                def spy_fdopen(fd, mode):
                    return SpyStream(real_fdopen(fd, mode))

                real_fstat = os.fstat
                with (
                    patch.object(
                        voice_clustering.os,
                        "fstat",
                        side_effect=lambda fd: SimpleNamespace(st_mode=real_fstat(fd).st_mode, st_size=0),
                    ),
                    patch.object(voice_clustering.os, "fdopen", side_effect=spy_fdopen),
                ):
                    with self.assertRaisesRegex(ValueError, "exceeds"):
                        load_cluster_overrides(valid, "Narrator")
                self.assertEqual([33], read_sizes)

    def test_cluster_voices_rejects_malformed_overrides_labels_and_thresholds(self):
        matrix = np.eye(2)
        for bad_overrides in ([], ["x"], "bad", 123):
            before = copy.deepcopy(bad_overrides)
            with self.subTest(overrides=bad_overrides):
                with self.assertRaisesRegex(ValueError, "object"):
                    cluster_voices(["a", "b"], matrix, 0.45, bad_overrides)
            self.assertEqual(before, bad_overrides)
        for bad_overrides in ({"merge": None}, {"split": None}, {"merge": "ab"}, {"split": "ab"}, {"merge": 1}):
            before = copy.deepcopy(bad_overrides)
            with self.subTest(overrides=bad_overrides):
                with self.assertRaisesRegex(ValueError, "merge/split lists"):
                    cluster_voices(["a", "b"], matrix, 0.45, bad_overrides)
            self.assertEqual(before, bad_overrides)
        for bad_threshold in (
            True,
            False,
            np.bool_(True),
            float("nan"),
            float("inf"),
            -float("inf"),
            10**400,
            -(10**400),
            np.longdouble("1e400"),
            "0.5",
        ):
            with self.subTest(threshold=bad_threshold):
                with self.assertRaisesRegex(ValueError, "threshold"):
                    cluster_voices(["a", "b"], matrix, bad_threshold)
        for bad_labels in ("ab", [b"a", b"b"], ["a", 1], [None, "b"], [["a"], "b"]):
            with self.subTest(labels=bad_labels):
                with self.assertRaisesRegex(ValueError, "strings"):
                    cluster_voices(bad_labels, matrix, 0.45)
        self.assertEqual(([], []), cluster_voices([], np.empty((0, 0)), 0.45))
        self.assertEqual(([[0], [1]], []), cluster_voices(["a", "b"], matrix, np.float64(0.45), {}))
        merged, decisions = cluster_voices(["a", "b"], np.array([[1.0, 0.2], [0.2, 1.0]]), np.int64(0))
        self.assertEqual(([[0, 1]], "threshold_merge"), (merged, decisions[0]["type"]))


class ClusterOverridePropertyTests(unittest.TestCase):
    def test_property_tests_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            with self.subTest(name=name):
                self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item)

    @given(
        narrator=_NARRATOR_TEXT,
        merge=st.lists(_MERGE_GROUP, max_size=4),
        split=st.lists(_SPLIT_PAIR, max_size=4),
        with_bom=st.booleans(),
    )
    @example(narrator="Narrator", merge=[["one", "two"]], split=[["two", "three"]], with_bom=True)
    def test_valid_override_file_roundtrips_with_or_without_utf8_bom(
        self, narrator, merge, split, with_bom
    ):
        payload = {
            "version": 1,
            "narrators": {
                narrator: {"merge": merge, "split": split},
                f"{narrator}_sibling": {"merge": [["other_a", "other_b"]], "split": []},
            },
        }
        raw = json.dumps(payload).encode("utf-8")
        if with_bom:
            raw = b"\xef\xbb\xbf" + raw
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            path.write_bytes(raw)
            loaded = load_cluster_overrides(path, narrator)
            self.assertEqual({"merge": merge, "split": split}, loaded)
            self.assertEqual(raw, path.read_bytes())

    @given(root=_NON_DICT_ROOTS)
    @example(root=[])
    @example(root="x")
    @example(root=123)
    @example(root=None)
    def test_non_dict_json_root_always_raises_value_error(self, root):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            path.write_text(json.dumps(root), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cluster_overrides(path, "Narrator")

    @given(version=_INVALID_VERSIONS)
    @example(version=True)
    @example(version=False)
    @example(version=1.0)
    def test_non_integer_or_wrong_version_always_raises_value_error(self, version):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            path.write_text(json.dumps({"version": version, "narrators": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cluster_overrides(path, "Narrator")

    @given(raw=_INVALID_UTF8_BYTES)
    @example(raw=b"\xff\xfe")
    def test_invalid_utf8_bytes_always_raise_value_error(self, raw):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cluster_overrides.json")
            path.write_bytes(raw)
            with self.assertRaises(ValueError) as ctx:
                load_cluster_overrides(path, "Narrator")
            self.assertIs(ValueError, type(ctx.exception))


if __name__ == "__main__":
    unittest.main()
