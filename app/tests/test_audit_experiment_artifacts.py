"""JSON safety, depth bounds, and metadata type guards for structural artifact audits."""
import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests import hypothesis_profile
from tests.test_support import get_isolated_git_environment, isolate_git_environment
from tools.audit import audit_experiment_artifacts as audit


_NON_DICT_VALUES = (
    "not-a-dict",
    "",
    [1],
    [],
    123,
    0,
    True,
    False,
    1.5,
    None,
)

_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(alphabet="abc0123456789_-", max_size=70),
)

_JSON_VALUES = st.recursive(
    _JSON_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(alphabet="abcxyz_", max_size=8), children, max_size=4),
    ),
    max_leaves=12,
)

_MAYBE_GIT = st.one_of(
    _JSON_VALUES,
    st.fixed_dictionaries(
        {},
        optional={
            "commit": st.one_of(st.just(""), st.just("abc1234"), _JSON_VALUES),
            "dirty": _JSON_VALUES,
            "harness_sha256": st.one_of(
                st.just("0" * 64),
                st.just("0" * 63),
                st.just("0" * 65),
                st.just([0] * 64),
                _JSON_VALUES,
            ),
        },
    ),
)

_MAYBE_PROVENANCE = st.one_of(
    _JSON_VALUES,
    st.fixed_dictionaries(
        {},
        optional={
            "git": _MAYBE_GIT,
            "args": st.one_of(
                _JSON_VALUES,
                st.fixed_dictionaries({}, optional={"seed": _JSON_SCALARS}),
            ),
            "seed": _JSON_SCALARS,
            "written": _JSON_SCALARS,
        },
    ),
)

_MAYBE_META = st.one_of(
    _JSON_VALUES,
    st.fixed_dictionaries(
        {},
        optional={
            "git": _MAYBE_GIT,
            "seed": _JSON_SCALARS,
            "written": _JSON_SCALARS,
        },
    ),
)

_ARTIFACT_DOC = st.one_of(
    _JSON_SCALARS,
    st.lists(_JSON_VALUES, max_size=4),
    st.fixed_dictionaries(
        {},
        optional={
            "provenance": _MAYBE_PROVENANCE,
            "meta": _MAYBE_META,
            "status": st.one_of(st.just("complete"), st.just("partial"), _JSON_VALUES),
            "rows": st.one_of(
                _JSON_VALUES,
                st.lists(st.dictionaries(st.just("value"), _JSON_SCALARS, max_size=1), max_size=3),
            ),
            "results": _JSON_VALUES,
            "candidates_considered": _JSON_SCALARS,
        },
    ),
)


def _nested_list_text(depth):
    return ("[" * depth) + "0" + ("]" * depth)


def _nested_dict_text(depth):
    return ('{"a":' * depth) + "0" + ("}" * depth)


def _nested_mixed_text(depth):
    opens = []
    closes = []
    for index in range(depth):
        if index % 2 == 0:
            opens.append('{"a":')
            closes.append("}")
        else:
            opens.append("[")
            closes.append("]")
    return "".join(opens) + "0" + "".join(reversed(closes))


class ClassifyArtifactTypeSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write_json(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def _write_raw(self, name, raw_text):
        path = self.root / name
        path.write_text(raw_text, encoding="utf-8")
        return str(path)

    def test_non_dict_provenance_git_does_not_crash(self):
        for bad_git in _NON_DICT_VALUES:
            with self.subTest(git=bad_git):
                path = self._write_json(
                    "prov_git.json",
                    {"provenance": {"git": bad_git, "seed": 7, "args": {"seed": 9}}},
                )
                row = audit.classify_artifact(path)
                self.assertEqual("tts_provenance", row["identity_contract"])
                self.assertEqual(7, row["seed"])
                self.assertIsNone(row["commit"])
                self.assertIsNone(row["dirty"])
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("embedded provenance is incomplete", row["reason"])

    def test_non_dict_provenance_args_does_not_crash_with_or_without_seed(self):
        for bad_args in _NON_DICT_VALUES:
            for has_seed in (False, True):
                with self.subTest(args=bad_args, has_seed=has_seed):
                    provenance = {
                        "git": {"commit": "abc123", "dirty": False, "harness_sha256": "a" * 64},
                        "args": bad_args,
                    }
                    if has_seed:
                        provenance["seed"] = 11
                    path = self._write_json("prov_args.json", {"provenance": provenance})
                    row = audit.classify_artifact(path)
                    self.assertEqual("tts_provenance", row["identity_contract"])
                    self.assertEqual(11 if has_seed else None, row["seed"])
                    self.assertEqual("supported_structure", row["classification"])

    def test_non_dict_meta_git_does_not_crash(self):
        for bad_git in _NON_DICT_VALUES:
            with self.subTest(git=bad_git):
                path = self._write_json("meta_git.json", {"meta": {"git": bad_git, "seed": 5}})
                row = audit.classify_artifact(path)
                self.assertEqual("experiment_meta", row["identity_contract"])
                self.assertEqual(5, row["seed"])
                self.assertIsNone(row["commit"])
                self.assertIsNone(row["dirty"])
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("metadata present without commit identity", row["reason"])

    def test_non_dict_provenance_and_meta_fall_through_safely(self):
        for bad_value in _NON_DICT_VALUES:
            with self.subTest(value=bad_value):
                path = self._write_json("both_bad.json", {"provenance": bad_value, "meta": bad_value})
                row = audit.classify_artifact(path)
                self.assertEqual("none", row["identity_contract"])
                self.assertEqual("exploratory", row["classification"])

                fallback_path = self._write_json(
                    "prov_bad_meta_good.json",
                    {"provenance": bad_value, "meta": {"git": {"commit": "def456"}}},
                )
                fallback_row = audit.classify_artifact(fallback_path)
                self.assertEqual("experiment_meta", fallback_row["identity_contract"])
                self.assertEqual("provisional", fallback_row["classification"])
                self.assertEqual("def456", fallback_row["commit"])

    def test_non_string_harness_sha256_is_rejected_without_type_error(self):
        bad_hashes = (None, 123, True, 1.5, [0] * 64, {str(i): i for i in range(64)}, "a" * 63, "a" * 65)
        for bad_hash in bad_hashes:
            with self.subTest(harness_sha256=bad_hash):
                path = self._write_json(
                    "bad_hash.json",
                    {"provenance": {"git": {"commit": "abc123", "harness_sha256": bad_hash}}},
                )
                row = audit.classify_artifact(path)
                self.assertEqual("tts_provenance", row["identity_contract"])
                self.assertEqual("abc123", row["commit"])
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("embedded provenance is incomplete", row["reason"])

    def test_non_string_commit_is_normalized_to_none_and_classified_exploratory(self):
        for bad_commit in (123, True, [1], {"sha": "abc"}, 1.5):
            with self.subTest(contract="provenance", commit=bad_commit):
                path = self._write_json(
                    "prov_bad_commit.json",
                    {"provenance": {"git": {"commit": bad_commit, "harness_sha256": "0" * 64}}},
                )
                row = audit.classify_artifact(path)
                self.assertIsNone(row["commit"])
                self.assertEqual("exploratory", row["classification"])
            with self.subTest(contract="meta", commit=bad_commit):
                path = self._write_json("meta_bad_commit.json", {"meta": {"git": {"commit": bad_commit}}})
                row = audit.classify_artifact(path)
                self.assertIsNone(row["commit"])
                self.assertEqual("exploratory", row["classification"])

        for contract, payload in (
            ("provenance", {"provenance": {"git": {"commit": "", "harness_sha256": "0" * 64}}}),
            ("meta", {"meta": {"git": {"commit": ""}}}),
        ):
            with self.subTest(contract=contract, commit=""):
                path = self._write_json(f"{contract}_empty_commit.json", payload)
                row = audit.classify_artifact(path)
                self.assertEqual("", row["commit"])
                self.assertEqual("exploratory", row["classification"])

    def test_top_level_non_dict_json_types_are_classified_exploratory(self):
        list_row = audit.classify_artifact(self._write_json("top_list.json", [1, 2, 3]))
        self.assertEqual("exploratory", list_row["classification"])
        self.assertEqual("unknown", list_row["completeness"])
        self.assertEqual("top-level list, no embedded identity", list_row["reason"])

        for label, payload in (("int", 123), ("bool", True), ("str", "hello"), ("null", None), ("float", 3.5)):
            with self.subTest(kind=label):
                row = audit.classify_artifact(self._write_json(f"top_{label}.json", payload))
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("unknown", row["completeness"])
                self.assertEqual("top-level non-object, no embedded identity", row["reason"])

    def test_valid_provenance_seed_precedence_and_meta_controls(self):
        explicit_zero = audit.classify_artifact(
            self._write_json("seed_zero.json", {"provenance": {"seed": 0, "args": {"seed": 9}}})
        )
        self.assertEqual(0, explicit_zero["seed"])

        explicit_none = audit.classify_artifact(
            self._write_json("seed_none.json", {"provenance": {"seed": None, "args": {"seed": 9}}})
        )
        self.assertIsNone(explicit_none["seed"])

        fallback_seed = audit.classify_artifact(
            self._write_json("seed_args.json", {"provenance": {"args": {"seed": 9}}})
        )
        self.assertEqual(9, fallback_seed["seed"])

        valid_supported = audit.classify_artifact(
            self._write_json(
                "supported.json",
                {
                    "status": "complete",
                    "rows": [{"x": 1}],
                    "provenance": {
                        "written": "2026-12-25T00:00:00Z",
                        "args": {"seed": 42},
                        "git": {"commit": "abc1234", "dirty": False, "harness_sha256": "f" * 64},
                    },
                },
            )
        )
        self.assertEqual("supported_structure", valid_supported["classification"])
        self.assertEqual(42, valid_supported["seed"])
        self.assertEqual("2026-12-25T00:00:00Z", valid_supported["written"])
        self.assertEqual("abc1234", valid_supported["commit"])
        self.assertIs(False, valid_supported["dirty"])

        valid_provisional = audit.classify_artifact(
            self._write_json(
                "provisional.json",
                {"meta": {"seed": 3, "written": "2026-12-25T01:00:00Z", "git": {"commit": "def5678", "dirty": True}}},
            )
        )
        self.assertEqual("provisional", valid_provisional["classification"])
        self.assertEqual(3, valid_provisional["seed"])
        self.assertEqual("def5678", valid_provisional["commit"])
        self.assertIs(True, valid_provisional["dirty"])


class JsonDepthAndNonFiniteTests(unittest.TestCase):
    def setUp(self):
        isolate_git_environment(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write_raw(self, name, raw_text):
        path = self.root / name
        path.write_text(raw_text, encoding="utf-8")
        return str(path)

    def test_exact_depth_boundary_and_wide_shallow_structures(self):
        limit = audit.MAX_JSON_DEPTH
        self.assertEqual(100, limit)

        for label, builder in (
            ("list", _nested_list_text),
            ("dict", _nested_dict_text),
            ("mixed", _nested_mixed_text),
        ):
            with self.subTest(kind=label, boundary="at_limit"):
                ok_path = self._write_raw(f"{label}_ok.json", builder(limit))
                ok_row = audit.classify_artifact(ok_path)
                self.assertNotIn("unreadable JSON", ok_row["reason"])
            with self.subTest(kind=label, boundary="over_limit"):
                bad_path = self._write_raw(f"{label}_bad.json", builder(limit + 1))
                bad_row = audit.classify_artifact(bad_path)
                self.assertEqual("exploratory", bad_row["classification"])
                self.assertEqual("unknown", bad_row["completeness"])
                self.assertIsNone(bad_row["identity_contract"])
                self.assertFalse(bad_row["has_rows"])
                self.assertEqual("unreadable JSON: ValueError", bad_row["reason"])

        wide_doc = {"rows": [{"idx": i} for i in range(limit + 50)], "meta": {"git": {"commit": "abc"}}}
        wide_path = self._write_raw("wide.json", json.dumps(wide_doc))
        wide_row = audit.classify_artifact(wide_path)
        self.assertEqual("provisional", wide_row["classification"])
        self.assertEqual(limit + 50, wide_row["row_count"])

        # Deep child must be caught regardless of sibling position (first/middle/last).
        deep_inner = json.loads(_nested_list_text(limit))
        for label, payload in (
            ("dict_first", {"deep": deep_inner, "m": 0, "z": 1}),
            ("dict_middle", {"a": 0, "deep": deep_inner, "z": 1}),
            ("dict_last", {"a": 0, "m": 1, "deep": deep_inner}),
            ("list_first", [deep_inner, 0, 1]),
            ("list_middle", [0, deep_inner, 1]),
            ("list_last", [0, 1, deep_inner]),
        ):
            with self.subTest(position=label):
                pos_path = self._write_raw(f"{label}.json", json.dumps(payload))
                pos_row = audit.classify_artifact(pos_path)
                self.assertEqual("exploratory", pos_row["classification"])
                self.assertEqual("unknown", pos_row["completeness"])
                self.assertEqual("unreadable JSON: ValueError", pos_row["reason"])

        # Escaped quotes, backslashes, and brackets inside strings do not count as nesting.
        esc_doc = {
            'key"[[{\\': '\\"[{]}' * 150 + '"' + "[[" * 200,
            "meta": {"git": {"commit": "abc1234"}},
        }
        esc_path = self._write_raw("escaped_strings.json", json.dumps(esc_doc))
        esc_row = audit.classify_artifact(esc_path)
        self.assertEqual("provisional", esc_row["classification"])
        self.assertNotIn("unreadable JSON", esc_row["reason"])

    def test_bom_invalid_utf8_and_oversized_int_are_rejected_as_unreadable(self):
        cases = (
            ("bom", b'\xef\xbb\xbf{"rows": []}', "JSONDecodeError"),
            ("invalid_utf8_header", b'\xff\xfe{"rows": []}', "UnicodeDecodeError"),
            ("invalid_utf8_body", b'{"a": "\x80"}', "UnicodeDecodeError"),
            ("huge_int_4301", ('{"a": ' + "9" * 4301 + "}").encode("utf-8"), "ValueError"),
        )
        sample_audit = {
            "scope": "structural audit only; classifications do not validate scientific conclusions",
            "summary": {"artifacts_that_generated_nothing": 0},
            "artifacts": [],
        }
        for label, raw_bytes, expected_exc in cases:
            with self.subTest(case=label):
                path = self.root / f"{label}.json"
                path.write_bytes(raw_bytes)
                row = audit.classify_artifact(str(path))
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("unknown", row["completeness"])
                self.assertIsNone(row["identity_contract"])
                self.assertFalse(row["has_rows"])
                self.assertEqual(f"unreadable JSON: {expected_exc}", row["reason"])

                argv = ["audit_experiment_artifacts.py", "--out", str(path), "--check"]
                with patch.object(audit, "build_audit", return_value=sample_audit), \
                        patch.object(audit, "indexable_artifacts", return_value=([], [])), \
                        patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit) as caught:
                        audit.main()
                self.assertIn("structural audit is unreadable", str(caught.exception))

    def test_depth_1200_json_is_unreadable_identically_across_runtimes(self):
        for label, raw_text in (
            ("list_1200", _nested_list_text(1200)),
            ("dict_1200", _nested_dict_text(1200)),
            ("mixed_1200", _nested_mixed_text(1200)),
            ("list_2000", _nested_list_text(2000)),
        ):
            with self.subTest(kind=label):
                path = self._write_raw(f"{label}.json", raw_text)
                row = audit.classify_artifact(path)
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("unknown", row["completeness"])
                self.assertIsNone(row["identity_contract"])
                self.assertIsNone(row["seed"])
                self.assertIsNone(row["status"])
                self.assertFalse(row["has_rows"])
                self.assertEqual("unreadable JSON: ValueError", row["reason"])

    def test_non_finite_floats_and_constants_rejected_while_finite_floats_accepted(self):
        for label, raw_text in (
            ("nan", '{"provenance": {"seed": NaN}}'),
            ("infinity", '{"provenance": {"seed": Infinity}}'),
            ("neg_infinity", '{"provenance": {"seed": -Infinity}}'),
            ("overflow_pos", '{"rows": [1e309]}'),
            ("overflow_neg", '{"rows": [-1e309]}'),
            ("top_nan", "NaN"),
        ):
            with self.subTest(bad=label):
                path = self._write_raw(f"bad_{label}.json", raw_text)
                row = audit.classify_artifact(path)
                self.assertEqual("exploratory", row["classification"])
                self.assertEqual("unknown", row["completeness"])
                self.assertIsNone(row["identity_contract"])
                self.assertFalse(row["has_rows"])
                self.assertEqual("unreadable JSON: ValueError", row["reason"])

        finite_path = self._write_raw(
            "finite.json",
            '{"meta": {"git": {"commit": "abc"}}, "rows": [0.0, -0.0, 1.5, 1e308, -1e308]}',
        )
        finite_row = audit.classify_artifact(finite_path)
        self.assertEqual("provisional", finite_row["classification"])
        self.assertEqual(5, finite_row["row_count"])

    def test_recursion_error_from_json_loader_and_helper_is_caught_in_classify_and_main(self):
        valid_path = self._write_raw("valid.json", '{"rows": []}')
        with patch.object(audit.json, "load", side_effect=RecursionError("simulated py310 depth")):
            row = audit.classify_artifact(valid_path)
        self.assertEqual("unreadable JSON: ValueError", row["reason"])
        self.assertEqual("unknown", row["completeness"])

        with patch.object(audit, "_load_json_file", side_effect=RecursionError("direct recursion")):
            row_direct = audit.classify_artifact(valid_path)
        self.assertEqual("unreadable JSON: RecursionError", row_direct["reason"])
        self.assertEqual("unknown", row_direct["completeness"])

        sample_audit = {
            "scope": "structural audit only; classifications do not validate scientific conclusions",
            "summary": {"artifacts_that_generated_nothing": 0},
            "artifacts": [],
        }
        argv = ["audit_experiment_artifacts.py", "--out", valid_path, "--check"]
        with patch.object(audit, "build_audit", return_value=sample_audit), \
                patch.object(audit, "indexable_artifacts", return_value=([], [])), \
                patch.object(sys, "argv", argv), \
                patch.object(audit.json, "load", side_effect=RecursionError("simulated py310 depth")):
            with self.assertRaises(SystemExit) as caught:
                audit.main()
        self.assertIn("structural audit is unreadable", str(caught.exception))
        self.assertIn(str(audit.MAX_JSON_DEPTH), str(caught.exception))

        with patch.object(audit, "build_audit", return_value=sample_audit), \
                patch.object(audit, "indexable_artifacts", return_value=([], [])), \
                patch.object(sys, "argv", argv), \
                patch.object(audit, "_load_json_file", side_effect=RecursionError("direct recursion")):
            with self.assertRaises(SystemExit) as caught_direct:
                audit.main()
        self.assertIn("structural audit is unreadable", str(caught_direct.exception))

    def test_main_check_handles_deep_non_finite_and_non_dict_output_files(self):
        sample_audit = {
            "scope": "structural audit only; classifications do not validate scientific conclusions",
            "summary": {"artifacts_that_generated_nothing": 0},
            "artifacts": [],
        }
        unreadable_cases = (
            ("depth_1200_list", _nested_list_text(1200)),
            ("depth_1200_dict", _nested_dict_text(1200)),
            ("over_limit", _nested_dict_text(audit.MAX_JSON_DEPTH + 1)),
            ("nan", '{"artifacts": NaN}'),
            ("overflow", '{"artifacts": [1e309]}'),
        )
        for label, raw_text in unreadable_cases:
            with self.subTest(unreadable=label):
                out = self._write_raw(f"out_{label}.json", raw_text)
                argv = ["audit_experiment_artifacts.py", "--out", out, "--check"]
                with patch.object(audit, "build_audit", return_value=sample_audit), \
                        patch.object(audit, "indexable_artifacts", return_value=([], [])), \
                        patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit) as caught:
                        audit.main()
                self.assertIn("structural audit is unreadable", str(caught.exception))

        for label, raw_text in (("list", "[]"), ("int", "123"), ("bool", "true"), ("str", '"x"'), ("null", "null")):
            with self.subTest(stale=label):
                out = self._write_raw(f"stale_{label}.json", raw_text)
                argv = ["audit_experiment_artifacts.py", "--out", out, "--check"]
                with patch.object(audit, "build_audit", return_value=sample_audit), \
                        patch.object(audit, "indexable_artifacts", return_value=([], [])), \
                        patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit) as caught:
                        audit.main()
                self.assertEqual("structural audit is stale; regenerate it", str(caught.exception))

        matching_out = self._write_raw("current.json", json.dumps(sample_audit))
        argv = ["audit_experiment_artifacts.py", "--out", matching_out, "--check"]
        stdout = io.StringIO()
        with patch.object(audit, "build_audit", return_value=sample_audit), \
                patch.object(audit, "indexable_artifacts", return_value=([], [])), \
                patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(stdout):
            audit.main()
        self.assertIn("structural audit is current (0 artifacts)", stdout.getvalue())

    def test_build_audit_combines_valid_malformed_deep_and_non_finite_artifacts(self):
        subprocess.run(
            ["git", "init", "-q", str(self.root)],
            check=True,
            capture_output=True,
            env=get_isolated_git_environment(),
        )
        files = {
            "valid.json": json.dumps(
                {
                    "status": "complete",
                    "rows": [{"id": "1"}],
                    "provenance": {"git": {"commit": "abc", "harness_sha256": "1" * 64}},
                }
            ),
            "bad_git.json": json.dumps({"provenance": {"git": "not-a-dict", "args": [1]}}),
            "bad_meta_git.json": json.dumps({"meta": {"git": 123}}),
            "deep.json": _nested_dict_text(1200),
            "nan.json": '{"provenance": {"seed": NaN}}',
            "scalar.json": "true",
        }
        for name, raw_text in files.items():
            (self.root / name).write_text(raw_text, encoding="utf-8")
        subprocess.run(
            ["git", "add", *sorted(files)],
            cwd=self.root,
            check=True,
            capture_output=True,
            env=get_isolated_git_environment(),
        )
        with patch.object(audit, "REPO", str(self.root)):
            report = audit.build_audit(str(self.root))
        by_name = {row["artifact"]: row for row in report["artifacts"]}
        self.assertEqual("supported_structure", by_name["valid.json"]["classification"])
        self.assertEqual("exploratory", by_name["bad_git.json"]["classification"])
        self.assertEqual("exploratory", by_name["bad_meta_git.json"]["classification"])
        self.assertEqual("unreadable JSON: ValueError", by_name["deep.json"]["reason"])
        self.assertEqual("unreadable JSON: ValueError", by_name["nan.json"]["reason"])
        self.assertEqual("top-level non-object, no embedded identity", by_name["scalar.json"]["reason"])
        self.assertEqual(1, report["summary"]["supported_structure"])
        self.assertEqual(5, report["summary"]["exploratory"])


class AuditExperimentArtifactsPropertyTests(unittest.TestCase):
    @example(doc={"provenance": {"git": "not-a-dict", "args": [1]}})
    @example(doc={"provenance": {"git": {"commit": "abc", "harness_sha256": None}, "args": True}})
    @example(doc={"provenance": {"git": {"commit": 123, "harness_sha256": "0" * 64}}})
    @example(doc={"meta": {"git": "not-a-dict"}})
    @example(doc={"meta": {"git": {"commit": True}}})
    @example(doc="top-level-string")
    @example(doc=None)
    @given(doc=_ARTIFACT_DOC)
    def test_classify_artifact_handles_any_json_shape_without_crashing(self, doc):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prop.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            row = audit.classify_artifact(str(path))

        self.assertEqual("prop.json", row["artifact"])
        self.assertIn(row["classification"], {"supported_structure", "provisional", "exploratory"})
        self.assertIn(row["completeness"], {"complete", "partial", "unknown"})
        if not isinstance(doc, dict):
            self.assertEqual("exploratory", row["classification"])
            self.assertEqual("unknown", row["completeness"])
            expected_reason = (
                "top-level list, no embedded identity"
                if isinstance(doc, list)
                else "top-level non-object, no embedded identity"
            )
            self.assertEqual(expected_reason, row["reason"])
            return

        provenance = doc.get("provenance")
        meta = doc.get("meta")
        if isinstance(provenance, dict):
            self.assertEqual("tts_provenance", row["identity_contract"])
            git = provenance.get("git") if isinstance(provenance.get("git"), dict) else {}
            commit = git.get("commit") if isinstance(git.get("commit"), str) else None
            harness = git.get("harness_sha256")
            self.assertEqual(commit, row["commit"])
            if commit and isinstance(harness, str) and len(harness) == 64:
                self.assertEqual("supported_structure", row["classification"])
            else:
                self.assertEqual("exploratory", row["classification"])
        elif isinstance(meta, dict):
            self.assertEqual("experiment_meta", row["identity_contract"])
            git = meta.get("git") if isinstance(meta.get("git"), dict) else {}
            commit = git.get("commit") if isinstance(git.get("commit"), str) else None
            self.assertEqual(commit, row["commit"])
            self.assertEqual("provisional" if commit else "exploratory", row["classification"])
        else:
            self.assertEqual("none", row["identity_contract"])
            self.assertEqual("exploratory", row["classification"])

    @example(container_kinds=[True] * 100, siblings=0)
    @example(container_kinds=[True] * 101, siblings=0)
    @example(container_kinds=[False] * 101, siblings=3)
    @given(
        container_kinds=st.lists(st.booleans(), min_size=0, max_size=115),
        siblings=st.integers(min_value=0, max_value=5),
    )
    def test_depth_guard_matches_exact_container_depth(self, container_kinds, siblings):
        depth = len(container_kinds)
        opens = []
        closes = []
        for is_dict in container_kinds:
            if is_dict:
                extra = "".join(f'"s{i}":0,' for i in range(siblings))
                opens.append("{" + extra + '"k":')
                closes.append("}")
            else:
                extra = "".join("0," for _ in range(siblings))
                opens.append("[" + extra)
                closes.append("]")
        raw_text = "".join(opens) + "0" + "".join(reversed(closes))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "depth.json"
            path.write_text(raw_text, encoding="utf-8")
            row = audit.classify_artifact(str(path))

        if depth > audit.MAX_JSON_DEPTH:
            self.assertEqual("unreadable JSON: ValueError", row["reason"])
            self.assertEqual("unknown", row["completeness"])
            self.assertIsNone(row["identity_contract"])
        else:
            self.assertNotIn("unreadable JSON", row["reason"])

    @example(value=float("nan"))
    @example(value=float("inf"))
    @example(value=float("-inf"))
    @example(value=1.5)
    @given(value=st.floats())
    def test_float_finiteness_guard_matches_math_isfinite(self, value):
        if math.isnan(value):
            token = "NaN"
        elif math.isinf(value):
            token = "Infinity" if value > 0 else "-Infinity"
        else:
            token = json.dumps(value)
        raw_text = '{"meta": {"seed": ' + token + "}}"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "float.json"
            path.write_text(raw_text, encoding="utf-8")
            row = audit.classify_artifact(str(path))

        if math.isfinite(value):
            self.assertEqual("experiment_meta", row["identity_contract"])
            self.assertEqual(value, row["seed"])
        else:
            self.assertEqual("unreadable JSON: ValueError", row["reason"])
            self.assertIsNone(row["identity_contract"])

    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
