"""Safety, durability, and parity tests for tools/audit/collect_results.py (#4131)."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.test_pipeline_repeat_scoring import get_fixture as get_repeat_fixture

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.audit import audit_experiment_artifacts as membership
from tools.audit import collect_results as collector
from experiments import replay_artifact as replay


_ARBITRARY_JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-1000, 1000) | st.text(max_size=12),
    lambda children: st.lists(children, max_size=4)
    | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=15,
)


def _nested_json_text(depth, *, kind="list"):
    """Build valid JSON text with exact container nesting ``depth``."""
    if depth <= 0:
        return "0"
    if kind == "list":
        return ("[" * depth) + "0" + ("]" * depth)
    if kind == "dict":
        return ('{"a":' * depth) + "0" + ("}" * depth)
    opening = []
    closing = []
    for level in range(depth):
        if level % 2 == 0:
            opening.append('{"a":')
            closing.append("}")
        else:
            opening.append("[")
            closing.append("]")
    return "".join(opening) + "0" + "".join(reversed(closing))


def _valid_artifact_payload(experiment="probe", model="fixture-model"):
    return {
        "meta": {
            "experiment": experiment,
            "model": model,
            "lmstudio": {},
            "git": {"dirty": False, "commit": "abc1234567"},
            "validation": "ok",
        },
        "rows": [{"id": "book_a:1", "arm": "base", "correct": True}],
    }


def _valid_repeat_row(artifact="run1.json.threepass_checkpoint.json"):
    return {
        "artifact": artifact,
        "experiment": "pipeline_repeat",
        "evidence_status": "not_audited",
        "book": "seriesb03",
        "model": "qwen/qwen3-14b",
        "env_tag": "local-lmstudio",
        "host": "fixture-host",
        "endpoint": "",
        "backend": "lmstudio",
        "ctx": 16384,
        "parallel": 1,
        "kv": "f16",
        "arm": "run1",
        "n": 6,
        "correct": 3,
        "accuracy_pct": 50.0,
        "validation": "n/a (pipeline output, not an ExperimentRecord)",
        "dirty": "",
        "commit": "",
        "elapsed_s": "",
        "finished": "07-27 22:36",
    }


def _setup_minimal_repo(root):
    audit = root / "ab_test_runtime" / "audit"
    experiments = root / "ab_test_runtime" / "experiments"
    repeats = root / "ab_test_runtime" / "pipeline_repeats"
    audit.mkdir(parents=True)
    experiments.mkdir(parents=True)
    repeats.mkdir(parents=True)
    for name in ("artifact_structural_audit.json", "legacy_attribution_audit.json"):
        (audit / name).write_text('{"artifacts": []}', encoding="utf-8")
    return audit, experiments, repeats


def _run_collector_main(root, audit, experiments, paths, argv=None):
    with patch.object(collector, "REPO", str(root)), \
         patch.object(collector, "E", str(experiments)), \
         patch.object(collector, "AUDIT", str(audit)), \
         patch.object(membership, "indexable_artifacts", return_value=(paths, [])), \
         patch.object(replay, "resolve_producer", None), \
         patch.object(replay, "resolve_producers", None), \
         contextlib.redirect_stdout(io.StringIO()):
        return collector.main([] if argv is None else argv)


class AuditMapAndLoaderSafetyTests(unittest.TestCase):
    def test_get_audit_maps_rejects_non_dict_documents(self):
        for bad in ([], 123, True, False, "x", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    collector.get_audit_maps(bad)

    def test_get_audit_maps_rejects_invalid_artifacts_and_rows(self):
        bad_docs = [
            {"artifacts": None},
            {"artifacts": 123},
            {"artifacts": "bad"},
            {"artifacts": {}},
            {"artifacts": True},
            {"artifacts": [123]},
            {"artifacts": ["bad"]},
            {"artifacts": [None]},
            {"artifacts": [[]]},
            {"artifacts": [{}]},
            {"artifacts": [{"artifact": "", "classification": "ok"}]},
            {"artifacts": [{"artifact": 123, "classification": "ok"}]},
            {"artifacts": [{"artifact": "a.json"}]},
            {"artifacts": [{"artifact": "a.json", "classification": ""}]},
            {"artifacts": [{"artifact": "a.json", "classification": 123}]},
        ]
        for doc in bad_docs:
            with self.subTest(doc=doc):
                with self.assertRaises(ValueError):
                    collector.get_audit_maps(doc)

    def test_get_audit_maps_preserves_valid_rows_and_seed_zero(self):
        self.assertEqual(({}, {}), collector.get_audit_maps({}))
        statuses, seeds = collector.get_audit_maps({
            "artifacts": [
                {"artifact": "zero.json", "classification": "exploratory", "seed": 0},
                {"artifact": "seeded.json", "classification": "supported_structure", "seed": 42},
                {"artifact": "empty_seed.json", "classification": "exploratory", "seed": ""},
                {"artifact": "none_seed.json", "classification": "exploratory", "seed": None},
                {"artifact": "no_seed.json", "classification": "exploratory"},
            ]
        })
        self.assertEqual(
            {
                "zero.json": "exploratory",
                "seeded.json": "supported_structure",
                "empty_seed.json": "exploratory",
                "none_seed.json": "exploratory",
                "no_seed.json": "exploratory",
            },
            statuses,
        )
        self.assertEqual({"zero.json": 0, "seeded.json": 42}, seeds)

    def test_load_audit_rejects_non_dict_deep_and_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit_dir = Path(tmp)
            cases = [
                ("list.json", "[]"),
                ("int.json", "123"),
                ("bool.json", "true"),
                ("str.json", '"x"'),
                ("null.json", "null"),
                ("deep_101_list.json", '{"artifacts": [], "x": ' + _nested_json_text(100, kind="list") + "}"),
                ("deep_101_dict.json", '{"artifacts": [], "x": ' + _nested_json_text(100, kind="dict") + "}"),
                ("deep_1200_list.json", _nested_json_text(1200, kind="list")),
                ("deep_1200_dict.json", _nested_json_text(1200, kind="dict")),
                ("nan.json", '{"artifacts": [], "score": NaN}'),
                ("inf.json", '{"artifacts": [], "score": Infinity}'),
                ("ninf.json", '{"artifacts": [], "score": -Infinity}'),
                ("exp_inf.json", '{"artifacts": [], "score": 1e309}'),
                ("exp_ninf.json", '{"artifacts": [], "score": -1e309}'),
                ("seed_exp_inf.json", '{"artifacts": [{"artifact": "a.json", "classification": "exploratory", "seed": 1e309}]}'),
                ("malformed.json", "{not-json"),
            ]
            with patch.object(collector, "AUDIT", str(audit_dir)):
                for name, raw in cases:
                    with self.subTest(name=name):
                        (audit_dir / name).write_text(raw, encoding="utf-8")
                        with self.assertRaises(SystemExit) as ctx:
                            collector._load_audit(name)
                        self.assertIn("evidence audit is unreadable", str(ctx.exception))

                # Exact depth boundary: top-level dict (1) + 99 nested containers = depth 100.
                ok_depth_100 = '{"artifacts": [], "x": ' + _nested_json_text(99, kind="dict") + "}"
                (audit_dir / "ok_100.json").write_text(ok_depth_100, encoding="utf-8")
                loaded = collector._load_audit("ok_100.json")
                self.assertEqual([], loaded["artifacts"])

                # Underflow to finite 0.0 remains valid.
                (audit_dir / "ok_underflow.json").write_text(
                    '{"artifacts": [], "tiny": 1e-400}', encoding="utf-8"
                )
                underflow = collector._load_audit("ok_underflow.json")
                self.assertEqual(0.0, underflow["tiny"])

    def test_main_rejects_corrupt_audit_snapshots_and_preserves_existing_indexes(self):
        bad_payloads = [
            "[]",
            "123",
            "true",
            '"x"',
            "null",
            '{"artifacts": 123}',
            '{"artifacts": [123]}',
            '{"artifacts": [{"artifact": "a.json"}]}',
            _nested_json_text(1200, kind="list"),
            '{"artifacts": [], "x": ' + _nested_json_text(100, kind="dict") + "}",
            '{"artifacts": [], "bad": NaN}',
        ]
        for target_audit in ("artifact_structural_audit.json", "legacy_attribution_audit.json"):
            for idx, payload in enumerate(bad_payloads):
                with self.subTest(audit=target_audit, idx=idx), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    audit, experiments, _repeats = _setup_minimal_repo(root)
                    csv_path = root / "results_index.csv"
                    md_path = root / "RESULTS_INDEX.md"
                    csv_path.write_bytes(b"sentinel csv\n")
                    md_path.write_bytes(b"sentinel md\n")
                    (audit / target_audit).write_text(payload, encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        _run_collector_main(root, audit, experiments, [])
                    self.assertIn("evidence audit is unreadable", str(ctx.exception))
                    self.assertEqual(b"sentinel csv\n", csv_path.read_bytes())
                    self.assertEqual(b"sentinel md\n", md_path.read_bytes())

        # Also verify main() rejects malformed values returned by a mocked _load_audit.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit, experiments, _repeats = _setup_minimal_repo(root)
            with patch.object(collector, "_load_audit", return_value=[]):
                with self.assertRaises(SystemExit) as ctx:
                    _run_collector_main(root, audit, experiments, [])
                self.assertIn("evidence audit is unreadable", str(ctx.exception))


class RepeatScoresAndArtifactJsonSafetyTests(unittest.TestCase):
    def test_main_skips_malformed_or_non_dict_repeat_scores_json(self):
        malformed_payloads = [
            ("list", "[]"),
            ("int", "123"),
            ("bool_true", "true"),
            ("str", '"x"'),
            ("null", "null"),
            ("syntax", "{broken"),
            ("rows_int", '{"rows": 123}'),
            ("rows_str", '{"rows": "abc"}'),
            ("rows_bool", '{"rows": true}'),
            ("rows_dict", '{"rows": {"a": 1}}'),
            ("rows_null", '{"rows": null}'),
            ("row_primitives", '{"rows": [123, "bad", null, [], true]}'),
            ("row_bad_artifact", '{"rows": [{"artifact": 123}]}'),
            ("row_bad_artifact_exp", json.dumps({"rows": [{**_valid_repeat_row(), "artifact": 123}]})),
            ("row_bad_artifact_note", '{"rows": [{"artifact": 123, "note": "orphan"}]}'),
            ("row_bad_experiment", json.dumps({"rows": [{**_valid_repeat_row(), "experiment": ["bad"]}]})),
            ("row_bad_experiment_int", json.dumps({"rows": [{**_valid_repeat_row(), "experiment": 123}]})),
            ("row_missing_md_cols", '{"rows": [{"artifact": "r.json", "experiment": "pipeline_repeat"}]}'),
            *[
                (
                    f"row_missing_md_{field}",
                    json.dumps({"rows": [{k: v for k, v in _valid_repeat_row().items() if k != field}]}),
                )
                for field in getattr(
                    collector,
                    "_REPEAT_MARKDOWN_FIELDS",
                    ("book", "model", "env_tag", "backend", "ctx", "arm", "n",
                     "accuracy_pct", "evidence_status", "validation", "dirty", "elapsed_s"),
                )
            ],
            ("row_non_str_book", json.dumps({"rows": [{**_valid_repeat_row(), "book": 123}]})),
            ("row_non_str_arm", json.dumps({"rows": [{**_valid_repeat_row(), "arm": 123}]})),
            ("row_note_without_artifact", '{"rows": [{"note": "orphan"}]}'),
            ("deep_101", '{"rows": ' + _nested_json_text(100, kind="list") + "}"),
            ("deep_1200", _nested_json_text(1200, kind="list")),
            ("empty_row", '{"rows": [{}]}'),
            ("artifact_only", '{"rows": [{"artifact": "ghost.json"}]}'),
            ("empty_artifact_note", '{"rows": [{"artifact": "", "note": "orphan"}]}'),
            ("null_artifact_exp", json.dumps({"rows": [{**_valid_repeat_row(), "artifact": None}]})),
            ("empty_artifact_exp", json.dumps({"rows": [{**_valid_repeat_row(), "artifact": ""}]})),
            ("nan_value", '{"rows": [{"artifact": "r.json", "accuracy_pct": NaN}]}'),
            ("inf_value", '{"rows": [{"artifact": "r.json", "accuracy_pct": Infinity}]}'),
            ("exp_inf_value", json.dumps({"rows": [_valid_repeat_row()]}).replace("50.0", "1e309")),
            ("neg_exp_inf_value", json.dumps({"rows": [{**_valid_repeat_row(), "elapsed_s": "__NEG__"}]}).replace('"__NEG__"', "-1e309")),
        ]
        for label, payload in malformed_payloads:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                audit, experiments, repeats = _setup_minimal_repo(root)
                good = experiments / "valid.json"
                good.write_text(json.dumps(_valid_artifact_payload()), encoding="utf-8")
                (repeats / "repeat_scores.json").write_text(payload, encoding="utf-8")
                rc = _run_collector_main(root, audit, experiments, [str(good)])
                self.assertEqual(0, rc)
                with (root / "results_index.csv").open(encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(1, len(rows), label)
                self.assertEqual("valid.json", rows[0]["artifact"])
                self.assertEqual("100.0", rows[0]["accuracy_pct"])

    def test_main_keeps_valid_repeat_scores_rows_alongside_malformed_sibling_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit, experiments, repeats = _setup_minimal_repo(root)
            valid_row = _valid_repeat_row()
            note_row = {"artifact": "skipped_repeat.json", "note": "repeat skipped"}
            mixed = {
                "source": "fixture",
                "rows": [valid_row, note_row, 123, "bad", {"artifact": 99}, {}, {"artifact": "ghost.json"}],
            }
            (repeats / "repeat_scores.json").write_text(json.dumps(mixed), encoding="utf-8")
            rc = _run_collector_main(root, audit, experiments, [])
            self.assertEqual(0, rc)
            with (root / "results_index.csv").open(encoding="utf-8") as handle:
                by_name = {row["artifact"]: row for row in csv.DictReader(handle)}
            self.assertEqual({valid_row["artifact"], "skipped_repeat.json"}, set(by_name))
            self.assertEqual("50.0", by_name[valid_row["artifact"]]["accuracy_pct"])
            self.assertEqual("repeat skipped", by_name["skipped_repeat.json"]["note"])
            md = (root / "RESULTS_INDEX.md").read_text(encoding="utf-8")
            self.assertIn("## pipeline_repeat", md)
            self.assertIn("`skipped_repeat.json`", md)

    def test_main_marks_deep_experiment_artifacts_unreadable_and_preserves_valid_and_inf_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit, experiments, _repeats = _setup_minimal_repo(root)
            valid = experiments / "valid.json"
            valid.write_text(json.dumps(_valid_artifact_payload()), encoding="utf-8")
            # Depth 100 exact boundary: top dict (1) + "extra" holding 99 nested dicts = 100.
            ok_100 = experiments / "ok_100.json"
            ok_100_payload = _valid_artifact_payload()
            nested_99 = 0
            for _ in range(99):
                nested_99 = {"a": nested_99}
            ok_100_payload["extra"] = nested_99
            ok_100.write_text(json.dumps(ok_100_payload), encoding="utf-8")

            inf_finished = experiments / "inf_finished.json"
            inf_payload = _valid_artifact_payload()
            inf_payload["meta"]["finished"] = float("inf")
            inf_finished.write_text(json.dumps(inf_payload), encoding="utf-8")

            overflow_finished = experiments / "overflow_finished.json"
            overflow_payload = _valid_artifact_payload()
            overflow_payload["meta"]["finished"] = "__OVERFLOW__"
            overflow_finished.write_text(
                json.dumps(overflow_payload).replace('"__OVERFLOW__"', "1e309"),
                encoding="utf-8",
            )

            deep_files = {
                "deep_101_list.json": _nested_json_text(101, kind="list"),
                "deep_101_dict.json": _nested_json_text(101, kind="dict"),
                "deep_1200_list.json": _nested_json_text(1200, kind="list"),
                "deep_1200_dict.json": _nested_json_text(1200, kind="dict"),
            }
            paths = [str(valid), str(ok_100), str(inf_finished), str(overflow_finished)]
            for name, raw in deep_files.items():
                p = experiments / name
                p.write_text(raw, encoding="utf-8")
                paths.append(str(p))

            rc = _run_collector_main(root, audit, experiments, paths)
            self.assertEqual(0, rc)
            with (root / "results_index.csv").open(encoding="utf-8") as handle:
                by_name = {row["artifact"]: row for row in csv.DictReader(handle)}

            self.assertEqual("100.0", by_name["valid.json"]["accuracy_pct"])
            self.assertEqual("100.0", by_name["ok_100.json"]["accuracy_pct"])
            self.assertEqual("1", by_name["inf_finished.json"]["correct"])
            self.assertIn("Malformed finished timestamp", by_name["inf_finished.json"]["note"])
            self.assertEqual("1", by_name["overflow_finished.json"]["correct"])
            self.assertIn("Malformed finished timestamp", by_name["overflow_finished.json"]["note"])
            for name in deep_files:
                self.assertTrue(
                    by_name[name]["note"].startswith("UNREADABLE:"),
                    f"{name} got unexpected note: {by_name[name]['note']!r}",
                )
                self.assertEqual("", by_name[name]["accuracy_pct"])

    def test_rescore_repeats_rejects_deep_nonfinite_and_nondict_inputs_and_uses_atomic_allow_nan(self):
        checkpoint, gold = get_repeat_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit, experiments, repeats = _setup_minimal_repo(root)
            fixtures = root / "app" / "fixtures"
            fixtures.mkdir(parents=True)
            gold_path = fixtures / "attribution_gold_seriesb03_provisional.json"
            gold_path.write_text(json.dumps(gold), encoding="utf-8")
            ckpt_path = repeats / "run1.json.threepass_checkpoint.json"
            ckpt_path.write_text(json.dumps(checkpoint), encoding="utf-8")
            score_path = repeats / "repeat_scores.json"

            # 1. Prior repeat_scores.json malformed / deep / non-finite / non-dict.
            bad_priors = [
                ("deep_1200", _nested_json_text(1200, kind="list")),
                ("deep_101", _nested_json_text(101, kind="dict")),
                ("nan", '{"rows": [{"artifact": "run1.json.threepass_checkpoint.json", "n": NaN}]}'),
                ("exp_inf", '{"rows": [{"artifact": "run1.json.threepass_checkpoint.json", "n": 1e309}]}'),
                ("neg_exp_inf", '{"rows": [{"artifact": "run1.json.threepass_checkpoint.json", "n": -1e309}]}'),
                ("list", "[]"),
                ("int", "123"),
                ("bool", "true"),
                ("str", '"x"'),
                ("null", "null"),
            ]
            for label, raw in bad_priors:
                with self.subTest(prior=label):
                    score_path.write_text(raw, encoding="utf-8")
                    before = score_path.read_bytes()
                    with self.assertRaises(SystemExit):
                        _run_collector_main(root, audit, experiments, [], argv=["--rescore-repeats"])
                    self.assertEqual(before, score_path.read_bytes())

            # 2. Deep gold fixture (1200 and 101) preserves saved scores.
            valid_prior = json.dumps({"rows": [{"artifact": ckpt_path.name}]}).encode("utf-8")
            for depth in (101, 1200):
                with self.subTest(gold_depth=depth):
                    score_path.write_bytes(valid_prior)
                    gold_path.write_text(_nested_json_text(depth, kind="dict"), encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        _run_collector_main(root, audit, experiments, [], argv=["--rescore-repeats"])
                    self.assertIn("saved scores preserved", str(ctx.exception))
                    self.assertEqual(valid_prior, score_path.read_bytes())
            gold_path.write_text(json.dumps(gold), encoding="utf-8")

            # 3. Deep checkpoint (1200 and 101) preserves saved scores.
            for depth in (101, 1200):
                with self.subTest(ckpt_depth=depth):
                    score_path.write_bytes(valid_prior)
                    ckpt_path.write_text(_nested_json_text(depth, kind="dict"), encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        _run_collector_main(root, audit, experiments, [], argv=["--rescore-repeats"])
                    self.assertIn("saved scores preserved", str(ctx.exception))
                    self.assertEqual(valid_prior, score_path.read_bytes())
            ckpt_path.write_text(json.dumps(checkpoint), encoding="utf-8")

            # 4. Non-finite computed score refused via allow_nan=False before touching repeat_scores.json.
            score_path.write_bytes(valid_prior)
            with patch.object(
                collector,
                "get_pipeline_repeat_scores",
                return_value={"n": 6, "correct": float("nan")},
            ):
                with self.assertRaises(ValueError):
                    _run_collector_main(root, audit, experiments, [], argv=["--rescore-repeats"])
            self.assertEqual(valid_prior, score_path.read_bytes())

            # 5. Valid rescore writes repeat_scores.json via write_index_atomic.
            score_path.write_bytes(valid_prior)
            atomic_targets = []
            real_write_atomic = collector.write_index_atomic

            def spy_write_atomic(path, text):
                atomic_targets.append(Path(path).name)
                return real_write_atomic(path, text)

            with patch.object(collector, "write_index_atomic", side_effect=spy_write_atomic):
                rc = _run_collector_main(root, audit, experiments, [], argv=["--rescore-repeats"])
            self.assertEqual(0, rc)
            self.assertIn("repeat_scores.json", atomic_targets)
            written = json.loads(score_path.read_text(encoding="utf-8"))
            self.assertEqual(1, len(written["rows"]))
            self.assertEqual((6, 1), (written["rows"][0]["n"], written["rows"][0]["correct"]))


class WriteIndexAtomicDurabilityTests(unittest.TestCase):
    def test_write_index_atomic_orders_write_flush_fsync_replace_and_dir_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "results_index.csv"
            target.write_text("old\n", encoding="utf-8")
            target.chmod(0o640)

            events = []
            real_fdopen = os.fdopen
            real_fsync = os.fsync
            real_replace = os.replace
            real_open = os.open
            real_close = os.close
            opened_dir_fds = set()
            expected_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)

            class TrackingHandle:
                def __init__(self, wrapped):
                    self._wrapped = wrapped
                    self._fd = wrapped.fileno()

                def write(self, text):
                    events.append("write")
                    return self._wrapped.write(text)

                def flush(self):
                    events.append("flush")
                    return self._wrapped.flush()

                def fileno(self):
                    return self._fd

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    events.append("close_file")
                    return self._wrapped.__exit__(exc_type, exc, tb)

            def spy_fdopen(fd, *args, **kwargs):
                self.assertEqual("", kwargs.get("newline"))
                return TrackingHandle(real_fdopen(fd, *args, **kwargs))

            def spy_fsync(fd):
                events.append("dir_fsync" if fd in opened_dir_fds else "file_fsync")
                return real_fsync(fd)

            def spy_replace(src, dst):
                events.append("replace")
                return real_replace(src, dst)

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if Path(path) == Path(tmp):
                    self.assertEqual(expected_flags, flags)
                    opened_dir_fds.add(fd)
                    events.append("dir_open")
                return fd

            def spy_close(fd):
                if fd in opened_dir_fds:
                    events.append("dir_close")
                return real_close(fd)

            with patch.object(collector.os, "fdopen", side_effect=spy_fdopen), \
                 patch.object(collector.os, "fsync", side_effect=spy_fsync), \
                 patch.object(collector.os, "replace", side_effect=spy_replace), \
                 patch.object(collector.os, "unlink", side_effect=AssertionError("unlink must not run after replace")), \
                 patch.object(collector.os, "open", side_effect=spy_open), \
                 patch.object(collector.os, "close", side_effect=spy_close):
                collector.write_index_atomic(str(target), "line1\nline2\n")

            self.assertEqual(
                ["write", "flush", "file_fsync", "close_file", "replace",
                 "dir_open", "dir_fsync", "dir_close"],
                events,
            )
            self.assertEqual(b"line1\nline2\n", target.read_bytes())
            self.assertEqual(0o640, target.stat().st_mode & 0o777)
            self.assertEqual([], list(Path(tmp).glob(".tmp-*")))

    def test_write_index_atomic_handles_dir_fd_zero_and_suppresses_dir_sync_oserrors(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "index.md"
            real_open = os.open
            real_fsync = os.fsync
            real_close = os.close

            # dir_fd == 0 must still be fsynced and closed.
            dir_calls = []

            def fake_open_zero(path, flags, *args, **kwargs):
                if Path(path) == Path(tmp):
                    dir_calls.append(("open", 0))
                    return 0
                return real_open(path, flags, *args, **kwargs)

            def fake_fsync_zero(fd):
                if fd == 0:
                    dir_calls.append(("fsync", fd))
                    return None
                return real_fsync(fd)

            def fake_close_zero(fd):
                if fd == 0:
                    dir_calls.append(("close", fd))
                    return None
                return real_close(fd)

            with patch.object(collector.os, "open", side_effect=fake_open_zero), \
                 patch.object(collector.os, "fsync", side_effect=fake_fsync_zero), \
                 patch.object(collector.os, "close", side_effect=fake_close_zero):
                collector.write_index_atomic(str(target), "zero-fd\n")
            self.assertEqual([("open", 0), ("fsync", 0), ("close", 0)], dir_calls)
            self.assertEqual("zero-fd\n", target.read_text(encoding="utf-8"))

            # os.open OSError suppressed cleanly without calling os.close.
            def open_dir_fails(path, flags, *args, **kwargs):
                if Path(path) == Path(tmp):
                    raise OSError("no dir open")
                return real_open(path, flags, *args, **kwargs)

            with patch.object(collector.os, "open", side_effect=open_dir_fails), \
                 patch.object(collector.os, "close", wraps=real_close) as mock_close:
                collector.write_index_atomic(str(target), "open-err\n")
                mock_close.assert_not_called()
            self.assertEqual("open-err\n", target.read_text(encoding="utf-8"))

            # os.fsync OSError on dir_fd suppressed and os.close still called.
            closed = []

            def open_dir_sentinel(sentinel):
                def _inner(path, flags, *args, **kwargs):
                    if Path(path) == Path(tmp):
                        return sentinel
                    return real_open(path, flags, *args, **kwargs)
                return _inner

            def fsync_dir_fails(fd):
                if fd == 99991:
                    raise OSError("EINVAL on dir fsync")
                return real_fsync(fd)

            def close_dir_record(fd):
                if fd == 99991:
                    closed.append(fd)
                    return None
                return real_close(fd)

            with patch.object(collector.os, "open", side_effect=open_dir_sentinel(99991)), \
                 patch.object(collector.os, "fsync", side_effect=fsync_dir_fails), \
                 patch.object(collector.os, "close", side_effect=close_dir_record):
                collector.write_index_atomic(str(target), "fsync-err\n")
            self.assertEqual([99991], closed)
            self.assertEqual("fsync-err\n", target.read_text(encoding="utf-8"))

            # os.close OSError on dir_fd suppressed cleanly.
            def fsync_dir_ok(fd):
                if fd == 99992:
                    return None
                return real_fsync(fd)

            def close_dir_fails(fd):
                if fd == 99992:
                    raise OSError("close failed")
                return real_close(fd)

            with patch.object(collector.os, "open", side_effect=open_dir_sentinel(99992)), \
                 patch.object(collector.os, "fsync", side_effect=fsync_dir_ok), \
                 patch.object(collector.os, "close", side_effect=close_dir_fails):
                collector.write_index_atomic(str(target), "close-err\n")
            self.assertEqual("close-err\n", target.read_text(encoding="utf-8"))

    def test_write_index_atomic_skips_parent_dir_sync_on_windows_nt(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "win.csv"
            real_open = os.open
            real_fsync = os.fsync
            fsync_count = 0

            def forbid_dir_open(path, flags, *args, **kwargs):
                if os.path.normpath(os.fspath(path)) == os.path.normpath(tmp):
                    raise AssertionError("dir sync must be skipped on nt")
                return real_open(path, flags, *args, **kwargs)

            def count_fsync(fd):
                nonlocal fsync_count
                fsync_count += 1
                return real_fsync(fd)

            with patch.object(collector.os, "name", "nt"), \
                 patch.object(collector.os, "open", side_effect=forbid_dir_open), \
                 patch.object(collector.os, "fsync", side_effect=count_fsync):
                collector.write_index_atomic(str(target), "win-row\n")

            self.assertEqual(1, fsync_count)
            self.assertEqual(b"win-row\n", target.read_bytes())

    def test_write_index_atomic_cleans_up_fd_and_temp_file_on_errors_without_masking(self):
        # 1. os.fdopen failure closes raw fd and removes temp file.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "keep.csv"
            target.write_bytes(b"original\n")
            real_close = os.close
            closed_fds = []

            def spy_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            with patch.object(collector.os, "fdopen", side_effect=OSError("fdopen boom")), \
                 patch.object(collector.os, "close", side_effect=spy_close):
                with self.assertRaisesRegex(OSError, "fdopen boom"):
                    collector.write_index_atomic(str(target), "new\n")
            self.assertEqual(1, len(closed_fds))
            self.assertEqual(b"original\n", target.read_bytes())
            self.assertEqual([], list(Path(tmp).glob(".tmp-*")))

            closed_fds.clear()
            with patch.object(collector.os, "fdopen", side_effect=ValueError("fdopen value boom")), \
                 patch.object(collector.os, "close", side_effect=spy_close):
                with self.assertRaisesRegex(ValueError, "fdopen value boom"):
                    collector.write_index_atomic(str(target), "new\n")
            self.assertEqual(1, len(closed_fds))
            self.assertEqual(b"original\n", target.read_bytes())
            self.assertEqual([], list(Path(tmp).glob(".tmp-*")))

        # 2. File os.fsync failure aborts before replace, cleans temp file, preserves target.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "keep.csv"
            target.write_bytes(b"original\n")
            with patch.object(collector.os, "fsync", side_effect=OSError("disk full")), \
                 patch.object(collector.os, "replace", side_effect=AssertionError("replace must not run")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    collector.write_index_atomic(str(target), "new\n")
            self.assertEqual(b"original\n", target.read_bytes())
            self.assertEqual([], list(Path(tmp).glob(".tmp-*")))

        # 3. os.replace failure cleans temp file and does not mask error when unlink also fails.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "keep.csv"
            target.write_bytes(b"original\n")
            with patch.object(collector.os, "replace", side_effect=PermissionError("replace denied")):
                with self.assertRaisesRegex(PermissionError, "replace denied"):
                    collector.write_index_atomic(str(target), "new\n")
            self.assertEqual(b"original\n", target.read_bytes())
            self.assertEqual([], list(Path(tmp).glob(".tmp-*")))

            leaked = []
            real_unlink = os.unlink

            def failing_unlink(p):
                leaked.append(p)
                raise OSError("unlink denied")

            with patch.object(collector.os, "replace", side_effect=PermissionError("primary replace error")), \
                 patch.object(collector.os, "unlink", side_effect=failing_unlink):
                with self.assertRaisesRegex(PermissionError, "primary replace error"):
                    collector.write_index_atomic(str(target), "new\n")
            for path in leaked:
                if os.path.exists(path):
                    real_unlink(path)
            self.assertEqual(b"original\n", target.read_bytes())

    def test_write_index_atomic_supports_bare_relative_name_pathlib_and_255_byte_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Path object.
            path_obj = root / "via_path.csv"
            collector.write_index_atomic(path_obj, "a,b\n1,2\n")
            self.assertEqual(b"a,b\n1,2\n", path_obj.read_bytes())

            # 2. 255-byte filename (no ENAMETOOLONG from temp filename prefix/suffix).
            long_target = root / ("x" * 250 + ".json")
            self.assertEqual(255, len(long_target.name))
            collector.write_index_atomic(str(long_target), '{"ok": true}\n')
            self.assertEqual(b'{"ok": true}\n', long_target.read_bytes())
            self.assertEqual([], list(root.glob(".tmp-*")))

            # 3. Bare relative filename (dirname == "" -> ".") must sync "." and succeed.
            old_cwd = os.getcwd()
            dir_open_paths = []
            real_open = os.open

            def track_dir_open(path, flags, *args, **kwargs):
                if flags == (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)):
                    dir_open_paths.append(path)
                return real_open(path, flags, *args, **kwargs)

            try:
                os.chdir(tmp)
                with patch.object(collector.os, "open", side_effect=track_dir_open):
                    collector.write_index_atomic("bare_index.csv", "col\nval\n")
            finally:
                os.chdir(old_cwd)
            self.assertEqual(["."], dir_open_paths)
            self.assertEqual(b"col\nval\n", (root / "bare_index.csv").read_bytes())
            self.assertEqual([], list(root.glob(".tmp-*")))


class CollectResultsPropertyTests(unittest.TestCase):
    def test_all_properties_use_shared_hypothesis_profile(self):
        module = sys.modules[__name__]
        found = hypothesis_profile.given_test_settings(module)
        self.assertGreaterEqual(len(found), 4)
        for name, active in found.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(document=_ARBITRARY_JSON)
    @example(document=[])
    @example(document={"artifacts": [{"artifact": "a.json", "classification": "exploratory", "seed": 0}]})
    def test_property_get_audit_maps_only_returns_maps_or_raises_value_error(self, document):
        try:
            statuses, seeds = collector.get_audit_maps(document)
        except ValueError:
            return
        self.assertIsInstance(statuses, dict)
        self.assertIsInstance(seeds, dict)
        self.assertTrue(set(seeds).issubset(set(statuses)))
        for key, value in statuses.items():
            self.assertIsInstance(key, str)
            self.assertTrue(key)
            self.assertIsInstance(value, str)
            self.assertTrue(value)

    @given(document=_ARBITRARY_JSON)
    @example(document=[])
    @example(document={"rows": [{}]})
    @example(document={"rows": [{"artifact": "", "note": "orphan"}]})
    @example(document={"rows": [{"artifact": 123, "note": "orphan"}]})
    def test_property_repeat_score_rows_returns_safe_dict_rows_for_any_json(self, document):
        rows = collector._get_repeat_score_rows(document)
        self.assertIsInstance(rows, list)
        for row in rows:
            self.assertIsInstance(row, dict)
            artifact = row.get("artifact")
            self.assertIsInstance(artifact, str)
            self.assertTrue(artifact)
            experiment = row.get("experiment")
            self.assertTrue(experiment is None or isinstance(experiment, str))
            if experiment:
                for field in collector._REPEAT_MARKDOWN_FIELDS:
                    self.assertIn(field, row)
                self.assertIsInstance(row.get("book"), str)
                self.assertIsInstance(row.get("arm"), str)
            else:
                self.assertTrue(row.get("note"))

    @given(
        depth=st.integers(min_value=0, max_value=25),
        limit=st.integers(min_value=1, max_value=20),
        kind=st.sampled_from(("list", "dict", "mixed")),
    )
    @example(depth=20, limit=20, kind="dict")
    @example(depth=21, limit=20, kind="dict")
    def test_property_json_depth_guard_enforces_exact_boundary(self, depth, limit, kind):
        raw = _nested_json_text(depth, kind=kind)
        if depth <= limit:
            value = collector._load_json_handle(io.StringIO(raw), limit=limit)
            if depth == 0:
                self.assertEqual(0, value)
        else:
            with self.assertRaises(ValueError):
                collector._load_json_handle(io.StringIO(raw), limit=limit)

    @given(
        text=st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            max_size=200,
        )
    )
    @example(text="a\nb\n")
    def test_property_write_index_atomic_preserves_exact_utf8_bytes_without_temp_leaks(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "prop_index.txt"
            collector.write_index_atomic(str(target), text)
            self.assertEqual(text.encode("utf-8"), target.read_bytes())
            self.assertEqual([], list(Path(tmp).glob(".tmp-*")))


if __name__ == "__main__":
    unittest.main()
