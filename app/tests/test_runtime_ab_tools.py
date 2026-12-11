import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tests.test_support import (get_bash_path, requires_linux_queue_tools,
                                run_bash_fixture, write_bash_fixture)


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNNER = os.path.join(ROOT, "ab_test_runtime", "run_runtime_ab.sh")
ANALYZER = os.path.join(ROOT, "ab_test_runtime", "analyze_runtime_ab.py")

spec = importlib.util.spec_from_file_location("runtime_ab_analyzer", ANALYZER)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


class RuntimeAbAnalyzerTests(unittest.TestCase):
    def test_failed_runs_do_not_lower_completed_wall_mean(self):
        base = {"tok_per_sec": 5, "rescued": 0, "near_miss": 0, "recombined": 0}
        group = [{**base, "status": "complete", "wall_s": 100},
                 {**base, "status": "failed", "wall_s": 1}]
        self.assertEqual(100, analyzer.aggregate_group(group)["wall_s"])
    def test_malformed_passes_and_zero_metrics_do_not_crash_or_disappear(self):
        with tempfile.TemporaryDirectory() as rep:
            manifest = {"status": "complete", "passes": ["bad"],
                        "counts": {"near_miss_accepted": 0}}
            with open(os.path.join(rep, "book.threepass_manifest.json"), "w") as fh:
                json.dump(manifest, fh)
            row = analyzer.load_run(rep)
        self.assertIsNone(row["wall_s"])
        self.assertEqual(0, row["near_miss"])
        self.assertEqual("0.0", analyzer._display(0.0))

    def test_multiple_manifests_are_flagged_instead_of_chosen_arbitrarily(self):
        with tempfile.TemporaryDirectory() as rep:
            for name in ("a", "b"):
                with open(os.path.join(rep, name + ".threepass_manifest.json"), "w") as fh:
                    json.dump({"status": "complete", "passes": {}}, fh)
            row = analyzer.load_run(rep)
        self.assertEqual("ambiguous_manifest", row["status"])

    def test_legacy_resume_excludes_incomplete_wall_metric(self):
        with tempfile.TemporaryDirectory() as rep:
            manifest = {"status": "complete", "legacy_resume": True,
                        "passes": {"segment": {"elapsed_s": 1.0}}, "counts": {}}
            with open(os.path.join(rep, "book.threepass_manifest.json"), "w") as fh:
                json.dump(manifest, fh)
            row = analyzer.load_run(rep)
        self.assertIsNone(row["wall_s"])

    def test_productive_rate_reads_the_completed_word_count(self):
        # #2741: the recovery route and the worker both write
        # source_words_completed; this reader is its consumer outside the tests.
        with tempfile.TemporaryDirectory() as rep:
            manifest = {"status": "complete", "passes": {"segment": {"elapsed_s": 10.0}},
                        "counts": {}, "progress": {"source_words": 120, "source_words_completed": 90}}
            with open(os.path.join(rep, "book.threepass_manifest.json"), "w") as fh:
                json.dump(manifest, fh)
            row = analyzer.load_run(rep)
        self.assertEqual((120, 90, 9.0), (row["source_words"], row["source_words_completed"],
                                          row["productive_words_per_s"]))


class RuntimeAbRunnerTests(unittest.TestCase):
    def _write_executable(self, path, body):
        return write_bash_fixture(path, body)

    def _run(self, body, env):
        """Source the real runner through the shared shell transport."""
        env = env.copy()
        env.pop("ALEXANDRIA_DATA_DIR", None)
        return run_bash_fixture(["-c", f"source {shlex.quote(get_bash_path(RUNNER))}; {body}"],
                                env=env, text=True, capture_output=True)

    def test_runtime_selection_fails_when_selected_alias_does_not_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = os.path.join(tmp, "app")
            out = os.path.join(tmp, "out")
            os.mkdir(app)
            os.mkdir(out)
            fake_lms = os.path.join(tmp, "lms")
            self._write_executable(fake_lms, "#!/bin/sh\n"
                                   "if [ \"$1 $2\" = \"runtime ls\" ]; then echo '✓ wrong-runtime'; fi\n")
            env = {**os.environ, "APP": get_bash_path(app), "OUT": get_bash_path(out),
                   "LMS": get_bash_path(fake_lms), "PY": get_bash_path(sys.executable)}
            result = self._run("select_runtime wanted-runtime", env)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("does not match", result.stderr)

    def test_set_model_writes_valid_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = os.path.join(tmp, "app")
            out = os.path.join(tmp, "out")
            os.mkdir(app)
            os.mkdir(out)
            with open(os.path.join(app, "config.json"), "w") as fh:
                json.dump({"llm_mode": "local", "llm": {
                    "model_name": "old", "base_url": "http://127.0.0.1:1234/v1"}}, fh)
            env = {**os.environ, "APP": get_bash_path(app), "OUT": get_bash_path(out),
                   "LMS": "/bin/true", "PY": get_bash_path(sys.executable),
                   "PYTHONPATH": os.path.join(ROOT, "app")}
            result = self._run("set_model new-model", env)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            with open(os.path.join(app, "config.json")) as fh:
                config = json.load(fh)
        self.assertEqual("new-model", config["llm"]["model_name"])

    def test_set_model_keeps_caller_data_dir_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            app, out, caller = (Path(tmp) / name for name in ("app", "out", "caller"))
            for directory in (app, out, caller):
                directory.mkdir()
            original = b'{"llm_mode":"local","llm":{"model_name":"old","base_url":"http://localhost/v1"}}\n'
            (app / "config.json").write_bytes(original)
            caller_config = caller / "config.json"
            caller_config.write_bytes(original)
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(caller)}):
                env = {**os.environ, "APP": get_bash_path(app), "OUT": get_bash_path(out),
                       "LMS": "/bin/true", "PY": get_bash_path(sys.executable),
                       "PYTHONPATH": os.path.join(ROOT, "app")}
                result = self._run("set_model new-model", env)
            self.assertEqual(original, caller_config.read_bytes())
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            config = json.loads((app / "config.json").read_bytes())
            self.assertEqual("new-model", config["llm"]["model_name"])

    def test_set_model_rejects_remote_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = os.path.join(tmp, "app"); out = os.path.join(tmp, "out")
            os.mkdir(app); os.mkdir(out)
            with open(os.path.join(app, "config.json"), "w") as fh:
                json.dump({"llm_mode": "remote", "llm": {
                    "model_name": "old", "base_url": "https://remote/v1"}}, fh)
            env = {**os.environ, "APP": get_bash_path(app), "OUT": get_bash_path(out),
                   "LMS": "/bin/true", "PY": get_bash_path(sys.executable),
                   "PYTHONPATH": os.path.join(ROOT, "app")}
            result = self._run("set_model new", env)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("llm_mode=local", result.stderr)

    def test_failed_arm_is_counted_for_nonzero_final_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = os.path.join(tmp, "app"); out = os.path.join(tmp, "out")
            os.mkdir(app); os.mkdir(out); os.mkdir(os.path.join(app, "uploads"))
            with open(os.path.join(app, "config.json"), "w") as fh:
                json.dump({"llm_mode": "local", "llm": {
                    "model_name": "old", "base_url": "http://127.0.0.1:1234/v1"}}, fh)
            wrapper = os.path.join(tmp, "python-wrapper")
            self._write_executable(wrapper, "#!/bin/sh\n"
                                   f"if [ \"$1\" = - ]; then exec {shlex.quote(get_bash_path(sys.executable))} \"$@\"; fi\n"
                                   "exit 7\n")
            env = {**os.environ, "APP": get_bash_path(app), "OUT": get_bash_path(out),
                   "LMS": "/bin/true", "PY": get_bash_path(wrapper),
                   "PYTHONPATH": os.path.join(ROOT, "app"), "REPEATS": "1"}
            result = self._run("run_arm test tag model; test \"$RUN_FAILURES\" -eq 1", env)
        self.assertEqual(0, result.returncode)


if __name__ == "__main__":
    unittest.main()
