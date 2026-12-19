"""tools/hyp_fuzz/report.py: a run that fuzzed or replayed nothing is never reported as clean."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location("hyp_fuzz_report", ROOT / "tools/hyp_fuzz/report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

# What run.sh writes for a fuzz run that went to its budget and ran examples.
COMPLETE_META = {"commit": "0" * 40, "ref": "HEAD", "fuzz_rc": "", "fuzz_tests_ran": "2",
                 "fuzz_stop": "budget reached"}


class IncompleteReasonsTests(unittest.TestCase):
    def test_complete_run_and_replay_have_no_reason(self):
        for rc in ("0", "1"):
            self.assertEqual([], report.incomplete_reasons(COMPLETE_META, {"rc": rc}))

    def test_fuzzer_that_exited_with_an_error_is_incomplete(self):
        # A mistyped module (pytest usage error, 4) and nothing collected (5).
        for fuzz_rc in ("4", "5", "1"):
            meta = dict(COMPLETE_META, fuzz_rc=fuzz_rc)
            reasons = report.incomplete_reasons(meta, {"rc": "0"})
            self.assertEqual(1, len(reasons))
            self.assertIn(f"rc {fuzz_rc}", reasons[0])

    def test_fuzzer_that_finished_early_on_its_own_without_error_is_complete(self):
        # HypoFuzz exits 0 by itself once every test has a failing input.
        meta = dict(COMPLETE_META, fuzz_rc="0")
        self.assertEqual([], report.incomplete_reasons(meta, {"rc": "1"}))

    def test_no_example_run_is_incomplete(self):
        meta = dict(COMPLETE_META, fuzz_tests_ran="0")
        self.assertEqual(["no test ran a single fuzz example"],
                         report.incomplete_reasons(meta, {"rc": "0"}))

    def test_replay_that_did_not_run_is_incomplete(self):
        # 2 collection error, 4 usage error, 5 nothing collected, 124 timeout.
        for rc in ("2", "3", "4", "5", "124"):
            reasons = report.incomplete_reasons(COMPLETE_META, {"rc": rc})
            self.assertEqual(1, len(reasons), rc)
            self.assertIn(f"exited {rc}", reasons[0])

    def test_run_from_before_these_fields_is_judged_on_its_replay(self):
        # Results written by the first version of run.sh have no fuzz_rc or
        # fuzz_tests_ran; replaying them must still work.
        old = {"commit": "0" * 40, "ref": "HEAD"}
        self.assertEqual([], report.incomplete_reasons(old, {"rc": "1"}))
        self.assertEqual(1, len(report.incomplete_reasons(old, {"rc": "5"})))


class ReportFileTests(unittest.TestCase):
    def write_run(self, root, meta, replay_rc, outcomes=()):
        run_dir, replay_dir = root / "run", root / "run" / "replay"
        (replay_dir / "examples").mkdir(parents=True)
        (replay_dir / "appenv").mkdir()
        (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (replay_dir / "replay.json").write_text(
            json.dumps({"start": "s", "end": "e", "rc": replay_rc}), encoding="utf-8")
        if outcomes:
            (replay_dir / "examples" / "outcomes.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in outcomes), encoding="utf-8")
        return run_dir, replay_dir

    def run_main(self, run_dir, replay_dir):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = report.main(["report.py", str(run_dir), str(replay_dir)])
        return rc, out.getvalue(), (replay_dir / "report.md").read_text(encoding="utf-8")

    def test_incomplete_run_exits_3_and_never_says_no_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, replay_dir = self.write_run(Path(tmp), dict(COMPLETE_META, fuzz_rc="4"), "4")
            rc, out, text = self.run_main(run_dir, replay_dir)
        self.assertEqual(report.INCOMPLETE_EXIT, rc)
        self.assertIn("RUN INCOMPLETE", out)
        self.assertIn("**Run incomplete:**", text)
        self.assertNotIn("No failures", text)

    def test_complete_run_without_failures_says_so_and_exits_0(self):
        skipped = {"nodeid": "tests/test_x.py::T::test_p", "when": "setup",
                   "outcome": "skipped", "message": ""}
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, replay_dir = self.write_run(Path(tmp), COMPLETE_META, "0", [skipped])
            rc, _, text = self.run_main(run_dir, replay_dir)
        self.assertEqual(0, rc)
        self.assertIn("No failures replayed", text)
        self.assertNotIn("Run incomplete", text)

    def test_incomplete_run_still_lists_the_failures_it_found(self):
        failed = {"nodeid": "tests/test_x.py::T::test_p", "when": "call",
                  "outcome": "failed", "message": "AssertionError"}
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, replay_dir = self.write_run(Path(tmp), dict(COMPLETE_META, fuzz_rc="1"), "1", [failed])
            rc, _, text = self.run_main(run_dir, replay_dir)
        self.assertEqual(report.INCOMPLETE_EXIT, rc)
        self.assertIn("**Run incomplete:**", text)
        self.assertIn("tests/test_x.py::T::test_p", text)


if __name__ == "__main__":
    unittest.main()
