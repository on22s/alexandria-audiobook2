"""Unit tests for tools/mutation_changed_report.py, on synthetic tool output.

The writer is stdlib only, so these need neither fermut nor Cosmic Ray: the
fermut JSON and the Cosmic Ray session are built here. They pin the rules a
scorer relies on: survival over executed mutants only, Cosmic Ray's upper-case
enum names, fermut's dict-item drop keyed on the dropped item's line, and the
WARNING (exit 3) when a tool ran nothing, was skipped or stopped early.

AA2_MUTATION_REPORT_PY may name another copy of the writer (the wrapper's
self-test uses it to test the copy it was run with).
"""

import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path


def _load_writer():
    path = os.environ.get("AA2_MUTATION_REPORT_PY") or str(
        Path(__file__).resolve().parents[2] / "tools" / "mutation_changed_report.py")
    spec = importlib.util.spec_from_file_location("mutation_changed_report_under_test", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the report writer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = _load_writer()

# A module with a three-item dict: line 3 "a", line 4 "b", line 5 "c".
SOURCE = 'def f(x):\n    return {\n        "a": x,\n        "b": x + 2,\n        "c": x,\n    }\n'


def _span_of(source, needle):
    start = source.index(needle)
    return [start, start + len(needle)]


def _fermut_outcome(status, file, line=1, operator="op", original="", replacement="", span=None, **extra):
    item = {"status": status, "mutant": {"file": file, "line": line, "operator": operator,
                                         "original": original, "replacement": replacement,
                                         "range": span or [0, 0]}}
    item.update(extra)
    return item


class FermutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "app" / "pkg").mkdir(parents=True)
        (self.repo / "app" / "pkg" / "calc.py").write_text(SOURCE, encoding="utf-8")
        self.file = str(self.repo / "app" / "pkg" / "calc.py")

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, outcomes):
        path = self.repo / "fermut.json"
        path.write_text(json.dumps({"summary": {"n": [1, 2]}, "outcomes": outcomes}), encoding="utf-8")
        return report.read_fermut(path, self.repo, ["pkg/calc.py"])

    def test_survival_is_over_executed_mutants_only(self):
        f = self.read([
            _fermut_outcome("killed", self.file),
            _fermut_outcome("survived", self.file, line=4, span=_span_of(SOURCE, "+")),
            _fermut_outcome("timed_out", self.file),
            _fermut_outcome("errored", self.file),
            _fermut_outcome("equivalent", self.file),
            _fermut_outcome("skipped", self.file, filter="diff-only"),
            _fermut_outcome("skipped", self.file, filter="diff-only"),
            _fermut_outcome("skipped", str(self.repo / "app" / "other.py"), filter="diff-only"),
        ])
        self.assertEqual((f["executed"], f["killed"], f["survived"], f["timed_out"], f["errored"]), (4, 1, 1, 1, 1))
        self.assertEqual(f["equivalent"], 1)
        self.assertEqual(f["skipped_on_named_modules"], {"diff-only": 2})
        self.assertEqual(report._rate(f["survived"], f["executed"]), "25.0%")
        self.assertEqual(report._rate(0, 0), "n/a")

    def test_dropped_item_after_a_comma_merges_on_its_own_line(self):
        # fermut's span for dropping "b" starts at the comma ending line 3 (the
        # #3352 source_sha256 case, printed 325-326 and merged on 326).
        drop = ',\n        "b": x + 2'
        f = self.read([_fermut_outcome("survived", self.file, line=3, operator="dict-item-drop",
                                       original=drop, span=_span_of(SOURCE, drop))])
        s = f["survivors"][0]
        self.assertEqual(report._span(s), "3-4")
        self.assertEqual(report._first_code_line(s), 4)
        self.assertEqual(s["diff"].splitlines(), ['  -         "a": x,', '  -         "b": x + 2,',
                                                  '  +         "a": x,'])

    def test_first_item_drop_is_labelled_with_its_own_line(self):
        # Dropping the first item spans the newline and indent before "b"; the
        # label must still name line 3 alone.
        drop = '"a": x,\n        '
        f = self.read([_fermut_outcome("survived", self.file, line=3, operator="dict-item-drop",
                                       original=drop, span=_span_of(SOURCE, drop))])
        s = f["survivors"][0]
        self.assertEqual(report._span(s), "3")
        self.assertEqual(report._first_code_line(s), 3)

    def test_unknown_status_is_reported_and_warned(self):
        f = self.read([_fermut_outcome("killed", self.file), _fermut_outcome("crashed", self.file)])
        self.assertEqual(f["other"], {"crashed": 1})
        self.assertEqual(f["executed"], 1)
        found = report.warnings(f, None, {}, [])
        self.assertTrue(any("other statuses" in w for w in found), found)


def _make_cosmic_ray_db(path, rows):
    """rows: (line, worker, test, output); worker None means no result yet (pending)."""
    db = sqlite3.connect(path)
    db.execute("create table mutation_specs (job_id text, module_path text, operator_name text, "
               "occurrence integer, start_pos_row integer)")
    db.execute("create table work_results (job_id text, worker_outcome text, test_outcome text, "
               "output text, diff text)")
    for i, (line, worker, test, output) in enumerate(rows):
        job = f"job{i}"
        db.execute("insert into mutation_specs values (?, ?, ?, ?, ?)",
                   (job, "pkg/calc.py", "core/NumberReplacer", i, line))
        if worker is not None:
            db.execute("insert into work_results values (?, ?, ?, ?, ?)",
                       (job, worker, test, output, "--- a\n+++ b\n@@ -4 +4 @@\n-x\n+y\n context"))
    db.commit()
    db.close()


class CosmicRayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "s.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_skipped_and_pending_rows_are_not_executed(self):
        _make_cosmic_ray_db(self.db, [
            (6, "SKIPPED", None, None), (6, "SKIPPED", None, None), (6, "SKIPPED", None, None),
            (2, "NORMAL", "KILLED", ""), (4, "NORMAL", "SURVIVED", ""), (2, "NORMAL", "KILLED", "timeout"),
            (2, "NORMAL", "INCOMPETENT", ""), (2, "ABNORMAL", None, "boom"), (4, None, None, None),
        ])
        c = report.read_cosmic_ray(self.db)
        self.assertEqual(c["skipped"], 3)
        self.assertEqual(c["executed"], 5)
        self.assertEqual(c["pending"], 1)
        self.assertEqual(c["planned"], 6)
        self.assertEqual((c["killed"], c["killed_by_timeout"], c["survived"], c["incompetent"]), (2, 1, 1, 1))
        self.assertEqual(c["worker_abnormal"], 1)
        self.assertEqual([(s["file"], s["line"]) for s in c["survivors"]], [("app/pkg/calc.py", 4)])
        self.assertEqual(report._rate(c["survived"], c["executed"]), "20.0%")
        found = report.warnings(None, c, {}, [])
        self.assertTrue(any("1 abnormal workers, 1 pending (executed 5 of 6 planned)" in w for w in found), found)

    def test_upper_case_enum_names_are_normal_results(self):
        # The session stores enum NAMES; NORMAL must not count as an abnormal worker.
        _make_cosmic_ray_db(self.db, [(6, "SKIPPED", None, None), (2, "NORMAL", "KILLED", ""),
                                      (4, "NORMAL", "SURVIVED", "")])
        c = report.read_cosmic_ray(self.db)
        self.assertEqual((c["executed"], c["killed"], c["survived"]), (2, 1, 1))
        self.assertFalse([k for k in c if k.startswith("worker_")], c)
        self.assertEqual(report.warnings(None, c, {}, []), [])


    def test_session_left_mid_write_is_still_read(self):
        # A Cosmic Ray exec stopped at the cap can die inside a transaction.
        _make_cosmic_ray_db(self.db, [(2, "NORMAL", "KILLED", ""), (4, None, None, None)])
        writer = subprocess.Popen([sys.executable, "-c", (
            "import sqlite3, sys, time\n"
            "c = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
            "c.execute('pragma cache_size=1')\n"
            "c.execute('begin')\n"
            "for i in range(20000):\n"
            "    c.execute('insert into work_results values (?, ?, ?, ?, randomblob(200))', (f'x{i}', 'NORMAL', 'KILLED', ''))\n"
            "print('ready', flush=True)\n"
            "time.sleep(60)\n"), str(self.db)], stdout=subprocess.PIPE, text=True)
        stdout = writer.stdout
        assert stdout is not None
        try:
            self.assertEqual(stdout.readline().strip(), "ready")
        finally:
            writer.kill()
            writer.wait()
            stdout.close()
        self.assertTrue(Path(str(self.db) + "-journal").exists(), "the killed writer left no hot journal")
        c = report.read_cosmic_ray(self.db)
        self.assertEqual((c["executed"], c["killed"], c["pending"], c["planned"]), (1, 1, 1, 2))


class ReportTests(unittest.TestCase):
    """main() end to end: the merged list, the WARNING lines and the exit code."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.repo = self.dir / "repo"
        (self.repo / "app" / "pkg").mkdir(parents=True)
        (self.repo / "app" / "pkg" / "calc.py").write_text(SOURCE, encoding="utf-8")
        self.file = str(self.repo / "app" / "pkg" / "calc.py")
        self.db = self.dir / "s.sqlite"
        self.fermut_json = self.dir / "fermut.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, outcomes, cr_rows, *extra):
        self.fermut_json.write_text(json.dumps({"outcomes": outcomes}), encoding="utf-8")
        if cr_rows is not None:
            _make_cosmic_ray_db(self.db, cr_rows)
        err = io.StringIO()
        with redirect_stderr(err):
            rc = report.main([
                "--repo", str(self.repo), "--fermut-json", str(self.fermut_json), "--cosmic-ray-db", str(self.db),
                "--base-ref", "b", "--merge-base", "m", "--head", "h", "--tests", "tests.t",
                "--fermut-version", "0.9.3", "--cosmic-ray-version", "8.9.0", "--times", "t",
                "--out", str(self.dir / "report.txt"), "--json-out", str(self.dir / "survivors.json"),
                *extra, "pkg/calc.py"])
        return rc, (self.dir / "report.txt").read_text(encoding="utf-8"), err.getvalue()

    def test_clean_run_merges_by_line_and_exits_0(self):
        drop = ',\n        "b": x + 2'
        rc, text, _ = self.run_main(
            [_fermut_outcome("survived", self.file, line=3, operator="dict-item-drop", original=drop,
                             span=_span_of(SOURCE, drop)),
             _fermut_outcome("killed", self.file)],
            [(6, "SKIPPED", None, None), (4, "NORMAL", "SURVIVED", ""), (2, "NORMAL", "KILLED", "")])
        self.assertEqual(rc, 0)
        self.assertNotIn("WARNING", text)
        self.assertIn("SURVIVED app/pkg/calc.py:3-4 [dict-item-drop]", text)
        self.assertIn("executed 2 of 2 planned  killed 1", text)
        self.assertIn("lines with survivors: 1 (both tools 1, fermut only 0, cosmic-ray only 0)", text)
        self.assertIn("app/pkg/calc.py:4 | dict-item-drop", text)

    def test_nothing_executed_is_a_warning_and_exit_3(self):
        rc, text, err = self.run_main([_fermut_outcome("skipped", self.file, filter="coverage")],
                                      [(6, "SKIPPED", None, None)])
        self.assertEqual(rc, 3)
        self.assertIn("WARNING: fermut executed no mutants", text)
        self.assertIn("WARNING: Cosmic Ray executed no mutants", text)
        self.assertIn("mutation_changed: WARNING: Cosmic Ray executed no mutants", err)

    def test_skipped_tool_and_wrapper_notes_are_warnings(self):
        rc, text, _ = self.run_main([_fermut_outcome("survived", self.file, line=4, span=_span_of(SOURCE, "+"))],
                                    None, "--cosmic-ray-status", "skipped: AA2_MUTATION_TOOLS=fermut",
                                    "--warn", "app/pkg/other.py has no added or changed lines")
        self.assertEqual(rc, 3)
        self.assertIn("WARNING: Cosmic Ray skipped: AA2_MUTATION_TOOLS=fermut", text)
        self.assertIn("WARNING: app/pkg/other.py has no added or changed lines", text)
        self.assertIn("not counted: skipped: AA2_MUTATION_TOOLS=fermut", text)
        self.assertIn("lines with survivors: 1 (both tools 0, fermut only 1, cosmic-ray only 0)", text)

    def test_capped_run_reports_executed_of_planned(self):
        rc, text, _ = self.run_main(
            [_fermut_outcome("killed", self.file)],
            [(2, "NORMAL", "KILLED", ""), (4, None, None, None), (4, None, None, None)],
            "--cosmic-ray-status", "incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of 60s")
        self.assertEqual(rc, 3)
        self.assertIn("WARNING: Cosmic Ray incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of 60s", text)
        self.assertIn("executed 1 of 3 planned", text)

    def test_failed_tool_keeps_the_other_tools_results(self):
        rc, text, _ = self.run_main([_fermut_outcome("survived", self.file, line=4, span=_span_of(SOURCE, "+"))],
                                    None, "--cosmic-ray-status", "failed: cosmic-ray exec exit 3")
        self.assertEqual(rc, 3)
        self.assertIn("WARNING: Cosmic Ray failed: cosmic-ray exec exit 3", text)
        self.assertIn("executed 1  killed 0  survived 1", text)


if __name__ == "__main__":
    unittest.main()
