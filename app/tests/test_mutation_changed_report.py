"""Unit tests for tools/mutation_changed_report.py, on synthetic tool output.

The writer is stdlib only, so these need neither fermut nor Cosmic Ray: the
fermut JSON and the Cosmic Ray session are built here. They pin the rules a
scorer relies on: survival over executed mutants only, Cosmic Ray's upper-case
enum names, fermut's dict-item drop keyed on the dropped item's line, and the
WARNING (exit 3) when a tool ran nothing, was skipped or stopped early, and
the list of first-pass kills that the one-at-a-time recheck did not repeat.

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
import tracemalloc
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from hypothesis import example, given, strategies as st

from tests.hypothesis_profile import ACTIVE_SETTINGS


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

    def test_large_skipped_set_preserves_counts_and_diffs_in_bounded_memory(self):
        # One non-BMP character widens a whole-file Python string to four bytes per character.
        path = self.repo / "fermut.json"
        drop = ',\n        "b": x + 2'
        survivor = _fermut_outcome("survived", self.file, 3, "dict-item-drop", drop,
                                   span=_span_of(SOURCE, drop))
        killed = _fermut_outcome("killed", self.file)
        expected = self.read([survivor, killed])
        skipped = _fermut_outcome("skipped", self.file, original="x" * 4096, reason="coverage")
        other = _fermut_outcome("skipped", str(self.repo / "calc.py"), filter="diff-only")
        pair = json.dumps(skipped) + "," + json.dumps(other) + ","
        expected["skipped_on_named_modules"] = {"coverage": 3000}
        with path.open("w", encoding="utf-8") as stream:
            stream.write('{"outcomes":[' + json.dumps(survivor) + ",")
            for _ in range(3000):
                stream.write(pair)
            stream.write(json.dumps(killed) + '],"note":"\U0001f600"}')
        tracemalloc.start()
        try:
            actual = report.read_fermut(path, self.repo, ["pkg/calc.py"])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(actual, expected)
        self.assertLess(peak, 4 * 1024 * 1024)

    @ACTIVE_SETTINGS
    @given(st.text(max_size=80), st.sampled_from([None, 2]), st.booleans())
    @example('",\n  "outcomes": [ { "a": "x\\y" } ]\n', 2, False)
    def test_only_top_level_outcomes_count_across_string_boundaries(self, text, indent, ascii_only):
        path = self.repo / "fermut.json"
        original = text + '",\\\n]}[\U0001f600' * 12000
        survivor = _fermut_outcome("survived", self.file, 4, original=original, replacement=text,
                                   span=_span_of(SOURCE, "+"), extra=[{"nested": [text, {}, None]}])
        data = {"meta": {"outcomes": [{"status": "errored"}]}, "label": "outcomes",
                "outcomes": [survivor], "tail": [{"outcomes": []}]}
        path.write_text(json.dumps(data, ensure_ascii=ascii_only, indent=indent), encoding="utf-8")
        result = report.read_fermut(path, self.repo, ["pkg/calc.py"])
        self.assertEqual((result["executed"], result["errored"], result["survived"]), (1, 0, 1))
        self.assertEqual(result["survivors"][0]["original"], original)
        self.assertEqual(result["survivors"][0]["replacement"], text)

    def test_malformed_json_never_returns_partial_counts(self):
        path = self.repo / "fermut.json"
        prefix = '{"outcomes":[{"status":"killed"}'
        for raw in ("", '{"outcomes":{}}', prefix, prefix + "]", prefix + ",]}",
                    prefix + '{"status":"killed"}]}', prefix + ',{"status":"unfinished',
                    prefix + ',{"extra":[1,]}]}', prefix + '],"tail":}', prefix + "]} junk",
                    prefix + '],"outcomes":[]}'):
            with self.subTest(raw=raw):
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(json.JSONDecodeError):
                    report.read_fermut(path, self.repo, ["pkg/calc.py"])

    def test_splits_inside_keys_escapes_numbers_and_separators(self):
        raw = r'{"count":1.2e-12,"out\u0063omes":[{"status":"killed","info":[true,null,"\u2603"]},{}]}'
        expected = json.loads(raw)["outcomes"]
        for split in range(1, len(raw)):
            with self.subTest(split=split):
                stream = mock.Mock(read=mock.Mock(side_effect=[raw[:split], raw[split:], "", ""]))
                self.assertEqual(list(report.iter_json_array_items(stream, "outcomes")), expected)
        for raw in ('{"outcomes":[]}', '{"meta":{"outcomes":[{}]}}', "{}"):
            self.assertEqual(list(report.iter_json_array_items(raw, "outcomes")), [])


def _make_cosmic_ray_db(path, rows, module="pkg/calc.py"):
    """rows: (line, worker, test, output); worker None means no result yet (pending)."""
    db = sqlite3.connect(path)
    db.execute("create table mutation_specs (job_id text, module_path text, operator_name text, "
               "occurrence integer, start_pos_row integer)")
    db.execute("create table work_results (job_id text, worker_outcome text, test_outcome text, "
               "output text, diff text)")
    for i, (line, worker, test, output) in enumerate(rows):
        job = f"job{i}"
        db.execute("insert into mutation_specs values (?, ?, ?, ?, ?)",
                   (job, module, "core/NumberReplacer", i, line))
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


    def test_large_outputs_are_read_one_at_a_time(self):
        # #4557: a session and its saved first kills hold the whole test output of every kill.
        output = FAIL_310 + "x" * 200_000
        rows = [(i + 1, "NORMAL", "SURVIVED" if i == 7 else "KILLED", output) for i in range(100)]
        _make_cosmic_ray_db(self.db, rows)
        first = Path(self.tmp.name) / "first_kills.json"
        first.write_text(json.dumps({"scope": "parallel", "kills": {f"job{i}": output for i in range(100)}}, indent=1),
                         encoding="utf-8")
        tracemalloc.start()
        try:
            c = report.read_cosmic_ray(self.db, first)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual((c["executed"], c["killed"], c["survived"], c["planned"]), (100, 99, 1, 100))
        self.assertEqual((c["recheck"]["scope"], c["recheck"]["rechecked"], c["recheck"]["confirmed"]),
                         ("parallel", 100, 99))
        self.assertEqual([(s["job"], s["line"], s["first_run"][:18]) for s in c["recheck"]["flipped"]],
                         [("job7", 8, "FAIL: test_checked")])
        self.assertLess(peak, 4 * 1024 * 1024)  # the two inputs hold 40 MB

    def test_damaged_saved_kills_are_not_a_shorter_recheck(self):
        _make_cosmic_ray_db(self.db, [(2, "NORMAL", "KILLED", "")])
        first = Path(self.tmp.name) / "first_kills.json"
        whole = json.dumps({"scope": "parallel", "kills": {"job0": "a", "job1": "b"}})
        for damaged in ("", whole[:-1], whole[:-6], whole.replace('", "', '" "'), whole + "x"):
            with self.subTest(damaged=damaged):
                first.write_text(damaged, encoding="utf-8")
                with self.assertRaises(json.JSONDecodeError):
                    report.read_cosmic_ray(self.db, first)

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


FAIL_310 = """..F
======================================================================
FAIL: test_checked (tests.test_calc.CalcTests)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/s/app/tests/test_calc.py", line 9, in test_checked
    self.assertEqual(calc.checked(5), 6)
AssertionError: 5 != 6

======================================================================
ERROR: test_table (tests.test_calc.CalcTests)
----------------------------------------------------------------------
Traceback (most recent call last):
KeyError: 'a'

----------------------------------------------------------------------
Ran 3 tests in 0.001s

FAILED (failures=1, errors=1)
"""

CHAINED_312 = """E
======================================================================
ERROR: test_load (tests.test_x.LoadTests.test_load)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/s/app/x.py", line 3, in load
    return int(v)
           ^^^^^^
ValueError: invalid literal for int() with base 10: 'x'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/s/app/tests/test_x.py", line 5, in test_load
    x.load("x")
RuntimeError: cannot load 'x'

----------------------------------------------------------------------
Ran 1 test in 0.001s
"""


class FirstFailureTests(unittest.TestCase):
    """The failing test a kill names: what the scorer reads for each flipped mutant."""

    def test_first_failing_test_and_its_error_line(self):
        self.assertEqual(report.first_failure(FAIL_310),
                         "FAIL: test_checked (tests.test_calc.CalcTests): AssertionError: 5 != 6")

    def test_chained_traceback_gives_the_last_exception(self):
        self.assertEqual(report.first_failure(CHAINED_312),
                         "ERROR: test_load (tests.test_x.LoadTests.test_load): RuntimeError: cannot load 'x'")

    def test_timeout_and_output_without_a_unittest_failure(self):
        self.assertEqual(report.first_failure("timeout\n"), "timeout")
        self.assertEqual(report.first_failure("Segmentation fault\n\n"),
                         "no unittest failure in the output; last line: Segmentation fault")
        self.assertEqual(report.first_failure(""), "no output")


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

    def run_main(self, outcomes, cr_rows, *extra, damage=lambda data: data):
        self.fermut_json.write_bytes(damage(json.dumps({"outcomes": outcomes}).encode("utf-8")))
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

    # A final write cut short (at three places), damaged bytes, and a changed separator.
    DAMAGE = {
        "empty": lambda data: b"", "half": lambda data: data[:len(data) // 2], "unclosed": lambda data: data[:-1],
        "bytes": lambda data: data.replace(b"killed", b"\xff\xfe"), "separator": lambda data: data.replace(b":", b";", 1),
    }

    def test_unreadable_fermut_report_keeps_the_cosmic_ray_results(self):
        outcomes = [_fermut_outcome("survived", self.file, line=4, span=_span_of(SOURCE, "+")),
                    _fermut_outcome("killed", self.file)]
        for name, damage in self.DAMAGE.items():
            with self.subTest(damage=name):
                self.db.unlink(missing_ok=True)
                try:
                    rc, text, err = self.run_main(
                        outcomes, [(4, "NORMAL", "SURVIVED", ""), (2, "NORMAL", "KILLED", "")], damage=damage)
                except ValueError as error:
                    self.fail(f"the Cosmic Ray results were lost: {error}")
                self.assertEqual(rc, 3)
                self.assertRegex(text, r"(?m)^WARNING: fermut report unreadable \(.+\)$")
                self.assertIn("mutation_changed: WARNING: fermut report unreadable (", err)
                self.assertIn("executed 2 of 2 planned  killed 1", text)
                self.assertIn("lines with survivors: 1 (both tools 0, fermut only 0, cosmic-ray only 1)", text)
                # Outcomes read before the damage are not counted.
                data = json.loads((self.dir / "survivors.json").read_text(encoding="utf-8"))
                self.assertIsNone(data["fermut"])

    def test_unreadable_fermut_report_with_no_other_results_still_fails(self):
        for name, cr_rows, session, status in (("both damaged", None, b"not a database" * 100, "ran"),
                                               ("no session", None, None, "ran"),
                                               ("skipped", None, None, "skipped: AA2_MUTATION_TOOLS=fermut")):
            with self.subTest(cosmic_ray=name):
                self.db.unlink(missing_ok=True)
                if session is not None:
                    self.db.write_bytes(session)
                with self.assertRaises(json.JSONDecodeError):
                    self.run_main([_fermut_outcome("killed", self.file)], cr_rows,
                                  "--cosmic-ray-status", status, damage=self.DAMAGE["half"])
                self.assertFalse((self.dir / "report.txt").exists())
                self.assertFalse((self.dir / "survivors.json").exists())

    def write_first_kills(self, scope, kills):
        path = self.dir / "first_kills.json"
        path.write_text(json.dumps({"scope": scope, "kills": kills}), encoding="utf-8")
        return path

    def test_flipped_kills_are_listed_with_the_first_failure(self):
        # job0 killed again (confirmed), job1 passed on the recheck (a flip),
        # job2 killed only once and never rechecked: no first-kills entry.
        first = self.write_first_kills("parallel", {"job0": FAIL_310, "job1": FAIL_310})
        rc, text, err = self.run_main(
            [_fermut_outcome("killed", self.file)],
            [(2, "NORMAL", "KILLED", ""), (4, "NORMAL", "SURVIVED", ""), (5, "NORMAL", "SURVIVED", "")],
            "--cosmic-ray-first-kills", str(first))
        self.assertEqual(rc, 0, text)  # the counts after the recheck are complete
        self.assertIn("kill recheck (every kill of the parallel pass), one mutant at a time after the first pass: "
                      "rechecked 2, confirmed 1, flipped to survived 1 (counted as survivors), not rerun 0", text)
        flip = ("app/pkg/calc.py:4 [core/NumberReplacer #1] first run: "
                "FAIL: test_checked (tests.test_calc.CalcTests): AssertionError: 5 != 6")
        self.assertIn(f"FLIPPED {flip}", text)
        self.assertNotIn("FLIPPED app/pkg/calc.py:5", text)
        self.assertIn(f"mutation_changed: flipped on the kill recheck: {flip}", err)
        self.assertIn("executed 3 of 3 planned  killed 1", text)
        data = json.loads((self.dir / "survivors.json").read_text(encoding="utf-8"))
        self.assertEqual([f["job"] for f in data["cosmic_ray"]["recheck"]["flipped"]], ["job1"])

    def test_kills_the_recheck_never_reran_are_a_warning(self):
        first = self.write_first_kills("timeouts", {"job0": "timeout", "job1": "timeout"})
        rc, text, _ = self.run_main(
            [_fermut_outcome("killed", self.file)],
            [(2, "NORMAL", "KILLED", "timeout"), (4, None, None, None)],
            "--cosmic-ray-first-kills", str(first),
            "--cosmic-ray-status", "incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of 60s during the kill recheck")
        self.assertEqual(rc, 3)
        self.assertIn("kill recheck (every timeout kill of the serial pass)", text)
        self.assertIn("rechecked 2, confirmed 1, flipped to survived 0 (counted as survivors), not rerun 1", text)
        self.assertIn("WARNING: Cosmic Ray: 1 first-pass kills were not rerun by the recheck; "
                      "they are counted as pending, not as killed", text)
        self.assertIn("killed 1 (of which by timeout 1)", text)

    def test_unexpected_recheck_outcomes_are_a_warning(self):
        # The recheck of job0 was incompetent and job1's worker was abnormal:
        # neither confirms the kill, so the counts are incomplete.
        first = self.write_first_kills("parallel", {"job0": FAIL_310, "job1": FAIL_310})
        rc, text, err = self.run_main(
            [_fermut_outcome("killed", self.file)],
            [(2, "NORMAL", "INCOMPETENT", ""), (4, "ABNORMAL", None, "")],
            "--cosmic-ray-first-kills", str(first))
        self.assertEqual(rc, 3)
        self.assertIn("rechecked 2, confirmed 0, flipped to survived 0 (counted as survivors), not rerun 0", text)
        self.assertIn("WARNING: Cosmic Ray: kill recheck gave unexpected outcomes {'incompetent': 1, 'abnormal': 1}",
                      text)
        self.assertIn("mutation_changed: WARNING: Cosmic Ray: kill recheck gave unexpected outcomes", err)

    def test_saved_kill_with_no_row_is_not_confirmed(self):
        # job7 was saved as a first-pass kill, but the session has no row for
        # it any more: it is "missing", not a confirmed kill.
        first = self.write_first_kills("parallel", {"job0": FAIL_310, "job7": FAIL_310})
        rc, text, _ = self.run_main(
            [_fermut_outcome("killed", self.file)],
            [(2, "NORMAL", "KILLED", "")],
            "--cosmic-ray-first-kills", str(first))
        self.assertEqual(rc, 3)
        self.assertIn("rechecked 2, confirmed 1, flipped to survived 0 (counted as survivors), not rerun 0", text)
        self.assertIn("WARNING: Cosmic Ray: kill recheck gave unexpected outcomes {'missing': 1}", text)

    def test_no_recheck_file_means_no_recheck_section(self):
        rc, text, _ = self.run_main([_fermut_outcome("killed", self.file)], [(2, "NORMAL", "KILLED", "")],
                                    "--cosmic-ray-first-kills", str(self.dir / "absent.json"))
        self.assertEqual(rc, 0)
        self.assertNotIn("kill recheck", text)


class RepoRelativePathTests(unittest.TestCase):
    """Cover _repo_rel, read_fermut, read_cosmic_ray, and header lines for tools/ and app/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.repo = self.dir / "repo"
        (self.repo / "app" / "pkg").mkdir(parents=True)
        (self.repo / "tools" / "audit").mkdir(parents=True)
        (self.repo / "app" / "pkg" / "calc.py").write_text(SOURCE, encoding="utf-8")
        (self.repo / "tools" / "helper.py").write_text(SOURCE, encoding="utf-8")
        (self.repo / "tools" / "audit" / "check.py").write_text(SOURCE, encoding="utf-8")
        self.db = self.dir / "s.sqlite"
        self.fermut_json = self.dir / "fermut.json"

    def tearDown(self):
        self.tmp.cleanup()

    @ACTIVE_SETTINGS
    @given(st.from_regex(r"mod_[a-z0-9_]{1,30}\.py", fullmatch=True))
    @example("nanahoshi_epub_text_decode.py")
    @example("alexandria_alignment.py")
    def test_root_survivors_merge_without_counting_same_named_app_skips(self, name):
        root_file = self.repo / name
        root_file.write_text(SOURCE, encoding="utf-8")
        self.fermut_json.write_text(json.dumps({"outcomes": [
            _fermut_outcome("skipped", str(root_file), filter="coverage"),
            _fermut_outcome("skipped", str(self.repo / "app" / name), filter="diff-only"),
            _fermut_outcome("survived", str(root_file), line=4, span=_span_of(SOURCE, "+")),
        ]}), encoding="utf-8")
        self.db.unlink(missing_ok=True)
        _make_cosmic_ray_db(self.db, [(4, "NORMAL", "SURVIVED", "")], module=name)
        rc = report.main([
            "--repo", str(self.repo), "--fermut-json", str(self.fermut_json), "--cosmic-ray-db", str(self.db),
            "--base-ref", "b", "--merge-base", "m", "--head", "h", "--tests", "tests.t",
            "--fermut-version", "0.9.3", "--cosmic-ray-version", "8.9.0", "--times", "t",
            "--out", str(self.dir / "report.txt"), "--json-out", str(self.dir / "survivors.json"),
            "--repo-relative", name, "app/pkg/calc.py", "tools/vale/check.py"])
        text = (self.dir / "report.txt").read_text(encoding="utf-8")
        self.assertEqual(rc, 0, text)
        self.assertIn(f"modules:    {name} app/pkg/calc.py tools/vale/check.py", text.splitlines())
        self.assertIn(f"{name}:4 | op ''->'' | core/NumberReplacer", text)
        data = json.loads((self.dir / "survivors.json").read_text(encoding="utf-8"))
        self.assertEqual(data["fermut"]["skipped_on_named_modules"], {"coverage": 1})

    def test_repo_rel_normalizes_app_tools_dot_slash_and_bare_paths(self):
        cases = [
            ("tools/helper.py", "tools/helper.py"),
            ("./tools/helper.py", "tools/helper.py"),
            ("tools/audit/check.py", "tools/audit/check.py"),
            ("./tools/audit/check.py", "tools/audit/check.py"),
            ("app/pkg/calc.py", "app/pkg/calc.py"),
            ("./app/pkg/calc.py", "app/pkg/calc.py"),
            ("./pkg/calc.py", "app/pkg/calc.py"),
            ("pkg/calc.py", "app/pkg/calc.py"),
            ("calc.py", "app/calc.py"),
            ("tools_helper.py", "app/tools_helper.py"),
            ("app_helper.py", "app/app_helper.py"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(report._repo_rel(raw), expected)

    def test_read_fermut_and_cosmic_ray_keep_tools_repo_relative(self):
        tool_file = str(self.repo / "tools" / "helper.py")
        nested_file = str(self.repo / "tools" / "audit" / "check.py")
        self.fermut_json.write_text(json.dumps({"outcomes": [
            _fermut_outcome("skipped", tool_file, filter="diff-only"),
            _fermut_outcome("skipped", nested_file, filter="coverage"),
            _fermut_outcome("survived", tool_file, line=4, span=_span_of(SOURCE, "+")),
        ]}), encoding="utf-8")
        fermut = report.read_fermut(self.fermut_json, self.repo, ["./tools/helper.py", "tools/audit/check.py"])
        self.assertEqual(fermut["skipped_on_named_modules"], {"diff-only": 1, "coverage": 1})
        self.assertEqual(fermut["survivors"][0]["file"], "tools/helper.py")

        db = sqlite3.connect(self.db)
        db.execute("create table mutation_specs (job_id text, module_path text, operator_name text, "
                   "occurrence integer, start_pos_row integer)")
        db.execute("create table work_results (job_id text, worker_outcome text, test_outcome text, "
                   "output text, diff text)")
        db.execute("insert into mutation_specs values ('j0', 'tools/helper.py', 'core/Add', 0, 4)")
        db.execute("insert into work_results values ('j0', 'NORMAL', 'SURVIVED', '', 'diff')")
        db.commit()
        db.close()
        cr = report.read_cosmic_ray(self.db)
        self.assertEqual(cr["survivors"][0]["file"], "tools/helper.py")

    def test_main_header_lists_multiple_modules_without_app_tools_leak(self):
        app_file = str(self.repo / "app" / "pkg" / "calc.py")
        tool_file = str(self.repo / "tools" / "helper.py")
        self.fermut_json.write_text(json.dumps({"outcomes": [
            _fermut_outcome("killed", app_file),
            _fermut_outcome("survived", tool_file, line=4, span=_span_of(SOURCE, "+")),
        ]}), encoding="utf-8")
        db = sqlite3.connect(self.db)
        db.execute("create table mutation_specs (job_id text, module_path text, operator_name text, "
                   "occurrence integer, start_pos_row integer)")
        db.execute("create table work_results (job_id text, worker_outcome text, test_outcome text, "
                   "output text, diff text)")
        db.execute("insert into mutation_specs values ('j0', 'tools/helper.py', 'core/Add', 0, 4)")
        db.execute("insert into work_results values ('j0', 'NORMAL', 'SURVIVED', '', 'diff')")
        db.commit()
        db.close()
        err = io.StringIO()
        with redirect_stderr(err):
            rc = report.main([
                "--repo", str(self.repo), "--fermut-json", str(self.fermut_json), "--cosmic-ray-db", str(self.db),
                "--base-ref", "b", "--merge-base", "m", "--head", "h", "--tests", "tests.t",
                "--fermut-version", "0.9.3", "--cosmic-ray-version", "8.9.0", "--times", "t",
                "--out", str(self.dir / "report.txt"), "--json-out", str(self.dir / "survivors.json"),
                "./app/pkg/calc.py", "./tools/helper.py"])
        text = (self.dir / "report.txt").read_text(encoding="utf-8")
        self.assertEqual(rc, 0, text)
        self.assertIn("modules:    app/pkg/calc.py tools/helper.py", text.splitlines())
        self.assertNotIn("app/tools/", text)
        self.assertIn("tools/helper.py:4 | op ''->'' | core/Add", text)

    def test_cli_help_describes_app_and_tools_paths(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            with self.assertRaises(SystemExit) as caught:
                report.main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        self.assertRegex(
            " ".join(out.getvalue().split()),
            r"modules module paths under app/ or tools/ \(bare paths are relative to app/\) options:",
        )


if __name__ == "__main__":
    unittest.main()
