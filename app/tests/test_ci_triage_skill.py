"""The aa2-ci-triage skill's log parser finds the failing tests and nothing else.

Fixture lines copy the shape of real `gh run view --job <id> --log-failed`
output from this repo's CI, including the two log lines that look like test
failures and are not (an application ERROR log, and a refusal message).
"""
import importlib.util
import contextlib
import io
import json
from unittest.mock import patch
import subprocess
from pathlib import Path
import unittest

from tests.test_pr_check_completeness import get_api_answer, make_check, make_workflow_run

SCRIPT = Path(__file__).parent.parent.parent / ".claude" / "skills" / "aa2-ci-triage" / "ci_failures.py"
spec = importlib.util.spec_from_file_location("ci_failures", SCRIPT)
ci_failures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_failures)


def as_gh_log(*lines, job="unit (2/3)", step="Shared release verifier"):
    return [f"{job}\t{step}\t2026-10-24T22:06:40.1234567Z {line}" for line in lines]


def parse(*lines):
    return [ci_failures.get_log_text(raw) for raw in as_gh_log(*lines)]


def get_pr_answer(check_runs, workflow_runs, required=("test",), text=False):
    """Run main() for a pull request on these API answers -> (exit code, checks_pending, runs it read), or its text."""
    def answer(command):
        return subprocess.CompletedProcess(command, 0, get_api_answer(command, check_runs, workflow_runs, required), "")

    def get_run(_repo, run_id, _attempt):
        read.append(run_id)
        job = {"job": "unit", "job_id": 8, "failures": {}, "summary": [], "failed_steps": [], "errors": [], "url": "url"}
        return {"headSha": "b" * 40, "attempt": 1, "conclusion": "failure", "status": "completed"}, [job]
    read, output = [], io.StringIO()
    with patch.object(ci_failures, "gh", return_value=json.dumps({"headRefOid": "b" * 40, "headRefName": "topic"})), \
         patch.object(ci_failures.ready, "run", side_effect=answer), \
         patch.object(ci_failures, "get_failures_of_run", side_effect=get_run), contextlib.redirect_stdout(output):
        code = ci_failures.main(["1591", "--repo", "owner/repo", "--no-baseline", *([] if text else ["--json"])])
    if text:
        return output.getvalue()
    return code, json.loads(output.getvalue())["checks_pending"], read


SEP = "=" * 70
DASH = "-" * 70


class PullRequestChecksTests(unittest.TestCase):
    """#3990: only the newest run of each check counts, by the same function as in app/mark_pr_ready.py."""

    def make_run(self, number, result):
        """One run of the workflow with its job, as GitHub sends them. The id of the run is 70 + number."""
        url = f"https://github.com/owner/repo/actions/runs/{70 + number}"
        return ({**make_check("test", result, f"10:0{number}:00", number), "details_url": url + "/job/5"},
                {**make_workflow_run(number, number, result), "html_url": url})

    def test_only_the_newest_run_of_each_check_counts(self):
        for results, expected in ((["cancelled", "cancelled", "success"], (0, False, [])),  # the last commit of #3980
                                  (["failure", "success"], (0, False, [])), (["success", "failure"], (1, False, [72])),
                                  (["failure", "failure"], (1, False, [72])), (["success", "cancelled"], (2, True, [])),
                                  (["cancelled", "queued"], (2, True, [])), (["skipped"], (2, True, []))):
            with self.subTest(results=results):
                runs = [self.make_run(number, result) for number, result in enumerate(results, 1)]
                self.assertEqual(expected, get_pr_answer([check for check, _ in runs], [run for _, run in runs]))

    def test_a_skipped_job_is_no_open_check_and_a_missing_required_check_is(self):
        check, run = self.make_run(1, "success")
        skipped = make_check("rolling / windows-owner", "skipped", "10:01:00", 9)
        self.assertEqual((0, False, []), get_pr_answer([check, skipped], [run]))
        self.assertEqual((2, True, []), get_pr_answer([check, skipped], [run], required=("test", "ruff")))
        self.assertIn("no completed clean result is established.\n   required check 'ruff' never ran\n",
                      get_pr_answer([check, skipped], [run], required=("test", "ruff"), text=True))

    def test_failed_jobs_are_listed_when_github_names_no_required_check(self):
        # The names decide if a result is clean. They must not hide a red job.
        for result, expected in (("failure", (1, True, [71])), ("success", (2, True, []))):
            with self.subTest(result=result):
                check, run = self.make_run(1, result)
                self.assertEqual(expected, get_pr_answer([check], [run], required=()))
        self.assertIn("   GitHub names no required checks for main\n", get_pr_answer([check], [run], required=(), text=True))

    def test_a_workflow_that_failed_before_its_first_job_is_read_too(self):
        _, broken = self.make_run(2, "startup_failure")
        self.assertEqual((1, False, [72]), get_pr_answer([make_check("test", "success", "10:01:00", 9)], [broken]))

    def test_an_unreadable_answer_is_an_error_without_credentials(self):
        token = "ghp_" + "Z" * 36
        with patch.object(ci_failures, "gh", return_value='{"headRefOid": "abc"}'), \
             patch.object(ci_failures.ready, "run", return_value=subprocess.CompletedProcess([], 1, "", f"token {token} denied")):
            with self.assertRaises(RuntimeError) as error:
                ci_failures.get_pr_runs("owner/repo", 1)
        self.assertIn("denied", str(error.exception))
        self.assertNotIn(token, str(error.exception))


class JobFailureParsingTests(unittest.TestCase):
    def test_failing_tests_subtests_and_first_error_line_are_found(self):
        lines = parse(
            "test_ok (tests.test_a.A) ... ok",
            "ERROR:project:chunks.json is corrupted; backing it up and regenerating.",
            "ERROR: naming refused: publication recovery is required: run app/x.py",
            "ValueError: Adapter metadata does not match its weights",
            SEP,
            "FAIL: test_seed (tests.test_b.B) (seed=0, speaker='DESIGN')",
            DASH, "Traceback (most recent call last):",
            "AssertionError: {'completed': [5]} != {'completed': []}",
            SEP,
            "FAIL: test_seed (tests.test_b.B) (seed=-1, speaker='GROUP')",
            DASH, "AssertionError: second subtest detail is not used",
            SEP,
            "ERROR: test_preview (tests.test_c.C.test_preview)",  # Python 3.11 and later
            DASH, "TypeError: preview() got an unexpected keyword argument 'preview_path'",
            DASH, "Ran 3173 tests in 666.563s", "", "FAILED (failures=6, errors=5)",
            "ValueError: a later stray line outside any block")
        failures, summary = ci_failures.get_job_failures(lines)
        self.assertEqual({("test_seed", "tests.test_b.B"), ("test_preview", "tests.test_c.C")}, set(failures))
        seed = failures[("test_seed", "tests.test_b.B")]
        self.assertEqual(("FAIL", ["seed=0, speaker='DESIGN'", "seed=-1, speaker='GROUP'"]),
                         (seed["kind"], seed["subtests"]))
        self.assertEqual("AssertionError: {'completed': [5]} != {'completed': []}", seed["detail"])
        preview = failures[("test_preview", "tests.test_c.C")]
        self.assertEqual(("ERROR", []), (preview["kind"], preview["subtests"]))
        self.assertIn("unexpected keyword argument 'preview_path'", preview["detail"])
        self.assertEqual(["Ran 3173 tests in 666.563s", "FAILED (failures=6, errors=5)"], summary)

    def test_text_after_a_block_never_becomes_a_failure_s_cause(self):
        # The last failure printed no error line; noise after the summary, or
        # between blocks, must not be reported as why it failed.
        lines = parse(SEP, "FAIL: test_quiet (tests.test_e.E)", DASH, "Traceback (most recent call last):",
                      DASH, "Ran 12 tests in 1.0s", "FAILED (failures=1)",
                      "ValueError: printed by a later CI step")
        failures, _summary = ci_failures.get_job_failures(lines)
        self.assertEqual("", failures[("test_quiet", "tests.test_e.E")]["detail"])
        lines = parse(SEP, "FAIL: test_quiet (tests.test_e.E)", DASH, "Traceback (most recent call last):",
                      SEP, "ValueError: between blocks", "FAIL: test_next (tests.test_e.E)", DASH,
                      "AssertionError: next")
        failures, _summary = ci_failures.get_job_failures(lines)
        self.assertEqual(("", "AssertionError: next"), (failures[("test_quiet", "tests.test_e.E")]["detail"],
                                                       failures[("test_next", "tests.test_e.E")]["detail"]))

    def test_a_job_with_no_test_failure_reports_its_error_annotations(self):
        lines = parse("Ran 4545 tests in 361.369s", "OK",
                      "##[error]    raise ValueError('Adapter metadata does not match its weights')",
                      "##[error]Process completed with exit code 1.",
                      "##[error]The base commit passes; this pull request introduced the verifier failure.")
        self.assertEqual(({}, ["Ran 4545 tests in 361.369s", "OK"]), ci_failures.get_job_failures(lines))
        self.assertEqual(["Process completed with exit code 1.",
                          "The base commit passes; this pull request introduced the verifier failure."],
                         ci_failures.get_error_lines(lines))

        # A main workflow can fail before any test runs. Its missing failure
        # keys do not establish a clean baseline or justify a NEW label.
        run = {"databaseId": 7, "headSha": "a" * 40,
               "createdAt": "2026-10-24T00:00:00Z", "conclusion": "failure"}
        key = ("test_x", "tests.test_d.D")
        self.assertIsNone(ci_failures.get_baseline_presence(key, run, set()))
        self.assertTrue(ci_failures.get_baseline_presence(key, run, {key}))
        self.assertFalse(ci_failures.get_baseline_presence(key, dict(run, conclusion="success"), set()))
        self.assertIsNone(ci_failures.get_baseline_presence(key, None, None))
        for conclusion in ("failure", "cancelled", "timed_out"):
            with self.subTest(main_conclusion=conclusion):
                current = dict(run, conclusion=conclusion)
                output = io.StringIO()
                with patch.object(ci_failures, "get_pr_runs", return_value=({"headRefOid": "b" * 40, "headRefName": "topic", "incomplete_checks": []}, [])), \
                     patch.object(ci_failures, "get_main_baseline", return_value=(current, set())), \
                     contextlib.redirect_stdout(output):
                    self.assertEqual(0, ci_failures.main(["1591", "--repo", "owner/repo"]))
                self.assertIn(conclusion + "; 0 parsed failing tests", output.getvalue())
                self.assertNotIn(" passed", output.getvalue())

        # Empty and unfinished check inventories are not a green result.
        for checks, expected in (([], 2),
                ([{"name": "test", "status": "in_progress", "conclusion": None}], 2),
                ([{"name": "test", "status": "completed", "conclusion": "failure", "details_url": "https://example.test/check/1"}], 2),
                ([{"name": "test", "status": "completed", "conclusion": "success"}], 0)):
            with self.subTest(checks=checks):
                self.assertEqual((expected, expected == 2, []), get_pr_answer(checks, []))
        # Repeated failure is not described as a passed rerun/flake signal.
        for latest_conclusion in ("failure", "success"):
            output = io.StringIO()
            meta = {"headSha": "b" * 40, "attempt": 2, "conclusion": latest_conclusion, "status": "completed"}
            job = {"job": "unit (1/3)", "job_id": 8, "failures": {}, "summary": [], "failed_steps": [], "errors": [], "url": "url"}
            with patch.object(ci_failures, "get_failures_of_run", return_value=(meta, [job] if latest_conclusion == "failure" else [])), \
                 patch.object(ci_failures, "get_earlier_failed_attempts", return_value=[(1, ["unit (1/3)"])]), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(1 if latest_conclusion == "failure" else 0,
                                 ci_failures.main(["--run", "7", "--repo", "owner/repo", "--no-baseline"]))
            self.assertEqual(latest_conclusion == "success", "flake signal" in output.getvalue())
            self.assertIn("latest attempt " + ("passed" if latest_conclusion == "success" else "did not pass"), output.getvalue())
        token = "sk-" + "Z" * 24
        failures, _ = ci_failures.get_job_failures(parse(SEP, "ERROR: test_x (tests.test_d.D)",
                DASH, "provider.errors.OperationalError: api_key=" + token))
        self.assertIn("provider.errors.OperationalError", failures[("test_x", "tests.test_d.D")]["detail"])
        self.assertNotIn(token, json.dumps(failures[("test_x", "tests.test_d.D")]))
        self.assertNotIn(token, str(ci_failures.get_error_lines(["##[error]Authorization: Bearer " + token])))

    def test_timestamp_and_job_prefix_are_removed_before_matching(self):
        raw = as_gh_log("FAIL: test_x (tests.test_d.D)")[0]
        self.assertTrue(raw.startswith("unit (2/3)\tShared release verifier\t2026-"))
        self.assertIsNone(ci_failures.TEST_HEADER.match(raw))
        self.assertEqual(("test_x", "tests.test_d.D"),
                         ci_failures.TEST_HEADER.match(parse("FAIL: test_x (tests.test_d.D)")[0]).group(2, 3))


        for url in ("https://github.com/owner/repo.git", "git@github.com:owner/repo.git",
                    "ssh://git@github.com/owner/repo.git", "git://github.com/owner/repo"):
            with self.subTest(valid_origin=url), patch.object(ci_failures.subprocess, "run",
                    return_value=subprocess.CompletedProcess([], 0, url + "\n", "")):
                self.assertEqual("owner/repo", ci_failures.get_repo())
        for url in ("https://notgithub.com/owner/repo.git", "https://github.com.evil.test/owner/repo",
                    "https://canary-credential@gitlab.example/owner/repo.git", "https://github.com/owner/repo/extra"):
            with self.subTest(invalid_origin=url), patch.object(ci_failures.subprocess, "run",
                    return_value=subprocess.CompletedProcess([], 0, url + "\n", "")):
                with self.assertRaisesRegex(RuntimeError, "supported GitHub remote") as error:
                    ci_failures.get_repo()
                self.assertNotIn(url, str(error.exception))
                self.assertNotIn("canary-credential", str(error.exception))


if __name__ == "__main__":
    unittest.main()
