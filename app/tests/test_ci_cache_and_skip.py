"""Run the CI decisions against synthetic Git and GitHub responses, without a token."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests.hypothesis_profile import ACTIVE_SETTINGS
from tests.test_ci_workflow_hygiene import _load_workflow


REPO = "repos/example/project"
PARENT = "b" * 40


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = _load_workflow("tests.yml")
        cls.jobs = cls.workflow["jobs"]

    def test_cancel_only_stale_runs_of_the_same_pr_and_caller(self):
        self.assertEqual("", self.workflow["on"]["pull_request"])
        self.assertEqual("", self.workflow["on"]["merge_group"])
        self.assertEqual({"branches": ["main"]}, self.workflow["on"]["push"])
        self.assertEqual({
            "group": "${{ case(github.event_name == 'pull_request', "
                     "format('tests-{0}-{1}', github.workflow, github.ref), "
                     "format('tests-{0}-{1}-{2}', github.workflow, github.ref, github.run_id)) }}",
            "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
        }, self.workflow["concurrency"])
        for job_name, expected_mode in (
            ("same-tree", "none"),
            ("derived-files", "none"),
            ("test", "none"),
            ("sparse-census", "read"),
        ):
            self.assertEqual(expected_mode, self.jobs[job_name].get("cache-mode"), job_name)
        names = [_load_workflow(name)["name"] for name in ("tests.yml", "oldest-python.yml", "rolling-ubuntu.yml")]
        self.assertEqual(["tests", "oldest Python tests", "rolling Ubuntu qualification"], names)

    def test_bound_only_the_advisory_matrices(self):
        paths = _load_workflow("rolling-ubuntu.yml")["on"]["pull_request"]["paths"]
        self.assertLessEqual({"app/ci_sparse.py", "app/ci_sparse_census.py", "app/local_unit_shards.py"},
                             set(paths))
        inputs = self.workflow["on"]["workflow_call"]["inputs"]
        self.assertEqual({"type": "number", "default": "8"}, inputs["unit_max_parallel"])
        self.assertNotIn("stage_behind_derived", inputs)
        strategy = self.jobs["unit"]["strategy"]
        self.assertEqual("${{ inputs.unit_max_parallel || 8 }}", strategy["max-parallel"])
        self.assertEqual("false", strategy["fail-fast"])
        for name, job, options in (
            ("oldest-python.yml", "oldest-python",
             {"python_version": "3.12",
              "unit_max_parallel": "${{ github.event_name == 'push' && github.ref == 'refs/heads/main' && 4 || 2 }}"}),
            ("rolling-ubuntu.yml", "rolling",
             {"linux_runner": "ubuntu-latest", "linux_only": "true", "unit_max_parallel": "2"}),
        ):
            caller = _load_workflow(name)["jobs"][job]
            self.assertEqual("./.github/workflows/tests.yml", caller["uses"])
            self.assertEqual(options, caller["with"])
            self.assertEqual({"uses", "with"}, set(caller))

    def test_only_a_main_push_can_supply_a_positive_skip(self):
        gate = self.jobs["same-tree"]
        self.assertEqual("ubuntu-24.04", gate["runs-on"])
        self.assertEqual("github.event_name == 'push' && github.ref == 'refs/heads/main'", gate["if"])
        checkout, check = gate["steps"]
        self.assertTrue(checkout["uses"].startswith("actions/checkout@"))
        self.assertEqual("2", checkout["with"]["fetch-depth"])
        self.assertEqual("false", checkout["with"]["persist-credentials"])
        self.assertEqual("check", check["id"])
        self.assertEqual("python -I {0}", check["shell"])
        self.assertEqual({"GH_TOKEN": "${{ github.token }}"}, check["env"])
        self.assertEqual({"skip": "${{ steps.check.outputs.skip }}",
                          "parent": "${{ steps.check.outputs.parent }}"}, gate["outputs"])
        for name in ("unit", "derived-files", "windows-owner", "windows-portability"):
            self.assertEqual(["same-tree"], self.jobs[name]["needs"])
            self.assertTrue(self.jobs[name]["if"].startswith(
                "${{ !cancelled() && needs.same-tree.outputs.skip != 'true' && "))
        self.assertNotIn("needs.same-tree.result", json.dumps(self.jobs))

    def test_aggregate_skips_no_failure_and_reads_reports_only_for_full_runs(self):
        steps = self.jobs["test"]["steps"]
        cancelled, notice, reports = steps[0], steps[1], steps[5:]
        self.assertEqual("cancelled()", cancelled["if"])
        self.assertEqual(".", cancelled["working-directory"])
        self.assertEqual("exit 1", cancelled["run"])
        self.assertEqual("${{ !cancelled() && needs.same-tree.outputs.skip == 'true' }}", notice["if"])
        self.assertEqual(".", notice["working-directory"])
        self.assertIn('test -n "${{ needs.same-tree.outputs.parent }}"', notice["run"])
        for name in ("unit", "derived-files", "windows-portability"):
            self.assertIn('test "${{ needs.' + name + '.result }}" = skipped', notice["run"])
        self.assertIn("::notice::", notice["run"])
        self.assertEqual(["actions/checkout", "actions/setup-python", "actions/download-artifact"],
                         [step["uses"].split("@")[0] for step in reports[:-1]])
        self.assertIn("check_shard_reports.py", reports[-1]["run"])
        for step in reports:
            self.assertEqual("needs.same-tree.outputs.skip != 'true'", step["if"])

    def test_seed_steps_match_each_live_cache_and_install_in_order(self):
        for os_name, live in (("linux", "unit"), ("windows", "windows-portability")):
            seed = self.jobs[f"seed-{os_name}-cache"]
            job = self.jobs[live]
            self.assertEqual(job["runs-on"], seed["runs-on"])
            self.assertEqual(job["defaults"], seed["defaults"])
            self.assertEqual(["same-tree"], seed["needs"])
            self.assertEqual("${{ !cancelled() && needs.same-tree.outputs.skip == 'true' }}", seed["if"])
            if os_name == "linux":
                self.assertEqual("${{ inputs.linux_runner || 'ubuntu-24.04' }}", seed["runs-on"])
                wanted = [step for step in job["steps"] if step.get("id") in {
                    "setup-python", "runner", "apt-cache", "env-key", "env-cache", "dependencies", "numba"
                } or step.get("name") == "Install system libraries (pydub)"
                    or step.get("uses", "").startswith("astral-sh/setup-uv@")]
                self.assertEqual(9, len(wanted))
            else:
                self.assertEqual("windows-latest", seed["runs-on"])
                self.assertEqual(self.jobs["windows-owner"]["runs-on"], seed["runs-on"])
                wanted = job["steps"][1:6]
                self.assertIn("uv pip install", wanted[-1]["run"])
                cpu = job["steps"][6]
                self.assertIn("torch.version.cuda is None", cpu["run"])
                self.assertNotIn("if", cpu)
                archive, ffmpeg = job["steps"][9:11]
                self.assertIn("ffmpeg", archive["with"]["key"])
                self.assertIn("tools/ci/install_ffmpeg_windows.ps1", ffmpeg["run"])
                wanted.extend([cpu, archive, ffmpeg])
            checkout, *install = seed["steps"]
            self.assertEqual(job["steps"][0]["uses"], checkout["uses"])
            paths = checkout["with"]["sparse-checkout"].splitlines()
            expected_paths = (
                ["app", "tools", ".github/workflows"]
                if os_name == "linux"
                else ["app", ".github/workflows", "tools/ci"]
            )
            self.assertEqual(expected_paths, paths)
            self.assertEqual(wanted, install)

    def test_weekly_census_pairs_the_same_full_and_sparse_trees_as_the_eight_shards(self):
        unit = self.jobs["unit"]
        census = self.jobs["sparse-census"]
        self.assertEqual("github.event_name == 'schedule' && github.workflow == 'tests'", census["if"])
        self.assertEqual([{"cron": "37 7 * * 0"}], self.workflow["on"]["schedule"])
        self.assertEqual({"shard": [f"{i}/8" for i in range(1, 9)]}, unit["strategy"]["matrix"])
        self.assertEqual(unit["strategy"]["matrix"], census["strategy"]["matrix"])
        self.assertEqual("false", census["strategy"]["fail-fast"])
        full, sparse = unit["steps"][:2]
        self.assertEqual("matrix.shard == '1/8'", full["if"])
        self.assertEqual("matrix.shard != '1/8'", sparse["if"])
        self.assertEqual({"fetch-depth": "0", "persist-credentials": "false"}, full["with"])
        self.assertEqual({"fetch-depth": "1", "persist-credentials": "false",
                          "sparse-checkout-cone-mode": "false",
                          "sparse-checkout": "/*\n!/ab_test_runtime/\n"}, sparse["with"])
        self.assertEqual(full["with"], census["steps"][0]["with"])
        self.assertEqual(dict(sparse["with"], path=".census-sparse"), census["steps"][1]["with"])
        self.assertEqual('python ci_sparse_census.py ../.census-sparse "${{ matrix.shard }}"',
                         census["steps"][-1]["run"])
        verify, = [step for step in unit["steps"] if step.get("id") == "verify"]
        install = "bash ../tools/vale/install.sh"
        vale, = [step for step in unit["steps"] if step.get("run") == install]
        for step in (vale, verify):
            self.assertEqual("${{ !cancelled() && steps.dependencies.outcome == 'success' "
                             "&& steps.numba.outcome == 'success' }}", step["if"])
        self.assertEqual({"run": install}, census["steps"][-2])
        self.assertEqual(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"),
                         verify["env"])
        self.assertEqual(verify["env"], census["steps"][-1]["env"])

    def test_cache_miss_warms_once_and_hits_require_a_complete_template(self):
        step, = [step for step in self.jobs["unit"]["steps"] if step.get("id") == "numba"]
        self.assertIn(step, self.jobs["sparse-census"]["steps"])
        self.assertEqual({"NUMBA_CPU_NAME": "generic"}, step["env"])
        prepare = r'''
python() {
    test "$1" = ../tools/prepare_librosa_cache.py || exit 5
    echo warm >> "$pythonLocation/calls"
    touch "$NUMBA_CACHE_DIR/pitch.nbi" "$NUMBA_CACHE_DIR/pitch.1.nbc"
    echo "$message"
}
'''
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / "numba-cache"
            output = root / "env"
            env = dict(os.environ, **step["env"], pythonLocation=folder, GITHUB_ENV=str(output))

            def run(hit, message="librosa is ready."):
                script = step["run"].replace("${{ steps.env-cache.outputs.cache-hit }}", hit)
                return subprocess.run(["bash", "-c", prepare + script], env=dict(env, message=message),
                                      capture_output=True, timeout=10).returncode

            self.assertNotEqual(0, run("true"))
            self.assertEqual(0, run("false"))
            try:
                for path in (cache, *cache.iterdir()):
                    self.assertEqual(0, path.stat().st_mode & 0o222, path)
                self.assertEqual(0, run("true"))
                self.assertEqual(["warm"], (root / "calls").read_text(encoding="utf-8").splitlines())
                self.assertEqual([f"AA2_NUMBA_CACHE_TEMPLATE={cache}", "NUMBA_CPU_NAME=generic"] * 2,
                                 output.read_text(encoding="utf-8").splitlines())
            finally:
                cache.chmod(0o700)
            for file in cache.iterdir():
                file.unlink()
                self.assertNotEqual(0, run("true"))
                file.touch()
            for file in cache.iterdir():
                file.unlink()
            cache.rmdir()
            self.assertNotEqual(0, run("false", message="could not prepare"))

    def test_disable_only_the_duplicate_wheel_cache_and_log_topology_once(self):
        for name, enabled in (("unit", "false"), ("colab-python-313", "true"),
                              ("windows-portability", "true"), ("windows-owner", "false")):
            uv, = [step for step in self.jobs[name]["steps"]
                   if step.get("uses", "").startswith("astral-sh/setup-uv@")]
            self.assertEqual(enabled, uv["with"]["enable-cache"])
        steps = self.jobs["unit"]["steps"]
        topology, = [step for step in steps if "lscpu" in step.get("run", "")]
        self.assertEqual("matrix.shard == '1/8'", topology["if"])
        self.assertEqual("lscpu | tee -a runner-identity.txt", topology["run"])
        self.assertLess(steps.index(topology), next(i for i, step in enumerate(steps)
                                                   if step.get("name") == "Upload runner identity"))


def _check(name, run_id, conclusion="success"):
    return {"name": name, "id": run_id, "app": {"slug": "github-actions"}, "head_sha": PARENT,
            "status": "completed", "conclusion": conclusion}


class SameTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = _load_workflow("tests.yml")["jobs"]["same-tree"]["steps"][1]["run"]

    def _run(self, *pages, workflow="tests", parents=2, trees="equal equal", error=None, missing=0):
        def respond(command, **kwargs):
            if command[0] == "gh":
                self.assertEqual(["gh", "api", "--paginate", "--slurp",
                                  f"{REPO}/commits/{PARENT}/check-runs?per_page=100&filter=all"], command)
                if error:
                    raise error
                count = sum(map(len, pages)) + missing
                return json.dumps([{"total_count": count, "check_runs": page} for page in pages])
            if command == ["git", "rev-list", "--parents", "-n", "1", "HEAD"]:
                return " ".join(["head", "first", PARENT, "third"][:1 + parents])
            self.assertEqual(["git", "rev-parse", "HEAD^{tree}", "HEAD^2^{tree}"], command)
            return trees

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "out"
            output.touch()
            env = {"GITHUB_OUTPUT": str(output), "GITHUB_WORKFLOW": workflow, "GITHUB_REPOSITORY": "example/project"}
            with patch.dict(os.environ, env, clear=True), patch.object(subprocess, "check_output", respond), \
                    redirect_stdout(io.StringIO()):
                exec(self.source, {})
            return output.read_text(encoding="utf-8").splitlines()

    def test_only_two_parents_and_identical_trees_qualify(self):
        good = [_check("test", 2), _check("windows-owner", 3)]
        for parents in (0, 1, 3):
            self.assertEqual([], self._run(good, parents=parents))
        self.assertEqual([], self._run(good, trees="merged changed"))
        self.assertEqual([f"parent={PARENT}", "skip=true"], self._run(good))

    def test_callers_need_their_own_successes_across_pages(self):
        direct = [_check("test", 2), _check("windows-owner", 3)]
        oldest = [_check("oldest-python / test", 4), _check("oldest-python / windows-owner", 5)]
        self.assertEqual([], self._run(direct, workflow="oldest Python tests"))
        self.assertEqual([], self._run(oldest))
        self.assertEqual([], self._run(direct + oldest, workflow="other"))
        self.assertEqual([f"parent={PARENT}", "skip=true"],
                         self._run(oldest[:1], oldest[1:], workflow="oldest Python tests"))

    def test_latest_actions_run_wins_even_when_unfinished_or_out_of_order(self):
        for name, other in (("test", "windows-owner"), ("windows-owner", "test")):
            good = [_check(name, 5), _check(other, 2)]
            self.assertEqual([], self._run(good[1:]))
            for changes in ({"status": "in_progress"}, {"conclusion": "failure"},
                            {"conclusion": "cancelled"}, {"conclusion": "skipped"}):
                with self.subTest(name=name, changes=changes):
                    newer = dict(_check(name, 6), **changes)
                    self.assertEqual([], self._run(good, [newer]))
                    self.assertEqual([], self._run([newer], good))
            for changes in ({"app": {"slug": "other"}}, {"head_sha": "other"}):
                self.assertEqual([], self._run(good[1:], [dict(_check(name, 6), **changes)]))
            self.assertIn("skip=true", self._run(good, [_check(name, 4, "failure")]))

    def test_missing_or_unreadable_check_data_runs_the_suite(self):
        for error in (ValueError("bad json"), subprocess.CalledProcessError(1, "gh"), OSError()):
            self.assertEqual([], self._run([], error=error))
        for page in ([], [{}], [_check("test", 1), _check("windows-owner", "2")],
                     [_check("test", 1), _check("windows-owner", 2.5)],
                     [_check("test", 1), _check("windows-owner", 1)],
                     [_check("test", 0), _check("windows-owner", 2)]):
            self.assertEqual([], self._run(page))
        self.assertEqual([], self._run([_check("test", 1), _check("windows-owner", 2)], missing=1))


class CacheCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = _load_workflow("pr-cache-cleanup.yml")
        cls.job, = cls.workflow["jobs"].values()
        cls.step, = cls.job["steps"]

    def test_only_closed_prs_and_the_daily_reaper_can_delete_without_checkout(self):
        self.assertEqual({"pull_request": {"types": ["closed"]}, "merge_group": "",
                          "schedule": [{"cron": "23 5 * * *"}]}, self.workflow["on"])
        self.assertEqual("github.event_name == 'pull_request' || github.event_name == 'schedule'", self.job["if"])
        self.assertEqual({"actions": "write", "pull-requests": "read"}, self.workflow["permissions"])
        self.assertNotIn("permissions", self.job)
        self.assertNotIn("uses", self.step)
        self.assertEqual({"GH_TOKEN": "${{ github.token }}", "PR_NUM": "${{ github.event.number }}"}, self.step["env"])
        self.assertNotIn("${{", self.step["run"])
        self.assertEqual("python -I {0}", self.step["shell"])

    def _clean(self, *refs, number="12", event="pull_request", state="closed", fork=False,
               actor="owner", reported_number=12, first_id=1):
        def respond(command, **kwargs):
            if "--paginate" in command:
                url = f"{REPO}/actions/caches?per_page=100"
                if event == "pull_request":
                    url += f"&ref=refs/pull/{number}/merge"
                self.assertEqual(["gh", "api", "--paginate", "--slurp", url], command)
                return json.dumps([{"actions_caches": [{"id": first_id if i == 1 else i, "ref": ref}]}
                                   for i, ref in enumerate(refs, 1)])
            if command == ["gh", "api", f"{REPO}/pulls/13"]:
                return json.dumps({"number": 13, "state": "open"})
            self.assertEqual(["gh", "api", f"{REPO}/pulls/12"], command)
            return json.dumps({"number": reported_number, "state": state})

        with tempfile.TemporaryDirectory() as temp:
            payload = Path(temp) / "event.json"
            repo = None if fork is None else {"fork": fork}
            payload.write_text(json.dumps({"pull_request": {"head": {"repo": repo}}}), encoding="utf-8")
            env = {"GITHUB_EVENT_NAME": event, "GITHUB_EVENT_PATH": str(payload),
                   "GITHUB_REPOSITORY": "example/project", "PR_NUM": number, "GITHUB_ACTOR": actor}
            with patch.dict(os.environ, env, clear=True), patch.object(subprocess, "check_output", respond), \
                    patch.object(subprocess, "run") as delete, redirect_stdout(io.StringIO()):
                try:
                    exec(self.step["run"], {})
                except SystemExit as exit_status:
                    self.assertTrue(fork is None or fork or actor == "dependabot[bot]")
                    self.assertEqual(0, exit_status.code)
            for args, kwargs in delete.call_args_list:
                self.assertEqual({"check": True}, kwargs)
                self.assertEqual(["gh", "api", "--method", "DELETE"], args[0][:-1])
            return [args[0][-1] for args, _ in delete.call_args_list]

    def test_closed_event_matches_only_the_exact_pr_and_defers_forks(self):
        ref = "refs/pull/12/merge"
        self.assertEqual([f"{REPO}/actions/caches/2"],
                         self._clean("refs/heads/main", ref, "refs/pull/123/merge", ref + "/x"))
        self.assertEqual([], self._clean(ref, fork=True))
        self.assertEqual([], self._clean(ref, fork=None))
        self.assertEqual([], self._clean(ref, actor="dependabot[bot]"))
        self.assertEqual([], self._clean(ref, state="open"))
        self.assertEqual([], self._clean(ref, reported_number=13))
        for bad_id in (0, -1, True, "../123"):
            with self.subTest(cache_id=bad_id), self.assertRaises(ValueError):
                self._clean(ref, first_id=bad_id)
        for value in ("", "0", "01", "-1", "12\n", "１２", "../heads/main", "12/merge"):
            with self.subTest(number=value), self.assertRaises(ValueError):
                self._clean(ref, number=value)

    def test_reaper_checks_current_state_and_ignores_every_other_namespace(self):
        refs = ["refs/heads/main", "refs/heads/refs/pull/12/merge", "refs/tags/x",
                "refs/pull/12/head", "refs/pull/012/merge", "refs/pull/12/merge\n", "refs/pull/0/merge",
                "refs/pull/12/merge", "refs/pull/12/merge", "refs/pull/13/merge"]
        self.assertEqual([f"{REPO}/actions/caches/8", f"{REPO}/actions/caches/9"],
                         self._clean(*refs, number="", event="schedule"))
        for state in ("open", None):
            self.assertEqual([], self._clean(*refs, number="", event="schedule", state=state))

    @ACTIVE_SETTINGS
    @given(st.text(max_size=80))
    @example("main")
    @example("12/merge")
    @example("refs/pull/12/merge")
    def test_branch_caches_are_never_deleted(self, branch):
        for event in ("pull_request", "schedule"):
            self.assertEqual([f"{REPO}/actions/caches/2"],
                             self._clean("refs/heads/" + branch, "refs/pull/12/merge", event=event))
