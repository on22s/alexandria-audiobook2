from tests.test_support import get_isolated_git_environment, isolate_git_environment, run_bash_fixture
import contextlib
import io
import json
import locale
import math
import os
import re
import threading
import time
import unittest
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import ci_env
import ci_timeout_probe
import diagnose_pr_changes
import local_unit_shards
import mark_pr_ready
import verify_release


class CiEnvParityTests(unittest.TestCase):
    """The local verifier is only useful if it predicts CI, which means the set
    of libraries it hides must match the set CI actually lacks. CPU
    adapter dependencies are installed in both environments."""

    def _workflow(self):
        path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "tests.yml"
        return path.read_text(encoding="utf-8")

    def _requirements(self):
        return (Path(__file__).resolve().parent.parent / "requirements.txt").read_text(encoding="utf-8")

    def test_blocked_modules_match_what_ci_omits(self):
        workflow = self._workflow()
        self.assertIn("uv pip install --system -r requirements.txt", workflow)
        self.assertIn("uv pip install --system 'torch==2.14.1+cpu' 'torchaudio==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu", workflow)
        self.assertIn("assert torch.version.cuda is None and torch.version.hip is None", workflow)
        self.assertNotIn("grep -vE", workflow)
        self.assertEqual((), ci_env.BLOCKED_MODULES,
                         "CI installs real CPU adapter-validation dependencies")
        declared = {
            re.split(r"[=<>~\[]", line, maxsplit=1)[0].strip().lower()
            for line in self._requirements().splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertTrue({"peft", "transformers"} <= declared)

    def test_torch_is_absent_from_requirements(self):
        # Production gets its platform-specific Torch from torch.js.
        # The CPU CI pin must remain separate from production requirements.
        declared = {
            re.split(r"[=<>~\[]", line, maxsplit=1)[0].strip().lower()
            for line in self._requirements().splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertNotIn("torch", declared)

    def test_ci_installs_shared_unit_test_requirements_from_app(self):
        import yaml
        workflow = yaml.safe_load(self._workflow())
        unit = workflow["jobs"]["unit"]
        command = "uv pip install --system -r requirements-test.txt"
        installs = [step for step in unit["steps"]
                    if command in map(str.strip, step.get("run", "").splitlines())]
        self.assertEqual(1, len(installs))
        defaults = unit.get("defaults", workflow.get("defaults", {}))
        directory = installs[0].get(
            "working-directory", defaults.get("run", {}).get("working-directory"))
        self.assertEqual("app", directory)

    def test_workflows_do_not_install_unit_test_dependencies_inline(self):
        import yaml
        workflows = Path(__file__).resolve().parents[2] / ".github" / "workflows"
        requirement = re.compile(r"(?<![\w.-])(?:ebooklib|beautifulsoup4|uv)(?![\w.-])", re.I)
        for path in sorted(workflows.iterdir()):
            if path.suffix not in (".yml", ".yaml"):
                continue
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            for job in workflow.get("jobs", {}).values():
                for step in job.get("steps", []):
                    script = re.sub(r"\\\r?\n", " ", step.get("run", ""))
                    for command in script.splitlines():
                        install = re.search(r"\b(?:pip3?|uv(?:\s+pip)?)\s+install\b(.*)", command)
                        if install:
                            with self.subTest(workflow=path.name, command=command):
                                self.assertNotRegex(install.group(1), requirement)

    def test_local_unit_shards_reads_shared_unit_test_requirements(self):
        app = Path(__file__).resolve().parent.parent
        expected = [app / "requirements-test.txt", app / "requirements-test-gradio.txt"]
        self.assertTrue(all(path.is_file() for path in expected))
        with patch.object(Path, "read_text", autospec=True, return_value="") as read_manifest:
            self.assertEqual([], local_unit_shards.get_unit_test_dependency_errors())
        self.assertEqual(expected, [call.args[0].resolve() for call in read_manifest.call_args_list])
        self.assertTrue(all(call.kwargs == {"encoding": "utf-8"} for call in read_manifest.call_args_list))

    def test_ci_workflow_tool_and_runtime_pins_are_current(self):
        root = Path(__file__).resolve().parents[2]
        workflows = {p.name: p.read_text(encoding="utf-8")
                     for p in sorted((root / ".github" / "workflows").glob("*.yml"))}
        self.assertIn("actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2",
                      workflows["tests.yml"])
        for name, text in workflows.items():
            with self.subTest(workflow=name):
                self.assertNotIn("actions/download-artifact@v6", text)
                self.assertNotIn("2.10.0+cpu", text)
                for stale in ("fastapi==0.128.0", "pydantic==2.12.5", "soundfile==0.13.1"):
                    self.assertNotIn(stale, text)
        for name in ("tests.yml", "mutation.yml", "deptry-monthly.yml"):
            with self.subTest(cpu_torch_workflow=name):
                self.assertIn("'torch==2.14.1+cpu' 'torchaudio==2.11.0+cpu'", workflows[name])
        self.assertIn("pip-audit==2.10.1", workflows["pip-audit.yml"])
        req_test = (root / "app" / "requirements-test.txt").read_text(encoding="utf-8")
        self.assertIn('soupsieve==2.10; python_version < "3.11"', req_test)
        self.assertIn('soupsieve==4.1.6; python_version >= "3.11"', req_test)
        self.assertIn("uv==0.14.0", req_test)
        req_apifuzz = (root / "app" / "requirements-apifuzz.txt").read_text(encoding="utf-8")
        self.assertIn("schemathesis==4.36.5", req_apifuzz)

    def test_ci_runs_the_shared_release_verifier(self):
        workflow = self._workflow()
        self.assertIn(
            'python verify_release.py --shard "${{ matrix.shard }}" --workers 4 --clean-ci-workers --gate-workers 4 '
            '--skip-evidence-recheck --json-report release-report.json',
            workflow)
        self.assertNotIn("python -m unittest discover", workflow)
        # The unit suite is split across a matrix; a final job checks the shards
        # together ran every test. The matrix size and the checker's --shards must agree.
        matrix = re.search(r'shard:\s*\[([^\]]*)\]', workflow)
        shards = [item.strip().strip('"') for item in matrix.group(1).split(",")]
        count = len(shards)
        self.assertEqual(8, count)
        self.assertEqual([f"{i}/{count}" for i in range(1, count + 1)], shards)
        self.assertIn(f"python check_shard_reports.py ../shard-reports --shards {count}", workflow)
        self.assertIn("actions/upload-artifact@b7c566a772e6b6bfb58ed0dc250532a479d7789f # v6.0.0", workflow)
        identity = "release-verification-report-run-${{ github.run_id }}-sha-${{ github.sha }}"
        self.assertIn(f"name: {identity}-attempt-${{{{ github.run_attempt }}}}-shard-${{{{ strategy.job-index }}}}", workflow)
        self.assertIn(f"pattern: {identity}-attempt-*-shard-*", workflow)
        for flag, context in (("run-id", "run_id"), ("run-attempt", "run_attempt"), ("commit-sha", "sha")):
            self.assertIn(f'--{flag} "${{{{ github.{context} }}}}"', workflow)
        self.assertIn("fetch-depth: 0", workflow)
        self.assertIn("default: ubuntu-24.04", workflow)
        self.assertIn("linux_only:\n        type: boolean\n        default: false", workflow)
        self.assertIn(
            "windows-owner:\n    needs: [same-tree]\n"
            "    if: ${{ !cancelled() && needs.same-tree.outputs.skip != 'true' && !inputs.linux_only "
            "&& !(github.event_name == 'schedule' && github.workflow == 'tests') }}",
            workflow,
        )
        self.assertNotIn('continue-on-error', workflow)
        # The Linux seed uses the same runner as unit, derived-files and test.
        self.assertEqual(4, workflow.count("runs-on: ${{ inputs.linux_runner || 'ubuntu-24.04' }}"))
        self.assertIn('sha256sum "$executable"', workflow)
        self.assertIn('"$executable" --version', workflow)
        self.assertIn('apt-ffmpeg-${{ steps.runner.outputs.image }}-v1', workflow)
        for module in ('chain_stage_lib', 'chain_stage_commit_failures', 'regate_deadline',
                       'e_row_cache_and_scoring', 'unseen_books_reporting'):
            self.assertIn('tests.test_' + module, verify_release.TIMEOUT_MODULES)
        canary = (Path(__file__).resolve().parents[2] / '.github/workflows/rolling-ubuntu.yml').read_text(encoding='utf-8')
        self.assertIn('uses: ./.github/workflows/tests.yml', canary)
        self.assertIn('linux_runner: ubuntu-latest', canary)
        self.assertIn('linux_only: true', canary)
        self.assertNotIn('continue-on-error', canary)

    def test_ci_jobs_declare_bounded_timeouts_consistent_with_shard_gate(self):
        import yaml
        workflow = yaml.safe_load(self._workflow())
        jobs = workflow["jobs"]
        for job_name, job in jobs.items():
            with self.subTest(job=job_name):
                timeout_minutes = job.get("timeout-minutes")
                self.assertIsInstance(timeout_minutes, (int, float))
                self.assertNotIsInstance(timeout_minutes, bool)
                self.assertTrue(math.isfinite(timeout_minutes))
                self.assertGreater(timeout_minutes, 0)
                self.assertLessEqual(timeout_minutes, 60)
        unit_timeout_minutes = jobs["unit"]["timeout-minutes"]
        gate_timeout_seconds = getattr(verify_release, "CI_UNIT_SHARD_TIMEOUT_SECONDS", None)
        self.assertIsInstance(gate_timeout_seconds, (int, float))
        self.assertNotIsInstance(gate_timeout_seconds, bool)
        self.assertTrue(math.isfinite(gate_timeout_seconds))
        self.assertGreater(gate_timeout_seconds, 0)
        # The gate clock starts only after the job's pre-gate setup (checkout,
        # Python and ffmpeg install, pip install: measured 1.5 min warm, more
        # with a cold pip cache), so the job must leave at least 10 minutes
        # beyond the gate or GitHub's own cancel can pre-empt the loud,
        # shard-named TimeoutError.
        self.assertGreaterEqual(unit_timeout_minutes * 60 - gate_timeout_seconds, 10 * 60)

    def test_timeout_probe_rejects_short_grace_and_fake_cleanup(self):
        cooperative = {"probe": "cooperative_int", "returncode": 124,
                       "stdout": "worker_ready\ncooperative_cleanup\n",
                       "stderr": "timeout: sending signal INT to command",
                       "elapsed_seconds": 1.1}
        self.assertEqual([], ci_timeout_probe.get_contract_errors(cooperative))
        for changes in ({"elapsed_seconds": .5}, {"stdout": "worker_ready"},
                        {"returncode": -9}, {"stderr": "spoofed"}):
            with self.subTest(changes=changes):
                self.assertTrue(ci_timeout_probe.get_contract_errors(dict(cooperative, **changes)))
        forced = dict(cooperative, probe="ignores_int", returncode=-9,
                      elapsed_seconds=1.5, stdout="worker_ready",
                      stderr="sending signal INT; sending signal KILL")
        self.assertEqual([], ci_timeout_probe.get_contract_errors(forced))
        for changes in ({"elapsed_seconds": .5}, {"returncode": 137},
                        {"stderr": "sending signal INT"}):
            with self.subTest(changes=changes):
                self.assertTrue(ci_timeout_probe.get_contract_errors(dict(forced, **changes)))

    def test_timeout_probe_preserves_raw_results_and_observation_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "timeout"
            executable.write_bytes(b"test executable")
            output = Path(tmp) / "observations.jsonl"
            results = [subprocess.CompletedProcess([], 0, "timeout (GNU coreutils) 9.4", "")]
            for name in ci_timeout_probe.PROBES:
                results.append(subprocess.CompletedProcess([], 137, "", "spoofed diagnostic"))
            for observe_only, expected in ((True, 0), (False, 1)):
                with patch.object(ci_timeout_probe.shutil, "which", return_value=str(executable)), \
                     patch.object(ci_timeout_probe.subprocess, "run", side_effect=results):
                    self.assertEqual(expected, ci_timeout_probe.run_probes(output, observe_only))
                records = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(5, len(records))
                self.assertEqual(str(executable.resolve()), records[0]["executable"])
                self.assertEqual(64, len(records[0]["sha256"]))
                self.assertEqual([137] * 4, [record["returncode"] for record in records[1:]])
                self.assertTrue(records[-1]["errors"])

    def test_timeout_workflow_selection_and_evidence_are_wired(self):
        import yaml
        workflow = yaml.safe_load(self._workflow())
        steps = workflow["jobs"]["unit"]["steps"]
        by_name = {step["name"]: step for step in steps if "name" in step}
        selection = by_name["Select GNU timeout on rolling"]
        self.assertEqual("inputs.linux_runner == 'ubuntu-latest'", selection["if"])
        self.assertEqual("python ci_timeout_probe.py --observe-only --output timeout-default.jsonl",
                         by_name["Observe default timeout contracts"]["run"])
        self.assertEqual("python ci_timeout_probe.py --output timeout-selected.jsonl",
                         by_name["Verify selected timeout contracts"]["run"])
        self.assertLess(steps.index(by_name["Observe default timeout contracts"]), steps.index(selection))
        self.assertLess(steps.index(selection), steps.index(by_name["Verify selected timeout contracts"]))
        upload = by_name["Upload runner identity"]
        self.assertEqual("always()", upload["if"])
        for filename in ("timeout-default.jsonl", "timeout-selected.jsonl", "timeout-provisioning.txt"):
            self.assertIn("app/" + filename, upload["with"]["path"].splitlines())
        canary = yaml.safe_load((Path(__file__).resolve().parents[2] /
                                 ".github/workflows/rolling-ubuntu.yml").read_text())
        self.assertIn("app/ci_timeout_probe.py", canary[True]["pull_request"]["paths"])

    def test_speedups_keep_every_check(self):
        """The faster CI must still gate on the same things.

        - the final `test` job needs the derived-file job as well as every shard,
          and fails on either;
        - that job runs all four evidence checks wherever the unit job runs;
        - the installed-package cache is keyed on every pin, the exact Python and
          the week, and the import assertion runs on a hit as well as a miss.
        """
        import yaml
        jobs = yaml.safe_load(self._workflow())["jobs"]
        self.assertEqual(["same-tree", "unit", "derived-files", "windows-portability"], jobs["test"]["needs"])
        checks = jobs["test"]["steps"]
        for name in ("unit", "derived-files", "windows-portability"):
            windows = "!inputs.linux_only && " if name == "windows-portability" else ""
            condition = ("always() && needs.same-tree.outputs.skip != 'true' && "
                         f"{windows}needs.{name}.result != 'success'")
            failure, = [step for step in checks if step.get("if") == condition]
            self.assertEqual("exit 1", failure["run"].strip().splitlines()[-1])
            self.assertEqual(".", failure["working-directory"])
        self.assertEqual(jobs["unit"]["if"], jobs["derived-files"]["if"])
        derived_runs = "\n".join(step.get("run", "") for step in jobs["derived-files"]["steps"])
        steps = jobs["derived-files"]["steps"]
        self.assertEqual(0, steps[0]["with"]["fetch-depth"])
        guards = [step for step in steps if "check_goal_audit_base.py" in step.get("run", "")]
        self.assertEqual(1, len(guards))
        self.assertEqual("${{ !cancelled() && github.event_name == 'pull_request' }}", guards[0]["if"])
        self.assertEqual("${{ github.base_ref }}", guards[0]["env"]["BASE_REF"])
        self.assertEqual('python tools/audit/check_goal_audit_base.py "$BASE_REF"', guards[0]["run"])
        for _gate, script in (("evidence_index", "tools/audit/audit_experiment_artifacts.py"),
                              ("legacy_audit", "tools/audit/audit_legacy_attribution.py"),
                              ("results_index", "tools/audit/collect_results.py"),
                              ("goal_evidence", "app/experiments/goal_evidence_audit.py")):
            self.assertIn(f"python {script} --check", derived_runs)
            self.assertIn(script, Path(verify_release.__file__).read_text(encoding="utf-8"))
        steps = {step.get("name"): step for step in jobs["unit"]["steps"]}
        key = steps["Cache installed Python packages"]["with"]["key"]
        for part in ("hashFiles('app/requirements.txt', 'app/constraints-fastapi.txt', "
                     "'app/requirements-test.txt', 'app/requirements-test-gradio.txt', "
                     "'tools/prepare_librosa_cache.py', 'app/subprocess_ownership.py', '.github/workflows/tests.yml')",
                     "steps.setup-python.outputs.python-version",
                     "steps.runner.outputs.image", "steps.env-key.outputs.week"):
            self.assertIn(part, key)
        install = steps["Install Python dependencies"]["run"]
        self.assertIn("steps.env-cache.outputs.cache-hit", install)
        # The assertion line comes after `fi`, so it is outside the skipped branch.
        self.assertGreater(install.index("assert torch.version.cuda is None"), install.index("\nfi\n"))

    def test_cache_hit_runs_both_assertions_and_no_installer(self):
        import yaml
        steps = yaml.safe_load(self._workflow())["jobs"]["unit"]["steps"]
        setup, = [step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv@")]
        self.assertEqual("steps.env-cache.outputs.cache-hit != 'true'", setup["if"])
        install, = [step["run"] for step in steps if step.get("id") == "dependencies"]
        for hit in ("true", "false", ""):
            with self.subTest(hit=hit):
                script = install.replace("${{ steps.env-cache.outputs.cache-hit }}", hit)
                result = run_bash_fixture(
                    ["-c", 'set -e\nuv() { echo "uv $*"; }\npython() { echo "python $*"; }\n' + script],
                    capture_output=True, text=True, check=True, timeout=10)
                commands = result.stdout.splitlines()
                self.assertIn("assert version('qwen-tts') == '0.1.1'", commands[-2])
                self.assertIn("assert torch.version.cuda is None and torch.version.hip is None", commands[-1])
                installs = [line for line in commands if line.startswith("uv ")]
                expected = ["'torch==2.14.1+cpu' 'torchaudio==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu",
                            "-r requirements.txt", "-r requirements-test.txt",
                            "--no-deps -r requirements-test-gradio.txt", "--no-deps qwen-tts==0.1.1"]
                self.assertEqual([] if hit == "true" else [
                    "uv pip install --system " + args.replace("'", "") for args in expected], installs)

    @unittest.skipUnless(sys.platform == "linux", "native Linux timeout qualification")
    def test_selected_timeout_real_signal_and_grace_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(0, ci_timeout_probe.run_probes(Path(tmp) / "selected.jsonl"))

    @unittest.skipUnless(sys.platform == "linux", "native Linux PATH selection")
    def test_rolling_selection_executes_isolated_timeout_only(self):
        import yaml
        steps = yaml.safe_load(self._workflow())["jobs"]["unit"]["steps"]
        selection = next(step for step in steps if step.get("name") == "Select GNU timeout on rolling")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stubs = root / "stubs"
            stubs.mkdir()
            for command in ("sudo", "dpkg-query"):
                stub = stubs / command
                stub.write_text("#!/bin/sh\nexit 0\n")
                stub.chmod(0o700)
            executable = root / "gnutimeout"
            executable.write_text('#!/bin/sh\necho "timeout (GNU coreutils) 9.4"\n')
            executable.chmod(0o700)
            github_path = root / "github-path"
            env = dict(get_isolated_git_environment(), PATH=str(stubs) + os.pathsep + os.environ["PATH"],
                       RUNNER_TEMP=tmp, GITHUB_PATH=str(github_path))
            script = selection["run"].replace("executable=/usr/bin/gnutimeout",
                                               'executable="' + str(executable) + '"')
            subprocess.run(["bash", "-c", script], cwd=tmp, env=env, check=True, capture_output=True)
            selected_bin = Path(github_path.read_text().strip())
            self.assertEqual(root, selected_bin.parent)
            self.assertEqual(["timeout"], [entry.name for entry in selected_bin.iterdir()])
            self.assertEqual(executable, (selected_bin / "timeout").resolve())
            executable.write_text('#!/bin/sh\necho "timeout (uutils coreutils) 0.10.0"\n')
            github_path.write_text("")
            result = subprocess.run(["bash", "-c", script], cwd=tmp, env=env, capture_output=True)
            self.assertNotEqual(0, result.returncode)
            self.assertEqual("", github_path.read_text())

    def test_changed_file_hints_name_the_missing_generator(self):
        self.assertEqual([], diagnose_pr_changes.get_snapshot_hints({
            "app/tests/test_example.py", "app/tests/unit_test_inventory.json",
            "app/routers/example.py", "app/api_contract/openapi.json",
        }))
        hints = diagnose_pr_changes.get_snapshot_hints({
            "app/tests/test_example.py", "app/routers/example.py",
        })
        self.assertEqual(2, len(hints))
        self.assertIn("update_test_inventory.py", hints[0])
        self.assertIn("update_api_contract_snapshots.py", hints[1])

    def test_mark_ready_requires_current_mergeable_head_and_successful_checks(self):
        head = "abc123"
        ready = {
            "isDraft": True, "headRefOid": head, "mergeable": "MERGEABLE",
            "mergeStateStatus": "CLEAN",
            "statusCheckRollup": [{
                "name": "test", "status": "completed", "conclusion": "success",
            }],
        }
        self.assertEqual([], mark_pr_ready.get_readiness_errors(ready, head, {"test"}))
        ready["headRefOid"] = "stale"
        ready["statusCheckRollup"][0]["conclusion"] = "FAILURE"
        errors = mark_pr_ready.get_readiness_errors(ready, head, {"test"})
        self.assertTrue(any("does not match" in error for error in errors))
        self.assertTrue(any("not completed successfully" in error for error in errors))

    def test_mark_ready_parses_https_and_ssh_origins(self):
        expected = "on22s/alexandria-audiobook2"
        self.assertEqual(expected, mark_pr_ready.get_origin_repo(
            "https://github.com/on22s/alexandria-audiobook2.git"))
        self.assertEqual(expected, mark_pr_ready.get_origin_repo(
            "git@github.com:on22s/alexandria-audiobook2.git"))

    def test_block_ml_imports_hides_an_installed_module(self):
        # Prove the finder really blocks, using a module that IS installed here
        # (json), so the test is meaningful whether or not torch is present.
        code = (
            "import ci_env, sys\n"
            "ci_env.block_ml_imports(['json'])\n"
            "try:\n"
            "    import json\n"
            "except ImportError as e:\n"
            "    print('BLOCKED')\n"
            "else:\n"
            "    print('LEAKED')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, env=get_isolated_git_environment())
        self.assertIn("BLOCKED", result.stdout)


class ReleaseVerifierTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "native Linux owned-hook cleanup")
    @isolate_git_environment()
    def test_stalled_git_fsmonitor_fails_with_bounded_owned_cleanup(self):
        import time
        import shlex
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True, env=get_isolated_git_environment())
            (root / "sample.py").write_text("VALUE = 1\n")
            subprocess.run(["git", "-C", str(root), "add", "sample.py"], check=True, env=get_isolated_git_environment())
            pidfile = root / "hook.pid"
            hook = root / "hook"
            code = f"import os,pathlib,time;pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()));time.sleep(3)"
            hook.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " -c " + shlex.quote(code) + "\n")
            hook.chmod(0o700)
            subprocess.run(["git", "-C", str(root), "config", "core.fsmonitor", str(hook)], check=True, env=get_isolated_git_environment())
            started = time.monotonic()
            with patch.object(verify_release, "GIT_PROBE_TIMEOUT_SECONDS", .2, create=True):
                with self.assertRaises(subprocess.TimeoutExpired):
                    verify_release.get_python_paths(root)
            self.assertLess(time.monotonic() - started, 2)
            self.assertTrue(pidfile.exists(), "test must reach the real Git hook")
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pidfile.read_text()), 0)
            subprocess.run(["git", "-C", str(root), "config", "--unset", "core.fsmonitor"], check=True, env=get_isolated_git_environment())
            self.assertEqual([root / "sample.py"], verify_release.get_python_paths(root))

    @isolate_git_environment()
    def test_git_quoted_unicode_and_newline_names_are_compiled_as_actual_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True, env=get_isolated_git_environment())
            subprocess.run(["git", "-C", str(root), "config", "core.quotePath", "true"], check=True, env=get_isolated_git_environment())
            names = ("café.py", "two lines.py" if os.name == "nt" else "two\nlines.py", "untracked_日本語.py")
            for name in names:
                (root / name).write_text("VALUE = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "--", *names[:2]], check=True, env=get_isolated_git_environment())
            self.assertEqual(sorted(root / name for name in names), verify_release.get_python_paths(root))
            verify_release.compile_python_files(root)

    def test_git_nul_delimited_names_preserve_foreign_newlines_and_quotes(self):
        names = ('café.py', 'two\nlines.py', 'quoted"name.py')
        output = b'\0'.join(os.fsencode(name) for name in names) + b'\0'
        with patch.object(verify_release, 'run_owned_capture',
                return_value=subprocess.CompletedProcess([], 0, stdout=output)) as capture:
            paths = verify_release.get_python_paths(Path('fixture'))
        self.assertEqual([Path('fixture') / name for name in sorted(names)], paths)
        self.assertIn('-z', capture.call_args.args[0])

    @isolate_git_environment()
    def test_python_compilation_includes_nonignored_untracked_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=get_isolated_git_environment())
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, env=get_isolated_git_environment())
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, env=get_isolated_git_environment())
            (repo / ".gitignore").write_text("ignored.py\nenv/\n", encoding="utf-8")
            (repo / "tracked.py").write_text("TRACKED = True\n", encoding="utf-8")
            subprocess.run(["git", "add", ".gitignore", "tracked.py"], cwd=repo, check=True, env=get_isolated_git_environment())
            subprocess.run(["git", "commit", "-qm", "baseline"], cwd=repo, check=True, env=get_isolated_git_environment())
            (repo / "staged.py").write_text("STAGED = True\n", encoding="utf-8")
            subprocess.run(["git", "add", "staged.py"], cwd=repo, check=True, env=get_isolated_git_environment())
            (repo / "untracked.py").write_text("UNTRACKED = True\n", encoding="utf-8")
            (repo / "ignored.py").write_text("not valid python !\n", encoding="utf-8")
            (repo / "env").mkdir()
            (repo / "env" / "ignored_env.py").write_text("not valid python !\n", encoding="utf-8")

            paths = verify_release.get_python_paths(repo)

            self.assertEqual(
                [repo / "staged.py", repo / "tracked.py", repo / "untracked.py"], paths
            )
            verify_release.compile_python_files(repo)

    @unittest.skipUnless(os.name == "posix", "process-group behavior is POSIX-specific")
    def test_failed_command_terminates_grandchild_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "grandchild.pid"
            code = (
                "import subprocess,sys; "
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], "
                "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
                f"open({str(pid_path)!r},'w').write(str(child.pid)); sys.exit(3)"
            )

            with self.assertRaisesRegex(RuntimeError, "exit status 3"):
                verify_release.run_command("failing tree", [sys.executable, "-c", code], tmp)

            grandchild_pid = int(pid_path.read_text(encoding="utf-8"))
            with self.assertRaises(ProcessLookupError):
                os.kill(grandchild_pid, 0)

    @unittest.skipUnless(sys.platform == "linux", "native owned supervisor control socket")
    def test_exited_owner_socket_keeps_original_command_failure(self):
        import subprocess_ownership
        original = subprocess_ownership.send_subprocess_signal
        is_running = subprocess_ownership.is_subprocess_tree_running
        probes = []
        signals = []
        def stale_liveness(process):
            probes.append(process)
            return True if len(probes) == 1 else is_running(process)
        def exit_before_signal(process, sig, **kwargs):
            signals.append(sig)
            process.wait(timeout=5)
            return original(process, sig, **kwargs)
        with patch.object(subprocess_ownership, 'is_subprocess_tree_running', side_effect=stale_liveness), \
                patch.object(subprocess_ownership, 'send_subprocess_signal', side_effect=exit_before_signal):
            with self.assertRaisesRegex(RuntimeError, "exit status 3"):
                verify_release.run_command("exited owner", [sys.executable, "-c", "raise SystemExit(3)"], Path(__file__).parent.parent)
        self.assertTrue(signals, "the closed-socket race must be exercised")

    def test_broken_control_socket_with_live_owner_still_fails_at_timeout(self):
        process = unittest.mock.Mock()
        process.wait.side_effect = subprocess.TimeoutExpired('owner', 5)
        with patch.object(verify_release, 'stop_owned_subprocess', side_effect=BrokenPipeError):
            with self.assertRaises(subprocess.TimeoutExpired):
                verify_release.stop_process_group(process)
        process.wait.assert_called_once_with(timeout=5)

    def test_non_utf8_child_output_is_shown_not_fatal(self):
        """A child that writes a raw byte to the shared pipe must not abort
        the verifier: the byte reaches the log so its origin can be found
        (escaped where the host decoder cannot map it), and a clean exit still
        counts as passing."""
        code = (
            "import sys; sys.stdout.buffer.write(b'test_x ... \\xa1 ok\\n'); "
            "sys.stdout.flush(); print('done')"
        )
        # run_command reads the child with text=True, so the byte is escaped only
        # when the host decoder cannot map it; a single-byte locale keeps its character.
        shown = b"\xa1".decode(locale.getpreferredencoding(False), "backslashreplace")
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            combined = verify_release.run_command("raw bytes", [sys.executable, "-c", code], ".")
        self.assertIn(shown, combined)
        self.assertIn("done", combined)
        self.assertIn(shown, captured.getvalue())

    def test_run_command_capture_output_passes_unittest_shard_to_validator(self):
        failing = [sys.executable, "-c", "print('Ran 83 tests in 0.1s\\n\\nOK')"]
        passing = [sys.executable, "-c", "print('Ran 84 tests in 0.1s\\n\\nOK')"]
        with contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(ValueError, r"ran only 83 tests in shard 1/6, under the 84 floor"):
            verify_release.run_command(
                "unit shard 1/6", failing, ".",
                reject_unittest_skips=True, capture_output=True, unittest_shard=(1, 6))
        with contextlib.redirect_stdout(io.StringIO()):
            count = verify_release.run_command(
                "unit shard 1/6", passing, ".",
                reject_unittest_skips=True, capture_output=True, unittest_shard=(1, 6))
        self.assertEqual(84, count)

    def test_run_command_capture_output_rejects_skips_and_pins_single_shard_wording(self):
        cases = (
            ((1, 6), "Ran 84 tests in 0.1s\n\nOK (skipped=1)\n", r"1 skipped"),
            ((1, 6), "Ran 84 tests in 0.1s\n\nFAILED (failures=1)\n", r"successful summary"),
            ((1, 1), "Ran 499 tests in 0.1s\n\nOK\n",
             r"ran only 499 tests in shard 1/1, under the 500 floor"),
        )
        for shard, output, pattern in cases:
            command = [sys.executable, "-c", f"print({output!r}, end='')"]
            with self.subTest(shard=shard, output=output), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(ValueError, pattern):
                verify_release.run_command(
                    f"unit shard {shard[0]}/{shard[1]}", command, ".",
                    reject_unittest_skips=True, capture_output=True, unittest_shard=shard)

    def test_keyboard_interrupt_stops_child_group_before_propagating(self):
        class InterruptingOutput:
            def __iter__(self):
                raise KeyboardInterrupt

            def close(self):
                pass

        process = unittest.mock.Mock(stdout=InterruptingOutput())
        with patch.object(verify_release, "start_owned_subprocess", return_value=process), \
             patch.object(verify_release, "stop_process_group") as stop:
            with self.assertRaises(KeyboardInterrupt):
                verify_release.run_command("interrupted", ["command"], ".")

        stop.assert_called_once_with(process, interrupt=True)

    def test_api_summary_uses_suite_inventory_for_quick_and_full_results(self):
        quick = self._api_summary("quick", "skipped")
        self.assertEqual(
            quick["counts"], verify_release.validate_api_summary(quick, False)
        )
        full = self._api_summary("full", "passed")
        self.assertEqual(
            full["counts"], verify_release.validate_api_summary(full, True)
        )

    def test_api_summary_rejects_wrong_skip_identity_with_same_counts(self):
        summary = self._api_summary("quick", "passed")
        summary["tests"][0]["status"] = "skipped"
        summary["counts"].update(passed=1, skipped=1)
        with self.assertRaisesRegex(ValueError, "Unexpected quick API skips"):
            verify_release.validate_api_summary(summary, False)

    def test_api_summary_rejects_inconsistent_counts_and_duplicate_names(self):
        summary = self._api_summary("quick", "skipped")
        summary["counts"]["passed"] = 2
        with self.assertRaisesRegex(ValueError, "do not match test records"):
            verify_release.validate_api_summary(summary, False)

        summary = self._api_summary("quick", "skipped")
        summary["tests"][1]["name"] = summary["tests"][0]["name"]
        with self.assertRaisesRegex(ValueError, "non-empty and unique"):
            verify_release.validate_api_summary(summary, False)

    @staticmethod
    def _api_summary(mode, full_only_status):
        tests = [
            {"name": "always", "requires_full": False, "status": "passed"},
            {"name": "gpu", "requires_full": True, "status": full_only_status},
        ]
        if full_only_status == "skipped":
            tests[1]["reason"] = "requires --full"
        passed = sum(test["status"] == "passed" for test in tests)
        skipped = sum(test["status"] == "skipped" for test in tests)
        return {
            "schema_version": 1, "mode": mode,
            "counts": {"passed": passed, "failed": 0, "skipped": skipped, "total": 2},
            "tests": tests,
        }

    def test_unittest_summary_rejects_skips_and_missing_success(self):
        verify_release.validate_unittest_output("Ran 1592 tests in 1.0s\n\nOK\n")
        with self.assertRaisesRegex(ValueError, "2 skipped"):
            verify_release.validate_unittest_output(
                "Ran 1592 tests in 1.0s\n\nOK (skipped=2)\n"
            )
        with self.assertRaisesRegex(ValueError, "successful summary"):
            verify_release.validate_unittest_output("process stopped")

    def test_unittest_summary_rejects_a_suite_that_collapsed_to_nothing(self):
        """The failure this gate could not see before the suite moved.

        `unittest discover` skips a directory that is not an importable
        package, so losing `tests/__init__.py` yields a perfectly well-formed
        "Ran 0 tests ... OK" that the skip check and the summary check both
        pass. A green build that ran nothing is the worst outcome available,
        so the count itself has to be asserted on.
        """
        with self.assertRaisesRegex(ValueError, "under the .* floor"):
            verify_release.validate_unittest_output("Ran 0 tests in 0.000s\n\nOK\n")
        # Not just zero - a partially-collected suite is the same failure.
        with self.assertRaisesRegex(ValueError, "ran only 12 tests"):
            verify_release.validate_unittest_output("Ran 12 tests in 0.1s\n\nOK\n")

    @unittest.skipIf(os.name == "nt", "POSIX temporary folders")
    def test_test_package_hands_out_a_linked_temp_folder_resolved(self):
        """macOS hands out /var/folders, a link to /private/var (#1682).

        Importing the test package must give this process, and the processes
        it starts, the resolved folder. Linux CI never sees a linked /tmp, so
        the link is built here.
        """
        probe = (
            "import os, subprocess, sys, tempfile, tests\n"
            "child = subprocess.run([sys.executable, '-c', 'import tempfile; print(tempfile.gettempdir())'],"
            " capture_output=True, text=True, check=True).stdout.strip()\n"
            "print(tempfile.gettempdir(), os.environ['TMPDIR'], child, sep='\\n')\n"
        )
        with tempfile.TemporaryDirectory() as root:
            real = Path(root, "real")
            real.mkdir()
            link = Path(root, "link")
            link.symlink_to(real, target_is_directory=True)
            self.assertNotEqual(str(link), os.path.realpath(link))
            output = subprocess.run(
                [sys.executable, "-c", probe], cwd=Path(__file__).parent.parent,
                env=dict(get_isolated_git_environment(), TMPDIR=str(link)), capture_output=True, text=True, check=True,
            ).stdout.split("\n")
            self.assertEqual([os.path.realpath(link)] * 3, output[:3])

    def test_unittest_final_summary_supersedes_nested_fixture_summaries(self):
        for nested in ("Ran 1 test in 0.01s\n\nOK\n",
                       "Ran 1600 tests in 0.01s\n\nOK (skipped=2)\n",
                       "Ran 1600 tests in 0.01s\n\nFAILED (failures=1)\n"):
            output = nested + "Ran 6296 tests in 597.0s\n\nOK\n"
            for value in (output, io.StringIO(output)):
                with self.subTest(nested=nested, streaming=not isinstance(value, str)):
                    verify_release.validate_unittest_output(value)

    def test_unittest_nested_success_cannot_hide_an_invalid_final_summary(self):
        for final, message in (
                ("Ran 0 tests in 0.0s\n\nOK\n", "under the .* floor"),
                ("Ran 12 tests in 0.0s\n\nOK\n", "under the .* floor"),
                ("Ran 1600 tests in 1.0s\n\nFAILED (failures=1)\n", "successful summary"),
                ("Ran 1600 tests in 1.0s\n\nOK (skipped=2)\n", "2 skipped"),
                ("Ran 1600 tests in 1.0s\n", "successful summary")):
            output = "Ran 1600 tests in 0.1s\n\nOK\n" + final
            for value in (output, io.StringIO(output)):
                with self.subTest(final=final, streaming=not isinstance(value, str)):
                    with self.assertRaisesRegex(ValueError, message):
                        verify_release.validate_unittest_output(value)

    def test_ci_gate_pool_isolates_workers_and_can_serialize_the_same_checks(self):
        app = Path(verify_release.__file__).parent
        expected = {'compile_python', 'test_inventory', 'tracked_source_text', 'api_contract',
                    'api_tests', 'ty', 'timeout_contracts'}
        self.assertEqual(expected, set(verify_release.get_release_checks(app, False)))
        for workers in (4, 1):
            arrivals = threading.Barrier(workers, timeout=10)
            seen = []

            def check(env, seen=seen, workers=workers, arrivals=arrivals):
                seen.append((threading.get_ident(), env))
                if len(seen) <= workers:
                    arrivals.wait()
                self.assertTrue(Path(env['ALEXANDRIA_DATA_DIR']).is_dir())
                self.assertTrue(Path(env['GPU_LOCK']).parent.is_dir())
                self.assertEqual('', env['CUDA_VISIBLE_DEVICES'])

            report = {'gates': []}
            with self.subTest(workers=workers), patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=''):
                verify_release.run_ci_gates(report, app, dict.fromkeys(expected, check), workers)
                self.assertEqual(workers, len({tid for tid, _ in seen}))
                self.assertEqual(expected, {g['name'] for g in report['gates'] if g['status'] == 'passed'})
                for key in ('ALEXANDRIA_DATA_DIR', 'GPU_LOCK', 'TMPDIR', 'NUMBA_CACHE_DIR'):
                    self.assertEqual(7, len({env[key] for _, env in seen}))
                    self.assertFalse(any(Path(env[key]).exists() for _, env in seen))

    def test_ci_gate_command_failure_survives_a_passing_sibling_and_fails_the_report(self):
        def fail(env):
            verify_release.run_report_command('fixture', [sys.executable, '-c', 'raise SystemExit(7)'],
                                              Path.cwd(), env=env)

        for workers in (1, 4):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as directory, \
                    patch.object(verify_release, 'get_release_checks',
                                 return_value={'first': fail, 'last': lambda env: None}), \
                    patch.object(verify_release, 'run_ci_workers', return_value={}) as units:
                path = Path(directory) / 'report.json'
                self.assertEqual(1, verify_release.main([
                    '--shard', '1/8', '--workers', '4', '--clean-ci-workers', '--gate-workers', str(workers),
                    '--skip-evidence-recheck', '--json-report', str(path)]))
                units.assert_not_called()
                report = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual('failed', report['status'])
                self.assertEqual('first', report['failure']['gate'])
                self.assertIn('exit status 7', report['failure']['message'])
                self.assertEqual({'first': 'failed', 'last': 'passed'},
                                 {g['name']: g['status'] for g in report['gates']})

    def test_ci_gate_pool_reports_the_message_of_the_gate_it_names(self):
        def fail(status):
            return lambda env: verify_release.run_report_command(
                f'check {status}', [sys.executable, '-c', f'print("detail"); raise SystemExit({status})'],
                Path.cwd(), env=env)

        calls = []
        checks = {'first': fail(7), 'api_contract': lambda env: calls.append('api_contract'), 'last': fail(9)}
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()) as output, \
                contextlib.redirect_stderr(io.StringIO()) as errors, \
                patch.object(verify_release, 'get_release_checks', return_value=checks), \
                patch.object(verify_release, 'run_ci_workers', return_value={}) as units:
            path = Path(directory) / 'report.json'
            self.assertEqual(1, verify_release.main([
                '--shard', '1/8', '--workers', '4', '--clean-ci-workers', '--gate-workers', '4',
                '--skip-evidence-recheck', '--json-report', str(path)]))
            units.assert_not_called()
            report = json.loads(path.read_text(encoding='utf-8'))
        messages = {gate['name']: gate.get('failure', {}).get('message') for gate in report['gates']}
        self.assertEqual(['first', 'last'], sorted(name for name, message in messages.items() if message))
        self.assertIn('exit status 7', messages['first'])
        self.assertIn('exit status 9', messages['last'])
        for name, status in (('first', 7), ('last', 9)):
            self.assertIn(f'[check {status}] detail', output.getvalue().splitlines())
            self.assertIn(f'{name} failed: {messages[name]}', errors.getvalue().splitlines())
        # Two gates failed. The report must not pair one gate's name with the other's message.
        self.assertEqual(messages[report['failure']['gate']], report['failure']['message'])
        self.assertEqual(['api_contract'], calls)

    def test_ci_checkout_options_need_workers_and_reach_the_unit_runner(self):
        calls = []
        checks = {name: (lambda env, name=name: calls.append(name)) for name in ('api_contract', 'api_tests')}
        units = dict(tests_ran=1, test_ids=['tests.test_example.Example.test_value'], module_duration_seconds={})
        # The unit runner is replaced whole, so a wrong route cannot start a real suite.
        with patch.object(verify_release, 'get_release_checks', return_value=checks), \
                patch.object(verify_release, 'run_unit_test_report', return_value=units) as run:
            for options in (['--clean-ci-workers'], ['--gate-workers', '4']):
                with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit):
                        verify_release.main(['--shard', '2/8', '--skip-evidence-recheck', *options])
                    self.assertIn('require --workers', stderr.getvalue())
            run.assert_not_called()
            for shard, options, gates in (((2, 8), [], []),
                                          ((1, 8), ['--gate-workers', '4'], ['api_contract', 'api_tests'])):
                with self.subTest(shard=shard), tempfile.TemporaryDirectory() as directory:
                    calls.clear()
                    run.reset_mock()
                    self.assertEqual(0, verify_release.main([
                        '--shard', '%d/%d' % shard, '--workers', '1', '--clean-ci-workers', *options,
                        '--skip-evidence-recheck', '--json-report', str(Path(directory) / 'report.json')]))
                    run.assert_called_once()
                    # One worker still takes the isolated route when the clean checkout is requested.
                    self.assertEqual((shard, 1, True), tuple(run.call_args.kwargs.get(name) for name in (
                        'shard', 'workers', 'clean_ci')))
                    # The pool owns the API gates. They must not run a second time after the units.
                    self.assertEqual(gates, sorted(calls))

    def test_ci_timeout_gate_rejects_success_with_skips_and_ty_uses_the_current_interpreter(self):
        app = Path(verify_release.__file__).parent
        checks = verify_release.get_release_checks(app, False)
        with patch.object(verify_release, 'run_command', return_value='Ran 9 tests in 1s\nOK (skipped=1)') as run:
            with self.assertRaisesRegex(ValueError, 'skipped'):
                checks['timeout_contracts']({})
            self.assertEqual([sys.executable, '-m', 'ci_env', *verify_release.TIMEOUT_MODULES, '-v'],
                             run.call_args.args[1])
            checks['ty']({})
            self.assertEqual(['uvx', '--isolated', 'ty@1.5.0', 'check', '--config-file',
                              'tools/typecheck/ty-pilot.toml', '--python', sys.executable], run.call_args.args[1])

    def test_ci_timeout_gate_accepts_its_small_suite_and_rejects_an_empty_run(self):
        checks = verify_release.get_release_checks(Path(verify_release.__file__).parent, False)
        # The timeout modules hold far fewer tests than the floor of one unit shard.
        with patch.object(verify_release, 'run_command', return_value='Ran 9 tests in 1s\n\nOK\n'):
            self.assertEqual(9, checks['timeout_contracts']({}))
        with patch.object(verify_release, 'run_command', return_value='Ran 0 tests in 0s\n\nOK\n'):
            with self.assertRaisesRegex(ValueError, 'under the 1 floor'):
                checks['timeout_contracts']({})

    def test_ci_gate_pool_that_cannot_start_is_recorded_as_failed(self):
        class Clock:
            monotonic = staticmethod(iter((10.0, 25.0)).__next__)

        report = {'gates': []}
        # Only the verifier's own clock is replaced. The pool starts at 10 s and fails at 25 s.
        with patch.object(local_unit_shards, 'cache_common_directory', side_effect=OSError('no common folder')), \
                patch.object(verify_release, 'time', Clock):
            with self.assertRaisesRegex(OSError, 'no common folder'):
                verify_release.run_ci_gates(
                    report, Path(verify_release.__file__).parent, {'first': lambda env: None}, 4)
        self.assertEqual([dict(name='ci_gate_pool', status='failed', duration_seconds=15.0)], report['gates'])

    def test_console_label_marks_pool_lines_only_and_stays_out_of_the_captured_text(self):
        # The unittest parser reads the captured text. A label there would hide the summary line.
        command = [sys.executable, '-c', 'print("Ran 3 tests in 0.1s")']
        for env, line in ((None, 'Ran 3 tests in 0.1s'), (dict(os.environ), '[Label] Ran 3 tests in 0.1s')):
            with self.subTest(pool=env is not None), contextlib.redirect_stdout(io.StringIO()) as console:
                captured = verify_release.run_command('Label', command, Path.cwd(), env=env)
                self.assertEqual('Ran 3 tests in 0.1s\n', captured)
                # The console shows the heading and then each line once, with no blank line added.
                self.assertEqual(f'\n== Label ==\n{line}\n', console.getvalue())

    def test_command_child_runs_in_the_given_folder_with_the_given_environment(self):
        # A pool gate must use its worker's environment, and the child's error text must stay in the log.
        command = [sys.executable, '-c', 'import os, sys; print(os.getcwd(), flush=True); '
                                         'print(os.environ.get("AA2_GATE_PROBE"), file=sys.stderr)']
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(os.environ):
            os.environ.pop('AA2_GATE_PROBE', None)
            folder = str(Path(directory).resolve())
            for env, probe in ((None, 'None'), (dict(os.environ, AA2_GATE_PROBE='worker'), 'worker')):
                with self.subTest(pool=env is not None):
                    self.assertEqual([folder, probe],
                                     verify_release.run_command('Label', command, folder, env=env).splitlines())

    def test_each_shared_check_runs_its_command_in_its_folder_with_the_environment_it_was_given(self):
        app = Path(verify_release.__file__).parent
        repo, python = app.parent, sys.executable
        commands = {
            'compile_python': ('Compile Python files', [
                python, '-c', "from verify_release import compile_python_files; compile_python_files('.')"], repo),
            'test_inventory': ('Unit test inventory', [python, 'update_test_inventory.py', '--check'], app),
            'tracked_source_text': ('Tracked source-text hygiene gate', [
                python, 'tools/audit/check_tracked_source_text.py', '--check'], repo),
            'api_contract': ('API contract snapshots', [python, 'update_api_contract_snapshots.py', '--check'], app),
            'timeout_contracts': ('Verify timeout contracts', [
                python, '-m', 'ci_env', *verify_release.TIMEOUT_MODULES, '-v'], app),
            'ty': ('Check Python types with ty', [
                'uvx', '--isolated', 'ty@1.5.0', 'check', '--config-file', 'tools/typecheck/ty-pilot.toml',
                '--python', python], repo),
        }
        checks = verify_release.get_release_checks(app, False)
        self.assertEqual(sorted([*commands, 'api_tests']), sorted(checks))
        # The serial verifier passes no environment. A pool gate passes its worker's environment.
        for env in (None, {'AA2_GATE_PROBE': 'worker'}):
            with self.subTest(pool=env is not None), \
                    patch.object(verify_release, 'run_command', return_value='Ran 9 tests in 1s\n\nOK\n') as run, \
                    patch.object(verify_release, 'compile_python_files') as compile_files, \
                    patch.object(verify_release, 'run_api_suite') as api:
                for name, expected in commands.items():
                    run.reset_mock()
                    checks[name](env)
                    if name == 'compile_python' and env is None:
                        # The serial verifier compiles in its own process.
                        run.assert_not_called()
                        compile_files.assert_called_once_with(repo)
                        continue
                    run.assert_called_once()
                    self.assertEqual(expected, run.call_args.args, name)
                    self.assertIs(env, run.call_args.kwargs['env'], name)
                self.assertEqual(int(env is None), compile_files.call_count)
                checks['api_tests'](env)
                api.assert_called_once_with(app, False, env=env)

    def test_api_suite_passes_an_environment_only_when_it_was_given_one(self):
        summary = self._api_summary('quick', 'skipped')
        seen = []

        def command(_label, args, _cwd, **options):
            seen.append(options)
            Path(args[args.index('--json-summary') + 1]).write_text(json.dumps(summary), encoding='utf-8')

        worker = {'AA2_GATE_PROBE': 'worker'}
        with patch.object(verify_release, 'run_report_command', side_effect=command):
            for env in (None, worker):
                verify_release.run_api_suite(Path(verify_release.__file__).parent, False, env=env)
        # Without an environment the suite runs as it did before the gate pool existed.
        self.assertEqual([{}, {'env': worker}], seen)

    def test_gate_worker_count_outside_one_to_four_is_refused(self):
        units = dict(tests_ran=1, test_ids=['tests.test_example.Example.test_value'], module_duration_seconds={})
        # The gates and the unit runner are replaced whole, so an accepted count cannot start a real suite.
        with patch.object(verify_release, 'get_release_checks', return_value={}), \
                patch.object(verify_release, 'run_unit_test_report', return_value=units) as run:
            for count in ('0', '5', '-1'):
                with self.subTest(count=count), tempfile.TemporaryDirectory() as directory, \
                        contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as stopped:
                        verify_release.main([
                            '--shard', '1/8', '--workers', '4', '--gate-workers', count, '--skip-evidence-recheck',
                            '--json-report', str(Path(directory) / 'report.json')])
                    self.assertEqual(2, stopped.exception.code)
                    self.assertIn('--gate-workers', stderr.getvalue())
            run.assert_not_called()

    def test_json_report_records_successful_gates_and_api_results(self):
        api_result = {
            "counts": {"passed": 1, "failed": 0, "skipped": 1, "total": 2},
            "skips": [{"name": "gpu", "reason": "requires --full"}],
        }
        def run_command(label, command, cwd, reject_unittest_skips=False, capture_output=True, env=None):
            self.assertIsNone(env)
            # Only the unit gate reports a value (its test count); the others return nothing.
            if "--test-report" in command:
                Path(command[command.index("--test-report") + 1]).write_text(
                    json.dumps({"test_ids": [f"test.{i}" for i in range(600)]}))
            return 600 if reject_unittest_skips else None

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(verify_release, "compile_python_files", return_value=None), \
             patch.object(verify_release, "run_command", side_effect=run_command), \
             patch.object(verify_release, "run_api_suite", return_value=api_result):
            report_path = Path(tmp) / "report.json"
            self.assertEqual(0, verify_release.main(["--json-report", str(report_path)]))

            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual("passed", report["status"])
        self.assertEqual("quick", report["mode"])
        # Derived evidence checks fail before the expensive unit suite.
        self.assertEqual(
            ["compile_python", "test_inventory", "tracked_source_text",
             "evidence_index", "legacy_audit", "results_index", "goal_evidence", "unit_tests",
             "api_contract", "api_tests"],
            [gate["name"] for gate in report["gates"]],
        )
        self.assertEqual(api_result, report["gates"][-1]["result"])
        # The unit gate records how many tests ran, so sharded runs can be totalled.
        gates = {gate["name"]: gate for gate in report["gates"]}
        self.assertEqual({"tests_ran": 600, "test_ids": [f"test.{i}" for i in range(600)]},
                         gates["unit_tests"]["result"])
        self.assertTrue(all("result" not in gate for name, gate in gates.items()
                            if name not in ("unit_tests", "api_tests")))
        self.assertNotIn("shard", report)
        self.assertTrue(all(gate["status"] == "passed" for gate in report["gates"]))

    def test_json_report_is_written_on_failure_with_secrets_redacted(self):
        for gate, options, expected_code in (
                ("compile_python", [], 1),
                ("evidence_index", [], 1),
                ("goal_evidence", ["--check-evidence", "--shard", "2/3"], 2)):
            with self.subTest(gate=gate), tempfile.TemporaryDirectory() as tmp:
                report_path = Path(tmp) / "report.json"
                error = ValueError("token=do-not-store gate failed")
                def command(_label, command, _cwd, **kwargs):
                    if command[1].endswith("audit_experiment_artifacts.py") and gate == "evidence_index":
                        raise error
                    if command[1].endswith("goal_evidence_audit.py") and gate == "goal_evidence":
                        raise error
                with patch.object(verify_release, "compile_python_files",
                                  side_effect=error if gate == "compile_python" else None,
                                  return_value=None), \
                     patch.object(verify_release, "run_command", side_effect=command), \
                     patch.object(verify_release, "run_unit_test_report") as units, \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(expected_code, verify_release.main(
                        [*options, "--json-report", str(report_path)]))
                units.assert_not_called()
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual("failed", report["status"])
                self.assertEqual(gate, report["failure"]["gate"])
                self.assertEqual("token=[REDACTED] gate failed", report["failure"]["message"])
                self.assertNotIn("do-not-store", json.dumps(report))

    def test_json_report_marks_interrupted_gate_and_returns_130(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(verify_release, "compile_python_files", side_effect=KeyboardInterrupt):
            report_path = Path(tmp) / "report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    130, verify_release.main(["--json-report", str(report_path)])
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual("failed", report["status"])
        self.assertEqual("KeyboardInterrupt", report["failure"]["type"])
        self.assertEqual("failed", report["gates"][0]["status"])

    def test_ci_shard_passes_finite_timeout_and_leaves_unsharded_default_unbounded(self):
        recorded = []

        def fake_report_command(label, command, cwd, **kwargs):
            recorded.append((label, command, kwargs))
            if "--test-report" in command:
                Path(command[command.index("--test-report") + 1]).write_text(
                    json.dumps({"test_ids": [f"test.{i}" for i in range(600)]}),
                    encoding="utf-8",
                )
                return 600
            return None

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(verify_release, "compile_python_files", return_value=None), \
             patch.object(verify_release, "run_report_command", side_effect=fake_report_command), \
             patch.object(verify_release, "run_api_suite", return_value={}), \
             contextlib.redirect_stdout(io.StringIO()):
            shard_report = Path(tmp) / "shard-report.json"
            self.assertEqual(
                0, verify_release.main(["--shard", "2/6", "--json-report", str(shard_report)])
            )
            shard_timeout = recorded[-1][2].get("timeout")
            self.assertIsInstance(shard_timeout, (int, float))
            self.assertNotIsInstance(shard_timeout, bool)
            self.assertTrue(math.isfinite(shard_timeout))
            self.assertGreater(shard_timeout, 0)
            self.assertEqual(verify_release.CI_UNIT_SHARD_TIMEOUT_SECONDS, shard_timeout)
            self.assertIn("shard 2/6", recorded[-1][0])

            recorded.clear()
            unsharded_report = Path(tmp) / "unsharded-report.json"
            self.assertEqual(
                0, verify_release.main(["--json-report", str(unsharded_report)])
            )
            unit_calls = [call for call in recorded if "--test-report" in call[1]]
            self.assertEqual(1, len(unit_calls))
            self.assertIsNone(unit_calls[0][2].get("timeout"))

        with patch.object(verify_release, "compile_python_files", return_value=None), \
             patch.object(verify_release, "run_report_command", return_value=None), \
             patch.object(local_unit_shards, "run_local_unit_tests",
                          return_value={"status": "passed", "tests_ran": 600}) as local_units, \
             patch.object(verify_release, "run_api_suite", return_value={}), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, verify_release.main(["--local-units", "--unit-workers", "0"]))
        self.assertIsNone(local_units.call_args.kwargs["timeout"])

    def test_shard_unit_gate_timeout_fails_with_shard_named_and_stops_process_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child_pid_file = root / "child.pid"
            grandchild_pid_file = root / "grandchild.pid"
            ready_file = root / "ready"
            finished_file = root / "finished"
            report_path = root / "report.json"
            grandchild_code = (
                "import pathlib, sys, time; "
                "pathlib.Path(sys.argv[1]).write_text('ready', encoding='utf-8'); "
                "time.sleep(15); "
                "pathlib.Path(sys.argv[2]).write_text('done', encoding='utf-8')"
            )
            child_code = (
                "import os, pathlib, subprocess, sys, time\n"
                "child_pid, gc_pid, ready, finished, gc_code = sys.argv[1:6]\n"
                "pathlib.Path(child_pid).write_text(str(os.getpid()), encoding='utf-8')\n"
                "gc = subprocess.Popen([sys.executable, '-c', gc_code, ready, finished], "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "pathlib.Path(gc_pid).write_text(str(gc.pid), encoding='utf-8')\n"
                "time.sleep(15)\n"
                "pathlib.Path(finished).write_text('child-done', encoding='utf-8')\n"
            )
            hanging_cmd = [
                sys.executable, "-c", child_code,
                str(child_pid_file), str(grandchild_pid_file),
                str(ready_file), str(finished_file), grandchild_code,
            ]
            real_run_report_command = verify_release.run_report_command

            def swap_unit_command(label, command, cwd, **kwargs):
                if "--test-report" in command:
                    command = hanging_cmd
                return real_run_report_command(label, command, cwd, **kwargs)

            started = time.monotonic()
            with patch.object(verify_release, "CI_UNIT_SHARD_TIMEOUT_SECONDS", 2.0, create=True), \
                 patch.object(verify_release, "run_report_command", side_effect=swap_unit_command), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()) as stderr:
                rc = verify_release.main(["--shard", "3/6", "--json-report", str(report_path)])
            elapsed = time.monotonic() - started

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(1, rc)
            self.assertLess(elapsed, 12.0)
            self.assertEqual("failed", report["status"])
            self.assertEqual("3/6", report["shard"])
            self.assertEqual("unit_tests", report["failure"]["gate"])
            self.assertEqual("TimeoutError", report["failure"]["type"])
            self.assertIn("shard 3/6", report["failure"]["message"])
            self.assertIn("timed out", report["failure"]["message"].lower())
            self.assertIn("shard 3/6", stderr.getvalue())
            self.assertIn("timed out", stderr.getvalue().lower())
            self.assertTrue(child_pid_file.exists(), "hanging child never started")
            self.assertTrue(grandchild_pid_file.exists(), "hanging grandchild never started")
            self.assertTrue(ready_file.exists(), "hanging grandchild never became ready before timeout")
            self.assertEqual("ready", ready_file.read_text(encoding="utf-8"))
            self.assertFalse(finished_file.exists(), "hanging child tree ran to completion instead of being killed")
            for pid_file in (child_pid_file, grandchild_pid_file):
                pid = int(pid_file.read_text(encoding="utf-8"))
                self.assertIsNone(
                    local_unit_shards.get_process_start_time(pid),
                    f"process {pid} ({pid_file.name}) remained live after timeout",
                )

    def test_run_command_timeout_stops_noisy_loop_and_rejects_invalid_timeout(self):
        for bad_timeout in (0, -1, float("nan"), float("inf"), True, False, "10"):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                verify_release.run_command("invalid", [sys.executable, "-c", "pass"], ".", timeout=bad_timeout)
        noisy = [
            sys.executable, "-c",
            "import time\nend = time.monotonic() + 5.0\n"
            "while time.monotonic() < end:\n    print('tick', flush=True)\n    time.sleep(0.01)",
        ]
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, r"noisy shard 4/6.*timed out"):
                verify_release.run_command("noisy shard 4/6", noisy, ".", timeout=0.3)
        self.assertLess(time.monotonic() - started, 8.0)

    def test_run_command_timeout_applies_to_post_loop_wait_after_stdout_closes(self):
        # The owner wrapper keeps stdout open until its child exits on Linux,
        # so use a stand-in whose stdout hits EOF immediately to reach the
        # post-loop `process.wait(timeout=...)` branch (#2441).
        class _EofMarkingStream:
            def __init__(self, on_eof):
                self._on_eof = on_eof

            def __iter__(self):
                self._on_eof()
                return iter(())

            def close(self):
                pass

        class _PostLoopHangingProcess:
            def __init__(self):
                self.saw_eof = False
                self.stdout = _EofMarkingStream(self._mark_eof)
                self.returncode = None
                self.wait_timeouts = []

            def _mark_eof(self):
                self.saw_eof = True

            def wait(self, timeout=None):
                self.wait_timeouts.append(timeout)
                if timeout is not None:
                    raise subprocess.TimeoutExpired(["stand-in"], timeout)
                time.sleep(0.05)
                self.returncode = 0
                return 0

        process = _PostLoopHangingProcess()

        def monotonic():
            return 100.2 if process.saw_eof else 100.0

        with patch.object(verify_release, "start_owned_subprocess", return_value=process), \
             patch.object(verify_release, "stop_process_group") as stop_mock, \
             patch.object(verify_release.time, "monotonic", side_effect=monotonic), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, r"post-loop shard 2/6.*timed out"):
                verify_release.run_command("post-loop shard 2/6", ["stand-in"], ".", timeout=0.5)
        self.assertEqual(1, len(process.wait_timeouts))
        self.assertIsNotNone(process.wait_timeouts[0])
        self.assertAlmostEqual(0.3, process.wait_timeouts[0], places=3)
        stop_mock.assert_called_once_with(process)




class UnexpectedGateFailureReportTests(unittest.TestCase):
    def test_unexpected_gate_exception_is_terminal_and_reported_with_redaction(self):
        for error in (TypeError('token=secret broken gate'), AttributeError('broken gate'),
                      KeyError('missing gate key'), SystemExit(0)):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as tmp:
                report_path = Path(tmp, 'report.json')
                with patch.object(verify_release, 'compile_python_files', side_effect=error), \
                     contextlib.redirect_stdout(io.StringIO()) as stdout, \
                     contextlib.redirect_stderr(io.StringIO()) as stderr:
                    rc = verify_release.main(['--json-report', str(report_path)])
                self.assertEqual(1, rc)
                report = json.loads(report_path.read_text())
                self.assertEqual('failed', report['status'])
                self.assertEqual('failed', report['gates'][0]['status'])
                self.assertEqual('compile_python', report['failure']['gate'])
                self.assertEqual(type(error).__name__, report['failure']['type'])
                self.assertNotIn('secret', json.dumps(report))
                self.assertIn('RELEASE VERIFICATION FAILED', stderr.getvalue())
                self.assertNotIn('RELEASE VERIFICATION PASSED', stdout.getvalue())

    def test_actual_api_json_loading_cannot_leave_failed_report_running(self):
        for summary, failure_message in (
                ([], None),
                ({'schema_version':1, 'mode':'quick', 'tests':[],
                  'counts':{'passed':0,'failed':0,'skipped':0,'total':0}}, None),
                ({'schema_version':1, 'mode':'quick',
                  'tests':[{'name':'t1', 'status':'passed', 'requires_full':False}],
                  'counts':{'passed':True,'failed':0,'skipped':0,'total':1}},
                 'nonnegative integers')):
            with self.subTest(summary=summary), tempfile.TemporaryDirectory() as tmp:
                report_path = Path(tmp, 'report.json')
                def command(_label, args, cwd, **kwargs):
                    if '--test-report' in args:
                        Path(args[args.index('--test-report')+1]).write_text(
                            json.dumps({'test_ids':[f'test.{i}' for i in range(600)]}))
                        return 600
                    if '--json-summary' in args:
                        Path(args[args.index('--json-summary')+1]).write_text(json.dumps(summary))
                with patch.object(verify_release, 'compile_python_files', return_value=None), \
                     patch.object(verify_release, 'run_command', side_effect=command), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(1, verify_release.main(['--json-report', str(report_path)]))
                report = json.loads(report_path.read_text())
                self.assertEqual('failed', report['status'])
                self.assertEqual('api_tests', report['failure']['gate'])
                self.assertEqual('failed', report['gates'][-1]['status'])
                if failure_message is not None:
                    self.assertEqual('ValueError', report['failure']['type'])
                    self.assertIn(failure_message, report['failure']['message'])


class ApiSummaryRecordTypeTests(unittest.TestCase):
    @staticmethod
    def _invalid_records():
        for name in (None, False, True, 0, 123, 1.5, '', [], ['fixture'], {}, {'fixture': 1}):
            yield 'name', name, 'test names'
        for status in (None, False, True, 0, 123, 1.5, '', 'unknown', [], ['passed'], {}, {'passed': 1}):
            yield 'status', status, 'invalid test status'

    def test_malformed_record_fields_raise_controlled_validation_errors(self):
        for full in (False, True):
            for field, value, message in self._invalid_records():
                for valid_status in ('passed', 'failed'):
                    with self.subTest(full=full, field=field, value=value, status=valid_status):
                        summary = ReleaseVerifierTests._api_summary(
                            'full' if full else 'quick', 'passed' if full else 'skipped')
                        summary['tests'][0]['status'] = valid_status
                        if valid_status == 'failed':
                            summary['counts']['passed'] -= 1
                            summary['counts']['failed'] += 1
                        summary['tests'][0][field] = value
                        summary = json.loads(json.dumps(summary))
                        with self.assertRaisesRegex(ValueError, message):
                            verify_release.validate_api_summary(summary, full)

    def test_unicode_identities_preserve_skip_and_failure_reporting(self):
        for full in (False, True):
            with self.subTest(full=full):
                summary = ReleaseVerifierTests._api_summary(
                    'full' if full else 'quick', 'passed' if full else 'skipped')
                summary['tests'][0]['name'] = 'fixture-雪'
                summary['tests'][1]['name'] = 'fixture-Ω'
                summary = json.loads(json.dumps(summary))
                self.assertEqual(summary['counts'], verify_release.validate_api_summary(summary, full))
                summary['tests'][0]['status'] = 'failed'
                summary['counts']['passed'] -= 1
                summary['counts']['failed'] += 1
                with self.assertRaisesRegex(ValueError, 'API suite reported failed tests: fixture-雪'):
                    verify_release.validate_api_summary(summary, full)

    def test_actual_json_loader_reports_invalid_fields_and_valid_failures(self):
        cases = list(self._invalid_records()) + [('status', 'failed', 'failed tests: fixture-雪')]
        for full in (False, True):
            for field, value, message in cases:
                with self.subTest(full=full, field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                    summary = ReleaseVerifierTests._api_summary(
                        'full' if full else 'quick', 'passed' if full else 'skipped')
                    summary['tests'][0]['name'] = 'fixture-雪'
                    summary['tests'][0][field] = value
                    if field == 'status' and value == 'failed':
                        summary['counts']['passed'] -= 1
                        summary['counts']['failed'] += 1
                    report_path = Path(tmp, 'report.json')

                    def command(_label, args, cwd, **kwargs):
                        if '--json-summary' in args:
                            Path(args[args.index('--json-summary') + 1]).write_text(
                                json.dumps(summary), encoding='utf-8')

                    options = ['--json-report', str(report_path)] + (['--full'] if full else [])
                    with patch.object(verify_release, 'compile_python_files', return_value=None), \
                         patch.object(verify_release, 'run_unit_test_report', return_value={
                             'tests_ran': 1, 'test_ids': ['fixture.unit']}), \
                         patch.object(verify_release, 'run_command', side_effect=command), \
                         contextlib.redirect_stdout(io.StringIO()) as stdout, \
                         contextlib.redirect_stderr(io.StringIO()) as stderr:
                        self.assertEqual(1, verify_release.main(options))
                    report = json.loads(report_path.read_text(encoding='utf-8'))
                    self.assertEqual('failed', report['status'])
                    self.assertEqual('api_tests', report['failure']['gate'])
                    self.assertEqual('ValueError', report['failure']['type'])
                    self.assertIn(message, report['failure']['message'])
                    self.assertEqual('failed', report['gates'][-1]['status'])
                    self.assertNotIn('result', report['gates'][-1])
                    self.assertIn('RELEASE VERIFICATION FAILED', stderr.getvalue())
                    self.assertNotIn('RELEASE VERIFICATION PASSED', stdout.getvalue())


class CompileArtifactIsolationTests(unittest.TestCase):
    def test_actual_bytecode_is_temporary_and_source_tree_is_unchanged(self):
        import marshal
        import py_compile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / 'readonly'
            repo.mkdir()
            files = []
            for name, value in (('a/same.py', 7), ('b/same.py', 9)):
                path = repo / name
                path.parent.mkdir()
                path.write_text(f'VALUE = {value}\n', encoding='utf-8')
                path.chmod(0o444)
                path.parent.chmod(0o555)
                files.append(path)
            before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob('*') if p.is_file()}
            compiler = py_compile.compile
            outputs = []
            def compile_to_temporary(source, *args, **kwargs):
                cfile = kwargs.get('cfile')
                self.assertIsNotNone(cfile, 'Compiler would write into the read-only source checkout')
                target = Path(cfile)
                self.assertNotIn(repo, target.parents)
                result = compiler(source, *args, **kwargs)
                namespace = {}
                exec(marshal.loads(target.read_bytes()[16:]), namespace)
                outputs.append((target, namespace['VALUE']))
                return result
            try:
                with patch.object(verify_release, 'get_python_paths', return_value=files), \
                     patch.object(verify_release.py_compile, 'compile', side_effect=compile_to_temporary):
                    verify_release.compile_python_files(repo)
                self.assertEqual([7, 9], [value for _, value in outputs])
                self.assertEqual(2, len({path for path, _ in outputs}))
                self.assertTrue(all(not path.exists() for path, _ in outputs))
                self.assertEqual(before, {p.relative_to(repo): p.read_bytes() for p in repo.rglob('*') if p.is_file()})
                self.assertFalse(any(repo.rglob('__pycache__')))
            finally:
                for path in files:
                    path.parent.chmod(0o755)
                    path.chmod(0o644)

    def test_compile_error_propagates_and_removes_temporary_bytecode(self):
        import py_compile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            good, bad = repo / 'good.py', repo / 'bad.py'
            good.write_text('VALUE = 7\n', encoding='utf-8')
            bad.write_text('def broken(\n', encoding='utf-8')
            compiler = py_compile.compile
            outputs = []
            def compile_file(source, *args, **kwargs):
                outputs.append(Path(kwargs['cfile']))
                return compiler(source, *args, **kwargs)
            with patch.object(verify_release, 'get_python_paths', return_value=[good,bad]), \
                 patch.object(verify_release.py_compile, 'compile', side_effect=compile_file):
                with self.assertRaises(py_compile.PyCompileError):
                    verify_release.compile_python_files(repo)
            self.assertEqual(2, len(outputs))
            self.assertTrue(all(not output.exists() for output in outputs))
            self.assertEqual({'good.py', 'bad.py'}, {path.name for path in repo.iterdir()})


if __name__ == "__main__":
    unittest.main()
