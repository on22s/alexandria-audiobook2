"""Verify CI workflow hygiene (#4069), scheduled Colab Python 3.13 job (#3689),
and explicit UTF-8 text I/O in locale-sensitive test modules (#4149).
"""

import ast
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from tests.test_qwen_readalong_workflow import (
    _get_tracked_files,
    _get_workflow_pull_request_paths,
    _matches_gha_paths,
    _matches_single_pattern,
)
from tests.test_support import get_isolated_git_environment
from tests.test_workflow_permissions import load_workflow_yaml
from tests.xplat_native import SUITES

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
SHA_PIN_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
CRON_FIVE_FIELDS_RE = re.compile(r"^\S+\s+\S+\s+\S+\s+\S+\s+\S+$")
CRON_FIELD_RANGES = (
    (0, 59),  # minute
    (0, 23),  # hour
    (1, 31),  # day of month
    (1, 12),  # month
    (0, 7),   # day of week
)
OWN_SCHEDULE_GUARD = "!(github.event_name == 'schedule' && github.workflow == 'tests')"
EXPECTED_COLAB_IF = (
    "github.event_name == 'schedule' && github.workflow == 'tests'"
    " && !inputs.linux_only && !inputs.python_version"
)


def _is_ascii_digits(token: str) -> bool:
    return bool(token) and token.isascii() and token.isdigit()


def _is_valid_cron_expression(expr: str) -> bool:
    if not CRON_FIVE_FIELDS_RE.fullmatch(expr):
        return False
    for field, (low, high) in zip(expr.split(), CRON_FIELD_RANGES, strict=True):
        for part in field.split(","):
            if "/" in part:
                base, step_raw = part.split("/", 1)
                if not _is_ascii_digits(step_raw) or int(step_raw) <= 0:
                    return False
            else:
                base = part
            if base == "*":
                continue
            if "-" in base:
                start_raw, end_raw = base.split("-", 1)
                if not (_is_ascii_digits(start_raw) and _is_ascii_digits(end_raw)):
                    return False
                start, end = int(start_raw), int(end_raw)
                if not (low <= start <= end <= high):
                    return False
            elif not _is_ascii_digits(base) or not (low <= int(base) <= high):
                return False
    return True


def _strip_gha_expr_wrapper(expr: str) -> str:
    stripped = expr.strip()
    if stripped.startswith("${{") and stripped.endswith("}}"):
        return stripped[3:-2].strip()
    return stripped


APT_RETRY_WORKFLOWS = (
    ("tests.yml", "unit", "Install system libraries (pydub)"),
    ("xplat-native.yml", "native", "Install FFmpeg on Linux"),
)
LOCALE_SENSITIVE_TESTS = (
    ROOT / "app" / "tests" / "test_batch_script_output_admission.py",
    ROOT / "app" / "tests" / "test_source_repair_publication.py",
)


def _load_workflow(name: str) -> dict:
    data = load_workflow_yaml((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssertionError(f"{name}: expected workflow mapping")
    return data


def _find_step(workflow: dict, job_name: str, step_name: str) -> dict:
    job = workflow["jobs"][job_name]
    for step in job.get("steps") or []:
        if isinstance(step, dict) and step.get("name") == step_name:
            return step
    raise AssertionError(f"step {step_name!r} not found in job {job_name!r}")


def _extract_apt_retry_loop(run_script: str) -> str:
    match = re.search(
        r"(?ms)^[ \t]*for attempt in 1 2 3; do\n.*?^[ \t]*done$",
        run_script,
    )
    if not match:
        raise AssertionError("apt retry loop not found in workflow step")
    return match.group(0)


def _run_apt_retry_loop(loop_source: str, fail_count: int) -> tuple[list[str], int]:
    """Execute the workflow's apt retry loop under stubbed sudo and sleep."""
    harness = (
        "set -euo pipefail\n"
        f"fail_limit={fail_count}\n"
        "calls=0\n"
        "sudo() {\n"
        "  if [ \"$1\" = \"apt-get\" ] && [ \"$2\" = \"update\" ]; then\n"
        "    calls=$((calls + 1))\n"
        "    if [ \"$calls\" -le \"$fail_limit\" ]; then\n"
        "      return 1\n"
        "    fi\n"
        "  fi\n"
        "  return 0\n"
        "}\n"
        "sleep() {\n"
        "  printf 'SLEEP:%s\\n' \"$1\"\n"
        "}\n"
        + loop_source
        + "\nprintf 'CALLS:%s\\n' \"$calls\"\n"
    )
    done = subprocess.run(
        ["bash", "-s"],
        input=harness,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    sleeps = [
        line.split(":", 1)[1]
        for line in done.stdout.splitlines()
        if line.startswith("SLEEP:")
    ]
    call_lines = [
        int(line.split(":", 1)[1])
        for line in done.stdout.splitlines()
        if line.startswith("CALLS:")
    ]
    if len(call_lines) != 1:
        raise AssertionError(f"unexpected call count output: {done.stdout!r}")
    return sleeps, call_lines[0]


def _get_positive_timeout(job: dict, label: str) -> float:
    raw = job.get("timeout-minutes")
    if isinstance(raw, str):
        try:
            value = float(raw)
        except ValueError as exc:
            raise AssertionError(f"{label}: non-numeric timeout-minutes {raw!r}") from exc
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = float(raw)
    else:
        raise AssertionError(f"{label}: missing or invalid timeout-minutes {raw!r}")
    if not math.isfinite(value) or value <= 0 or value > 60:
        raise AssertionError(f"{label}: timeout-minutes out of bounds: {value!r}")
    return value


def _get_unencoded_text_io_calls(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    missing: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in {"read_text", "write_text"}:
            continue
        encoding_kw = next((kw for kw in node.keywords if kw.arg == "encoding"), None)
        if encoding_kw is None:
            missing.append((node.lineno, func.attr))
            continue
        if (
            isinstance(encoding_kw.value, ast.Constant)
            and isinstance(encoding_kw.value.value, str)
            and encoding_kw.value.value.lower().replace("_", "-") in {"utf-8", "utf8"}
        ):
            continue
        missing.append((node.lineno, f"{func.attr}(non-utf8)"))
    return sorted(missing)


class TestEnvironmentImageTests(unittest.TestCase):
    def setUp(self):
        workflow = _load_workflow("test-env-image.yml")
        job = workflow["jobs"]["publish-test-env"]
        step = next(step for step in job["steps"] if step.get("id") == "envkey")
        self.env = job["env"]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.stage = self.root / "aa2-test-env-ctx"
        output = self.root / "output"
        environment = get_isolated_git_environment({
            **self.env, "RUNNER_TEMP": folder.name, "GITHUB_OUTPUT": str(output),
        })
        subprocess.run(["bash", "-s"], input=step["run"], cwd=ROOT, env=environment,
                       capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
        self.output = output.read_text(encoding="utf-8").strip()
        self.dockerfile = (self.stage / "Dockerfile").read_text(encoding="utf-8")

    def test_recipe_hash_and_context_include_both_preparation_inputs(self):
        self.assertEqual("6", self.env["ENV_RECIPE"])
        digest = hashlib.sha256(f"image={self.env['BASE_IMAGE']} recipe=6 torch=2.14.1+cpu\n".encode())
        requirements = ["app/requirements.txt", "app/requirements-test.txt"]
        requirements.extend(sorted(name for name in _get_tracked_files()
                                   if re.fullmatch(r"app/(constraints[^/]*|requirements-test-gradio)\.txt", name)))
        helpers = ["tools/prepare_librosa_cache.py", "app/subprocess_ownership.py"]
        for name in requirements + helpers:
            digest.update(f"== {name}\n".encode())
            content = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT,
                                              env=get_isolated_git_environment(), timeout=15)
            digest.update(content)
            if name in helpers:
                self.assertEqual(content, (self.stage / Path(name).name).read_bytes())
        self.assertEqual(f"env_key={digest.hexdigest()[:16]}", self.output)

    def test_build_warms_one_portable_template_without_a_shared_runtime_cache(self):
        docker = self.dockerfile.replace("\\\n", " ")
        self.assertNotRegex(docker, r"(?m)^ENV .*?\bNUMBA_CACHE_DIR\b")
        command = "/opt/aa2env/bin/python /tmp/prepare_librosa_cache.py"
        self.assertEqual(1, docker.count(command))
        run = next(line for line in docker.splitlines() if line.startswith("RUN ") and command in line)
        self.assertGreater(docker.index(run), docker.rindex("pip install"))
        before = docker[:docker.index(run)].splitlines()
        self.assertIn("ENV NUMBA_CPU_NAME=generic", before)
        self.assertIn("ENV AA2_NUMBA_CACHE_TEMPLATE=/opt/aa2env/numba-cache", before)
        for name in ("prepare_librosa_cache.py", "subprocess_ownership.py"):
            self.assertIn(f"--mount=type=bind,source={name},target=/tmp/{name}", run)
        self.assertIn('NUMBA_CACHE_DIR="$AA2_NUMBA_CACHE_TEMPLATE" ' + command, run)
        self.assertIn('SHELL ["/bin/bash", "-o", "pipefail", "-c"]', docker)
        # The installer reports failure in its output and still exits zero.
        script = run[run.index("mkdir "):].replace(command, "prepare")
        for case in ("existing", "warning", "nonzero", "no-index", "no-code", "success"):
            with self.subTest(case=case):
                cache = self.root / case
                if case == "existing":
                    cache.mkdir()
                probe = """
prepare() {
    if [ "$CASE" != no-index ]; then touch "$NUMBA_CACHE_DIR/pitch.nbi"; fi
    if [ "$CASE" != no-code ]; then touch "$NUMBA_CACHE_DIR/pitch.1.nbc"; fi
    if [ "$CASE" = warning ]; then echo 'The install continues.'; return 0; fi
    echo 'librosa is ready.'
    [ "$CASE" != nonzero ]
}
"""
                done = subprocess.run(["bash", "-o", "pipefail", "-s"], input=probe + script,
                                      env=dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(cache), CASE=case),
                                      text=True, capture_output=True, timeout=15)
                self.assertEqual(case == "success", done.returncode == 0, done.stderr)
                if case == "success":
                    for path in [cache, *cache.iterdir()]:
                        self.addCleanup(path.chmod, 0o700)
                        self.assertFalse(path.stat().st_mode & 0o222)

    def test_cache_build_leaves_no_compiled_helper_beside_the_bind_mounts(self):
        docker = self.dockerfile.replace("\\\n", " ")
        command = "/opt/aa2env/bin/python /tmp/prepare_librosa_cache.py"
        step = next(part for part in docker.split("&&") if command in part)
        settings = step[:step.index(command)]
        environment = {name: value for name, value in os.environ.items()
                       if name not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
        environment["AA2_NUMBA_CACHE_TEMPLATE"] = str(self.root / "cache")
        # Python compiles a helper that the script imports, as the build script does.
        for name, prefix, compiled in (("build", settings, False), ("control", "", True)):
            with self.subTest(name=name):
                folder = self.root / name
                folder.mkdir()
                (folder / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
                (folder / "main.py").write_text("import helper\nprint(helper.VALUE)\n", encoding="utf-8")
                output = subprocess.check_output(
                    ["bash", "-c", prefix + ' "$0" "$1"', sys.executable, str(folder / "main.py")],
                    env=environment, text=True, timeout=30)
                self.assertEqual("1", output.strip())
                self.assertEqual(compiled, (folder / "__pycache__").exists())


class CiWorkflowHygieneTests(unittest.TestCase):
    def test_external_tts_and_sound_assets_path_filters_match_tracked_files(self):
        tracked_files = _get_tracked_files()
        self.assertIn("gpu_stats.py", tracked_files)
        self.assertNotIn("app/gpu_stats.py", tracked_files)
        self.assertNotIn(".github/workflows/audio-pcm-decode.yml", tracked_files)

        trigger = _get_workflow_pull_request_paths(_load_workflow("xplat-native.yml"))
        for workflow_name, suite in SUITES.items():
            for pattern in suite["paths"]:
                self.assertIn(pattern, trigger)
                if pattern == f".github/workflows/{workflow_name}.yml":
                    self.assertNotIn(pattern, tracked_files)
                    continue
                with self.subTest(workflow=workflow_name, pattern=pattern):
                    target = pattern[1:] if pattern.startswith("!") else pattern
                    matches = [rel for rel in tracked_files if _matches_single_pattern(rel, target)]
                    self.assertTrue(
                        matches,
                        f"Pattern {pattern!r} in {workflow_name} matches zero tracked files.",
                    )

        ext_paths = SUITES["external-tts-lifetime"]["paths"]
        self.assertNotIn("app/gpu_stats.py", ext_paths)
        self.assertTrue(_matches_gha_paths("gpu_stats.py", ext_paths))

        sound_paths = SUITES["sound-assets"]["paths"]
        self.assertNotIn(".github/workflows/audio-pcm-decode.yml", sound_paths)

    def test_deptry_monthly_declares_timeouts_and_renders_unindented_issue_body(self):
        workflow = _load_workflow("deptry-monthly.yml")
        jobs = workflow["jobs"]
        self.assertEqual({"deptry", "report-failure"}, set(jobs))
        for job_name, job in jobs.items():
            with self.subTest(job=job_name):
                _get_positive_timeout(job, f"deptry-monthly.yml:{job_name}")

        step = _find_step(workflow, "report-failure", "Open or update the failure issue")
        run_script = step["run"]
        self.assertIsInstance(run_script, str)
        self.assertIn("printf -v body", run_script)

        # Execute the body construction verbatim in bash with a stubbed gh CLI
        # to verify the actual Markdown passed to `gh issue create --body`.
        body_probe = (
            "set -euo pipefail\n"
            "RUN_URL='https://github.com/example/repo/actions/runs/42'\n"
            "gh() {\n"
            "  if [ \"$1\" = \"issue\" ] && [ \"$2\" = \"list\" ]; then\n"
            "    return 0\n"
            "  fi\n"
            "  if [ \"$1\" = \"issue\" ] && [ \"$2\" = \"create\" ]; then\n"
            "    shift 2\n"
            "    while [ \"$#\" -gt 0 ]; do\n"
            "      if [ \"$1\" = \"--body\" ]; then\n"
            "        printf '%s' \"$2\"\n"
            "        return 0\n"
            "      fi\n"
            "      shift\n"
            "    done\n"
            "  fi\n"
            "  return 1\n"
            "}\n"
            + run_script
        )
        done = subprocess.run(
            ["bash", "-s"],
            input=body_probe,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=True,
        )
        body = done.stdout
        self.assertIn("https://github.com/example/repo/actions/runs/42", body)
        self.assertIn("tools/deptry/deptry.toml", body)
        self.assertIn(".github/workflows/deptry-monthly.yml", body)
        paragraphs = [line for line in body.splitlines() if line]
        self.assertEqual(3, len(paragraphs))
        for line in body.splitlines():
            self.assertEqual(line, line.lstrip(" \t"), f"indented Markdown line: {line!r}")

    def test_apt_retry_loops_skip_sleeping_after_final_failed_attempt(self):
        for workflow_name, job_name, step_name in APT_RETRY_WORKFLOWS:
            workflow = _load_workflow(workflow_name)
            step = _find_step(workflow, job_name, step_name)
            loop_source = _extract_apt_retry_loop(step["run"])
            with self.subTest(workflow=workflow_name, case="all_three_fail"):
                sleeps, calls = _run_apt_retry_loop(loop_source, fail_count=3)
                self.assertEqual(3, calls)
                self.assertEqual(["10", "20"], sleeps)
            with self.subTest(workflow=workflow_name, case="recover_on_second"):
                sleeps, calls = _run_apt_retry_loop(loop_source, fail_count=1)
                self.assertEqual(2, calls)
                self.assertEqual(["10"], sleeps)
            with self.subTest(workflow=workflow_name, case="pass_on_first"):
                sleeps, calls = _run_apt_retry_loop(loop_source, fail_count=0)
                self.assertEqual(1, calls)
                self.assertEqual([], sleeps)

    def test_colab_python_313_job_is_scheduled_non_blocking_and_sha_pinned(self):
        workflow = _load_workflow("tests.yml")
        triggers = workflow["on"]
        self.assertIsInstance(triggers, dict)
        schedules = triggers.get("schedule")
        self.assertIsInstance(schedules, list)
        self.assertTrue(schedules)
        for entry in schedules:
            self.assertIsInstance(entry, dict)
            cron = entry.get("cron", "")
            self.assertTrue(_is_valid_cron_expression(cron), f"invalid cron expression: {cron!r}")

        jobs = workflow["jobs"]
        self.assertIn("colab-python-313", jobs)
        self.assertNotIn("colab-python-313", jobs["test"]["needs"])

        job = jobs["colab-python-313"]
        self.assertEqual("ubuntu-24.04", job.get("runs-on"))
        _get_positive_timeout(job, "tests.yml:colab-python-313")
        self.assertNotIn("permissions", job)
        self.assertNotIn("continue-on-error", job)

        self.assertEqual(EXPECTED_COLAB_IF, _strip_gha_expr_wrapper(job.get("if", "")))

        run_suite = "!cancelled() && needs.same-tree.outputs.skip != 'true'"
        expected_other_ifs = {
            "unit": f"{run_suite} && {OWN_SCHEDULE_GUARD}",
            "derived-files": f"{run_suite} && {OWN_SCHEDULE_GUARD}",
            "test": f"always() && {OWN_SCHEDULE_GUARD}",
            "windows-owner": f"{run_suite} && !inputs.linux_only && {OWN_SCHEDULE_GUARD}",
            "windows-portability": f"{run_suite} && !inputs.linux_only && {OWN_SCHEDULE_GUARD}",
        }
        for other_name, expected_if in expected_other_ifs.items():
            with self.subTest(other_job=other_name):
                self.assertEqual(
                    expected_if,
                    _strip_gha_expr_wrapper(jobs[other_name].get("if", "")),
                    f"{other_name} must skip tests.yml's own schedule without breaking callers",
                )

        steps = job.get("steps") or []
        uses_steps = [step for step in steps if isinstance(step, dict) and "uses" in step]
        self.assertGreaterEqual(len(uses_steps), 2)
        for step in uses_steps:
            with self.subTest(uses=step["uses"]):
                self.assertRegex(step["uses"], SHA_PIN_RE)

        checkout = next(step for step in uses_steps if step["uses"].startswith("actions/checkout@"))
        self.assertEqual("false", str(checkout.get("with", {}).get("persist-credentials", "")).lower())

        setup_py = next(step for step in uses_steps if step["uses"].startswith("actions/setup-python@"))
        setup_with = setup_py.get("with") or {}
        self.assertNotIn("python-version", setup_with)
        self.assertEqual("${{ runner.temp }}/colab-python-version", setup_with.get("python-version-file"))
        setup_uv = next(step for step in uses_steps if step["uses"].startswith("astral-sh/setup-uv@"))
        self.assertEqual("true", setup_uv["with"]["enable-cache"])
        self.assertEqual("app/requirements.txt", setup_uv["with"]["cache-dependency-glob"])

        write_step = _find_step(workflow, "colab-python-313", "Write Colab Python 3.13 version file")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["bash", "-s"],
                input=write_step["run"],
                env={**os.environ, "RUNNER_TEMP": tmp},
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=True,
            )
            self.assertEqual("3.13", (Path(tmp) / "colab-python-version").read_text(encoding="utf-8").strip())

        combined_runs = "\n".join(
            line
            for step in steps
            if isinstance(step, dict) and isinstance(step.get("run"), str)
            for line in step["run"].splitlines()
            if not line.lstrip().startswith("#")
        )
        self.assertIn("sys.version_info[:2] == (3, 13)", combined_runs)
        self.assertIn("'torch==2.14.1+cpu' 'torchaudio==2.11.0+cpu'", combined_runs)
        self.assertIn("uv pip install --system -r requirements.txt", combined_runs)
        self.assertIn("uv pip install --system -r requirements-test.txt", combined_runs)
        self.assertIn("uv pip install --system --no-deps qwen-tts==0.1.1", combined_runs)
        self.assertNotIn("requirements-test-gradio.txt", combined_runs)
        self.assertIn("tests.test_colab_installation", combined_runs)
        self.assertIn("tests.test_colab_ollama", combined_runs)
        self.assertIn("tests.test_config_schema_boundary", combined_runs)
        self.assertIn("_get_field_adapter(TTSConfig, 'parallel_workers').validate_python(8)", combined_runs)

    def test_modified_workflow_bash_run_blocks_pass_bash_syntax_check(self):
        checked = 0
        for workflow_name in (
            "deptry-monthly.yml",
            "xplat-native.yml",
            "tests.yml",
            "pr-cache-cleanup.yml",
        ):
            workflow = _load_workflow(workflow_name)
            for job_name, job in (workflow.get("jobs") or {}).items():
                runs_on = str(job.get("runs-on", ""))
                if "windows" in runs_on.lower():
                    continue
                for index, step in enumerate(job.get("steps") or []):
                    if not isinstance(step, dict) or not isinstance(step.get("run"), str):
                        continue
                    shell = str(step.get("shell", ""))
                    if shell == "python -I {0}":
                        compile(step["run"], workflow_name, "exec")
                        continue
                    if shell.lower() in {"pwsh", "powershell", "cmd"}:
                        continue
                    step_if = str(step.get("if", ""))
                    if "runner.os == 'Windows'" in step_if:
                        continue
                    # Replace GitHub Actions expressions with benign bash tokens
                    # so `bash -n` validates the shell structure cleanly.
                    sanitized = re.sub(r"\$\{\{[^}]*\}\}", "GHA_EXPR", step["run"])
                    with self.subTest(workflow=workflow_name, job=job_name, step=step.get("name", index)):
                        done = subprocess.run(
                            ["bash", "-n"],
                            input=sanitized,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            timeout=15,
                            check=False,
                        )
                        self.assertEqual(0, done.returncode, done.stderr)
                        checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_cron_validator_rejects_out_of_range_and_malformed_expressions(self):
        for valid in ("37 7 * * 0", "0 8 * * 1-5", "*/15 0-23 1,15 1-12 0,6"):
            with self.subTest(valid=valid):
                self.assertTrue(_is_valid_cron_expression(valid))
        for invalid in (
            "99 99 * * *",
            "60 7 * * 0",
            "37 24 * * 0",
            "37 7 0 * 0",
            "37 7 * 13 0",
            "37 7 * * 8",
            "37 7 * * 0/0",
            "37 7 5-2 * 0",
            "37 7 * *",
            "² 7 * * 0",
        ):
            with self.subTest(invalid=invalid):
                self.assertFalse(_is_valid_cron_expression(invalid))

    def test_locale_sensitive_test_modules_pass_explicit_utf8_encoding(self):
        for path in LOCALE_SENSITIVE_TESTS:
            with self.subTest(file=path.name):
                self.assertEqual([], _get_unencoded_text_io_calls(path))


if __name__ == "__main__":
    unittest.main()
