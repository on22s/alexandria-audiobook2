"""Structural and security assertions for .github/workflows/docker-smoke.yml (#3716)."""
from pathlib import Path
import re
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = ROOT / ".github/workflows/docker-smoke.yml"
DEPTRY_WORKFLOW_PATH = ROOT / ".github/workflows/deptry-monthly.yml"
DOCKERFILE_PATH = ROOT / "Dockerfile"

_SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
_EXPRESSION_RE = re.compile(r"\$\{\{.*?\}\}", re.DOTALL)
_SECRET_OR_TOKEN_RE = re.compile(r"\b(?:secrets\.|github\.token|GITHUB_TOKEN)\b")
_EVENT_EXPR_RE = re.compile(r"\bgithub\.event\.")
_GPU_FLAG_RE = re.compile(r"(?<!\S)(?:--gpus(?:=|\s)|--device(?:=|\s)\S*(?:nvidia|kfd|dri))")
_PORT_MAPPING_RE = re.compile(r"-p\s+[\"']?([^\s\"']+)[\"']?")


def get_shell_commands(script: str) -> list[str]:
    """Return non-comment shell lines with backslash continuations collapsed."""
    logical_lines: list[str] = []
    pending = ""
    for raw_line in script.splitlines():
        stripped = raw_line.strip()
        if not pending and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1].rstrip() + " "
        else:
            logical_lines.append((pending + stripped).strip())
            pending = ""
    if pending:
        logical_lines.append(pending.strip())
    return logical_lines


def is_valid_monthly_cron(expr: str) -> bool:
    """Return True iff ``expr`` is a 5-field monthly cron (day 1..28, every month/weekday)."""
    fields = expr.split()
    if len(fields) != 5:
        return False
    minute, hour, day_of_month, month, day_of_week = fields
    if not (minute.isdigit() and hour.isdigit() and day_of_month.isdigit()):
        return False
    return (
        0 <= int(minute) <= 59
        and 0 <= int(hour) <= 23
        and 1 <= int(day_of_month) <= 28
        and month == "*"
        and day_of_week == "*"
    )


def get_dockerfile_exposed_port(dockerfile_text: str) -> str:
    """Return the first EXPOSE port declared in ``dockerfile_text``."""
    match = re.search(r"(?m)^EXPOSE\s+(\d+)\s*$", dockerfile_text)
    if not match:
        raise AssertionError("Dockerfile does not declare EXPOSE <port>")
    return match.group(1)


def get_workflow_problems(workflow_text: str, *, expected_port: str = "4200") -> list[str]:
    """Return a list of structural, operational, or security defects in ``workflow_text``."""
    problems: list[str] = []

    try:
        raw = yaml.load(workflow_text, Loader=yaml.BaseLoader)
        typed = yaml.safe_load(workflow_text)
    except yaml.YAMLError as error:
        return [f"invalid YAML: {error}"]

    if not isinstance(raw, dict) or not isinstance(typed, dict):
        return ["workflow root must be a YAML mapping"]

    if "continue-on-error" in workflow_text:
        problems.append("workflow must not use continue-on-error")

    if _SECRET_OR_TOKEN_RE.search(workflow_text):
        problems.append("workflow must not reference secrets or GITHUB_TOKEN")

    if _EVENT_EXPR_RE.search(workflow_text):
        problems.append("workflow must not reference github.event.* payloads")

    triggers = raw.get("on")
    if not isinstance(triggers, dict):
        problems.append("top-level on: mapping is required")
    else:
        if set(triggers) != {"schedule", "workflow_dispatch"}:
            problems.append(
                f"triggers must be exactly schedule and workflow_dispatch, got {sorted(triggers)}"
            )
        schedule = triggers.get("schedule")
        if not isinstance(schedule, list) or len(schedule) != 1:
            problems.append("schedule must contain exactly one monthly cron entry")
        else:
            cron = schedule[0].get("cron") if isinstance(schedule[0], dict) else None
            if not isinstance(cron, str) or not is_valid_monthly_cron(cron):
                problems.append(f"schedule cron must be a monthly 5-field expression (day 1-28), got {cron!r}")

    if raw.get("permissions") != {"contents": "read"}:
        problems.append(f"top-level permissions must be contents: read only, got {raw.get('permissions')!r}")

    concurrency = raw.get("concurrency")
    if not isinstance(concurrency, dict):
        problems.append("top-level concurrency mapping is required")
    else:
        group = concurrency.get("group", "")
        if not isinstance(group, str) or "github.ref" not in group:
            problems.append("concurrency.group must scope to github.ref")
        if concurrency.get("cancel-in-progress") != "false":
            problems.append("concurrency.cancel-in-progress must be false for monthly/manual smoke runs")

    jobs = raw.get("jobs")
    if not isinstance(jobs, dict) or len(jobs) != 1:
        problems.append("workflow must define exactly one job")
        return problems

    job_id, job = next(iter(jobs.items()))
    typed_job = typed["jobs"][job_id]
    if not isinstance(job, dict) or not isinstance(typed_job, dict):
        return [*problems, f"job {job_id!r} must be a mapping"]

    if "permissions" in job:
        problems.append("job must not override minimal top-level permissions")

    if job.get("runs-on") != "ubuntu-24.04":
        problems.append(f"job runs-on must be pinned to ubuntu-24.04, got {job.get('runs-on')!r}")

    timeout = typed_job.get("timeout-minutes")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not (10 <= timeout <= 60):
        problems.append(f"job timeout-minutes must be an integer between 10 and 60, got {timeout!r}")

    defaults = job.get("defaults")
    shell = defaults.get("run", {}).get("shell") if isinstance(defaults, dict) else None
    if shell != "bash":
        problems.append(f"job defaults.run.shell must be bash, got {shell!r}")

    job_env = job.get("env")
    if not isinstance(job_env, dict):
        problems.append("job env must define IMAGE_NAME, CONTAINER_NAME, and HOST_PORT")
    else:
        for key in ("IMAGE_NAME", "CONTAINER_NAME", "HOST_PORT"):
            value = job_env.get(key)
            if not isinstance(value, str) or not value or _EXPRESSION_RE.search(value):
                problems.append(f"job env {key} must be a non-empty static value")

    steps = job.get("steps")
    if not isinstance(steps, list) or not steps:
        return [*problems, "job must define steps"]

    checkout_steps = [step for step in steps if isinstance(step, dict) and "uses" in step]
    if len(checkout_steps) != 1:
        problems.append(f"expected exactly one external action (checkout), got {len(checkout_steps)}")
    for step in checkout_steps:
        uses = step.get("uses", "")
        if not isinstance(uses, str) or not _SHA_PIN_RE.match(uses):
            problems.append(f"action must be pinned to a 40-char commit SHA: {uses!r}")
        if isinstance(uses, str) and uses.startswith("actions/checkout@"):
            step_with = step.get("with") or {}
            if not isinstance(step_with, dict) or step_with.get("persist-credentials") != "false":
                problems.append("actions/checkout must set persist-credentials: false")
            if isinstance(step_with, dict) and "ref" in step_with:
                problems.append("actions/checkout must not override ref")

    if not (isinstance(steps[0], dict) and str(steps[0].get("uses", "")).startswith("actions/checkout@")):
        problems.append("first step must be actions/checkout")

    run_steps = [(idx, step) for idx, step in enumerate(steps) if isinstance(step, dict) and "run" in step]
    for idx, step in run_steps:
        script = step["run"]
        if not isinstance(script, str):
            problems.append(f"step {idx} run block must be a string")
            continue
        if _EXPRESSION_RE.search(script):
            problems.append(f"step {idx} ({step.get('name')}) must not interpolate ${{{{ ... }}}} inside run:")
        if "set -euo pipefail" not in script:
            problems.append(f"step {idx} ({step.get('name')}) must enable set -euo pipefail")

    disk_idx = build_idx = run_idx = logs_idx = cleanup_idx = None
    for idx, step in run_steps:
        script = step["run"]
        commands = get_shell_commands(script)
        step_if = step.get("if")
        if "df -h /" in commands and step_if is None and disk_idx is None:
            disk_idx = idx
            if not re.search(r"(?m)^df -h /$", script):
                problems.append("disk-space step must run df -h / unconditionally")
            if not any("df -Pk /" in cmd for cmd in commands) or "Insufficient free disk space" not in script:
                problems.append("disk-space step must check available GiB on / and fail when below floor")
            if any("sudo rm -rf" in cmd for cmd in commands) and "GITHUB_ACTIONS" not in script:
                problems.append("disk-space cleanup must be guarded by GITHUB_ACTIONS")
        build_cmds = [cmd for cmd in commands if cmd.startswith("docker build ")]
        if build_cmds:
            build_idx = idx
            build_cmd = build_cmds[0]
            if "--pull" not in build_cmd or "--no-cache" not in build_cmd:
                problems.append("docker build must use --pull and --no-cache")
            if "-f Dockerfile" not in build_cmd or '"${IMAGE_NAME}" .' not in build_cmd:
                problems.append("docker build must target Dockerfile in repo root with IMAGE_NAME")
        run_cmds = [cmd for cmd in commands if cmd.startswith("docker run ")]
        if run_cmds:
            run_idx = idx
            run_cmd = run_cmds[0]
            if _GPU_FLAG_RE.search(run_cmd):
                problems.append("docker run must be CPU-only with no GPU or device flags")
            if re.search(r"(?<!\S)--rm(?!\S)", run_cmd):
                problems.append("docker run must omit --rm so failure logs can be inspected")
            if "--init" not in run_cmd or not re.search(r"(?<!\S)-d(?!\S)", run_cmd):
                problems.append("docker run must start detached with --init")
            for env_var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
                if f'{env_var}=""' not in run_cmd:
                    problems.append(f"docker run must mask {env_var} empty for CPU-only execution")
            port_matches = _PORT_MAPPING_RE.findall(run_cmd)
            expected_mapping = f"127.0.0.1:${{HOST_PORT}}:{expected_port}"
            if port_matches != [expected_mapping]:
                problems.append(
                    f"docker run must bind loopback port {expected_mapping!r}, got {port_matches!r}"
                )
            if not any("http://127.0.0.1:${HOST_PORT}/" in cmd for cmd in commands):
                problems.append("smoke poll must request GET / over 127.0.0.1")
            if not any('if [ "${status}" = "200" ]' in cmd for cmd in commands):
                problems.append("smoke poll must assert HTTP 200")
            if not any("docker inspect --format '{{.State.Status}}'" in cmd for cmd in commands):
                problems.append("smoke poll must fail fast if the container stops early")
            if not any(cmd.startswith("trap 'rm -f") for cmd in commands):
                problems.append("smoke poll must clean up its temporary response body file via trap")
            attempts_match = re.search(r"(?m)^max_attempts=(\d+)$", "\n".join(commands))
            sleep_match = re.search(r"(?m)^sleep_seconds=(\d+)$", "\n".join(commands))
            if not attempts_match or not sleep_match:
                problems.append("smoke poll must declare integer max_attempts and sleep_seconds")
            elif int(attempts_match.group(1)) * int(sleep_match.group(1)) < 300:
                problems.append("smoke poll budget must be at least 300 seconds for cold librosa cache warmup")
        if any("docker logs" in cmd for cmd in commands):
            logs_idx = idx
            if step_if != "failure()":
                problems.append(f"log dump step must use if: failure(), got {step_if!r}")
            if not any("docker container inspect" in cmd for cmd in commands):
                problems.append("log dump step must guard against missing container")
        if any("docker rm -f" in cmd for cmd in commands) and any("docker image rm -f" in cmd for cmd in commands):
            cleanup_idx = idx
            if step_if != "always()":
                problems.append(f"cleanup step must use if: always(), got {step_if!r}")

    missing_steps = [
        label
        for label, idx in (
            ("disk check", disk_idx),
            ("docker build", build_idx),
            ("docker run + GET / poll", run_idx),
            ("failure log dump", logs_idx),
            ("always() cleanup", cleanup_idx),
        )
        if idx is None
    ]
    if missing_steps:
        problems.append(f"missing required steps: {', '.join(missing_steps)}")
    else:
        order = [disk_idx, build_idx, run_idx, logs_idx, cleanup_idx]
        if order != sorted(order) or len(set(order)) != len(order):
            problems.append(f"steps must run in order disk -> build -> run -> logs -> cleanup, got {order}")
        if cleanup_idx != len(steps) - 1:
            problems.append("cleanup step must be the final step in the job")

    return problems


class DockerSmokeWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow_text = WORKFLOW_PATH.read_text(encoding="utf-8")
        self.dockerfile_text = DOCKERFILE_PATH.read_text(encoding="utf-8")
        self.exposed_port = get_dockerfile_exposed_port(self.dockerfile_text)

    def test_workflow_satisfies_every_structural_and_security_invariant(self):
        self.assertEqual(
            [],
            get_workflow_problems(self.workflow_text, expected_port=self.exposed_port),
        )

    def test_checkout_sha_matches_repo_pinned_monthly_workflow(self):
        smoke_uses = yaml.load(self.workflow_text, Loader=yaml.BaseLoader)["jobs"]["docker-smoke"]["steps"][0]["uses"]
        deptry_steps = yaml.load(
            DEPTRY_WORKFLOW_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader
        )["jobs"]["deptry"]["steps"]
        deptry_checkout = next(
            step["uses"] for step in deptry_steps if step.get("uses", "").startswith("actions/checkout@")
        )
        self.assertEqual(deptry_checkout, smoke_uses)

    def test_monthly_cron_validator_accepts_monthly_and_rejects_other_cadences(self):
        for valid in ("37 9 5 * *", "0 0 1 * *", "59 23 28 * *"):
            with self.subTest(valid=valid):
                self.assertTrue(is_valid_monthly_cron(valid))
        for invalid in (
            "17 6 * * *",       # daily
            "17 9 * * 1",       # weekly
            "0 8 29 * *",       # skips February in non-leap years
            "0 8 31 * *",       # skips 30-day months
            "60 9 5 * *",       # minute out of range
            "37 24 5 * *",      # hour out of range
            "37 9 0 * *",       # day 0 invalid
            "37 9 5 1 *",       # yearly, not monthly
            "37 9 5 * 1",       # day-of-week filter
            "37 9 5 *",         # wrong field count
            "*/15 9 5 * *",     # non-fixed minute
        ):
            with self.subTest(invalid=invalid):
                self.assertFalse(is_valid_monthly_cron(invalid))

    def test_poll_loop_avoids_sleeping_after_the_final_attempt(self):
        data = yaml.load(self.workflow_text, Loader=yaml.BaseLoader)
        run_step = next(
            step["run"] for step in data["jobs"]["docker-smoke"]["steps"] if "docker run" in step.get("run", "")
        )
        self.assertRegex(
            run_step,
            r'(?m)^\s*if \[ "\$\{attempt\}" -lt "\$\{max_attempts\}" \]; then\n\s*sleep "\$\{sleep_seconds\}"\n\s*fi$',
        )
        self.assertNotIn('|| echo "000"', run_step)

    def test_validator_rejects_broken_or_insecure_workflow_mutations(self):
        # Validate the instrument itself (Rule 12 / Rule 21): each single defect must fail.
        mutations = [
            ("non_monthly_cron", "37 9 5 * *", "17 6 * * *"),
            ("pull_request_target", "  workflow_dispatch:", "  workflow_dispatch:\n  pull_request_target:"),
            ("write_permissions", "  contents: read", "  contents: write"),
            ("job_permissions", "    runs-on: ubuntu-24.04", "    runs-on: ubuntu-24.04\n    permissions:\n      issues: write"),
            ("cancel_in_progress", "  cancel-in-progress: false", "  cancel-in-progress: true"),
            ("floating_runner", "    runs-on: ubuntu-24.04", "    runs-on: ubuntu-latest"),
            ("missing_timeout", "    timeout-minutes: 45\n", ""),
            ("unpinned_checkout", "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803 # v6.1.0", "actions/checkout@v6"),
            ("persist_credentials_true", "          persist-credentials: false", "          persist-credentials: true"),
            ("checkout_ref_override", "          persist-credentials: false", "          persist-credentials: false\n          ref: main"),
            ("continue_on_error", "      - name: Build Docker image", "      - name: Build Docker image\n        continue-on-error: true"),
            ("run_expression_injection", 'echo "=== Initial disk space ==="', 'echo "${{ github.ref }}"'),
            ("event_payload_ref", 'echo "=== Initial disk space ==="', 'echo "${{ github.event.inputs.tag }}"'),
            ("secret_reference", 'echo "=== Initial disk space ==="', 'echo "${{ secrets.GITHUB_TOKEN }}"'),
            ("gpu_flag_added", "            --init \\", "            --init \\\n            --gpus all \\"),
            ("rm_flag_hides_logs", "            --init \\", "            --init \\\n            --rm \\"),
            ("public_port_bind", '-p "127.0.0.1:${HOST_PORT}:4200"', '-p "${HOST_PORT}:4200"'),
            ("wrong_container_port", '-p "127.0.0.1:${HOST_PORT}:4200"', '-p "127.0.0.1:${HOST_PORT}:8000"'),
            ("missing_disk_check", "          df -h /\n", ""),
            ("unguarded_sdk_cleanup", '&& [ "${GITHUB_ACTIONS:-}" = "true" ] ', ""),
            ("logs_not_on_failure", "        if: failure()", "        if: success()"),
            ("cleanup_not_always", "        if: always()", "        if: success()"),
            ("missing_image_cleanup", '          docker image rm -f "${IMAGE_NAME}" >/dev/null 2>&1 || true\n', ""),
            ("commented_out_build", '          docker build --pull', '          # docker build --pull'),
            ("commented_out_logs", '            docker logs --timestamps', '            # docker logs --timestamps'),
            ("short_poll_budget", "          max_attempts=150", "          max_attempts=60"),
        ]
        for label, old, new in mutations:
            with self.subTest(mutation=label):
                self.assertIn(old, self.workflow_text)
                mutated = self.workflow_text.replace(old, new, 1)
                self.assertNotEqual(self.workflow_text, mutated)
                problems = get_workflow_problems(mutated, expected_port=self.exposed_port)
                self.assertTrue(problems, f"validator missed mutation: {label}")


if __name__ == "__main__":
    unittest.main()
