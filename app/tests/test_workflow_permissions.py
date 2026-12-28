"""Every GitHub Actions workflow declares explicit GITHUB_TOKEN permissions."""

from pathlib import Path
import re
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
VALID_PERMISSION_LEVELS = frozenset({"read", "write", "none"})
SCOPE_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")
EXPECTED_TESTS_JOBS = frozenset({
    "unit",
    "derived-files",
    "test",
    "windows-owner",
    "windows-portability",
})


class _StrictBaseLoader(yaml.BaseLoader):
    """BaseLoader that rejects duplicate mapping keys and avoids YAML 1.1 bool coercion."""


def _construct_unique_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictBaseLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_workflow_yaml(text: str) -> object:
    """Parse workflow YAML without implicit YAML 1.1 scalar coercion or duplicate keys."""
    return yaml.load(text, Loader=_StrictBaseLoader)


def get_permission_block_errors(permissions: object, location: str) -> list[str]:
    """Return validation errors for one GitHub Actions ``permissions:`` value."""
    if isinstance(permissions, str):
        if permissions == "read-all":
            return []
        if permissions == "write-all":
            return [f"{location}: 'write-all' is disallowed; declare least-privilege scopes"]
        return [f"{location}: invalid permissions shorthand {permissions!r}"]
    if not isinstance(permissions, dict):
        return [f"{location}: permissions must be a mapping or 'read-all', got {type(permissions).__name__}"]
    errors: list[str] = []
    for scope, level in permissions.items():
        if not isinstance(scope, str) or not SCOPE_NAME_RE.fullmatch(scope):
            errors.append(f"{location}: invalid permission scope {scope!r}")
        if not isinstance(level, str) or level not in VALID_PERMISSION_LEVELS:
            errors.append(f"{location}: scope {scope!r} has invalid level {level!r}")
    return errors


def get_workflow_permission_errors(workflow: object, name: str) -> list[str]:
    """Return errors when a workflow omits explicit permissions or uses invalid scopes."""
    if not isinstance(workflow, dict):
        return [f"{name}: workflow root must be a mapping"]
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        return [f"{name}: workflow must define at least one job"]

    errors: list[str] = []
    has_top_level = "permissions" in workflow
    if has_top_level:
        errors.extend(get_permission_block_errors(workflow["permissions"], f"{name} (top-level)"))

    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            errors.append(f"{name}: job {job_name!r} must be a mapping")
            continue
        if "permissions" in job:
            errors.extend(get_permission_block_errors(job["permissions"], f"{name} (job {job_name})"))
        elif not has_top_level:
            errors.append(f"{name}: job {job_name!r} inherits default permissions (missing top-level and job permissions)")
    return errors


def get_effective_job_permissions(workflow: dict, job: dict) -> object:
    """Return the permissions block governing one job."""
    if "permissions" in job:
        return job["permissions"]
    return workflow.get("permissions")


class WorkflowPermissionsTests(unittest.TestCase):
    def _workflow_paths(self) -> list[Path]:
        return sorted(
            path for path in WORKFLOWS_DIR.iterdir()
            if path.is_file() and path.suffix in {".yml", ".yaml"}
        )

    def test_every_workflow_declares_explicit_permissions(self):
        paths = self._workflow_paths()
        self.assertTrue(paths)
        self.assertIn("tests.yml", {path.name for path in paths})
        for path in paths:
            with self.subTest(workflow=path.name):
                workflow = load_workflow_yaml(path.read_text(encoding="utf-8"))
                self.assertEqual([], get_workflow_permission_errors(workflow, path.name))

    def test_tests_workflow_and_callers_use_only_contents_read(self):
        tests_path = WORKFLOWS_DIR / "tests.yml"
        workflow = load_workflow_yaml(tests_path.read_text(encoding="utf-8"))
        self.assertIsInstance(workflow, dict)
        self.assertEqual({"contents": "read"}, workflow.get("permissions"))
        jobs = workflow.get("jobs", {})
        self.assertLessEqual(EXPECTED_TESTS_JOBS, set(jobs))
        for job_name, job in jobs.items():
            with self.subTest(job=job_name):
                self.assertNotIn("permissions", job)

        callers: set[str] = set()
        for path in self._workflow_paths():
            if path.name == "tests.yml":
                continue
            caller = load_workflow_yaml(path.read_text(encoding="utf-8"))
            if not isinstance(caller, dict):
                continue
            for job_name, job in (caller.get("jobs") or {}).items():
                if not isinstance(job, dict):
                    continue
                uses = job.get("uses")
                if isinstance(uses, str) and uses.strip().split("@", 1)[0].endswith("/.github/workflows/tests.yml"):
                    callers.add(path.name)
                    with self.subTest(caller=path.name, job=job_name):
                        self.assertEqual({"contents": "read"}, get_effective_job_permissions(caller, job))
        self.assertLessEqual({"oldest-python.yml", "rolling-ubuntu.yml"}, callers)

    def test_uv_installs_use_a_pinned_action_before_the_first_install(self):
        installs = set()
        for path in self._workflow_paths():
            source = path.read_text(encoding="utf-8")
            if path.name != "bandit.yml":
                for line in source.splitlines():
                    if re.match(r"^\s+(?:- )?uses: (?!\./)", line):
                        self.assertRegex(line, r"@([0-9a-f]{40}) # v\d+\.\d+\.\d+$", path.name)
            for name, job in load_workflow_yaml(source)["jobs"].items():
                steps = job.get("steps", [])
                commands = [i for i, step in enumerate(steps) if "uv pip install " in step.get("run", "")]
                if not commands:
                    continue
                with self.subTest(workflow=path.name, job=name):
                    installs.add((path.name, name))
                    setups = [i for i, step in enumerate(steps)
                              if step.get("uses", "").startswith("astral-sh/setup-uv@")]
                    self.assertEqual(1, len(setups))
                    self.assertLess(setups[0], min(commands))
                    options = steps[setups[0]]["with"]
                    self.assertEqual("latest-known", options["version"])
                    self.assertEqual("true", options["require-checksums"])
        self.assertLessEqual({("tests.yml", name) for name in
                              ("unit", "windows-owner", "windows-portability", "colab-python-313")}, installs)
        self.assertLessEqual({"qwen-readalong.yml", "old-python-start.yml", "sound-assets.yml",
                              "external-tts-lifetime.yml"}, {path for path, _ in installs})

    def test_permission_validator_accepts_explicit_configs_and_rejects_omissions_or_escalations(self):
        valid_cases = [
            "name: ok\non: push\npermissions:\n  contents: read\njobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            "name: empty\non: push\npermissions: {}\njobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            "name: read-all\non: push\npermissions: read-all\njobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            (
                "name: per-job\non: push\njobs:\n"
                "  check:\n    permissions:\n      contents: read\n    runs-on: ubuntu-24.04\n"
                "  report:\n    permissions:\n      issues: write\n    runs-on: ubuntu-24.04\n"
            ),
        ]
        for index, source in enumerate(valid_cases):
            with self.subTest(valid_case=index):
                self.assertEqual([], get_workflow_permission_errors(load_workflow_yaml(source), f"valid-{index}.yml"))

        invalid_cases = [
            ("missing_all", "name: bad\non: push\njobs:\n  build:\n    runs-on: ubuntu-24.04\n"),
            (
                "missing_one_job",
                "name: bad\non: push\njobs:\n"
                "  a:\n    permissions:\n      contents: read\n    runs-on: ubuntu-24.04\n"
                "  b:\n    runs-on: ubuntu-24.04\n",
            ),
            ("empty_scalar", "name: bad\non: push\npermissions:\njobs:\n  build:\n    runs-on: ubuntu-24.04\n"),
            ("top_write_all", "name: bad\non: push\npermissions: write-all\njobs:\n  build:\n    runs-on: ubuntu-24.04\n"),
            (
                "job_write_all",
                "name: bad\non: push\npermissions:\n  contents: read\njobs:\n"
                "  build:\n    permissions: write-all\n    runs-on: ubuntu-24.04\n",
            ),
            (
                "invalid_level",
                "name: bad\non: push\npermissions:\n  contents: admin\njobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            ),
            (
                "non_mapping",
                "name: bad\non: push\npermissions:\n  - contents\njobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            ),
        ]
        for label, source in invalid_cases:
            with self.subTest(invalid_case=label):
                self.assertTrue(get_workflow_permission_errors(load_workflow_yaml(source), f"{label}.yml"))

        for label, duplicate_keys in (
            (
                "duplicate_top_level",
                "name: dup\non: push\npermissions:\n  contents: write\npermissions:\n  contents: read\n"
                "jobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            ),
            (
                "duplicate_scope",
                "name: dup\non: push\npermissions:\n  contents: write\n  contents: read\n"
                "jobs:\n  build:\n    runs-on: ubuntu-24.04\n",
            ),
        ):
            with self.subTest(duplicate_case=label):
                with self.assertRaises(yaml.constructor.ConstructorError):
                    load_workflow_yaml(duplicate_keys)


if __name__ == "__main__":
    unittest.main()
