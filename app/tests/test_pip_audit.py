"""Keep the weekly dependency audit aligned with the main installer environment."""
import json
from pathlib import Path
import re
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]


class PipAuditTests(unittest.TestCase):
    def test_direct_installer_pins_are_audited_or_explicitly_excluded(self):
        import yaml

        workflow = (ROOT / ".github/workflows/pip-audit.yml").read_text(encoding="utf-8")
        job = yaml.load(workflow, Loader=yaml.BaseLoader)
        self.assertEqual({"schedule", "workflow_dispatch", "push"}, set(job["on"]))
        self.assertEqual(["main"], job["on"]["push"]["branches"])
        self.assertCountEqual(["app/requirements.txt", "app/constraints-fastapi.txt", "install.js"],
                              job["on"]["push"]["paths"])
        steps = job["jobs"]["audit"]["steps"]
        resolve, = [line for step in steps for line in step.get("run", "").splitlines()
                    if "pip install --dry-run" in line]
        self.assertIn("-r app/requirements.txt", resolve)
        exclusions = (ROOT / ".github/pip-audit-exclusions.txt").read_text(encoding="utf-8")
        for name in ("requirements-preparer.txt", "requirements-diarization.txt", "requirements-mlx.txt"):
            self.assertIn(name, exclusions)

        installer = json.loads(subprocess.check_output(
            ["node", "-p", "JSON.stringify(require('./install.js').run)"], cwd=ROOT, text=True))
        pins = set()
        for step in installer:
            params = step.get("params", {})
            if params.get("venv") not in ("env", "app/env"):
                continue
            commands = params.get("message", [])
            for command in [commands] if isinstance(commands, str) else commands:
                if "pip install" in command:
                    pins.update(re.findall(r"[\w.-]+==[\w.+-]+", command))
        self.assertTrue(pins)
        for pin in pins:
            with self.subTest(pin=pin):
                if pin not in resolve.split():
                    self.assertIn(pin.split("==")[0], exclusions)
