"""Keep the weekly dependency audit aligned with the main installer environment."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class PipAuditTests(unittest.TestCase):
    def test_direct_installer_pins_are_audited_or_explicitly_excluded(self):
        import yaml

        workflow = (ROOT / ".github/workflows/pip-audit.yml").read_text(encoding="utf-8")
        job = yaml.load(workflow, Loader=yaml.BaseLoader)
        self.assertEqual({"schedule", "workflow_dispatch", "push"}, set(job["on"]))
        self.assertEqual(["main"], job["on"]["push"]["branches"])
        self.assertCountEqual(["app/requirements.txt", "app/constraints-fastapi.txt", "install.js",
                               ".github/pip-audit-exclusions.txt", ".github/workflows/pip-audit.yml",
                               "tools/check_pip_audit.py"],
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

    def test_workflow_checks_unfiltered_report_and_preserves_audit_status(self):
        import yaml

        workflow = (ROOT / ".github/workflows/pip-audit.yml").read_text(encoding="utf-8")
        steps = yaml.load(workflow, Loader=yaml.BaseLoader)["jobs"]["audit"]["steps"]
        audit, = [step["run"] for step in steps if "pip_audit --strict" in step.get("run", "")]
        self.assertIn("set -euo pipefail", audit)
        self.assertTrue(audit.rstrip().endswith(
            "status=0\n"
            "python -m pip_audit --strict --no-deps --aliases -r audit-pins.txt --format json "
            "> pip-audit.json || status=$?\n"
            'python tools/check_pip_audit.py .github/pip-audit-exclusions.txt pip-audit.json "$status"'))
        upload, = [step for step in steps if "upload-artifact" in step.get("uses", "")]
        self.assertEqual("always()", upload["if"])
        self.assertIn("pip-audit.json", upload["with"]["path"].splitlines())


class AuditReviewTests(unittest.TestCase):
    review = "demo==1.2.3\tPYSEC-2025-1\t2025-01-01\tNo call to the decoder.\n"

    def run_gate(self, reviews, dependencies, status=1):
        with tempfile.TemporaryDirectory() as directory:
            rules = Path(directory) / "reviews.txt"
            report = Path(directory) / "report.json"
            rules.write_text(reviews, encoding="utf-8")
            report.write_text(json.dumps({"dependencies": dependencies}), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(ROOT / "tools/check_pip_audit.py"), str(rules), str(report), str(status)],
                capture_output=True, text=True)

    def test_only_exact_findings_pass_even_if_aliases_overlap(self):
        finding = {"id": "PYSEC-2025-1", "aliases": ["CVE-2025-1234"]}
        package = {"name": "demo", "version": "1.2.3", "vulns": [finding]}
        passed = self.run_gate("# Notes\n\n" + self.review, [package])
        self.assertEqual(0, passed.returncode, passed.stderr)
        for change in ({"name": "other"}, {"version": "1.2.4"},
                       {"vulns": [finding, {"id": "CVE-2025-1234"}]}):
            with self.subTest(change=change):
                result = self.run_gate(self.review, [package | change])
                self.assertNotEqual(0, result.returncode)
                self.assertIn("Unreviewed:", result.stdout)
        stale = self.run_gate(self.review, [package | {"vulns": []}], 0)
        self.assertNotEqual(0, stale.returncode)
        self.assertIn("Stale review: demo==1.2.3 PYSEC-2025-1", stale.stdout)

    def test_rejects_malformed_and_duplicate_reviews(self):
        package = {"name": "demo", "version": "1.2.3", "vulns": [{"id": "PYSEC-2025-1"}]}
        for bad in ("broken", self.review, self.review.replace("1.2.3", "*"),
                    self.review.replace("PYSEC-2025-1", "--ignore-vuln"),
                    self.review.replace("2025-01-01", "2025-02-30"),
                    self.review.replace("2025-01-01", "2999-01-01"),
                    self.review.replace("No call to the decoder.", "  ")):
            with self.subTest(bad=bad):
                result = self.run_gate(self.review + bad, [package])
                self.assertNotEqual(0, result.returncode)
                self.assertIn("ValueError", result.stderr)

    def test_audit_errors_cannot_look_clean(self):
        clean = {"name": "demo", "version": "1.2.3", "vulns": []}
        result = self.run_gate("", [clean], 0)
        self.assertEqual(0, result.returncode, result.stderr)
        for packages, status in (([], 0), ([clean], 1), ([clean], 2),
                                 ([clean | {"skip_reason": "network error"}], 0),
                                 ([clean | {"vulns": None}], 0)):
            with self.subTest(packages=packages, status=status):
                self.assertNotEqual(0, self.run_gate("", packages, status).returncode)
        affected = clean | {"vulns": [{"id": "PYSEC-2025-1"}]}
        for status in (0, 2):
            self.assertNotEqual(0, self.run_gate(self.review, [affected], status).returncode)
