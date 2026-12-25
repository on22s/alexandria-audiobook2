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
        resolve, resolve_alone = [line.split() for step in steps for line in step.get("run", "").splitlines()
                                  if "pip install --dry-run" in line]
        self.assertIn("app/requirements.txt", resolve)
        self.assertNotIn("--no-deps", resolve)
        self.assertIn("--no-deps", resolve_alone)
        # Each of the two reports must reach the audit, or its packages go unaudited without an error.
        audit, = [step["run"] for step in steps if "pip install --dry-run" in step.get("run", "")]
        reports = [words[words.index("--report") + 1] for words in (resolve, resolve_alone)]
        self.assertIn(f"' {' '.join(reports)} > audit-pins.txt\n", audit)
        exclusions = (ROOT / ".github/pip-audit-exclusions.txt").read_text(encoding="utf-8")
        for name in ("requirements-preparer.txt", "requirements-diarization.txt", "requirements-mlx.txt"):
            self.assertIn(name, exclusions)

        installer = json.loads(subprocess.check_output(
            ["node", "-p", "JSON.stringify(require('./install.js').run)"], cwd=ROOT, text=True))
        pins, pins_alone = set(), set()
        for step in installer:
            params = step.get("params", {})
            if params.get("venv") not in ("env", "app/env"):
                continue
            commands = params.get("message", [])
            for command in [commands] if isinstance(commands, str) else commands:
                if "pip install" in command:
                    alone = "--no-deps" in command.split()
                    (pins_alone if alone else pins).update(re.findall(r"[\w.-]+==[\w.+-]+", command))
        self.assertTrue(pins)
        # A package that the installer adds without its dependencies must not bring them into the audit.
        self.assertEqual({"qwen-tts==0.1.1"}, pins_alone)
        self.assertLessEqual(pins_alone, set(resolve_alone))
        self.assertTrue(pins_alone.isdisjoint(resolve))
        for pin in pins:
            with self.subTest(pin=pin):
                if pin not in resolve:
                    self.assertIn(pin.split("==")[0], exclusions)

    def test_workflow_checks_unfiltered_report_and_preserves_audit_status(self):
        import yaml

        workflow = (ROOT / ".github/workflows/pip-audit.yml").read_text(encoding="utf-8")
        steps = yaml.load(workflow, Loader=yaml.BaseLoader)["jobs"]["audit"]["steps"]
        audit, = [step["run"] for step in steps if "pip_audit --strict" in step.get("run", "")]
        self.assertIn("set -euo pipefail", audit)
        self.assertTrue(audit.rstrip().endswith(
            "status=0\n"
            "python -m pip_audit --strict --no-deps --disable-pip --aliases -r audit-pins.txt --format json "
            "> pip-audit.json || status=$?\n"
            'python tools/check_pip_audit.py .github/pip-audit-exclusions.txt pip-audit.json "$status"'))
        upload, = [step for step in steps if "upload-artifact" in step.get("uses", "")]
        self.assertEqual("always()", upload["if"])
        self.assertIn("pip-audit.json", upload["with"]["path"].splitlines())

    def test_audit_job_declares_20_minute_timeout(self):
        import yaml

        text = (ROOT / ".github/workflows/pip-audit.yml").read_text(encoding="utf-8")
        jobs = yaml.safe_load(text)["jobs"]
        self.assertEqual({"audit"}, set(jobs))
        for job_name, job in jobs.items():
            with self.subTest(job=job_name):
                timeout_minutes = job.get("timeout-minutes")
                self.assertIs(int, type(timeout_minutes))
                self.assertEqual(20, timeout_minutes)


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

    def test_accepts_canonical_pep440_versions_and_requires_exact_match(self):
        for version in ("1.2.3.post1", "1.2.3.post0", "1.2.3.post12",
                        "1.2.3rc1", "1.2.3a0", "1.2.3a1", "1.2.3a12", "1.2.3b2",
                        "1.2.3.dev0", "1.2.3.dev12", "1!2.3.4.post1", "12!0.1.0",
                        "1.2.3rc1.post1.dev2", "2!1.2.3rc1.post1.dev2",
                        "1.2.3.4", "1.20.30.4", "0.0.0", "10"):
            with self.subTest(version=version):
                review = f"demo-package=={version}\tPYSEC-2025-123\t2025-01-01\tNo call.\n"
                package = {"name": "demo-package", "version": version, "vulns": [{"id": "PYSEC-2025-123"}]}
                passed = self.run_gate(review, [package])
                self.assertEqual(0, passed.returncode, passed.stderr or passed.stdout)
        for review_version, finding_version in (("1.2.3.post1", "1.2.3.post2"),
                                                ("1.2.3.post1", "1.2.3"),
                                                ("1.2.3", "1.2.3.post1"),
                                                ("1!1.2.3", "1.2.3"),
                                                ("1.2.3a1", "1.2.3b1"),
                                                ("1.2.3.dev0", "1.2.3.dev1")):
            with self.subTest(review_version=review_version, finding_version=finding_version):
                review = f"demo-package=={review_version}\tPYSEC-2025-123\t2025-01-01\tNo call.\n"
                package = {"name": "demo-package", "version": finding_version, "vulns": [{"id": "PYSEC-2025-123"}]}
                result = self.run_gate(review, [package])
                self.assertNotEqual(0, result.returncode)
                self.assertIn(f"Unreviewed: demo-package=={finding_version} PYSEC-2025-123", result.stdout)
                self.assertIn(f"Stale review: demo-package=={review_version} PYSEC-2025-123", result.stdout)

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

    def test_rejects_noncanonical_and_malformed_versions(self):
        for version in ("1.2.3.post", "1.2.3-post1", "1.2.3.post-1", "1.2.3post1",
                        "1.2.3Xpost1", "1.2.3.post01", "1.2.3.post1.post2",
                        "1.2.3.rev1", "1.2.3.r1", "1.2.3-1",
                        "1.2.3a", "1.2.3a01", "1.2.3.a1", "1.2.3alpha1", "1.2.3beta1",
                        "1.2.3c1", "1.2.3RC1", "1.2.3a1b2",
                        "1.2.3.dev", "1.2.3.dev01", "1.2.3dev0", "1.2.3Xdev0",
                        "1.2.3.dev0.dev1", "1.2.3.dev1.post1", "1.2.3.post1rc1",
                        "1.2.3.dev1a1", "0!1.2.3", "01!1.2.3", "1!2!3", "1!", "!1.2.3",
                        "01.2.3", "1.02.3", "1.2.03", "1.2X3", "1.2..3", "1.2.3.", ".1.2.3",
                        "1.2.*", ">=1.2.3", "1.2.3 ", " 1.2.3", "1.2.3+local", "v1.2.3",
                        "", "foo"):
            with self.subTest(version=version):
                review = f"demo-package=={version}\tPYSEC-2025-123\t2025-01-01\tNo call.\n"
                package = {"name": "demo-package", "version": version, "vulns": [{"id": "PYSEC-2025-123"}]}
                result = self.run_gate(review, [package])
                self.assertNotEqual(0, result.returncode)
                self.assertIn("ValueError", result.stderr)

    def test_accepts_canonical_package_names_and_rejects_noncanonical_names(self):
        for name in ("pkg-name", "a1-b2", "0-1", "a", "a-b-c"):
            with self.subTest(valid_name=name):
                review = f"{name}==1.2\tPYSEC-2025-123\t2025-01-01\tNo call.\n"
                package = {"name": name, "version": "1.2", "vulns": [{"id": "PYSEC-2025-123"}]}
                passed = self.run_gate(review, [package])
                self.assertEqual(0, passed.returncode, passed.stderr or passed.stdout)
        for name in ("pkg_name", "pkg-a_b", "_pkg", "pkg_", "pkg.name",
                     "Pkg", "Pkg-Name", "pkg-Name", "pkg--name", "-pkg", "pkg-",
                     "pkg name", " pkg", "pkg ", ""):
            with self.subTest(invalid_name=name):
                review = f"{name}==1.2\tPYSEC-2025-123\t2025-01-01\tNo call.\n"
                package = {"name": name, "version": "1.2", "vulns": [{"id": "PYSEC-2025-123"}]}
                result = self.run_gate(review, [package])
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
