"""Queue checks must run on the queue tree without a pull-request payload."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]


class MergeGroupWorkflowTests(unittest.TestCase):
    def test_every_pr_workflow_also_runs_for_merge_groups(self):
        checked = []
        for path in sorted((ROOT / '.github/workflows').glob('*.yml')):
            text = path.read_text(encoding='utf-8')
            if re.search(r'^  pull_request:', text, re.MULTILINE):
                with self.subTest(workflow=path.name):
                    self.assertRegex(text, r'(?m)^  merge_group:\s*$')
                checked.append(path.name)
        self.assertIn("dependency-review.yml", checked)
        self.assertIn("eslint.yml", checked)
        self.assertIn("ruff.yml", checked)
        self.assertIn("pr-cache-cleanup.yml", checked)
        self.assertIn("xplat-native.yml", checked)
        self.assertEqual(14, len(checked))
        manual = (ROOT / '.github/workflows/windows-export-staging-evidence.yml').read_text(encoding='utf-8')
        self.assertRegex(manual, r'(?m)^  workflow_dispatch:')
        self.assertNotRegex(manual, r'(?m)^  (pull_request|merge_group):')

    def test_queue_checkouts_use_the_event_ref_and_hints_use_its_base(self):
        for path in sorted((ROOT / '.github/workflows').glob('*.yml')):
            text = path.read_text(encoding='utf-8')
            if not re.search(r'^  pull_request:', text, re.MULTILINE):
                continue
            with self.subTest(workflow=path.name):
                self.assertNotRegex(text, r'(?m)^\s+ref:')
                references = [line.strip() for line in text.splitlines()
                              if 'github.event.pull_request.' in line]
                self.assertTrue(all('|| github.event.merge_group.base_sha' in line
                                    for line in references), references)
        workflow = (ROOT / '.github/workflows/tests.yml').read_text(encoding='utf-8')
        self.assertIn("github.event_name == 'merge_group'", workflow)

    def test_the_oldest_python_runs_every_job_too(self):
        workflows = ROOT / '.github/workflows'
        tests = (workflows / 'tests.yml').read_text(encoding='utf-8')
        versions = re.findall(r'(?m)^\s+python-version: (.+)$', tests)
        self.assertEqual({"${{ inputs.python_version || '3.14' }}"}, set(versions))
        self.assertIn('python_version:\n        type: string\n        default: "3.14"\n', tests)
        caller = (workflows / 'oldest-python.yml').read_text(encoding='utf-8')
        # The job name keeps these checks apart from the required ones.
        self.assertIn('\n  oldest-python:\n    uses: ./.github/workflows/tests.yml\n    with:\n'
                      '      python_version: "3.12"\n'
                      "      unit_max_parallel: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' && 4 || 2 }}\n",
                      caller)
        self.assertIn('\n  push:\n    branches: [main]\n', caller)
        self.assertIn('\npermissions:\n  contents: read\n', caller)
        self.assertIn("\nconcurrency:\n  group: oldest-python-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}\n"
                      "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n", caller)
        # A renamed file would leave its pattern behind, and the run would stop without a message.
        watched = re.findall(r'(?m)^      - (\S+)$', caller)
        self.assertLessEqual({'app/requirements*.txt', 'app/take_code_identity.py', 'install.js', 'python_environment.js', 'torch.js'}, set(watched))
        self.assertIn('app/windows_file_identity.py', watched)
        for pattern in watched:
            self.assertTrue(list(ROOT.glob(pattern)), pattern)

    def test_matrix_checks_have_unambiguous_names(self):
        names = []
        for path in sorted((ROOT / '.github/workflows').glob('*.yml')):
            text = path.read_text(encoding='utf-8')
            if 'matrix.os' not in text:
                continue
            job_names = re.findall(r'^    name: (.+)$', text, re.MULTILINE)
            self.assertEqual(1, len(job_names), path.name)
            names.extend(job_names)
        self.assertEqual(2, len(names))
        self.assertEqual(len(names), len(set(names)))
