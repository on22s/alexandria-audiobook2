"""Pin what deptry.toml and deptry_check.py report (#3425).

Not part of the unit suite: deptry is installed only by the monthly workflow
(app/requirements-deptry.txt). The workflow runs these tests from app/ with

    python -m unittest discover -s ../tools/deptry -t ../tools/deptry

Each test reads synthetic trees laid out like the repo: app/ holds synthetic
requirements files and modules, tools/deptry/ a copy of the real deptry.toml
and deptry_check.py. So the tests check the config's real behaviour (what is
reported, declared or ignored) and the check's exit status, not their text.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import deptry_check

HERE = Path(deptry_check.__file__).resolve().parent
HAS_DEPTRY = importlib.util.find_spec('deptry') is not None

MODULES = {
    # Production code.
    'declared_user.py': 'import requests\n',
    'undeclared_user.py': 'import aa2_synthetic_undeclared_package\n',
    # idna arrives only through requests: installed but undeclared.
    'transitive_user.py': 'import idna\n',
    'ignored_user.py': 'import torch\nimport argostranslate\nimport pyloudnorm\n',
    'first_party_user.py': (
        'import gpu_stats\n'
        'import epub_html5\n'
        'import epub_html5_helper\n'
        'import alexandria_run_manifest\n'
    ),
    # Declared only in requirements-qwen.txt, a production file.
    'qwen_user.py': 'import aa2_synthetic_qwen_package\n',
    'experiment_package_user.py': 'import scipy\n',
    # Declared only in a requirements_files_dev file.
    'dev_package_user.py': 'import aa2_synthetic_dev_package\n',
    # Excluded by deptry.toml's extend_exclude: never scanned.
    'bandit_gate.py': 'import aa2_synthetic_gate_package\n',
    'pyflakes_baseline.py': 'import aa2_synthetic_gate_package\n',
    'local_unit_shards.py': 'import aa2_synthetic_gate_package\n',
    # Experiments: scipy is declared only in requirements-experiments.txt.
    'experiments/probe.py': 'import scipy\nimport aa2_synthetic_experiment_missing\n',
}
CLEAN_REQUIREMENTS = {
    'requirements.txt': 'requests==2.34.2\npyahocorasick==2.3.1\n',
    'requirements-qwen.txt': 'aa2_synthetic_qwen_package==1.0\n',
    'requirements-experiments.txt': 'scipy==1.15.3\n',
    'requirements-test.txt': 'aa2_synthetic_dev_package==1.0\n',
}
# Nothing imports aa2_synthetic_unused_package: the full scan reports DEP002.
# selectolax is imported at the repo root (epub_html5_helper.py), outside app/.
REQUIREMENTS = {**CLEAN_REQUIREMENTS,
                'requirements.txt': 'requests==2.34.2\naa2_synthetic_unused_package==1.0\nselectolax==1.0.2\n'}
CLEAN_MODULES = {
    'declared_user.py': 'import requests\n',
    'casting_user.py': 'def scan():\n    import ahocorasick\n',
    'qwen_user.py': 'import aa2_synthetic_qwen_package\n',
    'experiments/probe.py': 'import scipy\n',
}


def _build_tree(root, modules, requirements=CLEAN_REQUIREMENTS):
    """Lay out root/app and root/tools/deptry; return the copied deptry_check.py."""
    tools = root / 'tools' / 'deptry'
    tools.mkdir(parents=True)
    for name in ('deptry_check.py', 'deptry.toml'):
        shutil.copyfile(HERE / name, tools / name)
    app = root / 'app'
    app.mkdir()
    config = deptry_check.get_config(tools / 'deptry.toml')
    for name in [*config['requirements_files'], *config['requirements_files_dev']]:
        (app / name).write_text(requirements.get(name, ''), encoding='utf-8')
    for name, source in modules.items():
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text(source, encoding='utf-8')
    return tools / 'deptry_check.py'


def _run_check(script):
    return subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True,
        encoding='utf-8', errors='replace', check=False)


@unittest.skipUnless(HAS_DEPTRY, 'deptry is not installed (install app/requirements-deptry.txt)')
class DeptryConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        root = Path(cls._temp.name) / 'findings'
        cls.script = _build_tree(root, MODULES, REQUIREMENTS)
        config_path = cls.script.parent / 'deptry.toml'
        cls.results = {}
        for scan, arguments in deptry_check.get_scan_arguments(
                deptry_check.get_config(config_path), config_path).items():
            report = root / f'{scan}.json'
            completed = subprocess.run(
                [sys.executable, '-m', 'deptry', *arguments, '-o', str(report)],
                cwd=root / 'app', capture_output=True, text=True,
                encoding='utf-8', errors='replace', check=False)
            cls.results[scan] = (completed.returncode, report, completed.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def _findings(self, scan):
        code, report, stderr = self.results[scan]
        self.assertTrue(report.is_file(), f'deptry {scan} scan wrote no report (exit {code}):\n{stderr}')
        return {(item['error']['code'], item['module'], Path(item['location']['file']).as_posix())
                for item in json.loads(report.read_text(encoding='utf-8'))}

    def test_undeclared_packages_are_reported_by_both_scans(self):
        for scan in ('full', 'production'):
            with self.subTest(scan=scan):
                findings = self._findings(scan)
                self.assertEqual(1, self.results[scan][0], self.results[scan][2])
                self.assertIn(('DEP001', 'aa2_synthetic_undeclared_package', 'undeclared_user.py'), findings)
                self.assertIn(('DEP003', 'idna', 'transitive_user.py'), findings)

    def test_declared_ignored_and_first_party_imports_are_not_reported(self):
        for scan in ('full', 'production'):
            with self.subTest(scan=scan):
                reported = {(module, path) for _, module, path in self._findings(scan)}
                self.assertNotIn(('requests', 'declared_user.py'), reported)
                self.assertNotIn(('aa2_synthetic_qwen_package', 'qwen_user.py'), reported)
                self.assertNotIn(('torch', 'ignored_user.py'), reported)
                self.assertNotIn(('argostranslate', 'ignored_user.py'), reported)
                self.assertNotIn(('pyloudnorm', 'ignored_user.py'), reported)
                self.assertNotIn(('gpu_stats', 'first_party_user.py'), reported)
                self.assertNotIn(('epub_html5', 'first_party_user.py'), reported)
                self.assertNotIn(('epub_html5_helper', 'first_party_user.py'), reported)
                self.assertNotIn(('alexandria_run_manifest', 'first_party_user.py'), reported)

    def test_excluded_gate_scripts_are_not_scanned(self):
        # The production scan rebuilds the config's extend_exclude on the
        # command line; dropping any entry there would scan these files.
        for scan in ('full', 'production'):
            with self.subTest(scan=scan):
                paths = {path for _, _, path in self._findings(scan)}
                self.assertNotIn('bandit_gate.py', paths)
                self.assertNotIn('pyflakes_baseline.py', paths)
                self.assertNotIn('local_unit_shards.py', paths)

    def test_dev_only_package_is_reported_in_production_code(self):
        for scan in ('full', 'production'):
            with self.subTest(scan=scan):
                self.assertIn(('DEP004', 'aa2_synthetic_dev_package', 'dev_package_user.py'),
                              self._findings(scan))

    def test_experiments_package_counts_only_for_experiments(self):
        full = self._findings('full')
        production = self._findings('production')
        # The full scan accepts requirements-experiments.txt everywhere ...
        self.assertNotIn('scipy', {module for _, module, _ in full})
        self.assertIn(('DEP001', 'aa2_synthetic_experiment_missing', 'experiments/probe.py'), full)
        # ... but production code importing an experiments-only package is reported.
        self.assertIn(('DEP003', 'scipy', 'experiment_package_user.py'), production)
        self.assertFalse([path for _, _, path in production if path.startswith('experiments/')])

    def test_only_full_scan_reports_unused_requirements(self):
        full = self._findings('full')
        self.assertIn(('DEP002', 'aa2_synthetic_unused_package', 'requirements.txt'), full)
        self.assertNotIn(('DEP002', 'selectolax', 'requirements.txt'), full)
        self.assertFalse([item for item in self._findings('production') if item[0] == 'DEP002'])
        scans = deptry_check.get_scan_arguments(deptry_check.get_config(deptry_check.CONFIG))
        self.assertIn('--ignore', scans['production'])
        self.assertNotIn('--ignore', scans['full'])

    def test_rule_ignores_stay_narrow(self):
        config = deptry_check.get_config(deptry_check.CONFIG)
        ignored = config['per_rule_ignores']
        self.assertNotIn('ignore', config)
        # A DEP004 ignore would let production code import a package only a
        # dev requirements file declares; no such ignore has a reason today.
        self.assertEqual({'DEP001', 'DEP002', 'DEP003'}, set(ignored))
        platform = {'torch', 'torchaudio', 'triton', 'qwen_tts', 'qwen_asr', 'llama_cpp'}
        self.assertEqual(platform | {'pyloudnorm'}, set(ignored['DEP003']))
        self.assertEqual({'triton', 'qwen_tts', 'qwen_asr', 'llama_cpp', 'argostranslate',
                          'pyloudnorm', 'mlx', 'mlx_audio', 'booknlp', 'gliner'},
                         set(ignored['DEP001']))
        # The #3425 packages stay live.
        for package in ('safetensors', 'huggingface_hub', 'tokenizers', 'psutil'):
            self.assertNotIn(package, set(ignored['DEP001']) | set(ignored['DEP003']))

    def test_config_must_name_the_experiments_requirements(self):
        with self.assertRaises(ValueError):
            deptry_check.get_scan_arguments({'requirements_files': ['requirements.txt']})

    def test_check_fails_on_findings_in_either_scan(self):
        completed = _run_check(self.script)
        self.assertEqual(1, completed.returncode, completed.stdout + completed.stderr)
        self.assertIn('full (exit 1)', completed.stderr)
        self.assertIn('production (exit 1)', completed.stderr)

    def test_check_fails_when_only_the_production_scan_finds(self):
        modules = {**CLEAN_MODULES, 'experiment_package_user.py': 'import scipy\n'}
        completed = _run_check(_build_tree(Path(self._temp.name) / 'production_only', modules))
        self.assertEqual(1, completed.returncode, completed.stdout + completed.stderr)
        self.assertIn('deptry found problems in: production (exit 1)', completed.stderr)
        self.assertNotIn('full (exit', completed.stderr)

    def test_check_passes_a_clean_tree(self):
        script = _build_tree(Path(self._temp.name) / 'clean', CLEAN_MODULES)
        completed = _run_check(script)
        self.assertEqual(0, completed.returncode, completed.stdout + completed.stderr)
        self.assertIn('deptry: both scans clean', completed.stdout)


class DeptryExitCodeTests(unittest.TestCase):
    """Pin non-zero exits that are not scan findings, such as CLI usage errors (#3444)."""

    def test_check_fails_when_deptry_exits_with_usage_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = _build_tree(root / 'tree', CLEAN_MODULES)
            stub = root / 'stub'
            (stub / 'deptry').mkdir(parents=True)
            (stub / 'deptry' / '__init__.py').write_text('', encoding='utf-8')
            (stub / 'deptry' / '__main__.py').write_text('import sys\nsys.exit(2)\n', encoding='utf-8')
            env = dict(os.environ)
            existing = env.get('PYTHONPATH')
            env['PYTHONPATH'] = f'{stub}{os.pathsep}{existing}' if existing else str(stub)
            completed = subprocess.run(
                [sys.executable, str(script)], capture_output=True, text=True,
                encoding='utf-8', errors='replace', env=env, check=False)
        self.assertNotEqual(0, completed.returncode, completed.stdout + completed.stderr)
        self.assertIn('full (exit 2)', completed.stderr)
        self.assertIn('production (exit 2)', completed.stderr)


if __name__ == '__main__':
    unittest.main()
