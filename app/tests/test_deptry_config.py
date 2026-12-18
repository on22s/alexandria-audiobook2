"""Pin what deptry.toml and deptry_check.py report (#3425).

Each test reads one shared synthetic tree: the real deptry.toml, synthetic
requirements files and synthetic modules. Both scans deptry_check.py defines
run over it once, with deptry's JSON output. So the tests check the config's
real behaviour (what is reported, declared or ignored), not its text.
"""
import json
import shutil
import subprocess  # nosec B404 - runs deptry with this interpreter, no shell
import sys
import tempfile
import unittest
from pathlib import Path

import deptry_check

APP = Path(deptry_check.__file__).resolve().parent

MODULES = {
    # Production code.
    'declared_user.py': 'import requests\n',
    'undeclared_user.py': 'import aa2_synthetic_undeclared_package\n',
    # idna arrives only through requests: installed but undeclared.
    'transitive_user.py': 'import idna\n',
    'ignored_user.py': 'import torch\nimport argostranslate\n',
    'first_party_user.py': 'import gpu_stats\n',
    'experiment_package_user.py': 'import scipy\n',
    # Experiments: scipy is declared only in requirements-experiments.txt.
    'experiments/probe.py': 'import scipy\nimport aa2_synthetic_experiment_missing\n',
}
REQUIREMENTS = {
    'requirements.txt': 'requests==2.34.2\n',
    'requirements-experiments.txt': 'scipy==1.15.3\n',
}


def _findings(report):
    return {(item['error']['code'], item['module'], Path(item['location']['file']).as_posix())
            for item in json.loads(report.read_text(encoding='utf-8'))}


class DeptryConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        root = Path(cls._temp.name)
        tree = root / 'app'
        tree.mkdir()
        shutil.copyfile(APP / deptry_check.CONFIG_NAME, tree / deptry_check.CONFIG_NAME)
        config = deptry_check.get_config(tree / deptry_check.CONFIG_NAME)
        for name in [*config['requirements_files'], *config['requirements_files_dev']]:
            (tree / name).write_text(REQUIREMENTS.get(name, ''), encoding='utf-8')
        for name, source in MODULES.items():
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            (tree / name).write_text(source, encoding='utf-8')
        cls.results = {}
        for scan, arguments in deptry_check.get_scan_arguments(config).items():
            report = root / f'{scan}.json'
            completed = subprocess.run(  # nosec B603
                [sys.executable, '-m', 'deptry', *arguments, '-o', str(report)],
                cwd=tree, capture_output=True, text=True, check=False)
            cls.results[scan] = (completed.returncode, _findings(report), completed.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def test_undeclared_packages_are_reported_by_both_scans(self):
        for scan in ('full', 'production'):
            code, findings, stderr = self.results[scan]
            with self.subTest(scan=scan):
                self.assertEqual(1, code, stderr)
                self.assertIn(('DEP001', 'aa2_synthetic_undeclared_package', 'undeclared_user.py'), findings)
                self.assertIn(('DEP003', 'idna', 'transitive_user.py'), findings)

    def test_declared_ignored_and_first_party_imports_are_not_reported(self):
        for scan in ('full', 'production'):
            reported = {(module, path) for _, module, path in self.results[scan][1]}
            with self.subTest(scan=scan):
                self.assertNotIn(('requests', 'declared_user.py'), reported)
                self.assertNotIn(('torch', 'ignored_user.py'), reported)
                self.assertNotIn(('argostranslate', 'ignored_user.py'), reported)
                self.assertNotIn(('gpu_stats', 'first_party_user.py'), reported)

    def test_experiments_package_counts_only_for_experiments(self):
        full = self.results['full'][1]
        production = self.results['production'][1]
        # The full scan accepts requirements-experiments.txt everywhere ...
        self.assertNotIn('scipy', {module for _, module, _ in full})
        self.assertIn(('DEP001', 'aa2_synthetic_experiment_missing', 'experiments/probe.py'), full)
        # ... but production code importing an experiments-only package is reported.
        self.assertIn(('DEP003', 'scipy', 'experiment_package_user.py'), production)
        self.assertFalse([path for _, _, path in production if path.startswith('experiments/')])

    def test_only_full_scan_reports_unused_requirements(self):
        self.assertFalse([item for item in self.results['production'][1] if item[0] == 'DEP002'])
        config = deptry_check.get_config(APP / deptry_check.CONFIG_NAME)
        self.assertIn('--ignore', deptry_check.get_scan_arguments(config)['production'])
        self.assertNotIn('--ignore', deptry_check.get_scan_arguments(config)['full'])

    def test_issue_3425_packages_stay_unignored(self):
        config = deptry_check.get_config(APP / deptry_check.CONFIG_NAME)
        ignored = config['per_rule_ignores']
        self.assertNotIn('ignore', config)
        platform = {'torch', 'torchaudio', 'triton', 'qwen_tts', 'llama_cpp'}
        self.assertEqual(platform, set(ignored['DEP003']))
        self.assertEqual(platform | {'argostranslate', 'mlx', 'mlx_audio', 'booknlp'}, set(ignored['DEP001']))
        for package in ('safetensors', 'huggingface_hub', 'tokenizers', 'psutil'):
            self.assertNotIn(package, set(ignored['DEP001']) | set(ignored['DEP003']))

    def test_config_must_name_the_experiments_requirements(self):
        with self.assertRaises(ValueError):
            deptry_check.get_scan_arguments({'requirements_files': ['requirements.txt']})


if __name__ == '__main__':
    unittest.main()
