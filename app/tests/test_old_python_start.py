"""The parts of old_python_start.py that decide what the job on Python 3.10 looks at. The job itself runs the rest."""
import ast
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

import python_support
from tests import old_python_start

ROOT = old_python_start.ROOT


class OldPythonStartTests(unittest.TestCase):
    @given(st.lists(st.sampled_from([
        'import os as path, sys', 'from lib import entry as other', 'from . import local',
        'from __future__ import annotations',
        'def load():\n    import nested', 'if sys.version_info > (3, 10):\n    import later\nelse:\n    import older',
    ]), min_size=1, max_size=10))
    @example(['from __future__ import annotations', 'from lib import entry as other'])
    @example(['import os as path, sys', 'if sys.version_info > (3, 10):\n    import later\nelse:\n    import older'])
    def test_imports_parse_once_across_both_views_and_notice_rewrites(self, lines):
        source = '\n'.join(lines)
        tree = ast.parse(source)
        nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Import)
                 or (isinstance(node, ast.ImportFrom) and not node.level and node.module != '__future__')]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'imports.py')
            # Each example starts cold even when Hypothesis repeats an input.
            path.write_text(source + f'\n# {path.name} {Path(folder).name}', encoding='utf-8')
            with patch.object(ast, 'parse', wraps=ast.parse) as parse:
                for guarded in (False, True, False, True):
                    found = old_python_start.get_imports(path, guarded)
                    expected = [node for node in nodes if guarded or ast.unparse(node) not in ('import later', 'import older')]
                    self.assertEqual([ast.dump(node, include_attributes=True) for node in expected],
                                     [ast.dump(node, include_attributes=True) for node, _ in found])
                    for statement, names in found:
                        self.assertEqual(['lib', 'lib.entry'] if isinstance(statement, ast.ImportFrom)
                                         else [alias.name for alias in statement.names], names)
                        names.clear()
                        statement.names.clear()
                    found.clear()
                self.assertEqual(1, parse.call_count)
                path.write_text(f'import new  # {Path(folder).name}', encoding='utf-8')
                self.assertEqual(['new'], old_python_start.get_imports(path)[0][1])
                self.assertEqual(2, parse.call_count)

    def test_every_file_of_one_scan_stays_parsed_for_the_second_view(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder, f'part{index}.py') for index in range(3)]
            for file in files:
                file.write_text(f'import {file.stem}  # {Path(folder).name}', encoding='utf-8')
            with patch.object(ast, 'parse', wraps=ast.parse) as parse:
                for guarded in (True, False):
                    self.assertEqual([[file.stem] for file in files],
                                     [old_python_start.get_imports(file, guarded)[0][1] for file in files])
            self.assertEqual(len(files), parse.call_count)
        # The job scans every file of the app twice. The memo must hold them all.
        self.assertLess(len(old_python_start.get_app_files()), old_python_start._get_imports.cache_info().maxsize)

    def test_same_size_rewrite_and_parse_failure_do_not_reuse_the_previous_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, 'app.py')
            for name in ('one', 'two'):
                file.write_text('import ' + name, encoding='utf-8')
                self.assertEqual([name], old_python_start.get_imports(file)[0][1])
            file.write_text('import ', encoding='utf-8')
            with self.assertRaises(SyntaxError):
                old_python_start.get_imports(file)
            file.unlink()
            with self.assertRaises(FileNotFoundError):
                old_python_start.get_imports(file)

    def test_it_finds_the_files_that_the_app_loads_and_starts(self):
        files = {path.relative_to(ROOT).as_posix() for path in old_python_start.get_app_files()}
        self.assertLessEqual({'app/app.py', 'app/core.py', 'app/python_support.py', 'app/routers/voicelab.py',
                              # Started: by a bare name, with a folder, from a table, and by a file that is itself started.
                              'app/train_lora.py', 'app/three_pass_generate.py', 'tools/voice_lab/voice_profiler.py',
                              'app/experiments/_ecapa_batch.py', 'alexandria_preparer_rocm_compatible.py', 'llm_enricher.py',
                              'app/pcm_mux_worker.py'}, files)
        self.assertGreater(len(files), 350)
        # The tools of a developer may need a newer Python.
        self.assertFalse(files & {'app/ruff_gate.py', 'app/verify_release.py', 'app/update_test_inventory.py'})

    def load(self, **sources):
        """Load an app with these files in another process, and return what it prints: the skipped packages or the error."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / 'app').mkdir()
            for name, source in sources.items():
                (root / f'app/{name}.py').write_text(source, encoding='utf-8')
            script = ('import sys\nfrom pathlib import Path\nfrom tests.old_python_start import get_app_files, load_modules\n'
                      'root = Path(sys.argv[1])\nprint(sorted(load_modules(get_app_files(root), root)))')
            done = subprocess.run([sys.executable, '-c', script, str(root)], cwd=old_python_start.APP, capture_output=True, text=True, timeout=60)
        self.assertEqual(not done.stdout, bool(done.returncode), done.stderr)
        return done.stdout or done.stderr

    def test_only_a_known_package_may_be_missing(self):
        self.assertEqual('[]\n', self.load(app='import json, later', later='import ast'))
        self.assertEqual("['msvcrt']\n" if sys.platform != 'win32' else '[]\n', self.load(app='def lock():\n    import msvcrt'))
        for source, error in (('import package_of_nobody', 'package_of_nobody'),
                              # Known, but then this file and all that need it would be left out.
                              ('import mlx', 'mlx'),
                              ('try:\n    import package_of_nobody\nexcept ImportError:\n    pass', 'package_of_nobody'),
                              ('from datetime import name_of_nobody', 'name_of_nobody'),
                              ('raise SystemExit("too old")', 'line 1, stops the app while it loads: too old'),
                              ('raise SystemExit(0)', 'line 1, stops the app while it loads: 0'),
                              ('print(name_of_nobody)', 'name_of_nobody')):
            for name in ('imported', 'started'):
                with self.subTest(source=source, name=name):
                    found = self.load(app='def later():\n    import imported\n    run("started.py")',
                                      **{'imported': '', 'started': '', name: source})
                    self.assertIn('Traceback', found)
                    self.assertIn(error, found)
                    self.assertIn(f'{name}.py', found)
        self.assertRegex(self.load(app='import later', later='\nraise SystemExit("too old")'), r'\nRuntimeError: .*later\.py, line 2, stops')

    def test_code_that_asks_for_the_version_first_can_use_a_newer_name(self):
        code = 'import sys\nif sys.version_info >= (3, 99):\n    from datetime import name_of_nobody\nelse:\n    import ast'
        for source in (code, 'def later():\n    ' + code.replace('\n', '\n    ')):
            with self.subTest(source=source):
                self.assertEqual('[]\n', self.load(app=source))
        # The wrong way round, the file itself does not load.
        self.assertIn('name_of_nobody', self.load(app='import sys\nif sys.version_info < (3, 99):\n    from datetime import name_of_nobody'))

    def test_a_file_that_the_finder_does_not_know_is_an_error(self):
        found = self.load(app='import importlib\nimportlib.import_module("hid" + "den")', hidden='')
        self.assertRegex(found, r'The app loads .*hidden\.py, and get_app_files does not find it')

    def test_the_list_of_missing_packages_names_only_what_a_file_can_use(self):
        files = old_python_start.get_app_files()
        used = {name.partition('.')[0] for file in files for _, names in old_python_start.get_imports(file) for name in names}
        self.assertEqual(set(), set(old_python_start.NOT_INSTALLED) - used)
        # A file may fail to load only if it needs one of these packages to load at all.
        for name in old_python_start.NOT_LOADED:
            file, = (path for path in files if path.name == name)
            needed = {name for statement, names in old_python_start.get_imports(file) if not statement.col_offset for name in names}
            self.assertTrue(needed & set(old_python_start.NOT_INSTALLED), file)
        requirements = (ROOT / 'app/requirements.txt').read_text(encoding='utf-8')
        installed = {name.lower().replace('-', '_') for name in re.findall(r'(?m)^([\w-]+)\s*[=<>@;]', requirements)}
        self.assertIn('transformers', installed)
        self.assertEqual(set(), set(old_python_start.NOT_INSTALLED) & installed)

    def test_a_problem_makes_the_job_fail(self):
        for part, finder in (('app', 'get_problems_of_running_app'), ('names', 'get_newer_names')):
            for problems in ([], ['a problem']):
                with self.subTest(part=part, problems=problems), patch.object(old_python_start, finder, return_value=problems), \
                        patch.object(python_support, 'get_unsupported_python', return_value={'version': '3.10'}), \
                        redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(bool(problems), bool(old_python_start.main(part)))
                    self.assertEqual(bool(problems), 'a problem' in output.getvalue())

    def test_the_job_says_why_it_exists_and_runs_every_part(self):
        for fact in (python_support.LAST_DAY_OF_OLDER_PYTHON, '/issues/3923', 'Only the owner, on22s'):
            self.assertIn(fact, old_python_start.OLD_PYTHON_PROMISE)
        path = ROOT / '.github/workflows/old-python-start.yml'
        job, = yaml.safe_load(path.read_text(encoding='utf-8'))['jobs'].values()
        for step in job['steps']:
            self.assertFalse(step.get('uses', '').startswith('actions/cache@'))
            self.assertNotIn('cache', step.get('with', {}))
            if step.get('uses', '').startswith('astral-sh/setup-uv@'):
                self.assertIs(False, step['with']['enable-cache'])
        steps = [step for step in job['steps'] if 'run' in step]
        self.assertEqual(['modules', 'app', 'names'], re.findall(r'-m tests\.old_python_start (\w+)', '\n'.join(step['run'] for step in steps)))
        self.assertEqual('failure()', steps[-1]['if'], 'the last step says why the job exists')
        self.assertNotIn('continue-on-error', path.read_text(encoding='utf-8'))
        done = subprocess.run([sys.executable, *re.fullmatch(r'/usr/bin/python3 (-c) "(.*)"', steps[-1]['run']).groups()],
                              cwd=old_python_start.APP, capture_output=True, text=True, timeout=60, check=True)
        promise, _, hint = done.stdout.rstrip('\n').partition('%0A')
        self.assertEqual(f'::error title=The app must start on Python 3.10::{old_python_start.OLD_PYTHON_PROMISE}', promise)
        for fact in ('If this pull request changes nothing of that kind', 'uv pip freeze', 'the last green run'):
            self.assertIn(fact, hint)
        # A pull request that changes one of these files cannot skip the job. PyYAML reads the key "on" as True.
        paths = yaml.safe_load(path.read_text(encoding='utf-8'))[True]['pull_request']['paths']
        self.assertLessEqual({'**.py', 'app/tests/old_python_start.py', 'app/requirements.txt', 'app/constraints-fastapi.txt',
                              '.github/workflows/old-python-start.yml'}, set(paths))
        self.assertEqual(['!app/tests/**'], [name for name in paths if name.startswith('!')])
        install = steps[0]['run'].splitlines()
        self.assertEqual('uv venv --python "$(command -v python)" --seed env', install[0])
        self.assertEqual('uv pip install --python env/bin/python torch==2.14.1 torchvision==0.29.1 '
                         'torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu', install[1])
        self.assertEqual(['uv pip install --python env/bin/python -r requirements.txt',
                          'uv pip install --python env/bin/python --no-deps qwen-tts==0.1.1',
                          'uv pip freeze --python env/bin/python',
                          'env/bin/python ../tools/prepare_librosa_cache.py'], install[2:])
        # tests.yml pins the same ty.
        versions = {version for file in path.parent.glob('*.yml')
                    for version in re.findall(r'\bty(?:@|==)([\d.]+)', file.read_text(encoding='utf-8'))}
        self.assertEqual(1, len(versions), versions)

    def test_a_supported_python_is_an_error(self):
        """Without this, a wrong version in the workflow would pass and prove nothing."""
        done = subprocess.run([sys.executable, '-c', 'import sys\nsys.version_info = (3, 12, 0)\nfrom tests import old_python_start\n'
                               'sys.exit(old_python_start.main("app"))'], cwd=old_python_start.APP, capture_output=True, text=True, timeout=60)
        self.assertEqual((1, 'Python 3.12 is supported. This check is for an older one.\n'), (done.returncode, done.stderr))

    def test_importing_tests_loads_no_repo_module_outside_app_files(self):
        """Importing tests.old_python_start must not pull local_unit_shards or unit_test_sharding into sys.modules."""
        import os
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / 'template'
            (template / 'pkg').mkdir(parents=True)
            (template / 'pkg' / 'fn.nbi').write_bytes(b'i')
            (template / 'pkg' / 'fn.nbc').write_bytes(b'c')
            cold_site = Path(folder) / 'cold_site'
            for subdir in ('core', 'util'):
                pycache = cold_site / 'librosa' / subdir / '__pycache__'
                pycache.mkdir(parents=True)
                (cold_site / 'librosa' / '__init__.py').touch()
                (pycache / 'm.cpython-310.pyc').write_bytes(b'pyc')
            site_dir = Path(folder) / 'child_audit'
            site_dir.mkdir()
            (site_dir / 'sitecustomize.py').write_text('import ci_sparse\n', encoding='utf-8')
            script = (
                "import os, sys\n"
                "from pathlib import Path\n"
                "before = set(sys.modules)\n"
                "preloaded = os.environ.get('AA2_EXPECT_PRELOADED_MODULE')\n"
                "if preloaded:\n"
                "    assert preloaded in before, f'Expected {preloaded} to be preloaded before import tests'\n"
                "from tests import old_python_start as ops\n"
                "assert 'local_unit_shards' not in sys.modules\n"
                "assert 'unit_test_sharding' not in sys.modules\n"
                "app_files = set(ops.get_app_files())\n"
                "leaked = []\n"
                "for name, module in list(sys.modules.items()):\n"
                "    if name in before:\n"
                "        continue\n"
                "    path = Path(vars(module).get('__file__') or '') if hasattr(module, '__dict__') else Path()\n"
                "    if ops.ROOT in path.parents and not {Path(sys.prefix), ops.ROOT / 'app/tests'} & {*path.parents} and path not in app_files:\n"
                "        leaked.append(str(path))\n"
                "assert not leaked, f'Unexpected repo modules loaded by import tests: {leaked}'\n"
            )
            for label, extra_env in (
                    ('default_unset', {}),
                    ('template_set', {'AA2_NUMBA_CACHE_TEMPLATE': str(template)}),
                    ('cold_librosa', {'PYTHONPATH': f'{cold_site}{os.pathsep}{old_python_start.APP}'}),
                    ('preloaded_ci_sparse', {
                        'PYTHONPATH': f'{site_dir}{os.pathsep}{old_python_start.APP}',
                        'AA2_EXPECT_PRELOADED_MODULE': 'ci_sparse',
                    }),
            ):
                with self.subTest(case=label):
                    env = dict(os.environ, **extra_env)
                    env.pop('NUMBA_CACHE_DIR', None)
                    if 'AA2_NUMBA_CACHE_TEMPLATE' not in extra_env:
                        env.pop('AA2_NUMBA_CACHE_TEMPLATE', None)
                    if 'AA2_EXPECT_PRELOADED_MODULE' not in extra_env:
                        env.pop('AA2_EXPECT_PRELOADED_MODULE', None)
                    done = subprocess.run([sys.executable, '-B', '-c', script], cwd=old_python_start.APP,
                                          env=env, capture_output=True, text=True, timeout=60)
                    self.assertEqual(0, done.returncode, done.stdout + done.stderr)


if __name__ == '__main__':
    unittest.main()
