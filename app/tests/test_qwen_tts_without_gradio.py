"""qwen-tts is installed without gradio, which would bring back an older Pillow.

gradio 6.17.3 needs Pillow below 13. pip then replaces a newer Pillow without an
error, so each place that installs qwen-tts has to say --no-deps, and
requirements.txt has to name the packages that qwen-tts would otherwise bring.
"""
import ast
from importlib import metadata
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

from packaging.requirements import Requirement

import local_unit_shards
from tests.test_support import app_python_files
from tests.xplat_native import SUITES

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
READMES = ('README.md', 'README_CN.md', 'README_ES.md', 'README_JA.md')
# What the metadata of qwen-tts 0.1.1 asks for. torch.js installs torchaudio for the GPU.
QWEN_TTS_NEEDS = {'transformers': '4.57.3', 'accelerate': '1.12.0', 'gradio': None, 'librosa': None,
                  'torchaudio': None, 'soundfile': None, 'sox': None, 'onnxruntime': None, 'einops': None}
FROM_ELSEWHERE = {'gradio', 'torchaudio'}


def get_canonical_name(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def get_requirements(path, python):
    """The requirements of a file that apply to this Python version, by name."""
    lines = [line.partition(' #')[0].strip() for line in path.read_text(encoding='utf-8').splitlines()]
    requirements = [Requirement(line) for line in lines if line and not line.startswith(('#', '-'))]
    environment = {'python_version': python, 'python_full_version': f'{python}.0', 'sys_platform': 'linux',
                   'platform_system': 'Linux', 'platform_machine': 'x86_64', 'os_name': 'posix'}
    return {get_canonical_name(item.name): item for item in requirements
            if not item.marker or item.marker.evaluate(environment)}


def get_installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def get_qwen_tts_installs(text):
    """The commands in a file that install qwen-tts. test_colab_installation runs those of the notebook."""
    text = re.sub(r'\\\r?\n', ' ', text).replace('&&', '\n')
    return [command for command in re.findall(r'(?m)^.*\bpip\b.*\binstall\b.*$', text) if 'qwen-tts' in command]


class QwenTtsInstallTests(unittest.TestCase):
    def get_installs(self):
        texts = {name: (ROOT / name).read_text(encoding='utf-8') for name in ('install.js', 'Dockerfile', *READMES)}
        texts.update({str(path.relative_to(ROOT)): path.read_text(encoding='utf-8')
                      for path in sorted((ROOT / '.github/workflows').glob('*.yml'))})
        return {name: get_qwen_tts_installs(text) for name, text in texts.items()}

    def test_every_command_leaves_out_its_dependencies(self):
        installs = self.get_installs()
        self.assertEqual([], [name for name in ('install.js', 'Dockerfile', 'README.md') if not installs[name]])
        for name, commands in installs.items():
            for command in commands:
                with self.subTest(file=name, command=command):
                    self.assertRegex(command, r'(?<!\S)--no-deps(?!\S)')
                    self.assertIn('qwen-tts==0.1.1', command)
                    # The option applies to the whole command, so nothing else may be in it.
                    self.assertNotRegex(command, r'(?<!\S)-r(?!\S)')

    def test_readmes_install_the_requirements_first_and_remove_gradio_on_an_update(self):
        text = (ROOT / 'README.md').read_text(encoding='utf-8')
        section = text.split('### Windows without Pinokio: move to Python 3.14')[1].split('\n### ')[0]
        commands = re.findall(r'(?m)^ *env\\Scripts\\python -m pip (.+)$', section)
        install = ['install -r requirements.txt', 'install --no-deps qwen-tts==0.1.1']
        self.assertEqual([*install, 'uninstall -y gradio orjson', *install],
                         [command for command in commands if 'torch' not in command])
        for name in READMES[1:]:
            with self.subTest(file=name):
                self.assertEqual(2, (ROOT / name).read_text(encoding='utf-8').count(
                    '(README.md#windows-without-pinokio-move-to-python-314)'))

    def test_requirements_name_what_qwen_tts_needs_except_gradio(self):
        expected_versions = {
            '3.10': {'transformers': '4.57.3', 'accelerate': '1.12.0'},
            '3.11': {'transformers': '5.27.1', 'accelerate': '1.16.0'},
            '3.12': {'transformers': '5.27.1', 'accelerate': '1.16.0'},
            '3.14': {'transformers': '5.27.1', 'accelerate': '1.16.0'},
        }
        for python in ('3.10', '3.11', '3.12', '3.14'):
            found = get_requirements(APP / 'requirements.txt', python)
            for name, version in QWEN_TTS_NEEDS.items():
                with self.subTest(python=python, package=name):
                    self.assertEqual(name not in FROM_ELSEWHERE, name in found)
                    if version:
                        want = expected_versions[python].get(name, version)
                        self.assertEqual(f'=={want}', str(found[name].specifier))
            self.assertNotIn('orjson', found)
            self.assertNotIn('meteorjson', found)

    def test_only_python_310_keeps_the_older_pillow(self):
        """Pillow 13 has no build for Python 3.10."""
        for python, version in (('3.10', '==12.3.0'), ('3.11', '==13.0.0'), ('3.12', '==13.0.0'), ('3.14', '==13.0.0')):
            with self.subTest(python=python):
                self.assertEqual(version, str(get_requirements(APP / 'requirements.txt', python)['pillow'].specifier))
                # matplotlib brings it here, so an existing environment keeps an old one without this line.
                preparer = get_requirements(ROOT / 'requirements-preparer.txt', python).get('pillow')
                self.assertEqual('>=13.0.0' if python != '3.10' else None, preparer and str(preparer.specifier))

    def test_the_other_files_that_pin_pillow_have_the_same_version(self):
        current = str(get_requirements(APP / 'requirements.txt', '3.14')['pillow'].specifier)
        files = [*(ROOT / '.github/workflows').glob('*.yml'), *APP.glob('requirements-*.txt')]
        pins = {path.name: set(re.findall(r'(?i)(?<![\w-])pillow(==[\d.]+)', path.read_text(encoding='utf-8'))) for path in files}
        for name, suite in SUITES.items():
            pins[name] = {pin for step in suite['steps'] for pin in re.findall(r'(?i)(?<![\w-])pillow(==[\d.]+)', step['run'])}
        self.assertLessEqual({'tests.yml', 'sound-assets', 'qwen-readalong', 'requirements-hypfuzz.txt'},
                             {name for name, versions in pins.items() if versions})
        self.assertEqual({}, {name: versions for name, versions in pins.items() if versions - {current}})

    def test_the_app_never_imports_what_only_the_test_server_needs(self):
        absent = {get_canonical_name(name) for name in
                  get_requirements(APP / 'requirements-test-gradio.txt', '3.14')} - {'pytz'}
        files = [path for path in app_python_files(APP)
                 if not {'tests', 'experiments'} & set(path.relative_to(APP).parts[:-1])]
        self.assertGreater(len(files), 100)
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                names = ([item.name for item in node.names] if isinstance(node, ast.Import)
                         else [node.module or ''] if isinstance(node, ast.ImportFrom) and not node.level else [])
                for name in names:
                    self.assertNotIn(get_canonical_name(name.partition('.')[0]), absent, f'{path.name}:{node.lineno}')


class TestServerRequirementTests(unittest.TestCase):
    """The tests that start a gradio server need all of it, and the Pillow that the app uses."""

    def test_every_workflow_installs_it_after_the_other_packages_and_without_dependencies(self):
        import yaml
        found = set()
        for path in sorted((ROOT / '.github/workflows').glob('*.yml')):
            for name, job in yaml.safe_load(path.read_text(encoding='utf-8')).get('jobs', {}).items():
                commands = [line for step in job.get('steps', []) for line in step.get('run', '').splitlines()
                            if re.search(r'pip3? install .*-r \S*requirements', line)]
                names = [re.findall(r'-r \S*?(requirements[\w-]*\.txt)', line) for line in commands]
                if ['requirements-test-gradio.txt'] not in names:
                    continue
                found.add((path.name, name))
                with self.subTest(workflow=path.name):
                    position = names.index(['requirements-test-gradio.txt'])
                    self.assertIn(' --no-deps ', commands[position])
                    self.assertLessEqual({'requirements.txt', 'requirements-test.txt'},
                                         {name for command in names[:position] for name in command})
        self.assertEqual(
            {('tests.yml', 'unit'), ('tests.yml', 'sparse-census'), ('tests.yml', 'seed-linux-cache'),
             ('mutation.yml', 'mutation'), ('test-env-image.yml', 'publish-test-env')},
            found,
            'tests.yml, mutation.yml, and test-env-image.yml install the test server',
        )

    def test_the_other_requirement_files_do_not_bring_the_server(self):
        """pip would then replace Pillow in every test job, and no command would fail."""
        for name in ('requirements-test.txt', 'requirements-mutation.txt'):
            with self.subTest(file=name):
                self.assertNotIn('gradio', get_requirements(APP / name, '3.14'))

    def test_the_local_run_names_both_commands(self):
        with patch.object(local_unit_shards.metadata, 'version', return_value='0'), \
             self.assertRaises(RuntimeError) as caught:
            local_unit_shards.run_local_unit_tests(ROOT, workers=2)
        self.assertRegex(str(caught.exception), r'pip install -r "\S*requirements-test\.txt"')
        self.assertRegex(str(caught.exception), r'pip install --no-deps -r "\S*requirements-test-gradio\.txt"')

    def test_nothing_that_the_server_needs_is_missing(self):
        """--no-deps installs no missing package and reports none, so this looks for them."""
        current_python = f'{sys.version_info.major}.{sys.version_info.minor}'
        packages = get_requirements(APP / 'requirements-test-gradio.txt', current_python)
        self.assertIn('gradio', packages)
        wanted = [('requirements-test-gradio.txt', requirement) for requirement in packages.values()]
        for package in packages:
            if get_installed_version(package):
                wanted += [(package, requirement) for requirement in map(Requirement, metadata.requires(package) or ())
                           if not requirement.marker or requirement.marker.evaluate({'extra': ''})]
        wrong = [(source, get_canonical_name(requirement.name), get_installed_version(requirement.name))
                 for source, requirement in wanted
                 if not get_installed_version(requirement.name)
                 or get_installed_version(requirement.name) not in requirement.specifier]
        pillow = metadata.version('pillow')
        gradio_version = get_installed_version('gradio')
        pillow_ok = pillow == '12.3.0' or (gradio_version and gradio_version != '6.17.3')
        self.assertEqual([] if pillow_ok else [('gradio', 'pillow', pillow)], wrong)


QWEN_ASR_NEEDS = {
    'transformers': '4.57.6', 'accelerate': '1.12.0', 'nagisa': '0.2.11', 'soynlp': '0.0.493',
    'librosa': None, 'soundfile': None, 'nvidia-ml-py': None, 'cuda-bindings': None,
}
QWEN_ASR_EXCLUDED = {'qwen-asr', 'gradio', 'orjson', 'pillow', 'flask', 'pytz', 'qwen-omni-utils', 'sox'}


def get_qwen_asr_installs(text):
    """The commands in a file that install qwen-asr."""
    text = re.sub(r'\\\r?\n', ' ', text).replace('&&', '\n')
    return [command for command in re.findall(r'(?m)^.*\bpip\b.*\binstall\b.*$', text) if 'qwen-asr' in command]


class QwenAsrInstallTests(unittest.TestCase):
    """qwen-asr 0.0.6 brings gradio, orjson and Pillow < 13 unless installed with --no-deps."""

    def test_requirements_qwen_names_only_what_the_aligner_needs(self):
        for python in ('3.10', '3.12', '3.14'):
            found = get_requirements(APP / 'requirements-qwen.txt', python)
            for name, version in QWEN_ASR_NEEDS.items():
                with self.subTest(python=python, package=name):
                    self.assertIn(name, found)
                    if version:
                        self.assertEqual(f'=={version}', str(found[name].specifier))
            for excluded in QWEN_ASR_EXCLUDED:
                with self.subTest(python=python, excluded=excluded):
                    self.assertNotIn(excluded, found)

    def test_every_qwen_asr_install_command_leaves_out_its_dependencies(self):
        files = {'app/requirements-qwen.txt': (APP / 'requirements-qwen.txt').read_text(encoding='utf-8'),
                 'docs/readalong.md': (ROOT / 'docs/readalong.md').read_text(encoding='utf-8')}
        for name, text in files.items():
            commands = get_qwen_asr_installs(text)
            self.assertTrue(commands, f'no qwen-asr install command found in {name}')
            for command in commands:
                with self.subTest(file=name, command=command):
                    self.assertRegex(command, r'(?<!\S)--no-deps(?!\S)')
                    self.assertIn('qwen-asr==0.0.6', command)
                    self.assertNotRegex(command, r'(?<!\S)-r(?!\S)')
            # transformers 4.57.6 refuses huggingface_hub 1.0 and newer.
            self.assertEqual({'"huggingface_hub[cli]<1"'}, set(re.findall(r'"huggingface_hub[^"]*"', text)), name)


if __name__ == '__main__':
    unittest.main()
