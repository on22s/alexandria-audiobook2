"""Select native checks for a PR and run each suite in its own worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from local_unit_shards import cache_common_directory, prepare_worker_environment


APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
SUITES = json.loads(Path(__file__).with_name('xplat_suites.json').read_text(encoding='utf-8'))
SHARED = ('.github/workflows/xplat-native.yml', 'app/tests/xplat_native.py',
          'app/tests/xplat_suites.json', 'app/local_unit_shards.py')
AUDIO = {'qwen-readalong', 'sound-assets', 'external-tts-lifetime'}


def select_suites(event, payload, root=ROOT):
    """Match both sides of renames. A missing diff must never turn into a green empty run."""
    if event == 'merge_group':
        return list(SUITES)
    pr = payload['pull_request']
    revision = f"{pr['base']['sha']}...{pr['head']['sha']}"
    selected = []
    for name, suite in SUITES.items():
        # All filters are positive, root-relative * and ** globs.
        patterns = [':(top,glob)' + path for path in (*SHARED, *suite['paths'])]
        result = subprocess.run(['git', 'diff', '--quiet', '--no-renames', revision, '--', *patterns],
                                cwd=root, timeout=60)
        if result.returncode == 1:
            selected.append(name)
        elif result.returncode:
            raise RuntimeError(f'git diff failed for {name} (exit {result.returncode})')
    # GitHub can start a filtered workflow even without a path match on very large PRs.
    return selected or list(SUITES)


def get_steps(suite, windows):
    conditions = {None: True, "runner.os == 'Windows'": windows, "runner.os != 'Windows'": not windows}
    return [step for step in suite['steps'] if conditions[step.get('if')]]


def run_suite(name, common):
    suite = SUITES[name]
    deadline = time.monotonic() + 60 * suite['timeout-minutes']
    with tempfile.TemporaryDirectory(prefix='xp-') as folder:
        directory = Path(folder).resolve()
        temporary = directory / 'tmp'
        temporary.mkdir()
        env = prepare_worker_environment(APP, directory, common, temporary)
        if name == 'qwen-readalong':
            env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONOPTIMIZE='0')

        def run(command, cwd=APP):
            print(f'[{name}] {shlex.join(command)}', flush=True)
            result = subprocess.run(command, cwd=cwd, env=env, timeout=deadline - time.monotonic(),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            output = result.stdout.decode('utf-8', errors='replace')
            print(output, flush=True)
            result.check_returncode()
            if 'unittest' in command:
                if not re.search(r'^Ran [1-9]\d* tests? in ', output, re.MULTILINE) or 'skipped=' in output:
                    raise RuntimeError(f'{name} must run tests without skips')

        python = sys.executable
        if name in AUDIO:
            venv = directory / 'env'
            run(['uv', 'venv', '--python', python, str(venv)])
            python = str(venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
            env['PATH'] = str(Path(python).parent) + os.pathsep + env['PATH']
        for step in get_steps(suite, os.name == 'nt'):
            print(f"[{name}] {step['name']}", flush=True)
            for line in step['run'].splitlines():
                command = shlex.split(line)
                if command[0] == 'python':
                    command[0] = python
                elif command[:3] == ['uv', 'pip', 'install']:
                    command[3:3] = ['--python', python]
                elif command[0] == 'npm':
                    command[0] = shutil.which('npm') or 'npm'
                run(command, ROOT / step.get('cwd', 'app'))


def run_suites(names, workers):
    if not names or set(names) - SUITES.keys():
        raise ValueError(f'Invalid suite selection: {names}')
    common = str(cache_common_directory(ROOT))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {name: pool.submit(run_suite, name, common) for name in names}
        failed = []
        for name, job in jobs.items():
            if error := job.exception():
                print(f'::error title={name}::{error}', flush=True)
                failed.append(name)
    if failed:
        raise RuntimeError(f"Failed native suites: {', '.join(failed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'run'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'select':
        payload = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text(encoding='utf-8'))
        names = select_suites(os.environ['GITHUB_EVENT_NAME'], payload)
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
            print('suites=' + ' '.join(names), file=output)
            print('audio=' + str(bool(AUDIO.intersection(names))).lower(), file=output)
            print('node=' + str('reports-checkjs' in names).lower(), file=output)
    else:
        run_suites(os.environ['XPLAT_SUITES'].split(), args.workers)


if __name__ == '__main__':
    main()
