"""Check app/ imports against its requirements files with deptry (#3425).

Two scans, both configured by deptry.toml:

full        app code and app/experiments, against every production
            requirements file deptry.toml names, including
            requirements-experiments.txt. It owns DEP002 (declared but unused),
            which needs all importing code in view.
production  app code only: app/experiments excluded and
            requirements-experiments.txt dropped, so a production import of an
            experiments-only package is still reported. DEP002 is off here
            because packages only experiments import would read as unused.

Run from anywhere with app's interpreter and deptry importable:

    python deptry_check.py

Exit status is 0 only when both scans find nothing. The monthly workflow
.github/workflows/deptry-monthly.yml runs this.
"""
import subprocess  # nosec B404 - runs deptry with this interpreter, no shell
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
CONFIG_NAME = 'deptry.toml'
EXPERIMENTS_REQUIREMENTS = 'requirements-experiments.txt'
EXPERIMENTS_EXCLUDE = 'experiments/'


def get_config(path):
    """Return the [tool.deptry] table of the TOML file at `path`."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: deptry itself depends on tomli.
        import tomli as tomllib
    with open(path, 'rb') as handle:
        return tomllib.load(handle)['tool']['deptry']


def get_scan_arguments(config, config_name=CONFIG_NAME):
    """Return {scan name: deptry arguments} for the full and production scans."""
    full = ['.', '--config', config_name, '--no-ansi']
    requirements = list(config['requirements_files'])
    if EXPERIMENTS_REQUIREMENTS not in requirements:
        raise ValueError(f'{config_name} must list {EXPERIMENTS_REQUIREMENTS} in requirements_files')
    production = full + [
        '--requirements-files', ','.join(name for name in requirements if name != EXPERIMENTS_REQUIREMENTS),
        '--ignore', 'DEP002',
    ]
    # A command-line --extend-exclude replaces the config's list, so repeat it.
    for pattern in [*config.get('extend_exclude', []), EXPERIMENTS_EXCLUDE]:
        production += ['--extend-exclude', pattern]
    return {'full': full, 'production': production}


def main():
    scans = get_scan_arguments(get_config(APP / CONFIG_NAME))
    failed = []
    for name, arguments in scans.items():
        print(f'== deptry {name} scan', flush=True)
        result = subprocess.run([sys.executable, '-m', 'deptry', *arguments], cwd=APP, check=False)  # nosec B603
        if result.returncode != 0:
            failed.append(f'{name} (exit {result.returncode})')
    if failed:
        print('deptry found problems in: ' + ', '.join(failed), file=sys.stderr)
        return 1
    print('deptry: both scans clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
