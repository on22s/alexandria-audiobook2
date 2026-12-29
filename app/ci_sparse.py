"""Detect tests that need the runtime tree, including reads in Python children."""
import os
from pathlib import Path
import sys


_PATH_EVENTS = {
    'open', 'os.listdir', 'os.scandir', 'glob.glob', 'glob.glob/2',
    'pathlib.Path.glob', 'pathlib.Path.rglob', 'os.walk', 'os.mkdir',
    'os.remove', 'os.rename',
}


def install_guard(root, sentinel, *, observe=False):
    """Record before raising. Tests and their subprocesses can catch exceptions."""
    runtime = os.path.join(root, 'ab_test_runtime')
    append = os.open
    write = os.write
    close = os.close

    def targets_runtime(value, base=None):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return False
        path = os.fsdecode(value)
        if base is not None:
            path = os.path.join(os.fsdecode(base), path)
        if 'ab_test_runtime' not in path and os.path.isabs(path):
            return False
        try:
            path = os.path.abspath(path)
        except OSError:
            # os.getcwd fails once the current folder is deleted. That error must not
            # leave the hook: tempfile reads FileNotFoundError as an already removed file.
            return False
        return path == runtime or path.startswith(runtime + os.sep)

    def audit(event, args):
        if event in _PATH_EVENTS:
            hit = targets_runtime(args[0])
            if event == 'os.rename':
                hit |= targets_runtime(args[1])
            elif event == 'glob.glob/2' and args[2] is not None:
                hit |= targets_runtime(args[0], args[2])
            elif event in ('pathlib.Path.glob', 'pathlib.Path.rglob'):
                hit |= targets_runtime(args[1], args[0])
        elif event in ('subprocess.Popen', '_posixsubprocess.fork_exec'):
            if event == 'subprocess.Popen':
                executable, argv, cwd = args[:3]
            else:
                executables, argv, _ = args
                executable = executables[0] if executables else None
                cwd = None
            hit = targets_runtime(cwd) or targets_runtime(executable, cwd)
            if isinstance(argv, (tuple, list)):
                hit |= any(targets_runtime(arg, cwd) for arg in argv)
        else:
            return
        if hit:
            fd = append(sentinel, os.O_WRONLY | os.O_APPEND)
            try:
                write(fd, (event + '\n').encode('ascii'))
            finally:
                close(fd)
            if not observe:
                raise AssertionError(f'{event} needs {runtime}. Pin this module to shard 1.')

    sys.addaudithook(audit)


def guard_worker(sentinel, *, observe=False):
    """Instrument this interpreter before discovery and ordinary Python children."""
    root = str(Path(__file__).resolve().parent.parent)
    directory = sentinel.parent / 'child-audit'
    directory.mkdir()
    (directory / 'sitecustomize.py').write_text(
        'from ci_sparse import install_guard\n'
        f'install_guard({root!r}, {str(sentinel)!r}, observe={observe!r})\n', encoding='utf-8')
    search = os.environ.get('PYTHONPATH') or str(Path(root) / 'app')
    os.environ['PYTHONPATH'] = os.pathsep.join([str(directory), search])
    install_guard(root, sentinel, observe=observe)
