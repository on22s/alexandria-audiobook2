"""The unit suite.

THIS FILE IS LOAD-BEARING AND MUST NOT BE DELETED. `verify_release.py` gates
the build with `unittest discover -s . -p 'test_*.py'`, and unittest will not
recurse into a directory that is not an importable package. Without this file
discovery walks past `tests/` and prints:

    Ran 0 tests in 0.000s

    OK

which `validate_unittest_output` accepted as a pass until the floor check was
added alongside this move. A green build that ran nothing is worse than a red
one, so the floor is the real guard and this file is what keeps it unnecessary.

Being a package also means test modules are imported as `tests.test_x`, so a
module that imports a sibling test must say `from tests.test_support import ...`
rather than `from test_support import ...`.
"""

import atexit
import os
import sys
import tempfile

# macOS hands out temporary folders under /var, a link to /private/var, while
# the code under test reports or requires resolved paths. Give every test, and
# every process a test starts, the resolved folder (#1681, #1682). Linux /tmp is
# not a link, so this changes nothing there.
# The native suite dispatcher needs the original spelling to start fresh test processes.
RUNNER_TEMP_DIR = tempfile.gettempdir()
_resolved = os.path.realpath(RUNNER_TEMP_DIR)
if os.name != 'nt' and _resolved != RUNNER_TEMP_DIR:
    os.environ['TMPDIR'] = _resolved
    tempfile.tempdir = _resolved

# Point the GPU lock at a private temp file for the test process so unit tests
# never take the real queue lock or fail while a GPU job is running (#3439).
# Keep a lock explicitly inherited from a test parent or CPU fixture context so
# subprocess lock checks see the parent's choice without leaking temp folders.
# Tests that check gpu_job.sh's own default pop GPU_LOCK inside a patch.dict().
_TEST_GPU_LOCK_MARKER = 'AA2_TEST_GPU_LOCK_SET'


def _is_inherited_test_gpu_lock():
    env_lock = os.environ.get('GPU_LOCK')
    if not (env_lock and os.environ.get(_TEST_GPU_LOCK_MARKER) == '1'):
        return False
    repo_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    lock_module = sys.modules.get('alexandria_file_lock')
    if lock_module is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'alexandria_file_lock', os.path.join(repo_dir, 'alexandria_file_lock.py'))
        if spec is None or spec.loader is None:
            raise ImportError(f'Cannot load alexandria_file_lock.py from {repo_dir}')
        lock_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lock_module)
    queue_lock = lock_module.get_default_gpu_lock_path(repo_dir)
    return os.path.realpath(env_lock) != os.path.realpath(queue_lock)


if not _is_inherited_test_gpu_lock():
    _gpu_lock_dir = tempfile.TemporaryDirectory(prefix='aa2-test-gpu-lock-')
    atexit.register(_gpu_lock_dir.cleanup)
    os.environ['GPU_LOCK'] = os.path.join(_gpu_lock_dir.name, 'gpu.lock')
    os.environ[_TEST_GPU_LOCK_MARKER] = '1'
    if 'experiments.gpu_guard' in sys.modules:
        sys.modules['experiments.gpu_guard'].default_lock.cache_clear()

# Give each test process its own data folder, so that two of them in one checkout
# never share a task lock or a book lock (#3930). A folder set by the caller stays,
# and a process that a test starts inherits the folder of its parent.
if not os.environ.get('ALEXANDRIA_DATA_DIR', '').strip():
    _test_data_dir = tempfile.TemporaryDirectory(prefix='aa2-test-data-', ignore_cleanup_errors=True)
    atexit.register(_test_data_dir.cleanup)
    os.environ['ALEXANDRIA_DATA_DIR'] = _test_data_dir.name

# Fail every test in which the app gave up on a lock (#3969).
from tests import lock_watch

lock_watch.install()

# The HF runner starts unittest directly. Local shards and their children
# already have a private cache. Seed direct workers from the image template
# or isolate them into a private cache when librosa has no prepared cache
# beside it, preventing concurrent workers from corrupting shared .nbi/.nbc
# files (#4706). This import comes after the lock watch, which replaces the
# functions that the shard runner imports by name.
if not os.environ.get('NUMBA_CACHE_DIR'):
    from local_unit_shards import has_prepared_librosa_cache, prepare_numba_cache
    _numba_template = os.environ.get('AA2_NUMBA_CACHE_TEMPLATE')
    if _numba_template or not has_prepared_librosa_cache():
        _numba_dir = tempfile.TemporaryDirectory(prefix='aa2-test-numba-')
        atexit.register(_numba_dir.cleanup)
        os.environ['NUMBA_CACHE_DIR'] = prepare_numba_cache(_numba_dir.name)
        if _numba_template and os.path.isdir(_numba_template) and not os.environ.get('NUMBA_CPU_NAME'):
            os.environ['NUMBA_CPU_NAME'] = 'generic'
