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
_resolved = os.path.realpath(tempfile.gettempdir())
if os.name != 'nt' and _resolved != tempfile.gettempdir():
    os.environ['TMPDIR'] = _resolved
    tempfile.tempdir = _resolved

# Point the GPU lock at a private temp file for the test process so unit tests
# never take the real queue lock or fail while a GPU job is running (#3439).
# Keep a lock explicitly inherited from a test parent or CPU fixture context so
# subprocess lock checks see the parent's choice without leaking temp folders.
# Tests that check gpu_job.sh's own default pop GPU_LOCK inside a patch.dict().
_TEST_GPU_LOCK_MARKER = 'AA2_TEST_GPU_LOCK_SET'
if not (os.environ.get('GPU_LOCK') and os.environ.get(_TEST_GPU_LOCK_MARKER) == '1'):
    _gpu_lock_dir = tempfile.TemporaryDirectory(prefix='aa2-test-gpu-lock-')
    atexit.register(_gpu_lock_dir.cleanup)
    os.environ['GPU_LOCK'] = os.path.join(_gpu_lock_dir.name, 'gpu.lock')
    os.environ[_TEST_GPU_LOCK_MARKER] = '1'
    if 'experiments.gpu_guard' in sys.modules:
        sys.modules['experiments.gpu_guard'].default_lock.cache_clear()
