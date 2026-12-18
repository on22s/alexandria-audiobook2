"""Shared argument parsing and private CPU lock helpers for isolated API runs.

Lives outside ``tests/`` so ``run_isolated_api_tests.py`` (including ``--full``
GPU runs) never imports the ``tests`` package or triggers test-suite setup.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


TEST_GPU_LOCK_MARKER = 'AA2_TEST_GPU_LOCK_SET'


def parse_api_test_arguments(argv=None):
    """Keep the client and isolated runner's quick/full dispatch identical."""
    parser = argparse.ArgumentParser(description="Alexandria API test suite")
    parser.add_argument("--url", default="http://127.0.0.1:4200",
                        help="Server URL (default: http://127.0.0.1:4200)")
    parser.add_argument("--full", action="store_true",
                        help="Include TTS/LLM-dependent tests")
    parser.add_argument("--json-summary", metavar="PATH",
                        help="Write a machine-readable test summary to PATH")
    return parser.parse_args(argv)


@contextmanager
def use_private_cpu_fixture_lock():
    """Select a real private lease for model-free CPU fixtures.

    Real GPU/model work must retain the normal shared lease. These CPU fixtures
    acquire the unchanged native lock on their own path, without claiming to
    inherit the caller's ownership.
    """
    with tempfile.TemporaryDirectory(prefix='aa2-cpu-fixture-lock-') as directory:
        lock = Path(directory) / 'gpu.lock'
        updates = {
            'GPU_LOCK': str(lock),
            'ALEXANDRIA_GPU_LOCK_HELD': '0',
            TEST_GPU_LOCK_MARKER: '1',
        }
        previous = {key: os.environ[key] for key in updates if key in os.environ}
        os.environ.update(updates)
        try:
            yield lock
        finally:
            for key in updates:
                if key in previous:
                    os.environ[key] = previous[key]
                else:
                    os.environ.pop(key, None)
