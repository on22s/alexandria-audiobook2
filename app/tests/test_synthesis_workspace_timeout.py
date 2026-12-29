"""Registry timeouts must be valid before a workspace can be created."""
from pathlib import Path
import sys
import tempfile
import unittest

from hypothesis import example, given, strategies as st

from synthesis_workspace import SynthesisWorkspaceRegistry
from tests import hypothesis_profile  # noqa: F401 - installs the shared profile


class RegistryTimeoutTests(unittest.TestCase):
    @given(timeout=st.one_of(st.integers(max_value=-1), st.floats(max_value=0, exclude_max=True),
                             st.text(max_size=20)))
    @example(timeout=-1)
    @example(timeout=-0.01)
    @example(timeout=float('nan'))
    @example(timeout=float('inf'))
    @example(timeout=float('-inf'))
    @example(timeout=10**400)
    @example(timeout=True)
    @example(timeout=False)
    @example(timeout=None)
    @example(timeout='5')
    @example(timeout=object())
    def test_invalid_timeout_fails_at_construction(self, timeout):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for create in (True, False):
                with self.assertRaisesRegex(ValueError, 'lock_timeout'):
                    SynthesisWorkspaceRegistry(root, create=create, lock_timeout=timeout)
                self.assertEqual([], list(root.iterdir()))

    def test_zero_and_positive_timeouts_are_preserved(self):
        for timeout in (0, 0.0, 0.125, 5, 5.0, sys.float_info.max):
            with self.subTest(timeout=timeout):
                registry = SynthesisWorkspaceRegistry('.', lock_timeout=timeout)
                self.assertEqual(timeout, registry.lock_timeout)
