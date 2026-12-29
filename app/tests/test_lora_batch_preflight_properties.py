"""Property tests for LoRA batch archive preflight lock cleanup (#4461)."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401
from tests.test_lora_batch_preflight import (
    apply_test_training_dependency_fixture,
    batch,
    save_valid_training_zip,
)


class BatchPreflightPropertyTests(unittest.TestCase):
    def setUp(self):
        from tests.test_support import assume_ample_free_disk
        assume_ample_free_disk(self)
        apply_test_training_dependency_fixture(self)

    @given(valid=st.lists(st.booleans(), min_size=1, max_size=4))
    @example(valid=[True, False])
    def test_preflight_removes_extraction_locks_for_valid_and_damaged_archives(self, valid):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as scratch:
            good, bad = Path(tmp) / 'good.zip', Path(tmp) / 'bad.zip'
            save_valid_training_zip(good)
            bad.write_bytes(b'not a zip')
            paths = [str(good if ok else bad) for ok in valid]
            with patch.object(tempfile, 'tempdir', scratch):
                report = batch.get_batch_archive_preflight(paths)
            self.assertEqual([('good.zip', 'clip.wav')] * valid.count(True),
                             [(row['archive'], row['reference']) for row in report['datasets']])
            self.assertEqual(['bad.zip'] * valid.count(False), [row['archive'] for row in report['errors']])
            self.assertEqual([], list(Path(scratch).iterdir()))
