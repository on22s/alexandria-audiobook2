"""Direct CLI runs can inherit a legacy stdout encoding outside the app."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import review_script
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests import test_review_source_spans as spans
from tests.test_voice_feature_benchmark import benchmark


class DirectCliStdoutTests(unittest.TestCase):
    def test_import_leaves_stdout_alone(self):
        for script in (review_script.__file__, benchmark.__file__):
            with self.subTest(script=script), io.TextIOWrapper(io.BytesIO(), encoding="ascii") as stream, \
                    redirect_stdout(stream):
                runpy.run_path(script)
                self.assertIs(sys.stdout, stream)
                self.assertEqual(("ascii", "strict"), (stream.encoding, stream.errors))

    def test_review_reports_failed_batch_and_saves_retry_checkpoint(self):
        for encoding in ("cp932", "ascii", "utf-8"):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp, "book.json")
                rows = [spans.row("Rain fell.")]
                script.write_text(json.dumps(rows), encoding="utf-8")
                data = io.BytesIO()
                with spans.ReviewSourceSpanTests().cli(tmp, None, script=script), \
                        patch.object(review_script, "call_llm_for_entries", return_value=None), \
                        io.TextIOWrapper(data, encoding=encoding, write_through=True) as stream, \
                        redirect_stdout(stream):
                    review_script.main()
                    self.assertEqual(encoding, stream.encoding)
                    message = "FAILED — keeping original entries for batch 1"
                    self.assertIn(message.encode(encoding, "backslashreplace"), data.getvalue())
                checkpoint = Path(review_script._checkpoint_path(str(script)))
                self.assertEqual([1], json.loads(checkpoint.read_bytes())["failed_batches"])
                self.assertEqual(rows, json.loads(script.read_bytes()))

    @given(name=st.text(max_size=32), encoding=st.sampled_from(("cp932", "ascii", "utf-8")))
    @example(name="clip", encoding="cp932")
    @example(name="clip", encoding="ascii")
    @example(name="声", encoding="cp932")
    @example(name="声", encoding="utf-8")
    def test_benchmark_prints_clip_path_and_speedup(self, name, encoding):
        clip = f"clip-{name}.wav"
        result = {"path": clip, "parity_passed": True, "speedup": 1.25,
                  "estimated_replaceable_fraction": 0.5, "features": {}}
        data = io.BytesIO()
        with patch.dict(sys.modules, {"torch": Mock()}), \
                patch.object(sys, "argv", ["benchmark", clip, "--device", "cpu"]), \
                patch.object(benchmark, "benchmark_clip", return_value=result), \
                io.TextIOWrapper(data, encoding=encoding, newline="", write_through=True) as stream, \
                redirect_stdout(stream):
            self.assertEqual(0, benchmark.main())
            self.assertEqual(encoding, stream.encoding)
            message = f"PASS {clip} — 1.25x spectral speedup"
            self.assertIn(message.encode(encoding, "backslashreplace"), data.getvalue())
