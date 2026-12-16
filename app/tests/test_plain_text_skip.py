"""#3267: a missing quote split does not by itself prove narration."""
import contextlib
import io
import json
import unittest
from pathlib import Path

from routers import script
from tests.test_issue_2713_recovery_quote_depth import LEAD, _FailedSegment
from tests.test_recovery_validation_matrix import _factory
from three_pass_generate import three_pass_manifest_path


class PlainTextSkipTests(_FailedSegment, unittest.TestCase):
    def test_skip_preserves_plain_text_and_resumes_after_the_failed_chunk(self):
        source = "The rain stopped.  Mara walked home.\n\nShe didn’t turn back."
        harness, path, checkpoint = self._failed_segment(source)
        self.assertEqual(source, checkpoint["failed"]["source"])
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(saved))
        self.assertEqual([{"type": "NARRATOR", "text": source}], saved["segmented"])
        self.assertEqual([1], saved["segment_chunk_counts"])
        self.assertEqual(["narrated_as_is"], saved["resolutions"])
        self.assertEqual(1, saved["chunks_done"])
        self.assertIsNone(saved["failed"])
        retry = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, retry.status_code, retry.text)
        calls = []
        with contextlib.redirect_stdout(io.StringIO()):
            code = harness.worker(harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls),
                                  policy="fail")
        self.assertEqual(0, code)
        self.assertNotIn("segment", calls)
        self.assertEqual([("NARRATOR", source)], [(row["speaker"], row["text"]) for row in harness.rows()])

    def test_skip_distinguishes_plain_text_from_uncertain_or_carried_speech(self):
        for source, options in (
                ("Wait for me.", {}),
                ("‘Wait for me.’", {}),
                ("‘Wait for me.", {}),
                ("＂＂", {"off": ("three_pass_quoted_must_be_spoken", "three_pass_unquoted_must_be_narrator")}),
                (LEAD.format(opener="“") + " and that was all.",
                 {"off": ("three_pass_unquoted_must_be_narrator",), "chunk_size": 520, "fail_when": "that was all"})):
            with self.subTest(source=source):
                harness, path, checkpoint = self._failed_segment(source, **options)
                if "chunk_size" in options:
                    self.assertEqual(3, checkpoint["failed"]["chunk"])
                    self.assertEqual("and the church, and that was all.", checkpoint["failed"]["source"])
                manifest = Path(three_pass_manifest_path(str(harness.script_path)))
                before = path.read_bytes(), manifest.read_bytes()
                response = self._skip(harness, checkpoint)
                if source == "Wait for me.":
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual([{"type": "NARRATOR", "text": source}],
                                     json.loads(path.read_text(encoding="utf-8"))["segmented"])
                    continue
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(before, (path.read_bytes(), manifest.read_bytes()))
