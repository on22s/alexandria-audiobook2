"""Permanent API refusals stop segmentation without subdividing synthetic text."""
import contextlib
import io
import tempfile
from pathlib import Path
import unittest

import httpx2
from openai import OpenAI

from generate_script import LLMGenParams
import three_pass_generate as tp


class PermanentSegmentApiErrorTests(unittest.TestCase):
    def test_permanent_refusals_stop_the_run_with_the_specific_error(self):
        for status in (400, 401):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                requests = []

                def refuse(request, requests=requests, status=status):
                    requests.append(request)
                    return httpx2.Response(status, json={"error": {
                        "message": "synthetic permanent refusal", "type": "invalid_request_error"}})

                with OpenAI(api_key="synthetic", base_url="http://fixture.invalid/v1", max_retries=0,
                            http_client=httpx2.Client(transport=httpx2.MockTransport(refuse))) as client, \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError) as failure:
                        tp.run_three_pass(
                            client, "fixture", "A synthetic sentence. " * 220,
                            LLMGenParams(max_tokens=500, segmentation="llm", structured_output="off"),
                            10000, output_path=str(Path(tmp) / "synthetic.json"))
                self.assertEqual(len(requests), 1)
                self.assertIn("synthetic permanent refusal", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
