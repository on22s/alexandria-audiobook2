"""two_stage_attribution can score a hosted API, and still guards the local card.

The harness hardcoded api_key "local" and always demanded a free local GPU, so it
could not produce a cloud reference on WP2021 even though lora_serving_eval can.
The hosted path mirrors lora_serving_eval: key from an environment variable, the
provider body merged through the product's ConfiguredOpenAI, no GPU guard.
"""
import contextlib
import io
import unittest
from unittest.mock import patch

import httpx2
from openai import InternalServerError

import llm_provider
from experiments import two_stage_attribution as ts

CONFLICT = "Conflicting thinking settings: enable_thinking=false with reasoning_effort=low."


class HostedClientTests(unittest.TestCase):

    def test_a_local_endpoint_still_takes_the_gpu_guard(self):
        with patch.object(ts, "require_free_gpu", side_effect=RuntimeError("card busy")):
            with self.assertRaises(RuntimeError):
                ts.build_client("http://127.0.0.1:8090/v1")

    def test_a_hosted_endpoint_skips_the_guard_and_uses_the_key(self):
        with patch.object(ts, "require_free_gpu", side_effect=RuntimeError("card busy")):
            client = ts.build_client("https://api.example.com/v1", api_key="sk-test", hosted=True)
        self.assertEqual("sk-test", client.api_key)
        self.assertIsInstance(client, llm_provider.OpenAI)

    def test_the_provider_body_is_merged_into_each_request(self):
        seen = {}

        class FakeCompletions:
            def create(self, **kw):
                seen.update(kw)
                return "ok"

        class FakeChat:
            completions = FakeCompletions()

        class FakeOpenAI:
            def __init__(self, **kw):
                self.api_key = kw.get("api_key")
                self.chat = FakeChat()

        with patch.object(ts, "require_free_gpu"), patch.object(llm_provider, "OpenAI", FakeOpenAI):
            client = ts.build_client("https://api.example.com/v1", api_key="k", hosted=True,
                                     extra_body={"thinking": {"type": "disabled"}})
            client.chat.completions.create(model="m", messages=[],
                                           extra_body={"reasoning_effort": "none"})
        self.assertEqual({"type": "disabled"}, seen["extra_body"]["thinking"])
        self.assertEqual("none", seen["extra_body"]["reasoning_effort"])

    def _run_http_500_case(self, message, *, extra_body=None):
        calls = []
        real_openai = llm_provider.OpenAI

        def respond(_request):
            calls.append(1)
            return httpx2.Response(500, json={"error": {"message": message}})

        with httpx2.Client(transport=httpx2.MockTransport(respond)) as transport:
            def make_client(**kw):
                return real_openai(**kw, http_client=transport)

            with patch.object(ts, "require_free_gpu"), \
                    patch.object(llm_provider, "OpenAI", side_effect=make_client), \
                    patch("time.sleep"):
                client = ts.build_client("https://api.example.com/v1", api_key="sk-test",
                                         hosted=True, extra_body=extra_body)
                with self.assertRaises(InternalServerError):
                    client.chat.completions.create(
                        model="synth-model",
                        messages=[{"role": "user", "content": "Who spoke this synthetic line?"}],
                        extra_body={"reasoning_effort": "low"},
                    )
        return len(calls)

    def test_thinking_conflict_500_sends_one_request(self):
        self.assertEqual(1, self._run_http_500_case(CONFLICT))
        self.assertEqual(1, self._run_http_500_case(CONFLICT, extra_body={"thinking": {"type": "disabled"}}))

    def test_ordinary_500_is_retried(self):
        self.assertEqual(3, self._run_http_500_case("temporary backend error"))
        self.assertEqual(3, self._run_http_500_case("temporary backend error",
                                                    extra_body={"thinking": {"type": "disabled"}}))

    def test_reasoning_help_lists_off(self):
        buf = io.StringIO()
        with patch("sys.argv", ["two_stage_attribution.py", "--help"]), \
                contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                ts.main()
        self.assertEqual(0, ctx.exception.code)
        self.assertIn("none|off|low|medium|high", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
