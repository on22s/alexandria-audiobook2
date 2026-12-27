"""Offline request and refusal contracts for profile reasoning effort."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx2
from openai import InternalServerError

from config_settings import LLMConfig
from experiments import lora_serving_eval as serving
from generate_script import LLMGenParams, call_llm_for_entries
import llm_provider
from routers import system
import julie_llm_diagnostics
from tests import test_llm_profile_requests_js as setup
from tests.test_llm_provider import iter_ambiguous_effort_errors
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


UNSUPPORTED = 'reasoning_effort "medium" is not supported by the chat template'
LEVELS = UNSUPPORTED + ', supported levels: low, high, xhigh'
CONFLICT = 'Conflicting thinking settings: enable_thinking=false with reasoning_effort=low.'
PROFILE = dict(base_url="http://localhost:1234/v1", api_key="fixture", model_name="qwen4")
STATIC = Path(__file__).resolve().parents[1] / "static"


class ReasoningEffortTests(unittest.TestCase):
    def test_setup_off_and_translated_refusal(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        options = html.split('id="llm-reasoning-effort">')[1].split('</select>')[0]
        for value in ("none", "off"):
            self.assertIn(f'value="{value}" data-i18n="setup.llm.llm-reasoning-effort.option.{value}"', options)
        setup.LlmProfileRequestJsTests().run_js("""
element('llm-reasoning-effort').value='off';
ctx.syncCurrentLlmProfile();
ctx.populateLlmInputs('remote');
ctx.populateLlmInputs('local');
for (const item of Object.values(elements)) { item.value = String(item.value); }
assert.strictEqual(ctx.getEditedLlmProfile().reasoning_effort,'off');
ctx.formatServerValues=(key,english,values)=>key+' '+values.levels;
ctx.API.post=async()=>({ok:false,step:'completion',error:'fallback',
    message_key:'error.llm.effort_levels',message_values:{levels:'high, low'}});
await ctx.testLlmConnection();
assert.match(element('llm-test-result').innerHTML,/error.llm.effort_levels high, low/);
""")

    def test_off_preserves_sampling_and_distinct_wire_values(self):
        requests = []

        def respond(request):
            requests.append(request.content)
            return httpx2.Response(200, json={"choices": []})

        with httpx2.Client(transport=httpx2.MockTransport(respond)) as transport:
            sdk = llm_provider.OpenAI(api_key="fixture", http_client=transport)
            for effort in ("medium", "none", "off"):
                profile = LLMConfig(**PROFILE, reasoning_effort=effort).model_dump()
                with patch.object(llm_provider, "OpenAI", return_value=sdk):
                    client = llm_provider.make_llm_client(profile, timeout=5)
                client.chat.completions.create(
                    model="qwen4", messages=[{"role": "user", "content": "Hello"}],
                    temperature=0, max_tokens=8)
                self.assertEqual(
                    b'{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],'
                    b'"max_tokens":8,"temperature":0,"reasoning_effort":"' + effort.encode() + b'"}',
                    requests[-1])
            client.chat.completions.create(model="gpt-5", messages=[], temperature=0.3)
            self.assertEqual(0.3, json.loads(requests[-1])["temperature"])

    def test_serving_cli_forwards_off_and_uses_provider_retry_policy(self):
        class StopAfterParsing(Exception):
            pass

        with patch("sys.argv", ["eval", "--base-only", "--reasoning-effort", "off"]), \
                patch.object(serving, "OpenAI") as constructor, \
                patch.object(serving, "get_eval_metadata", side_effect=StopAfterParsing) as metadata:
            with self.assertRaises(StopAfterParsing):
                serving.main()
            constructor.assert_called_once()
            self.assertEqual("off", metadata.call_args.args[2])
        self.assertIs(llm_provider.OpenAI, serving.OpenAI)

    def test_connection_test_returns_safe_keyed_feedback(self):
        app = FastAPI()
        app.include_router(system.router)
        for status, effort, message, key, values in (
                (400, "medium", LEVELS, "effort_levels", {"levels": "low, high, xhigh"}),
                (400, "off", UNSUPPORTED.replace("medium", "off"), "effort_unsupported", {}),
                (500, "low", CONFLICT, "thinking_disabled", {})):
            calls = []

            def respond(request, calls=calls, status=status, message=message):
                if request.method == "GET":
                    return httpx2.Response(200, json={"data": [{"id": "qwen4"}]})
                calls.append(json.loads(request.content)["reasoning_effort"])
                return httpx2.Response(status, json={"error": {"message": message, "debug": "private"}})

            with self.subTest(status=status, effort=effort), TestClient(app) as http, \
                    httpx2.Client(transport=httpx2.MockTransport(respond)) as transport, \
                    patch.object(llm_provider, "OpenAI", return_value=llm_provider.OpenAI(
                        api_key="fixture", http_client=transport)), \
                    patch.object(system, "claim_gpu_task", return_value="claim"), \
                    patch.object(system, "release_gpu_task_claim") as release, \
                    patch.object(julie_llm_diagnostics, "_log_llm_failure", return_value="log"), \
                    patch("time.sleep"):
                result = http.post("/api/llm/test", json={**PROFILE, "reasoning_effort": effort}).json()
                self.assertEqual([effort], calls)
                release.assert_called_once_with("llm_test", "claim")
                self.assertFalse(result["ok"])
                self.assertEqual("completion", result["step"])
                self.assertEqual("error.llm." + key, result["message_key"])
                self.assertEqual(values, result["message_values"])
                self.assertNotIn("private", str(result))
                english = json.loads((STATIC / "i18n/ui.en.json").read_text(encoding="utf-8"))
                self.assertEqual(english[result["message_key"]].format(**values), result["error"])

    def test_generation_stops_before_retry_pause_or_failover(self):
        for status, message, key, expected in (
                (400, LEVELS, "effort_levels", "low, high, xhigh"),
                (422, UNSUPPORTED + " with response_format", "effort_unsupported", "Server default"),
                (500, CONFLICT, "thinking_disabled", "enable_thinking=false"),
                (500, "\ufeff" + CONFLICT, "thinking_disabled", "enable_thinking=false")):
            calls, attempts = [], []

            def respond(request, calls=calls, status=status, message=message):
                calls.append(request)
                return httpx2.Response(status, headers={"x-should-retry": "true"}, text=message)

            with self.subTest(status=status, message=message), \
                    httpx2.Client(transport=httpx2.MockTransport(respond)) as transport, \
                    patch("time.sleep"), redirect_stdout(io.StringIO()) as log:
                client = llm_provider.OpenAI(api_key="fixture", http_client=transport)
                params = LLMGenParams(reasoning_effort="low" if status == 500 else "medium",
                                      api_retry_limit=2, on_api_exhaustion="pause",
                                      response_schema={"schema": {"type": "array"}})
                with patch.object(client, "failover", create=True, return_value=False) as switch, \
                        patch_family((badigadi_llm, generate_script), 'pause_for_operator', return_value=False) as pause:
                    result = call_llm_for_entries(client, "qwen4", "System", "Hello", params,
                                                  "effort.log", "fixture", attempt_observer=attempts.append)
                self.assertEqual([], result)
                self.assertEqual(1, len(calls))
                self.assertEqual(1, len(attempts))
                switch.assert_not_called()
                pause.assert_not_called()
                self.assertFalse(attempts[0]["retryable"])
                self.assertEqual(status, attempts[0]["http_status"])
                self.assertIn(expected, attempts[0]["error"])
                self.assertEqual("error.llm." + key, attempts[0]["message_key"])
                self.assertIn(expected, log.getvalue())

    def test_generation_stops_for_declared_charset_json_refusal(self):
        cases = (
            ("utf-8", {"error": {"message": "reasoning_effort high is not supported"}}),
            ("iso-2022-jp", {"error": "reasoning_effort high is not supported by 日本語モデル"}),
            ("iso-2022-jp", "reasoning_effort high is not supported by 日本語モデル"),
            ("cp932", {"error": "reasoning_effort high is not supported by ﾂ―model"}),
        )
        for charset, payload in cases:
            body = json.dumps(payload, ensure_ascii=False).encode(charset)
            for max_retries in (0, 1):
                calls, attempts = [], []

                def respond(request, calls=calls, body=body, charset=charset):
                    calls.append(request)
                    if len(calls) == 1:
                        return httpx2.Response(
                            500, content=body,
                            headers={"Content-Type": f"application/json; charset={charset}"},
                        )
                    return httpx2.Response(503, text="gateway temporarily unavailable")

                with self.subTest(charset=charset, scalar=isinstance(payload, str), max_retries=max_retries), \
                        httpx2.Client(transport=httpx2.MockTransport(respond)) as transport, \
                        patch("time.sleep"), redirect_stdout(io.StringIO()):
                    client = llm_provider.OpenAI(
                        api_key="fixture", http_client=transport, max_retries=max_retries)
                    params = LLMGenParams(
                        reasoning_effort="high", api_retry_limit=1,
                        on_api_exhaustion="pause", response_schema={"schema": {"type": "array"}})
                    with patch.object(client, "failover", create=True, return_value=False) as switch, \
                            patch_family((badigadi_llm, generate_script), 'pause_for_operator', return_value=False) as pause:
                        result = call_llm_for_entries(
                            client, "qwen4", "System", "Hello", params,
                            "effort.log", "fixture", attempt_observer=attempts.append)
                    self.assertEqual([], result)
                    self.assertEqual(1, len(calls))
                    self.assertEqual(1, len(attempts))
                    switch.assert_not_called()
                    pause.assert_not_called()
                    self.assertFalse(attempts[0]["retryable"])
                    self.assertEqual(500, attempts[0]["http_status"])
                    self.assertEqual("reasoning_effort", attempts[0]["error_category"])
                    self.assertEqual("error.llm.effort_unsupported", attempts[0]["message_key"])

    def test_generation_retries_and_fails_over_after_ambiguous_sdk_error(self):
        for label, charset, body in iter_ambiguous_effort_errors():
            for budget in (0, 1):
                calls, attempts = [], []

                def respond(request, calls=calls, budget=budget, body=body, charset=charset):
                    calls.append(request.url.host)
                    if len(calls) == budget + 1:
                        return httpx2.Response(500, content=body, headers={
                            "content-type": f"application/json; charset={charset}"})
                    return httpx2.Response(503, text="busy")

                with self.subTest(case=label, charset=charset, budget=budget), \
                        httpx2.Client(transport=httpx2.MockTransport(respond)) as http, \
                        llm_provider.apply_script_split_policy(), patch("time.sleep"), \
                        patch_family((badigadi_llm, generate_script), 'pause_for_operator', return_value=False) as pause, \
                        redirect_stdout(io.StringIO()):
                    primary, standby = [
                        llm_provider.OpenAI(base_url=f"https://{name}.invalid/v1", api_key="fixture",
                                            http_client=http, max_retries=budget)
                        for name in ("primary", "standby")]
                    client = llm_provider.FailoverClient(primary, "qwen4", standby, "backup")
                    params = LLMGenParams(
                        reasoning_effort="high", api_retry_limit=1, on_api_exhaustion="pause",
                        response_schema={"schema": {"type": "array"}})
                    result = call_llm_for_entries(
                        client, "qwen4", "System", "Hello", params, "effort.log", "fixture",
                        max_retries=0, attempt_observer=attempts.append)
                    self.assertEqual([], result)
                    per_provider = 2 * (budget + 1)
                    self.assertEqual(["primary.invalid"] * per_provider + ["standby.invalid"] * per_provider, calls)
                    self.assertTrue(client.switched)
                    pause.assert_called_once()
                    self.assertEqual([500, 503, 503, 503], [a["http_status"] for a in attempts])
                    for attempt in attempts:
                        self.assertEqual("server_error", attempt["error_category"])
                        self.assertTrue(attempt["retryable"])
                        self.assertIsNone(attempt.get("message_key"))

    def test_generation_handles_nested_and_conflicting_error_envelopes(self):
        msg = "reasoning_effort high is not supported"

        def run_generation(status, raw, charset, budget, final):
            calls, attempts = [], []

            def respond(request):
                calls.append(request.url.host)
                if len(calls) == 1 + int(final):
                    return httpx2.Response(
                        status, content=raw,
                        headers={"content-type": f"application/json; charset={charset}"},
                    )
                return httpx2.Response(503, text="busy")

            with httpx2.Client(transport=httpx2.MockTransport(respond)) as http, \
                    llm_provider.apply_script_split_policy(), patch("time.sleep"), \
                    patch_family((badigadi_llm, generate_script), 'pause_for_operator', return_value=False) as pause, \
                    redirect_stdout(io.StringIO()):
                primary, standby = [
                    llm_provider.OpenAI(base_url=f"https://{name}.invalid/v1", api_key="fixture",
                                        http_client=http, max_retries=budget)
                    for name in ("primary", "standby")]
                client = llm_provider.FailoverClient(primary, "qwen4", standby, "backup")
                params = LLMGenParams(
                    reasoning_effort="high", api_retry_limit=1, on_api_exhaustion="pause",
                    response_schema={"schema": {"type": "array"}})
                result = call_llm_for_entries(
                    client, "qwen4", "System", "Hello", params, "effort.log", "fixture",
                    max_retries=0, attempt_observer=attempts.append)
            return result, calls, attempts, client, pause

        nested_refusals = (
            ("utf-8", 500, json.dumps({"error": {"error": {"message": f"{msg} modèle"}}}, ensure_ascii=False).encode("utf-8")),
            ("iso-2022-jp", 500, json.dumps({"error": {"error": {"message": f"{msg} 保留"}}}, ensure_ascii=False).encode("iso-2022-jp")),
            ("cp932", 500, json.dumps({"error": {"error": {"message": f"{msg} 問い合わせ"}}}, ensure_ascii=False).encode("cp932")),
            ("latin-1", 500, json.dumps({"error": {"error": {"message": f"{msg} réponse"}}}, ensure_ascii=False).encode("latin-1")),
            ("utf-8", 400, json.dumps({"error": {"error": msg}}).encode("utf-8")),
            ("utf-8", 422, json.dumps({"error": {"error": msg}}).encode("utf-8")),
            ("utf-8", 500, json.dumps({"error": {"error": msg}}).encode("utf-8")),
        )
        for charset, status, raw in nested_refusals:
            for budget, final in ((0, False), (1, False), (1, True)):
                with self.subTest(kind="nested-refusal", charset=charset, status=status, budget=budget, final=final):
                    result, calls, attempts, client, pause = run_generation(status, raw, charset, budget, final)
                    self.assertEqual([], result)
                    self.assertEqual(["primary.invalid"] * (1 + int(final)), calls)
                    self.assertFalse(client.switched)
                    pause.assert_not_called()
                    self.assertEqual(1, len(attempts))
                    self.assertEqual(status, attempts[0]["http_status"])
                    self.assertEqual("reasoning_effort", attempts[0]["error_category"])
                    self.assertEqual("error.llm.effort_unsupported", attempts[0]["message_key"])
                    self.assertFalse(attempts[0]["retryable"])

        conflicting_cases = (
            ("utf-8", "conflict",
             json.dumps({"error": {"message": f"{msg} modèle", "error": {"message": "busy modèle"}}}, ensure_ascii=False).encode("utf-8")),
            ("iso-2022-jp", "conflict",
             json.dumps({"error": {"message": f"{msg} 保留", "error": {"message": "busy 保留"}}}, ensure_ascii=False).encode("iso-2022-jp")),
            ("cp932", "conflict",
             json.dumps({"error": {"message": f"{msg} 問い合わせ", "error": {"message": "busy 問い合わせ"}}}, ensure_ascii=False).encode("cp932")),
            ("latin-1", "conflict",
             json.dumps({"error": {"message": f"{msg} réponse", "error": {"message": "busy réponse"}}}, ensure_ascii=False).encode("latin-1")),
            ("utf-8", "triple-nested",
             json.dumps({"error": {"error": {"error": {"message": msg}}}}).encode("utf-8")),
            ("utf-8", "inner-null",
             json.dumps({"error": {"message": msg, "error": None}}).encode("utf-8")),
            ("utf-8", "inner-empty",
             json.dumps({"error": {"message": msg, "error": ""}}).encode("utf-8")),
            ("utf-8", "nested-duplicate",
             ('{"error":{"error":{"message":"busy","message":"' + msg + '"}}}').encode("utf-8")),
        )
        for charset, label, raw in conflicting_cases:
            for budget, final in ((0, False), (1, True)):
                with self.subTest(kind="conflicting", label=label, charset=charset, budget=budget):
                    result, calls, attempts, client, pause = run_generation(500, raw, charset, budget, final)
                    self.assertEqual([], result)
                    per_provider = 2 * (budget + 1)
                    self.assertEqual(["primary.invalid"] * per_provider + ["standby.invalid"] * per_provider, calls)
                    self.assertTrue(client.switched)
                    pause.assert_called_once()
                    self.assertEqual([500, 503, 503, 503], [a["http_status"] for a in attempts])
                    for attempt in attempts:
                        self.assertEqual("server_error", attempt["error_category"])
                        self.assertTrue(attempt["retryable"])
                        self.assertIsNone(attempt.get("message_key"))

    def test_levels_come_only_from_the_refusal_and_other_500s_still_retry(self):
        from types import SimpleNamespace
        for suffix, levels in [(", supported levels: high, off", "high, off"),
                               (", supported levels: high, sk-private", None),
                               (", supported levels: low, high, xhigh.", "low, high, xhigh"),
                               (", supported levels: " + ", ".join(["high"] * 50), None)]:
            details = llm_provider.classify_llm_error(SimpleNamespace(
                status_code=400, body={"error": {"message": UNSUPPORTED + suffix}}))
            self.assertEqual("reasoning_effort", details["category"])
            self.assertEqual(levels, details["message_values"].get("levels"))
            self.assertNotIn("private", str(details))
        calls = []

        def buffered(request):
            calls.append(request)
            return httpx2.Response(500, content=CONFLICT.encode())

        with httpx2.Client(transport=httpx2.MockTransport(buffered)) as transport, patch("time.sleep"):
            client = llm_provider.OpenAI(api_key="fixture", http_client=transport)
            with self.assertRaisesRegex(InternalServerError, "Conflicting thinking settings"):
                client.chat.completions.create(model="qwen4", messages=[])
        self.assertEqual(1, len(calls))
        for body in ({"message": "timeout with reasoning_effort=low"}, {"error": None}, {},
                     # A proxy that quotes the phrase later in its own error is not a refusal.
                     {"message": "upstream timeout; request was: " + CONFLICT},
                     {"message": "upstream timeout; request was: " + UNSUPPORTED}):
            self.assertTrue(llm_provider.classify_llm_error(
                SimpleNamespace(status_code=500, body=body))["retryable"])
        calls = []

        def respond(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx2.Response(500, json={"error": {"message": "timeout with reasoning_effort=low"}})
            return httpx2.Response(200, json={"choices": []})

        with httpx2.Client(transport=httpx2.MockTransport(respond)) as transport, patch("time.sleep"):
            client = llm_provider.OpenAI(api_key="fixture", http_client=transport)
            client.chat.completions.create(model="qwen4", messages=[])
        self.assertEqual(2, len(calls))

        class BrokenBody(httpx2.SyncByteStream):
            def __iter__(self):
                raise httpx2.ReadError("connection dropped")

        calls = []

        def unreadable(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx2.Response(500, stream=BrokenBody())
            return httpx2.Response(200, json={"choices": []})

        # A 500 whose body cannot be read is transient and keeps the normal retry.
        with httpx2.Client(transport=httpx2.MockTransport(unreadable)) as transport, patch("time.sleep"):
            client = llm_provider.OpenAI(api_key="fixture", http_client=transport)
            with client.chat.completions.with_streaming_response.create(model="qwen4", messages=[]):
                pass
        self.assertEqual(2, len(calls))
