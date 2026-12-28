import json
import time
import unittest
from unittest.mock import patch

import httpx2
from openai import APIStatusError, InternalServerError, OpenAI
from pydantic import ValidationError

from config_settings import LLMConfig
import llm_provider
from llm_provider import (ConfiguredOpenAI, MissingAPIKeyError, get_profile_timeout, make_llm_client,
                          merge_provider_extra_body, classify_llm_error, get_retry_delay,
                          is_failover_eligible, is_official_openai_endpoint, resolve_api_key,
                          resolve_client_api_key)
from tests.llm_provider_family import LLM_PROVIDER_FAMILY
from tests.refactor_patch_helpers import patch_family


def iter_ambiguous_effort_errors():
    message = "reasoning_effort high is not supported"
    for charset, busy in (("utf-8", "busy"), ("iso-2022-jp", "日本語"),
                          ("cp932", "この版"), ("latin-1", "occupé")):
        text = '{"error":{"message":"' + busy + '","message":"' + message + '"}}'
        yield "duplicate", charset, text.encode(charset)
    for label, invalid in (("invalid byte", b"\xff"), ("surrogate", b"\xed\xa0\x80")):
        yield label, "utf-8", b'{"error":{"message":"' + message.encode() + b'.' + invalid + b'"}}'


class ServerErrorRetryTests(unittest.TestCase):
    def setUp(self):
        self.client = llm_provider.OpenAI(api_key="fixture")
        self.addCleanup(self.client.close)

    def assert_sdk_decides(self, response, expected=True):
        with patch.object(OpenAI, "_should_retry", autospec=True, side_effect=OpenAI._should_retry) as sdk:
            try:
                result = self.client._should_retry(response)
            except (ValueError, RuntimeError, LookupError) as exc:
                self.fail(f"Retry decision raised {exc!r}")
            sdk.assert_called_once_with(self.client, response)
            self.assertIs(expected, result)

    def test_unread_body_stays_with_sdk_even_when_already_closed(self):
        for closed in (False, True):
            for retry in (False, True):
                with self.subTest(closed=closed, retry=retry), llm_provider.apply_script_split_policy():
                    response = httpx2.Response(
                        500, stream=httpx2.ByteStream(b"reasoning_effort high is not supported"),
                        headers={"x-should-retry": str(retry).lower()})
                    self.addCleanup(response.close)
                    if closed:
                        response.close()
                    with patch.object(response, "read", wraps=response.read) as read, \
                            patch_family(LLM_PROVIDER_FAMILY, "get_reasoning_effort_error",
                                         wraps=llm_provider.get_reasoning_effort_error) as parse:
                        self.assert_sdk_decides(response, retry)
                        read.assert_not_called()
                        if not closed:
                            parse.assert_not_called()
                    self.assertIs(closed, response.is_closed)
                    self.assertFalse(response.is_stream_consumed)

    def test_status_error_uses_only_buffered_response_bytes(self):
        message = "reasoning_effort high is not supported"
        request = httpx2.Request("POST", "https://fixture.invalid")
        for body in (message, {"message": message}, [], None):
            with self.subTest(body=body):
                response = httpx2.Response(500, request=request, json={"error": {"message": message}})
                error = APIStatusError("busy", response=response, body=body)
                self.assertEqual("reasoning_effort", classify_llm_error(error)["category"])

                empty = httpx2.Response(500, request=request, content=b"")
                self.assertIsNone(llm_provider.get_reasoning_effort_error(
                    APIStatusError(message, response=empty, body=body)))
                unread = httpx2.Response(500, request=request, stream=httpx2.ByteStream(message.encode()))
                self.addCleanup(unread.close)
                with patch.object(unread, "read", wraps=unread.read) as read:
                    self.assertIsNone(llm_provider.get_reasoning_effort_error(
                        APIStatusError(message, response=unread, body=body)))
                    read.assert_not_called()
                    self.assertFalse(unread.is_stream_consumed)

    def test_sdk_final_ambiguous_object_keeps_application_retry(self):
        for label, charset, body in iter_ambiguous_effort_errors():
            for budget in (0, 1):
                with self.subTest(case=label, charset=charset, budget=budget):
                    final = httpx2.Response(500, content=body, headers={
                        "content-type": f"application/json; charset={charset}"})
                    responses = iter([httpx2.Response(503), final] if budget else [final])
                    transport = httpx2.MockTransport(lambda _, queue=responses: next(queue))
                    with httpx2.Client(transport=transport) as http, \
                            patch("time.sleep"):
                        client = llm_provider.OpenAI(api_key="fixture", http_client=http, max_retries=budget)
                        with self.assertRaises(InternalServerError) as ctx:
                            client.chat.completions.create(model="model", messages=[])
                    error = ctx.exception
                    self.assertIs(error.response, final)
                    self.assertIsInstance(error.body, dict)
                    self.assertIn("reasoning_effort", error.body["message"])
                    self.assertIsNone(llm_provider.get_reasoning_effort_error(error))
                    details = classify_llm_error(error)
                    self.assertEqual("server_error", details["category"])
                    self.assertTrue(details["retryable"])

    def test_invalid_buffered_body_leaves_retry_to_sdk(self):
        for body in (b"[" * 5000 + b"]" * 5000, b"not JSON", b'{"error":',
                     b'{"error":{"message":[]}}', b'{"error":null}', b'{"message":"busy"}',
                     b'{"message":"reasoning_effort low is not supported.\xff"}',
                     b'{"message":"reasoning_effort low is not supported\\\xff"}',
                     b'reasoning_effort low is not supported.\xff',
                     b'{"message":"reasoning_effort low is not supported.\xed\xa0\x80"}',
                     b'{"error":"reasoning_effort low is not supported\\n\xed\xa0\x80"}',
                     b'reasoning_effort low is not supported.\xed\xa0\x80',
                     b'{"message":"busy","message":"reasoning_effort low is not supported"}'):
            with self.subTest(body=body[:80]), llm_provider.apply_script_split_policy():
                response = httpx2.Response(500, content=body)
                try:
                    self.assertIsNone(llm_provider.get_reasoning_effort_error(response))
                except (ValueError, RuntimeError, LookupError) as exc:
                    self.fail(f"Effort classifier raised {exc!r}")
                self.assert_sdk_decides(response)

    def test_buffered_refusal_overrides_retry_header(self):
        for status in (400, 500):
            for body in (b'{"error":{"message":"reasoning_effort low is not supported"}}',
                         b'\xef\xbb\xbf{"message":"reasoning_effort low is not supported"}',
                         b'\xef\xbb\xbfreasoning_effort low is not supported',
                         b"Conflicting thinking settings: enable_thinking=false with reasoning_effort=low"):
                with self.subTest(status=status, body=body):
                    response = httpx2.Response(status, content=body, headers={"x-should-retry": "true"})
                    with patch.object(OpenAI, "_should_retry", return_value=True) as sdk:
                        self.assertIs(self.client._should_retry(response), False)
                        sdk.assert_not_called()
        for status in (429, 502):
            with self.subTest(status=status), patch_family(
                    LLM_PROVIDER_FAMILY, "get_reasoning_effort_error", wraps=llm_provider.get_reasoning_effort_error) as check:
                self.assert_sdk_decides(httpx2.Response(status, text="reasoning_effort high is not supported"))
                check.assert_not_called()

    def test_sdk_closes_unread_conflict_and_retries_without_reading(self):
        response = httpx2.Response(500, stream=httpx2.ByteStream(
            b"Conflicting thinking settings: enable_thinking=false with reasoning_effort=low"))
        responses = iter([response, httpx2.Response(200, json={"choices": []})])
        with httpx2.Client(transport=httpx2.MockTransport(lambda request: next(responses))) as transport, \
                patch("time.sleep"), patch.object(response, "read", wraps=response.read) as read:
            client = llm_provider.OpenAI(api_key="fixture", http_client=transport, max_retries=1)
            with client.chat.completions.with_streaming_response.create(model="model", messages=[]) as result:
                self.assertEqual(200, result.status_code)
            self.assertTrue(response.is_closed)
            read.assert_not_called()

    def test_sdk_close_error_is_not_swallowed(self):
        events = []

        class ClosingBody(httpx2.SyncByteStream):
            def __iter__(self):
                events.append("read")
                yield b"busy"

            def close(self):
                events.append("close")
                raise httpx2.CloseError("cleanup failed")

        def respond(request):
            return httpx2.Response(500, stream=ClosingBody())

        with httpx2.Client(transport=httpx2.MockTransport(respond)) as transport, patch("time.sleep"):
            client = llm_provider.OpenAI(api_key="fixture", http_client=transport, max_retries=1)
            with self.assertRaisesRegex(httpx2.CloseError, "cleanup failed"):
                with client.chat.completions.with_streaming_response.create(model="model", messages=[]):
                    self.fail("Expected a cleanup error")
            self.assertEqual(["close"], events)

    def test_sdk_buffered_refusals_preserve_charset_and_bom_diagnostics(self):
        ok_body = {"id": "ok", "object": "chat.completion", "created": 0, "model": "model", "choices": []}

        def make_handler(requests, responses):
            queue = iter(responses)

            def respond(request):
                requests.append(request)
                return next(queue)

            return respond

        message = "reasoning_effort high is not supported by modèle"
        envelope = json.dumps({"error": {"message": message}}, ensure_ascii=False)
        jp_message = "reasoning_effort high is not supported by 日本語モデル"
        cp932_message = "reasoning_effort high is not supported by ﾂ―model"
        refusal_cases = (
            ("latin1-json", envelope.encode("latin-1"),
             {"content-type": "application/json; charset=iso-8859-1"}),
            ("iso2022-jp-json-envelope",
             json.dumps({"error": {"message": jp_message}}, ensure_ascii=False).encode("iso-2022-jp"),
             {"content-type": "application/json; charset=iso-2022-jp"}),
            ("iso2022-jp-error-string",
             json.dumps({"error": jp_message}, ensure_ascii=False).encode("iso-2022-jp"),
             {"content-type": "application/json; charset=iso-2022-jp"}),
            ("iso2022-jp-json-string",
             json.dumps(jp_message, ensure_ascii=False).encode("iso-2022-jp"),
             {"content-type": "application/json; charset=iso-2022-jp"}),
            ("cp932-json-envelope",
             json.dumps({"error": {"message": cp932_message}}, ensure_ascii=False).encode("cp932"),
             {"content-type": "application/json; charset=cp932"}),
            ("cp932-error-string",
             json.dumps({"error": cp932_message}, ensure_ascii=False).encode("cp932"),
             {"content-type": "application/json; charset=cp932"}),
            ("cp932-json-string",
             json.dumps(cp932_message, ensure_ascii=False).encode("cp932"),
             {"content-type": "application/json; charset=cp932"}),
            ("euc-jp-error-string",
             json.dumps({"error": jp_message}, ensure_ascii=False).encode("euc-jp"),
             {"content-type": "application/json; charset=euc-jp"}),
            ("utf8-bom-declared", message.encode("utf-8-sig"),
             {"content-type": "text/plain; charset=utf-8"}),
            ("utf8-bom-only", message.encode("utf-8-sig"), {}),
            ("utf8-json-bom", envelope.encode("utf-8-sig"), {}),
            ("utf8-json-bom-declared", envelope.encode("utf-8-sig"),
             {"content-type": "application/json; charset=utf-8"}),
            ("latin1-text",
             message.encode("latin-1"),
             {"content-type": "text/plain; charset=iso-8859-1"}),
            ("utf16-json-declared",
             json.dumps({"message": "reasoning_effort high is not supported"}).encode("utf-16"),
             {"content-type": "application/json; charset=utf-16"}),
            ("utf16-json-bom-only",
             json.dumps({"message": "reasoning_effort high is not supported"}).encode("utf-16"),
             {}),
        )
        for label, body, headers in refusal_cases:
            for max_retries in (0, 1):
                with self.subTest(case=label, max_retries=max_retries):
                    requests = []
                    first = httpx2.Response(500, content=body, headers=headers)
                    handler = make_handler(
                        requests,
                        [first, httpx2.Response(503, content=b"gateway temporarily busy")],
                    )
                    with httpx2.Client(transport=httpx2.MockTransport(handler)) as transport, \
                            patch("time.sleep"):
                        client = llm_provider.OpenAI(
                            api_key="fixture", http_client=transport, max_retries=max_retries)
                        with self.assertRaises(InternalServerError) as ctx:
                            client.chat.completions.create(model="model", messages=[])
                    self.assertEqual(1, len(requests))
                    self.assertEqual(500, ctx.exception.status_code)
                    response_diagnostic = llm_provider.get_reasoning_effort_error(first)
                    self.assertIsNotNone(response_diagnostic)
                    self.assertEqual("error.llm.effort_unsupported", response_diagnostic["message_key"])
                    self.assertEqual(response_diagnostic, llm_provider.get_reasoning_effort_error(ctx.exception))
                    classification = classify_llm_error(ctx.exception)
                    self.assertEqual("reasoning_effort", classification["category"])
                    self.assertFalse(classification["retryable"])

        retry_cases = (
            ("latin1-duplicate",
             b'{"message":"occup\xe9","message":"reasoning_effort high is not supported"}',
             {"content-type": "application/json; charset=iso-8859-1"}),
            ("iso2022-jp-duplicate",
             ('{"error":"busy 日本語モデル","error":"' + jp_message + '"}').encode("iso-2022-jp"),
             {"content-type": "application/json; charset=iso-2022-jp"}),
            ("cp932-duplicate",
             ('{"message":"busy ﾂ―model","message":"' + cp932_message + '"}').encode("cp932"),
             {"content-type": "application/json; charset=cp932"}),
            ("iso2022-jp-deep-json",
             ('{"note":"日本語モデル","deep":' + "[" * 5000 + "]" * 5000 + "}").encode("iso-2022-jp"),
             {"content-type": "application/json; charset=iso-2022-jp"}),
            ("malformed-utf8-after-escape",
             b'{"message":"reasoning_effort high is not supported\\\xff"}',
             {}),
            ("malformed-utf8-after-escape-declared",
             b'{"message":"reasoning_effort high is not supported\\\xff"}',
             {"content-type": "application/json; charset=utf-8"}),
            ("literal-surrogate-after-escape",
             b'{"error":"reasoning_effort high is not supported\\n\xed\xa0\x80"}',
             {"content-type": "application/json; charset=utf-8"}),
            ("utf8-text-invalid-ascii", message.encode("utf-8"),
             {"content-type": "text/plain; charset=ascii"}),
            ("latin1-invalid-ascii", envelope.encode("latin-1"),
             {"content-type": "application/json; charset=ascii"}),
            ("non-text-codec", message.encode("latin-1"),
             {"content-type": "text/plain; charset=base64_codec"}),
            ("utf8-bom-malformed", message.encode("utf-8-sig") + b"\xff",
             {"content-type": "text/plain; charset=utf-8"}),
            ("latin1-transient",
             "modèle temporarily busy".encode("latin-1"),
             {"content-type": "text/plain; charset=iso-8859-1"}),
            ("unknown-charset-plain",
             b"reasoning_effort high is not supported",
             {"content-type": "text/plain; charset=unknown-charset"}),
            ("unknown-charset-malformed-utf8",
             b"reasoning_effort high is not supported.\xff",
             {"content-type": "text/plain; charset=unknown-charset"}),
            ("malformed-utf8-refusal-prefix",
             b"reasoning_effort high is not supported.\xff",
             {}),
        )
        for label, body, headers in retry_cases:
            with self.subTest(case=label):
                requests = []
                first = httpx2.Response(500, content=body, headers=headers)
                handler = make_handler(
                    requests,
                    [first, httpx2.Response(200, json=ok_body)],
                )
                with httpx2.Client(transport=httpx2.MockTransport(handler)) as transport, \
                        patch("time.sleep"):
                    client = llm_provider.OpenAI(api_key="fixture", http_client=transport, max_retries=1)
                    try:
                        result = client.chat.completions.create(model="model", messages=[])
                    except (ValueError, RuntimeError, LookupError, InternalServerError) as exc:
                        self.fail(f"Retry raised {exc!r}")
                self.assertEqual("ok", result.id)
                self.assertEqual(2, len(requests))
                try:
                    self.assertIsNone(llm_provider.get_reasoning_effort_error(first))
                except (ValueError, RuntimeError, LookupError) as exc:
                    self.fail(f"Effort classifier raised {exc!r}")

    def test_nested_error_envelopes_preserve_sdk_and_classifier_selection(self):
        from types import SimpleNamespace

        ok_body = {"id": "ok", "object": "chat.completion", "created": 0, "model": "model", "choices": []}
        msg = "reasoning_effort high is not supported"

        def run_sdk(status, raw, charset, budget, final, next_status):
            requests = []
            target = httpx2.Response(status, content=raw, headers={"content-type": f"application/json; charset={charset}"})

            def respond(request):
                requests.append(request)
                if len(requests) == 1 + int(final):
                    return target
                if next_status == 200:
                    return httpx2.Response(200, json=ok_body)
                return httpx2.Response(next_status, text="fixture busy")

            with httpx2.Client(transport=httpx2.MockTransport(respond)) as transport, patch("time.sleep"):
                client = llm_provider.OpenAI(api_key="fixture", http_client=transport, max_retries=budget)
                try:
                    return requests, target, client.chat.completions.create(model="model", messages=[]), None
                except APIStatusError as exc:
                    return requests, target, None, exc

        refusal_payloads = [
            ("utf-8", 500, json.dumps({"error": {"error": {"message": f"{msg} modèle"}}}, ensure_ascii=False).encode("utf-8")),
            ("iso-2022-jp", 500, json.dumps({"error": {"error": {"message": f"{msg} 保留"}}}, ensure_ascii=False).encode("iso-2022-jp")),
            ("cp932", 500, json.dumps({"error": {"error": {"message": f"{msg} 問い合わせ"}}}, ensure_ascii=False).encode("cp932")),
            ("latin-1", 500, json.dumps({"error": {"error": {"message": f"{msg} réponse"}}}, ensure_ascii=False).encode("latin-1")),
            ("utf-8", 400, json.dumps({"error": {"error": msg}}).encode("utf-8")),
            ("utf-8", 422, json.dumps({"error": {"error": msg}}).encode("utf-8")),
            ("utf-8", 500, json.dumps({"error": {"error": msg}}).encode("utf-8")),
            ("utf-8", 500, json.dumps({"error": {"message": "busy", "error": msg}}).encode("utf-8")),
        ]
        for charset, status, raw in refusal_payloads:
            for budget, final in ((0, False), (1, False), (1, True)):
                with self.subTest(kind="refusal", charset=charset, status=status, budget=budget, final=final):
                    requests, target, result, exc = run_sdk(status, raw, charset, budget, final, 503)
                    self.assertIsNone(result)
                    self.assertIsNotNone(exc)
                    self.assertEqual(1 + int(final), len(requests))
                    self.assertEqual(status, exc.status_code)
                    resp_diag = llm_provider.get_reasoning_effort_error(target)
                    exc_diag = llm_provider.get_reasoning_effort_error(exc)
                    self.assertIsNotNone(resp_diag)
                    self.assertEqual("error.llm.effort_unsupported", resp_diag["message_key"])
                    self.assertEqual(resp_diag, exc_diag)
                    details = classify_llm_error(exc)
                    self.assertEqual("reasoning_effort", details["category"])
                    self.assertFalse(details["retryable"])

        nonrefusal_payloads = [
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
            ("utf-8", "inner-list",
             json.dumps({"error": {"message": msg, "error": []}}).encode("utf-8")),
            ("utf-8", "inner-busy-str",
             json.dumps({"error": {"message": msg, "error": "busy"}}).encode("utf-8")),
            ("utf-8", "top-null-error",
             json.dumps({"message": msg, "error": None}).encode("utf-8")),
            ("utf-8", "nested-duplicate",
             ('{"error":{"error":{"message":"busy","message":"' + msg + '"}}}').encode("utf-8")),
        ]
        for charset, label, raw in nonrefusal_payloads:
            with self.subTest(kind="recover", label=label, charset=charset):
                requests, target, result, exc = run_sdk(500, raw, charset, 1, False, 200)
                self.assertIsNone(exc)
                self.assertEqual("ok", result.id)
                self.assertEqual(2, len(requests))
                self.assertIsNone(llm_provider.get_reasoning_effort_error(target))
            for budget, final in ((0, False), (1, True)):
                with self.subTest(kind="final-nonrefusal", label=label, charset=charset, budget=budget):
                    requests, target, result, exc = run_sdk(500, raw, charset, budget, final, 503)
                    self.assertIsNone(result)
                    self.assertIsNotNone(exc)
                    self.assertEqual(1 + int(final), len(requests))
                    self.assertIsNone(llm_provider.get_reasoning_effort_error(target))
                    self.assertIsNone(llm_provider.get_reasoning_effort_error(exc))
                    details = classify_llm_error(exc)
                    self.assertEqual("server_error", details["category"])
                    self.assertTrue(details["retryable"])

        # Synthetic errors without an attached httpx2.Response unwrap only once.
        self.assertIsNone(llm_provider.get_reasoning_effort_error(
            SimpleNamespace(status_code=500, body={"error": {"error": {"message": msg}}})))
        synth_conflict = llm_provider.get_reasoning_effort_error(
            SimpleNamespace(status_code=500, body={"error": {"message": msg, "error": {"message": "busy"}}}))
        self.assertIsNotNone(synth_conflict)
        self.assertEqual("error.llm.effort_unsupported", synth_conflict["message_key"])


class _FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "response"


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeOpenAI:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat = _FakeChat()
        _FakeOpenAI.instances.append(self)


class _PacedClient:
    def __init__(self):
        self.chat = _FakeChat()

    def with_options(self, **kwargs):
        return self


class ProviderRequestSettingsTest(unittest.TestCase):
    def setUp(self):
        _FakeOpenAI.instances.clear()

    def test_context_rejections_are_distinct_from_other_bad_requests(self):
        from types import SimpleNamespace
        for body in ({'code': 'context_length_exceeded'},
                     {'error': {'code': 'context_length_exceeded'}}):
            error = SimpleNamespace(status_code=400, body=body)
            result = classify_llm_error(error)
            self.assertEqual(result['category'], 'context_budget')
            self.assertFalse(result['retryable'])
        error = SimpleNamespace(status_code=400, body={'error': {'code': 'invalid_api_key'}})
        result = classify_llm_error(error)
        self.assertEqual(result['category'], 'api_error')
        self.assertFalse(result['retryable'],
                         'a deterministic 400 must not burn retries like a context rejection')

    def test_profile_keeps_json_provider_options(self):
        profile = LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model",
            provider_headers={"X-Tenant": "reader"},
            provider_extra_body={"reasoning_effort": "none", "nested": {"mode": "fast"}},
        )
        self.assertEqual("reader", profile.provider_headers["X-Tenant"])
        self.assertEqual("fast", profile.provider_extra_body["nested"]["mode"])

    def test_profile_rejects_invalid_timing_values(self):
        base = {"base_url": "http://localhost:1234/v1", "api_key": "key", "model_name": "model"}
        for field, value in (("request_timeout_seconds", 0),
                             ("connect_timeout_seconds", 301),
                             ("request_interval_seconds", -0.1),
                             ("api_retry_limit", 11),
                             ("retry_initial_delay_seconds", -0.1),
                             ("retry_multiplier", 0.9),
                             ("retry_max_delay_seconds", 301)):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError):
                    LLMConfig(**base, **{field: value})

    def test_profile_timeout_uses_request_and_connect_limits(self):
        timeout = get_profile_timeout(
            {"request_timeout_seconds": 45, "connect_timeout_seconds": 3}, 600)
        # openai 3 sends through httpx2; its own Timeout type is what it documents.
        self.assertIsInstance(timeout, httpx2.Timeout)
        self.assertEqual(45, timeout.read)
        self.assertEqual(3, timeout.connect)

    def test_effort_refusal_uses_exception_text_only_when_body_is_missing(self):
        class ProviderError(Exception):
            status_code = 500

        error = ProviderError("reasoning_effort high is not supported")
        details = classify_llm_error(error)
        self.assertEqual("reasoning_effort", details["category"])
        self.assertEqual("error.llm.effort_unsupported", details["message_key"])
        self.assertFalse(details["retryable"])

        error.body = ""
        details = classify_llm_error(error)
        self.assertEqual("server_error", details["category"])
        self.assertTrue(details["retryable"])

    def test_error_classification_and_backoff_are_deterministic(self):
        rate_limited = type("RateLimited", (Exception,), {"status_code": 429})("slow down")
        policy = Exception("blocked by content policy")
        self.assertEqual("rate_limited", classify_llm_error(rate_limited)["category"])
        self.assertTrue(classify_llm_error(rate_limited)["retryable"])
        self.assertEqual("content_policy", classify_llm_error(policy)["category"])
        self.assertFalse(classify_llm_error(policy)["retryable"])
        self.assertEqual([1, 2, 4], [get_retry_delay(1, 2, 10, n) for n in (1, 2, 3)])
        self.assertEqual(10, get_retry_delay(1, 2, 10, 8))

    def test_retry_jitter_stays_inside_its_band_and_under_the_cap(self):
        import random
        rng = random.Random(7)
        seen = {get_retry_delay(1, 2, 10, 3, jitter=0.25, rng=rng) for _ in range(200)}
        self.assertTrue(all(3.0 <= d <= 5.0 for d in seen), sorted(seen)[:3] + sorted(seen)[-3:])
        self.assertGreater(len(seen), 50)  # it does vary
        self.assertLess(min(seen), 3.1)
        self.assertGreater(max(seen), 4.9)
        self.assertTrue(all(get_retry_delay(1, 2, 10, 8, jitter=0.5, rng=rng) <= 10 for _ in range(50)))
        self.assertEqual(4, get_retry_delay(1, 2, 10, 3, jitter=0, rng=rng))

    def test_explicit_generation_options_override_provider_defaults(self):
        merged = merge_provider_extra_body(
            {"reasoning_effort": "high", "provider_flag": True},
            {"reasoning_effort": "none", "top_k": 20},
        )
        self.assertEqual(
            {"reasoning_effort": "none", "provider_flag": True, "top_k": 20}, merged)

    def test_client_sends_profile_headers_and_body_on_completions(self):
        profile = {
            "base_url": "http://localhost:1234/v1", "api_key": "key",
            "provider_headers": {"X-Tenant": "reader"},
            "provider_extra_body": {"reasoning_effort": "high", "provider_flag": True},
        }
        with patch("llm_provider.OpenAI", _FakeOpenAI):
            client = make_llm_client(profile, timeout=30)
            result = client.chat.completions.create(
                model="model", messages=[], extra_body={"reasoning_effort": "none"})

        self.assertEqual("response", result)
        raw = _FakeOpenAI.instances[0]
        self.assertEqual({"X-Tenant": "reader"}, raw.kwargs["default_headers"])
        _, kwargs = raw.chat.completions.calls[0]
        self.assertEqual(
            {"reasoning_effort": "none", "provider_flag": True}, kwargs["extra_body"])

    def test_profile_reasoning_effort_reaches_every_completion(self):
        from llm_provider import get_provider_extra_body
        profile = {"base_url": "http://localhost:1234/v1", "api_key": "key",
                   "reasoning_effort": "low"}
        self.assertEqual({"reasoning_effort": "low"}, get_provider_extra_body(profile))
        with patch("llm_provider.OpenAI", _FakeOpenAI):
            client = make_llm_client(profile, timeout=30)
            client.chat.completions.create(model="model", messages=[])       # a raw caller
            client.chat.completions.create(model="model", messages=[],       # a run's own choice
                                           extra_body={"reasoning_effort": "none"})
        calls = _FakeOpenAI.instances[-1].chat.completions.calls
        self.assertEqual({"reasoning_effort": "low"}, calls[0][1]["extra_body"])
        self.assertEqual({"reasoning_effort": "none"}, calls[1][1]["extra_body"])
        # the custom request-body JSON is the escape hatch and beats the dropdown
        self.assertEqual({"reasoning_effort": "xhigh"}, get_provider_extra_body(
            {"reasoning_effort": "low", "provider_extra_body": {"reasoning_effort": "xhigh"}}))
        self.assertEqual({}, get_provider_extra_body({"reasoning_effort": None}))

    def test_reasoning_effort_setting_is_validated(self):
        from config_settings import LLMConfig
        base = {"base_url": "http://x/v1", "api_key": "k", "model_name": "m"}
        self.assertEqual("none", LLMConfig(**base, reasoning_effort="none").reasoning_effort)
        self.assertIsNone(LLMConfig(**base).reasoning_effort)
        with self.assertRaises(Exception):
            LLMConfig(**base, reasoning_effort="max")

    def _configured_client_with_capture(self, provider_extra_body):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx2.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "model", "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
            })

        raw_client = OpenAI(
            base_url="http://provider.test/v1", api_key="key",
            http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
        )
        self.addCleanup(raw_client.close)
        return ConfiguredOpenAI(raw_client, provider_extra_body), requests

    def test_formal_completion_arguments_override_provider_body_defaults(self):
        client, requests = self._configured_client_with_capture(
            {"temperature": 1.5, "top_p": 0.2, "provider_flag": True})

        client.chat.completions.create(
            model="model", messages=[{"role": "user", "content": "hello"}],
            temperature=0.1, top_p=0.9)

        self.assertEqual(0.1, requests[0]["temperature"])
        self.assertEqual(0.9, requests[0]["top_p"])
        self.assertTrue(requests[0]["provider_flag"])

    def test_with_options_retains_provider_body_defaults(self):
        client, requests = self._configured_client_with_capture({"provider_flag": True})

        client.with_options(timeout=1).chat.completions.create(
            model="model", messages=[{"role": "user", "content": "hello"}])

        self.assertTrue(requests[0]["provider_flag"])

    def test_request_interval_applies_across_with_options_clients(self):
        raw_client = _PacedClient()
        client = ConfiguredOpenAI(raw_client, {}, request_interval_seconds=0.03)

        client.chat.completions.create(model="model", messages=[])
        first = time.monotonic()
        client.with_options(timeout=1).chat.completions.create(model="model", messages=[])
        second = time.monotonic()

        self.assertGreaterEqual(second - first, 0.02)




class ReasoningModelRequestShapeTests(unittest.TestCase):
    """OpenAI's GPT-5 / o-series reject `max_tokens` (they want
    `max_completion_tokens`) and, with reasoning on, the sampling controls.
    Local servers and non-reasoning models must keep every parameter."""

    def _create(self, profile, **kwargs):
        with patch("llm_provider.OpenAI", _FakeOpenAI):
            _FakeOpenAI.instances.clear()
            client = make_llm_client(profile, timeout=5)
            client.chat.completions.create(**kwargs)
        return _FakeOpenAI.instances[-1].chat.completions.calls[-1][1]

    def test_local_server_request_is_untouched(self):
        sent = self._create({"base_url": "http://127.0.0.1:8090/v1", "model_name": "qwen3-14b",
                             "reasoning_effort": "medium"},
                            model="qwen3-14b", max_tokens=4096, temperature=0.1, top_p=0.9, messages=[])
        self.assertEqual(4096, sent["max_tokens"])
        self.assertEqual(0.1, sent["temperature"])
        self.assertEqual({"reasoning_effort": "medium"}, sent["extra_body"])

    def test_gpt5_with_reasoning_gets_completion_tokens_and_no_sampling(self):
        sent = self._create({"base_url": "https://api.openai.com/v1", "model_name": "gpt-5.6",
                             "reasoning_effort": "medium"},
                            model="gpt-5.6", max_tokens=4096, temperature=0.1, top_p=0.9, messages=[])
        self.assertEqual(4096, sent["max_completion_tokens"])
        self.assertNotIn("max_tokens", sent)
        self.assertNotIn("temperature", sent)
        self.assertNotIn("top_p", sent)
        self.assertEqual("medium", sent["extra_body"]["reasoning_effort"])

    def test_explicit_completion_budget_wins_and_obsolete_limit_is_removed(self):
        from llm_provider import adapt_request_for_reasoning_model
        original = {"model": "o3", "messages": [], "max_tokens": 4096,
                    "max_completion_tokens": 1024}
        sent = self._create({"base_url": "https://api.openai.com/v1"}, **original)
        self.assertNotIn("max_tokens", sent)
        self.assertEqual(1024, sent["max_completion_tokens"])
        adapted = adapt_request_for_reasoning_model(original)
        self.assertNotIn("max_tokens", adapted)
        self.assertEqual(1024, adapted["max_completion_tokens"])
        self.assertEqual(4096, original["max_tokens"])
        self.assertEqual(1024, original["max_completion_tokens"])
        local = self._create({"base_url": "http://localhost:8090/v1"},
                             **dict(original, model="qwen3-14b"))
        self.assertNotIn("max_tokens", local)
        self.assertEqual(1024, local["max_completion_tokens"])

    def test_omitted_effort_drops_sampling_for_reasoning_defaults(self):
        for model in ("gpt-5", "gpt-5-mini", "gpt-5.5", "gpt-5.6", "o3", "o4-mini"):
            with self.subTest(model=model):
                sent = self._create({"base_url": "https://api.openai.com/v1"},
                                    model=model, max_tokens=64, temperature=0.1,
                                    top_p=0.9, presence_penalty=0.2,
                                    frequency_penalty=0.3, messages=[])
                for key in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
                    self.assertNotIn(key, sent)
                self.assertEqual(64, sent["max_completion_tokens"])
                self.assertNotIn("reasoning_effort", sent["extra_body"])

    def test_omitted_effort_preserves_sampling_for_documented_none_defaults(self):
        for model in ("gpt-5.1", "gpt-5.1-2025-11-13", "gpt-5.2",
                      "gpt-5.2-2025-12-11", "gpt-5.4", "gpt-5.4-2026-03-05"):
            with self.subTest(model=model):
                sent = self._create({"base_url": "https://api.openai.com/v1"},
                                    model=model, temperature=0.2, top_p=0.8, messages=[])
                self.assertEqual(0.2, sent["temperature"])
                self.assertEqual(0.8, sent["top_p"])
                self.assertNotIn("reasoning_effort", sent["extra_body"])

    def test_top_level_effort_and_extra_body_override_control_sampling(self):
        for effort, extra, keep in (("high", {}, False), ("none", {}, True),
                                    ("high", {"reasoning_effort": "none"}, True),
                                    ("none", {"reasoning_effort": "high"}, False)):
            with self.subTest(effort=effort, extra=extra):
                sent = self._create({"base_url": "https://api.openai.com/v1",
                                     "reasoning_effort": "medium"},
                                    model="gpt-5.1", reasoning_effort=effort,
                                    extra_body=extra, temperature=0.2, messages=[])
                self.assertEqual(keep, "temperature" in sent)
                self.assertEqual(effort, sent["reasoning_effort"])
                self.assertEqual(extra, sent["extra_body"])

    def test_gpt5_with_reasoning_off_keeps_sampling(self):
        sent = self._create({"base_url": "https://api.openai.com/v1", "model_name": "gpt-5.6",
                             "reasoning_effort": "none"},
                            model="gpt-5.6", max_tokens=64, temperature=0.1, messages=[])
        self.assertEqual(64, sent["max_completion_tokens"])
        self.assertEqual(0.1, sent["temperature"])


class ApiKeyReferenceTests(unittest.TestCase):
    def test_env_references_resolve_and_literals_pass_through(self):
        from llm_provider import is_api_key_reference
        openai = "https://api.openai.com/v1"
        local = "http://localhost:1234/v1"
        with patch.dict("os.environ", {"MY_KEY": "sk-from-env", "OPENAI_API_KEY": "sk-default"}, clear=False):
            self.assertEqual("sk-from-env", resolve_api_key("env:MY_KEY", openai))
            self.assertEqual("sk-from-env", resolve_api_key("${MY_KEY}", openai))
            self.assertEqual("sk-default", resolve_api_key("", openai))
            self.assertEqual("local", resolve_api_key("local", openai))
            self.assertEqual("sk-literal", resolve_api_key("sk-literal", openai))
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual("", resolve_api_key("env:MISSING", openai), "a typo must not become the key")
            self.assertEqual("local", resolve_api_key("", local))
        self.assertTrue(is_api_key_reference("env:MY_KEY"))
        self.assertTrue(is_api_key_reference("${MY_KEY}"))
        self.assertFalse(is_api_key_reference("sk-literal"))

    def test_implicit_openai_key_is_scoped_to_the_official_endpoint(self):
        openai = "https://api.openai.com/v1"
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-real-openai"}, clear=False):
            for url in (openai, "https://api.openai.com", "https://API.OPENAI.COM./v1"):
                with self.subTest(allowed=url):
                    self.assertTrue(is_official_openai_endpoint(url))
                    self.assertEqual("sk-real-openai", resolve_api_key("", url))
            third_party = ("https://api.deepseek.com/v1", "https://openrouter.ai/api/v1",
                           "https://instance.thundercompute.net:1234/v1", "http://10.0.0.9:1234/v1",
                           "https://api.openai.com.evil.example/v1", "http://api.openai.com/v1",
                           "https://api.openai.com:8443/v1", "https://user@api.openai.com/v1",
                           "https://api.openai.com/v1?redirect=evil")
            for url in third_party:
                with self.subTest(refused=url):
                    self.assertFalse(is_official_openai_endpoint(url))
                    with self.assertRaises(MissingAPIKeyError) as raised:
                        resolve_api_key("", url)
                    self.assertNotIn("sk-real-openai", str(raised.exception))
            for url in ("http://localhost:1234/v1", "http://127.0.0.1:1234/v1", "", None):
                with self.subTest(local=url):
                    self.assertEqual("local", resolve_api_key("", url))

    def test_explicit_keys_are_preserved_on_every_endpoint(self):
        with patch.dict("os.environ", {"MY_KEY": "sk-from-env", "OPENAI_API_KEY": "sk-real-openai"},
                        clear=False):
            for url in ("https://api.deepseek.com/v1", "http://localhost:1234/v1", ""):
                with self.subTest(url=url):
                    self.assertEqual("sk-from-env", resolve_api_key("env:MY_KEY", url))
                    self.assertEqual("sk-from-env", resolve_api_key("${MY_KEY}", url))
                    self.assertEqual("sk-explicit", resolve_api_key("sk-explicit", url))
            self.assertEqual("", resolve_api_key("env:MISSING", "https://api.deepseek.com/v1"),
                             "a typo must surface as an auth failure, not a fallback key")

    def test_client_never_sends_the_implicit_openai_key_to_a_third_party(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-real-openai"}, clear=False):
            with patch("llm_provider.OpenAI", _FakeOpenAI):
                _FakeOpenAI.instances.clear()
                with self.assertRaises(MissingAPIKeyError):
                    make_llm_client({"base_url": "https://api.deepseek.com/v1", "api_key": ""}, timeout=5)
            self.assertEqual([], _FakeOpenAI.instances, "no client may be built with the wrong key")
            with patch("llm_provider.OpenAI", _FakeOpenAI):
                make_llm_client({"base_url": "https://api.openai.com/v1", "api_key": ""}, timeout=5)
            self.assertEqual("sk-real-openai", _FakeOpenAI.instances[-1].kwargs["api_key"])
            with patch("llm_provider.OpenAI", _FakeOpenAI):
                make_llm_client({"base_url": "http://localhost:1234/v1", "api_key": ""}, timeout=5)
            self.assertEqual("local", _FakeOpenAI.instances[-1].kwargs["api_key"])

    def test_auth_and_not_found_stop_retrying_but_throttling_does_not(self):
        for status, category in ((401, "auth"), (403, "auth"), (404, "not_found")):
            with self.subTest(status=status):
                error = type("ProviderError", (Exception,), {"status_code": status})(f"HTTP {status}")
                result = classify_llm_error(error)
                self.assertEqual(category, result["category"])
                self.assertFalse(result["retryable"])
        for status, category in ((429, "rate_limited"), (503, "server_error")):
            with self.subTest(status=status):
                error = type("ProviderError", (Exception,), {"status_code": status})(f"HTTP {status}")
                result = classify_llm_error(error)
                self.assertEqual(category, result["category"])
                self.assertTrue(result["retryable"])

    def test_failover_eligibility_keeps_provider_errors_and_stops_local_ones(self):
        for category in ("content_policy", "auth", "not_found", "rate_limited", "server_error",
                         "timeout", "connection_error", "api_error"):
            with self.subTest(eligible=category):
                self.assertTrue(is_failover_eligible({"category": category}))
        for category in ("context_budget", "profile_changed", "request_admission"):
            with self.subTest(local=category):
                self.assertFalse(is_failover_eligible({"category": category}))

    def test_client_is_built_with_the_resolved_key(self):
        with patch("llm_provider.OpenAI", _FakeOpenAI), \
                patch.dict("os.environ", {"MY_KEY": "sk-from-env"}, clear=False):
            _FakeOpenAI.instances.clear()
            make_llm_client({"base_url": "https://api.openai.com/v1", "api_key": "env:MY_KEY"}, timeout=5)
        self.assertEqual("sk-from-env", _FakeOpenAI.instances[-1].kwargs["api_key"])

    def test_setup_page_shows_a_reference_but_redacts_a_secret(self):
        from routers.system import _redact_config_secrets, _REDACTED_SECRET
        safe = _redact_config_secrets({"llm": {"api_key": "env:MY_KEY"}, "llm_remote": {"api_key": "sk-literal"}})
        self.assertEqual("env:MY_KEY", safe["llm"]["api_key"])
        self.assertEqual(_REDACTED_SECRET, safe["llm_remote"]["api_key"])
        self.assertTrue(safe["llm"]["api_key_configured"])


class CredentialProfilePolicyTests(unittest.TestCase):
    """Wire-level checks for the effective client profile (offline, synthetic)."""

    def _sdk_factory(self, handler, seen):
        policy_client = llm_provider.OpenAI

        def factory(**kwargs):
            client = policy_client(
                **kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
            seen.append(client)
            return client
        return factory

    @staticmethod
    def _completion():
        return httpx2.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}]})

    def test_hosted_authorization_header_profile_sends_only_the_configured_bearer(self):
        seen, clients = [], []

        def handler(request):
            seen.append((request.headers.get("authorization"),
                         [value for name, value in request.headers.items()
                          if name.lower() == "authorization"]))
            return self._completion()

        profile = {"base_url": "https://hosted.invalid/v1", "api_key": "",
                   "provider_headers": {"authorization": "Bearer configured-fixture"}}
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-synthetic"}, clear=False), \
                patch("llm_provider.OpenAI", self._sdk_factory(handler, clients)):
            client = make_llm_client(profile, timeout=5)
            client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(1, len(clients))
        self.assertEqual("local", clients[0].api_key, "the SDK placeholder must be harmless")
        self.assertEqual("Bearer configured-fixture", seen[0][0])
        self.assertEqual(["Bearer configured-fixture"], seen[0][1], "only the configured header")
        self.assertNotIn("sk-synthetic", str(seen))

    def test_effective_key_preserves_omitted_blank_manual_and_header_profiles(self):
        openai = "https://api.openai.com/v1"
        manual = {"transport": "manual", "base_url": "https://hosted.invalid/v1"}
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-synthetic"}, clear=False):
            self.assertEqual("manual", resolve_client_api_key(manual))
            self.assertEqual("local", resolve_client_api_key(
                {"base_url": "https://hosted.invalid/v1"}), "omitted keys keep the legacy placeholder")
            self.assertEqual("sk-synthetic", resolve_client_api_key(
                {"base_url": openai, "api_key": ""}), "a blank official-OpenAI key inherits the env key")
            self.assertEqual("local", resolve_client_api_key(
                {"base_url": "https://hosted.invalid/v1", "api_key": "",
                 "provider_headers": {"AUTHORIZATION": "Bearer configured-fixture"}}))

    def test_sdk_retries_are_terminal_for_deterministic_statuses_only(self):
        for status, expected in ((401, 1), (403, 1), (404, 1), (429, 3), (503, 3)):
            with self.subTest(status=status):
                calls, clients = [], []

                def handler(request, status=status):
                    calls.append(request)
                    return httpx2.Response(status, headers={"x-should-retry": "true"}, json={
                        "error": {"message": "fixture", "type": "invalid_request_error"}})

                with patch("llm_provider.OpenAI", self._sdk_factory(handler, clients)):
                    client = make_llm_client({"base_url": "https://hosted.invalid/v1",
                                              "api_key": "fixture"}, timeout=5)
                    with self.assertRaises(Exception):
                        client.chat.completions.create(
                            model="m", messages=[{"role": "user", "content": "hi"}])
                self.assertEqual(expected, len(calls),
                                 "401/403/404 must be terminal; 429/503 keep transient recovery")

    def test_sdk_transport_keeps_timeout_recovery(self):
        calls, clients = [], []

        def handler(request):
            calls.append(request)
            raise httpx2.ConnectTimeout("offline fixture")

        with patch("llm_provider.OpenAI", self._sdk_factory(handler, clients)):
            client = make_llm_client({"base_url": "https://hosted.invalid/v1",
                                      "api_key": "fixture"}, timeout=5)
            with self.assertRaises(Exception):
                client.chat.completions.create(
                    model="m", messages=[{"role": "user", "content": "hi"}])
        self.assertGreater(len(calls), 1, "timeouts must keep the SDK's transient recovery")

    def test_canonical_openai_urls_are_accepted_by_validation_and_resolution(self):
        from core import LLMConfigError, _validate_local_llm_base_url
        accepted = ("https://api.openai.com/v1", "https://api.openai.com",
                    "https://API.OPENAI.COM./v1", "https://api.openai.com:443/v1")
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-synthetic"}, clear=False):
            for url in accepted:
                with self.subTest(accepted=url):
                    self.assertTrue(is_official_openai_endpoint(url))
                    self.assertEqual("sk-synthetic", resolve_api_key("", url))
                    _validate_local_llm_base_url(url)
        for url in ("https://api.openai.com.evil.invalid/v1", "http://api.openai.com/v1"):
            with self.subTest(refused=url):
                self.assertFalse(is_official_openai_endpoint(url))
                with self.assertRaises(LLMConfigError):
                    _validate_local_llm_base_url(url)

    def test_setup_test_and_models_resolve_blank_official_openai_key(self):
        import asyncio
        from types import SimpleNamespace
        from routers import system as system_routes

        seen = []

        def factory(**kwargs):
            seen.append(kwargs.get("api_key"))
            return SimpleNamespace(
                models=SimpleNamespace(list=lambda: SimpleNamespace(data=[])),
                chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="pong"))]))))

        with patch("llm_provider.OpenAI", factory), \
                patch.dict("os.environ", {"OPENAI_API_KEY": "sk-synthetic"}, clear=False):
            result = system_routes._run_llm_test(
                {"base_url": "https://api.openai.com/v1", "api_key": "", "model_name": "m"})
            asyncio.run(system_routes.llm_models(system_routes.LlmModelsRequest(
                base_url="https://api.openai.com/v1", api_key="", model_name="m")))
        self.assertTrue(result["ok"], result)
        self.assertEqual(["sk-synthetic", "sk-synthetic"], seen,
                         "Setup Test and Models must resolve keys like generation does")

    def test_explicit_authorization_wins_over_unused_keys_in_both_spellings(self):
        from types import SimpleNamespace
        for header_name in ("authorization", "AUTHORIZATION"):
            with self.subTest(header_name=header_name):
                seen, clients = [], []

                def handler(request):
                    seen.append([(name, value) for name, value in request.headers.items()
                                 if name.lower() == "authorization"])
                    return self._completion()

                profile = {"base_url": "https://hosted.invalid/v1",
                           "api_key": "sk-unused-fixture",
                           "provider_headers": {header_name: "Token configured-fixture"}}
                with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-env-fixture"}, clear=False), \
                        patch("llm_provider.OpenAI", self._sdk_factory(handler, clients)):
                    client = make_llm_client(profile, timeout=5)
                    client.chat.completions.create(
                        model="m", messages=[{"role": "user", "content": "hi"}])
                self.assertEqual("local", clients[0].api_key)
                self.assertEqual(["Token configured-fixture"], [value for _, value in seen[0]],
                                 "only the configured header may be sent, never a derived bearer")
                self.assertEqual("local", resolve_client_api_key(profile),
                                 "an unused key must not enter receipt/benchmark identity")
                self.assertNotIn("sk-unused-fixture", str(seen))
                self.assertNotIn("sk-env-fixture", str(seen))

    def test_resolved_opaque_env_value_is_sent_verbatim_not_reparsed(self):
        with patch.dict("os.environ",
                        {"AA2_OPAQUE_FIXTURE": "env:opaque-secret-fixture"}, clear=True):
            profile = {"base_url": "https://hosted.invalid/v1",
                       "provider_headers": {"Authorization": "env:AA2_OPAQUE_FIXTURE"}}
            effective = llm_provider.get_effective_authorization(profile)
            self.assertEqual("env:opaque-secret-fixture", effective)
            self.assertEqual("env:opaque-secret-fixture",
                llm_provider.resolve_authorization_value(effective),
                "a resolved value starting with env: must not be looked up again")
            self.assertEqual("env:opaque-secret-fixture",
                llm_provider.resolve_probe_api_key(
                    {"base_url": "https://hosted.invalid/v1",
                     "api_key": "env:AA2_OPAQUE_FIXTURE"}))
            self.assertEqual("env:opaque-secret-fixture",
                llm_provider.get_provider_headers(profile)["Authorization"])

    def test_status_route_resolves_unset_env_key_to_none(self):
        import asyncio
        from routers import system as routes
        profile = {'base_url': 'https://hosted.invalid/v1', 'model_name': 'm',
                   'api_key': 'env:AA2_UNSET_FIXTURE'}
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(routes, 'load_app_config',
                             return_value={'llm_mode': 'remote', 'llm_remote': profile}), \
                patch.object(routes, 'get_current_status',
                             return_value={'available': True}) as status:
            asyncio.run(routes.lmstudio_status())
        self.assertIsNone(status.call_args.kwargs['api_key'],
                          'an unset env reference must not be sent as a raw bearer')
        self.assertIsNone(status.call_args.kwargs['authorization'])

    def test_unset_env_reference_resolves_to_authoritative_none(self):
        with patch.dict("os.environ", {"AA2_SET_FIXTURE": "sk-resolved-fixture"}, clear=True):
            self.assertIsNone(llm_provider.resolve_authorization_value("env:AA2_UNSET_FIXTURE"))
            self.assertIsNone(llm_provider.resolve_authorization_value("${AA2_UNSET_FIXTURE}"))
            self.assertEqual("sk-resolved-fixture",
                llm_provider.resolve_authorization_value("env:AA2_SET_FIXTURE"))
            self.assertEqual("Bearer bare-legacy-fixture",
                llm_provider.resolve_authorization_value("Bearer bare-legacy-fixture"))
            unset_header = {"base_url": "https://hosted.invalid/v1",
                            "provider_headers": {"Authorization": "env:AA2_UNSET_FIXTURE"}}
            self.assertIsNone(llm_provider.get_explicit_authorization(unset_header),
                              "a raw env: string must never become an Authorization value")
            self.assertEqual({"Authorization": "sk-resolved-fixture"},
                llm_provider.get_provider_headers(
                    {"provider_headers": {"authorization": "env:AA2_SET_FIXTURE"}}))
            self.assertIsNone(llm_provider.resolve_probe_api_key(
                {"base_url": "https://hosted.invalid/v1",
                 "api_key": "env:AA2_UNSET_FIXTURE"}))

    def test_manual_profile_has_no_wire_credential(self):
        profile = {'transport': 'manual', 'base_url': 'https://hosted.invalid/v1',
                   'api_key': 'sk-retained-fixture',
                   'provider_headers': {'Authorization': 'Token retained-fixture'},
                   'model_name': 'fixture'}
        self.assertIsNone(llm_provider.get_effective_authorization(profile),
                          'Manual sends no HTTP, so retained URL and headers are inert')
        self.assertEqual('manual', resolve_client_api_key(profile))

    def test_authorization_case_variants_share_one_canonical_header(self):
        seen, clients = [], []

        def handler(request):
            seen.append([(name, value) for name, value in request.headers.items()
                         if name.lower() == "authorization"])
            return self._completion()

        profile = {"base_url": "https://hosted.invalid/v1",
                   "api_key": "sk-unused-fixture",
                   "provider_headers": {"authorization": "Token first-fixture",
                                        "AUTHORIZATION": "Token first-fixture"}}
        with patch("llm_provider.OpenAI", self._sdk_factory(handler, clients)):
            client = make_llm_client(profile, timeout=5)
            self.assertEqual({"Authorization": "Token first-fixture"},
                             llm_provider.get_provider_headers(profile))
            self.assertEqual("Token first-fixture", llm_provider.get_explicit_authorization(profile))
            self.assertEqual("local", resolve_client_api_key(profile),
                             "an explicit header must keep the unused key out of identity")
            client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(1, len(seen[0]),
                         "duplicate spellings must produce exactly one sent header")
        self.assertEqual("authorization", seen[0][0][0].lower())
        self.assertEqual("Token first-fixture", seen[0][0][1])
        self.assertNotIn("sk-unused-fixture", str(seen))

        profile["provider_headers"]["AUTHORIZATION"] = "Token other-fixture"
        with self.assertRaises(ValueError):
            llm_provider.get_explicit_authorization(profile)
        with self.assertRaises(ValueError):
            llm_provider.get_provider_headers(profile)

    def test_deterministic_4xx_terminal_transient_retryable(self):
        from types import SimpleNamespace
        terminal = (400, 405, 410, 413, 422)
        transient = (408, 409, 429, 503)
        for status in terminal + transient:
            with self.subTest(status=status):
                calls, clients = [], []

                def handler(request, status=status):
                    calls.append(request)
                    return httpx2.Response(status, headers={"x-should-retry": "true"}, json={
                        "error": {"message": "fixture", "type": "invalid_request_error"}})

                with patch("llm_provider.OpenAI", self._sdk_factory(handler, clients)):
                    client = make_llm_client({"base_url": "https://hosted.invalid/v1",
                                              "api_key": "fixture"}, timeout=5)
                    with self.assertRaises(Exception):
                        client.chat.completions.create(
                            model="m", messages=[{"role": "user", "content": "hi"}])
                if status in terminal:
                    self.assertEqual(1, len(calls), "a deterministic 4xx must not be retried")
                else:
                    self.assertGreater(len(calls), 1, "a transient status keeps SDK recovery")
                details = classify_llm_error(SimpleNamespace(
                    status_code=status, body={"error": {"code": "bad_request"}}))
                self.assertEqual(details["retryable"], status in transient)

    def test_setup_test_config_failure_has_no_outbound_request_and_redacts(self):
        import asyncio
        from config_settings import LLMConfig
        from routers import system as system_routes

        calls = []

        def handler(request):
            calls.append(request)
            return self._completion()

        with patch("llm_provider.OpenAI", self._sdk_factory(handler, [])), \
                patch.dict("os.environ", {"OPENAI_API_KEY": "sk-synthetic"}, clear=False):
            direct = system_routes._run_llm_test(
                {"base_url": "https://api.deepseek.com/v1", "api_key": "", "model_name": "m"})
            with patch.object(system_routes, "claim_gpu_task", return_value="claim-fixture") as claim, \
                    patch.object(system_routes, "release_gpu_task_claim") as release:
                routed = asyncio.run(system_routes.llm_test(
                    LLMConfig(base_url="https://api.deepseek.com/v1", api_key="", model_name="m")))
        for result in (direct, routed):
            self.assertFalse(result["ok"])
            self.assertEqual("config", result["step"])
            self.assertNotIn("log_file", result, "no request was sent, so no log is needed")
            self.assertNotIn("sk-synthetic", result["error"])
        self.assertEqual([], calls, "a config error must make zero outbound requests")
        claim.assert_called_once_with("llm_test")
        release.assert_called_once_with("llm_test", "claim-fixture")


if __name__ == "__main__":
    unittest.main()
