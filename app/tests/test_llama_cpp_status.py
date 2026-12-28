"""Status reporting for the runtime this project actually runs.

`get_lmstudio_status` asks `lms ps`, which is the right instrument for LM
Studio and the wrong one for llama.cpp. Against the live server it reported

    {"available": true, "loaded": false, "context_length": null,
     "parallel": null, "optimized": false}

for a model answering in 0.2 seconds - reading "LM Studio has never heard of
this" as "the model is not loaded". Two routers show that to the user, so the
Setup tab has been wrong on every load since the project moved to llama.cpp.
"""
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import lmstudio_settings as ls
from tests.lmstudio_settings_family import LMSTUDIO_SETTINGS_FAMILY
from tests.llm_provider_family import LLM_PROVIDER_FAMILY
from tests.refactor_patch_helpers import patch_family


PROPS = {
    "model_alias": "qwen3-14b",
    "model_path": "/models/Qwen3-14B-Q4_K_M.gguf",
    "model_ftype": "Q4_K - Medium",
    "build_info": "b10448-176f4c2",
    "total_slots": 1,
    "default_generation_settings": {"n_ctx": 32768,
                                    "params": {"reasoning_format": "none"}},
}


def fake_props(payload):
    """Serve `payload` from the shared no-redirect probe transport."""
    def opener(request, timeout=None):
        if payload is None:
            raise OSError("connection refused")
        body = json.dumps(payload).encode()
        return io.BytesIO(body).__class__(body) if False else _Ctx(body)
    return opener


class _Ctx(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class LlamaCppStatusTests(unittest.TestCase):
    def setUp(self):
        # Each test starts with no remembered misses: the negative cache is
        # process-wide state and one test's 404 must not silence the next.
        with ls._props_miss_lock:
            ls._props_miss.clear()

    def _status(self, payload, model="qwen3-14b"):
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', fake_props(payload)):
            return ls.get_llama_cpp_status("http://127.0.0.1:8090/v1", model)

    def test_a_loaded_model_is_reported_as_loaded(self):
        status = self._status(PROPS)
        self.assertTrue(status["loaded"])
        self.assertEqual(32768, status["context_length"])
        self.assertEqual(1, status["parallel"])
        self.assertEqual("llama.cpp", status["runtime"])

    def test_props_request_uses_explicit_header_or_bearer_with_same_precedence(self):
        seen = []
        def opener(request, timeout=None):
            seen.append((request.full_url, request.headers.get('Authorization')))
            return _Ctx(json.dumps(PROPS).encode())
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', opener):
            status = ls.get_llama_cpp_status("http://127.0.0.1:8090/v1", "qwen3-14b",
                api_key="sk-unused-fixture", authorization="Token configured-fixture")
            self.assertTrue(status["loaded"])
            ls.get_llama_cpp_status("http://127.0.0.1:8090/v1", "qwen3-14b",
                api_key="fixture-key")
        self.assertEqual([("http://127.0.0.1:8090/props", "Token configured-fixture"),
                          ("http://127.0.0.1:8090/props", "Bearer fixture-key")], seen,
                         "an explicit header must win; an unused key must not become a bearer")

    def test_optimized_is_none_not_false(self):
        """llama.cpp is configured at launch and has no reload settings.

        Reporting False would say "your model is misconfigured"; None says the
        question does not apply to this runtime.
        """
        self.assertIsNone(self._status(PROPS)["optimized"])

    def test_a_non_llama_endpoint_returns_None_so_lm_studio_still_works(self):
        # None, not a status - the LM Studio path must be reachable unchanged.
        self.assertIsNone(self._status(None))

    def test_an_endpoint_answering_something_else_is_not_claimed(self):
        self.assertIsNone(self._status({"hello": "world"}))

    def test_a_miss_is_remembered_so_polling_does_not_hammer_a_gateway(self):
        """The Setup tab polls every ~30 s per tab. Against an OpenAI-compatible
        gateway every poll was a fresh GET /props -> 404, hundreds in a row in
        one user's proxy capture (2026-09-17). One miss per URL per TTL."""
        calls = []

        def counting(request, timeout=None):
            calls.append(request.full_url)
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', counting):
            for _ in range(5):
                self.assertIsNone(ls.get_llama_cpp_status("http://127.0.0.1:3001/v1", "m"))
        self.assertEqual(1, len(calls), calls)

    def test_a_remembered_miss_expires_and_a_real_server_is_seen_again(self):
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', side_effect=urllib.error.HTTPError(
                "http://127.0.0.1:8090/props", 404, "Not Found", {}, None)):
            self.assertIsNone(ls.get_llama_cpp_status("http://127.0.0.1:8090/v1", "qwen3-14b"))
        with ls._props_miss_lock:
            ls._props_miss[ls._props_miss_key("http://127.0.0.1:8090")] -= ls.PROPS_MISS_TTL_SECONDS + 1
        self.assertTrue(self._status(PROPS)["loaded"])
        with ls._props_miss_lock:
            self.assertNotIn(ls._props_miss_key("http://127.0.0.1:8090"), ls._props_miss)

    def test_a_server_running_the_wrong_model_is_not_loaded(self):
        # Scoring a run against a model nobody meant to use is the failure
        # this guards; a mismatched alias must never report loaded.
        status = self._status(PROPS, model="some-other-model")
        self.assertFalse(status["loaded"])
        self.assertEqual("qwen3-14b", status["server_alias"])

    def test_a_bare_model_name_matches_a_namespaced_config_value(self):
        # config.json may say "qwen/qwen3-14b" where the server aliases it
        # "qwen3-14b"; that is the same model, not a mismatch.
        self.assertTrue(self._status(PROPS, model="qwen/qwen3-14b")["loaded"])

    def test_reasoning_format_is_surfaced(self):
        # This is what distinguishes a server that can do structured passes
        # from one that will burn its token budget thinking.
        self.assertEqual("none", self._status(PROPS)["reasoning_format"])

    def test_props_reads_at_most_one_mebibyte_plus_overflow_sentinel(self):
        limit = 1 << 20
        body = json.dumps(PROPS).encode() + b' ' * (2 * limit)
        sizes = []

        class Response(_Ctx):
            def read(self, size=-1):
                sizes.append(size)
                return super().read(size)

        response = Response(body)
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', return_value=response):
            status = ls.get_llama_cpp_status('http://fixture/v1', 'qwen3-14b')
        self.assertIsNone(status)
        self.assertEqual([limit + 1], sizes)
        self.assertEqual(limit + 1, response.tell())
        self.assertFalse(any(key[0] == 'http://fixture' for key in ls._props_miss))

    def test_props_accepts_exact_limit_and_rejects_one_byte_over(self):
        limit = 1 << 20
        document = json.dumps(PROPS).encode()
        for length in (limit - 1, limit, limit + 1):
            with self.subTest(length=length):
                response = _Ctx(document + b' ' * (length - len(document)))
                with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', return_value=response):
                    status = ls.get_llama_cpp_status('http://fixture/v1', 'qwen3-14b')
                if length <= limit:
                    self.assertTrue(status['loaded'])
                else:
                    self.assertIsNone(status)
                self.assertFalse(any(key[0] == 'http://fixture' for key in ls._props_miss))

    def test_oversized_props_can_recover_without_poisoning_runtime_cache(self):
        document = json.dumps(PROPS).encode()
        replies = [_Ctx(document + b' ' * (1 << 20)), _Ctx(document)]
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', side_effect=replies) as probe:
            self.assertIsNone(ls.get_llama_cpp_status('http://fixture/v1', 'qwen3-14b'))
            self.assertTrue(ls.get_llama_cpp_status('http://fixture/v1', 'qwen3-14b')['loaded'])
        self.assertEqual(2, probe.call_count)


    def test_resolved_opaque_env_header_is_sent_verbatim_by_probes(self):
        from llm_provider import get_effective_authorization
        profile = {"base_url": "https://hosted.invalid/v1",
                   "provider_headers": {"Authorization": "env:AA2_OPAQUE_FIXTURE"}}
        with patch.dict(os.environ,
                        {"AA2_OPAQUE_FIXTURE": "env:opaque-secret-fixture"}, clear=True):
            effective = get_effective_authorization(profile)
            seen = []
            def probe(sent, timeout=None):
                seen.append(sent.headers.get('Authorization'))
                return _Ctx(json.dumps(PROPS).encode())
            with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', probe):
                self.assertTrue(ls.get_llama_cpp_status(
                    'http://fixture/v1', 'qwen3-14b', authorization=effective)['loaded'])
        self.assertEqual(['env:opaque-secret-fixture'], seen)

    def test_unset_env_reference_sends_no_props_authorization(self):
        seen = []
        def probe(sent, timeout=None):
            seen.append(sent.headers.get('Authorization'))
            return _Ctx(json.dumps(PROPS).encode())
        with patch.dict(os.environ, {}, clear=True), \
                patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', probe):
            status = ls.get_llama_cpp_status(
                'http://fixture/v1', 'qwen3-14b', api_key='env:AA2_UNSET_FIXTURE')
            self.assertTrue(ls.get_llama_cpp_status(
                'http://other/v1', 'qwen3-14b',
                authorization='${AA2_UNSET_FIXTURE}')['loaded'])
        self.assertTrue(status['loaded'])
        self.assertEqual([None, None], seen)

    def test_authenticated_props_uses_no_redirect_transport_and_accepts_valid_response(self):
        import urllib.request
        from lmstudio_endpoint import _NoNativeRedirects, open_no_redirect
        request = urllib.request.Request(
            'http://fixture/props', headers={'Authorization': 'Token configured-fixture'})
        handler = _NoNativeRedirects()
        self.assertIsNone(handler.redirect_request(
            request, None, 302, 'Found', {}, 'http://elsewhere.invalid/props'),
            'a probe must never carry its credential across a redirect')
        captured = {}
        class FakeOpener:
            def open(self, sent, timeout=None):
                captured['request'] = sent
                return _Ctx(json.dumps(PROPS).encode())
        def fake_build(installed):
            captured['handler'] = installed
            return FakeOpener()
        with patch('lmstudio_endpoint.build_opener', fake_build):
            open_no_redirect(request, timeout=3)
        self.assertIsInstance(captured['handler'], _NoNativeRedirects)
        self.assertIs(captured['request'], request)
        seen = []
        def probe(sent, timeout=None):
            seen.append((sent.full_url, sent.headers.get('Authorization')))
            return _Ctx(json.dumps(PROPS).encode())
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', probe):
            status = ls.get_llama_cpp_status(
                'http://fixture/v1', 'qwen3-14b',
                authorization='Token configured-fixture')
        self.assertTrue(status['loaded'])
        self.assertEqual([('http://fixture/props', 'Token configured-fixture')], seen)

    def test_props_miss_scope_is_origin_plus_credential_digest(self):
        attempts = []
        def refusing(sent, timeout=None):
            attempts.append(sent.full_url)
            raise urllib.error.HTTPError(sent.full_url, 404, 'Not Found', {}, None)
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', refusing):
            for _ in range(2):
                self.assertIsNone(ls.get_llama_cpp_status(
                    'http://fixture/v1', 'm', authorization='Token first-fixture'))
        self.assertEqual(1, len(attempts),
                         'the same credential and origin must reuse the miss')
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'open_no_redirect', return_value=_Ctx(json.dumps(PROPS).encode())):
            status = ls.get_llama_cpp_status(
                'http://fixture/v1', 'qwen3-14b', authorization='Token second-fixture')
            self.assertTrue(status['loaded'])
            self.assertTrue(ls.get_llama_cpp_status('http://other/v1', 'm') is None
                            or ls.get_llama_cpp_status('http://other/v1', 'qwen3-14b'))
        for secret in ('first-fixture', 'second-fixture'):
            self.assertNotIn(secret, repr(ls._props_miss))

    def test_file_url_cannot_read_local_props_file(self):
        from lmstudio_endpoint import open_no_redirect
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "props").write_text(json.dumps(PROPS), encoding="utf-8")
            file_url = root.as_uri()
            localhost_file_url = file_url.replace("file:///", "file://localhost/", 1)
            upper_file_url = "FILE" + file_url[4:]
            self.assertIsNone(ls.get_llama_cpp_status(file_url, "qwen3-14b"))
            self.assertIsNone(ls.get_llama_cpp_status(localhost_file_url, "qwen3-14b"))
            self.assertIsNone(ls.get_llama_cpp_status(upper_file_url, "qwen3-14b"))
            with patch_family(LMSTUDIO_SETTINGS_FAMILY, "open_no_redirect",
                              side_effect=AssertionError("must not open file:// URL")):
                self.assertIsNone(ls.get_llama_cpp_status(file_url, "qwen3-14b"))
                self.assertIsNone(ls.get_llama_cpp_status(localhost_file_url, "qwen3-14b"))
            with self.assertRaises(ValueError):
                open_no_redirect(urllib.request.Request(file_url + "/props"), timeout=1)
            with self.assertRaises(ValueError):
                open_no_redirect(urllib.request.Request(localhost_file_url + "/props"), timeout=1)
        self.assertEqual({}, ls._props_miss)

    def test_rejects_non_http_schemes_invalid_hosts_ports_and_control_chars(self):
        invalid_urls = (
            "",
            None,
            123,
            "file:///tmp/props",
            "FILE:///tmp/props",
            "ftp://127.0.0.1/v1",
            "FTP://127.0.0.1:21/v1",
            "data://text/plain,{}",
            "data:application/json,{}",
            "http://",
            "https://",
            "http:///v1",
            "http://:8080/v1",
            "http:127.0.0.1:8080/v1",
            "http://127.0.0.1:0/v1",
            "http://127.0.0.1:99999/v1",
            "http://127.0.0.1:abc/v1",
            "http://[::1/v1",
            "http://user:pass@127.0.0.1:8080/v1",
            "http://127.0.0.1\\@evil.invalid/v1",
            "http://127.0.0.1\\evil.invalid/v1",
            "http://127.0.0.1%0d%0a:8080/v1",
            "http://127.0.0.1%20:8080/v1",
            "http://127.0.0.1%3a0/v1",
            "http://127.0.0.1%3a8080/v1",
            "http://127.0.0.1%40evil.invalid:8080/v1",
            "http://127.0.0.1%5cevil.invalid:8080/v1",
            "http://127.0.0.1:8080\r\n/v1",
            "http://127.0.0.1:8080/v1\nX-Injected: 1",
            "http://127.0.0.1:8080\t/v1",
            "http://127.0.0.1:8080/\x00v1",
            "http://127.0.0.1:8080/\x07v1",
            "http://127.0.0.1:8080/\x7fv1",
            "http://127.0.0.1:8080/\x9fv1",
            "http://127.0.0.1:8080/v1\u00a0",
            "http://bad host:8080/v1",
            " http://127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/v1 ",
        )
        with (patch_family(LMSTUDIO_SETTINGS_FAMILY, "open_no_redirect") as opener,
              patch_family(LLM_PROVIDER_FAMILY, "resolve_authorization_value",
                           side_effect=AssertionError("must not resolve credentials for invalid URL"))):
            for bad_url in invalid_urls:
                with self.subTest(bad_url=bad_url):
                    self.assertIsNone(ls.get_llama_cpp_status(bad_url, "qwen3-14b", api_key="env:UNSET"))
        opener.assert_not_called()
        self.assertEqual({}, ls._props_miss)

    def test_strips_trailing_v1_only_on_path_and_normalizes_uppercase_scheme(self):
        cases = (
            ("http://v1.example.com:8080", "http://v1.example.com:8080/props"),
            ("http://v1.example.com:8080/v1", "http://v1.example.com:8080/props"),
            ("http://v1.example.com:8080/v1/", "http://v1.example.com:8080/props"),
            ("http://127.0.0.1:8080/api/v1", "http://127.0.0.1:8080/api/props"),
            ("http://127.0.0.1:8080/api/v1/", "http://127.0.0.1:8080/api/props"),
            ("http://127.0.0.1:8080/myv1", "http://127.0.0.1:8080/myv1/props"),
            ("http://127.0.0.1:8080/v1/extra", "http://127.0.0.1:8080/v1/extra/props"),
            ("HTTP://v1.example.com:8080/v1", "http://v1.example.com:8080/props"),
            ("HTTPS://v1.example.com:8443/v1/?q=1#frag", "https://v1.example.com:8443/props"),
            ("http://[::1]:8080/v1", "http://[::1]:8080/props"),
        )
        seen = []
        def opener(request, timeout=None):
            seen.append(request.full_url)
            return _Ctx(json.dumps(PROPS).encode())
        for base_url, expected_url in cases:
            with self.subTest(base_url=base_url):
                seen.clear()
                with patch_family(LMSTUDIO_SETTINGS_FAMILY, "open_no_redirect", opener):
                    status = ls.get_llama_cpp_status(base_url, "qwen3-14b")
                self.assertTrue(status["loaded"])
                self.assertEqual([expected_url], seen)

        calls = []
        def refusing(request, timeout=None):
            calls.append(request.full_url)
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, "open_no_redirect", refusing):
            self.assertIsNone(ls.get_llama_cpp_status("HTTP://127.0.0.1:8099/v1", "m"))
            self.assertIsNone(ls.get_llama_cpp_status("http://127.0.0.1:8099/v1/", "m"))
        self.assertEqual(["http://127.0.0.1:8099/props"], calls)

    def test_valid_local_http_parity_for_v1_trailing_slash_prefix_and_uppercase_scheme(self):
        seen_paths = []
        body = json.dumps(PROPS).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen_paths.append(self.path)
                if self.path in ("/props", "/api/props"):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join(2)
        self.addCleanup(close)

        port = server.server_port
        cases = (
            (f"http://127.0.0.1:{port}", "/props"),
            (f"http://127.0.0.1:{port}/v1", "/props"),
            (f"http://127.0.0.1:{port}/v1/", "/props"),
            (f"HTTP://127.0.0.1:{port}/v1", "/props"),
            (f"http://127.0.0.1:{port}?token=ignored#frag", "/props"),
            (f"http://127.0.0.1:{port}/v1?token=ignored#frag", "/props"),
            (f"http://127.0.0.1:{port}/api/v1", "/api/props"),
        )
        for base_url, expected_path in cases:
            with self.subTest(base_url=base_url):
                seen_paths.clear()
                status = ls.get_llama_cpp_status(base_url, "qwen3-14b")
                self.assertIsNotNone(status)
                self.assertTrue(status["loaded"])
                self.assertEqual([expected_path], seen_paths)


class DispatchTests(unittest.TestCase):
    """get_current_status must ask the endpoint what it is first."""

    def test_llama_cpp_is_preferred_over_asking_lms(self):
        with patch.object(ls, "get_llama_cpp_status", return_value={"loaded": True}), \
             patch_family(LMSTUDIO_SETTINGS_FAMILY, "get_lmstudio_status") as lms:
            out = ls.get_current_status("local", "http://127.0.0.1:8090/v1", "m")
        self.assertEqual({"loaded": True}, out)
        lms.assert_not_called()

    def test_lm_studio_is_still_asked_when_the_endpoint_is_not_llama_cpp(self):
        sentinel = {"available": True, "loaded": True, "from": "lms"}
        with patch.object(ls, "get_llama_cpp_status", return_value=None), \
             patch.object(ls, "get_lmstudio_endpoint_status", return_value={"runtime": "lmstudio"}), \
             patch.object(ls, "get_lmstudio_management_binding", return_value=(True, 1234, "verified")), \
             patch_family(LMSTUDIO_SETTINGS_FAMILY, "get_lmstudio_status", return_value=sentinel) as lms:
            out = ls.get_current_status("local", "http://127.0.0.1:1234/v1", "m")
        self.assertEqual(sentinel, {key: out[key] for key in sentinel})
        lms.assert_called_once()

    def test_a_remote_endpoint_is_untouched_by_this_change(self):
        sentinel = {"remote": True}
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, "is_remote_llm", return_value=True), \
             patch.object(ls, "get_lmstudio_endpoint_status", return_value={"runtime": "lmstudio"}), \
             patch.object(ls, "get_lmstudio_management_binding", return_value=(True, 1234, "verified")), \
             patch.object(ls, "get_remote_lmstudio_status", return_value=sentinel), \
             patch.object(ls, "get_llama_cpp_status", return_value=None) as native:
            out = ls.get_current_status("remote", "https://x/v1", "m", "alias")
        self.assertEqual(sentinel, {key: out[key] for key in sentinel})
        native.assert_called_once()


class SingleReaderTests(unittest.TestCase):
    def test_the_experiment_provenance_uses_the_shared_reader(self):
        """Rule 15: one definition of "what is the server running".

        pdnc_narrator_prior parsed /props itself. Two copies would drift, and
        the app's status route needed the same answer.
        """
        from experiments import pdnc_narrator_prior
        # No assertIn("get_llama_cpp_status") here: it is decorative, and
        # demonstrably so. Stubbing pdnc's call out entirely left that
        # assertion passing - the name still appears in the import line -
        # while the two behavioural tests below caught it immediately.
        with open(pdnc_narrator_prior.__file__, encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn('"/props"', source,
                         "the /props URL should exist in one place only")

    def test_provenance_still_refuses_an_unverified_server(self):
        from experiments import pdnc_narrator_prior as p
        with patch.object(ls, "get_llama_cpp_status", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "no llama.cpp"):
                p.get_llama_server_environment("http://x/v1", "qwen3-14b")

    def test_provenance_refuses_a_mismatched_model(self):
        from experiments import pdnc_narrator_prior as p
        wrong = {"loaded": False, "server_alias": "other", "context_length": 32768,
                 "parallel": 1}
        with patch.object(ls, "get_llama_cpp_status", return_value=wrong):
            with self.assertRaisesRegex(RuntimeError, "!="):
                p.get_llama_server_environment("http://x/v1", "qwen3-14b")


if __name__ == "__main__":
    unittest.main()
