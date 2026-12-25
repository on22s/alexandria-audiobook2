"""A configured adapter that is not actually serving must be noticed.

The measured stake: the distilled adapter is +9.8 points cross-book and +14.6
through the served path. A server started without it, or with its scale at
zero, answers every request happily at base quality - nothing fails, the book
generates, it is simply much worse and no artifact says why.

That is the same shape as the seed bug: a configured field silently ignored,
which cost six contaminated comparisons before anyone noticed by ear. These
tests cover the ways it could go unnoticed again.
"""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attribution_adapter import (AdapterError, adapter_config, check_adapter,
                                 describe)
from tests.test_support import skip_unless_symlink

CFG = {"llm_mode": "local",
       "llm_local": {"base_url": "http://x/v1",
                     "attribution_adapter": {"path": "/m/adapter_mixed.gguf",
                                             "scale": 1.0}}}


def served(entries):
    return patch("attribution_adapter.served_adapters", return_value=entries)


class ConfigTest(unittest.TestCase):

    def test_it_reads_from_the_active_mode_block(self):
        """The adapter travels with the endpoint it belongs to. A second
        location could disagree with base_url about which server is meant."""
        spec = adapter_config(CFG)
        self.assertEqual(spec["path"], "/m/adapter_mixed.gguf")
        self.assertEqual(spec["scale"], 1.0)

    def test_remote_mode_reads_the_remote_block(self):
        cfg = {"llm_mode": "remote",
               "llm_local": {"attribution_adapter": {"path": "/local.gguf"}},
               "llm_remote": {"attribution_adapter": {"path": "/remote.gguf"}}}
        self.assertEqual(adapter_config(cfg)["path"], "/remote.gguf")

    def test_no_adapter_configured_is_valid(self):
        self.assertIsNone(adapter_config({"llm_mode": "local",
                                          "llm_local": {}}))
        ok, msg = check_adapter({"llm_mode": "local", "llm_local": {}}, "http://x")
        self.assertTrue(ok)


class ServingTest(unittest.TestCase):

    def test_nonfinite_served_scale_never_verifies(self):
        for value in (float('nan'),float('inf')):
            with self.subTest(value=value),served([{'path':'/m/adapter_mixed.gguf','scale':value}]):
                self.assertFalse(check_adapter(CFG,'http://x/v1')[0])

    def test_invalid_configured_and_served_scales_warn_or_refuse_without_crashing(self):
        import copy
        for value in ('bad',None,True,{},float('nan'),float('inf'),-float('inf')):
            with self.subTest(value=value):
                cfg=copy.deepcopy(CFG);cfg['llm_local']['attribution_adapter']['scale']=value
                with served([{'path':'/m/adapter_mixed.gguf','scale':1}]):
                    self.assertFalse(check_adapter(cfg,'http://x/v1')[0])
                    with self.assertRaises(AdapterError):check_adapter(cfg,'http://x/v1',require=True)
                with served([{'path':'/m/adapter_mixed.gguf','scale':value}]):
                    self.assertFalse(check_adapter(CFG,'http://x/v1')[0])
                    with self.assertRaises(AdapterError):check_adapter(CFG,'http://x/v1',require=True)
        for value in (-1,0,'0'):
            cfg=copy.deepcopy(CFG);cfg['llm_local']['attribution_adapter']['scale']=value
            self.assertFalse(check_adapter(cfg,'http://x/v1')[0])

    def test_the_configured_adapter_serving_is_ok(self):
        with served([{"path": "/m/adapter_mixed.gguf", "scale": 1.0}]):
            ok, msg = check_adapter(CFG, "http://x/v1")
        self.assertTrue(ok)
        self.assertIn("adapter_mixed.gguf", msg)

    def test_a_missing_adapter_is_reported(self):
        with served([{"path": "/srv/something_else.gguf", "scale": 1.0}]):
            ok, msg = check_adapter(CFG, "http://x/v1")
        self.assertFalse(ok)
        self.assertIn("NOT loaded", msg)
        self.assertIn("something_else.gguf", msg,
                      "the message should say what IS loaded")

    def test_no_adapters_at_all_is_reported(self):
        with served([]):
            ok, msg = check_adapter(CFG, "http://x/v1")
        self.assertFalse(ok)

    def test_scale_zero_is_reported(self):
        """THE QUIET ONE. The adapter is loaded, the name matches, and it
        contributes nothing - generation runs at base quality while every
        surface check passes."""
        with served([{"path": "/m/adapter_mixed.gguf", "scale": 0.0}]):
            ok, msg = check_adapter(CFG, "http://x/v1")
        self.assertFalse(ok)
        self.assertIn("scale", msg)
        self.assertIn("BASE quality", msg)

    def test_distinct_full_paths_with_same_basename_are_not_verified(self):
        """Configure the active endpoint's reported path, not a local copy."""
        with served([{"path": "/opt/models/adapter_mixed.gguf", "scale": 1.0}]):
            ok, message = check_adapter(CFG, "http://x/v1")
        self.assertFalse(ok)
        self.assertIn('/m/adapter_mixed.gguf',message)
        self.assertIn('/opt/models/adapter_mixed.gguf',message)

    @skip_unless_symlink
    def test_remote_endpoint_uses_its_configured_server_path_without_local_alias_resolution(self):
        import tempfile
        from pathlib import Path
        import copy
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);expected=root/'voice.gguf';expected.write_bytes(b'local fixture')
            different=root/'other.gguf';different.symlink_to(expected)
            cfg={'llm_mode':'remote','llm_remote':{'attribution_adapter':{'path':str(expected)}}}
            before=copy.deepcopy(cfg)
            with served([{'path':str(different),'scale':1}]):
                self.assertFalse(check_adapter(cfg,'http://x/v1')[0])
            with served([{'path':str(expected),'scale':1}]):
                self.assertTrue(check_adapter(cfg,'http://x/v1')[0])
            self.assertEqual(before,cfg)

    def test_id_only_response_does_not_prove_a_path_and_mismatch_cannot_mask_exact_entry(self):
        with served([{'id':'/m/adapter_mixed.gguf','scale':1}]):
            self.assertFalse(check_adapter(CFG,'http://x/v1')[0])
        with served([{'path':'/other/adapter_mixed.gguf','scale':0},
                     {'path':'/m/adapter_mixed.gguf','scale':1}]):
            self.assertTrue(check_adapter(CFG,'http://x/v1')[0])

    def test_an_endpoint_that_cannot_be_asked_is_UNKNOWN_not_absent(self):
        """LM Studio and Ollama do not implement /lora-adapters. Treating
        silence as 'missing' would cry wolf on every non-llama.cpp setup, and a
        warning that always fires is one nobody reads."""
        with served(None):
            ok, msg = check_adapter(CFG, "http://x/v1")
        self.assertFalse(ok)
        self.assertIn("cannot verify", msg)


class RequireTest(unittest.TestCase):

    def test_same_filename_wrong_path_refuses_required_adapter(self):
        with served([{'path':'/wrong/adapter_mixed.gguf','scale':1}]),self.assertRaises(AdapterError):
            check_adapter(CFG,'http://x/v1',require=True)

    def test_require_raises(self):
        with served([]):
            with self.assertRaises(AdapterError):
                check_adapter(CFG, "http://x/v1", require=True)

    def test_the_default_warns_rather_than_dying(self):
        """A book half-generated overnight should not die because a server was
        restarted without its adapter - but the run must carry the fact."""
        with served([]):
            ok, msg = check_adapter(CFG, "http://x/v1")
        self.assertFalse(ok)
        self.assertTrue(msg)

    def test_require_can_be_set_in_config(self):
        cfg = {"llm_mode": "local",
               "llm_local": {"attribution_adapter":
                             {"path": "/a.gguf", "require": True}}}
        with served([]):
            with self.assertRaises(AdapterError):
                check_adapter(cfg, "http://x/v1")


class DescribeTest(unittest.TestCase):

    def test_it_records_what_was_expected(self):
        self.assertIn("/m/adapter_mixed.gguf", describe(CFG))
        self.assertEqual(describe({}), "attribution_adapter=none")


class WiringTest(unittest.TestCase):

    def test_generate_script_performs_the_check(self):
        """A correct module nothing calls is the state this replaces."""
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "generate_script.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("check_adapter", src)
        self.assertIn("attribution_adapter", src)


class AdapterTransportTest(unittest.TestCase):
    def start_server(self,body,required_key=None,redirect=None):
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        import threading
        requests=[]
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path,self.headers.get('Authorization')))
                if required_key and self.headers.get('Authorization')!='Bearer '+required_key:
                    self.send_response(401);self.end_headers();return
                self.send_response(302 if redirect else 200)
                if redirect:self.send_header('Location',redirect)
                else:self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                if not redirect:
                    try:self.wfile.write(body)
                    except (BrokenPipeError,ConnectionResetError):pass
            def log_message(self,*args):pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def close():server.shutdown();server.server_close();thread.join(2)
        self.addCleanup(close)
        return f'http://127.0.0.1:{server.server_port}',requests

    def test_actual_authenticated_http_uses_active_profile_and_env_key_without_exposing_it(self):
        import copy,json
        from attribution_adapter import served_adapters
        key='fixture-private-key'
        entries=[{'path':'/m/adapter_mixed.gguf','scale':1}]
        url,requests=self.start_server(json.dumps(entries).encode(),required_key=key)
        self.assertIsNone(served_adapters(url+'/v1'))
        cfg=copy.deepcopy(CFG);cfg['llm_local']['api_key']='wrong-local-key';cfg['llm_mode']='remote'
        cfg['llm_remote']={'api_key':'env:ALEX_ADAPTER_FIXTURE_KEY','attribution_adapter':{'path':'/m/adapter_mixed.gguf','require':True}}
        before=copy.deepcopy(cfg)
        with patch.dict(os.environ,{'ALEX_ADAPTER_FIXTURE_KEY':key}):
            try:ok,message=check_adapter(cfg,url+'/v1')
            except AdapterError as error:self.fail(f'Authenticated fixture adapter was refused: {error}')
        self.assertTrue(ok);self.assertNotIn(key,message);self.assertNotIn(key,describe(cfg));self.assertEqual(before,cfg)
        self.assertEqual([('/lora-adapters',None),('/lora-adapters','Bearer '+key)],requests)

    def test_manual_transport_skips_adapter_probe_even_with_required_legacy_adapter(self):
        config = {"llm_mode": "manual",
                  "llm": {"transport": "manual",
                          "base_url": "https://hosted.invalid/v1",
                          "api_key": "sk-retained-fixture",
                          "provider_headers": {"Authorization": "Token retained-fixture"},
                          "attribution_adapter": {"path": "/required.gguf", "require": True}}}
        with patch("attribution_adapter.served_adapters",
                   side_effect=AssertionError("Manual must not probe /lora-adapters")):
            ok, message = check_adapter(config, "https://hosted.invalid/v1")
        self.assertTrue(ok)
        self.assertIn("Manual", message)

    def test_http_required_adapter_stays_fail_closed(self):
        config = {"llm_mode": "local",
                  "llm_local": {"base_url": "https://hosted.invalid/v1",
                                "api_key": "fixture-key",
                                "attribution_adapter": {"path": "/required.gguf", "require": True}}}
        with patch("attribution_adapter.served_adapters", return_value=None):
            with self.assertRaises(AdapterError):
                check_adapter(config, "https://hosted.invalid/v1")

    def test_actual_http_rejects_oversized_valid_json_and_accepts_normal_response(self):
        import json
        from attribution_adapter import served_adapters,MAX_ADAPTER_RESPONSE_BYTES
        entries=[{'path':'/m/adapter_mixed.gguf','scale':1}]
        body=json.dumps(entries).encode()+b' '*(MAX_ADAPTER_RESPONSE_BYTES+1)
        self.assertEqual(entries,json.loads(body))
        oversized,_=self.start_server(body)
        self.assertIsNone(served_adapters(oversized))
        normal,_=self.start_server(json.dumps(entries).encode())
        self.assertEqual(entries,served_adapters(normal))

    def test_authenticated_redirect_cannot_forward_key_to_other_origin(self):
        from attribution_adapter import served_adapters
        target,target_requests=self.start_server(b'[]')
        source,source_requests=self.start_server(b'',redirect=target+'/lora-adapters')
        self.assertIsNone(served_adapters(source,api_key='fixture-private-key'))
        self.assertEqual([('/lora-adapters','Bearer fixture-private-key')],source_requests)
        self.assertEqual([],target_requests)

    def test_file_url_cannot_read_local_lora_adapters_file(self):
        import json, tempfile
        from pathlib import Path
        from attribution_adapter import served_adapters
        entries = [{'path': '/m/adapter_mixed.gguf', 'scale': 1.0}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'lora-adapters').write_text(json.dumps(entries), encoding='utf-8')
            file_url = root.as_uri()
            localhost_file_url = file_url.replace('file:///', 'file://localhost/', 1)
            upper_file_url = 'FILE' + file_url[4:]
            self.assertIsNone(served_adapters(file_url))
            self.assertIsNone(served_adapters(localhost_file_url))
            self.assertIsNone(served_adapters(upper_file_url))
            with self.assertRaises(AdapterError):
                check_adapter(CFG, file_url, require=True)
            with self.assertRaises(AdapterError):
                check_adapter(CFG, localhost_file_url, require=True)

    def test_rejects_non_http_schemes_invalid_hosts_ports_and_control_chars(self):
        from attribution_adapter import served_adapters
        invalid_urls = (
            '',
            None,
            123,
            'file:///tmp/dir',
            'FILE:///tmp/dir',
            'ftp://127.0.0.1/v1',
            'FTP://127.0.0.1:21/v1',
            'data://text/plain,[]',
            'data:application/json,[]',
            'http://',
            'https://',
            'http:///v1',
            'http://:8080/v1',
            'http:127.0.0.1:8080/v1',
            'http://127.0.0.1:0/v1',
            'http://127.0.0.1:99999/v1',
            'http://127.0.0.1:abc/v1',
            'http://[::1/v1',
            'http://user:pass@127.0.0.1:8080/v1',
            'http://127.0.0.1\\@evil.invalid/v1',
            'http://127.0.0.1\\evil.invalid/v1',
            'http://127.0.0.1%0d%0a:8080/v1',
            'http://127.0.0.1%20:8080/v1',
            'http://127.0.0.1%3a0/v1',
            'http://127.0.0.1%3a8080/v1',
            'http://127.0.0.1%40evil.invalid:8080/v1',
            'http://127.0.0.1%5cevil.invalid:8080/v1',
            'http://127.0.0.1:8080\r\n/v1',
            'http://127.0.0.1:8080/v1\nX-Injected: 1',
            'http://127.0.0.1:8080\t/v1',
            'http://127.0.0.1:8080/\x00v1',
            'http://127.0.0.1:8080/\x07v1',
            'http://127.0.0.1:8080/\x7fv1',
            'http://127.0.0.1:8080/\x9fv1',
            'http://127.0.0.1:8080/v1\u00a0',
            'http://bad host:8080/v1',
            ' http://127.0.0.1:8080/v1',
            'http://127.0.0.1:8080/v1 ',
        )
        with patch('urllib.request.build_opener') as build_opener:
            for bad_url in invalid_urls:
                with self.subTest(bad_url=bad_url):
                    self.assertIsNone(served_adapters(bad_url))
        build_opener.assert_not_called()
        self.assertIsNone(served_adapters('http://127.0.0.1%0d%0a:8080/v1'))
        self.assertFalse(check_adapter(CFG, 'http://127.0.0.1%0d%0a:8080/v1')[0])

    def test_strips_trailing_v1_only_on_path_and_normalizes_uppercase_scheme(self):
        import io, json
        from attribution_adapter import served_adapters
        entries = [{'path': '/m/adapter_mixed.gguf', 'scale': 1.0}]
        cases = (
            ('http://v1.example.com:8080', 'http://v1.example.com:8080/lora-adapters'),
            ('http://v1.example.com:8080/v1', 'http://v1.example.com:8080/lora-adapters'),
            ('http://v1.example.com:8080/v1/', 'http://v1.example.com:8080/lora-adapters'),
            ('http://127.0.0.1:8080/api/v1', 'http://127.0.0.1:8080/api/lora-adapters'),
            ('http://127.0.0.1:8080/api/v1/', 'http://127.0.0.1:8080/api/lora-adapters'),
            ('http://127.0.0.1:8080/myv1', 'http://127.0.0.1:8080/myv1/lora-adapters'),
            ('http://127.0.0.1:8080/v1/extra', 'http://127.0.0.1:8080/v1/extra/lora-adapters'),
            ('HTTP://v1.example.com:8080/v1', 'http://v1.example.com:8080/lora-adapters'),
            ('HTTPS://v1.example.com:8443/v1/?q=1#frag', 'https://v1.example.com:8443/lora-adapters'),
            ('http://[::1]:8080/v1', 'http://[::1]:8080/lora-adapters'),
        )
        class _Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *exc): return False
        for base_url, expected_url in cases:
            with self.subTest(base_url=base_url):
                seen = []
                class _Opener:
                    def open(self, request, timeout=None):
                        seen.append(request.full_url)
                        return _Resp(json.dumps(entries).encode())
                with patch('urllib.request.build_opener', return_value=_Opener()):
                    self.assertEqual(entries, served_adapters(base_url))
                self.assertEqual([expected_url], seen)

    def test_redirect_handler_rejects_unsafe_targets_and_allows_valid_same_origin_http(self):
        import json, tempfile, threading, urllib.request
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path
        from attribution_adapter import _AdapterRedirectHandler, served_adapters
        entries = [{'path': '/m/adapter_mixed.gguf', 'scale': 1.0}]
        with tempfile.TemporaryDirectory() as tmp:
            local_file = Path(tmp) / 'lora-adapters'
            local_file.write_text(json.dumps(entries), encoding='utf-8')
            file_target = local_file.as_uri()

            handler = _AdapterRedirectHandler()
            req = urllib.request.Request('http://127.0.0.1:8080/lora-adapters')
            auth_req = urllib.request.Request(
                'http://127.0.0.1:8080/lora-adapters',
                headers={'Authorization': 'Bearer fixture-key'},
            )
            unsafe_targets = (
                file_target,
                file_target.replace('file:///', 'file://localhost/', 1),
                'FILE' + file_target[4:],
                'ftp://127.0.0.1/lora-adapters',
                'data:application/json,[]',
                'http:///lora-adapters',
                'http://127.0.0.1:0/lora-adapters',
                'http://127.0.0.1:99999/lora-adapters',
                'http://127.0.0.1:abc/lora-adapters',
                'http://127.0.0.1:8080/lora\r\n',
                'http://127.0.0.1:8080/lora\t',
                'http://bad host/lora-adapters',
            )
            unsafe_targets = unsafe_targets + (
                'http://127.0.0.1%0d%0a:8080/lora-adapters',
                'http://127.0.0.1%3a8080/lora-adapters',
            )
            for target in unsafe_targets:
                with self.subTest(direct_target=target):
                    self.assertIsNone(handler.redirect_request(req, None, 302, 'Found', {}, target))
                    self.assertIsNone(handler.redirect_request(auth_req, None, 302, 'Found', {}, target))
            invalid_source_req = urllib.request.Request(
                'file:///tmp/lora-adapters',
                headers={'Authorization': 'Bearer fixture-key'},
            )
            self.assertIsNone(handler.redirect_request(
                invalid_source_req, None, 302, 'Found', {}, 'http://127.0.0.1:8080/alt'))
            https_req = urllib.request.Request(
                'https://example.com/lora-adapters',
                headers={'Authorization': 'Bearer fixture-key'},
            )
            same_https = handler.redirect_request(
                https_req, None, 302, 'Found', {}, 'https://EXAMPLE.COM:443/alt?q=1')
            self.assertIsNotNone(same_https)
            self.assertEqual('https://EXAMPLE.COM:443/alt?q=1', same_https.full_url)
            self.assertEqual('Bearer fixture-key', same_https.get_header('Authorization'))

            for location in (
                file_target,
                'ftp://127.0.0.1:21/lora-adapters',
                'data:application/json,[]',
                'http:///lora-adapters',
                'http://127.0.0.1:0/lora-adapters',
                'http://127.0.0.1:99999/lora-adapters',
                'http://127.0.0.1%0d%0a:8080/lora-adapters',
            ):
                with self.subTest(http_redirect=location):
                    source, _ = self.start_server(b'', redirect=location)
                    self.assertIsNone(served_adapters(source))
                    self.assertIsNone(served_adapters(source, api_key='fixture-key'))

        body = json.dumps(entries).encode()
        requests = []

        class SameOriginHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, self.headers.get('Authorization')))
                if self.path == '/lora-adapters':
                    self.send_response(302)
                    self.send_header('Location', f'HTTP://127.0.0.1:{self.server.server_port}/alt/lora-adapters')
                    self.end_headers()
                    return
                if self.path == '/alt/lora-adapters':
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), SameOriginHandler)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join(2)
        self.addCleanup(close)
        self.assertEqual(entries, served_adapters(f'http://127.0.0.1:{server.server_port}/v1', api_key='fixture-key'))
        self.assertEqual([('/lora-adapters', 'Bearer fixture-key'),
                          ('/alt/lora-adapters', 'Bearer fixture-key')], requests)

    def test_valid_local_http_parity_for_v1_trailing_slash_prefix_and_uppercase_scheme(self):
        import json, threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from attribution_adapter import served_adapters
        entries = [{'path': '/m/adapter_mixed.gguf', 'scale': 1.0}]
        body = json.dumps(entries).encode()
        seen_paths = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen_paths.append(self.path)
                if self.path in ('/lora-adapters', '/api/lora-adapters'):
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join(2)
        self.addCleanup(close)

        port = server.server_port
        cases = (
            (f'http://127.0.0.1:{port}', '/lora-adapters'),
            (f'http://127.0.0.1:{port}/v1', '/lora-adapters'),
            (f'http://127.0.0.1:{port}/v1/', '/lora-adapters'),
            (f'HTTP://127.0.0.1:{port}/v1', '/lora-adapters'),
            (f'http://127.0.0.1:{port}/v1?q=1#frag', '/lora-adapters'),
            (f'http://127.0.0.1:{port}/api/v1', '/api/lora-adapters'),
        )
        for base_url, expected_path in cases:
            with self.subTest(base_url=base_url):
                seen_paths.clear()
                self.assertEqual(entries, served_adapters(base_url))
                self.assertEqual([expected_path], seen_paths)


if __name__ == "__main__":
    unittest.main()
