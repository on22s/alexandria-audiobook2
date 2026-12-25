"""Cross-site and DNS-rebinding requests are refused (GHSA-vp9p-437w-q5x9),
and the ways the owner really reaches the app still work: direct loopback,
Pinokio's *.localhost proxy, LAN IPs, Docker, and clients with no Origin."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import hypothesis_profile
from hypothesis import example, given, strategies as st

from request_origin import get_request_refusal, is_allowed_host, is_allowed_source

CORS = ["http://127.0.0.1:4200", "http://localhost:4200"]
APP_DIR = Path(__file__).resolve().parent.parent


def refusal(method="POST", host="127.0.0.1:4200", origin=None, referer=None,
            origins=CORS, hosts=()):
    result = get_request_refusal(method, host, origin, referer, origins, hosts)
    return result[0] if result else None


class HostTests(unittest.TestCase):
    def test_rebinding_hostnames_are_refused_on_every_method(self):
        for host in ("evil.example", "evil.example:4200", "localhost.evil.com",
                     "evil.localhost.example.com", "", None, "[bad"):
            for method in ("GET", "POST"):
                self.assertEqual("host", refusal(method, host), (host, method))

    def test_ip_localhost_and_dotless_hosts_are_allowed(self):
        for host in ("127.0.0.1:4200", "10.0.0.12:42000", "[::1]:4200", "203.0.113.9",
                     "localhost:4200", "4200.localhost", "LOCALHOST", "testserver", "mybox:4200"):
            self.assertTrue(is_allowed_host(host), host)

    def test_a_configured_hostname_is_allowed(self):
        self.assertFalse(is_allowed_host("box.lan:4200"))
        self.assertTrue(is_allowed_host("box.lan:4200", [None, 123, " Box.LAN "]))
        self.assertFalse(is_allowed_host("evil.com@box.lan:4200", ["box.lan"]))
        self.assertFalse(is_allowed_host("box.lan:", ["box.lan"]))

    def test_bracketed_ipv6_hosts_with_and_without_port_are_allowed(self):
        for host in ("[::1]", "[::1]:8000", "[2001:DB8::1]:8000", "[2606:4700:4700::1111]",
                     "[2606:4700:4700::1111]:8443", "[fe80::1%25eth0]:8000",
                     "a.b.localhost", "alexandria_app:4200"):
            self.assertTrue(is_allowed_host(host), host)

    def test_malformed_and_spoofed_host_headers_are_refused(self):
        bad_hosts = (
            "evil.com@127.0.0.1:8000", "@127.0.0.1:8000", "evil.com:80@localhost",
            "evil.com\\@127.0.0.1:8000", "localhost\\evil",
            "127.0.0.1:8000/evil.com", "127.0.0.1:8000/", "mybox:8000/path",
            "127.0.0.1:8000?evil.com", "127.0.0.1:8000?",
            "127.0.0.1:8000#evil.com", "127.0.0.1:8000#",
            " localhost", "localhost ", "local host", "local\thost",
            "127.0.0.1\r\n:8000", "localhost\n", "localhost\u00a0", "localhost\u2028",
            "localhost\x00", "localhost\x1f", "localhost\x7f",
            "localhost:0", "127.0.0.1:0", "[::1]:0", "localhost:00",
            "localhost:", "127.0.0.1:", "[::1]:",
            ".localhost", "..localhost", ".a.localhost", "a..localhost",
            123, b"localhost", ["localhost"],
        )
        for host in bad_hosts:
            self.assertFalse(is_allowed_host(host, ["box.lan"]), host)
            self.assertEqual("host", refusal("GET", host, hosts=["box.lan"]), host)
            self.assertEqual("host", refusal("POST", host, origin="http://127.0.0.1:8000", hosts=["box.lan"]), host)


class OriginTests(unittest.TestCase):
    def test_cross_site_unsafe_requests_are_refused(self):
        for origin in ("http://evil.example", "https://attacker.example", "null", "NULL",
                       "http://1.2.3.4", "http://evil.localhost.example.com",
                       "http://localhost.evil.com", "ftp://127.0.0.1", "garbage"):
            for method in ("POST", "PUT", "PATCH", "DELETE"):
                self.assertEqual("origin", refusal(method, origin=origin), (origin, method))

    def test_a_cross_site_referer_alone_is_refused(self):
        self.assertEqual("origin", refusal(referer="http://evil.example/page?x=1"))
        self.assertEqual("origin", refusal(referer="not a url"))

    def test_safe_methods_are_not_origin_checked(self):
        for method in ("GET", "HEAD", "OPTIONS"):
            self.assertIsNone(refusal(method, origin="http://evil.example"))

    def test_same_origin_and_local_sources_are_allowed(self):
        cases = [("127.0.0.1:4200", "http://127.0.0.1:4200"),
                 ("127.0.0.1:4200", "https://4200.localhost"),        # Pinokio proxy, Host rewritten
                 ("4200.localhost", "https://4200.localhost"),        # Pinokio proxy, Host passed through
                 ("10.0.0.12:42000", "http://10.0.0.12:42000"),       # LAN access
                 ("127.0.0.1:9999", "http://localhost:4200"),         # the CORS fixture's shape
                 ("box", "http://box"),                               # same origin, default port
                 ("box:443", "https://box"),
                 ("192.168.1.5:4200", "http://192.168.1.5:4200")]
        for host, origin in cases:
            self.assertIsNone(refusal(host=host, origin=origin), (host, origin))

    def test_a_same_name_on_another_port_is_not_same_origin(self):
        self.assertEqual("origin", refusal(host="box:4200", origin="http://box:8080"))

    def test_a_local_referer_is_allowed_and_no_origin_or_referer_is_a_non_browser_client(self):
        self.assertIsNone(refusal(referer="http://127.0.0.1:4200/static/index.html"))
        self.assertIsNone(refusal(origin=None, referer=None))
        self.assertIsNone(refusal(origin="  ", referer=None))

    def test_configured_origins_are_allowed(self):
        self.assertEqual("origin", refusal(origin="https://audio.example.com"))
        self.assertIsNone(refusal(origin="https://audio.example.com",
                                  origins=CORS + [None, 123, " https://audio.example.com "]))
        self.assertIsNone(refusal(referer="https://[2606:4700:4700::2222]:8443/app",
                                  origins=CORS + ["https://[2606:4700:4700::2222]:8443"]))
        # A pasted URL in the setting keeps working; only its origin counts.
        for setting in ("https://audio.example.com/", " https://audio.example.com/app ",
                        "HTTPS://Audio.Example.com:443/?x=1", "https://audio.example.com#top"):
            self.assertIsNone(refusal(origin="https://audio.example.com", origins=[setting]), setting)
            self.assertIsNone(refusal(referer="https://audio.example.com/app", origins=[setting]), setting)
            self.assertEqual("origin", refusal(origin="https://audio.example.com:8443", origins=[setting]), setting)
            self.assertEqual("origin", refusal(origin="https://audio.example.com/", origins=[setting]), setting)
        for setting in ("https://evil.com@audio.example.com/", "https://audio.example.com:0/",
                        "https://other.example.com/audio.example.com", "*", "/", ""):
            self.assertEqual("origin", refusal(origin="https://audio.example.com", origins=[setting]), setting)

    def test_same_origin_ipv6_referer_matches_origin_with_and_without_port(self):
        cases = (
            ("[::1]:8000", "http://[::1]:8000", "http://[::1]:8000/"),
            ("[::1]", "http://[::1]", "http://[::1]/"),
            ("[::1]", "https://[::1]", "https://[::1]/page?x=1"),
            ("[2606:4700:4700::1111]:8000", "http://[2606:4700:4700::1111]:8000",
             "http://[2606:4700:4700::1111]:8000/api"),
            ("[2606:4700:4700::1111]", "https://[2606:4700:4700::1111]",
             "https://[2606:4700:4700::1111]/api#top"),
            ("[fe80::1%25eth0]:8000", "http://[fe80::1%25eth0]:8000",
             "http://[fe80::1%25eth0]:8000/"),
        )
        for host, origin, referer in cases:
            self.assertIsNone(refusal(host=host, origin=origin), (host, origin))
            self.assertIsNone(refusal(host=host, referer=referer), (host, referer))

    def test_cross_origin_or_port_zero_ipv6_referer_is_still_refused(self):
        wrong_port = get_request_refusal(
            "POST", "[2606:4700:4700::1111]:8000", None,
            "http://[2606:4700:4700::1111]:9999/api", CORS)
        self.assertIsNotNone(wrong_port)
        self.assertEqual("origin", wrong_port[0])
        self.assertIn("http://[2606:4700:4700::1111]:9999", wrong_port[1])

        wrong_host = get_request_refusal(
            "POST", "[2606:4700:4700::1111]:8000", None,
            "http://[2606:4700:4700::2222]:8000/api", CORS)
        self.assertIsNotNone(wrong_host)
        self.assertEqual("origin", wrong_host[0])
        self.assertIn("http://[2606:4700:4700::2222]:8000", wrong_host[1])

        self.assertEqual("origin", refusal(host="box", origin="http://box:0"))
        self.assertEqual("origin", refusal(host="[::1]", origin="http://[::1]:0"))
        self.assertEqual("origin", refusal(host="[::1]", referer="http://[::1]:0/"))

    def test_malformed_origin_and_referer_authorities_are_refused(self):
        bad_origins = (
            "http://evil.com@127.0.0.1:8000",
            "http://evil.com\\@127.0.0.1:8000",
            "http://@127.0.0.1:8000",
            "http://evil.com@[::1]:8000",
            "http://127.0.0.1:8000\\evil",
            "http://127.0.0.1:8000/",
            "http://127.0.0.1:8000/evil",
            "http://127.0.0.1:8000?",
            "http://127.0.0.1:8000?evil",
            "http://127.0.0.1:8000#",
            "http://127.0.0.1:8000#evil",
            "http:127.0.0.1:8000",
            "http:/127.0.0.1:8000",
            " http://127.0.0.1:8000",
            "http://127.0.0.1:8000 ",
            "http://127.0.0.1\t:8000",
            "http://127.0.0.1\r\n:8000",
            "http://loca\nlhost:8000",
            "http://localhost\u00a0",
            "http://localhost\x00",
            "http://localhost\x7f",
            "http://127.0.0.1:",
            "http://[::1]:",
            "http://.localhost:8000",
            "http://..localhost:8000",
            "http://.a.localhost:8000",
            "http://a..localhost:8000",
        )
        for orig in bad_origins:
            self.assertEqual("origin", refusal(host="box:8000", origin=orig), orig)
        for orig in (
            "http://evil.com@allowed.example",
            "http://allowed.example/",
            "http://allowed.example/path",
            "http://allowed.example?q=1",
            "http://allowed.example#f",
        ):
            self.assertEqual(
                "origin",
                refusal(host="box", origin=orig, origins=["http://allowed.example"]),
                orig,
            )
        for bad_ref in (
            "http://evil.com@[::1]:8000/",
            "http://evil.com\\@127.0.0.1:8000/",
            "http://127.0.0.1:8000\\evil",
            "http://127.0.0.1\t:8000/",
            "http://127.0.0.1\r\n:8000/",
            " http://[::1]:8000/",
            "http://[::1]:/",
            "http://.localhost:8000/",
            "http://..localhost:8000/",
            123,
            b"http://[::1]:8000/",
        ):
            self.assertEqual("origin", refusal(host="box:8000", referer=bad_ref), bad_ref)
        self.assertFalse(is_allowed_source(123, "127.0.0.1:8000"))
        self.assertTrue(is_allowed_source("http://192.168.1.5:8080", "box:8000"))
        self.assertFalse(is_allowed_source("http://8.8.8.8:8080", "box:8000"))
        self.assertIsNone(refusal(host="127.0.0.1:8000", referer="http://127.0.0.1:8000/user@home?a=1#frag"))
        self.assertIsNone(refusal(host="[::1]:8000", referer="HTTP://[::1]:8000/@user/page?a=1#frag"))
        # The path of a Referer decides nothing: raw UTF-8 "\u00e0" arrives as "\u00c3\u00a0".
        for path in ("voil\u00c3\u00a0", "\u00c3\u0085", "a b", "a\x00b"):
            self.assertIsNone(refusal(host="8.8.8.8", referer=f"http://8.8.8.8/{path}"), path)
            self.assertEqual("origin", refusal(host="8.8.8.8", referer=f"http://8.8.4.4/{path}"), path)


class AppGateTests(unittest.TestCase):
    """Through the real app: the advisory's four routes."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import app as app_module
        cls.client = TestClient(app_module.app)

    def test_the_advisory_routes_are_refused_before_their_handlers(self):
        for path in ("/api/chunks/0/insert", "/api/benchmark/cancel",
                     "/api/lora/models/some_adapter/promote", "/api/merge"):
            for origin in ("http://evil.example", "https://attacker.example"):
                response = self.client.post(path, headers={"Origin": origin})
                self.assertEqual(403, response.status_code, (path, origin, response.text))
                self.assertIn("Cross-site request", response.text)

    def test_a_refused_request_changes_nothing_and_an_allowed_one_does(self):
        from routers import benchmark
        state = {"running": True, "cancel": False, "logs": []}
        with patch.dict(benchmark.process_state, {"benchmark": state}):
            refused = self.client.post("/api/benchmark/cancel", headers={"Origin": "http://evil.example"})
            self.assertEqual((403, False), (refused.status_code, state["cancel"]))
            allowed = self.client.post("/api/benchmark/cancel", headers={"Origin": "http://testserver"})
            self.assertEqual((200, True), (allowed.status_code, state["cancel"]))

    def test_a_rebinding_host_is_refused_even_for_reads_and_static_files(self):
        for path in ("/api/config", "/static/index.html"):
            response = self.client.get(path, headers={"Host": "evil.example"})
            self.assertEqual(400, response.status_code, path)
            self.assertIn("ALEXANDRIA_ALLOWED_HOSTS", response.text)

    def test_a_cors_preflight_is_still_answered(self):
        response = self.client.options("/api/merge", headers={
            "Origin": "http://localhost:4200", "Access-Control-Request-Method": "POST"})
        self.assertEqual(200, response.status_code)
        self.assertEqual("http://localhost:4200", response.headers.get("access-control-allow-origin"))

    def test_same_origin_ipv6_referer_is_allowed_and_malformed_hosts_are_refused(self):
        from routers import benchmark
        state = {"running": True, "cancel": False, "logs": []}
        with patch.dict(benchmark.process_state, {"benchmark": state}):
            response = self.client.post(
                "/api/benchmark/cancel",
                headers={"Host": "[::1]:4200", "Referer": "http://[::1]:4200/static/index.html"})
            self.assertEqual((200, True), (response.status_code, state["cancel"]), response.text)

        for bad_host in ("evil.com@127.0.0.1:4200", "localhost:0", "[::1]:0", "localhost:", ".localhost", "..localhost"):
            response = self.client.get("/api/config", headers={"Host": bad_host})
            self.assertEqual(400, response.status_code, (bad_host, response.text))
            self.assertIn("ALEXANDRIA_ALLOWED_HOSTS", response.text)

        for bad_origin in (
            "http://evil.com@127.0.0.1:4200",
            "http://evil.com\\@127.0.0.1:4200",
            "http://127.0.0.1:4200/evil",
            "http://127.0.0.1:4200?evil",
            "http://127.0.0.1:4200#evil",
            "http://127.0.0.1\t:4200",
            "http://127.0.0.1:",
            "http://[::1]:",
            "http://.localhost:4200",
        ):
            response = self.client.post(
                "/api/benchmark/cancel",
                headers={"Host": "127.0.0.1:4200", "Origin": bad_origin})
            self.assertEqual(403, response.status_code, (bad_origin, response.text))

        for bad_referer in (
            "http://evil.com@[::1]:4200/",
            "http://evil.com\\@127.0.0.1:4200/",
            "http://[::1]:/",
        ):
            response = self.client.post(
                "/api/benchmark/cancel",
                headers={"Host": "[::1]:4200", "Referer": bad_referer})
            self.assertEqual(403, response.status_code, (bad_referer, response.text))


_BARE_HOSTS = st.sampled_from([
    "127.0.0.1", "10.0.0.12", "192.168.1.5", "localhost", "4200.localhost",
    "mybox", "testserver", "[::1]", "[fe80::1]", "[fd12::1]",
    "[2001:db8::1]", "[2606:4700:4700::1111]", "[2606:4700:4700::2222]",
])
_PORTS = st.one_of(st.none(), st.sampled_from([80, 443, 4200, 8000, 8443, 9999]))
_HOST_WITH_OPTIONAL_PORT = st.tuples(_BARE_HOSTS, _PORTS).map(
    lambda pair: f"{pair[0]}:{pair[1]}" if pair[1] is not None else pair[0])
_BASE_HOSTS_FOR_ATTACK = st.sampled_from([
    "127.0.0.1", "127.0.0.1:8000", "localhost", "localhost:4200",
    "[::1]", "[::1]:8000", "mybox", "mybox:8000", "box.lan", "box.lan:4200",
])
_ATTACK_TOKENS = st.sampled_from(["", "evil.com", "user:pass", "path", "a=1", "frag", "evil.com\\"])
_WHITESPACE_CHARS = st.sampled_from([" ", "\t", "\r", "\n", "\r\n", "\x0b", "\x0c", "\u00a0", "\u2028"])
_CONTROL_CHARS = st.sampled_from(["\x00", "\x01", "\x1f", "\x7f"])


def _inject_char(base, ch, where):
    if where == 0:
        return ch + base
    if where == 1:
        mid = len(base) // 2
        return base[:mid] + ch + base[mid:]
    return base + ch


_MALFORMED_HOSTS = st.one_of(
    st.tuples(_ATTACK_TOKENS, _BASE_HOSTS_FOR_ATTACK).map(lambda t: f"{t[0]}@{t[1]}"),
    st.tuples(_BASE_HOSTS_FOR_ATTACK, _ATTACK_TOKENS).map(lambda t: f"{t[0]}/{t[1]}"),
    st.tuples(_BASE_HOSTS_FOR_ATTACK, _ATTACK_TOKENS).map(lambda t: f"{t[0]}?{t[1]}"),
    st.tuples(_BASE_HOSTS_FOR_ATTACK, _ATTACK_TOKENS).map(lambda t: f"{t[0]}#{t[1]}"),
    st.tuples(_BASE_HOSTS_FOR_ATTACK, _ATTACK_TOKENS).map(lambda t: f"{t[0]}\\{t[1]}"),
    st.tuples(_ATTACK_TOKENS, _BASE_HOSTS_FOR_ATTACK).map(lambda t: f"{t[0]}\\@{t[1]}"),
    st.tuples(_BASE_HOSTS_FOR_ATTACK, _WHITESPACE_CHARS, st.integers(0, 2)).map(
        lambda t: _inject_char(t[0], t[1], t[2])),
    st.tuples(_BASE_HOSTS_FOR_ATTACK, _CONTROL_CHARS, st.integers(0, 2)).map(
        lambda t: _inject_char(t[0], t[1], t[2])),
    st.tuples(
        st.sampled_from(["127.0.0.1", "localhost", "[::1]", "mybox", "box.lan", "4200.localhost"]),
        st.sampled_from(["", "0", "00", "0000"]),
    ).map(lambda t: f"{t[0]}:{t[1]}"),
    st.sampled_from([".localhost", "..localhost", ".a.localhost", "a..localhost"]),
)
_VALID_HOSTS = st.tuples(
    st.one_of(
        st.ip_addresses(v=4).map(str),
        st.ip_addresses(v=6).map(lambda ip: f"[{ip}]"),
        st.sampled_from([
            "localhost", "LOCALHOST", "4200.localhost", "sub.localhost",
            "mybox", "testserver", "alexandria_app", "box.lan", "Box.LAN",
        ]),
    ),
    st.one_of(st.none(), st.integers(min_value=1, max_value=65535)),
).map(lambda pair: f"{pair[0]}:{pair[1]}" if pair[1] is not None else pair[0])
_ARBITRARY_URL_STRINGS = st.one_of(
    st.none(),
    st.text(max_size=40),
    st.lists(
        st.sampled_from([
            "http://", "https://", "ftp://", "[", "]", "::1", "127.0.0.1", "localhost",
            ":", "0", "80", "99999", "@", "/", "\\", "?", "#", " ", "\t", "\r\n",
            "\x00", "\x7f", "evil.com", "%25eth0",
        ]),
        max_size=8,
    ).map("".join),
)


class RequestOriginPropertyTests(unittest.TestCase):
    def test_properties_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 5)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @example(method="POST", host="[::1]:8000", source_host="[::1]:8000",
             scheme="http", path="/", same_host=True, allow_source=False, pasted_url=False)
    @example(method="POST", host="[::1]", source_host="[::1]",
             scheme="http", path="/", same_host=True, allow_source=False, pasted_url=False)
    @example(method="POST", host="[2606:4700:4700::1111]:8000",
             source_host="[2606:4700:4700::1111]:8000",
             scheme="http", path="/api", same_host=True, allow_source=False, pasted_url=False)
    @example(method="POST", host="[2606:4700:4700::1111]:8000",
             source_host="[2606:4700:4700::2222]:8000",
             scheme="http", path="/api", same_host=False, allow_source=False, pasted_url=False)
    @example(method="POST", host="127.0.0.1:4200",
             source_host="[2606:4700:4700::2222]:8000",
             scheme="https", path="/", same_host=False, allow_source=True, pasted_url=True)
    @given(
        method=st.sampled_from(["POST", "PUT", "PATCH", "DELETE"]),
        host=_HOST_WITH_OPTIONAL_PORT,
        source_host=_HOST_WITH_OPTIONAL_PORT,
        scheme=st.sampled_from(["http", "https"]),
        path=st.sampled_from(["/", "/api/x", "/api/x?a=1", "/page#frag"]),
        same_host=st.booleans(),
        allow_source=st.booleans(),
        pasted_url=st.booleans(),
    )
    def test_origin_and_referer_agree_across_hosts_including_ipv6(
        self, method, host, source_host, scheme, path, same_host, allow_source, pasted_url
    ):
        effective_source = host if same_host else source_host
        origin = f"{scheme}://{effective_source}"
        referer = f"{origin}{path}"
        # the setting may be the bare origin or a pasted URL with a path
        allowed_origins = ((referer if pasted_url else origin),) if allow_source else ()

        origin_refusal = get_request_refusal(method, host, origin, None, allowed_origins)
        referer_refusal = get_request_refusal(method, host, None, referer, allowed_origins)

        self.assertEqual(
            origin_refusal[0] if origin_refusal else None,
            referer_refusal[0] if referer_refusal else None,
            (host, origin, referer, origin_refusal, referer_refusal),
        )
        if same_host or allow_source:
            self.assertIsNone(origin_refusal, (host, origin))
            self.assertIsNone(referer_refusal, (host, referer))
        elif referer_refusal is not None and effective_source.startswith("["):
            bracketed = effective_source.split("]", 1)[0] + "]"
            self.assertIn(f"{scheme}://{bracketed}:", referer_refusal[1])

    @example(bad_host="evil.com@127.0.0.1:8000")
    @example(bad_host="evil.com\\@127.0.0.1:8000")
    @example(bad_host="127.0.0.1:8000/evil.com")
    @example(bad_host="127.0.0.1:8000?evil.com")
    @example(bad_host="127.0.0.1:8000#evil.com")
    @example(bad_host="localhost:0")
    @example(bad_host="[::1]:0")
    @example(bad_host="localhost:")
    @example(bad_host="[::1]:")
    @example(bad_host=".localhost")
    @example(bad_host="..localhost")
    @example(bad_host=" local host")
    @example(bad_host="127.0.0.1\r\n:8000")
    @example(bad_host="localhost\x00")
    @example(bad_host="localhost\x7f")
    @given(bad_host=_MALFORMED_HOSTS)
    def test_malformed_host_headers_are_always_rejected(self, bad_host):
        self.assertFalse(is_allowed_host(bad_host, ("box.lan",)), bad_host)
        refused = get_request_refusal("POST", bad_host, "http://127.0.0.1:8000", None, CORS, ("box.lan",))
        self.assertIsNotNone(refused)
        self.assertEqual("host", refused[0])

    @example(scheme="http", bad_authority="evil.com@127.0.0.1:8000")
    @example(scheme="http", bad_authority="evil.com\\@127.0.0.1:8000")
    @example(scheme="http", bad_authority="127.0.0.1:8000/evil")
    @example(scheme="http", bad_authority="127.0.0.1:8000?evil")
    @example(scheme="http", bad_authority="127.0.0.1:8000#evil")
    @example(scheme="http", bad_authority="127.0.0.1\t:8000")
    @example(scheme="http", bad_authority="127.0.0.1:")
    @example(scheme="http", bad_authority="[::1]:")
    @example(scheme="http", bad_authority=".localhost")
    @given(
        scheme=st.sampled_from(["http", "https"]),
        bad_authority=_MALFORMED_HOSTS,
    )
    def test_malformed_origin_headers_are_always_rejected(self, scheme, bad_authority):
        origin = f"{scheme}://{bad_authority}"
        refused = get_request_refusal("POST", "box:8000", origin, None, CORS + ["http://box.lan:4200"])
        self.assertIsNotNone(refused, origin)
        self.assertEqual("origin", refused[0], origin)

    @example(host="[::1]")
    @example(host="[::1]:8000")
    @example(host="127.0.0.1:4200")
    @example(host="box.lan:4200")
    @given(host=_VALID_HOSTS)
    def test_valid_hosts_remain_allowed(self, host):
        self.assertTrue(is_allowed_host(host, (" Box.LAN ",)), host)

    @given(
        method=_ARBITRARY_URL_STRINGS,
        host=_ARBITRARY_URL_STRINGS,
        origin=_ARBITRARY_URL_STRINGS,
        referer=_ARBITRARY_URL_STRINGS,
        allowed_origins=st.lists(_ARBITRARY_URL_STRINGS, max_size=3),
        allowed_hosts=st.lists(st.text(max_size=20), max_size=3),
    )
    def test_arbitrary_strings_never_crash_request_origin(
        self, method, host, origin, referer, allowed_origins, allowed_hosts
    ):
        allowed = is_allowed_host(host, allowed_hosts)
        self.assertIsInstance(allowed, bool)
        result = get_request_refusal(method, host, origin, referer, allowed_origins, allowed_hosts)
        self.assertTrue(
            result is None
            or (isinstance(result, tuple) and len(result) == 2
                and result[0] in ("host", "origin") and isinstance(result[1], str)),
            result,
        )
        if isinstance(host, str) and any(
            ch in "@/\\?#" or ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in host
        ):
            self.assertFalse(allowed, host)
            self.assertIsNotNone(result)
            self.assertEqual("host", result[0])


class AuthOrderTests(unittest.TestCase):
    def test_the_gate_runs_before_basic_auth_and_auth_still_applies(self):
        """With a password set (a fresh interpreter, since the auth gate is
        registered at import): a cross-site POST is refused 403 without
        credentials; a same-origin one still needs them."""
        probe = (
            "from fastapi.testclient import TestClient\n"
            "import app, base64\n"
            "c = TestClient(app.app)\n"
            "auth = {'Authorization': 'Basic ' + base64.b64encode(b'alexandria:pw').decode()}\n"
            "print(c.post('/api/benchmark/cancel', headers={'Origin': 'http://evil.example'}).status_code,\n"
            "      c.post('/api/benchmark/cancel', headers={'Origin': 'http://evil.example', **auth}).status_code,\n"
            "      c.post('/api/benchmark/cancel').status_code,\n"
            "      c.post('/api/benchmark/cancel', headers=auth).status_code)\n")
        with tempfile.TemporaryDirectory() as data_dir:
            env = {**os.environ, "ALEXANDRIA_AUTH_PASSWORD": "pw", "ALEXANDRIA_DATA_DIR": data_dir}
            result = subprocess.run([sys.executable, "-c", probe], cwd=APP_DIR, env=env,
                                    capture_output=True, text=True, timeout=120)
        self.assertEqual(0, result.returncode, result.stderr[-2000:])
        # refused before auth; refused with auth too; no creds -> 401; creds -> the handler (400: none running)
        self.assertEqual("403 403 401 400", result.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    unittest.main()
