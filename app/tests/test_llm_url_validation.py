"""Regression tests for local and thundercompute.net LLM URL validation (#4033)."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
import lmstudio_settings as settings
from routers import system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests.refactor_patch_helpers import patch_family


class LlmUrlValidationTests(unittest.TestCase):
    REJECTED_LOCAL_AND_THUNDER_URLS = (
        # Userinfo on local and Thunder endpoints
        ("thunder_userinfo_http", "http://evil@sub.thundercompute.net:8000"),
        ("thunder_userinfo_https", "https://evil@sub.thundercompute.net:8000/v1"),
        ("thunder_user_pass", "https://user:pass@sub.thundercompute.net/v1"),
        ("thunder_empty_userinfo", "https://@sub.thundercompute.net/v1"),
        ("local_userinfo", "http://evil@127.0.0.1:8080/v1"),
        ("local_user_pass", "http://user:pass@localhost:11434/v1"),
        ("local_empty_userinfo", "http://@127.0.0.1:8080/v1"),
        ("ipv6_userinfo", "http://user@[::1]:8080/v1"),
        # Query strings (including empty '?')
        ("local_query", "http://127.0.0.1:8080/v1?x=1"),
        ("local_empty_query", "http://127.0.0.1:8080/v1?"),
        ("local_root_query", "http://127.0.0.1:8080?x=1"),
        ("thunder_query", "https://sub.thundercompute.net:8000/v1?x=1"),
        ("thunder_empty_query", "https://sub.thundercompute.net:8000/v1?"),
        # Fragments (including empty '#')
        ("local_fragment", "http://127.0.0.1:8080/v1#frag"),
        ("local_empty_fragment", "http://127.0.0.1:8080/v1#"),
        ("local_root_fragment", "http://127.0.0.1:8080#frag"),
        ("thunder_fragment", "https://sub.thundercompute.net:8000/v1#frag"),
        ("thunder_empty_fragment", "https://sub.thundercompute.net:8000/v1#"),
        # Path params (final, non-final, trailing semicolon) and backslashes
        ("local_params", "http://127.0.0.1:8080/v1;a=b"),
        ("local_params_nonfinal", "http://127.0.0.1:8080/v1;a=b/chat"),
        ("local_params_trailing_semi", "http://127.0.0.1:8080/v1;"),
        ("thunder_params", "https://sub.thundercompute.net:8000/v1;a=b"),
        ("thunder_params_nonfinal", "https://sub.thundercompute.net:8000/v1;a=b/chat"),
        ("thunder_params_trailing_semi", "https://sub.thundercompute.net:8000/v1;"),
        ("local_backslash_authority", "http://evil.com\\@127.0.0.1:8080/v1"),
        ("local_backslash_path", "http://127.0.0.1:8080\\v1"),
        ("thunder_backslash", "https://sub.thundercompute.net\\v1"),
        # Empty explicit ports
        ("local_empty_port_ipv4", "http://127.0.0.1:/v1"),
        ("local_empty_port_localhost", "http://localhost:/v1"),
        ("local_empty_port_ipv6", "http://[::1]:/v1"),
        ("local_empty_port_bare", "http://127.0.0.1:"),
        ("local_empty_port_ipv6_bare", "http://[::1]:"),
        ("thunder_empty_port", "https://sub.thundercompute.net:/v1"),
        # Control characters anywhere in URL (C0, DEL, non-space C1, Cf format, Cs surrogate, ws)
        ("local_tab_after_query", "http://127.0.0.1:8080/v1?a=b\t"),
        ("local_tab_in_path", "http://127.0.0.1:8080/v1/\tfoo"),
        ("local_trailing_tab", "http://127.0.0.1:8080/v1\t"),
        ("local_leading_tab", "\thttp://127.0.0.1:8080/v1"),
        ("local_crlf_in_path", "http://127.0.0.1:8080/v1\r\nX-Injected: 1"),
        ("local_trailing_newline", "http://127.0.0.1:8080/v1\n"),
        ("local_leading_cr", "\rhttp://127.0.0.1:8080/v1"),
        ("local_nul_in_path", "http://127.0.0.1:8080/v1\x00"),
        ("local_del_in_path", "http://127.0.0.1:8080/v1\x7f"),
        ("local_c1_nel_in_path", "http://127.0.0.1:8080/v1\x85"),
        ("local_c1_nonspace_80", "http://127.0.0.1:8080/v1\x80"),
        ("local_c1_nonspace_9f", "http://127.0.0.1:8080/v1\x9f"),
        ("local_cf_zwsp", "http://127.0.0.1:8080/v1\u200b"),
        ("local_cf_bom", "http://127.0.0.1:8080/v1\ufeff"),
        ("local_cf_shy", "http://127.0.0.1:8080/v1\u00ad"),
        ("local_cf_rlo", "http://127.0.0.1:8080/v1\u202e"),
        ("local_cf_wj", "http://127.0.0.1:8080/v1\u2060"),
        ("local_surrogate", "http://127.0.0.1:8080/v1\ud800"),
        ("local_space_in_path", "http://127.0.0.1:8080/v1/my path"),
        ("local_unicode_ws", "\u2028http://127.0.0.1:8080/v1"),
        ("local_trailing_nbsp", "http://127.0.0.1:8080/v1\u00a0"),
        ("local_leading_nbsp", "\u00a0http://127.0.0.1:8080/v1"),
        # Dot-only hosts and trailing-dot IP literals
        ("root_dot_host", "http://./v1"),
        ("root_dot_port", "http://.:8080/v1"),
        ("root_dot_https", "https://./v1"),
        ("double_dot_host", "http://../v1"),
        ("trailing_dot_ipv4_loopback", "http://127.0.0.1.:8080/v1"),
        ("trailing_dot_ipv4_any", "http://0.0.0.0.:8080/v1"),
        ("trailing_dot_ipv4_alt", "http://127.0.0.2.:8080/v1"),
        ("double_dot_localhost", "http://localhost..:1234/v1"),
        ("thunder_tab_in_path", "https://sub.thundercompute.net:8000/v1\t"),
        ("thunder_crlf_in_path", "https://sub.thundercompute.net:8000/v1\r\n"),
        ("thunder_nul_in_path", "https://sub.thundercompute.net:8000/v1\x00"),
        ("thunder_c1_nonspace_80", "https://sub.thundercompute.net:8000/v1\x80"),
        ("thunder_cf_zwsp", "https://sub.thundercompute.net:8000/v1\u200b"),
        ("thunder_space_in_path", "https://sub.thundercompute.net:8000/v1/bad path"),
        # Malformed thundercompute DNS labels
        ("thunder_leading_dot", "https://.thundercompute.net/v1"),
        ("thunder_double_dot", "https://a..b.thundercompute.net/v1"),
        ("thunder_leading_hyphen", "https://-foo.thundercompute.net/v1"),
        ("thunder_trailing_hyphen", "https://foo-.thundercompute.net/v1"),
        ("thunder_underscore", "https://foo_bar.thundercompute.net/v1"),
        ("thunder_percent_label", "https://foo%2ebar.thundercompute.net/v1"),
        ("thunder_trailing_dot", "https://abc-8000.thundercompute.net./v1"),
        ("thunder_apex_trailing_dot", "https://thundercompute.net./v1"),
        ("thunder_label_64_chars", "https://" + ("a" * 64) + ".thundercompute.net/v1"),
        ("thunder_fqdn_over_253", "https://" + ("a" * 60 + ".") * 4 + "thundercompute.net/v1"),
        # Schemes and ports
        ("local_port_zero", "http://127.0.0.1:0/v1"),
        ("thunder_port_zero", "https://sub.thundercompute.net:0/v1"),
        ("file_scheme", "file:///etc/passwd"),
        ("ftp_scheme", "ftp://127.0.0.1:21/v1"),
        ("whitespace_only", "   "),
    )

    VALID_LOCAL_AND_THUNDER_URLS = (
        ("localhost_default", "http://localhost:11434/v1"),
        ("localhost_trailing_dot", "http://localhost.:1234/v1"),
        ("loopback_ipv4", "http://127.0.0.1:1234/v1"),
        ("loopback_ipv4_trailing_slash", "http://127.0.0.2:1234/v1/"),
        ("loopback_ipv4_no_path", "http://127.0.0.1:8080"),
        ("loopback_ipv4_https", "https://127.0.0.1:8443/v1"),
        ("loopback_ipv6", "http://[::1]:1234/v1"),
        ("loopback_ipv6_default_port", "http://[::1]/v1"),
        ("loopback_ipv4_mapped_ipv6", "http://[::ffff:127.0.0.1]:1234/v1"),
        ("padded_spaces_local", "  http://127.0.0.1:1234/v1  "),
        ("padded_spaces_ipv6", "  http://[::1]:1234/v1 "),
        ("thunder_subdomain", "https://abc-8000.thundercompute.net/v1"),
        ("thunder_single_char_label", "https://a.thundercompute.net/v1"),
        ("thunder_http_subdomain", "http://sub.thundercompute.net:8000/v1"),
        ("thunder_subdomain_port", "https://instance.thundercompute.net:1234/v1"),
        ("thunder_subdomain_port_no_path", "https://instance.thundercompute.net:1234"),
        ("thunder_nested_subdomain", "https://a.b.thundercompute.net:8000/v1"),
        ("thunder_apex", "https://thundercompute.net/v1"),
        ("thunder_padded_spaces", "  https://abc-8000.thundercompute.net/v1  "),
        ("openai_hosted", "https://api.openai.com/v1"),
        ("deepseek_hosted", "https://api.deepseek.com/v1"),
        ("openrouter_hosted", "https://openrouter.ai/api/v1"),
    )

    def test_rejected_urls_fail_normalize_and_validator(self):
        host_policy_only = {
            "thunder_leading_dot",
            "thunder_double_dot",
            "thunder_leading_hyphen",
            "thunder_trailing_hyphen",
            "thunder_underscore",
            "thunder_percent_label",
            "thunder_trailing_dot",
            "thunder_apex_trailing_dot",
            "thunder_label_64_chars",
            "thunder_fqdn_over_253",
        }
        for label, url in self.REJECTED_LOCAL_AND_THUNDER_URLS:
            with self.subTest(case=label, url=url):
                if label not in host_policy_only:
                    self.assertIsNone(settings.normalize_llm_endpoint(url, strict=True))
                with self.assertRaises(core.LLMConfigError) as raised:
                    core._validate_local_llm_base_url(url)
                # Userinfo passwords must never be echoed back in error text.
                self.assertNotIn("user:pass", str(raised.exception))

        # Dot-only hosts and trailing-dot IP literals must not classify as local or usable endpoints.
        for bad_local in (
            "http://./v1",
            "http://.:8080/v1",
            "https://./v1",
            "http://../v1",
            "http://127.0.0.1.:8080/v1",
            "http://0.0.0.0.:8080/v1",
            "http://127.0.0.2.:8080/v1",
            "http://localhost..:1234/v1",
        ):
            with self.subTest(not_local=bad_local):
                self.assertFalse(settings.is_local_llm_endpoint(bad_local))
                self.assertFalse(settings.is_usable_llm_endpoint(bad_local))
        self.assertTrue(settings.is_local_llm_endpoint("http://localhost.:1234/v1"))
        self.assertTrue(settings.is_local_llm_endpoint(""))

    def test_a_saved_address_that_setup_refuses_keeps_failover_and_the_cost_warning(self):
        # A run still dials these saved addresses, so the strict Setup rule must not hide them.
        local = {"base_url": "http://localhost:1234/v1", "api_key": "x", "model_name": "first"}
        for suffix in ("/v1?route=west", "/v1\n", "/v1\u00a0", ":/v1"):
            for prefix in ("https://", "https://user:pass@"):
                url = prefix + "abc-8000.thundercompute.net" + suffix
                with self.subTest(url=url):
                    remote = {"base_url": url, "api_key": "x", "model_name": "second"}
                    config = {"llm_mode": "local", "llm_failover": True, "llm": local,
                              "llm_local": local, "llm_remote": remote}
                    self.assertEqual(url.strip(), settings.normalize_llm_endpoint(url))
                    self.assertTrue(settings.is_billed_http_profile(remote))
                    self.assertEqual(remote, settings.get_failover_llm_config(config))
                    self.assertTrue(settings.is_active_llm_remote(dict(config, llm_mode="remote")))
                    with self.assertRaises(core.LLMConfigError):
                        core._validate_local_llm_base_url(url)

    def test_valid_local_thunder_and_hosted_urls_remain_accepted(self):
        for label, url in self.VALID_LOCAL_AND_THUNDER_URLS:
            with self.subTest(case=label, url=url):
                self.assertEqual(url.strip(" "), settings.normalize_llm_endpoint(url))
                self.assertEqual(url.strip(" "), settings.normalize_llm_endpoint(url, strict=True))
                self.assertTrue(settings.is_usable_llm_endpoint(url))
                core._validate_local_llm_base_url(url)
        # Empty base_url remains permitted by _validate_local_llm_base_url (legacy unset profile).
        core._validate_local_llm_base_url("")
        self.assertIsNone(settings.normalize_llm_endpoint(""))

    def test_http_routes_reject_malformed_local_and_thunder_urls_before_dialing(self):
        app = FastAPI()
        app.include_router(system.router)
        bad_urls = (
            "http://evil@sub.thundercompute.net:8000",
            "http://127.0.0.1:8080/v1?x=1",
            "http://127.0.0.1:8080/v1#frag",
            "http://127.0.0.1:8080/v1?a=b\t",
            "https://sub.thundercompute.net:8000/v1\r\nX: 1",
        )
        with tempfile.TemporaryDirectory() as tmp, \
                patch("llm_provider.make_llm_client") as make_client, \
                patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(Path(tmp, "config.json"))), \
                patch.object(system, "claim_gpu_task", return_value="owner"), \
                patch.object(system, "release_gpu_task_claim"), \
                TestClient(app) as client:
            for url in bad_urls:
                with self.subTest(url=url):
                    models_resp = client.post("/api/llm/models", json={"base_url": url, "api_key": "fixture"})
                    self.assertEqual(400, models_resp.status_code, models_resp.text)

                    test_resp = client.post("/api/llm/test", json={"base_url": url, "api_key": "fixture", "model_name": "m"})
                    self.assertEqual(200, test_resp.status_code, test_resp.text)
                    self.assertFalse(test_resp.json()["ok"])
                    self.assertEqual("validate", test_resp.json()["step"])

                    payload = {
                        "llm_mode": "local",
                        "llm": {"base_url": url, "api_key": "local", "model_name": "m"},
                        "llm_local": {"base_url": url, "api_key": "local", "model_name": "m"},
                        "tts": {"mode": "local"},
                    }
                    save_resp = client.post("/api/config", json=payload)
                    self.assertEqual(400, save_resp.status_code, save_resp.text)
            make_client.assert_not_called()

        # Verify valid Thunder endpoint still reaches make_llm_client on /api/llm/models.
        fake_client = SimpleNamespace(
            models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="m1")]))
        )
        with patch("llm_provider.make_llm_client", return_value=fake_client), TestClient(app) as client:
            ok = client.post(
                "/api/llm/models",
                json={"base_url": "https://abc-8000.thundercompute.net:1234", "api_key": "fixture"},
            )
            self.assertEqual(200, ok.status_code, ok.text)
            self.assertEqual({"models": ["m1"]}, ok.json())


if __name__ == "__main__":
    unittest.main()
