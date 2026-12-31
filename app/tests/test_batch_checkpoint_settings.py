"""Batch settings and saved Step 1 progress must agree on which requests change."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tests import hypothesis_profile  # noqa: F401
from hypothesis import example, given, strategies as st

import three_pass_generate as worker
from generate_script import LLMGenParams


_URL = "http://example.invalid:1234/Model"


def _get_identity(profile, prompts=None):
    config = {"llm": {"model_name": "fixture", "base_url": _URL, **profile}, "prompts": prompts or {}}
    before = copy.deepcopy(config)
    digest = worker.get_batch_config_digest(config)
    params = worker.get_three_pass_run_params(config, {})
    fingerprint = worker.three_pass_fingerprint(
        "First.", "fixture", 3000, params, endpoint=config["llm"]["base_url"])
    return digest, fingerprint, config == before


class BatchCheckpointSettingsTests(unittest.TestCase):
    @given(st.text(alphabet=" \t\r\n", max_size=8), st.text(alphabet=" \t\r\n", max_size=8),
           st.sampled_from(["http", "HTTP", "HttP"]), st.sampled_from(["EXAMPLE.INVALID", "Example.Invalid"]))
    @example(" ", " ", "HTTP", "EXAMPLE.INVALID")
    def test_cosmetic_endpoint_changes_keep_the_batch_and_the_checkpoint(self, left, right, scheme, host):
        url = f"{left}{scheme}://{host}:1234/Model{right}"
        self.assertEqual(_get_identity({}), _get_identity({"base_url": url}))
        primary = {"base_url": _URL, "model_name": "primary"}
        config = {"llm": primary, "llm_failover": True, "llm_remote": dict(primary, model_name="secondary")}
        digest = worker.get_batch_config_digest(config)
        config["llm_remote"]["base_url"] = url
        self.assertEqual(digest, worker.get_batch_config_digest(config))
        config["llm_remote"]["base_url"] = url.replace("Model", "model")
        self.assertNotEqual(digest, worker.get_batch_config_digest(config))

    def test_empty_bodies_keep_the_resolved_request(self):
        for profile in ({}, {"reasoning_effort": "low"}):
            for body in ({}, "", " \t ", None):
                with self.subTest(profile=profile, body=body):
                    expected = _get_identity(profile)
                    self.assertTrue(expected[2])
                    self.assertEqual(expected, _get_identity({**profile, "provider_extra_body": body}))
                    if not profile:
                        params = LLMGenParams(provider_extra_body=body)
                        self.assertEqual(worker.three_pass_fingerprint("First.", "fixture", 3000, LLMGenParams()),
                                         worker.three_pass_fingerprint("First.", "fixture", 3000, params))

    def test_real_request_changes_do_not_reopen_a_saved_checkpoint(self):
        digest, fingerprint, _ = _get_identity({})
        with tempfile.TemporaryDirectory() as root:
            output = str(Path(root) / "book.json")
            worker._save_three_pass_checkpoint(output, fingerprint, "segment", [], 0, [], [])
            self.assertIsNotNone(worker._load_three_pass_checkpoint(output, fingerprint))
            for profile in ({"base_url": "https://example.invalid:1234/Model"},
                            {"base_url": "http://another.invalid:1234/Model"},
                            {"base_url": "http://example.invalid:1235/Model"},
                            {"base_url": _URL.lower()}, {"base_url": _URL + "?route=A"},
                            {"provider_extra_body": {"seed": 0}}, {"reasoning_effort": "low"}):
                with self.subTest(profile=profile):
                    changed, other, _ = _get_identity(profile)
                    self.assertNotEqual(digest, changed)
                    self.assertNotEqual(fingerprint, other)
                    self.assertIsNone(worker._load_three_pass_checkpoint(output, other))
            self.assertNotIn("example.invalid", json.dumps(fingerprint))

    def test_fingerprint_serializes_once_and_skips_ineligible_legacy_checks(self):
        from unittest.mock import patch

        params = LLMGenParams(provider_extra_body=None)
        with patch.object(json, "dumps", wraps=json.dumps) as encode:
            current = worker.three_pass_fingerprint(
                "First.", "fixture", 3000, params, endpoint=" HTTP://EXAMPLE.INVALID:1234/Model ")
            self.assertEqual(1, encode.call_count)
            self.assertEqual(dict(current), current)
            other = dict(current, settings_sha256="0" * 64)
            self.assertNotEqual(dict(other, source_sha256="1" * 64), current)
            self.assertNotEqual(dict(other, unexpected=True), current)
            self.assertNotEqual(dict(other, settings_sha256=[]), current)
            other_run = copy.deepcopy(current)
            other_run["settings_sha256"] = "0" * 64
            self.assertNotEqual(current, other_run)
            current["settings_sha256"] = "2" * 64
            self.assertNotEqual(current, other)
            self.assertEqual(1, encode.call_count)

    def test_legacy_hashes_are_computed_only_on_first_eligible_comparison(self):
        from unittest.mock import patch
        import sylphiette_three_pass_checkpoint as checkpoint

        def resolve(url, body=None):
            return worker.three_pass_fingerprint(
                "First.", "fixture", 3000, LLMGenParams(provider_extra_body=body), endpoint=url)

        # Reproduce the previous writer's settings without relying on today's cache.
        raw = " HTTP://EXAMPLE.INVALID:1234/Model "
        with patch.object(checkpoint, "get_endpoint_identity", lambda url: url), \
                patch.object(checkpoint, "get_provider_body_identity", lambda body: body):
            saved = [dict(resolve(url, body)) for url, body in ((_URL, {}), (_URL, ""), (raw, None), (raw, {}))]
            changed = dict(resolve(raw, {"seed": 0}))
        for first in saved:
            current = resolve(_URL)
            self.assertNotEqual(first["settings_sha256"], current["settings_sha256"])
            with patch.object(checkpoint, "_get_settings_digest", wraps=checkpoint._get_settings_digest) as digest:
                self.assertEqual(first, current)
                calls = digest.call_count
                self.assertGreater(calls, 0)
                self.assertIsInstance(current._legacy, frozenset)
                for previous in saved:
                    self.assertEqual(current, previous)
                self.assertNotEqual(changed, current)
                self.assertNotEqual(current, dict(first, settings_sha256="0" * 64))
                self.assertEqual(calls, digest.call_count)

    def test_delayed_legacy_match_uses_the_original_nested_settings(self):
        from unittest.mock import patch
        import sylphiette_three_pass_checkpoint as checkpoint

        windows = [100, 200]
        prompts = {"system": "Original"}
        body = {"options": {"seed": 3}}

        def resolve(url):
            return worker.three_pass_fingerprint(
                "First.", "fixture", 3000, LLMGenParams(provider_extra_body=body),
                endpoint=url, context_windows=windows, attribute_prompt_texts=prompts)

        raw = "  Http://Example.INVALID:1234/Model  "
        with patch.object(checkpoint, "get_endpoint_identity", lambda url: url):
            saved = dict(resolve(raw))
        current = resolve(raw)
        windows.append(300)
        prompts["system"] = "Edited"
        body["options"]["seed"] = 4
        with patch.object(checkpoint, "get_endpoint_identity", lambda url: url):
            changed = dict(resolve(raw))
        self.assertEqual(saved, current)
        self.assertNotEqual(changed, current)

    def test_a_legacy_match_still_binds_the_source_scope_and_request(self):
        from unittest.mock import patch
        from generation_checkpoint_deltas import GenerationCheckpointDeltas
        import sylphiette_three_pass_checkpoint as checkpoint

        def resolve(url=_URL, body=None, scope="line"):
            return worker.three_pass_fingerprint(
                "First.", "fixture", 3000, LLMGenParams(provider_extra_body=body), endpoint=url, keep_scope=scope)

        # Write the pre-fix JSON for a mixed spelling that is still in the user's profile.
        raw = "   Http://ExAmPlE.invalid:1234/Model   "
        with patch.object(checkpoint, "get_endpoint_identity", lambda url: url), \
                patch.object(checkpoint, "get_provider_body_identity", lambda body: body):
            old = dict(resolve(raw, {}))
        current = resolve(raw)
        self.assertNotEqual(old["settings_sha256"], current["settings_sha256"])
        with tempfile.TemporaryDirectory() as root:
            output = str(Path(root) / "book.json")
            path = worker.three_pass_checkpoint_path(output)
            writer = GenerationCheckpointDeltas(path)
            worker._save_three_pass_checkpoint(output, old, "segment", [], 0, [], [], checkpoint_writer=writer)
            before = Path(path).read_bytes()
            self.assertIsNotNone(worker._load_three_pass_checkpoint(output, current))
            for other in (resolve(raw, {"seed": 0}), resolve(raw + "/v2"), resolve(raw, scope="batch")):
                self.assertIsNone(worker._load_three_pass_checkpoint(output, other))
            with self.assertRaisesRegex(RuntimeError, "different pass-2 keep scope"):
                worker._load_three_pass_checkpoint(output, resolve(raw, scope="batch"), keep_scope="batch",
                                                   scope_fingerprints={"line": current})
            self.assertEqual(before, Path(path).read_bytes())
            worker._save_three_pass_checkpoint(output, current, "segment", [], 0, [], [], checkpoint_writer=writer)
            self.assertEqual(dict(current), worker.load_generation_delta_checkpoint(path)["fingerprint"])
            for changes in ({"source_sha256": "0" * 64}, {"model_name": "other"},
                            {"settings_sha256": "0" * 64}, {"settings_sha256": []},
                            {"unexpected": "extra"}, {"model_binding": {"failover_model": "other"}}):
                with self.subTest(changes=changes):
                    self.assertNotEqual(dict(old, **changes), current)

    def test_an_empty_gateway_query_keeps_the_sdk_request_target_distinct(self):
        from almanfi_sdk_client import _DeterministicErrorOpenAI

        targets = []
        for url in (_URL, _URL + "?"):
            with _DeterministicErrorOpenAI(base_url=url, api_key="synthetic-key") as client:
                targets.append(client._prepare_url("/chat/completions").raw_path)
        self.assertEqual([b"/Model/chat/completions", b"/Model/chat/completions?"], targets)
        before, after = (_get_identity({"base_url": url}) for url in (_URL, _URL + "?"))
        self.assertNotEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])

    def test_old_host_case_is_compatible_with_intact_userinfo_and_ipv6_scope(self):
        from unittest.mock import patch
        for old_url, new_url in (("http://Name:Key@GATEWAY.INVALID/v1", "http://Name:Key@gateway.invalid/v1"),
                                 ("http://[FE80::A%25Lan]:1234/v1", "http://[fe80::a%25Lan]:1234/v1")):
            with self.subTest(new_url=new_url):
                with patch("sylphiette_three_pass_checkpoint.get_endpoint_identity", side_effect=lambda url: url):
                    old = dict(_get_identity({"base_url": old_url})[1])
                self.assertEqual(old, _get_identity({"base_url": new_url})[1])

    def test_endpoint_identity_keeps_the_exact_suffix_and_hides_gateway_values(self):
        from sylphiette_three_pass_settings import get_endpoint_identity

        for suffix in ("?", "#", "?#", "?route=North#Key"):
            with self.subTest(suffix=suffix):
                url = " HTTP://Name:Secret@[FE80::A%25Lan]:1234/Model" + suffix + " "
                expected = "http://Name:Secret@[fe80::a%25Lan]:1234/Model" + suffix
                self.assertEqual(expected, get_endpoint_identity(url))
                actual = _get_identity({"base_url": url})
                self.assertEqual(_get_identity({"base_url": expected}), actual)
                plain = _get_identity({"base_url": expected.removesuffix(suffix)})
                self.assertNotEqual(plain[0], actual[0])
                self.assertNotEqual(plain[1], actual[1])
                for token in ("Name", "Secret", "North", "Key", "Lan"):
                    self.assertNotIn(token, json.dumps(actual))
        for malformed in ("HTTP://[BAD/v1?", "http://host:99999/#", "http:///v1", "file:///Tmp"):
            with self.subTest(malformed=malformed):
                self.assertEqual(malformed, get_endpoint_identity(malformed))
                self.assertNotEqual(_get_identity({"base_url": malformed}), _get_identity({}))

    def test_gateway_and_ipv6_scope_keep_their_case(self):
        for url, changed in (("https://HOST.invalid/v1?route=Alpha", "https://host.invalid/v1?route=alpha"),
                             ("http://[fe80::A%25Lan]:1234/v1", "http://[fe80::a%25lan]:1234/v1")):
            with self.subTest(url=url):
                digest, fingerprint, _ = _get_identity({"base_url": url})
                other_digest, other, _ = _get_identity({"base_url": changed})
                self.assertNotEqual(digest, other_digest)
                self.assertNotEqual(fingerprint, other)
        url = "http://User:Secret@HOST.invalid/v1?route=Alpha"
        _, fingerprint, _ = _get_identity({"base_url": url, "provider_extra_body": {"private": True}})
        self.assertEqual({"source_sha256", "settings_sha256", "model_name", "pipeline",
                          "auto_segment_prompt_sha256"}, set(fingerprint))
        for token in ("Secret", "Alpha", "private"):
            self.assertNotIn(token, json.dumps(fingerprint))

    def test_recovery_compares_the_legacy_fingerprint_with_the_recomputed_run(self):
        from contextlib import closing
        from unittest.mock import patch
        from routers import script
        import run_spec_receipt
        import sylphiette_three_pass_checkpoint as checkpoint
        from tests.test_recovery_validation_matrix import _config, _Harness
        from utils import atomic_json_write

        config = _config()
        config["llm"].update(base_url=" HTTP://localhost:1234/v1 ", provider_extra_body={})
        with closing(_Harness({}, config=config)) as run:
            # Reproduce the earlier worker's settings encoding before writing the receipt.
            with patch.object(checkpoint, "get_endpoint_identity", lambda url: url), \
                    patch.object(checkpoint, "get_provider_body_identity", return_value={}):
                _, _, _, saved = run.admit()
            state = json.loads((run.root / "state.json").read_text(encoding="utf-8"))
            config["llm"]["base_url"] = "http://localhost:1234/v1"
            del config["llm"]["provider_extra_body"]

            def resolve():
                atomic_json_write(config, run.root / "config.json")
                return script.resolve_authoritative_run_spec(
                    run.source.read_text(encoding="utf-8"), str(run.source), state["script_generation_options"],
                    state["script_generation_selection"], saved["run_id"], saved_receipt=saved)

            current = resolve()
            self.assertNotEqual(saved["fingerprint"]["settings_sha256"], current["fingerprint"]["settings_sha256"])
            self.assertIsNone(run_spec_receipt.get_attempt_inputs_mismatch(saved, current))
            config["llm"]["provider_extra_body"] = {"seed": 9}
            self.assertEqual("spec", run_spec_receipt.get_attempt_inputs_mismatch(saved, resolve())["field"])

    def test_only_voice_design_edits_leave_script_prompts_unchanged(self):
        for key, value in (("voice_design_system_prompt", "Speak clearly."),
                           ("voice_design_preset", "custom"),
                           ("voice_design_prompt_presets", [{"name": "custom", "system_prompt": "Quiet."}])):
            with self.subTest(key=key):
                self.assertEqual(_get_identity({}), _get_identity({}, {key: value}))
        prompts = {"pass1_preset": "custom", "pass1_prompt_presets": [
            {"name": "custom", "system_prompt": "Segment.", "user_prompt": "Text: {chunk}"}]}
        digest, fingerprint, _ = _get_identity({}, prompts)
        prompts["pass1_prompt_presets"][0]["system_prompt"] = "Segment exactly."
        changed, other, _ = _get_identity({}, prompts)
        self.assertNotEqual(digest, changed)
        self.assertNotEqual(fingerprint, other)
