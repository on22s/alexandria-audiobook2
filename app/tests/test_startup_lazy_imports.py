"""Startup stays light, and the Unicode helpers answer the same without `regex` (#4396)."""

import json
import os
import re
import subprocess
import sys
import types
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import almanfi_script_refusals
import llm_runtime_facade
import persona_validation
import zenith_duplicate_checks
import zenith_text_normalization as zenith
from tests import hypothesis_profile  # noqa: F401  (registers the profile)

APP = Path(__file__).resolve().parents[1]
ZWNJ, ZWJ, ZWSP = "\u200c", "\u200d", "\u200b"
CHARACTERS = [chr(code) for code in range(0x110000)]
FORMATS = [char for char in CHARACTERS if unicodedata.category(char) == "Cf" and char != ZWNJ]
MARKS = [char for char in CHARACTERS if unicodedata.category(char)[0] == "M"]
# The two tables that the old start-up loops built, as the independent answer.
FUSED = str.maketrans(dict.fromkeys(FORMATS))
SPACED = FUSED | {ord(ZWSP): " "}
WORD = re.compile(rf"[^\W_](?:[^\W_]|[{ZWNJ}{''.join(MARKS)}])*")


def run_probe(code):
    """Run `code` in a new interpreter and return the JSON on its last line."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)
    done = subprocess.run([sys.executable, "-c", code], cwd=APP, env=env, capture_output=True,
                          encoding="utf-8", timeout=120)
    if done.returncode:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout.strip().splitlines()[-1])


def use_fresh_state(test, *, installed):
    """Start one test with no compiled finder and no marks seen, with or without `regex`."""
    modules = {} if installed else {"regex": None}
    for patcher in (patch.dict(sys.modules, modules),
                    patch.object(zenith, "_MARKED_WORD_PATTERN", (frozenset(), None))):
        patcher.start()
        test.addCleanup(patcher.stop)
    zenith._get_category_finder.cache_clear()
    test.addCleanup(zenith._get_category_finder.cache_clear)


class DeferredImportTests(unittest.TestCase):
    def test_importing_the_app_and_the_provider_leaves_the_sdk_unloaded(self):
        for module in ("llm_provider", "app"):
            with self.subTest(module=module):
                loaded = run_probe(f"import json, sys, {module}\n"
                                   "print(json.dumps([name in sys.modules for name in"
                                   " ('openai', 'almanfi_sdk_client', 'regex')]))")
                self.assertEqual([False, False, False], loaded)

    def test_the_facade_loads_the_real_sdk_names_on_first_read(self):
        self.assertEqual([True] * 7, run_probe("""
import json, llm_provider
from concurrent.futures import ThreadPoolExecutor
names = ('APIConnectionError', 'OpenAI', '_DeterministicErrorOpenAI', '_SDKOpenAI')
checks = [set(names) <= set(dir(llm_provider)), not set(names) & set(vars(llm_provider))]
with ThreadPoolExecutor(8) as pool:
    first = list(pool.map(lambda _: llm_provider.OpenAI, range(8)))
import almanfi_sdk_client, openai
from llm_provider import *
checks += [set(first) == {almanfi_sdk_client._DeterministicErrorOpenAI},
           OpenAI is llm_provider._DeterministicErrorOpenAI is vars(llm_provider)['OpenAI'],
           llm_provider._SDKOpenAI is openai.OpenAI,
           APIConnectionError is openai.APIConnectionError,
           isinstance(llm_provider.make_llm_client({}, 5)._client, OpenAI)]
print(json.dumps(checks))
"""))

    def test_a_patch_before_the_first_read_is_used_and_then_undone(self):
        self.assertEqual([True, True, True], run_probe("""
import json, llm_provider
from unittest.mock import patch
with patch('llm_provider.OpenAI') as fake:
    llm_provider.make_llm_client({'base_url': 'http://127.0.0.1:1/v1', 'api_key': 'fixture'}, 5)
    checks = [fake.call_count == 1, fake.call_args.kwargs['base_url'] == 'http://127.0.0.1:1/v1']
import almanfi_sdk_client
checks.append(llm_provider.OpenAI is almanfi_sdk_client._DeterministicErrorOpenAI)
print(json.dumps(checks))
"""))

    def test_a_value_set_during_the_deferred_import_wins(self):
        facade = types.ModuleType("facade_4396")
        sdk = types.SimpleNamespace(Client="sdk")

        def load(name):
            self.assertEqual("sdk_4396", name)
            facade.Client = "patched"
            return sdk

        with patch.dict(sys.modules, {"facade_4396": facade}):
            returned = llm_runtime_facade.forward_llm_runtime_state(
                "facade_4396", {}, {"Client": ("sdk_4396", "Client")})
        self.assertIs(facade, returned)
        with patch.object(llm_runtime_facade, "import_module", side_effect=load):
            self.assertEqual("patched", facade.Client)
        with self.assertRaisesRegex(AttributeError, "facade_4396.*missing"):
            _ = facade.missing
        # lmstudio_settings forwards state and defers nothing.
        with patch.dict(sys.modules, {"facade_4396": facade}):
            llm_runtime_facade.forward_llm_runtime_state("facade_4396", {})
        with self.assertRaisesRegex(AttributeError, "facade_4396.*missing"):
            _ = facade.missing

    def test_start_without_the_sdk_or_regex_keeps_manual_mode(self):
        self.assertEqual([True] * 8, run_probe("""
import json, sys, tempfile
sys.modules['openai'] = sys.modules['regex'] = None
import llm_provider, pass_quality, persona_validation, speaker_identity
import zenith_text_normalization as zenith
with tempfile.TemporaryDirectory() as folder:
    client = llm_provider.ManualClient(folder)
    checks = [client is not None]
with llm_provider.apply_script_split_policy():
    checks += [llm_provider.is_transport_failure(ConnectionError()),
               not llm_provider.is_transport_failure(ValueError())]
try:
    llm_provider.OpenAI
except ImportError:
    checks.append(True)
checks += [zenith.get_comparison_word_view('Zo\\u0308e\\u00ad\\u200bB') == 'z\\u00f6e b',
           pass_quality.normalize_text(' A, b ') == 'a b',
           persona_validation.is_hard_to_hear('Agent \\u0416'),
           speaker_identity.get_normalized_speaker_label('\\ufeff') == '']
print(json.dumps(checks))
"""))

    def test_pass_quality_no_longer_reaches_for_the_review_facade(self):
        # roxy_auto_quote_roles (and its Wave 2C split lara_written_quote_roles) still imports it. Issue 4396 tracks that last import.
        importers = run_probe("""
import builtins, json
real, importers = builtins.__import__, set()
def record(name, globals=None, locals=None, fromlist=(), level=0):
    if name == 'review_script':
        importers.add((globals or {}).get('__name__'))
    return real(name, globals, locals, fromlist, level)
builtins.__import__ = record
import pass_quality, cliff_review_source_order
assert pass_quality.normalize_text is cliff_review_source_order.normalize_text
print(json.dumps(sorted(importers)))
""")
        self.assertLessEqual(set(importers), {"roxy_auto_quote_roles", "lara_written_quote_roles"})

    def test_a_connection_error_is_a_transport_failure_only_for_a_loaded_sdk(self):
        import httpx2
        from openai import APIConnectionError
        lost = APIConnectionError(request=httpx2.Request("POST", "http://127.0.0.1:1/v1"))
        with almanfi_script_refusals.apply_script_split_policy():
            for error, expected in ((lost, True), (httpx2.ConnectError("lost"), True),
                                    (TimeoutError(), True), (ValueError(), False)):
                with self.subTest(error=type(error).__name__):
                    self.assertIs(expected, almanfi_script_refusals.is_transport_failure(error))
            # Another thread can be part of the way through the first SDK import.
            for sdk in (None, types.ModuleType("openai")):
                with patch.dict(sys.modules, {"openai": sdk}):
                    self.assertFalse(almanfi_script_refusals.is_transport_failure(ValueError()))


class _UnicodeParity:
    installed: bool

    def setUp(self):
        use_fresh_state(self, installed=self.installed)

    def test_the_finder_matches_the_install(self):
        self.assertIs(self.installed, zenith._get_category_finder("M") is not None)

    def test_every_format_character_is_deleted_or_spaced(self):
        text = "".join(f"a{char}b" for char in CHARACTERS)
        self.assertEqual(text.translate(FUSED), zenith.remove_format_characters(text))
        self.assertEqual(text.translate(SPACED),
                         zenith.remove_format_characters(text, word_boundaries="space"))
        self.assertEqual(text.translate(dict.fromkeys([ord(ZWNJ), *FUSED], " ")),
                         zenith._cf_as_space(text))

    def test_every_mark_joins_the_word_before_it(self):
        for text in ("\n".join(f"a{char}b" for char in CHARACTERS),
                     "\n".join(f"{char}a" for char in CHARACTERS)):
            self.assertEqual(WORD.findall(text),
                             zenith.ensure_combining_mark_word_pattern(text).findall(text))

    @given(st.lists(st.text(st.one_of(
        st.characters(), st.sampled_from(["a", "é", " ", "_", ZWNJ, ZWJ, ZWSP, *MARKS[:40]]))),
        max_size=6))
    @example(["แล้วเขา", "Go\u200bhome", "ab", "क्\u200dष"])
    def test_any_order_of_texts_reads_as_the_full_tables_did(self, texts):
        for text in texts:
            self.assertEqual(WORD.findall(text),
                             zenith.ensure_combining_mark_word_pattern(text).findall(text))
            self.assertEqual(text.translate(FUSED), zenith.remove_format_characters(text))
            self.assertEqual(text.translate(SPACED),
                             zenith.remove_format_characters(text, word_boundaries="space"))

    def test_a_plain_text_is_returned_as_it_is(self):
        for text in ("", "plain", "Zoë “quoted”"):
            self.assertEqual(text, zenith.remove_format_characters(text))
            self.assertEqual(text, zenith._cf_as_space(text))

    def test_the_word_pattern_is_rebuilt_only_for_a_new_mark(self):
        first = zenith.ensure_combining_mark_word_pattern("แล้ว")
        # `re` caches patterns, so only a call shows a needless rebuild.
        with patch.object(zenith.re, "compile") as rebuild:
            for text in ("แล้ว", "plain"):
                self.assertIs(first, zenith.ensure_combining_mark_word_pattern(text))
        rebuild.assert_not_called()
        second = zenith.ensure_combining_mark_word_pattern("Zoe\u0308")
        self.assertIsNot(first, second)
        self.assertEqual(["แล้ว"], second.findall("แล้ว"))

    def test_a_source_phrase_shows_the_whole_marked_word(self):
        self.assertEqual("แล้ว", zenith_duplicate_checks._source_phrase_surface(
            "ก่อน แล้ว เขา", "แล", {}))


class RegexInstalledTests(_UnicodeParity, unittest.TestCase):
    installed = True


class RegexMissingTests(_UnicodeParity, unittest.TestCase):
    installed = False


class HardToHearTests(unittest.TestCase):
    def test_every_character_beside_a_latin_letter(self):
        for char in CHARACTERS:
            hard = char.isdigit() or (
                char.isalpha() and unicodedata.category(char) != "Lm"
                and "LATIN" not in unicodedata.name(char, ""))
            if persona_validation.is_hard_to_hear("a" + char) is not hard:
                self.fail(f"U+{ord(char):04X} should be {hard}")

    def test_without_a_latin_letter_only_a_digit_is_hard(self):
        digits = [char for char in CHARACTERS if char.isdigit()]
        self.assertTrue(all(map(persona_validation.is_hard_to_hear, digits)))
        rest = "".join(char for char in CHARACTERS
                       if not char.isdigit() and not ("a" <= char.lower() <= "z"))
        self.assertFalse(persona_validation.is_hard_to_hear(rest))
        self.assertFalse(persona_validation.is_hard_to_hear(None))


if __name__ == "__main__":
    unittest.main()
