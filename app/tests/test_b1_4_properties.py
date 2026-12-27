"""Hypothesis property tests for Wave B1-4 (app/routers/script.py safety & skip).

Isolated from bare-Python unit test modules so bare Python CI runs without hypothesis.
Includes the relocated PromptBracePropertyTests from test_prompt_brace_validation.py.
"""
import copy
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import core
import delivery_review
from experimental_prompts import PromptTemplateBraceError, validate_prompt_template_braces
from routers import script as script_router
import ruijerd_skip_source_check
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


_ARBITRARY_JSON_VALUE = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-10**6, 10**6)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=24),
    lambda children: st.lists(children, max_size=4)
    | st.dictionaries(st.text(max_size=10), children, max_size=4),
    max_leaves=10,
)

_LATIN_WORDS = st.lists(
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=8).filter(lambda w: len(set(w)) >= 2),
    min_size=2,
    max_size=5,
)

_CJK_WORDS = st.lists(
    st.text(alphabet="她推开木门走了进去大家笑了安静雨停", min_size=2, max_size=6).filter(lambda w: len(set(w)) >= 2),
    min_size=1,
    max_size=4,
)

_DEVANAGARI_BASE = "वहदरजखलकरअदगमरन"
_DEVANAGARI_WORDS = st.lists(
    st.text(alphabet=_DEVANAGARI_BASE, min_size=2, max_size=6).filter(lambda w: len(set(w)) >= 2),
    min_size=1,
    max_size=4,
)

_ASCII_PUNCT = st.sampled_from(tuple(".,!?;:()"))
_DUPLOYAN_AFFIXES = st.sampled_from([chr(cp) for cp in range(0x1BC70, 0x1BC90)])
_BICAMERAL_LO = st.sampled_from(("\u01c0", "\u01c1", "\u01c2", "\u01c3", "\u0294", "\ua78f", "\ua7f7", "\ua7fe"))
_HEADSTROKES = st.sampled_from(("\ua8fb", "\U000111dc", "\U000119e3"))


class PromptBracePropertyTests(unittest.TestCase):
    def test_property_tests_use_the_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item, name)

    @given(
        text=st.text(alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")), max_size=60),
        allowed=st.sampled_from((("chunk",), ("batch",), ("context", "chunk"), ("roster", "batch"))),
    )
    @example(text='Return JSON like {"speaker": "Alice"}\n{context}\n{chunk}', allowed=("context", "chunk"))
    @example(text='Return JSON like {{"speaker": "Alice"}}\n{context}\n{chunk}', allowed=("context", "chunk"))
    @example(text="Format {chunk!s} {chunk:s} {chunk[0]}", allowed=("chunk",))
    def test_accepted_template_never_crashes_str_format(self, text, allowed):
        try:
            validate_prompt_template_braces(text, allowed)
        except PromptTemplateBraceError:
            return
        rendered = text.format(**{name: "SAMPLE" for name in allowed})
        self.assertIsInstance(rendered, str)

    @given(
        json_key=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12),
        json_val=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12),
        allowed=st.sampled_from((("chunk",), ("batch",), ("context", "chunk"))),
    )
    @example(json_key="speaker", json_val="Alice", allowed=("context", "chunk"))
    @example(json_key="text", json_val="Hello", allowed=("chunk",))
    def test_unescaped_json_example_is_always_refused(self, json_key, json_val, allowed):
        placeholders = "\n".join(f"{{{name}}}" for name in allowed)
        bad = f'Return JSON like {{"{json_key}": "{json_val}"}}\n{placeholders}'
        with self.assertRaises(PromptTemplateBraceError):
            validate_prompt_template_braces(bad, allowed)
        good = f'Return JSON like {{{{"{json_key}": "{json_val}"}}}}\n{placeholders}'
        self.assertEqual(good, validate_prompt_template_braces(good, allowed))

    @given(
        width=st.integers(min_value=1001, max_value=10**12),
        trailer=st.sampled_from(("", " {", " }", " {bad")),
    )
    @example(width=999999999999, trailer=" {")
    @example(width=1001, trailer=" }")
    def test_excessive_format_width_detected_even_before_trailing_syntax_error(self, width, trailer):
        text = f"Pad {{chunk:{width}}}{trailer}\n{{chunk}}"
        self.assertTrue(script_router._has_excessive_format_width(text), text)

    @given(width=st.integers(min_value=0, max_value=1000))
    @example(width=1000)
    def test_bounded_format_width_is_not_flagged_excessive(self, width):
        text = f"Pad {{chunk:>{width}}}\n{{chunk}}"
        self.assertFalse(script_router._has_excessive_format_width(text), text)
        self.assertTrue(script_router._has_excessive_format_width("{chunk}\n{chunk:0}{chunk:>1001}"))
        self.assertFalse(script_router._has_excessive_format_width("{chunk:>0001000}"))

    @given(
        align=st.sampled_from(("", "<", ">", "^")),
        inner=st.sampled_from(("{chunk}", "{width}", "{0}")),
    )
    @example(align="", inner="{chunk}")
    @example(align=">", inner="{chunk}")
    def test_nested_braces_in_format_spec_are_flagged_excessive(self, align, inner):
        text = f"Pad {{chunk:{align}{inner}}}\n{{chunk}}"
        self.assertTrue(script_router._has_excessive_format_width(text), text)

    @given(
        zeros=st.integers(min_value=101, max_value=200),
        index_num=st.integers(min_value=1001, max_value=10**20),
    )
    @example(zeros=101, index_num=10**19)
    def test_long_zero_runs_and_large_field_indices_are_flagged_excessive(self, zeros, index_num):
        zpad = "0" * zeros + "1"
        self.assertTrue(script_router._has_excessive_format_width(f"Pad {{chunk:{zpad}}}\n{{chunk}}"))
        self.assertTrue(script_router._has_excessive_format_width(f"Head {{chunk[{index_num}]}}\n{{chunk}}"))


class ScriptCorruptPayloadPropertyTests(unittest.TestCase):
    """#4081 & #4080: arbitrary bytes/JSON in annotated_script.json never produce HTTP 500."""

    @given(payload=st.one_of(st.binary(max_size=128), _ARBITRARY_JSON_VALUE.map(lambda v: json.dumps(v).encode("utf-8"))))
    @example(payload=b"{bad")
    @example(payload=b"\xff\xfe\x80\x81")
    @example(payload=b"5")
    @example(payload=b"[123]")
    @example(payload=b'[{"text": 123}]')
    @example(payload=b'[{"speaker": "A", "text": "hi", "pause_after": 1e309}]')
    @example(payload=b'[{"speaker": "A", "text": "\\ud800"}]')
    @example(payload=b"\xff\xfe" + '[{"text": "hi"}]'.encode("utf-16-le"))
    def test_annotated_script_routes_never_return_500_for_arbitrary_payloads(self, payload):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(script_router.router)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            script_path.write_bytes(payload)
            (root / "state.json").write_text("{}", encoding="utf-8")
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 TestClient(app, raise_server_exceptions=False) as client:
                r1 = client.get("/api/annotated_script")
                r2 = client.get("/api/annotated_script/diff")
            self.assertLess(r1.status_code, 500, f"GET /api/annotated_script 500 for {payload!r}: {r1.text}")
            self.assertLess(r2.status_code, 500, f"GET /api/annotated_script/diff 500 for {payload!r}: {r2.text}")
            self.assertNotIn(tmp, r1.text)
            self.assertNotIn(tmp, r2.text)

    @given(value=_ARBITRARY_JSON_VALUE.filter(lambda v: not isinstance(v, list)))
    @example(value=5)
    @example(value={"a": 1})
    @example(value=None)
    def test_contextual_review_never_500s_on_non_list_script_json(self, value):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(script_router.router)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            script_path.write_text(json.dumps(value), encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            (root / "state.json").write_text("{}", encoding="utf-8")
            state = copy.deepcopy(core.process_state)
            for item in state.values():
                item["running"] = False

            def fake_schedule(background_tasks, request, cmd, claim_id):
                core.release_gpu_task_claim("review", claim_id, pending_only=True)

            with ExitStack() as stack:
                stack.enter_context(patch.object(core, "process_state", state))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state))
                stack.enter_context(patch.object(core, "DATA_DIR", tmp))
                stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
                stack.enter_context(patch.object(core, "_gpu_leases", {}))
                stack.enter_context(patch.object(core, "_task_claims", {}))
                stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(config_path)))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_schedule_review_start", side_effect=fake_schedule))
                client = stack.enter_context(TestClient(app, raise_server_exceptions=False))
                resp = client.post("/api/review_script_contextual", json={"window_size": 4, "dedupe_speakers": False})
            self.assertEqual(200, resp.status_code, resp.text)
            body = resp.json()
            self.assertEqual(0, body["total_entries"])
            self.assertEqual(0, body["estimated_calls"])


class UnmarkedSkipUnicodePropertyTests(unittest.TestCase):
    """#3398 & #3397: unmarked skip Unicode invariants across generated inputs."""

    @given(
        words=_CJK_WORDS,
        sep=st.sampled_from(("\u3001", "\uff0c")),
        end=st.sampled_from(("\u3002", "\uff01", "\uff1f")),
    )
    @example(words=["她推开木门", "走了进去"], sep="\uff0c", end="\u3002")
    @example(words=["她推开木门", "走了进去"], sep="\u3001", end="\u3002")
    def test_plain_cjk_narration_with_cjk_punctuation_is_allowed(self, words, sep, end):
        text = sep.join(words) + end
        self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(words=_DEVANAGARI_WORDS, end=st.sampled_from(("\u0964", "\u0965")))
    @example(words=["वह", "दरवाजा", "खोलकर", "अंदर", "गई"], end="\u0964")
    @example(words=["वह", "दरवाजा", "खोलकर", "अंदर", "गई"], end="\u0965")
    def test_plain_devanagari_narration_with_danda_is_allowed(self, words, end):
        text = " ".join(words) + end
        self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(
        words=_LATIN_WORDS,
        num=st.integers(min_value=1, max_value=99),
        ordinal=st.sampled_from(("\u00aa", "\u00ba")),
        unit=st.sampled_from(("m", "g", "L", "s")),
    )
    @example(words=["casa", "estaba", "cerca"], num=1, ordinal="\u00aa", unit="m")
    @example(words=["andar", "estava", "vazio"], num=2, ordinal="\u00ba", unit="g")
    def test_latin_ordinals_and_micro_sign_units_are_allowed(self, words, num, ordinal, unit):
        ord_text = f"{words[0]} {num}{ordinal} {words[1]}."
        micro_text = f"{words[0]} {num} \u00b5{unit} {words[1]}."
        self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(ord_text), ord_text)
        self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(micro_text), micro_text)

    @given(words=_LATIN_WORDS, mark=_BICAMERAL_LO)
    @example(words=["Nia", "called", "Bring", "rope"], mark="\u01c0")
    @example(words=["Nia", "called", "Bring", "rope"], mark="\u01c1")
    def test_bicameral_lo_look_alikes_are_always_refused(self, words, mark):
        text = f"{words[0]} {mark}{words[1]}.{mark}"
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(words=_LATIN_WORDS, open_affix=_DUPLOYAN_AFFIXES, close_affix=_DUPLOYAN_AFFIXES)
    @example(words=["Nia", "called", "Bring"], open_affix="\U0001bc70", close_affix="\U0001bc71")
    @example(words=["Nia", "called", "Bring"], open_affix="\U0001bc80", close_affix="\U0001bc82")
    def test_duployan_affix_pairs_are_always_refused(self, words, open_affix, close_affix):
        text_duployan = f"\U0001bc00\U0001bc01 {open_affix}\U0001bc02\U0001bc03{close_affix}"
        text_latin = f"{words[0]} {open_affix}{close_affix} {words[1]} {open_affix}{close_affix}"
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text_duployan))
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text_latin))

    @given(words=_CJK_WORDS, punct=_ASCII_PUNCT)
    @example(words=["他说", "走开了"], punct=",")
    @example(words=["他说", "走开了"], punct=".")
    def test_cjk_one_beside_ascii_punctuation_is_always_refused(self, words, punct):
        text = f"{words[0]}{punct}\u4e00{words[-1]}{punct}\u4e00"
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(words=_CJK_WORDS, count=st.integers(min_value=1, max_value=4))
    @example(words=["他说", "走开了"], count=2)
    def test_spaced_cjk_one_runs_are_always_refused(self, words, count):
        dashes = "\u4e00" * count
        text = f"{words[0]} {dashes} {words[-1]}。"
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(
        words=_LATIN_WORDS,
        cjk_mark=st.sampled_from(("\u3001", "\u3002", "\uff0c", "\uff01", "\uff1a")),
        dev_mark=st.sampled_from(("\u0964", "\u0965")),
    )
    @example(words=["called", "Bring", "rope"], cjk_mark="\u3001", dev_mark="\u0964")
    def test_spaced_cjk_and_devanagari_marks_wrapping_latin_are_refused(self, words, cjk_mark, dev_mark):
        cjk_text = f"她走了进去。 {words[0]} {cjk_mark} {words[1]} {cjk_mark} {words[-1]}."
        dev_text = f"मीरा ने देखा। {words[0]} {dev_mark} {words[1]} {dev_mark} {words[-1]}."
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(cjk_text), cjk_text)
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(dev_text), dev_text)

    @given(
        word=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=5, max_size=10).filter(lambda w: len(set(w)) >= 2),
        ordinal=st.sampled_from(("\u00aa", "\u00ba")),
    )
    @example(word="called", ordinal="\u00aa")
    def test_non_abbrev_ordinals_and_prose_micro_wrapping_are_refused(self, word, ordinal):
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(f"Nia {word}{ordinal} Bring it{ordinal}"))
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(f"Nia called \u00b5{word.title()} it\u00b5"))
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(f"Nia called \u00b5a\u0301{word} \u00b5a\u0301{word}."))

    @given(
        words=_LATIN_WORDS,
        ascii_punct=st.sampled_from((",", "!", ".", "(")),
    )
    @example(words=["Bring", "rope"], ascii_punct=",")
    @example(words=["Bring", "rope"], ascii_punct="!")
    def test_fullwidth_paren_with_ascii_punct_wrapping_latin_is_refused(self, words, ascii_punct):
        text = f"她走了进去\uff08{ascii_punct}{' '.join(words)}{ascii_punct}\uff08她笑了。"
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(
        words=_CJK_WORDS,
        stack=st.sampled_from(("\uff01\uff1f", "\uff1f\uff01", "\uff01\uff01", "\u3002")),
        indent=st.sampled_from(("", "\u3000", "\u3000\u3000")),
    )
    @example(words=["门开了", "她走了进去"], stack="\uff01\uff1f", indent="\u3000")
    def test_indented_and_stacked_cjk_narration_is_allowed(self, words, stack, indent):
        text = f"{indent}{words[0]}{stack}\n{indent}{words[-1]}\u3002"
        self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(
        non_ascii_digit=st.sampled_from(("\u0967", "\uff11", "\u0661")),
        ordinal=st.sampled_from(("\u00aa", "\u00ba")),
        digit_unit=st.sampled_from(("A", "Pa", "bar", "min")),
    )
    @example(non_ascii_digit="\u0967", ordinal="\u00aa", digit_unit="A")
    @example(non_ascii_digit="\uff11", ordinal="\u00aa", digit_unit="A")
    def test_non_ascii_digits_before_ordinals_and_micro_digit_units_are_refused(self, non_ascii_digit, ordinal, digit_unit):
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(f"Alice {non_ascii_digit}{ordinal} waited."))
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(f"Alice {non_ascii_digit} \u00b5{digit_unit} waited."))

    @given(
        words=_LATIN_WORDS,
        nl=st.sampled_from(("\n", "\r")),
        pair=st.sampled_from((("\uff08", "\uff08"), ("\uff08", "\uff09"), ("\uff09", "\uff09"))),
    )
    @example(words=["Bring", "rope"], nl="\n", pair=("\uff08", "\uff08"))
    @example(words=["Bring", "rope"], nl="\n", pair=("\uff08", "\uff09"))
    @example(words=["Bring", "rope"], nl="\n", pair=("\uff09", "\uff09"))
    def test_newline_wrapped_fullwidth_parens_around_latin_are_refused(self, words, nl, pair):
        open_p, close_p = pair
        text = f"她走了进去{open_p}{nl}{' '.join(words)}.{nl}{close_p}她笑了。"
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(text), text)

    @given(headstroke=_HEADSTROKES)
    @example(headstroke="\ua8fb")
    @example(headstroke="\U000111dc")
    @example(headstroke="\U000119e3")
    def test_headstrokes_in_own_script_are_always_refused(self, headstroke):
        samples = {
            "\ua8fb": f"मीरा{headstroke}ने देखा।",
            "\U000111dc": f"\U00011183\U00011184 {headstroke}\U00011185\U00011186{headstroke}",
            "\U000119e3": f"\U000119a0\U000119a1 {headstroke}\U000119a2\U000119a3{headstroke}",
        }
        self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(samples[headstroke]))


class DeliveryReviewPropertyTests(unittest.TestCase):
    """#4040: zero-count delivery review skips chunk grouping across arbitrary scripts."""

    @given(
        entries=st.lists(
            st.fixed_dictionaries({
                "speaker": st.sampled_from(("NARRATOR", "ALICE", "BOB")),
                "text": st.text(alphabet="abcdefghijklmnopqrstuvwxyz .", min_size=5, max_size=40).filter(lambda s: s.strip()),
                "instruct": st.sampled_from(("Calm.", "Neutral.", "Steady.")),
            }),
            min_size=1,
            max_size=6,
        )
    )
    @example(entries=[{"speaker": "NARRATOR", "text": "The wind blew gently.", "instruct": "Calm."}])
    def test_delivery_review_with_zero_unchecked_never_calls_retry_chunk_grouping(self, entries):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "annotated_script.json").write_text(json.dumps(entries), encoding="utf-8")
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch.object(
                     delivery_review, "get_delivery_retry_chunks",
                     side_effect=AssertionError("must not call get_delivery_retry_chunks when count == 0"),
                 ):
                body = script_router.ensure_delivery_review_response()
            self.assertEqual(0, body["count"])
            self.assertIs(False, body["retry_available"])
            self.assertIsNone(body["retry_refusal"])
            self.assertEqual([], body["rows"])


if __name__ == "__main__":
    unittest.main()
