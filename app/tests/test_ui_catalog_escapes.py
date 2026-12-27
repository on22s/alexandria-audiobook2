"""Unit and Hypothesis property tests for JS string escape decoding in extract_ui_catalog.py.

Pins GitHub issue #4025: ``tools/i18n/extract_ui_catalog.py`` must decode standard
JavaScript string escapes accurately across both ``_read_argument()`` (used by
``harvest_js()`` and ``harvest_help()`` for ``t()`` calls) and
``JsObjectReader._read_string()`` (used by ``read_help_maps()`` for
``app-help.js``).

All generated inputs are synthetic Unicode strings.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.frontend_source import build_frontend_js_dir

ROOT = Path(__file__).resolve().parent.parent.parent
I18N_ENGLISH = ROOT / "app" / "static" / "i18n" / "ui.en.json"
APP_CORE_JS = build_frontend_js_dir() / "app-core.js"


def _load_extractor():
    spec = importlib.util.spec_from_file_location(
        "extract_ui_catalog",
        ROOT / "tools" / "i18n" / "extract_ui_catalog.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXTRACT = _load_extractor()

_SINGLE_ESCAPES = {
    "\n": r"\n",
    "\r": r"\r",
    "\t": r"\t",
    "\b": r"\b",
    "\f": r"\f",
    "\v": r"\v",
    "\\": r"\\",
}


def _read_via_object_reader(literal: str) -> str:
    reader = EXTRACT.JsObjectReader(literal, 0)
    value = reader._read_string()
    assert reader.index == len(literal), (reader.index, len(literal))
    return value


def _read_via_argument(literal: str) -> str:
    value, end = EXTRACT._read_argument(literal, 0)
    assert end == len(literal), (end, len(literal))
    assert value is not None
    return value


def _read_both(literal: str) -> tuple[str, str]:
    return _read_via_argument(literal), _read_via_object_reader(literal)


def _encode_char_as_js(ch: str, quote: str, mode: int, zero_pad: int) -> str:
    code_point = ord(ch)
    if ch == quote:
        return "\\" + quote
    if ch == "\\":
        return r"\\"
    if mode == 0:
        if ch in _SINGLE_ESCAPES:
            return _SINGLE_ESCAPES[ch]
        if code_point in (0x2028, 0x2029):
            return f"\\u{code_point:04x}"
        return ch
    if mode == 1 and code_point <= 0xFF:
        return f"\\x{code_point:02x}"
    if mode == 2 and code_point <= 0xFF:
        return f"\\x{code_point:02X}"
    if mode == 3:
        if code_point <= 0xFFFF:
            return f"\\u{code_point:04x}"
        adjusted = code_point - 0x10000
        high = 0xD800 + (adjusted >> 10)
        low = 0xDC00 + (adjusted & 0x3FF)
        return f"\\u{high:04x}\\u{low:04X}"
    if mode == 4:
        return f"\\u{{{'0' * zero_pad}{code_point:x}}}"
    if code_point <= 0xFFFF:
        return f"\\u{code_point:04X}"
    return f"\\u{{{code_point:X}}}"


def _encode_js_literal(
    text: str,
    quote: str,
    modes: list[int],
    pads: list[int],
    continuation: str | None = None,
) -> str:
    parts = [quote]
    for idx, ch in enumerate(text):
        mode = modes[idx % len(modes)] if modes else 0
        pad = pads[idx % len(pads)] if pads else 0
        if continuation is not None and idx == len(text) // 2:
            parts.append("\\" + continuation)
        parts.append(_encode_char_as_js(ch, quote, mode, pad))
    parts.append(quote)
    return "".join(parts)


class Issue4025RegressionTests(unittest.TestCase):
    """Exact regression checks for #4025 on the live source and catalog."""

    def test_app_core_voice_review_line_decodes_middle_dot(self):
        messages: dict[str, str] = {}
        EXTRACT.harvest_js(APP_CORE_JS, messages)
        expected = "Persona review: {persona} \u00b7 Voice review: {voice}"
        self.assertEqual(expected, messages["voice.card.review-line"])
        self.assertNotIn("u00b7", messages["voice.card.review-line"])

    def test_ui_en_json_stores_middle_dot_not_u00b7(self):
        catalog = json.loads(I18N_ENGLISH.read_text(encoding="utf-8"))
        expected = "Persona review: {persona} \u00b7 Voice review: {voice}"
        self.assertEqual(expected, catalog["voice.card.review-line"])
        self.assertNotIn("u00b7", catalog["voice.card.review-line"])


class JsEscapeUnitTests(unittest.TestCase):
    """Deterministic unit coverage for every JS string escape form and failure."""

    def test_unicode_four_digit_escapes_in_both_readers(self):
        cases = (
            (r"'\u00b7'", "\u00b7"),
            (r"'\u00B7'", "\u00b7"),
            (r'"Persona review: {persona} \u00b7 Voice review: {voice}"',
             "Persona review: {persona} \u00b7 Voice review: {voice}"),
            (r"'\u0000\u0041\u00ff\u2014\u30fb\ud7ff\ue000\uffff'",
             "\x00A\u00ff\u2014\u30fb\ud7ff\ue000\uffff"),
        )
        for literal, expected in cases:
            with self.subTest(literal=literal):
                self.assertEqual((expected, expected), _read_both(literal))

    def test_surrogate_pairs_decode_to_astral_code_points(self):
        cases = (
            (r"'\uD83D\uDE00'", "\U0001f600"),
            (r"'\ud83d\ude00'", "\U0001f600"),
            (r"'\uD800\uDC00'", "\U00010000"),
            (r"'\uDBFF\uDFFF'", "\U0010ffff"),
            (r"'\uD83D\uDE00\uD83D\uDE01'", "\U0001f600\U0001f601"),
            (r"'\u{D83D}\u{DE00}'", "\U0001f600"),
            (r"'\uD83D\u{DE00}'", "\U0001f600"),
            (r"'\u{D83D}\uDE00'", "\U0001f600"),
            ("'\\uD83D\\\n\\uDE00'", "\U0001f600"),
            ("'\\uD83D\\\r\n\\uDE00'", "\U0001f600"),
            ("'\\uD83D\\\r\\uDE00'", "\U0001f600"),
            ("'\\uD83D\\\u2028\\uDE00'", "\U0001f600"),
            ("'\\uD83D\\\u2029\\uDE00'", "\U0001f600"),
        )
        for literal, expected in cases:
            with self.subTest(literal=literal):
                arg_val, obj_val = _read_both(literal)
                self.assertEqual(expected, arg_val)
                self.assertEqual(expected, obj_val)
                rendered = EXTRACT.render({"sample.key": arg_val})
                self.assertEqual(
                    expected,
                    json.loads(rendered.encode("utf-8").decode("utf-8"))["sample.key"],
                )

    def test_es6_unicode_code_point_escapes(self):
        cases = (
            (r"'\u{0}'", "\x00"),
            (r"'\u{41}'", "A"),
            (r"'\u{b7}'", "\u00b7"),
            (r"'\u{00000000B7}'", "\u00b7"),
            (r"'\u{2014}'", "\u2014"),
            (r"'\u{10000}'", "\U00010000"),
            (r"'\u{1F600}'", "\U0001f600"),
            (r"'\u{10FFFF}'", "\U0010ffff"),
            (r"'\u{0010ffff}'", "\U0010ffff"),
        )
        for literal, expected in cases:
            with self.subTest(literal=literal):
                self.assertEqual((expected, expected), _read_both(literal))

    def test_hex_escapes(self):
        cases = (
            (r"'\x00'", "\x00"),
            (r"'\x20'", " "),
            (r"'\x41\x7a'", "Az"),
            (r"'\xb7'", "\u00b7"),
            (r"'\xB7'", "\u00b7"),
            (r"'\xff\xFF'", "\u00ff\u00ff"),
        )
        for literal, expected in cases:
            with self.subTest(literal=literal):
                self.assertEqual((expected, expected), _read_both(literal))

    def test_existing_escapes_and_line_continuations(self):
        cases = (
            (r"''", ""),
            (r'""', ""),
            (r"'\n\r\t\b\f\v\\\'\"\`\/'", "\n\r\t\b\f\v\\'\"`/"),
            (r"'\0'", "\x00"),
            (r"'\0a'", "\x00a"),
            (r"'\a'", "a"),
            ("'a\\\nb'", "ab"),
            ("'a\\\r\nb'", "ab"),
            ("'a\\\rb'", "ab"),
            ("'a\\\u2028b'", "ab"),
            ("'a\\\u2029b'", "ab"),
            ("'a\u2028b'", "a\u2028b"),
            ("'a\u2029b'", "a\u2029b"),
            (r"'it\'s \u00b7 ok'", "it's \u00b7 ok"),
            (r'"say \"hi\" \x21"', 'say "hi" !'),
        )
        for literal, expected in cases:
            with self.subTest(literal=literal):
                self.assertEqual((expected, expected), _read_both(literal))

    def test_lone_surrogates_are_rejected_safely(self):
        bad_literals = (
            r"'\uD800'",
            r"'\uDBFF'",
            r"'\uDC00'",
            r"'\uDFFF'",
            r"'\u{D800}'",
            r"'\u{DBFF}'",
            r"'\u{DC00}'",
            r"'\u{DFFF}'",
            r"'\uD800x'",
            r"'\uD800\n'",
            r"'\uD800\x41'",
            r"'\uD800\0'",
            r"'\uD800\0\uDC00'",
            r"'\uD800\n\uDC00'",
            r"'\uD800\u0020'",
            r"'\uD800\u{1F600}'",
            r"'\uD800\uD800\uDC00'",
            r"'\uD800\uDC00\uDC00'",
            r"'\uDC00\uD800'",
            r"'a\uDC00'",
            "'\\uD800\\\n'",
            "'\ud800'",
            "'\udc00'",
        )
        for literal in bad_literals:
            with self.subTest(literal=literal):
                with self.assertRaises(EXTRACT.HarvestError):
                    EXTRACT._read_argument(literal, 0)
                with self.assertRaises(EXTRACT.HarvestError):
                    EXTRACT.JsObjectReader(literal, 0)._read_string()

    def test_malformed_and_truncated_escapes_raise_harvest_error(self):
        bad_literals = (
            r"'\u'",
            r"'\u1'",
            r"'\u12'",
            r"'\u123'",
            r"'\u123g'",
            r"'\u+001'",
            r"'\u 001'",
            r"'\u00_1'",
            r"'\u12",
            r"'\u{'",
            r"'\u{}'",
            r"'\u{123'",
            r"'\u{123' + 'x}'",
            r"'\u{1g}'",
            r"'\u{ 41}'",
            r"'\u{+41}'",
            r"'\u{-41}'",
            r"'\u{1_0}'",
            r"'\u{0x41}'",
            r"'\u{110000}'",
            r"'\u{ffffff}'",
            r"'\u{123",
            r"'\x'",
            r"'\x4'",
            r"'\x4g'",
            r"'\x+1'",
            r"'\x 1'",
            r"'\x_1'",
            r"'\x4",
            r"'\00'",
            r"'\01'",
            r"'\09'",
            r"'\1'",
            r"'\8'",
            "'unterminated",
            "'trailing\\",
            "'\\0",
            "'a\\\r",
            "'a\nb'",
            '"a\nb"',
            "'a\rb'",
            '"a\rb"',
            "'a\r\nb'",
            "'a\\\n\rb'",
        )
        for literal in bad_literals:
            with self.subTest(literal=literal):
                with self.assertRaises(EXTRACT.HarvestError):
                    EXTRACT._read_argument(literal, 0)
                with self.assertRaises(EXTRACT.HarvestError):
                    EXTRACT.JsObjectReader(literal, 0)._read_string()

        # Truncated and malformed escapes must emit specific errors instead of
        # falling through to Python's raw int() ValueError or quote errors.
        for literal, pattern in (
            (r"'\u123", r"invalid unicode escape"),
            (r"'\u123g'", r"invalid unicode escape"),
            (r"'\x4", r"invalid hex escape"),
            (r"'\x4g'", r"invalid hex escape"),
            (r"'\u{}'", r"invalid unicode code point escape"),
            (r"'\u{1g}'", r"invalid unicode code point escape"),
            (r"'\u{110000}'", r"out of range"),
            ("'\\0", r"unterminated string"),
            ("'a\\\r", r"unterminated string"),
            ("'a\nb'", r"unescaped newline"),
            ("'a\\\n\rb'", r"unescaped newline"),
        ):
            with self.subTest(truncated=literal):
                with self.assertRaisesRegex(EXTRACT.HarvestError, pattern):
                    EXTRACT._read_argument(literal, 0)
                with self.assertRaisesRegex(EXTRACT.HarvestError, pattern):
                    EXTRACT.JsObjectReader(literal, 0)._read_string()

    def test_harvest_js_and_help_maps_decode_escapes_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            js_file = root / "sample.js"
            js_file.write_text(
                "t('k.dot', 'Left \\u00b7 Right');\n"
                "createUiMessageNode('span', 'k.hex', 'Hex \\x41\\xb7');\n"
                "renderUiSafety(target, 'k.astral', 'Star \\uD83D\\uDE00 \\u{1F601}');\n"
                "formatUiSafetyText('k.cont', 'Join\\\nHere');\n",
                encoding="utf-8",
            )
            messages: dict[str, str] = {}
            EXTRACT.harvest_js(js_file, messages)
            self.assertEqual(
                {
                    "k.dot": "Left \u00b7 Right",
                    "k.hex": "Hex A\u00b7",
                    "k.astral": "Star \U0001f600 \U0001f601",
                    "k.cont": "JoinHere",
                },
                messages,
            )

            help_file = root / "app-help.js"
            help_file.write_text(
                "const FIELD_HELP = {'a\\u002db': {what: 'Help \\u00b7 \\u{1F600} \\x21'}};\n"
                "const ACTION_HELP = {act: 'Run \\uD83D\\uDE00'};\n"
                "const ITEM_HELP = {item: 'Line\\\nJoined'};\n"
                "const NAV_HELP = {nav: 'Tab \\x41'};\n"
                "const DYNAMIC_FIELD_HELP = {'.row': 'Row \\u00B7'};\n"
                "const CHANGED_FIELD_HELP = {upd: {txt: 'Changed \\u{b7}'}};\n"
                "t('help.inline', 'Inline \\u00b7');\n",
                encoding="utf-8",
            )
            help_messages: dict[str, str] = {}
            EXTRACT.harvest_help(help_file, help_messages)
            self.assertEqual("Help \u00b7 \U0001f600 !", help_messages["help.field.a-b.what"])
            self.assertEqual("Run \U0001f600", help_messages["help.action.act"])
            self.assertEqual("LineJoined", help_messages["help.item.item"])
            self.assertEqual("Tab A", help_messages["help.nav.nav"])
            self.assertEqual("Row \u00b7", help_messages["help.dynamic.row"])
            self.assertEqual("Changed \u00b7", help_messages["help.changed.upd.txt"])
            self.assertEqual("Inline \u00b7", help_messages["help.inline"])

    def test_harvest_js_reports_filename_and_line_on_malformed_escape(self):
        with self.assertRaisesRegex(EXTRACT.HarvestError, r"^line 2: invalid unicode escape"):
            EXTRACT._read_argument("\n'\\u12'", 0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            call_cases = (
                ("broken_t.js", "const x = 1;\nt('k.bad', 'Broken \\u12');\n", r"broken_t\.js:2:"),
                (
                    "broken_node.js",
                    "const x = 1;\ncreateUiMessageNode('span', 'k.bad', 'Broken \\u12');\n",
                    r"broken_node\.js:2:",
                ),
                (
                    "broken_safety.js",
                    "const x = 1;\nrenderUiSafety(target, 'k.bad', 'Broken \\u12');\n",
                    r"broken_safety\.js:2:",
                ),
                (
                    "broken_set.js",
                    "const x = 1;\nsetUiMessage(target, 'k.bad', 'Broken \\u12');\n",
                    r"broken_set\.js:2:",
                ),
                (
                    "broken_fmt.js",
                    "const x = 1;\nformatUiSafetyText('k.bad', 'Broken \\u12');\n",
                    r"broken_fmt\.js:2:",
                ),
            )
            for filename, code, pattern in call_cases:
                with self.subTest(filename=filename):
                    js_file = root / filename
                    js_file.write_text(code, encoding="utf-8")
                    with self.assertRaisesRegex(EXTRACT.HarvestError, pattern):
                        EXTRACT.harvest_js(js_file, {})

            help_file = root / "app-help.js"
            help_file.write_text(
                "const FIELD_HELP = {a: {what: 'ok'}};\n"
                "const ACTION_HELP = {a: 'ok'};\n"
                "const ITEM_HELP = {a: 'ok'};\n"
                "const NAV_HELP = {a: 'ok'};\n"
                "const DYNAMIC_FIELD_HELP = {a: 'ok'};\n"
                "const CHANGED_FIELD_HELP = {u: {f: 'ok'}};\n"
                "t('help.inline', 'Broken \\u12');\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(EXTRACT.HarvestError, r"app-help\.js:7:"):
                EXTRACT.harvest_help(help_file, {})

    def test_help_reader_reports_filename_and_line_on_malformed_escape(self):
        reader = EXTRACT.JsObjectReader("{\n  key: 'Broken \\u12'\n}", 0)
        with self.assertRaisesRegex(EXTRACT.HarvestError, r"app-help\.js:2:"):
            reader.read_object()

    def test_multiline_continued_string_errors_report_offending_line(self):
        cases = (
            ("lf_bad_u", "t('k', 'a\\\nb\\\n\\u12');\n", r"multi\.js:3: invalid unicode escape"),
            ("crlf_bad_u", "t('k', 'a\\\r\nb\\\r\n\\u12');\n", r"multi\.js:3: invalid unicode escape"),
            ("cr_bad_u", "t('k', 'a\\\rb\\\r\\u12');\n", r"multi\.js:3: invalid unicode escape"),
            ("lf_bad_x", "t('k', 'a\\\nb\\\n\\x4');\n", r"multi\.js:3: invalid hex escape"),
            ("lf_bad_decimal", "t('k', 'a\\\nb\\\n\\1');\n", r"multi\.js:3: unsupported decimal escape"),
            ("lf_unterm", "t('k', 'a\\\nb\\\nc", r"multi\.js:1: unterminated string"),
            ("lf_lone_high", "t('k', '\\uD83D\\\n\\u0041');\n", r"multi\.js:1: unpaired UTF-16 high surrogate"),
            ("lf_lone_high_quote", "t('k', '\\uD83D\\\n');\n", r"multi\.js:1: unpaired UTF-16 high surrogate"),
            ("lf_unesc_nl", "t('k', 'a\\\nb\nc');\n", r"multi\.js:2: unescaped newline"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for name, code, pattern in cases:
                with self.subTest(name=name):
                    js_file = Path(directory) / "multi.js"
                    js_file.write_text(code, encoding="utf-8", newline="")
                    with self.assertRaisesRegex(EXTRACT.HarvestError, pattern):
                        EXTRACT.harvest_js(js_file, {})

        with self.assertRaisesRegex(EXTRACT.HarvestError, r"multi\.js:3: invalid unicode escape"):
            EXTRACT._read_argument("'a\\\rb\\\r\\u12'", 0, source="multi.js")
        with self.assertRaisesRegex(EXTRACT.HarvestError, r"multi\.js:3: invalid unicode escape"):
            EXTRACT._read_argument("'a\\\r\nb\\\r\n\\u12'", 0, source="multi.js")
        reader = EXTRACT.JsObjectReader("{\n  key: 'a\\\nb\\\n\\u12'\n}", 0)
        with self.assertRaisesRegex(EXTRACT.HarvestError, r"app-help\.js:4: invalid unicode escape"):
            reader.read_object()

    def test_matches_node_js_strict_mode_evaluation(self):
        literals = [
            r"'Persona review: {persona} \u00b7 Voice review: {voice}'",
            r"'\u00b7\u00B7\u2014\u30fb\ud7ff\ue000'",
            r"'\uD83D\uDE00\uD800\uDC00\uDBFF\uDFFF'",
            r"'\u{0}\u{b7}\u{0000b7}\u{00000041}\u{1F600}\u{10FFFF}'",
            r"'\u{D83D}\u{DE00}\uD83D\u{DE00}\u{D83D}\uDE00'",
            r"'\x00\x20\x41\x7f\xb7\xff'",
            r"'\n\r\t\b\f\v\\\'\"\`\/\0a'",
            "'a\\\nb\\\r\nc\\\rd\\\u2028e\\\u2029f'",
            "'a\u2028b\u2029c'",
            "'\\uD83D\\\n\\uDE00'",
            "'\\uD83D\\\r\n\\uDE00'",
            "'\\uD83D\\\r\\uDE00'",
            "'\\uD83D\\\u2028\\uDE00'",
            "'\\uD83D\\\u2029\\uDE00'",
        ]
        rejected_literals = [
            "'a\nb'",
            '"a\nb"',
            "'a\rb'",
            "'a\\\n\rb'",
            r"'\00'",
            r"'\09'",
            r"'\1'",
            r"'\9'",
            r"'\u{}'",
            r"'\u{110000}'",
            r"'\u123'",
            r"'\x4'",
        ]
        script = (
            '"use strict";\n'
            "const good = " + json.dumps(literals) + ";\n"
            "const bad = " + json.dumps(rejected_literals) + ";\n"
            "const ok = good.map(s => (new Function('\"use strict\"; return (' + s + ');'))());\n"
            "const err = bad.map(s => {\n"
            "  try { (new Function('\"use strict\"; return (' + s + ');'))(); return false; }\n"
            "  catch (e) { return e instanceof SyntaxError; }\n"
            "});\n"
            "process.stdout.write(JSON.stringify({ ok, err }));\n"
        )
        result = subprocess.run(
            ["node", "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        payload = json.loads(result.stdout)
        for literal, expected in zip(literals, payload["ok"], strict=True):
            with self.subTest(literal=literal):
                self.assertEqual((expected, expected), _read_both(literal))
        for literal, is_syntax_error in zip(rejected_literals, payload["err"], strict=True):
            with self.subTest(rejected=literal):
                self.assertTrue(is_syntax_error, literal)
                with self.assertRaises(EXTRACT.HarvestError):
                    EXTRACT._read_argument(literal, 0)
                with self.assertRaises(EXTRACT.HarvestError):
                    EXTRACT.JsObjectReader(literal, 0)._read_string()


class JsEscapePropertyTests(unittest.TestCase):
    """Hypothesis properties pinning round-trip, surrogate pairing, and rejections."""

    @given(
        text=st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            max_size=24,
        ),
        quote=st.sampled_from(("'", '"')),
        modes=st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=8),
        pads=st.lists(st.integers(min_value=0, max_value=4), min_size=1, max_size=4),
        continuation=st.sampled_from((None, "\n", "\r\n", "\r", "\u2028", "\u2029")),
    )
    @example(
        text="Persona review: {persona} \u00b7 Voice review: {voice}",
        quote="'",
        modes=[3],
        pads=[0],
        continuation=None,
    )
    @example(
        text="\U00010000\U0001f600\U0010ffff",
        quote='"',
        modes=[3, 4],
        pads=[2],
        continuation="\r\n",
    )
    @example(
        text="\x00\n\r\t\b\f\v`'\"\\\u00b7",
        quote="'",
        modes=[0, 1, 2, 3, 4],
        pads=[1],
        continuation="\n",
    )
    def test_valid_js_string_round_trips_identically_in_both_readers(
        self, text, quote, modes, pads, continuation
    ):
        literal = _encode_js_literal(text, quote, modes, pads, continuation)
        arg_val, obj_val = _read_both(literal)
        self.assertEqual(text, arg_val)
        self.assertEqual(text, obj_val)
        rendered = EXTRACT.render({"prop.key": arg_val})
        encoded = rendered.encode("utf-8")
        self.assertEqual(text, json.loads(encoded.decode("utf-8"))["prop.key"])

    @given(code_point=st.integers(min_value=0x10000, max_value=0x10FFFF))
    @example(code_point=0x10000)
    @example(code_point=0x1F600)
    @example(code_point=0x10FFFF)
    def test_all_astral_representations_decode_to_the_same_scalar(self, code_point):
        adjusted = code_point - 0x10000
        high = 0xD800 + (adjusted >> 10)
        low = 0xDC00 + (adjusted & 0x3FF)
        expected = chr(code_point)
        forms = (
            f"'\\u{high:04x}\\u{low:04x}'",
            f"'\\u{high:04X}\\u{low:04X}'",
            f"'\\u{{{high:x}}}\\u{{{low:x}}}'",
            f"'\\u{high:04x}\\u{{{low:x}}}'",
            f"'\\u{{{high:x}}}\\u{low:04x}'",
            f"'\\u{{{code_point:x}}}'",
            f"'\\u{{00{code_point:X}}}'",
        )
        for literal in forms:
            self.assertEqual((expected, expected), _read_both(literal))

    @given(
        high=st.integers(min_value=0xD800, max_value=0xDBFF),
        trailing=st.one_of(
            st.none(),
            st.integers(min_value=0x0000, max_value=0xD7FF),
            st.integers(min_value=0xD800, max_value=0xDBFF),
            st.integers(min_value=0xE000, max_value=0xFFFF),
        ),
    )
    @example(high=0xD800, trailing=None)
    @example(high=0xDBFF, trailing=0x0020)
    @example(high=0xD83D, trailing=0xD83D)
    def test_lone_high_surrogate_always_raises_harvest_error(self, high, trailing):
        suffix = "" if trailing is None else f"\\u{trailing:04x}"
        literal = f"'\\u{high:04x}{suffix}'"
        with self.assertRaises(EXTRACT.HarvestError):
            EXTRACT._read_argument(literal, 0)
        with self.assertRaises(EXTRACT.HarvestError):
            EXTRACT.JsObjectReader(literal, 0)._read_string()

    @given(
        low=st.integers(min_value=0xDC00, max_value=0xDFFF),
        leading=st.one_of(
            st.none(),
            st.integers(min_value=0x0000, max_value=0xD7FF),
            st.integers(min_value=0xE000, max_value=0xFFFF),
        ),
    )
    @example(low=0xDC00, leading=None)
    @example(low=0xDFFF, leading=0x0041)
    def test_lone_low_surrogate_always_raises_harvest_error(self, low, leading):
        prefix = "" if leading is None else f"\\u{leading:04x}"
        literal = f"'{prefix}\\u{low:04x}'"
        with self.assertRaises(EXTRACT.HarvestError):
            EXTRACT._read_argument(literal, 0)
        with self.assertRaises(EXTRACT.HarvestError):
            EXTRACT.JsObjectReader(literal, 0)._read_string()

    @given(code_point=st.integers(min_value=0x110000, max_value=0xFFFFFF))
    @example(code_point=0x110000)
    @example(code_point=0xFFFFFF)
    def test_out_of_range_code_point_escape_always_raises(self, code_point):
        literal = f"'\\u{{{code_point:x}}}'"
        with self.assertRaises(EXTRACT.HarvestError):
            EXTRACT._read_argument(literal, 0)
        with self.assertRaises(EXTRACT.HarvestError):
            EXTRACT.JsObjectReader(literal, 0)._read_string()


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        expected = {
            "JsEscapePropertyTests.test_valid_js_string_round_trips_identically_in_both_readers",
            "JsEscapePropertyTests.test_all_astral_representations_decode_to_the_same_scalar",
            "JsEscapePropertyTests.test_lone_high_surrogate_always_raises_harvest_error",
            "JsEscapePropertyTests.test_lone_low_surrogate_always_raises_harvest_error",
            "JsEscapePropertyTests.test_out_of_range_code_point_escape_always_raises",
        }
        self.assertEqual(expected, set(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
