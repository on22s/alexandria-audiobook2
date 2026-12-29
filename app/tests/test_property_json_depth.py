"""Property rule for the JSON depth check in front of the manual LLM files (#4099).

All inputs are synthetic.
"""
import json
import sys
import unittest

from hypothesis import example, given, strategies as st

import llm_provider
import paul_cast_parsing
from tests import hypothesis_profile

_TEXT = st.text(alphabet='\\"[]{}\n,:a\u4e2d', max_size=8)
_JSON = st.recursive(
    _TEXT | st.none() | st.integers(),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_TEXT, inner, max_size=3), max_leaves=12)


def _get_depth(value):
    if not isinstance(value, (list, dict)):
        return 0
    inner = value.values() if isinstance(value, dict) else value
    return 1 + max(map(_get_depth, inner), default=0)


class JsonDepthRuleTests(unittest.TestCase):
    def test_uses_the_shared_profile(self):
        for item in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item)

    @given(value=_JSON, ensure_ascii=st.booleans())
    @example(value=['\\', '['], ensure_ascii=False)
    @example(value=['\\"[', ['\\\\"{']], ensure_ascii=True)
    def test_scanned_depth_is_the_depth_of_the_parsed_document(self, value, ensure_ascii):
        """If this breaks, a good prompt or reply is refused, or a too deep one gets through (#4099)."""
        text, depth = json.dumps(value, ensure_ascii=ensure_ascii), _get_depth(value)
        self.assertFalse(llm_provider._is_json_nesting_deeper_than(text, depth))
        if depth:
            self.assertTrue(llm_provider._is_json_nesting_deeper_than(text, depth - 1))

    @given(items=st.lists(_JSON, max_size=4), position=st.integers(min_value=0),
           edit=st.sampled_from(("", ",", "}", "]", ":", '"', "\\", "\t", " ")))
    @example(items=[{"key": [True, False, None, -2.5e-12, '\\"\t']}], position=0, edit=",")
    @example(items=[0], position=1, edit=" ")
    def test_cast_array_syntax_matches_json_loads(self, items, position, edit):
        # The caller has already seen the opening bracket. Keep it while editing
        # one character anywhere else, including the final closing bracket.
        array = json.dumps(items, ensure_ascii=False)
        index = 1 + position % (len(array) - 1)
        edited = array[:index] + edit + array[index + 1:]
        for text in (array, edited, " \t" + edited + "\r\n"):
            try:
                expected = isinstance(json.loads(text), list)
            except json.JSONDecodeError:
                expected = False
            self.assertEqual(expected, paul_cast_parsing._is_json_array_text(text), repr(text))

    def test_cast_array_grammar_edges(self):
        for text in ('[1,]', '[{"a":1,}]', '[]]', '[0] ]', '[0 ', '[{"a":1]]',
                     '[{1:2}]', '["a\tb"]', '[NaN]', '[Infinity]', '[-Infinity]'):
            with self.subTest(text=text):
                self.assertFalse(paul_cast_parsing._is_json_array_text(text))
        for text in ('[ ] ', ' \t[{}, [], {"a": [1, 2]}]\n', r'["a\tb", "\u0009"]'):
            with self.subTest(text=text):
                self.assertTrue(paul_cast_parsing._is_json_array_text(text))


if __name__ == '__main__':
    unittest.main()
