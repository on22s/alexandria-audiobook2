"""Property rule for the JSON depth check in front of the manual LLM files (#4099).

All inputs are synthetic.
"""
import json
import sys
import unittest

from hypothesis import example, given, strategies as st

import llm_provider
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


if __name__ == '__main__':
    unittest.main()
