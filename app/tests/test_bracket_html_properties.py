"""Hypothesis property tests for bracket_html oversized charref safety (#4164)."""
from html.parser import HTMLParser
import sys
import unittest

from tests import hypothesis_profile
from hypothesis import example, given, strategies as st

from bracket_html import _parse_tag, get_html_lines, get_html_tag, is_damaged_html_tag


class _ReferenceTagParser(HTMLParser):
    """Unmodified stdlib HTMLParser reference for normal-sized attributes."""

    tag = None
    duplicate = False

    def handle_starttag(self, tag, attrs):
        self.tag = (tag, attrs)

    handle_startendtag = handle_starttag


_SAFE_ATTR_CHARS = st.characters(
    blacklist_categories=("Cs",),
    blacklist_characters='<>\"\'\n\r',
)
_NORMAL_ENTITY = st.one_of(
    st.just("&amp;"),
    st.just("&lt;"),
    st.just("&gt;"),
    st.just("&quot;"),
    st.just("&copy;"),
    st.just("&copy=1"),
    st.just("&notanentity;"),
    st.just("&#;"),
    st.just("&#x;"),
    st.integers(min_value=0, max_value=0x110050).map(lambda n: f"&#{n};"),
    st.integers(min_value=0, max_value=0x110050).map(lambda n: f"&#x{n:x};"),
    st.integers(min_value=0, max_value=0x110050).map(lambda n: f"&#X{n:X};"),
    st.integers(min_value=0, max_value=200).map(lambda n: f"&#00000000{n};"),
    st.integers(min_value=0, max_value=200).map(lambda n: f"&#x00000000{n:x};"),
)
_NORMAL_ATTR_VALUE = st.lists(
    st.one_of(st.text(_SAFE_ATTR_CHARS, max_size=8), _NORMAL_ENTITY),
    min_size=0,
    max_size=5,
).map("".join)


class BracketHtmlPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        quote=st.sampled_from(('"', "'")),
        value=_NORMAL_ATTR_VALUE,
    )
    @example(quote='"', value="&#65; &amp; &#x41; &copy=1 &#1114111; &#1114112;")
    @example(quote="'", value="&#0000000065;&#00000000x41;&#x0000000010ffff;")
    def test_normal_attribute_unescaping_matches_stdlib_htmlparser(self, quote, value):
        tag = f"<a href={quote}{value}{quote}>"
        ref = _ReferenceTagParser()
        ref.feed(tag)
        ref.close()
        self.assertIsNotNone(ref.tag)
        expected = (ref.tag[0], dict(ref.tag[1]))
        self.assertEqual(expected, get_html_tag(tag))

    @given(
        is_hex=st.booleans(),
        upper_x=st.booleans(),
        leading_zeros=st.integers(min_value=0, max_value=4500),
        tail_digits=st.text(alphabet="123456789abcdefABCDEF", min_size=0, max_size=12),
        extra_repeat=st.integers(min_value=0, max_value=4500),
        semicolon=st.booleans(),
        quote=st.sampled_from(('"', "'", "")),
    )
    @example(
        is_hex=False,
        upper_x=False,
        leading_zeros=0,
        tail_digits="9",
        extra_repeat=5000,
        semicolon=True,
        quote='"',
    )
    @example(
        is_hex=True,
        upper_x=False,
        leading_zeros=0,
        tail_digits="f",
        extra_repeat=5000,
        semicolon=True,
        quote='"',
    )
    @example(
        is_hex=False,
        upper_x=False,
        leading_zeros=4500,
        tail_digits="65",
        extra_repeat=0,
        semicolon=True,
        quote='"',
    )
    def test_oversized_numeric_charrefs_never_raise_and_match_clamped_value(
        self, is_hex, upper_x, leading_zeros, tail_digits, extra_repeat, semicolon, quote
    ):
        prefix = ("&#X" if upper_x else "&#x") if is_hex else "&#"
        if not is_hex:
            tail_digits = "".join(ch for ch in tail_digits if ch.isdigit())
        repeat_char = "f" if is_hex else "9"
        body = "0" * leading_zeros + tail_digits + (repeat_char * extra_repeat)
        if not body:
            body = "0"
        suffix = ";" if semicolon else ""
        tag = f"<a href={quote}{prefix}{body}{suffix}{quote}>"

        parsed = get_html_tag(tag)
        self.assertIsNotNone(parsed)
        self.assertEqual("a", parsed[0])
        self.assertIn("href", parsed[1])
        self.assertIsInstance(parsed[1]["href"], str)
        self.assertFalse(is_damaged_html_tag(tag))
        self.assertEqual([{0: "story"}], get_html_lines([tag]))
        self.assertEqual(parsed, _parse_tag(tag).tag)

        # Compute expected clamped reference tag and check exact value equality.
        stripped = body.lstrip("0")
        if not stripped:
            clamped = f"{prefix}0{suffix}"
        elif (is_hex and len(stripped) > 6) or (not is_hex and len(stripped) > 7):
            clamped = ("&#x110000" if is_hex else "&#1114112") + suffix
        else:
            clamped = f"{prefix}{stripped}{suffix}"
        ref = _ReferenceTagParser()
        ref.feed(f"<a href={quote}{clamped}{quote}>")
        ref.close()
        self.assertEqual(dict(ref.tag[1]), parsed[1])
