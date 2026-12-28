"""Keep chapter text, source offsets and prosody stable across tokenizers."""
from contextlib import ExitStack, nullcontext
import difflib
from importlib.util import find_spec
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from alexandria_alignment import load_epub
import epub_html5
import nanahoshi_alignment_text_match as match
import norn_readaloud_alignment as alignment
from ruijerd_epub_text_import import _HTMLTextExtractor, extract_epub_text, get_epub_resource_text_with_anchors
from tests import hypothesis_profile
from tests.test_epub_readaloud import _make_single_chapter_epub

assert hypothesis_profile.ACTIVE_SETTINGS is not None


class AlignmentTests(unittest.TestCase):
    def test_only_the_refusal_hint_uses_the_longest_subsequence(self):
        a, b = list("tide"), list("diet")
        expected = 0.5 if find_spec("rapidfuzz") else 0.25
        self.assertEqual(expected, alignment.get_word_alignment_score(a, b))
        self.assertEqual(0.25, match._char_sim("tide", "diet"))
        self.assertEqual((1, 2), match.trim_span_to_alignment(
            ["tide", "anchor"], ["diet", "anchor"], 0, 2, {"diet"}))
        self.assertEqual(0, match._char_sim("", ""))
        self.assertEqual(1, alignment.get_word_alignment_score([], []))
        self.assertEqual(0, alignment.get_word_alignment_score(a, []))

    def test_repetitive_chapter_counts_edits_between_the_old_windows(self):
        words = ["one"] * 5000
        edited = words[:500] + ["two"] * 1000 + words[1500:]
        expected = 0.8 if find_spec("rapidfuzz") else 1.0
        self.assertEqual(expected, alignment.get_word_alignment_score(words, edited))
        with patch.object(alignment, "get_indel", side_effect=AssertionError):
            self.assertEqual(0, alignment.get_word_alignment_score(
                ["one"] * 13000, ["two"] * 13000))

    def test_missing_library_keeps_the_bounded_stdlib_path(self):
        match.get_indel.cache_clear()
        self.addCleanup(match.get_indel.cache_clear)
        with patch.dict(sys.modules, {"rapidfuzz": None, "rapidfuzz.distance": None}):
            self.assertIsNone(match.get_indel())
            self.assertEqual(0.25, alignment.get_word_alignment_score(list("tide"), list("diet")))
            self.assertAlmostEqual(2 / 3, alignment.get_word_alignment_score(
                ["one"] * 5000, ["one", "two"] * 5000))
            self.assertEqual((1, 3, 1.0), match.find_best_match(
                ["two", "three"], ["one", "two", "three"], 1))

    @given(st.text("abcde", max_size=20), st.text("abcde", max_size=20))
    @example("tide", "diet")
    @example("abc", "axc")
    @example("aba", "baa")
    def test_scores_and_opcodes_keep_greedy_ties_and_replace_blocks(self, a, b):
        reference = difflib.SequenceMatcher(None, a, b, autojunk=False)
        self.assertEqual(reference.ratio() if a and b else 0, match._char_sim(a, b))
        self.assertEqual(reference.get_opcodes(), match._get_word_opcodes(list(a), list(b)))
        if a and b:
            score = match._get_span_scorer(list(b))
            self.assertEqual(reference.ratio(), score(list(a), 0))
            self.assertEqual(reference.ratio() >= 0.5, score(list(a), 0.5) >= 0.5)

    def test_unambiguous_anchors_retain_emphasis_across_a_replacement(self):
        guard = (patch.object(difflib, "SequenceMatcher", side_effect=AssertionError)
                 if find_spec("rapidfuzz") else nullcontext())
        with guard:
            self.assertEqual("A *coat* ... now", match.merge_annotations_with_source(
                "a *coats* ... now", ["A", "coat", "now"]))
            self.assertEqual((2, 4), match.trim_span_to_alignment(
                list("ab"), list("zzabab"), 1, 6))
        self.assertEqual((3, 5), match.trim_span_to_alignment(
            list("ab"), list("zaxab"), 1, 5))


class ChapterTests(unittest.TestCase):
    def test_both_readers_keep_their_own_whitespace_ruby_and_anchors(self):
        body = ('<p>East<b>ward</b>   <i>ho</i> &amp; away.\u00a0</p>\n  ' * 400
                + '<p hidden="" id="secret">Secret</p>'
                + '<p id="word"><ruby>海<rt>うみ</rt></ruby><br/>Next.</p>')
        document = '<html xmlns="http://www.w3.org/1999/xhtml"><head>{}</head><body>' + body + '</body></html>'
        head = "<title>Secret</title><script>Secret</script><style>Secret</style>"
        book = _make_single_chapter_epub("application/xhtml+xml", document.format(head), nav_fragment="#word")
        html = _make_single_chapter_epub("text/html", document.format(""), nav_fragment="#word")

        def read():
            with tempfile.TemporaryFile() as source:
                source.write(book)
                source.seek(0)
                chapter = load_epub(source)
            return chapter, extract_epub_text("t.epub", archive_bytes=html)

        with patch.object(epub_html5.Html5Reader, "get_xhtml_events", return_value=None), \
                patch.object(_HTMLTextExtractor, "feed_lexbor_xhtml", _HTMLTextExtractor.feed):
            expected = read()
        with ExitStack() as stack:
            if find_spec("selectolax"):
                stack.enter_context(patch("nanahoshi_epub_text_decode._parse_html_soup", side_effect=AssertionError))
                stack.enter_context(patch.object(_HTMLTextExtractor, "feed", side_effect=AssertionError))
            actual = read()
        self.assertEqual(expected, actual)
        for text in actual:
            self.assertNotIn("Secret", text)
            self.assertIn("うみ", text)
            self.assertIn("Eastward", text)

    def test_changed_tree_and_helper_failure_fall_back_before_any_event(self):
        body = "<p>One &#65;.</p>" * 1100 + '<p id="last">Last.</p>'
        page = body.encode()
        with epub_html5.Html5Reader() as reader:
            self.assertIsNone(reader.get_xhtml_events(page))
            with patch.object(epub_html5._Helper, "get_answer", side_effect=AssertionError):
                for tag in ("pre", "script", "style", "textarea", "xmp"):
                    self.assertIsNone(reader.get_xhtml_events(f"<{tag}>{body}</{tag}>".encode()))
        for error in (ImportError, RuntimeError, OSError):
            with patch.object(epub_html5, "_Helper", side_effect=error) as start, \
                    epub_html5.Html5Reader() as reader:
                for _ in range(2):
                    self.assertIsNone(reader.get_xhtml_events(page))
                start.assert_called_once()

    def test_lexbor_output_keeps_long_text_nodes_and_anchor_offsets(self):
        text = "a &amp; b" * 4000
        for attr in ("last", "last\nline"):
            page = f'<html><head/><body><p>{text}</p><p id="{attr}">Last.</p></body></html>'
            args = page.encode(), "c.xhtml", "application/xhtml+xml", {attr}
            expected = get_epub_resource_text_with_anchors(*args)
            self.assertIn(attr, expected[1])
            self.assertEqual(expected, get_epub_resource_text_with_anchors(*args, from_html5=True))
