"""Keep chapter text, source offsets and prosody stable across tokenizers."""
from contextlib import ExitStack, nullcontext
import difflib
from importlib.util import find_spec
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from alexandria_alignment import auto_anchor, find_anchor_position, load_epub, to_words
import epub_html5
import nanahoshi_alignment_text_match as match
import norn_readaloud_alignment as alignment
from ruijerd_epub_text_import import _HTMLTextExtractor, extract_epub_text, get_epub_resource_text_with_anchors
from tests import hypothesis_profile
from tests.test_epub_readaloud import _make_single_chapter_epub

assert hypothesis_profile.ACTIVE_SETTINGS is not None


def _reference_anchor(chunk, source, hint):
    """The original two passes, with difflib scoring every eligible window."""
    n = len(chunk)
    if not n or len(source) < n:
        return 0, n, 0.0
    stride = max(1, n // 4)
    last = len(source) - n
    required = max(1, int(hint * 0.6 * n))
    best, start = -1.0, 0
    positions = range(0, last + 1, stride)
    for minimum in (required, 0):
        for i in positions:
            span = source[i:i + n]
            if sum(word in chunk for word in span) >= minimum:
                ratio = difflib.SequenceMatcher(None, span, chunk, autojunk=False).ratio()
                if ratio > best:
                    best, start = ratio, i
        positions = range(max(0, start - stride), min(last, start + stride) + 1)
    return start, start + n, best


class AnchorTests(unittest.TestCase):
    def test_ordinary_prose_and_boundary_scores(self):
        cases = [
            ("", "one", (0, 0, 0.0)),
            ("one two", "one", (0, 2, 0.0)),
            ("one", "first one one", (1, 2, 1.0)),
            ("a b", "z x", (0, 2, 0.0)),
            ("at dawn the red fox slipped into the valley",
             "intro last at dawn a red fox slipped into the valley", (2, 11, 8 / 9)),
            ("They left early but the boat came late",
             "We left very early but the boat came late the end", (1, 9, 7 / 8)),
            ("Mr. Lewis said I can’t hear you at all",
             "and then mister Lewis said I can't hear you at all", (2, 11, 1.0)),
            ("I lost my book in another town", "my book at the far shore with gulls", (0, 7, 2 / 7)),
        ]
        for chunk, source, expected in cases:
            with self.subTest(chunk=chunk):
                self.assertEqual(expected, find_anchor_position(to_words(chunk), to_words(source), 0.99))

    @given(st.text("abc", max_size=48), st.text("abcd", max_size=100),
           st.sampled_from([0.0, 0.4, 0.6, 1.0, 2.0]))
    @example("tide", "diet", 0.4)
    @example("diet", "tide", 0.4)
    @example("a" * 32, "a" * 160, 0.4)
    @example("abcabcacba" * 4, "caba" * 13 + "abcaacacba" * 4, 0.6)
    @example("abcdefgh", "zabcdefghzabcdefgh", 0.4)
    @example("abcdefgh", "zabcdefghabcdefgh", 2.0)
    # A tied score can win on position, even with a lower overlap bound.
    @example("ccaabbdcdc", "eafabafbaaafcdaae", 1.0)
    @example("abbaacccabdadccacdd", "bdbbbfeadafaedfbbefcdefdbfdadaacba", 1.0)
    @example("bcaddcadcdbbcbbdab", "caabbaefaecfacaccaaeeafadfabacfaffffcfdfcbdcafb", 1.0)
    def test_both_passes_keep_greedy_scores_and_ties(self, chunk, source, hint):
        args = list(chunk), list(source), hint
        self.assertEqual(_reference_anchor(*args), find_anchor_position(*args))

    def test_repeated_windows_never_enumerate_equal_word_pairs(self):
        class Source(list):
            reads = 0

            def __getitem__(self, key):
                value = super().__getitem__(key)
                self.reads += len(value) if isinstance(key, slice) else 1
                return value

        with patch.object(match, "get_indel", return_value=None), \
                patch.object(difflib.SequenceMatcher, "find_longest_match", side_effect=AssertionError):
            for n in (100, 200, 400, 800):
                chunk = ["the"] * n
                source = Source(chunk * 5)
                self.assertEqual((0, n, 1.0), find_anchor_position(chunk, source))
                partial = chunk[:-1] + ["end"]
                self.assertEqual((0, n, (n - 1) / n), find_anchor_position(partial, source))
                self.assertLessEqual(source.reads, 4 * len(source))
                shifted = ["intro"] * (n + 3) + partial
                self.assertEqual((n + 3, len(shifted), 1.0), find_anchor_position(partial, shifted))
                self.assertEqual((0, n + 3, 1.0), auto_anchor([{"text": " ".join(partial)}], shifted))

    def test_periodic_windows_share_scores_across_both_passes(self):
        # Two alternating windows have the same word counts. Only the first
        # starts with the winning two-word block, followed by 199 singletons.
        chunk = ["a"] * 200 + ["b"] * 200
        self.assertEqual((0, 400, 201 / 400), find_anchor_position(chunk, ["a", "b"] * 400))

    def test_overlapping_windows_reuse_only_contained_blocks(self):
        chunk = list("abcdabcbaxabcaabd")
        source = list("eabcdabaccbxabcaabdaacbcbabccda")
        score = match._get_anchor_scorer(chunk, source)
        for i in (4, 0, 5, 8, 3, 9, 6, 1, 11, 10, 7, 2):
            span = source[i:i + len(chunk)]
            expected = difflib.SequenceMatcher(None, span, chunk, autojunk=False).ratio()
            self.assertEqual(expected, score(i, 0), i)

        # Both windows keep "def" after "abc". The second trims a trailing
        # mismatch, so its narrower right side needs no second search.
        score = match._get_anchor_scorer(list("abcQdefR"), list("_abcXdefZ"))
        with patch.object(difflib.SequenceMatcher, "find_longest_match", autospec=True,
                          side_effect=difflib.SequenceMatcher.find_longest_match) as find:
            self.assertEqual(0.75, score(1, 0))
            self.assertEqual(0.75, score(0, 0))
        self.assertEqual(1, sum(call.args[3:] == (3, 8) for call in find.call_args_list))

    def test_candidates_count_repeated_words_but_bound_their_contribution(self):
        chunk = list("abcc")
        source = list("aaaacbccabxx")
        for stride in (1, 2):
            starts = range(0, 9, stride)
            for required in (0, 2, 4):
                expected = []
                for i in starts:
                    span = source[i:i + 4]
                    if sum(w in chunk for w in span) >= required:
                        expected.append((difflib.SequenceMatcher(None, span, chunk).quick_ratio(), i))
                expected.sort(key=lambda row: -row[0])
                self.assertEqual(expected, list(match._get_anchor_windows(chunk, source, starts, required)))

    def test_work_limit_still_recovers_an_off_stride_exact_anchor(self):
        chunk = ["a"] * 256 + ["b"] * 256
        decoy = ["a", "b"] * 256
        source = decoy + ["intro"] + chunk
        with patch.object(match, "_ANCHOR_WORD_BUDGET", 0):
            with self.assertRaises(match._AnchorWorkLimit):
                match._get_anchor_scorer(chunk, source)(0, -1)
            self.assertEqual((513, 1025, 1.0), find_anchor_position(chunk, source))
            self.assertEqual((0, 512, 0.0), find_anchor_position(chunk, decoy))

    def test_cached_windows_still_spend_the_shared_scan_budget(self):
        with patch.object(match, "_ANCHOR_WORD_BUDGET", 0):
            score = match._get_anchor_scorer(list("abcd"), list("abcd"))
        # The first block reads two four-word ranges. Each window, including
        # a cache hit, costs four more words out of the 32 source passes.
        for _ in range(30):
            self.assertEqual(1, score(0, 0))
        with self.assertRaises(match._AnchorWorkLimit):
            score(0, 0)

    def test_index_keeps_the_first_occurrence_inside_nested_blocks(self):
        chunk = list("abcbcabcabacabcbbcabac")
        source = list("caabbccabacbabcaacb")
        matcher = difflib.SequenceMatcher(None, source, chunk, autojunk=False)
        for left, right in ((0, len(chunk)), (2, 13), (4, 19)):
            find = match._get_anchor_index(chunk[left:right])
            for lo in range(len(source)):
                for hi in range(lo, len(source) + 1):
                    self.assertEqual(matcher.find_longest_match(lo, hi, left, right),
                                     find(source, lo, hi, left))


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
