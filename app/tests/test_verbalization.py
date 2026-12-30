import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - installs the bounded CI profile
from verbalization import (ELONGATION_HINT, SCENE_BREAK_MARKER, SET_APART_HINT,
                           SUNG_HINT,
                           classify, extract_delivery_cues,
                           is_kana, is_pictographic_kana, split_bracketed_spans,
                           strip_emoji_dividers)


class ClassifyTest(unittest.TestCase):

    def test_character_helpers_reject_multi_character_values(self):
        self.assertFalse(is_kana("かな"))
        with self.assertRaises(ValueError):
            classify("ab")
        with self.assertRaises(TypeError):
            split_bracketed_spans(None)

    def test_scene_breaks(self):
        # Ordered by measured library frequency: U+2500 alone outweighs every
        # other symbol combined (62,921 occurrences across 4,195 novels).
        for char in "─◇◆■□○━█△":
            self.assertEqual(classify(char), "scene_break", char)

    def test_verbalized_symbols(self):
        for char in "∞←→↑°©×":
            self.assertEqual(classify(char), "verbalize", char)

    def test_elongation(self):
        for char in "~～":
            self.assertEqual(classify(char), "elongation", char)

    def test_music_is_not_verbalized(self):
        # A music note usually brackets sung dialogue; turning it into the word
        # "music note" is worse than leaving it.
        for char in "♪♫":
            self.assertEqual(classify(char), "music", char)

    def test_unmapped_symbol_is_flagged_not_dropped(self):
        self.assertEqual(classify("⌘"), "review")
        self.assertEqual(classify("🍖"), "review")

    def test_ordinary_text_is_speakable(self):
        for char in "aZ9 .,!?'\"-":
            self.assertEqual(classify(char), "speakable", repr(char))


class PictographicKanaTest(unittest.TestCase):

    def test_lone_kana_is_pictographic(self):
        # "her mouth へ" - a shape, not language.
        self.assertTrue(is_pictographic_kana("へ", " ."))

    def test_kana_among_kana_is_language(self):
        self.assertFalse(is_pictographic_kana("へ", "んな"))

    def test_latin_is_never_pictographic(self):
        self.assertFalse(is_pictographic_kana("a", " ."))


class DeliveryCueTest(unittest.TestCase):

    def test_bracketing_music_notes_become_a_sung_hint(self):
        text, hints = extract_delivery_cues("♪ La la la ♪")
        self.assertEqual(text, "La la la")
        self.assertIn(SUNG_HINT, hints)

    def test_repeated_bracketing_notes_are_all_removed_and_inner_notes_retained(self):
        for source, expected in (("♪♪ La la ♪♪", "La la"),
                                 ("♫♪ La ♪ la ♪♫", "La ♪ la"),
                                 (" ♪♫ Sing~ ♫♪ ", "Sing"),
                                 ("♪♪", "")):
            with self.subTest(source=source):
                text, hints = extract_delivery_cues(source)
                self.assertEqual(expected, text)
                self.assertEqual(1, hints.count(SUNG_HINT))
        for source in ("♪♪ leading", "trailing ♪♪", "a ♪♪ sound"):
            with self.subTest(source=source):
                self.assertEqual((source, []), extract_delivery_cues(source))

    def test_elongation_moves_into_a_hint(self):
        text, hints = extract_delivery_cues("Yaaay~")
        self.assertEqual(text, "Yaaay")
        self.assertIn(ELONGATION_HINT, hints)

    def test_paired_strikethrough_drops_span_without_elongation_hint(self):
        for source, expected, expected_hints in (
            ("I ~~hate~~ love that.", "I love that.", []),
            ("~~deleted~~ kept.", "kept.", []),
            ("kept ~~deleted~~.", "kept.", []),
            ("kept ~~deleted~~", "kept", []),
            ("「~~嘘~~ 本当だよ」", "「本当だよ」", []),
            ("「~~嘘~~本当だよ」", "「本当だよ」", []),
            ("♪ ~~nope~~ Sing ♪", "Sing", [SUNG_HINT]),
            ("♪ ~~nope~~ ♪", "", [SUNG_HINT]),
            ("♪ ~~nope~~ Sing~ ♪", "Sing", [SUNG_HINT, ELONGATION_HINT]),
            ("a ~~b~~ c~~", "a c", [ELONGATION_HINT]),
            ("I  keep  this ~~gone~~.", "I  keep  this.", []),
            ("そ〜う", "そ〜う", []),
            ("あ~~", "あ", [ELONGATION_HINT]),
            ("いや~~!", "いや!", [ELONGATION_HINT]),
            ("あ~~もう~~!", "あもう!", [ELONGATION_HINT]),
            ("No~~ Wait~~", "No Wait", [ELONGATION_HINT]),
            ("～～hello～～", "hello", [ELONGATION_HINT]),
            ("~~~not a fence~~~", "not a fence", [ELONGATION_HINT]),
            ("~~ ~~", " ", [ELONGATION_HINT]),
        ):
            with self.subTest(source=source):
                self.assertEqual((expected, expected_hints), extract_delivery_cues(source))
                self.assertEqual((expected, []), extract_delivery_cues(expected))

    def test_a_tilde_between_digits_is_a_range_and_not_an_elongation(self):
        """#4441: "3~5 days" became "35 days" with a drawn-out delivery."""
        for source, expected, expected_hints in (
            ("He waited 3~5 days.", "He waited 3-5 days.", []),
            ("It costs $3~5.", "It costs $3-5.", []),
            ("约3.5～4.5小时", "约3.5-4.5小时", []),
            ("３～５人", "３-５人", []),
            ("10~~20", "10-20", []),
            ("1~2~3", "1-2-3", []),
            ("♪ 3~5 ♪", "3-5", [SUNG_HINT]),
            # Only the tilde of a word is a cue, also beside a range.
            ("Oh~ 3~5 days", "Oh 3-5 days", [ELONGATION_HINT]),
            ("Oh~ really?", "Oh really?", [ELONGATION_HINT]),
            ("嗯～", "嗯", [ELONGATION_HINT]),
            ("5~ people", "5 people", [ELONGATION_HINT]),
            ("~5 people", "5 people", [ELONGATION_HINT]),
            ("B~5", "B5", [ELONGATION_HINT]),
            # A struck old price goes first, before its last tildes can look like a range.
            ("It costs $~~50~~40 now.", "It costs $40 now.", []),
        ):
            with self.subTest(source=source):
                self.assertEqual((expected, expected_hints), extract_delivery_cues(source))
                self.assertEqual((expected, []), extract_delivery_cues(expected))

    @given(first=st.integers(0, 9999), second=st.integers(0, 9999), tildes=st.text("~～", min_size=1, max_size=3),
           before=st.sampled_from(("", "$", "about ", "约", "Oh~ ")), after=st.sampled_from(("", " days", "人", ".5", "%", "~")))
    @example(first=3, second=5, tildes="~", before="", after=" days")
    @example(first=3, second=5, tildes="～", before="约", after=".5")
    def test_two_numbers_around_a_tilde_never_merge(self, first, second, tildes, before, after):
        text, hints = extract_delivery_cues(f"{before}{first}{tildes}{second}{after}")
        self.assertEqual(f"{before}{first}-{second}{after}".replace("~", ""), text)
        self.assertEqual([ELONGATION_HINT] if "~" in before + after else [], hints)

    def test_the_words_of_takes_from_before_4441_can_still_be_read(self):
        self.assertEqual(("He waited 35 days.", [ELONGATION_HINT]),
                         extract_delivery_cues("He waited 3~5 days.", keep_number_ranges=False))

    def test_escaped_tildes_leave_the_words_in_speech(self):
        for source in (r"Keep \~~literal~~ here.", r"Keep ~~literal\~~ here."):
            with self.subTest(source=source):
                prepared, hints = extract_delivery_cues(source)
                self.assertEqual(source.replace("~", ""), prepared)
                self.assertEqual([ELONGATION_HINT], hints)

    def test_lone_music_note_is_left_alone(self):
        # Mid-sentence, not bracketing: no safe interpretation, so don't guess.
        text, hints = extract_delivery_cues("a ♪ sound")
        self.assertEqual(text, "a ♪ sound")
        self.assertEqual(hints, [])

    def test_clean_text_is_untouched(self):
        text, hints = extract_delivery_cues("Nothing to do here.")
        self.assertEqual(text, "Nothing to do here.")
        self.assertEqual(hints, [])


class BracketedSpanTest(unittest.TestCase):
    """Angle brackets mark a different delivery mode, not text to read out.
    In seriesa16 they wrap precognition visions - "<I heard the bell of a
    ship.>" - and elsewhere in the library they wrap system announcements.
    Either way the brackets are never spoken, and the span inside wants its own
    delivery, so it becomes its own part."""

    def test_bracketed_span_is_split_out(self):
        parts = split_bracketed_spans(
            "He readied himself. <I heard the bell of a ship.> I shuddered.")
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], ("He readied himself.", False))
        self.assertEqual(parts[1], ("I heard the bell of a ship.", True))
        self.assertEqual(parts[2], ("I shuddered.", False))

    def test_brackets_are_never_kept(self):
        parts = split_bracketed_spans("<The harbour was covered in fog.>")
        self.assertEqual(parts, [("The harbour was covered in fog.", True)])

    def test_text_without_brackets_is_one_plain_part(self):
        parts = split_bracketed_spans("Nothing bracketed here.")
        self.assertEqual(parts, [("Nothing bracketed here.", False)])

    def test_lone_angle_bracket_is_left_alone(self):
        # A stray < with no closing partner is not a span; do not guess.
        parts = split_bracketed_spans("The value is < 5 in that case.")
        self.assertEqual(parts, [("The value is < 5 in that case.", False)])

    def test_an_emoticon_is_not_treated_as_a_span(self):
        # "><" is a face, not a bracket pair.
        parts = split_bracketed_spans("Sorry >< I forgot.")
        self.assertEqual(len(parts), 1)
        self.assertFalse(parts[0][1])




class EmojiDividerTest(unittest.TestCase):
    """A run of repeated emoji is a section divider, not something to voice.

    Each emoji is Unicode category So, so without this every one would be
    reported for review individually - and if the reviewer waved them through,
    the narrator would read a decorative separator aloud.
    """

    def test_a_run_becomes_a_scene_break_marker(self):
        text, runs = strip_emoji_dividers("swamp. \U0001F409 \U0001F409 \U0001F409 Her memories")
        self.assertEqual(1, runs)
        self.assertIn(SCENE_BREAK_MARKER, text)
        self.assertNotIn("\U0001F409", text)

    def test_a_lone_emoji_is_left_alone(self):
        text, runs = strip_emoji_dividers("She held the \U0001F409 charm.")
        self.assertEqual(0, runs)
        self.assertIn("\U0001F409", text)

    def test_two_adjacent_emoji_count_as_a_run(self):
        _text, runs = strip_emoji_dividers("end ✨✨ start")
        self.assertEqual(1, runs)

    def test_the_marker_classifies_as_a_scene_break(self):
        # The whole point of folding to this glyph is to reuse the pause path.
        self.assertEqual("scene_break", classify(SCENE_BREAK_MARKER))

    def test_prose_without_emoji_is_returned_unchanged(self):
        original = "She held the charm tightly."
        text, runs = strip_emoji_dividers(original)
        self.assertEqual((original, 0), (text, runs))


class EmojiDividerSplitTest(unittest.TestCase):
    def test_struck_text_cannot_create_chunks_or_delivery_hints(self):
        from project import get_speakable_entries, group_into_chunks

        for hidden in ("owes 5%", "one <aside> two", "before ◆ after"):
            with self.subTest(hidden=hidden):
                rows = [{"speaker": "Mia", "text": f"She ~~{hidden}~~ agrees."}]
                review = []
                chunks = group_into_chunks(rows, review_sink=review)
                self.assertEqual([("She agrees.", "")],
                                 [(row["text"], row["instruct"]) for row in chunks])
                self.assertEqual([], review)
        rows = [{"speaker": "Mia", "text": "She agrees."},
                {"speaker": "Mia", "text": "~~deleted~~"},
                {"speaker": "Mia", "text": "~~◆~~"}]
        self.assertEqual(get_speakable_entries(rows[:1]), get_speakable_entries(rows))

    def test_marks_left_around_struck_words_are_a_pause_and_not_a_chunk(self):
        from project import get_speakable_entries
        first = {"speaker": "Mia", "text": "She agrees."}
        for text in ('"~~I hate you.~~"', "「~~嘘だ~~」", "~~No~~!", "~~No way~~..."):
            with self.subTest(text=text):
                rows = get_speakable_entries([first, {"speaker": "Mia", "text": text}])
                self.assertEqual(get_speakable_entries([first, {"speaker": "Mia", "text": "..."}]), rows)

    def test_saved_strikethrough_layout_still_supports_scope_and_delivery(self):
        from delivery_review import get_delivery_retry_chunks
        from project import group_into_chunks
        from project_scope_partition import get_scope_partition
        from publication_chunks import _get_saved_layout

        script = [
            {"speaker": "Ada", "spoken": True, "text": "I ~~hate~~ love that."},
            {"speaker": "Sam", "spoken": True, "text": "I am glad."},
        ]
        old_spelling = [{**script[0], "text": "I hate love that.", "instruct": ELONGATION_HINT},
                        script[1]]
        old_chunks = [
            dict(row, id=index, uid=f"saved-{index}", audio_path=f"old-{index}.wav")
            for index, row in enumerate(group_into_chunks(old_spelling))
        ]
        self.assertEqual("I love that.", group_into_chunks(script)[0]["text"])
        self.assertEqual(1, get_scope_partition(script, old_chunks, 1)["chunk_start"])
        self.assertEqual(old_chunks, get_delivery_retry_chunks(script, script, old_chunks))
        layout, groups = _get_saved_layout(script, old_chunks)
        self.assertFalse(layout["strip_struck_text"])
        self.assertEqual([row["text"] for row in old_chunks], [row["text"] for row in groups])

    def test_a_divider_run_splits_the_entry_and_carries_a_pause(self):
        from project import split_on_unspeakable
        entry = {"speaker": "NARRATOR", "instruct": "Calm.",
                 "text": "swamp. \U0001F409 \U0001F409 \U0001F409 Her memories were a blur."}
        parts, review = split_on_unspeakable(entry, 700)
        self.assertEqual([], review)
        self.assertEqual(2, len(parts))
        self.assertEqual(700, parts[0]["pause_after"])
        self.assertNotIn("pause_after", parts[1])
        self.assertNotIn("\U0001F409", "".join(p["text"] for p in parts))

    def test_a_lone_emoji_still_reaches_review(self):
        from project import split_on_unspeakable
        entry = {"speaker": "NARRATOR", "instruct": "Calm.",
                 "text": "She held the \U0001F409 charm."}
        parts, review = split_on_unspeakable(entry, 700)
        self.assertEqual(["\U0001F409"], review)
        self.assertEqual(1, len(parts))


if __name__ == "__main__":
    unittest.main()
