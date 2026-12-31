"""The dialogue map keeps speech beside a quote mark that lost its partner (#4625).

`apply_dialogue_map` runs last, so a row it gives to NARRATOR is heard in the
narrator's voice even when Pass 2 named the right character. What this
verifies, with synthetic text only:
- two long paragraphs under one pair of marks, and a paragraph with a mark on
  one side only, keep the character that Pass 2 gave them;
- one odd line early in a book does not cost every later long speech its voice;
- narration that the model gave to a character still goes to the narrator, and
  so does every shape that the marks and the book's words cannot settle.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from dialogue_spans import apply_dialogue_map, mark_entries
from tests import hypothesis_profile

ANCHORS = '\n\n"One." "Two." "Three." "Four." "Five." "Six."'
CURLY = "\n\n“One.” “Two.” “Three.” “Four.” “Five.” “Six.”"
GUILLEMETS = "\n\n«One.» «Two.» «Three.» «Four.» «Five.»"
MARKS = ("“”", '""', "「」", "«»", "＂＂")
FIRST = "Take the lantern down to the harbour before the tide turns again tonight."
LAST = "Then wait beside the boats until the ferry brings the second rope across."
TOLD = "Rosa closed the heavy door behind her and walked slowly down the stairs."
AFTER = "The rain fell on the empty street until the lamps went out at midnight."


def get_voices(source, texts, speaker="ADA", anchors=ANCHORS, kind="SPOKEN"):
    """-> the speaker of each row when the model gave every row to one character."""
    rows = [dict(text=text, type=kind, speaker=speaker) for text in texts]
    after = apply_dialogue_map(rows, source + anchors)["entries"]
    assert [row["text"] for row in after] == list(texts)
    return [row["speaker"] for row in after]


def get_book():
    """A book with more than 1,000 words on each side. Speech and narration share the nouns."""
    return "".join(
        f"“You know I need my {noun} at your {place}, so why won't you tell me?”\n\n"
        f"Rosa hadn't answered. She carried the {noun} past the {place} and set it down there.\n\n"
        for noun in ("lamp", "rope", "ledger", "kettle", "ladder", "map", "anchor", "barrel", "letter", "net")
        for place in ("quay", "mill", "tower", "harbour", "lock", "bridge", "cellar", "chapel", "market", "ferry"))


class TwoParagraphSpeechTests(unittest.TestCase):
    def test_a_long_speech_of_two_paragraphs_keeps_its_voice(self):
        for marks in MARKS:
            for tail in ("", " (?)", " [3]", "\n(?) [3]", "（笑）", " she said.", " (?) she said."):
                with self.subTest(marks=marks, tail=tail):
                    source = f"{TOLD}\n\n{marks[0]}{FIRST}\n\n{LAST}{marks[1]}{tail}\n\n{AFTER}"
                    self.assertEqual(["NARRATOR", "ADA", "ADA", "NARRATOR"],
                                     get_voices(source, (TOLD, FIRST, LAST, AFTER)))

    def test_a_kept_row_is_marked_for_review_and_not_as_speech(self):
        source = f'"{FIRST}\n\n{LAST}" (?)' + ANCHORS
        result = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t in (FIRST, LAST)], source)
        self.assertEqual([], result["narration_changes"])
        self.assertEqual(2, result["ambiguous"])
        for row in result["entries"]:
            self.assertNotIn("spoken", row)
            self.assertEqual("other_convention", row["dialogue_ambiguity"])
            self.assertEqual(row["text"], source[slice(*row["source_span"])])

    def test_only_a_note_or_a_tag_may_follow_the_closing_mark(self):
        for tail in (" Then the door closed.", " (?) Then the door closed.", ".", " (?", " 3]",
                     "\n(?) Then the door closed."):
            for marks in ("“”", "「」"):
                with self.subTest(marks=marks, tail=tail):
                    self.assertEqual(["ADA", "NARRATOR"], get_voices(
                        f"{marks[0]}{FIRST}\n\n{LAST}{marks[1]}{tail}", (FIRST, LAST)))

    def test_a_last_paragraph_that_may_be_a_report_stays_with_the_narrator(self):
        # Two quotes that lost the marks around a report look like one speech.
        # The limit is the one that a short middle paragraph has.
        for last, keep in (("Bring the brass key.", False),
                           ("The lamp beside the harbour gate is low", False),
                           ("The lamp beside the harbour gate is lit.", True),
                           ("She put the lantern on the shelf beside the harbour door, he said.", False),
                           ("Ada lowered the lantern over the wet stones and watched the tide.", False),
                           ("Mira lowered the lantern over the wet stones and watched the tide.", True),
                           ("那盏灯在码头的门边亮了一晚", False), ("那盏灯在码头的门边亮了整晚。", True),
                           ("船は朝まで港の外で待っていた。", False)):
            with self.subTest(last=last):
                self.assertEqual("ADA" if keep else "NARRATOR", get_voices(f"“{FIRST}\n\n{last}”", (FIRST, last))[1])
        # The first paragraph follows an opener, so it may be short.
        self.assertEqual(["ADA", "ADA"], get_voices(f"“Listen.\n\n{LAST}”", ("Listen.", LAST)))

    def test_both_paragraphs_need_the_same_voice_and_their_own_row(self):
        source = f"“{FIRST}\n\n{LAST}”" + ANCHORS
        for speakers in (("ADA", "BEA"), ("NARRATOR", "ADA"), ("UNKNOWN", "UNKNOWN")):
            with self.subTest(speakers=speakers):
                rows = [dict(text=t, type="SPOKEN", speaker=s) for t, s in zip((FIRST, LAST), speakers, strict=True)]
                self.assertEqual("NARRATOR", apply_dialogue_map(rows, source)["entries"][1]["speaker"])
        self.assertEqual(["NARRATOR"], get_voices(source, (LAST,), anchors=""))
        self.assertEqual(["NARRATOR"], get_voices(f"{TOLD}{ANCHORS}\n\n“{FIRST}\n\n{LAST}”", (TOLD,), anchors=""))

    def test_clear_narration_under_the_marks_goes_to_the_narrator(self):
        first = "You know why I need my kettle at your chapel, so tell me now."
        asked = "You know I need my rope at your mill, so why won't you tell me about the lamp?"
        told = " ".join(f"She carried the {noun} past the mill and set it down there." for noun in ("rope", "map", "net"))
        # The words of this one lean to narration, but not clearly.
        mixed = "Your brass key opens the little door behind that old kettle shop, not some other one below."
        for parts, keep in (((first, asked), True), ((first, mixed), True), ((first, told), False),
                            ((first, asked, told), True), ((told, asked, first), True), ((first, told, asked), False),
                            ((first, mixed, asked), False)):
            # In a longer speech the marks vouch for the first and the last
            # paragraph. The middle is in doubt when another speech follows.
            with self.subTest(parts=parts):
                self.assertEqual(["ADA"] + ["ADA" if keep else "NARRATOR"] * (len(parts) - 1), get_voices(
                    get_book() + "“" + "\n\n".join(parts) + "” “No.”", parts, anchors=""))
        clear = "Take that brass key, open a little door behind Harbour Street and wait until somebody wakes up."
        for last, keep in ((asked, True), (mixed, True), (clear, False), (told, False)):
            with self.subTest(last=last):
                self.assertEqual("ADA" if keep else "NARRATOR", get_voices(
                    get_book() + f"“{first}\n\n{last}”", (first, last), anchors="")[1])

    def test_a_title_in_single_quotes_belongs_to_the_words(self):
        for inner, keep in (("Take the 'Morning Star' down to the harbour before the tide turns.", True),
                            ("Take the ‘Morning Star’ down to the harbour before the tide turns.", True),
                            ("Take the ‘Morning Star’ or the ‘Evening Star’ down to the harbour tonight.", True),
                            ("That is a 'Morning Star' lantern, so take it down to the harbour tonight.", True),
                            ("Nobody on this side of the harbour has ever seen the 'Morning Star' lit.", True),
                            # Another mark beside the title is still in doubt.
                            ("Take the [old] lamp 'Morning Star' down to the harbour before the tide turns.", False),
                            ("Take the '[old] Morning Star' down to the harbour before the tide turns.", False),
                            ("Take the 'Morning Star' [the old one] down to the harbour tonight.", False),
                            # These may be a second speech.
                            ("'Not tonight,' the sailor told the whole harbour before he left.", False),
                            ("Rosa lifted the chain. 'Leave it!' Then Eli caught her by the sleeve.", False),
                            ("The whole harbour has always called the northern channel 'the throat'.", False)):
            for marks in ('""', "“”", "「」"):
                with self.subTest(inner=inner, marks=marks):
                    self.assertEqual("ADA" if keep else "NARRATOR", get_voices(
                        f"{marks[0]}{inner}\n\n{LAST}{marks[1]}", (inner, LAST))[1])
        # The words of the paragraph before it do not lead into a quotation.
        first, last = FIRST[:-1], "'Morning Star' is the name of the boat that waits for you tonight."
        self.assertEqual(["ADA", "NARRATOR"], get_voices(f"“{first}\n\n{last}”", (first, last)))


class LoneMarkTests(unittest.TestCase):
    def test_a_long_paragraph_after_a_lone_opener_keeps_its_voice(self):
        # “ and 「 already kept it. A straight mark and a guillemet did not.
        for opener, anchors in (("“", CURLY), ("「", CURLY), ('"', CURLY), ("＂", CURLY), ("«", GUILLEMETS),
                                ("»", "\n\n»One.« »Two.« »Three.« »Four.« »Five.«")):
            with self.subTest(opener=opener):
                self.assertEqual(["NARRATOR", "ADA", "NARRATOR"], get_voices(
                    f"{TOLD}\n\n{opener}{FIRST}\n\n{AFTER}", (TOLD, FIRST, AFTER), anchors=anchors))

    def test_every_row_of_the_paragraph_is_read_on_its_own(self):
        for rest, keep in (("Then wait for me.", True), ("Wait for me, he said.", False)):
            with self.subTest(rest=rest):
                self.assertEqual(["ADA", "ADA" if keep else "NARRATOR", "NARRATOR"], get_voices(
                    f'"{FIRST} {rest}\n\n{AFTER}', (FIRST, rest, AFTER), anchors=CURLY))

    def test_a_mark_that_opens_nothing_changes_nothing(self):
        for source, anchors in ((f'" {FIRST}', CURLY), (f'Rosa read: "{FIRST}', CURLY), (f'7" {FIRST}', CURLY),
                                (f"”{FIRST}", CURLY), (f"„\n\n{FIRST}", CURLY), (f"»{FIRST}", GUILLEMETS),
                                (f'"{FIRST} “', CURLY), (f'""{FIRST}', CURLY),
                                (f"«{FIRST}", "\n\n»One.« »Two.« »Three.« »Four.« »Five.«")):
            with self.subTest(source=source):
                self.assertEqual(["NARRATOR"], get_voices(source, (FIRST,), anchors=anchors))

    def test_a_row_that_may_be_narration_goes_to_the_narrator(self):
        for text, speaker in (("Bring the brass key.", "ADA"), (FIRST, "UNKNOWN"), (FIRST, "NARRATOR"), (FIRST, "..."),
                              ("Ada lowered the lantern over the wet stones and watched the tide.", "ADA"),
                              ("The road to the marsh was closed before noon, he said.", "ADA")):
            with self.subTest(text=text, speaker=speaker):
                self.assertEqual(["NARRATOR"], get_voices(f'"{text}', (text,), speaker, anchors=CURLY))
        # A line may be shorter in Chinese than in Japanese, and still too long for a report.
        for text, keep in (("那盏灯在码头的门边亮了一晚", False), ("那盏灯在码头的门边亮了整晚。", True),
                           ("船は朝まで港の外で待っていた。", False)):
            with self.subTest(text=text):
                self.assertEqual(["ADA" if keep else "NARRATOR"], get_voices(f'"{text}', (text,), anchors=CURLY))
        self.assertEqual(["NARRATOR"], get_voices(f'"{FIRST}', (FIRST,), anchors=CURLY, kind="NARRATOR"))
        # A damaged label is not a character, and it does not stop the book.
        for speaker in (None, 7, ["ADA"], {"name": "ADA"}):
            with self.subTest(speaker=speaker):
                row = dict(text=FIRST, type="SPOKEN", speaker=speaker)
                marked, = mark_entries([row], f'"{FIRST}' + CURLY)
                self.assertIs(False, marked["spoken"])

    def test_the_words_of_the_book_settle_a_lone_mark(self):
        speech = "You know why I need my kettle at your chapel, so tell me now."
        told = "She carried the kettle past the chapel and set it down there beside the harbour ladder."
        for text, keep in ((speech, True), (told, False), ("I need you.", True), ("She carried it there.", False),
                           # The words of these two lean one way, but only a little.
                           ("You always carry it like that.", True), ("Your brass key opens the door.", False)):
            for source in (f'"{text}', f"{text}”", f'{text}"', f"{text}” she said.", f"{text}” (?)",
                           f"{text}“ she said. “Go.”", f"{text}” “Go.”"):
                with self.subTest(source=source):
                    self.assertEqual(["ADA" if keep else "NARRATOR"],
                                     get_voices(get_book() + source, (text,), anchors=""))
        # Its own words are not evidence of narration.
        swans = "You know seven swans swam south, seven swans swam south, seven swans swam south."
        self.assertEqual(["ADA"], get_voices(get_book() + swans + "”", (swans,), anchors=""))
        # Neither are the words of a speech that the marks leave in doubt, or that has other marks.
        report = "Seven swans swam south, he said, and seven swans swam south."
        for doubt in (f"“{report}\n\n{report}”\n\n“Go.”", f"— {report}\n\n— {report}"):
            with self.subTest(doubt=doubt):
                self.assertEqual("ADA", get_voices(
                    get_book() + f"{doubt}\n\n{swans}”", (report, report, swans), anchors="")[2])

    def test_a_lone_closer_needs_the_words_of_the_book(self):
        # In 60 public-domain books, 8 of the 54 long paragraphs before a lone
        # closer were narration with a printing error after it.
        for closer in ("”", '"', "」"):
            for tail in ("", " she said."):
                with self.subTest(closer=closer, tail=tail):
                    self.assertEqual(["NARRATOR"], get_voices(f"{FIRST}{closer}{tail}", (FIRST,)))
        speech = "You know why I need my kettle at your chapel, so tell me now."
        for source in (f"{speech}” Then she left.", f"{speech}”.", f"{speech} ”", f"{speech}「",
                       f"«One.» «Two.» «Three.»\n\n{speech}«",
                       f'{speech} It is 7"', f"You need 6”\n\n{speech}", f"“No.” Rosa left. {speech}”"):
            with self.subTest(source=source):
                self.assertEqual(["NARRATOR"], get_voices(get_book() + source, (speech,), anchors=""))

    def test_words_outside_the_mark_stay_with_the_narrator(self):
        speech = "You know why I need my kettle at your chapel, so tell me now."
        self.assertEqual(["ADA", "NARRATOR"], get_voices(
            get_book() + f"{speech}” (I need my map)", (speech, "(I need my map)"), anchors=""))
        # A book that marks its speech with dashes says nothing with a lone quote mark.
        dashes = "".join(f"\n\n— {word}, my friend." for word in ("One", "Two", "Three", "Four", "Five", "Six"))
        self.assertEqual(["NARRATOR"], get_voices(f'"{FIRST}', (FIRST,), anchors=dashes))

    def test_a_refused_pair_is_not_judged_again_by_its_closer(self):
        parts = (FIRST, "She hadn't carried the kettle past the chapel. She set it down there by the mill.",
                 "You know why I need my kettle at your chapel, so tell me now.")
        self.assertEqual(["ADA", "NARRATOR", "NARRATOR"],
                         get_voices(get_book() + "“" + "\n\n".join(parts) + "”", parts, anchors=""))


class OddLineTests(unittest.TestCase):
    PARTS = ("The harbour is closed until the spring tides are over.",
             "Nobody may take a boat past the northern wall.",
             "We will tell you when the channel is safe again.")

    def test_one_odd_line_does_not_cost_later_speeches_their_voice(self):
        # The reader leaves the printed name out of the region. The walk used
        # to stop there for the rest of the book.
        speech = '"' + "\n\n".join(self.PARTS) + '"'
        for odd in ("Rosa “Wait, Eli.”", 'Rosa: "A pebble."', "Warning: “Go: now.”",
                    "Rosa “Go.”\n\nEli “No.”\n\nRosa “Yes.”\n\nEli “Go.”"):
            for source in (f"{odd}\n\n{speech}", f"{speech}\n\n{odd}"):
                with self.subTest(source=source):
                    self.assertEqual(["ADA"] * 3, get_voices(source, self.PARTS))

    def test_a_region_missing_from_the_reading_still_refuses_the_speech(self):
        from pass_quality import analyze_outer_quote_regions
        from tests.refactor_patch_helpers import patch_family
        from tests.pass_quality_family import PASS_QUALITY_FAMILY

        source = "Then it rained.\n\nLater it stopped.\n\n“" + "\n\n".join(self.PARTS) + "”" + ANCHORS
        regions = analyze_outer_quote_regions(source)["regions"]
        self.assertEqual("Then it rained.\n\nLater it stopped.", regions[0]["text"])
        at = next(i for i, region in enumerate(regions) if region["text"] == self.PARTS[1])
        cut = dict(regions[at], text=self.PARTS[1].split(" ", 2)[2])
        first = dict(regions[at - 1], text=self.PARTS[0].split(" ", 1)[1])
        for reading, keep in ((regions, True),
                              # A range never joins across words that the reader left out.
                              ([*regions[:at], cut, *regions[at + 1:]], False),
                              ([*regions[:at - 1], first, *regions[at:]], False),
                              ([*regions[:at], *regions[at + 1:]], False),
                              # Nothing in this paragraph matches, so nothing after it counts.
                              ([dict(regions[0], text="Then it snowed.\n\nLater it stopped."), *regions[1:]], False),
                              ([dict(regions[0], text="Then it drizzled.\n\nLater it stopped."), *regions[1:]], False),
                              ([dict(regions[0], text="Later it stopped."), *regions[1:]], False),
                              ([dict(regions[0], text="it rained.\n\nLater it stopped."), *regions[1:]], True),
                              ([dict(regions[0], text=".\n\nLater it stopped."), *regions[1:]], True),
                              ([*regions, dict(regions[0], text="More.")], True)):
            with self.subTest(reading=[region["text"] for region in reading[:5]]), patch_family(
                    PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", return_value={"regions": reading}):
                self.assertEqual(["ADA"] + ["ADA" if keep else "NARRATOR"] * 2,
                                 get_voices(source, self.PARTS, anchors=""))
        # The word that the reader left out may touch the closing mark.
        source = "“" + "\n\n".join(self.PARTS) + "”she said." + ANCHORS
        reading = [dict(region, text=region["text"].replace("she said.", "said."))
                   for region in analyze_outer_quote_regions(source)["regions"]]
        with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", return_value={"regions": reading}):
            self.assertEqual(["ADA"] * 3, get_voices(source, self.PARTS, anchors=""))
        # More regions than the book has text for: the search ends with the book.
        source = ANCHORS + "\n\n“" + "\n\n".join(self.PARTS) + "”"
        reading = [dict(region, type="NARRATOR") for region in analyze_outer_quote_regions(source)["regions"]]
        with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions",
                          return_value={"regions": [*reading, dict(reading[0], text="More.")]}):
            self.assertEqual(["ADA", "NARRATOR", "NARRATOR"], get_voices(source, self.PARTS, anchors=""))


# Every sentence is longer than a report, and none of them names a character
# or holds a reporting verb.
SAID = (FIRST, LAST, "The northern channel has been closed since the bridge fell in the winter.",
        "Nobody may take a boat past the wall until the spring tides are over.",
        "The brass key opens the little door behind the mill, not the one below it.",
        "Every barrel in the cellar has to be on the cart before the sun is up.")
SEEN = (TOLD, AFTER, "Eli carried the last of the baskets across the yard and into the kitchen.")


@st.composite
def damaged_books(draw):
    """-> (source, rows): speeches of long paragraphs between narration. One paragraph may lose its closing mark."""
    marks = draw(st.sampled_from(("“”", "「」", '""')))
    said, blocks, rows = list(draw(st.permutations(SAID))), [], []
    for told in draw(st.permutations(SEEN)):
        speech = [said.pop() for _ in range(draw(st.integers(1, 2)))]
        lone = len(speech) == 1 and draw(st.booleans())
        # Without a whole pair after it, a lone opener makes the next one doubtful.
        blocks += [told, marks[0] + "\n\n".join(speech) + ("" if lone else marks[1]), "“Go.”"]
        rows += [(told, "NARRATOR"), *((text, "ADA") for text in speech), ("Go.", "ADA")]
    return "\n\n".join(blocks), rows


class DamagedBookPropertyTests(unittest.TestCase):
    def test_uses_the_shared_profile(self):
        for settings in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, settings)

    @given(case=damaged_books())
    @example(case=(f'"{FIRST}\n\n{LAST}" (?)\n\n{TOLD}', [(FIRST, "ADA"), (LAST, "ADA"), (TOLD, "NARRATOR")]))
    @example(case=(f'{TOLD}\n\n"{FIRST}\n\n{AFTER}', [(TOLD, "NARRATOR"), (FIRST, "ADA"), (AFTER, "NARRATOR")]))
    def test_speech_keeps_its_voice_and_narration_never_gets_one(self, case):
        source, rows = case
        # The hardest labels: the model gave the narration to the character too.
        self.assertEqual([speaker for _text, speaker in rows],
                         get_voices(source, [text for text, _speaker in rows], anchors=CURLY))


if __name__ == "__main__":
    unittest.main()
