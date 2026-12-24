"""Property tests for the source dialogue map and the analyzer that must agree.

Both ``dialogue_spans`` (the source map) and
``pass_quality.analyze_outer_quote_regions`` (the segmenter) decide which
characters the book's own quote marks make speech, and they kept breaking on
inputs that a hand-written example list did not contain: a digit next to a
straight inch mark (`6"`), a curly inch mark (`6”`), a paragraph break inside a
quote, and the same shape reappeared with another separator (#2318). The #2318
shapes that used to invert are drawn here, in narration and inside speech:
`The board is 6" wide`, `„Es ist 6" breit“`, `«C'est 6" de large»`,
`「6"の板」`, the full-width `6＂`, and the foot mark `5'`. Those are
combinations of a convention, digits, wraps and invisible characters, which is
what a property test draws instead of enumerates.

Deterministic and bounded for CI: ``tests/hypothesis_profile.py`` (30 examples,
derandomized, no example database, no deadline).

Known limits deliberately excluded, with the shape they come from:

* German low-high ``„…“`` with a digit before the closing ``“`` is scoped out of
  #2318 and tracked in #2357. The well-formed generator never puts a digit
  immediately before a quote mark, and the inch-mark generator uses the German
  closer only after a comma, so the German ``6“`` shape is not generated.
* The ``”.”`` shape (a closer glued to a full stop) and roman/prime numerals
  ``Ⅻ``/``6′`` are pinned as known limits in #2318. Narration can start with a
  number (it may begin `1945 …`), but no numeral or prime mark is generated, so
  neither shape is produced.

The generated text is synthetic; no book text is used.
"""
import sys
import unittest
from collections import namedtuple

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from dialogue_spans import (DASH_LINE, LABEL_LINE, MIN_CONVENTION_PAIRS,
                            PAIRED, _paired_spans, apply_dialogue_map,
                            detect_convention, get_guillemet_direction,
                            get_other_speech_spans, is_quote_reporting_tag,
                            speaker_labels, spoken_spans,
                            validate_spoken_spans)
from pass_quality import analyze_outer_quote_regions

DialogueCase = namedtuple("DialogueCase",
                          "opener closer text speeches narrations")

# Several scripts, so a character class or a case rule cannot pass unnoticed.
_WORDS = (
    "river", "quietly", "morning", "the", "she", "said", "wait", "cold",
    "night", "letter", "window", "door", "answer", "silence", "promise",
    "река", "утро", "Дмитрий", "Наташа", "молчание",
    "θάλασσα", "φως", "Αλέξης", "Θεοδώρα",
    "राम", "सीता", "मोहन", "अर्जुन",
    "ดาว", "ฟ้า", "ความเงียบ",
    "夜", "風", "静", "서울", "바다",
    "ملاك", "שרה",
)
# Numbers for the inch-mark shapes both readers have to leave alone. Narration
# may start with one of these; nothing puts one directly before a quote mark.
_NARRATION_EXTRA = ("7", "1945", "3", "12")
# A zero-width space, a zero-width non-joiner, a soft hyphen and a word joiner:
# the invisible characters that already broke speaker labels and identity.
_SILENT = ("\u200b", "\u200c", "\u00ad", "\u2060")
_END_PUNCTUATION = (".", "!", "?", "…", ",")
_INNER_PUNCTUATION = (",", ";", ":", "—", "–", "...")
_MEASURE_WORDS = ("wide", "long", "tall", "deep", "high")


@st.composite
def word(draw):
    """A word from a real script, sometimes carrying an invisible character."""
    value = draw(st.sampled_from(_WORDS))
    if draw(st.booleans()) and len(value) > 1:
        at = draw(st.integers(1, len(value) - 1))
        value = value[:at] + draw(st.sampled_from(_SILENT)) + value[at:]
    return value


@st.composite
def speech_text(draw):
    """Speech that never ends in a digit (the #2357 / inch-mark shape)."""
    tokens = [draw(word()) for _ in range(draw(st.integers(2, 4)))]
    if draw(st.booleans()) and len(tokens) > 1:
        at = draw(st.integers(1, len(tokens) - 1))
        tokens.insert(at, draw(st.sampled_from(_INNER_PUNCTUATION)))
    text = " ".join(tokens)
    if draw(st.booleans()):
        text += draw(st.sampled_from(_END_PUNCTUATION))
    return text


@st.composite
def narration_text(draw):
    """Narration with digits, ending in a sentence mark and no quote mark."""
    words = [draw(st.sampled_from(_WORDS + _NARRATION_EXTRA))
             for _ in range(draw(st.integers(1, 4)))]
    return " ".join(words) + draw(st.sampled_from((".", "!", "?", "…")))


@st.composite
def well_formed_dialogue(draw, convention=None):
    """``<open>speech<close> narration.`` repeated, one paragraph per line."""
    opener, closer = convention or draw(st.sampled_from(PAIRED))
    lines, speeches, narrations = [], [], []
    for _ in range(draw(st.integers(MIN_CONVENTION_PAIRS, MIN_CONVENTION_PAIRS + 2))):
        speech, narration = draw(speech_text()), draw(narration_text())
        lines.append(f"{opener}{speech}{closer} {narration}")
        speeches.append(speech)
        narrations.append(narration)
    return DialogueCase(opener, closer, "\n\n".join(lines), speeches, narrations)


@st.composite
def inch_mark_dialogue(draw, convention):
    """Every line carries a digit next to a straight quote, in speech and in narration.

    The speech alternates an inch mark (`5"`, or the full-width `5＂` in a
    full-width book) with a foot mark (`5'`), so both #2318 shapes are present.
    The narration always carries an inch mark. A book whose convention is
    German low-high still gets these marks only inside speech or before the
    line break, never next to its `“` closer (#2357).
    """
    opener, closer = convention
    inch = "＂" if opener == "＂" else '"'
    lines, speeches, narrations = [], [], []
    for _ in range(draw(st.integers(MIN_CONVENTION_PAIRS, MIN_CONVENTION_PAIRS + 2))):
        number = draw(st.integers(1, 999))
        unit = draw(st.sampled_from(_MEASURE_WORDS))
        if draw(st.booleans()):
            speech = f"It is {number}' {unit},"
        else:
            speech = f"The board is {number}{inch} {unit},"
        narration = f"he measured {draw(st.integers(1, 999))}{inch} {unit}."
        lines.append(f"{opener}{speech}{closer} {narration}")
        speeches.append(speech)
        narrations.append(narration)
    return DialogueCase(opener, closer, "\n\n".join(lines), speeches, narrations)


def spoken_texts(text, spans):
    return [text[start:end] for start, end in spans]


def analyzer_spoken(text):
    result = analyze_outer_quote_regions(text)
    return ([region["text"] for region in result["regions"]
             if region["type"] == "SPOKEN"], result["repairs"])


def hard_wrapped(value, raw_index):
    """-> `value` with one space replaced by a single newline, where possible."""
    spaces = [index for index, char in enumerate(value) if char == " "]
    if spaces:
        at = spaces[raw_index % len(spaces)]
        return value[:at] + "\n" + value[at + 1:]
    if len(value) < 3:
        # No interior position to wrap; this case still runs on other draws.
        return value
    at = (raw_index + 1) % (len(value) - 1) + 1
    return value[:at] + "\n" + value[at:]


def _well_formed_convention_property(convention):
    @given(well_formed_dialogue(convention=convention))
    def property_(test_case, case):
        test_case.assert_well_formed_yields(case)
    return property_


def _inch_mark_convention_property(convention):
    @given(inch_mark_dialogue(convention))
    def property_(test_case, case):
        test_case.assert_well_formed_yields(case)
    return property_


# Built at module scope so ``given_test_settings`` inspects every per-convention
# ``@given`` property (a stray ``@settings`` on either factory fails ProfileTests).
_WELL_FORMED_CONVENTION_PROPERTIES = {
    convention: _well_formed_convention_property(convention)
    for convention in PAIRED
}
_INCH_MARK_CONVENTION_PROPERTIES = {
    convention: _inch_mark_convention_property(convention)
    for convention in PAIRED
}


class WellFormedDialogueTests(unittest.TestCase):
    def assert_well_formed_yields(self, case):
        """``<open>speech<close> narration.`` -> exactly the speeches."""
        self.assertEqual("paired_quotes", detect_convention(case.text))
        self.assertEqual(case.speeches, spoken_texts(case.text, spoken_spans(case.text)))
        spoken, repairs = analyzer_spoken(case.text)
        self.assertEqual(case.speeches, spoken)
        self.assertEqual([], repairs)

    def test_every_supported_convention_yields_exactly_its_speeches(self):
        # One property per convention, so no convention depends on sampling to
        # be covered. German low-high needs MIN_CONVENTION_PAIRS speeches
        # before the module keeps it as the book's convention. subTest names a
        # failing convention and lets the other eight still run.
        for convention, property_ in _WELL_FORMED_CONVENTION_PROPERTIES.items():
            with self.subTest(convention=convention):
                property_(self)

    def test_inch_marks_are_text_in_speech_and_narration(self):
        # #2318: a digit next to a straight quote is a measurement, not a
        # delimiter. Both readers are asserted against the known speeches, so
        # losing the inch-mark decision in either one fails here even when the
        # two still agree with each other.
        for convention, property_ in _INCH_MARK_CONVENTION_PROPERTIES.items():
            with self.subTest(convention=convention):
                property_(self)

    @given(well_formed_dialogue())
    def test_the_two_functions_agree_which_text_is_spoken(self, case):
        # The source map and the segmenter are two independent readers of the
        # same marks. They disagreed on inch marks for several rounds (#2318),
        # so this pins agreement rather than each one's private output.
        spans = spoken_spans(case.text)
        spoken, _repairs = analyzer_spoken(case.text)
        self.assertEqual(spoken_texts(case.text, spans), spoken)

    @given(well_formed_dialogue(), st.integers(min_value=0), st.booleans())
    def test_a_single_newline_is_a_soft_wrap(self, case, raw_index, inside_speech):
        # A single newline is a soft wrap, not a paragraph break: sources are
        # hard-wrapped, and wrapping must not move a word between voices. The
        # wrap inside a speech is the discriminating shape - the narration
        # after the closer is outside the quote for both readers, so wrapping
        # only there cannot catch a reader that treats every newline as a
        # paragraph boundary.
        index = raw_index % len(case.speeches)
        if inside_speech:
            speeches = list(case.speeches)
            speeches[index] = hard_wrapped(speeches[index], raw_index)
            narrations = case.narrations
        else:
            speeches = case.speeches
            narrations = list(case.narrations)
            narrations[index] = hard_wrapped(narrations[index], raw_index)
        wrapped = "\n\n".join(f"{case.opener}{speech}{case.closer} {body}"
                              for speech, body in zip(speeches, narrations))

        self.assertEqual(speeches, spoken_texts(wrapped, spoken_spans(wrapped)))
        spoken, repairs = analyzer_spoken(wrapped)
        self.assertEqual(speeches, spoken)
        self.assertEqual([], repairs)


class InvariantTests(unittest.TestCase):
    """Invariants that must hold for ANY text, well formed or not."""

    # Every delimiter, number, line ending, invisible character and dash the
    # two readers treat specially, plus ordinary letters to separate them.
    ALPHABET = ("abcXYZ.,;:!?…—–-'\""
                "0123456789\t\n\r"
                + "".join(dict.fromkeys(mark for pair in PAIRED for mark in pair))
                + "".join(_SILENT))

    @given(st.text(alphabet=ALPHABET, max_size=120))
    def test_spans_stay_inside_the_source_in_order_and_disjoint(self, text):
        spans = spoken_spans(text)
        self.assertEqual(sorted(spans), spans)
        previous_end = 0
        for start, end in spans:
            self.assertLessEqual(previous_end, start)
            self.assertLess(start, end)
            self.assertLessEqual(end, len(text))
            previous_end = end

        # Before the sort-and-merge repair: every convention's own answer is
        # still a real source range (overlap is legal there). Validating the
        # merged output instead would only describe the merge, which the module
        # already guarantees by construction.
        self.assertIs(True, validate_spoken_spans(_paired_spans(text), text))
        self.assertIs(True, validate_spoken_spans(
            [(match.start(1), match.end(1)) for match in DASH_LINE.finditer(text)],
            text))
        self.assertIs(True, validate_spoken_spans(
            [(match.start(2), match.end(2)) for match in LABEL_LINE.finditer(text)],
            text))
        # #2360: an unclosed opener with no paragraph body used to come back as
        # the zero-length (start, start) range this validator refuses. The
        # property now covers that shape instead of excluding it.
        self.assertIs(True, validate_spoken_spans(
            get_other_speech_spans(text, "paired_quotes"), text))

    @given(st.text(alphabet=ALPHABET, max_size=120))
    def test_analyzer_regions_and_repairs_stay_inside_the_source(self, text):
        result = analyze_outer_quote_regions(text)
        self.assertEqual(0, result["final_depth"])
        for region in result["regions"]:
            self.assertIn(region["type"], ("SPOKEN", "NARRATOR"))
            self.assertTrue(region["text"])
            self.assertEqual(region["text"].strip(), region["text"])
        for repair in result["repairs"]:
            self.assertIn(repair["code"], ("inferred_missing_close_quote",
                                           "inferred_missing_open_quote",
                                           "ignored_unmatched_close_quote"))
            offset = repair.get("offset", repair.get("position"))
            self.assertIsNotNone(offset)
            self.assertTrue(0 <= offset <= len(text))

    @given(
        first=st.sampled_from(("Guard", "Player", "Agent", "Mr.", "Dr.", "The", "'Arry", "Emma")),
        tail=st.lists(
            st.sampled_from(("1", "2", "47", "X", "K", "of", "Reason", "Two", "B", "Voice")),
            min_size=1,
            max_size=4,
        ),
    )
    @example(first="Guard", tail=["2"])
    @example(first="Mr.", tail=["X"])
    @example(first="The", tail=["Voice", "of", "Reason"])
    def test_corroborated_multiword_and_numbered_printed_labels_are_recognized(self, first, tail):
        name = " ".join([first, *tail])
        source = "\n".join(f"{name} “Line {i}.”" for i in range(4))
        found = speaker_labels(source, minimum_repeats=3, speaker_names=[name.upper()])
        self.assertEqual(4, len(found))
        self.assertTrue(all(label == name for _, label in found))

    @given(
        direction=st.sampled_from((("«", "»"), ("»", "«"))),
        padded=st.booleans(),
        body=st.sampled_from(("… Oui", "... Oui", "…", "...", "?", "!")),
        space=st.sampled_from((" ", "\xa0")),
    )
    @example(direction=("«", "»"), padded=True, body="… Oui", space=" ")
    @example(direction=("«", "»"), padded=True, body="…", space=" ")
    def test_stray_breadcrumb_guillemet_does_not_flip_ellipsis_or_punct_reply(
        self, direction, padded, body, space
    ):
        opener, closer = direction
        pad = space if padded else ""
        text = f"Menu {closer} Chapitre\nElle attend. {opener}{pad}{body}{pad}{closer} dit-elle. Il part."
        self.assertEqual(direction, get_guillemet_direction(text))
        self.assertEqual([body], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    @given(
        width=st.integers(min_value=14, max_value=45),
        space=st.sampled_from((" ", "\xa0", "\u2009", "\u3000")),
        speech=st.sampled_from(("你过来", "我不走。", "ここに来て")),
        tail=st.sampled_from(("Tom走了。", "3号走了。", "他走了。")),
    )
    @example(width=23, space=" ", speech="你过来", tail="Tom走了。")
    def test_hard_wrapped_spaced_cjk_straight_quotes_never_swap_speech_and_narration(
        self, width, space, speech, tail
    ):
        line = f'他说"{space}{speech}{space}"{tail}' * 12
        wrapped = "\n".join(line[at:at + width] for at in range(0, len(line), width))
        found = [
            wrapped[a:b].replace("\n", "").strip(space + " ")
            for a, b in spoken_spans(wrapped, "paired_quotes")
        ]
        self.assertEqual([speech] * 12, found)

    @given(
        outer_lead=st.sampled_from(("She told me", "He muttered", "Clara shouted")),
        inner=st.sampled_from(("go away.", "stop now!", "wait here.")),
        narration=st.sampled_from(("Ada sat down.", "Rain fell.", "The clock stopped.")),
        later=st.sampled_from(("Fine,", "Quiet now,", "Then we wait,")),
    )
    @example(outer_lead="She told me", inner="go away.", narration="Ada sat down.", later="Fine,")
    def test_nested_straight_quote_at_end_and_missing_closer_keep_later_speech(
        self, outer_lead, inner, narration, later
    ):
        nested_text = f'"{outer_lead} "{inner}"" {narration} "{later}" said Ben.'
        self.assertEqual(
            [f'{outer_lead} "{inner}"', later],
            [nested_text[a:b] for a, b in spoken_spans(nested_text, "paired_quotes")],
        )
        missing_closer_text = (
            f'{narration} "{outer_lead}, said Clara.\n'
            f'{narration} "{later}" said Ben.\n'
        )
        self.assertEqual(
            [later],
            [missing_closer_text[a:b] for a, b in spoken_spans(missing_closer_text, "paired_quotes")],
        )

    @given(
        paragraphs=st.lists(
            st.tuples(
                st.sampled_from((
                    "mid_nested", "two_nested", "three_nested", "end_nested",
                    "continued_end_nested", "continued_end_after_stop",
                    "single_quote_closer", "tagged_pair", "narration",
                )),
                st.sampled_from((
                    "He said to me,", "She whispered to him:", "Clara told us,",
                    "He cried out to me,", "I ran home.", "She laughed.",
                )),
                st.sampled_from(("You must go.", "Come back!", "Wait right here.", "Hold the lamp.")),
                st.sampled_from(("So I left the house.", "Then we walked on.", "Nobody answered him.")),
                st.sampled_from(("he said.", "she replied.", "Ben muttered.")),
                st.booleans(),  # wrap before nested quote
                st.booleans(),  # wrap inside trailing outer speech
            ),
            min_size=1,
            max_size=3,
        ),
    )
    @example(paragraphs=[("mid_nested", "He said to me,", "You must go.", "So I left the house.", "he said.", True, True)])
    @example(paragraphs=[("two_nested", "He said to me,", "You must go.", "So I left the house.", "he said.", True, True)])
    @example(paragraphs=[("continued_end_after_stop", "I ran home.", "Come back!", "Then we walked on.", "he said.", False, False)])
    @example(paragraphs=[("single_quote_closer", "He said to me,", "Come back!", "Then we walked on.", "he said.", False, False)])
    def test_curly_to_straight_keeps_same_speaker_per_letter_with_nested_quotes_wraps_and_tags(
        self, paragraphs
    ):
        pad = "“Good day,” he said.\n\n“And to you,” she said.\n\n" * 4
        parts = []
        rows = []
        for kind, intro, nested, tail, tag, wrap_nested, wrap_tail in paragraphs:
            sep_nested = "\n" if wrap_nested else " "
            tail_words = tail.split(" ", 2)
            wrapped_tail = (
                f"{tail_words[0]} {tail_words[1]}\n{tail_words[2]}"
                if wrap_tail and len(tail_words) == 3 else tail
            )
            if kind == "mid_nested":
                body = f"{intro}{sep_nested}‘{nested}’ {wrapped_tail}"
                parts.append(f"“{body}” {tag}")
                rows.append((body, "ADA"))
                rows.append((tag, "NARRATOR"))
            elif kind in ("two_nested", "three_nested"):
                reps = 2 if kind == "two_nested" else 3
                body = " ".join(f"{intro}{sep_nested}‘{nested}’ {wrapped_tail}" for _ in range(reps))
                parts.append(f"“{body}” {tag}")
                rows.append((body, "ADA"))
                rows.append((tag, "NARRATOR"))
            elif kind == "end_nested":
                # Paragraph-final shared closer without a continuing paragraph requires
                # an introducing lead (`He said, "Come back!"`).
                lead = intro if intro[-1] in ",;:" else "He cried out to me,"
                body = f"{lead}{sep_nested}‘{nested}’"
                parts.append(f"“{body}”")
                rows.append((body, "ADA"))
            elif kind == "continued_end_nested":
                p1 = f"{intro}{sep_nested}‘{nested}’"
                parts.append(f"“{p1}\n\n“{wrapped_tail}”")
                rows.append((p1, "ADA"))
                rows.append((wrapped_tail, "ADA"))
            elif kind == "continued_end_after_stop":
                stop_lead = intro if intro[-1] == "." else "I ran home."
                p1 = f"{stop_lead}{sep_nested}‘{nested}’"
                parts.append(f"“{p1}\n\n“{wrapped_tail}” {tag}")
                rows.append((p1, "ADA"))
                rows.append((wrapped_tail, "ADA"))
                rows.append((tag, "NARRATOR"))
            elif kind == "single_quote_closer":
                p1 = f"'What is ‘Salt’ but a word? All were ‘{nested}’'"
                parts.append(f"“{p1}\n\n“{wrapped_tail}” {tag}")
                rows.append((p1, "ADA"))
                rows.append((wrapped_tail, "ADA"))
                rows.append((tag, "NARRATOR"))
            elif kind == "tagged_pair":
                parts.append(f"“{nested}” {tag} “{wrapped_tail}”")
                rows.append((nested, "ADA"))
                rows.append((tag, "NARRATOR"))
                rows.append((wrapped_tail, "ADA"))
            else:
                parts.append(f"{wrapped_tail} {tag}")
                rows.append((f"{wrapped_tail} {tag}", "NARRATOR"))

        curly = pad + "\n\n".join(parts) + "\n\n" + pad
        straight = curly.translate(str.maketrans("“”‘’", '""""'))

        def letter_flags(source):
            flags = bytearray(len(source))
            for a, b in spoken_spans(source, "paired_quotes"):
                flags[a:b] = b"\1" * (b - a)
            return [flags[i] for i, ch in enumerate(source) if ch.isalnum()]

        self.assertEqual(letter_flags(curly), letter_flags(straight))

        # Also compare who speaks each letter through apply_dialogue_map.
        pad_rows = [("Good day,", "ADA"), ("he said.", "NARRATOR"),
                    ("And to you,", "BEN"), ("she said.", "NARRATOR")] * 4
        all_rows = pad_rows + rows + pad_rows

        def make_entries(source):
            entries = [
                dict(text=txt.translate(str.maketrans("“”‘’", '""""')) if source is straight else txt,
                     type="NARRATOR" if spk == "NARRATOR" else "SPOKEN",
                     speaker=spk)
                for txt, spk in all_rows
            ]
            mapped = apply_dialogue_map(entries, source)["entries"]
            return [
                (ch, row["speaker"])
                for row in mapped
                for ch in row["text"] if ch.isalnum()
            ]

        self.assertEqual(make_entries(curly), make_entries(straight))

    @given(
        lang=st.sampled_from((
            "en", "de", "fr", "es", "it", "pt", "ru",
            "zh", "ja", "ko", "th", "hi", "ar",
        )),
        layout=st.sampled_from(("\n\n", "\n")),
        slip=st.sampled_from(("none", "space_lost", "mark_doubled")),
    )
    @example(lang="zh", layout="\n\n", slip="none")
    @example(lang="ja", layout="\n\n", slip="none")
    @example(lang="en", layout="\n\n", slip="space_lost")
    @example(lang="en", layout="\n\n", slip="mark_doubled")
    def test_multilingual_straight_quotes_and_slips_keep_spoken_letters(
        self, lang, layout, slip
    ):
        # Synthetic templates across all 13 app languages with known ground-truth
        # speeches (independent of any code version). Undamaged text, a lost space
        # after a closer, and a doubled opening mark must keep every spoken letter
        # and every narration letter on the right side.
        templates = {
            "en": {
                "speech_tag": ('"The road is clear," said Clara.{P}"Good news," Tom replied.', ["The road is clear,", "Good news,"]),
                "speech_tag_speech": ('"Open the gate," said Clara, "before the wind rises."', ["Open the gate,", "before the wind rises."]),
                "two_speakers_para": ('"Did you lock it?" asked Clara. Tom nodded. "I checked twice."', ["Did you lock it?", "I checked twice."]),
                "thought_in_marks": ('"I must not be late," she thought. The bell rang. "Faster," she thought.', ["I must not be late,", "Faster,"]),
                "note_mark": ('"The tower fell."[4] The guide paused. "Nobody was hurt."12', ["The tower fell.", "Nobody was hurt."]),
                "dash_around": ('He turned—"Come inside." Then he stopped. "Wait!"—she cried—"Not yet."', ["Come inside.", "Wait!", "Not yet."]),
            },
            "de": {
                "speech_tag": ('"Der Weg ist frei," sagte Clara.{P}"Das ist gut," antwortete Tom.', ["Der Weg ist frei,", "Das ist gut,"]),
                "speech_tag_speech": ('"Öffne das Tor," sagte Clara, "bevor der Wind kommt."', ["Öffne das Tor,", "bevor der Wind kommt."]),
                "two_speakers_para": ('"Ist die Tür zu?" fragte Clara. Tom nickte. "Ich habe sie geprüft."', ["Ist die Tür zu?", "Ich habe sie geprüft."]),
                "thought_in_marks": ('"Nicht zu spät," dachte sie. Die Glocke schlug. "Schneller," dachte sie.', ["Nicht zu spät,", "Schneller,"]),
                "note_mark": ('"Der Turm fiel."[4] Der Führer schwieg. "Niemand wurde verletzt."12', ["Der Turm fiel.", "Niemand wurde verletzt."]),
                "dash_around": ('Er wandte sich um—"Komm herein." Dann schwieg er. "Warte!"—rief sie—"Noch nicht."', ["Komm herein.", "Warte!", "Noch nicht."]),
            },
            "fr": {
                "speech_tag": ('"La route est libre," dit Claire.{P}"Bonne nouvelle," répondit Paul.', ["La route est libre,", "Bonne nouvelle,"]),
                "speech_tag_speech": ('"Ouvre la grille," dit Claire, "avant le vent."', ["Ouvre la grille,", "avant le vent."]),
                "two_speakers_para": ('"Est-ce fermé ?" demanda Claire. Paul acquiesça. "Deux fois."', ["Est-ce fermé ?", "Deux fois."]),
                "thought_in_marks": ('"Pas de retard," pensa-t-elle. La cloche sonna. "Plus vite," se dit-elle.', ["Pas de retard,", "Plus vite,"]),
                "note_mark": ('"La tour tomba."[4] Le guide se tut. "Aucun blessé."12', ["La tour tomba.", "Aucun blessé."]),
                "dash_around": ('Il se tourna—"Entre vite." Puis il s\'arrêta. "Attends !"—cria-t-elle—"Pas encore."', ["Entre vite.", "Attends !", "Pas encore."]),
            },
            "es": {
                "speech_tag": ('"El camino está libre," dijo Clara.{P}"Buena noticia," respondió Luis.', ["El camino está libre,", "Buena noticia,"]),
                "speech_tag_speech": ('"Abre la puerta," dijo Clara, "antes del viento."', ["Abre la puerta,", "antes del viento."]),
                "two_speakers_para": ('"¿Cerraste?" preguntó Clara. Luis asintió. "Dos veces."', ["¿Cerraste?", "Dos veces."]),
                "thought_in_marks": ('"No debo tardar," pensó ella. Sonó la campana. "Deprisa," se dijo.', ["No debo tardar,", "Deprisa,"]),
                "note_mark": ('"La torre cayó."[4] El guía calló. "Nadie sufrió daño."12', ["La torre cayó.", "Nadie sufrió daño."]),
                "dash_around": ('Se volvió—"Entra ahora." Luego paró. "¡Espera!"—gritó ella—"Todavía no."', ["Entra ahora.", "¡Espera!", "Todavía no."]),
            },
            "it": {
                "speech_tag": ('"La strada è libera," disse Chiara.{P}"Ottima notizia," rispose Luca.', ["La strada è libera,", "Ottima notizia,"]),
                "speech_tag_speech": ('"Apri il cancello," disse Chiara, "prima del vento."', ["Apri il cancello,", "prima del vento."]),
                "two_speakers_para": ('"Hai chiuso?" chiese Chiara. Luca annuì. "Due volte."', ["Hai chiuso?", "Due volte."]),
                "thought_in_marks": ('"Non devo tardare," pensò lei. Suonò la campana. "Presto," si disse.', ["Non devo tardare,", "Presto,"]),
                "note_mark": ('"La torre cadde."[4] La guida tacque. "Nessun ferito."12', ["La torre cadde.", "Nessun ferito."]),
                "dash_around": ('Si voltò—"Entra subito." Poi si fermò. "Aspetta!"—gridò lei—"Non ancora."', ["Entra subito.", "Aspetta!", "Non ancora."]),
            },
            "pt": {
                "speech_tag": ('"A estrada está livre," disse Clara.{P}"Boa notícia," respondeu João.', ["A estrada está livre,", "Boa notícia,"]),
                "speech_tag_speech": ('"Abra o portão," disse Clara, "antes do vento."', ["Abra o portão,", "antes do vento."]),
                "two_speakers_para": ('"Você trancou?" perguntou Clara. João assentiu. "Duas vezes."', ["Você trancou?", "Duas vezes."]),
                "thought_in_marks": ('"Não posso atrasar," pensou ela. O sino tocou. "Depressa," disse.', ["Não posso atrasar,", "Depressa,"]),
                "note_mark": ('"A torre caiu."[4] O guia parou. "Ninguém se feriu."12', ["A torre caiu.", "Ninguém se feriu."]),
                "dash_around": ('Ele virou—"Entre já." Depois parou. "Espere!"—gritou ela—"Ainda não."', ["Entre já.", "Espere!", "Ainda não."]),
            },
            "ru": {
                "speech_tag": ('"Дорога свободна," сказала Клара.{P}"Хорошая весть," ответил Пётр.', ["Дорога свободна,", "Хорошая весть,"]),
                "speech_tag_speech": ('"Открой ворота," сказала Клара, "пока нет ветра."', ["Открой ворота,", "пока нет ветра."]),
                "two_speakers_para": ('"Ты запер дверь?" спросила Клара. Пётр кивнул. "Проверил дважды."', ["Ты запер дверь?", "Проверил дважды."]),
                "thought_in_marks": ('"Нельзя опоздать," подумала она. Пробил колокол. "Скорее," подумала она.', ["Нельзя опоздать,", "Скорее,"]),
                "note_mark": ('"Башня рухнула."[4] Проводник замолчал. "Никто не пострадал."12', ["Башня рухнула.", "Никто не пострадал."]),
                "dash_around": ('Он обернулся—"Войди же." Потом замолчал. "Подожди!"—крикнула она—"Рано."', ["Войди же.", "Подожди!", "Рано."]),
            },
            "zh": {
                "speech_tag": ('"前路通畅，"她说。{P}"好消息，"他答道。', ["前路通畅，", "好消息，"]),
                "speech_tag_speech": ('"把门打开，"她说，"趁风还没起来。"', ["把门打开，", "趁风还没起来。"]),
                "two_speakers_para": ('"棚子锁好了吗？"她问道。他慢慢点头。"我查了两遍。"', ["棚子锁好了吗？", "我查了两遍。"]),
                "thought_in_marks": ('"可不能错过渡船，"她心里想着。钟响了。"快走，"她暗暗催自己。', ["可不能错过渡船，", "快走，"]),
                "note_mark": ('"高塔在春天倒了。"[4]向导停下脚步。"没有人受伤。"12', ["高塔在春天倒了。", "没有人受伤。"]),
                "dash_around": ('他转身——"快进来。"然后停住。"等等！"——她喊道——"先别走。"', ["快进来。", "等等！", "先别走。"]),
            },
            "ja": {
                "speech_tag": ('"道は空いている、"と彼女は言った。{P}"よかった、"と彼は答えた。', ["道は空いている、", "よかった、"]),
                "speech_tag_speech": ('"門を開けて、"と彼女は言った。"風が強くなる前に。"', ["門を開けて、", "風が強くなる前に。"]),
                "two_speakers_para": ('"鍵はかけた？"と彼女が尋ねた。彼はうなずいた。"二度確かめたよ。"', ["鍵はかけた？", "二度確かめたよ。"]),
                "thought_in_marks": ('"遅れてはいけない、"と彼女は思った。鐘が鳴った。"急ごう、"と決めた。', ["遅れてはいけない、", "急ごう、"]),
                "note_mark": ('"塔は春に崩れた。"[4]案内人は黙った。"けが人はいなかった。"12', ["塔は春に崩れた。", "けが人はいなかった。"]),
                "dash_around": ('彼は振り向いた――"中に入れ。"そして止まった。"待って！"――彼女が叫んだ――"まだ早い。"', ["中に入れ。", "待って！", "まだ早い。"]),
            },
            "ko": {
                "speech_tag": ('"길이 열렸어," 그녀가 말했다.{P}"다행이네," 그가 대답했다.', ["길이 열렸어,", "다행이네,"]),
                "speech_tag_speech": ('"문을 열어," 그녀가 말했다. "바람이 세지기 전에."', ["문을 열어,", "바람이 세지기 전에."]),
                "two_speakers_para": ('"창고 문 잠갔어?" 그녀가 물었다. 그는 고개를 끄덕였다. "두 번 확인했어."', ["창고 문 잠갔어?", "두 번 확인했어."]),
                "thought_in_marks": ('"배를 놓치면 안 돼," 그녀는 생각했다. 종이 울렸다. "서두르자," 다짐했다.', ["배를 놓치면 안 돼,", "서두르자,"]),
                "note_mark": ('"탑은 봄에 무너졌다."[4] 안내인이 멈췄다. "다친 사람은 없었다."12', ["탑은 봄에 무너졌다.", "다친 사람은 없었다."]),
                "dash_around": ('그가 돌아섰다—"어서 들어와." 그리고 멈췄다. "잠깐!"—그녀가 외쳤다—"아직이야."', ["어서 들어와.", "잠깐!", "아직이야."]),
            },
            "th": {
                "speech_tag": ('"ถนนโล่งแล้ว" เธอพูด{P}"ข่าวดีมาก" เขาตอบ', ["ถนนโล่งแล้ว", "ข่าวดีมาก"]),
                "speech_tag_speech": ('"เปิดประตูเถอะ" เธอพูด "ก่อนที่ลมจะแรงขึ้น"', ["เปิดประตูเถอะ", "ก่อนที่ลมจะแรงขึ้น"]),
                "two_speakers_para": ('"ล็อกประตูแล้วหรือ" เธอถาม เขาพยักหน้า "ตรวจสองรอบแล้ว"', ["ล็อกประตูแล้วหรือ", "ตรวจสองรอบแล้ว"]),
                "thought_in_marks": ('"ต้องไม่พลาดเรือ" เธอคิด ระฆังดังขึ้น "เดินเร็วเข้า" เธอบอกตัวเอง', ["ต้องไม่พลาดเรือ", "เดินเร็วเข้า"]),
                "note_mark": ('"หอคอยพังลง"[4] ผู้นำทางหยุดพูด "ไม่มีใครบาดเจ็บ"12', ["หอคอยพังลง", "ไม่มีใครบาดเจ็บ"]),
                "dash_around": ('เขาหันมา—"เข้ามาเดี๋ยวนี้" แล้วหยุด "เดี๋ยวก่อน!"—เธอร้อง—"ยังไม่ถึงเวลา"', ["เข้ามาเดี๋ยวนี้", "เดี๋ยวก่อน!", "ยังไม่ถึงเวลา"]),
            },
            "hi": {
                "speech_tag": ('"रास्ता साफ है," मीरा ने कहा।{P}"अच्छी बात है," मोहन ने कहा।', ["रास्ता साफ है,", "अच्छी बात है,"]),
                "speech_tag_speech": ('"फाटक खोल दो," मीरा ने कहा, "हवा तेज होने से पहले।"', ["फाटक खोल दो,", "हवा तेज होने से पहले।"]),
                "two_speakers_para": ('"क्या कोठरी बंद की?" मीरा ने पूछा। मोहन ने सिर हिलाया। "दो बार देखा।"', ["क्या कोठरी बंद की?", "दो बार देखा।"]),
                "thought_in_marks": ('"नाव न छूट जाए," उसने सोचा। घंटी बजी। "जल्दी चलो," उसने कहा।', ["नाव न छूट जाए,", "जल्दी चलो,"]),
                "note_mark": ('"मीनार गिर गई।"[4] गाइड रुक गया। "किसी को चोट नहीं आई।"12', ["मीनार गिर गई।", "किसी को चोट नहीं आई।"]),
                "dash_around": ('वह मुड़ा—"अंदर आ जाओ।" फिर रुका। "रुको!"—वह चिल्लाई—"अभी नहीं।"', ["अंदर आ जाओ।", "रुको!", "अभी नहीं।"]),
            },
            "ar": {
                "speech_tag": ('"الطريق مفتوح،" قالت سلمى.{P}"خبر سار،" أجاب طارق.', ["الطريق مفتوح،", "خبر سار،"]),
                "speech_tag_speech": ('"افتح البوابة،" قالت سلمى، "قبل أن تشتد الريح."', ["افتح البوابة،", "قبل أن تشتد الريح."]),
                "two_speakers_para": ('"هل أغلقت المخزن؟" سألت سلمى. أومأ طارق. "تفقدته مرتين."', ["هل أغلقت المخزن؟", "تفقدته مرتين."]),
                "thought_in_marks": ('"لا يجب أن أتأخر،" فكرت. دق الجرس. "أسرعي،" قالت لنفسها.', ["لا يجب أن أتأخر،", "أسرعي،"]),
                "note_mark": ('"سقط البرج في الربيع."[4] صمت الدليل. "لم يصب أحد بأذى."12', ["سقط البرج في الربيع.", "لم يصب أحد بأذى."]),
                "dash_around": ('التفت—"ادخل الآن." ثم توقف. "انتظر!"—صاحت—"ليس بعد."', ["ادخل الآن.", "انتظر!", "ليس بعد."]),
            },
        }
        for shape, (raw_text, expected) in templates[lang].items():
            text = raw_text.replace("{P}", layout)
            if slip == "space_lost":
                # Take out the first space right after a closing quote mark.
                quotes = [idx for idx, ch in enumerate(text) if ch == '"']
                for close_idx in quotes[1::2]:
                    if close_idx + 1 < len(text) and text[close_idx + 1] == " ":
                        text = text[:close_idx + 1] + text[close_idx + 2:]
                        break
            elif slip == "mark_doubled":
                # Double the first opening quote mark.
                first_open = text.index('"')
                text = text[:first_open] + '""' + text[first_open + 1:]

            got = [text[a:b].strip('"') for a, b in spoken_spans(text, "paired_quotes")]
            self.assertEqual(expected, got, f"{lang}/{shape}/{slip}: {text!r}")

    @given(
        subject=st.sampled_from(("他", "她", "罗莎", "妈妈", "马威", "老张")),
        verb=st.sampled_from(("说", "说道", "问", "问道", "答道", "笑道", "低声说", "輕聲說")),
        end=st.sampled_from(("。", "！", "")),
    )
    @example(subject="她", verb="说", end="。")
    @example(subject="罗莎", verb="说", end="。")
    @example(subject="他", verb="问道", end="。")
    def test_chinese_subject_plus_reporting_verb_is_tag_while_modal_adverb_is_not(
        self, subject, verb, end
    ):
        self.assertTrue(is_quote_reporting_tag(f"{subject}{verb}{end}"))
        self.assertFalse(is_quote_reporting_tag(f"明天继续{verb}{end}"))
        self.assertFalse(is_quote_reporting_tag(f"有人{verb}{end}"))
        self.assertFalse(is_quote_reporting_tag(f"我{verb}{end}"))

    @given(
        subject=st.sampled_from(("彼", "彼女", "母", "父", "花子", "太郎", "アリス")),
        particle=st.sampled_from(("は", "が")),
        verb=st.sampled_from(("言った", "答えた", "尋ねた", "聞いた", "叫んだ", "言いました")),
    )
    @example(subject="彼", particle="は", verb="言った")
    @example(subject="母", particle="は", verb="言った")
    def test_japanese_quotative_subject_tag_accepts_third_person_and_rejects_first_person(
        self, subject, particle, verb
    ):
        self.assertTrue(is_quote_reporting_tag(f"と{subject}{particle}{verb}。"))
        self.assertFalse(is_quote_reporting_tag(f"と私たち{particle}{verb}。"))
        self.assertFalse(is_quote_reporting_tag(f"と{subject}{particle}そうは{verb}。"))


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        expected = {
            "InvariantTests.test_spans_stay_inside_the_source_in_order_and_disjoint",
            "InvariantTests.test_analyzer_regions_and_repairs_stay_inside_the_source",
            "InvariantTests.test_corroborated_multiword_and_numbered_printed_labels_are_recognized",
            "InvariantTests.test_stray_breadcrumb_guillemet_does_not_flip_ellipsis_or_punct_reply",
            "InvariantTests.test_hard_wrapped_spaced_cjk_straight_quotes_never_swap_speech_and_narration",
            "InvariantTests.test_nested_straight_quote_at_end_and_missing_closer_keep_later_speech",
            "InvariantTests.test_curly_to_straight_keeps_same_speaker_per_letter_with_nested_quotes_wraps_and_tags",
            "InvariantTests.test_multilingual_straight_quotes_and_slips_keep_spoken_letters",
            "InvariantTests.test_chinese_subject_plus_reporting_verb_is_tag_while_modal_adverb_is_not",
            "InvariantTests.test_japanese_quotative_subject_tag_accepts_third_person_and_rejects_first_person",
            "WellFormedDialogueTests.test_the_two_functions_agree_which_text_is_spoken",
            "WellFormedDialogueTests.test_a_single_newline_is_a_soft_wrap",
        }
        for convention in PAIRED:
            expected.add(f"_WELL_FORMED_CONVENTION_PROPERTIES[{convention!r}]")
            expected.add(f"_INCH_MARK_CONVENTION_PROPERTIES[{convention!r}]")
        self.assertEqual(expected, set(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
