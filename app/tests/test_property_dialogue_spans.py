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
import itertools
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


StraightPage = namedtuple("StraightPage", "shapes line_break picks place")

# language -> three speeches, two tags, two narrations, a lead, comma, stop, question mark, space between sentences
_STRAIGHT_WORDS = {
    "en": ("We should leave now|The boat is ready|Nobody was hurt", "said Clara|he whispered",
           "The wind rose|He sat down", "Tom said", ", . ? _"),
    "de": ("Wir sollten gehen|Das Boot ist bereit|Niemand wurde verletzt", "sagte Clara|flüsterte er",
           "Der Wind wurde stärker|Er setzte sich", "Tom sagte", ", . ? _"),
    "fr": ("Nous devons partir|Le bateau est prêt|Personne ne parle", "dit Claire|murmura-t-il",
           "Le vent se leva|Il s'assit", "Paul dit", ", . ? _"),
    "es": ("Tenemos que irnos|El barco está listo|¿Nadie lo sabe", "dijo Clara|susurró él",
           "Se levantó el viento|Se sentó", "Luis dijo", ", . ? _"),
    "it": ("Dobbiamo andare|La barca è pronta|Nessuno lo sa", "disse Chiara|sussurrò lui",
           "Si alzò il vento|Si sedette", "Luca disse", ", . ? _"),
    "pt": ("Temos de ir|O barco está pronto|Ninguém sabe", "disse Clara|sussurrou ele",
           "O vento aumentou|Ele sentou-se", "João disse", ", . ? _"),
    "ru": ("Нам пора идти|Лодка готова|Никто не знает", "сказала Клара|прошептал он",
           "Поднялся ветер|Он сел", "Пётр сказал", ", . ? _"),
    "zh": ("我们该走了|船准备好了|没有人受伤", "她说|李雷低声问", "风起来了|他坐下来", "他说", "， 。 ？ "),
    "ja": ("もう行かなければ|船の用意ができた|誰も知らない", "と彼女は言った|と彼が尋ねた",
           "風が強くなった|彼は座った", "彼は言った", "、 。 ？ "),
    "ko": ("이제 가야 해|배가 준비됐어|아무도 몰라", "그녀가 말했다|그가 속삭였다",
           "바람이 불었다|그는 앉았다", "철수가 말했다", ", . ? _"),
    "th": ("เราต้องไปแล้ว|เรือพร้อมแล้ว|ไม่มีใครบาดเจ็บ", "เธอพูด|เขากระซิบ",
           "ลมแรงขึ้น|เขานั่งลง", "เขาพูด", "   _"),
    "hi": ("हमें चलना चाहिए|नाव तैयार है|किसी को पता नहीं", "मीरा ने कहा|वह बोला",
           "हवा तेज हुई|वह बैठ गया", "मोहन ने कहा", ", । ? _"),
    "ar": ("علينا أن نرحل|القارب جاهز|لا أحد يعرف", "قالت سلمى|همس طارق",
           "اشتدت الريح|جلس على الأرض", "قال طارق", "، . ؟ _"),
}
# `<` and `>` stand for the marks of a speech, `|` for the mark of its next paragraph.
_STRAIGHT_SHAPES = {
    "alone": "<{a}{stop}>",
    "speech_tag": "<{a}{comma}>{gap}{tag}{stop}",
    "tag_between": "<{a}{comma}>{gap}{tag}{comma}{gap}<{b}{stop}>",
    "narration_between": "<{a}{ask}>{gap}{tag}{stop}{gap}{told}{stop}{gap}<{b}{stop}>",
    "tag_first": "{lead}{comma}{gap}<{a}{stop}>{gap}{told}{stop}",
    "dash_before": "{told}—<{a}{stop}>{gap}{told}{stop}",
    "dash_around_tag": "<{a}{comma}>—{tag}—<{b}{stop}>",
    "dash_around_narration": "<{a}>—{told}—<{b}{stop}>",
    "note": "<{a}{stop}>[4]{gap}{told}{stop}{gap}<{b}{ask}>12",
    "ellipsis": "<...{a}…>{gap}{tag}{stop}",
    "runs_on": "<{a}{stop}{line_break}|{b}{stop}>{gap}{tag}{stop}",
}


@st.composite
def straight_page(draw, line_breaks=("\n\n", "\n")):
    """One to four paragraphs of dialogue in straight marks, and the place for a slip in the first."""
    shapes = draw(st.lists(st.sampled_from(sorted(_STRAIGHT_SHAPES)), min_size=1, max_size=4))
    return StraightPage(tuple(shapes), draw(st.sampled_from(line_breaks)),
                        tuple(draw(st.permutations((0, 1, 2)))), draw(st.integers(0, 11)))


def build_straight_page(page, lang, slip=None):
    """-> text, a flag per character (is it spoken?) and the paragraph of each character."""
    speeches, tags, told, lead, marks = _STRAIGHT_WORDS[lang]
    comma, stop, ask, gap = (mark.replace("_", " ") for mark in marks.split(" "))
    a, b = (speeches.split("|")[pick] for pick in page.picks[:2])
    text, spoken, paragraph = [], [], []
    for number, shape in enumerate(page.shapes):
        part = _STRAIGHT_SHAPES[shape].format(
            a=a, b=b, tag=tags.split("|")[(page.picks[2] + number) % 2],
            told=told.split("|")[(page.picks[1] + number) % 2],
            lead=lead, comma=comma, stop=stop, ask=ask, gap=gap, line_break=page.line_break)
        at = [i for i, char in enumerate(part) if char in "<>|"]
        if slip == "space lost":
            at = [i for i in at if part[i] == ">" and part[i + 1:i + 2] == " " or i and part[i - 1:i + 1] == " <"]
        slip_at = at[page.place % len(at)] if at and slip and not number else -1
        inside = False
        text += page.line_break if number else ""
        spoken += [False] * (len(text) - len(spoken))
        for i, char in enumerate(part):
            inside = char != ">" and (inside or char == "<")
            piece = '"' if char in "<>|" else char
            if i == slip_at and slip != "space lost":
                piece = {"mark lost": "", "mark doubled": '""',
                         "space added": ' "' if char == ">" else '" '}[slip]
            elif slip == "space lost" and i == slip_at + (1 if part[slip_at] == ">" else -1) and slip_at >= 0:
                piece = ""
            text += piece
            spoken += [inside] * len(piece)
        paragraph += [number] * (len(text) - len(paragraph))
    return "".join(text), spoken, paragraph


def misread_letters(text, spoken):
    """-> the places of the letters that `spoken_spans` puts on the wrong side."""
    found = [False] * len(text)
    for start, end in spoken_spans(text, "paired_quotes"):
        found[start:end] = [True] * (end - start)
    return [at for at, char in enumerate(text) if char.isalnum() and found[at] != spoken[at]]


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

    @given(page=straight_page())
    @example(page=StraightPage(("speech_tag", "tag_between", "note"), "\n\n", (0, 1, 2), 0))
    def test_undamaged_straight_quotes_keep_every_letter_in_all_app_languages(self, page):
        for lang in _STRAIGHT_WORDS:
            text, spoken, _paragraph = build_straight_page(page, lang)
            self.assertEqual([], misread_letters(text, spoken), f"{lang}: {text!r}")

    @given(page=straight_page(), width=st.integers(20, 40))
    @example(page=StraightPage(("alone", "speech_tag"), "\n", (0, 1, 2), 0), width=22)
    def test_lines_of_one_width_keep_every_letter_in_chinese_and_japanese(self, page, width):
        if "runs_on" in page.shapes:
            # A known limit: a full last line and a line inside a speech look alike.
            page = page._replace(line_break="\n\n")
        for lang in ("zh", "ja"):
            text, spoken, _paragraph = build_straight_page(page, lang)
            told = _STRAIGHT_WORDS[lang][2].replace("|", "") * 10 + _STRAIGHT_WORDS[lang][4][2]
            text, spoken = told + page.line_break + text, [False] * len(told + page.line_break) + spoken
            cut, flags, column = [], [], 0
            for char, inside in zip(text, spoken, strict=True):
                column = 0 if char == "\n" else column + 1
                if column > width:
                    cut += "\n"
                    flags += [inside]
                    column = 1
                cut += char
                flags += [inside]
            self.assertEqual([], misread_letters("".join(cut), flags), f"{lang}: {''.join(cut)!r}")

    # Where every paragraph is one line, a slip can also change the next line.
    @given(page=straight_page(line_breaks=("\n\n",)))
    @example(page=StraightPage(("speech_tag", "alone"), "\n\n", (0, 1, 2), 1))
    def test_one_slip_beside_a_straight_quote_costs_no_letter(self, page):
        for lang, slip in itertools.product(_STRAIGHT_WORDS, ("space lost", "space added", "mark doubled")):
            if slip == "mark doubled" and page.shapes[0] == "runs_on":
                # A known limit: two marks at the start of the second paragraph
                # can also open a quotation inside the speech.
                continue
            text, spoken, _paragraph = build_straight_page(page, lang, slip)
            self.assertEqual([], misread_letters(text, spoken), f"{lang}/{slip}: {text!r}")

    @given(page=straight_page(line_breaks=("\n\n",)))
    def test_a_lost_straight_quote_costs_no_letter_in_another_paragraph(self, page):
        for lang in _STRAIGHT_WORDS:
            text, spoken, paragraph = build_straight_page(page, lang, "mark lost")
            misread = [at for at in misread_letters(text, spoken) if paragraph[at]]
            self.assertEqual([], misread, f"{lang}: {text!r}")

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
            "InvariantTests.test_undamaged_straight_quotes_keep_every_letter_in_all_app_languages",
            "InvariantTests.test_lines_of_one_width_keep_every_letter_in_chinese_and_japanese",
            "InvariantTests.test_one_slip_beside_a_straight_quote_costs_no_letter",
            "InvariantTests.test_a_lost_straight_quote_costs_no_letter_in_another_paragraph",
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
