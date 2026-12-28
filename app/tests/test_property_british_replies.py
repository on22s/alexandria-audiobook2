"""Property tests for replies to British text: ‘…’ or '…' speech with apostrophes of its own (#3784, #3786, #2928).

Each case is a text that the test builds together with its right rows.

- The right rows pass, with the quote marks kept or left out, whatever stands in the paragraphs beside them.
- They are saved with every letter and apostrophe.
- The same rows in another spelling, which nobody hears, pass too: typed or curly apostrophes, `--` for `—`, `...` for `…`,
  and the marks of a quotation inside a speech left out or typed another way. Where the marks alone do not settle the
  chunk, the text of the book is saved.
- A comma or a full stop right behind the closing mark (`‘Go home’, he said.`) may be left out or stand in the speech.
- Where the marks show the speech, rows with a moved border, a lost apostrophe or a swapped role are refused or repaired.

Known limits, which the texts leave out: a speech whose last word ends in an apostrophe right before the closing mark
without punctuation (`‘It is the boys’ he said.`), a speech without a tag, which the narrator may read by main's rule, and
an apostrophe that automatic quotes turned right behind another one (`the boys’ ‘em`).

The text is invented; no book text is used.
"""
import contextlib
import io
import re
import unittest
from unittest.mock import patch

from hypothesis import assume, example, given, strategies as st

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests import hypothesis_profile  # noqa: F401  (loads the bounded profile)
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

WORDS = ("Mara", "went", "to", "the boys’", "the Smiths’", "goin’", "’em", "o’", "it’s", "late", "home", "the _Tern_’s")
sentences = st.lists(st.sampled_from(WORDS), min_size=2, max_size=5).map(lambda words: "Now " + " ".join(words) + " again")
tags = st.sampled_from(("said Mara.", "asked Idris.", "said the old man, and he sat down."))
ASIDES = ((",’ said Mara, ‘", ",", "said Mara,"), ("’—she looked at Idris—‘", "", "—she looked at Idris—"),
          ("’ — she looked up — ‘", "", "— she looked up —"), (".’ Mara looked up. ‘", ".", "Mara looked up."))
NARRATION = ("The tide came in.", "The boys’ boat was old.", "He sat on the boys’ wall. It was late.",
             "He gave ’em the boat. She sat.", "The _Tern_'s crew sat.", "Smith & Co.'s boat was old.", "Mr. B—'s boat sank.", "He rang on the 'phone. It was late.")


@st.composite
def told_speeches(draw):
    """-> (text, rows) of one speech with a tag, over one to three paragraphs"""
    ends = st.sampled_from((".", "!", " goin’", " to the Smiths’", " at the end o’", " “Go home.”"))
    parts = draw(st.lists(st.tuples(sentences, ends).map("".join), max_size=2))
    parts.append(draw(sentences) + draw(st.sampled_from((",", "!", "?"))))
    tag = draw(tags)
    return "\n\n".join("‘" + part for part in parts) + f"’ {tag}", [*(("SPOKEN", part) for part in parts), ("NARRATOR", tag)]


@st.composite
def interrupted_speeches(draw):
    marks, end, told = draw(st.sampled_from(ASIDES))
    first, last = draw(sentences), draw(st.sampled_from(("and nobody came home.", "never came home!", "I said “no” and left.")))
    return f"‘{first}{marks}{last}’", [("SPOKEN", first + end), ("NARRATOR", told), ("SPOKEN", last)]


@st.composite
def continued_speeches(draw):
    """-> (text, rows) of a speech whose middle paragraph holds a tag and then opens a second speech"""
    return get_continued(*(draw(sentences) for _ in range(4)), draw(st.sampled_from(("he went on.", "said Mara."))))


narration = st.sampled_from(NARRATION).map(lambda text: (text, [("NARRATOR", text)]))
mentions = st.sampled_from(("The ‘Swallow’ was an old boat.", "It was the ‘Swallow’—an old boat.")).map(
    lambda text: (text, [("NARRATOR", text)]))


def get_continued(first, second, third, last="Now Mara again", tag="he went on."):
    """-> (text, rows) of a speech over three paragraphs, with a tag in the second"""
    return (f"‘{first}.\n\n‘{second},’ {tag} ‘{third}.\n\n‘{last}.’",
            [("SPOKEN", first + "."), ("SPOKEN", second + ","), ("NARRATOR", tag), ("SPOKEN", third + "."), ("SPOKEN", last + ".")])


# With `’em` turned round, each of these was refused, or the name of the boat was split off as speech (#4250).
TOLD = ("‘Now Mara went home,’ said Mara.", [("SPOKEN", "Now Mara went home,"), ("NARRATOR", "said Mara.")])
SWALLOW = ("The ‘Swallow’ was an old boat.", [("NARRATOR", "The ‘Swallow’ was an old boat.")])


def run_step1(cases, rows, spell=str, spell_reply=None):
    """-> the saved [(role, text)], or None where Step 1 refuses the rows"""
    chunk, rows = spell("\n\n".join(text for text, _ in cases)), spell_rows(rows, spell_reply or spell)
    sent = {}
    with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=lambda *args, **kwargs: sent.update(kwargs)), \
            contextlib.redirect_stdout(io.StringIO()):
        worker.segment_chunk(None, "stub", chunk, LLMGenParams(segmentation="auto"),
                             quote_analysis=next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True)))
        saved = sent["transform_entries"]([{"type": role, "text": text} for role, text in rows])["entries"]
        return [(row["type"], row["text"]) for row in saved] if sent["validate_entries"](saved)["passed"] else None


def straighten(text):
    return text.replace("‘", "'").replace("’", "'")


def turn(text):
    """-> `text` as automatic quotes leave it, with an opening mark for the dropped letters of `’em`"""
    return re.sub(r"(?<!’ )’em", "‘em", text)


def spell_rows(rows, spell):
    return [(role, spell(text)) for role, text in rows]


spells = st.sampled_from((str, straighten, turn))


# A mark inside a speech, as typed by a model. The marks at the start or the end of a row can look like the outer ones.
INNER_MARKS = (lambda text: text, lambda text: re.sub("[“”]", "", text), lambda text: re.sub("[“”]", '"', text),
               lambda text: re.sub(r"(?<=\w )[“”](?=\w)|(?<=[^\W_][.,!?])[“”](?= )", "'", text))
APOSTROPHES = (lambda text: text, straighten, lambda text: re.sub("['‘]", "’", text))
DASHES = ("—", "--", "–", " — ")
DOTS = ("…", "...", ". . .")


@st.composite
def respellings(draw):
    """-> a function that writes a row as a model may write it, where nobody hears a difference"""
    inner, apostrophes = draw(st.sampled_from(INNER_MARKS)), draw(st.sampled_from(APOSTROPHES))
    dash, dots = draw(st.sampled_from(DASHES)), draw(st.sampled_from(DOTS))
    return lambda text: re.sub(r"\.\.\.|…", dots, re.sub(" ?(?:—|--) ?", dash, inner(apostrophes(text)))).strip()


def get_rows(cases):
    return [row for _, rows in cases for row in rows]


class BritishReplyPropertyTests(unittest.TestCase):
    @given(st.lists(st.one_of(told_speeches(), interrupted_speeches(), continued_speeches(), narration, mentions), min_size=1, max_size=7), spells)
    @example([TOLD, SWALLOW, get_continued("Now Mara again", "Now Mara ’em again", "Now Mara the boys’ again")], turn)
    @example([SWALLOW, get_continued("Now Mara again", "Now Mara ’em again", "Now Mara the boys’ again"), SWALLOW], turn)
    def test_right_rows_pass_and_are_saved_whole(self, cases, spell):
        rows = get_rows(cases)
        self.assertEqual(spell_rows(rows, spell), run_step1(cases, rows, spell))

    @given(st.lists(st.one_of(told_speeches(), interrupted_speeches(), continued_speeches(), narration), min_size=1, max_size=5),
           spells, respellings())
    @example([("‘I don’t know the boys’ names,’ said Mara.", [("SPOKEN", "I don’t know the boys’ names,"), ("NARRATOR", "said Mara.")])],
             str, straighten)
    @example([("‘He said “run” to me—’ said Mara.", [("SPOKEN", "He said “run” to me—"), ("NARRATOR", "said Mara.")])],
             str, lambda text: re.sub("[“”]", "", text).replace("—", "--"))
    @example([("‘Well… the boys’ boat is gone,’ said Mara.", [("SPOKEN", "Well… the boys’ boat is gone,"), ("NARRATOR", "said Mara.")])],
             str, lambda text: text.replace("…", "..."))
    @example([TOLD, get_continued("Now Mara the boys’ again", "Now ’em the boys’ Mara ’em again", "Now the boys’ the boys’ again")],
             turn, straighten)
    @example([TOLD, TOLD, get_continued("Now Mara the boys’ again", "Now ’em ’em the boys’ again", "Now the boys’ the boys’ again")],
             turn, str)
    def test_right_rows_in_another_spelling_save_the_text_of_the_book(self, cases, spell, respell):
        rows = spell_rows(get_rows(cases), spell)
        reply = spell_rows(rows, respell)
        saved = run_step1(cases, reply, spell, str)
        # Where the marks settle the whole chunk, the rows are saved as the model wrote them.
        chunk = spell("\n\n".join(text for text, _ in cases))
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
        self.assertIn(saved, [rows] if analysis.get("auto_quote_spans") else [rows, reply])

    @given(st.lists(st.one_of(told_speeches(), narration), max_size=2), sentences,
           st.sampled_from(((",", "said Mara."), (".", "She sat down."), (";", "then he sat down."))), st.booleans(), spells)
    @example([], "Now the boys’ boat is gone", (",", "said Mara."), False, str)
    def test_a_sign_behind_the_closing_mark_may_be_left_out_or_moved_into_the_speech(self, before, said, end, moved, spell):
        sign, told = end
        cases = [*before, (f"‘{said}’{sign} {told}", [("SPOKEN", said), ("NARRATOR", told)])]
        rows = get_rows(cases)
        reply = [*rows[:-2], ("SPOKEN", said + sign * moved), rows[-1]]
        self.assertIn(run_step1(cases, reply, spell), [spell_rows(rows, spell), spell_rows(reply, spell)])

    @given(told_speeches(), spells)
    def test_kept_marks_are_taken_off_and_no_apostrophe_is(self, case, spell):
        text, rows = case
        kept = [(role, "‘" + part if role == "SPOKEN" else part) for role, part in rows]
        kept[-2] = "SPOKEN", kept[-2][1] + "’"
        self.assertEqual(spell_rows(rows, spell), run_step1([case], kept, spell), text)

    @given(st.lists(st.one_of(told_speeches(), narration), max_size=2), told_speeches(), st.data())
    def test_wrong_rows_are_never_saved_where_the_marks_show_the_speech(self, before, case, data):
        text, right = case
        index = data.draw(st.integers(0, len(right) - 1), label="row")
        role, part = right[index]
        rows, change = list(right), data.draw(st.sampled_from(("role", "border", "apostrophe")), label="change")
        if change == "role":
            rows[index] = "NARRATOR" if role == "SPOKEN" else "SPOKEN", part
        elif change == "border":
            words = part.split(" ")
            cut = data.draw(st.integers(1, len(words) - 1), label="cut")
            rows[index:index + 1] = [(role, " ".join(words[:cut])), ("NARRATOR" if role == "SPOKEN" else "SPOKEN", " ".join(words[cut:]))]
        else:
            # The last mark of a paragraph can also be the closer (`‘We were goin’`), so the reply may leave it out.
            marks = [at for at, char in enumerate(part[:-1]) if char == "’"]
            assume(marks)
            at = data.draw(st.sampled_from(marks), label="mark")
            rows[index] = role, part[:at] + part[at + 1:]
        spell = data.draw(spells, label="spell")
        cases = [*before, case]
        whole = get_rows(cases)
        saved = run_step1(cases, get_rows(before) + rows, spell)
        if saved is not None:
            self.assertEqual(spell_rows(whole, spell), saved, (text, rows))


if __name__ == "__main__":
    unittest.main()
