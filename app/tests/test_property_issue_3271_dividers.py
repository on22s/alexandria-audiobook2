"""Property tests for Step 1 scene-divider reconciliation (#3271). Synthetic text only."""
import copy
import unittest

from hypothesis import assume, example, given, strategies as st

import pass_quality as pq
from tests import hypothesis_profile  # noqa: F401 - register and load the bounded CI profile
from tests.test_issue_3271_divider_rewrites import _get_pauses, _narrate


_SAFE_WORDS = st.sampled_from((
    "Alice", "Bob", "Mara", "walked", "opened", "closed", "quietly",
    "slowly", "through", "window", "door", "garden", "lantern", "bridge",
))
_SENTENCE = st.lists(_SAFE_WORDS, min_size=4, max_size=8).map(lambda ws: " ".join(ws) + ".")

_SOURCE_DIVIDERS = st.sampled_from((
    "***", "* * *", "＊ ＊ ＊", "_", "__", "___", "_ _ _",
    "〇 〇 〇", "〇〇〇", "〇\u3000〇\u3000〇", "---", "◇", "◆", "⁂", "[──✦──]", "(* * *)",
))
_REWRITE_DIVIDERS = st.sampled_from((
    None, "***", "**_", "* * *", "_", "__", "___", "____",
    r"\_", r"\_\_", "-", "--", "---", "—", "〇 〇 〇", "〇〇〇", "○ ○ ○", "◇", "◆",
))
_SIGNS_BEHIND = st.sampled_from((".", " ?", "\u00a0!", "“.", "« .", "”", "…", " …", " —", ".)", ". . .", "’."))
_SIGNS_AHEAD = st.sampled_from(("", "(", "¿", "…", "— ", "'", "„", "»", "[", "*"))
_QUOTE_PAIRS = st.sampled_from((("“", "”"), ('"', '"'), ("‘", "’"), ("「", "」"), ("«", "»")))
_CENSORED_BLANKS = st.sampled_from(("___", "______", "________"))
_BAD_CENSORED_EDITS = st.sampled_from((None, "---", "_______", r"\_\_\_\_\_\_"))
# A divider that Step 1 counts as words, and what the reply types for the ornament beside it. The voice pauses at "___",
# so a respelled ornament can stand for it as well. Only the numeral gets one.
_DROPPED_TEXT_DIVIDERS = st.one_of(
    st.tuples(st.sampled_from(("〇 〇 〇", "〇〇〇")), st.sampled_from((None, "***", "■"))),
    st.tuples(st.sampled_from(("___", "__")), st.none()))
_LITERALS = st.lists(st.sampled_from(("©", "®", "✓", "°", "☎", "👍🏻", "👩‍🚀", "➡️")), min_size=1, max_size=3)


class DividerPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(found)
        for name, configured in found.items():
            self.assertIs(configured, hypothesis_profile.ACTIVE_SETTINGS, name)

    @given(first=_SENTENCE, second=_SENTENCE, last=_SENTENCE,
           moved=st.sampled_from(("* * *.", "👍🏻", "🌲 🌲 🌲")),
           gap=st.sampled_from(("\n", "\n\n", "\n  \n")))
    @example(first="Mara walked through the garden.", second="Bob closed the door.", last="Mara opened the window.",
             moved="* * *.", gap="\n\n")
    def test_a_standalone_pause_at_a_new_gap_blocks_another_insertion(self, first, second, last, moved, gap):
        source = "\n\n".join((first, "***", second, last))
        reply = [{"type": "NARRATOR", "text": gap.join((first, second, moved, last))}]
        self.assertIs(reply, pq.get_divider_reconciled_rows(source, reply))

    @given(first=_SENTENCE, second=_SENTENCE, source_div=_SOURCE_DIVIDERS, edit=_REWRITE_DIVIDERS,
           with_system=st.booleans())
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="***", edit="**_", with_system=False)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="***", edit="**_", with_system=True)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="***", edit="〇", with_system=False)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="[──✦──]", edit=None, with_system=True)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="__", edit=None, with_system=True)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="__", edit=r"\_\_", with_system=True)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="__", edit="___", with_system=False)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="__", edit="---", with_system=True)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="〇 〇 〇", edit=None, with_system=True)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             source_div="〇 〇 〇", edit="〇〇〇", with_system=True)
    def test_any_divider_rewrite_or_drop_at_source_divider_passes_without_mutating(
            self, first, second, source_div, edit, with_system):
        if with_system:
            source = f"{first}\n\n[Quest log updated.]\n\n{source_div}\n\n{second}"
            prefix = [{"type": "NARRATOR", "text": first},
                      {"type": "SYSTEM", "text": "[Quest log updated.]"}]
        else:
            source = f"{first}\n\n{source_div}\n\n{second}"
            prefix = [{"type": "NARRATOR", "text": first}]
        mid = [] if edit is None else [{"type": "NARRATOR", "text": edit}]
        rows = [*prefix, *mid, {"type": "NARRATOR", "text": second}]
        snapshot = copy.deepcopy(rows)
        report = pq.validate_segment_quality(source, rows, model_system=with_system)
        saved = pq.get_book_spelled_rows(source, rows, {})
        self.assertEqual([*prefix, {"type": "NARRATOR", "text": source_div}, rows[-1]], saved)
        self.assertEqual(rows, snapshot)
        self.assertTrue(report["passed"], report["findings"])

    @given(first=_SENTENCE, second=_SENTENCE, behind=_SIGNS_BEHIND, ahead=_SIGNS_AHEAD,
           source_div=_SOURCE_DIVIDERS, gap=st.sampled_from(("", " ", "\n")))
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             behind=" ?", ahead="", source_div="***", gap=" ")
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             behind="“.", ahead="", source_div="***", gap=" ")
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             behind=".", ahead="¿", source_div="***", gap="")
    def test_a_dropped_divider_comes_back_between_the_signs_of_the_book(
            self, first, second, behind, ahead, source_div, gap):
        first, second = first[:-1] + behind, ahead + second
        row = {"type": "NARRATOR", "text": first + gap + second}
        saved = pq.get_divider_reconciled_rows(f"{first}\n\n{source_div}\n\n{second}", [row])
        self.assertEqual([first, source_div, second],
                         [line for new in saved for line in new["text"].splitlines() if line])

    @given(before=_LITERALS, after=_LITERALS, edit=_REWRITE_DIVIDERS,
           marks=st.sampled_from((("?!", "!?"), ("…?", "...?"), ("?", "???"), ("？", "?"), ("❤️", "❤️"))),
           glue=st.sampled_from(("", " ", "\n", "\n\n")))
    @example(before=["°", "°"], after=["✓"], edit="**", marks=("?!", "!?"), glue="")
    @example(before=["👩‍🚀"], after=["©", "®"], edit=None, marks=("❤️", "❤️"), glue=" ")
    def test_literal_runs_keep_their_order_around_one_break(self, before, after, edit, marks, glue):
        printed, typed = marks
        source = "\n\n".join(["Rain fell" + printed, *before, "***", *after, "Snow fell."])
        signs = glue.join([*before, *([edit] if edit else []), *after])
        row = {"type": "NARRATOR", "text": f"Rain fell{typed} {signs} Snow fell."}
        saved = pq.get_divider_reconciled_rows(source, [row])
        lines = [line for item in saved for line in item["text"].splitlines() if line.strip()]
        self.assertEqual(["Rain fell" + typed, *before, "***", *after, "Snow fell."], lines)
        self.assertEqual(saved, pq.get_divider_reconciled_rows(source, saved))

    @given(breaks=st.lists(_SOURCE_DIVIDERS, min_size=1, max_size=3), edits=st.lists(_REWRITE_DIVIDERS, min_size=3, max_size=3),
           spaces=st.lists(st.sampled_from(("", " ", "   ", "\u3000" * 4, "\t" * 9)), min_size=4, max_size=4))
    @example(breaks=["***", "---"], edits=["***", "---", None], spaces=[" " * 8] * 4)
    def test_a_run_of_dividers_never_costs_a_letter_of_the_story(self, breaks, edits, spaces):
        source = "\n\n".join(["Rain fell.", *breaks, "Snow fell."])
        typed = [edit + space for edit, space in zip(edits, spaces, strict=False) if edit][:len(breaks)]
        row = {"type": "NARRATOR", "text": "\n".join(["Rain fell." + spaces[-1], *typed, "Snow fell."])}
        saved = pq.get_divider_reconciled_rows(source, [row])
        self.assertEqual(["Rain fell.", *breaks, "Snow fell."],
                         [line for new in saved for line in new["text"].splitlines() if line])

    @given(sentences=st.lists(st.tuples(_SENTENCE, st.booleans()), min_size=3, max_size=6), printed=st.integers(1, 5),
           moved=st.integers(0, 5), glyph=st.sampled_from(("***", "* * *", "■", "◆")),
           place=st.sampled_from(("{sign}\n\n{text}", "{text}\n\n{sign}", "{sign} {text}", "{text} {sign}")))
    @example(sentences=[("Rain fell.", False), ("Snow covered the pier.", False), ("Run now!", True)],
             printed=1, moved=2, glyph="***", place="{text}\n\n{sign}")
    @example(sentences=[("Rain fell.", False), ("Snow covered the pier.", False), ("The wind blew.", False)],
             printed=1, moved=1, glyph="■", place="{text} {sign}")
    def test_a_divider_at_another_sentence_is_never_doubled(self, sentences, printed, moved, glyph, place):
        printed, moved = printed % len(sentences), moved % len(sentences)
        assume(moved + (not place.startswith("{sign}")) != printed)
        lines = [f"“{text}”" if spoken else text for text, spoken in sentences]
        source = "\n\n".join([*lines[:printed], "***", *lines[printed:]])
        rows = [{"type": "SPOKEN" if spoken else "NARRATOR", "text": text} for text, spoken in sentences]
        rows[moved]["text"] = place.format(sign=glyph, text=rows[moved]["text"])
        self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))

    @given(first=_SENTENCE, second=_SENTENCE, last=_SENTENCE, dropped_and_typed=_DROPPED_TEXT_DIVIDERS,
           kept=st.sampled_from(("***", "* * *", "■", "◆", "⁂")), moved=st.sampled_from(("***", "■", "…")),
           glue=st.sampled_from((None, " ", "\n\n")))
    @example(first="Rain fell.", second="Snow covered the pier.", last="The wind blew.", dropped_and_typed=("〇 〇 〇", None),
             kept="◆", moved="***", glue=None)
    @example(first="Rain fell.", second="Snow covered the pier.", last="The wind blew.", dropped_and_typed=("___", None),
             kept="◆", moved="…", glue="\n\n")
    def test_a_dropped_text_divider_never_costs_the_ornament_behind_it(
            self, first, second, last, dropped_and_typed, kept, moved, glue):
        dropped, typed = dropped_and_typed
        assume(glue != " " or (typed or kept) != "⁂")  # The voice skips "⁂" inside a sentence.
        source = "\n\n".join((first, dropped, kept, second, last))
        around = (first, typed or kept, second)
        reply = [{"type": "NARRATOR", "text": text}
                 for text in (*((glue.join(around),) if glue else around), moved, last)]
        saved = pq.get_divider_reconciled_rows(source, reply)
        self.assertEqual([first, dropped, kept, second, moved, last],
                         [line for row in saved for line in row["text"].splitlines() if line])
        self.assertEqual(saved, pq.get_divider_reconciled_rows(source, saved))

    @given(first=_SENTENCE, second=_SENTENCE, last=_SENTENCE, moved=st.sampled_from(("***", "■", "…")),
           run=st.lists(st.sampled_from(("〇 〇 〇", "[◆]", "[***]", "[⁂]")), min_size=2, max_size=4),
           layout=st.sampled_from(("{} {}|{}", "{} {} {}", "{}|{} {}", "*** {} {} {} [◆]")))
    @example(first="Rain fell.", second="Snow covered the pier.", last="The wind blew.", moved="***",
             run=["〇 〇 〇", "[◆]"], layout="{} {}|{}")
    @example(first="Rain fell.", second="Snow covered the pier.", last="The wind blew.", moved="***",
             run=["〇 〇 〇", "[◆]"], layout="*** {} {} {} [◆]")
    def test_dividers_on_one_line_never_get_a_second_line_beside_a_moved_pause(
            self, first, second, last, moved, run, layout):
        line = " ".join(run)
        assume("[" in line and "〇 〇 〇 〇" not in line)  # Two numerals on one line read as a single one.
        reply = [{"type": "NARRATOR", "text": text} for text in (*layout.format(first, line, second).split("|"), moved, last)]
        saved = pq.get_divider_reconciled_rows("\n\n".join((first, *run, second, last)), reply)
        self.assertEqual(1, sum(line in part for row in saved for part in row["text"].splitlines()))
        self.assertEqual(saved, pq.get_divider_reconciled_rows("\n\n".join((first, *run, second, last)), saved))

    @given(lines=st.tuples(_SENTENCE, _SENTENCE, _SENTENCE, _SENTENCE), repeated=st.booleans(), framed=st.booleans())
    @example(lines=("Rain fell on the pier.", "Snow covered the boats.",
                    "The wind blew through the gate.", "Bob walked home."), repeated=False, framed=True)
    @example(lines=("Rain fell on the pier.", "Snow covered the boats.",
                    "The wind blew through the gate.", "Bob walked home."), repeated=False, framed=False)
    def test_adjacent_rewrites_keep_both_pauses_when_the_shared_frame_break_disappears(self, lines, repeated, framed):
        first, second, third, last = lines
        source = "\n\n".join((first, "[◆]", "〇 〇 〇", second, third, "[◆]", "〇 〇 〇", last))
        ending = "[◆] [◆]" if repeated else "[◆]"
        opened, closed = ("*** ", " [◆]") if framed else ("", "")
        reply = _narrate(f"{opened}{first} [◆] 〇 〇 〇 {second}{closed}", f"[◆] {third} [◆] 〇 〇 〇 {last} {ending}")
        saved = pq.get_divider_reconciled_rows(source, reply)
        first_pause = len(first.split())
        next_pause = first_pause + len(second.split()) + len(third.split())
        self.assertEqual([(first_pause, 1000), (next_pause, 1000)], _get_pauses(saved))
        self.assertEqual(saved, pq.get_divider_reconciled_rows(source, saved))

    @given(lines=st.lists(_SENTENCE, min_size=3, max_size=6), divider=_SOURCE_DIVIDERS, places=st.tuples(
        st.integers(0, 6), st.integers(1, 5)), blank=st.integers(0, 6))
    @example(lines=["Rain fell.", "Snow covered the pier.", "The wind blew.", "Bob walked home."], divider="***",
             places=(1, 3), blank=0)
    @example(lines=["Rain fell.", "Snow covered the pier.", "The wind blew."], divider="〇 〇 〇", places=(3, 1), blank=0)
    @example(lines=["Rain fell.", "Snow covered the pier.", "The wind blew."], divider="___", places=(0, 1), blank=0)
    def test_a_printed_ellipsis_line_never_hides_a_dropped_divider_in_a_book_that_starts_a_paragraph_on_every_line(
            self, lines, divider, places, blank):
        at, pause = places[0] % (len(lines) + 1), places[1] % len(lines)
        assume(pause and at != pause)
        printed = [text for index, line in enumerate([*lines, None]) for text in (
            *((divider,) if index == at else ()), *(("…",) if index == pause else ()),
            *(("",) if index == blank and index not in (at, at + 1) else ()), line) if text is not None]
        reply = [{"type": "NARRATOR", "text": text} for text in printed if text and text != divider]
        saved = pq.get_divider_reconciled_rows("\n".join(printed), reply)
        self.assertEqual([text for text in printed if text], [row["text"] for row in saved])

    @given(first=_SENTENCE, second=_SENTENCE, quotes=_QUOTE_PAIRS,
           blank=_CENSORED_BLANKS, bad_edit=_BAD_CENSORED_EDITS)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             quotes=("“", "”"), blank="______", bad_edit=None)
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             quotes=("“", "”"), blank="______", bad_edit="---")
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             quotes=("“", "”"), blank="______", bad_edit="_______")
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             quotes=("“", "”"), blank="______", bad_edit=r"\_\_\_\_\_\_")
    def test_censored_underscore_word_inside_quotes_is_never_treated_as_divider(
            self, first, second, quotes, blank, bad_edit):
        opener, closer = quotes
        source = f"{first}\n\n{opener}{blank}{closer}\n\n{second}"
        mid = [] if bad_edit is None else [{"type": "SPOKEN", "text": bad_edit}]
        rows = [{"type": "NARRATOR", "text": first}, *mid, {"type": "NARRATOR", "text": second}]
        report = pq.validate_segment_quality(source, rows)
        self.assertFalse(report["passed"])

    @given(first=_SENTENCE, second=_SENTENCE,
           hallucinated=st.sampled_from(("**_", "_", "__", "___", "〇 〇 〇", "〇〇〇")))
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             hallucinated="**_")
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             hallucinated="___")
    @example(first="Alice walked to the door.", second="Bob opened the window.",
             hallucinated="〇 〇 〇")
    def test_hallucinated_word_char_divider_without_source_divider_is_rejected(
            self, first, second, hallucinated):
        source = f"{first}\n\n{second}"
        rows = [{"type": "NARRATOR", "text": first},
                {"type": "NARRATOR", "text": hallucinated},
                {"type": "NARRATOR", "text": second}]
        report = pq.validate_segment_quality(source, rows)
        self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
