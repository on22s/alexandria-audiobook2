"""Step 1 reads verse lines, lost closers, cited words, nested turns and doubled closers (#3091, #3198 to #3200, #4536, #4541)."""
import itertools
import json
import textwrap
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import compact_pass1 as cp1
import pass_quality as pq
import roxy_quote_regions as rqr
import three_pass_generate as tp
from dialogue_spans import spoken_spans
from routers import script
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.test_issue_3938_monotonic_role_match import _stub_client
from tests.test_issue_4311_plain_dash_beside_quotation import _get_params


MODES = ("auto", "lexical", "quotes", "llm")
VERSE = '"Verse one\n"Verse two\n"Verse three" she sang.'
LONG = '"Go. ' + " ".join(f"Tor {number}." for number in range(90))
REPLY = 'The door shut. "Run, boy.\n\n"Run on," he cried.'
SECOND_TAG = 'The door shut. "Run, boy.\n\nHe left. "Come," she said.'
NESTED = '—He left. ‘She yelled "Go!"’—said Paul.\n‘Hello!’ Bob said.\nIt was named “Stop!”'
STRAIGHT_NESTED = NESTED.replace("‘", "'").replace("’", "'")
MIXED_NESTED = NESTED.replace("‘She", "'She").replace("\"’", "\"'")


def _get_nested_rows(source, mode, *, narrated=False):
    """The rows of a chunk with a nested turn.

    Without Lexical, a dash line whose turn has straight marks is one speech. Only Lexical narrates the name at the end.
    """
    lead = ("-—He left.", '+She yelled "Go!"', "-—said Paul.")
    if source != NESTED and mode != "lexical":
        lead = ("+He left. 'She yelled \"Go!\"'", "-said Paul.")
    sibling = ("+Hello!", "-Bob said. It was named")
    if narrated:
        lead, sibling = lead[:-1], (lead[-1] + " Hello! Bob said. It was named",)
    return (*lead, *sibling, "-Stop!" if mode == "lexical" else "+Stop!")


PLAIN = "The rain fell on the roofs of the old town, and nobody in the long street saw the lamp go out that night."
DOUBLED = "He asked her “Ready?”” ‘Keep going,’ Inez said."


def _read(*rows):
    return [{"type": "SPOKEN" if row[0] == "+" else "NARRATOR", "text": row[1:]} for row in rows]


def _show(rows):
    return [("+" if row["type"] == "SPOKEN" else "-") + row["text"] for row in rows]


def _get_analyses(chunks, mode):
    policy = tp.get_segment_auto_quote_policy(_get_params(mode))
    return list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy, style=""))


def _passes(chunks, rows, mode, at=-1):
    """Does the Step 1 gate accept this reply for one chunk of the book?"""
    return pq.get_segment_chunk_quality(chunks[at], _read(*rows), _get_analyses(chunks, mode)[at], _get_params(mode))["passed"]


def _get_quotes_rows(chunks):
    """The rows of a run without a model, chunk by chunk."""
    return [_show(tp.quote_regions_decision("quotes", chunk, analysis)[0])
            for chunk, analysis in zip(chunks, _get_analyses(chunks, "quotes"), strict=True)]


def _resumes(chunks, saved, mode, labels=None, counted=True):
    """Does a checkpoint with these rows per chunk resume?"""
    params, records = _get_params(mode), [{"text": chunk} for chunk in chunks]
    spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
    save = dict(stage="segment", chunks_done=len(saved), segmented=_read(*itertools.chain(*saved)))
    if labels:
        save["resolutions"] = labels
    if counted:
        save["segment_chunk_counts"] = [len(rows) for rows in saved]
    try:
        script._get_verified_checkpoint_cut(save, records, spec)
    except HTTPException as error:
        if error.status_code != 409:
            raise
        return False
    return True


class _GateCase(unittest.TestCase):
    def check_gate(self, chunks, good, wrong, modes=MODES):
        for mode in modes:
            with self.subTest(chunk=chunks[-1][:60], mode=mode):
                self.assertTrue(_passes(chunks, good, mode), good)
                for rows in wrong:
                    self.assertFalse(_passes(chunks, rows, mode), rows)


class VerseLinesTests(_GateCase):
    """#3091: every line of a verse can start with the mark of the speech."""

    def test_the_middle_line_of_a_verse_stays_in_the_speech(self):
        self.check_gate([VERSE], ("+Verse one", "+Verse two", "+Verse three", "-she sang."),
                        [("+Verse one", "-Verse two", "+Verse three", "-she sang."),
                         ("+Verse one\nVerse two\nVerse three she sang.",)])
        self.assertEqual([["+Verse one\nVerse two\nVerse three", "-she sang."]], _get_quotes_rows([VERSE]))

    def test_speeches_that_close_on_their_line_stay_separate(self):
        self.assertEqual([["+Hi.", "+Bye.", "+No."]], _get_quotes_rows(['"Hi."\n"Bye."\n"No."']))

    def test_a_term_that_a_line_break_moved_stays_a_term(self):
        chunk = '"He called it the\n"Old" road, and we took it," she said.'
        self.check_gate([chunk], ("+He called it the Old road, and we took it,", "-she said."),
                        [("+He called it the", "-Old", "+road, and we took it,", "-she said.")])

    def test_a_verse_without_a_closer_ends_at_the_next_paragraph(self):
        chunk = '"Verse one\n"Verse two\n\nShe sat down. "Go," he said.'
        rows = ("+Verse one\nVerse two", "-She sat down.", "+Go,", "-he said.")
        self.check_gate([chunk], rows, [("+Verse one", "-Verse two She sat down.", "+Go,", "-he said.")])
        self.assertEqual([[*rows]], _get_quotes_rows([chunk]))
        for mode in ("auto", "lexical"):
            self.assertIsNone(tp.quote_regions_decision(mode, chunk, _get_analyses([chunk], mode)[0])[0])

    def test_one_line_start_that_can_be_a_term_keeps_its_older_reading(self):
        for chunk in ('"Verse one\n"Verse two and "then.\n\nShe sat down.',  # another opener is next
                      '"Then the man rose.\n"Ah," he said, "they sent a boy." He died."\n\nShe sat down.',  # a speech in the speech
                      '"He cried\n"Amen!" and nobody moved. "Go on." I ran.\n\n"Then he left," she said.'):  # a term, then more marks
            for mode in MODES:
                with self.subTest(chunk=chunk, mode=mode):
                    for chunks in ([chunk, "The rain fell."], ['"Stop!', chunk, "The rain fell."]):
                        self.assertFalse(any(a.get("reads_later_marks") for a in _get_analyses(chunks, mode)))

    def test_the_model_decides_between_a_term_and_a_verse_with_an_unknown_tag(self):
        for chunk, good, wrong in (
                ('"Verse one\n"Verse two" she sang.\n\n"Go," he said.', ("+Verse one Verse two", "-she sang.", "+Go,", "-he said."),
                 ("+Verse one", "-Verse two", "+she sang.", "+Go,", "-he said.")),
                ('"He cried\n"Amen!" and nobody moved.\n\n"Then he left," she said.',
                 ("+He cried Amen! and nobody moved.", "+Then he left,", "-she said."),
                 ("+He cried", "-Amen!", "+and nobody moved.", "+Then he left,", "-she said."))):
            for chunks in ([chunk], ['"Stop!', chunk]):
                self.check_gate(chunks, good, [wrong, (*good[:-1], "+" + good[-1][1:])])
                for mode in ("auto", "lexical"):
                    self.assertIsNone(tp.quote_regions_decision(mode, chunk, _get_analyses(chunks, mode)[-1])[0])

    def test_a_line_break_says_nothing_in_a_script_without_spaces(self):
        # The second mark closes the speech. The page only had no room for it on its own line.
        for chunk, rows in (('王說："我走了，你也來。\n"李說："好。"', ["-王說：", "+我走了，你也來。", "-李說：", "+好。"]),
                            ('王說："我走了，你也來。\n"李說好。', ["-王說：", "+我走了，你也來。", "-李說好。"])):
            with self.subTest(chunk=chunk):
                self.assertEqual([rows], _get_quotes_rows([chunk]))

    def test_a_tag_behind_the_last_line_does_not_make_it_a_term(self):
        chunk = '"Verse one\n"Verse two" she cried.\n\n"Go," he said.'
        self.assertEqual([["+Verse one\nVerse two", "-she cried.", "+Go,", "-he said."]], _get_quotes_rows([chunk]))

    def test_a_closer_that_a_line_break_moved_still_closes(self):
        for more, rows in (("", []), (' "Come," he said.', ["+Come,", "-he said."])):
            self.assertEqual([["+Go home.", "-she said.", *rows]], _get_quotes_rows(['"Go home.\n" she said.' + more]))

    def test_a_verse_needs_the_model_only_beside_a_word_that_the_narrator_cites(self):
        verse, rows = '"Your friend,\n"DICK."', ("+Your friend, DICK.",)
        for mode in ("auto", "lexical"):
            for behind, more in (('"Go home," she said.', ("+Go home,", "-she said.")),
                                 ('The sign said "Mercy" and no more.\n\n"Stop!"', ("-The sign said Mercy and no more.", "+Stop!"))):
                chunk, good = verse + "\n\n" + behind, (*rows, *more)
                with self.subTest(chunk=chunk, mode=mode):
                    self.assertTrue(_passes([chunk], good, mode))
                    split, label = tp.quote_regions_decision(mode, chunk, _get_analyses([chunk], mode)[0])
                    if "sign" in behind:
                        self.assertEqual((None, None), (split, label))
                    else:
                        self.assertEqual((["+Your friend,\nDICK.", *more], "quote_presegmented"), (_show(split or ()), label))

    def test_a_line_start_in_a_paragraph_without_the_mark_is_no_verse(self):
        chunk = '"All is well.\n\nThe door shut.\n"Run, boy," he cried.'
        rows = ["+All is well.", "-The door shut.", "+Run, boy,", "-he cried."]
        for before in ([], ['"Stop!']):
            chunks = [*before, chunk]
            self.assertEqual(rows, _get_quotes_rows(chunks)[-1])
            for mode in MODES:
                with self.subTest(before=before, mode=mode):
                    self.assertTrue(_passes(chunks, rows, mode))
                    self.assertFalse(any(a.get("reads_later_marks") for a in _get_analyses(chunks, mode)))

    def test_a_dropped_closer_in_wrapped_prose_is_not_certified_as_a_verse(self):
        midline = '"Stop that," said Paul, "you can walk home alone. He added,\n"So there!"'
        for mode in ("auto", "lexical"):
            analysis = _get_analyses([midline], mode)[0]
            self.assertIsNone(tp.quote_regions_decision(mode, midline, analysis)[0])
            self.assertFalse(analysis.get("reads_later_marks"))
        self.assertFalse(_passes([midline], ("+Stop that,", "-said Paul,", "+you can walk home alone. He added,\nSo there!"), "auto"))
        wrapped = (
            '"Paul, she said, in a quiet voice at the gate,\n'
            '"Mary left early and took the map with her.\n'
            'Nobody saw where she went after the bridge."'
        )
        analysis = _get_analyses([wrapped], "auto")[0]
        self.assertIsNone(tp.quote_regions_decision("auto", wrapped, analysis)[0])
        self.assertFalse(analysis.get("reads_later_marks"))
        interrupted = '"Wait for me at the corner\nShe paused beside the gate\n"I will come.\n"Do not leave."'
        self.assertFalse(_get_analyses([interrupted], "auto")[0].get("reads_later_marks"))

    def test_line_reopening_checks_stay_linear_on_long_paragraphs(self):
        class NoScanStr(str):
            def count(self, *args, **kwargs):
                raise AssertionError("line reopening must bisect cached positions instead of scanning text.count")

            def rfind(self, *args, **kwargs):
                raise AssertionError("line reopening must bisect cached positions instead of scanning text.rfind")

        with_next = ('"s\n"b" x "c\n' * 60) + ' ' * 400 + '\n\n"Next."'
        wrapped = Mock(wraps=rqr._NON_WHITESPACE)
        with patch.object(rqr, "_NON_WHITESPACE", wrapped):
            rqr.analyze_outer_quote_regions(NoScanStr(with_next), auto_quote_roles=False, earlier_reading=False)
        self.assertLessEqual(wrapped.search.call_count, 2)
        odd_tail = ('"s\n"b" x "c\n' * 60) + 'w' * 200
        rqr.analyze_outer_quote_regions(NoScanStr(odd_tail), auto_quote_roles=False, earlier_reading=False)

    def test_a_full_line_above_a_signature_needs_an_indent(self):
        first, sign = '"Come home soon and bring the lamp to me.', '"DICK."'
        for room, indent, verse in ((0, "", True), (-1, "", False), (-1, "    ", True)):  # characters left behind the next word
            last = "Tor " + "o" * (len(first) - len("Tor ") - len(" " + sign) - room)
            chunk = f"{first}\n{last}\n{indent}{sign}\n\nThe door shut."
            with self.subTest(room=room, indent=indent):
                self.assertEqual(verse, bool(_get_analyses([chunk], "lexical")[0].get("reads_later_marks")))

    def test_a_cut_behind_a_term_reads_like_the_whole_chunk(self):
        chunks = ['"He cried\n"Amen!" and nobody moved.', '"Then he left," she said.']
        rows = ("+He cried Amen! and nobody moved.",)
        for mode in MODES:
            with self.subTest(mode=mode):
                self.assertTrue(_passes(chunks, rows, mode, at=0))
                self.assertTrue(_get_analyses(chunks, mode)[0].get("unverified_quote_split"))

    def test_spaces_behind_a_verse_are_no_words(self):
        for spaces in ("", "  ", " \t"):
            chunk = f'"Verse one\n"Verse two" she hummed. "Go."{spaces}\n\n"Run," he said.'
            with self.subTest(spaces=spaces):
                self.assertEqual([["+Verse one\nVerse two", "-she hummed.", "+Go.", "+Run,", "-he said."]], _get_quotes_rows([chunk]))

    def test_a_line_layout_is_read_once_and_a_tag_only_near_the_break(self):
        speech = '"' + "Go on, then, " * 400 + '\n"Run."\n"Now."'
        with (patch.object(rqr, "_get_line_layout", wraps=rqr._get_line_layout) as layout,
              patch.object(rqr, "_is_quote_reporting_tag", wraps=rqr._is_quote_reporting_tag) as tag):
            rqr.analyze_outer_quote_regions("\n\n".join([speech] * 3), auto_quote_roles=False, earlier_reading=False)
        self.assertEqual(1, layout.call_count)
        self.assertLessEqual(max(len(call.args[0]) for call in tag.call_args_list), 240)

    def test_a_tag_before_the_break_ends_the_speech_that_lost_its_closer(self):
        for first, tag, second in (("Stop that.", "He added,", "So there!"),
                                   ("Wait for me,", "he said.", "I will come."),
                                   ("Paul,", "she said, in a quiet voice at the gate,", "Mary left early."),
                                   ("Wait! Wait!", "yelled the boy, and he ran to the gate;", "Wait, here I am."),
                                   ("I know,", "said Mr. Vale.", "Go on."),
                                   ("I know.", "he said gravely.", "Go on.")):
            for line_break, behind in itertools.product(("\n", "\r\n", "\n  "), ("", " The door shut.", "\n\n" + PLAIN)):
                chunk = f'"{first} {tag}{line_break}"{second}"{behind}'
                voiced = (f"+{first} {tag} {second}", *(["-" + behind.strip()] if behind else []))
                for mode in MODES:
                    with self.subTest(chunk=chunk, mode=mode):
                        analysis = _get_analyses([chunk], mode)[0]
                        self.assertFalse(_passes([chunk], voiced, mode))
                        self.assertFalse(analysis.get("reads_later_marks"))
                        if mode in ("auto", "lexical"):
                            self.assertIsNone(tp.quote_regions_decision(mode, chunk, analysis)[0])

    def test_a_signature_under_a_wrapped_letter_stays_in_the_letter(self):
        body = "Come home before the first snow, and bring the lamp that stood on the table by the door.\nI wait."
        letter = '"' + "\n".join(textwrap.fill(part, 44) for part in body.split("\n"))
        lead = "Then, he said, "  # a tag before the letter is no tag in it
        for start, sign, line_break in itertools.product(("", lead), (('"DICK."',), ('"Your friend,', '"DICK."'), ('"P.S. Go now.', 'Run."')),
                                                         ("\n", "\r\n", "\n      ")):
            chunk = (start + "\n".join((letter, *sign))).replace("\n", line_break) + "\n\nThe door shut."
            words = [" ".join(part.replace('"', "").split()) for part in (body, " ".join(sign))]
            rows = [*(["-" + lead.strip()] if start else []), "+" + words[0], "+" + words[1], "-The door shut."]
            wrong = [*rows]
            wrong[-2] = "-" + words[1]
            with self.subTest(chunk=chunk):
                self.check_gate([chunk], rows, [wrong])

    @given(st.sampled_from(("Go home", "I can’t stay here", "Wait for me at the gate, boy", "All is well")),
           st.sampled_from(("The lamp went out behind Ada.", "Tom sat down on the step and shut the old book.", "Rain fell.")),
           st.integers(30, 76), st.sampled_from(("", "  ")), st.booleans())
    @example("Wait for me at the gate, boy", "Tom sat down on the step and shut the old book.", 31, "  ", False)
    @example("Wait for me at the gate, boy", "Tom sat down on the step and shut the old book.", 31, "  ", True)
    def test_a_wrap_between_two_speeches_makes_no_verse(self, first, beat, width, indent, carried):
        """A full line above the mark is a wrap, so a speech that lost its closer before plain narration stays a question."""
        def wrap(words):
            return textwrap.fill(words, width, initial_indent=indent, subsequent_indent=indent)

        for lead in range(4 * width):  # move the second mark until the wrap puts it at the start of a line
            pad = "Go, " * (lead // 4) + "N" + "o" * (lead % 4)
            paragraph = wrap(f'"{first}, {pad}. {beat} "Run, all of you, before they shut the gate."')
            if '\n' + indent + '"' in paragraph:
                break
        else:
            self.fail("no wrap before the second mark")
        chunks = [*(['The door shut.'] if carried else []), wrap(PLAIN) + "\n\n" + paragraph]
        voiced = ("-" + PLAIN, "+" + " ".join(paragraph.replace('"', "").split()))
        for mode in MODES:
            analysis = _get_analyses(chunks, mode)[-1]
            self.assertFalse(_passes(chunks, voiced, mode), mode)
            self.assertFalse(analysis.get("reads_later_marks"), mode)

    def test_unclosed_reading_keeps_the_chunk_wrap_width(self):
        chunk = (
            "The rain fell on the roofs of the old town, and\n"
            "nobody saw the lamp go out in the dark street.\n\n"
            '"Stop that. Tom stared out into the cold rain as\n'
            '"So there!"\n\n'
            "He walked away."
        )
        rows = [
            "-The rain fell on the roofs of the old town, and\nnobody saw the lamp go out in the dark street.",
            "+Stop that. Tom stared out into the cold rain as",
            "-So there!",
            "-He walked away.",
        ]
        analysis = _get_analyses([chunk], "quotes")[0]
        self.assertIsNotNone(analysis.get("unclosed_quote_regions"))
        self.assertEqual([rows], _get_quotes_rows([chunk]))
        self.assertTrue(_resumes([chunk], [rows], "quotes", ["quote_forced"]))
        remainder = rqr._analyze_quote_remainder(
            chunk, chunk.index('"Stop'), analysis, auto_quote_roles=False)
        self.assertFalse(remainder.get("reads_later_marks"))

    @given(st.lists(st.sampled_from(("Lamp one", "Snow, snow", "Won’t you wait", "Go on;", "All is well.")),
                    min_size=2, max_size=5),
           st.sampled_from(("", "  ", "\t", "\u3000")), st.sampled_from(("\n", "\r\n")),
           st.sampled_from(("she sang.", "said Ann, and sat down.", "")), st.booleans(), st.data())
    @example(["Verse one", "Verse two", "Verse three"], "", "\n", "she sang.", False, None)
    @example(["Verse one", "Verse two", "Verse three"], "", "\n", "she sang.", True, None)
    def test_each_verse_line_is_speech_and_the_map_agrees(self, lines, indent, line_break, tag, carried, data):
        chunk = line_break.join(('"' if number == 0 else indent + '"') + line for number, line in enumerate(lines))
        chunk += '"' + (" " + tag if tag else "")
        rows = [*("+" + line for line in lines), *(["-" + tag] if tag else [])]
        narrated = data.draw(st.integers(0, len(lines) - 1)) if data else 1
        wrong = [*rows]
        wrong[narrated] = "-" + lines[narrated]
        chunks = ['"Stop!', chunk] if carried else [chunk]
        for mode in MODES:
            self.assertTrue(_passes(chunks, rows, mode), mode)
            self.assertFalse(_passes(chunks, wrong, mode), mode)
        split = _get_quotes_rows(chunks)[-1]
        self.assertEqual([" ".join(chunk[start:end].replace('"', "").split())
                          for start, end in spoken_spans(chunk, convention="paired_quotes")],
                         [" ".join(row[1:].split()) for row in split if row[0] == "+"])


class CarriedCloserTests(_GateCase):
    """#3198: a straight mark before a space closes the speech of the last chunk."""

    def test_a_closer_with_a_tag_leaves_the_rest_to_the_narrator(self):
        for opening, chunk in (('"Go home.', '" she said. The door shut.'), ("“Go home.", "” she said. The door shut.")):
            chunks = [opening, chunk]
            self.check_gate(chunks, ("-she said. The door shut.",), [("+she said. The door shut.",)])
            self.assertEqual(["-she said. The door shut."], _get_quotes_rows(chunks)[1])

    def test_a_closer_before_a_new_speech_keeps_both_roles(self):
        self.check_gate(['"Go home.', '" she said. "Come on," he said.'], ("-she said.", "+Come on,", "-he said."),
                        [("+she said.", "-Come on,", "+he said.")])

    def test_a_mark_before_a_word_opens_the_speech_again(self):
        for chunk, rows, wrong in (('"Run!" she said.', ("+Run!", "-she said."), ("-Run!", "+she said.")),
                                   ('"Run home. I will wait.', ("+Run home. I will wait.",), ("-Run home. I will wait.",))):
            self.check_gate(['"Go home.', chunk], rows, [wrong])

    @given(st.sampled_from(('"', "”")), st.sampled_from((" ", "\n", "\n\n", "\u00a0")),
           st.sampled_from(("she said. The door shut.", "The door shut.", "and then she left.")))
    @example('"', " ", "she said. The door shut.")
    def test_the_words_behind_a_carried_closer_are_narration(self, mark, gap, words):
        chunks = [("“" if mark == "”" else mark) + "Go home.", mark + gap + words]
        for mode in MODES:
            self.assertTrue(_passes(chunks, ("-" + words,), mode), mode)
            self.assertFalse(_passes(chunks, ("+" + words,), mode), mode)


class CitedWordTests(_GateCase):
    """#3199: a speech that runs into the chunk can cite a word in the same marks."""

    def test_a_cited_word_does_not_turn_the_roles_around(self):
        for chunk, speech, wrong in (
                ('Then rest. "Mercy," is the word," she said.', "Then rest. Mercy, is the word,",
                 ("+Mercy,", "-is the word,")),
                ('Then rest. "Mercy" said nobody," she said.', "Then rest. Mercy said nobody,",
                 ("+Mercy", "-said nobody,"))):
            self.check_gate(['"Go home.', chunk], ("+" + speech, "-she said."),
                            [(lead + "Then rest.", *wrong, "+she said.") for lead in "+-"])

    def test_a_tagged_speech_after_narration_is_still_accepted(self):
        chunks = ['"Go home.', 'Lamp 0 went dark. "Run," he said.']
        for mode in MODES:
            self.assertTrue(_passes(chunks, ("-Lamp 0 went dark.", "+Run,", "-he said."), mode), mode)
        self.assertEqual(["-Lamp 0 went dark.", "+Run,", "-he said."], _get_quotes_rows(chunks)[1])

    def test_other_speeches_behind_a_cited_word_keep_their_tags(self):
        chunk = 'The sign said "closed".\n"Run," he said. "Stay." Then he left."'
        reply = ('-The sign said "closed".', "+Run,", "-he said.", "+Stay.", "-Then he left.")
        self.check_gate(['"Go home.', chunk], reply, [(*reply[:2], "+he said.", *reply[3:])], ("auto", "lexical", "llm"))

    @given(st.sampled_from(("Mercy", "Mercy,", "Old Tom", "wait!")),
           st.sampled_from(("is the word,", "said nobody,", "was his cry.", "means rest!")),
           st.sampled_from(("she said.", "he cried, and left.")), st.sampled_from(("Then rest.", "I heard", "No;")))
    @example("Mercy,", "is the word,", "she said.", "Then rest.")
    @example("Mercy", "said nobody,", "she said.", "Then rest.")
    def test_the_last_closer_ends_the_carried_speech(self, term, rest, tag, lead):
        chunks = ['"Go home.', f'{lead} "{term}" {rest}" {tag}']
        for mode in MODES:
            self.assertTrue(_passes(chunks, (f"+{lead} {term} {rest}", "-" + tag), mode), mode)
            self.assertFalse(_passes(chunks, ("+" + lead, "+" + term, "-" + rest, "+" + tag), mode), mode)


class LostCloserTests(_GateCase):
    """#3200: a paragraph without the mark, and then an opener, prove that the speech before it ended."""

    def test_the_model_decides_and_the_saved_rows_keep_the_roles(self):
        for tail, end in ((REPLY, ("+Run on,", "-he cried.")), (SECOND_TAG, ("-He left.", "+Come,", "-she said."))):
            source = LONG + "\n\n" + tail
            good = ("+" + LONG[1:], "-The door shut.", "+Run, boy.", *end)
            wrong = ("+" + LONG[1:], "+The door shut.", "-Run, boy.", *end)
            for mode in ("auto", "lexical"):
                with self.subTest(tail=tail, mode=mode):
                    attempts, labels = [], []
                    rows = tp.segment_chunk_adaptively(
                        _stub_client([_read(*wrong), _read(*good)]), "stub", source, _get_params(mode),
                        resolution_sink=labels, attempt_sink=attempts)
                    self.assertEqual(list(good), _show(rows))
                    self.assertEqual(2, len(attempts))
                    self.assertTrue(_resumes([source], [good], mode, labels))
        # Auto compares only the words of a saved chunk whose marks don't pair. Lexical compares the roles.
        self.assertFalse(_resumes([source], [(*good[:-1], "+" + good[-1][1:])], "lexical", labels))

    def test_a_run_without_a_model_reads_both_sides_of_a_cut_alike(self):
        for tail, end in ((REPLY, ["+Run on,", "-he cried."]), (SECOND_TAG, ["-He left.", "+Come,", "-she said."])):
            with self.subTest(tail=tail):
                rows = ["+" + LONG[1:], "-The door shut.", "+Run, boy.", *end]
                self.assertEqual([rows], _get_quotes_rows([LONG + "\n\n" + tail]))
                self.assertEqual([rows[:1], rows[1:]], _get_quotes_rows([LONG, tail]))

    def test_a_speech_that_goes_on_keeps_its_cited_word_and_its_closer(self):
        for chunk, speech, rest in (
                ('"Go. We left.\n\nThen the "old" road," she said.', ("+Go. We left.", "+Then the old road,"), "-she said."),
                ('"Go. We left.\n\nThen it goes on." She cried.', ("+Go. We left.", "+Then it goes on."), "-She cried.")):
            self.check_gate([chunk], (*speech, rest), [])

    def test_a_mark_glued_to_a_dash_can_close_too_so_it_keeps_its_older_reading(self):
        for chunks in (['"Stop!', 'Then it was—"She left.'], ['"Stop!\n\nThen it was—"She left.']):
            for mode in MODES:
                with self.subTest(chunks=chunks, mode=mode):
                    self.assertFalse(any(a.get("reads_later_marks") for a in _get_analyses(chunks, mode)))

    @given(st.sampled_from(("Go.", "Wait for me!", "I can’t stay")), st.sampled_from(("The door shut.", "He ran, and she sat.")),
           st.sampled_from(("Run, boy.", "Stop!", "Who is it?")), st.booleans())
    @example("Go. Tor 0.", "The door shut.", "Run, boy.", False)
    def test_the_next_opener_starts_a_new_speech(self, first, narration, second, cut):
        head, tail = '"' + first, f'{narration} "{second}\n\n"Run on," he cried.'
        chunks = [head, tail] if cut else [head + "\n\n" + tail]
        rows = ["-" + narration, "+" + second, "+Run on,", "-he cried."]
        wrong = ["+" + narration, "-" + second, "+Run on,", "-he cried."]
        if not cut:
            rows.insert(0, "+" + first)
            wrong.insert(0, "+" + first)
        self.assertEqual(rows, _get_quotes_rows(chunks)[-1])
        for mode in MODES:
            self.assertTrue(_passes(chunks, rows, mode), mode)
            self.assertFalse(_passes(chunks, wrong, mode), mode)


class NestedTurnTests(_GateCase):
    """#4536: a turn that holds a quotation leaves the tag of its sibling alone."""

    def test_the_sibling_of_a_nested_turn_stays_speech(self):
        for source in (NESTED, STRAIGHT_NESTED, MIXED_NESTED):
            for mode in ("lexical", "quotes", "llm"):
                self.check_gate([source], _get_nested_rows(source, mode), [_get_nested_rows(source, mode, narrated=True)], (mode,))

    def test_the_worker_asks_again_after_a_reply_that_narrates_the_sibling(self):
        for source in (NESTED, STRAIGHT_NESTED, MIXED_NESTED):
            with self.subTest(source=source):
                attempts, good = [], _get_nested_rows(source, "lexical")
                replies = [_read(*_get_nested_rows(source, "lexical", narrated=True)), _read(*good)]
                rows = tp.segment_chunk_adaptively(_stub_client(replies), "stub", source, _get_params("lexical"),
                                                   attempt_sink=attempts)
                self.assertEqual((list(good), 2), (_show(rows), len(attempts)))

    def test_a_save_without_labels_cannot_narrate_the_sibling(self):
        for source, counted in itertools.product((NESTED, STRAIGHT_NESTED, MIXED_NESTED), (True, False)):
            with self.subTest(source=source, counted=counted):
                self.assertTrue(_resumes([source], [_get_nested_rows(source, "lexical")], "lexical", counted=counted))
                self.assertFalse(_resumes([source], [_get_nested_rows(source, "lexical", narrated=True)], "lexical",
                                          counted=counted))

    @given(st.sampled_from(("‘’", "''")), st.sampled_from(("‘’", "''")), st.sampled_from(("Hello!", "Don’t go,", "Is it late?")),
           st.sampled_from(("Bob said.", "she asked.")), st.booleans())
    @example("‘’", "‘’", "Hello!", "Bob said.", False)
    @example("''", "‘’", "Hello!", "Bob said.", True)
    def test_a_nested_turn_before_or_after_changes_nothing(self, outer, pair, speech, tag, after):
        nested = f'—He left. {outer[0]}She yelled "Go!"{outer[1]}—said Paul.'
        split = ("-—He left.", '+She yelled "Go!"', "-—said Paul.")
        turn = (f"+He left. {outer[0]}She yelled \"Go!\"{outer[1]}", "-said Paul.")
        sibling, spoken, narrated = f"{pair[0]}{speech}{pair[1]} {tag}", ("+" + speech, "-" + tag), (f"-{speech} {tag}",)
        chunk = "\n".join((sibling, nested) if after else (nested, sibling)) + "\n“Stop!” said Ann."
        for mode in ("lexical", "quotes", "llm"):
            lead = turn if outer == "''" and mode != "lexical" else split
            good, wrong = (((*rows, *lead) if after else (*lead, *rows)) + ("+Stop!", "-said Ann.") for rows in (spoken, narrated))
            self.assertTrue(_passes([chunk], good, mode), mode)
            self.assertFalse(_passes([chunk], wrong, mode), mode)


class DoubledCloserTests(_GateCase):
    """#4541: one closer too many does not release the other turns of the chunk."""

    def test_a_reply_cannot_narrate_the_tagged_turn(self):
        self.check_gate([DOUBLED], ("-He asked her", "+Ready?", "+Keep going,", "-Inez said."),
                        [("-He asked her", "+Ready?", "-Keep going, Inez said."),
                         ("-He asked her", "+Ready?", "-Keep going,", "-Inez said."),
                         ("-He asked her", "+“Ready?””", "-‘Keep going,’ Inez said.")])

    def test_the_doubled_speech_itself_stays_speech(self):
        self.check_gate(["“Ready?”” Tom said. ‘Keep going,’ Inez said."],
                        ("+Ready?", "-Tom said.", "+Keep going,", "-Inez said."),
                        [("-Ready? Tom said.", "+Keep going,", "-Inez said."), ("+Ready?", "-Tom said. Keep going, Inez said.")])

    def test_no_compact_reply_narrates_the_tagged_turn(self):
        for mode in ("auto", "lexical"):
            params = _get_params(mode)
            units, _ = cp1.get_compact_units(DOUBLED, tp.get_segment_analysis(DOUBLED, params))
            accepted = []
            for types in itertools.product(("SPOKEN", "NARRATOR"), repeat=len(units)):
                labels = [dict(n=number, type=kind) for number, kind in enumerate(types, 1)]
                accepted += cp1.segment_chunk_compact(_stub_client([labels]), "stub", DOUBLED, params)
            with self.subTest(mode=mode):
                self.assertEqual([], [row for row in _show(accepted) if "Keep going" in row and row[0] == "-"])

    def test_lexical_settles_the_chunk_as_it_does_for_one_closer(self):
        for source in (DOUBLED, "“Ready?”” Tom said. “Go,” he said.", "It was “Stop!” ” ‘Keep going,’ Inez said."):
            single = source.replace("””", "”").replace("” ”", "”")
            with self.subTest(source=source):
                (rows, label), (expected, _) = (tp.quote_regions_decision(
                    "lexical", text, tp.get_segment_analysis(text, _get_params("lexical")))[:2] for text in (source, single))
                self.assertEqual((_show(expected), "quote_presegmented"), (_show(rows or ()), label))
                # Auto cannot rule out a lost opener, so the model still splits the chunk.
                self.assertIsNone(tp.quote_regions_decision("auto", source, _get_analyses([source], "auto")[0])[0])

    def test_a_cited_term_keeps_the_narrator_with_one_closer_or_two(self):
        for source in ("The sign said “Exit” and “Go,” he said.", "The sign said “Exit”” and “Go,” he said."):
            self.check_gate([source], ("-The sign said", "-Exit", "-and", "+Go,", "-he said."),
                            [("-The sign said", "+Exit", "-and", "+Go,", "-he said."),
                             ("-The sign said", "-Exit", "-and Go, he said.")], ("auto", "lexical"))

    def test_a_reply_can_leave_out_the_marks_inside_another_speech(self):
        source = "“Call it the “Mercy” twice.” she said.\n\n“We left.”” he cried.\n\nThe sign said “Mercy” and no more."
        for text in (source, source.replace("””", "”")):
            for term in ("Mercy", "“Mercy”"):
                self.check_gate([text], (f"+Call it the {term} twice.", "-she said.", "+We left.", f"-he cried. The sign said {term} and no more."),
                                [(f"+Call it the {term} twice.", "-she said.", "-We left.", f"-he cried. The sign said {term} and no more.")],
                                ("auto", "lexical"))

    def test_a_run_of_cries_stays_one_speech(self):
        self.assertEqual([["+Ha!Haha!Hahaha!"]], _get_quotes_rows(["“Ha!”Haha!”Hahaha!”"]))

    def test_doubled_closer_stripping_avoids_list_membership_scans(self):
        class NoContainsList(list):
            def __contains__(self, item):
                raise AssertionError("_get_text_without_marks must convert sequence marks to a set")

        stripped = rqr._get_text_without_marks("He asked “Ready?”” now.", NoContainsList([16]))
        self.assertEqual("He asked “Ready? ” now.", stripped)

    def test_the_extra_closers_are_looked_up_by_hash(self):
        class Mark(int):
            compared = 0
            __hash__ = int.__hash__

            def __eq__(self, other):
                Mark.compared += 1
                return int(self) == int(other)

        self.assertEqual("x " * 200, rqr._get_text_without_marks("x”" * 200, [Mark(at) for at in range(1, 400, 2)]))
        self.assertLess(Mark.compared, 1000)

    @given(st.sampled_from(("””", "” ”", "”””")), st.sampled_from(("He asked her", "Tom said:")), st.sampled_from(("Ready?", "Go!", "Wait,")),
           st.sampled_from(("‘Keep going,’ Inez said.", "'Not now!' he said.", "“Go on,” she said.")),
           st.sampled_from(("auto", "lexical")))
    @example("””", "He asked her", "Ready?", "‘Keep going,’ Inez said.", "auto")
    @example("””", "He asked her", "Ready?", "‘Keep going,’ Inez said.", "lexical")
    def test_the_gate_answers_as_it_does_for_one_closer(self, closers, lead, speech, turn, mode):
        words = turn[1:-1].split(turn[0].translate({0x2018: 0x2019, 0x201c: 0x201d}))[0]
        tag = turn[len(words) + 3:]
        replies = [("-" + lead, "+" + speech, first + words, "-" + tag) for first in "+-"]
        replies += [("-" + lead, "+" + speech, f"-{words} {tag}"), (f"-{lead} {speech} {words} {tag}",),
                    ("-" + lead, "-" + speech, "+" + words, "-" + tag), ("-" + lead, "+" + speech, f"+{words} {tag}")]
        single, doubled = (f"{lead} “{speech}{closer} {turn}" for closer in ("”", closers))
        self.assertEqual([_passes([single], rows, mode) for rows in replies], [_passes([doubled], rows, mode) for rows in replies],
                         json.dumps(doubled, ensure_ascii=False))
        self.assertTrue(_passes([doubled], replies[0], mode))


class OlderSavesTests(unittest.TestCase):
    """A save from before these rules resumes, in the chunks that they read anew and in the chunks behind."""

    SAVES = (
        ("quotes", ['"Verse one\n"Verse two" she sang.', "She sat down. The rain fell.", '"Go," he said. He left.'],
         [["+Verse one", "-Verse two", "+she sang."], ["-She sat down. The rain fell."], ["+Go,", "-he said. He left."]],
         ["quote_presegmented_continuation", "quote_forced", "quote_forced"]),
        ("auto", ['"Verse one\n"Verse two" she sang.', "She sat down. The rain fell.", '"Go," he said. He left.'],
         [["+Verse one", "-Verse two", "+she sang."], ["+She sat down. The rain fell."], ["+Go,", "-he said. He left."]],
         ["clean"] * 3),
        ("auto", ['"Your friend,\n  "DICK HUNTER."', "He shut the letter. The rain fell.", '"Go," he said. He left.', "She ran."],
         [["+Your friend,", "-DICK HUNTER."], ["+He shut the letter. The rain fell."], ["+Go,", "-he said. He left."], ["-She ran."]],
         ["clean"] * 4),
        ("auto", ['"Go. We left.\n\n' + REPLY, "He sat.", '"No," she said.'],
         [["+Go. We left.", "+The door shut.", "-Run, boy.", "+Run on,", "-he cried."], ["-He sat."], ["+No,", "-she said."]],
         ["clean", "clean", "quote_presegmented"]),
        ("lexical", ['"Go. We left.\n\n' + REPLY, "He sat.", '"No," she said.'],
         [["+Go. We left.", "+The door shut.", "-Run, boy.", "+Run on,", "-he cried."], ["-He sat."], ["+No,", "-she said."]],
         ["quote_presegmented", "quote_presegmented", "quote_presegmented"]),
        ("quotes", ['"Go home.', 'Then rest. "Mercy," is the word," she said.', 'He sat. "No," she said.'],
         [["+Go home."], ["+Then rest.", "-Mercy,", "+is the word,", "-she said."], ["-He sat.", "+No,", "-she said."]],
         ["quote_presegmented_continuation", "quote_forced", "quote_presegmented"]),
        ("quotes", [NESTED, "He sat. “No,” she said."],
         [["-—He left.", "+She yelled Go!", "-—said Paul.\n‘Hello!’ Bob said.\nIt was named", "+Stop!"], ["-He sat.", "+No,", "-she said."]],
         ["quote_forced", "quote_presegmented"]),
        ("auto", [DOUBLED, "He sat. “No,” she said."],
         [["-He asked her", "+Ready?", "-‘Keep going,’ Inez said."], ["-He sat.", "+No,", "-she said."]],
         ["clean", "quote_presegmented"]),
        *((mode, ['"Verse one\n"Verse two" she sang.\n\n"Go," he said.', "He sat."],
           [["+Verse one", "-Verse two", "+she sang.", "+Go,", "-he said."], ["-He sat."]], ["quote_presegmented", label])
          for mode, label in (("auto", "clean"), ("lexical", "clean"), ("quotes", "quote_forced"))),
        ("lexical", [DOUBLED, "He sat. “No,” she said."],
         [["-He asked her", "+Ready?", "-Keep going, Inez said."], ["-He sat.", "+No,", "-she said."]],
         ["clean", "quote_presegmented"]),
        ("lexical", ['"Go. We left.\n\n' + REPLY, "He sat."],
         [["+Go. We left.", "+The door shut.", "-Run, boy.", "+Run on,", "-he cried."], ["-He sat."]], ["clean"] * 2),
        ("lexical", ['"Go. We left.\n\nThe door shut. "Run, boy.', '"Run on," he cried.'],
         [["+Go. We left.", "+The door shut.", "-Run, boy."], ["+Run on,", "-he cried."]], ["clean", "quote_presegmented"]),
    )

    def test_each_save_resumes_at_every_chunk(self):
        for mode, chunks, saved, labels in self.SAVES:
            for done in range(1, len(chunks) + 1):
                with self.subTest(mode=mode, chunk=chunks[0][:40], done=done):
                    self.assertTrue(_resumes(chunks, saved[:done], mode, labels[:done]))
                    if mode == "quotes":
                        self.assertTrue(_resumes(chunks, saved[:done], mode))
                    edited = [*saved[:done - 1], [*saved[done - 1][:-1], saved[done - 1][-1] + " Edited."]]
                    self.assertFalse(_resumes(chunks, edited, mode, labels[:done]))

    def test_the_current_rows_resume_too(self):
        for _, chunks, _, _ in self.SAVES:
            analyses = _get_analyses(chunks, "quotes")
            decisions = [tp.quote_regions_decision("quotes", chunk, analysis)
                         for chunk, analysis in zip(chunks, analyses, strict=True)]
            with self.subTest(chunk=chunks[0][:40]):
                self.assertTrue(_resumes(chunks, [_show(rows) for rows, _ in decisions], "quotes",
                                         [label for _, label in decisions]))

    def test_a_nested_single_quotes_save_with_an_unclosed_speech_resumes(self):
        chunk = (
            "'Hello!' Bob said.\n\n"
            "'She yelled \"Go!\"' said Paul.\n\n"
            '"Wait for me at the corner.\n\n'
            "'Well, that is fine,' said Ann."
        )
        base_rows = [
            "-'Hello!' Bob said.",
            "+She yelled Go!",
            "-said Paul.",
            "+Wait for me at the corner.",
            "+Well, that is fine,",
            "-said Ann.",
        ]
        self.assertTrue(_resumes([chunk], [base_rows], "quotes", ["quote_forced"]))
        self.assertTrue(_resumes([chunk], [base_rows], "quotes"))
        self.assertFalse(_resumes([chunk], [base_rows], "lexical", ["quote_presegmented"]))
        self.assertFalse(_resumes([chunk], [[*base_rows[:-1], base_rows[-1] + " Edited."]], "quotes", ["quote_forced"]))

    def test_both_older_splits_of_a_nested_chunk_with_an_unclosed_speech_resume(self):
        nested, unclosed = "'Hello!' Bob said.\n\n'She yelled \"Go!\"' said Paul.\n\n", '"Wait for me at the corner.\n\n'
        verse, turn = '"Verse one\n"Verse two" she sang.', "'Well, that is fine,' said Ann."
        lead = ("-'Hello!' Bob said.", "+She yelled Go!", "-said Paul.", "+Wait for me at the corner.")
        inverted, spoken = ("+Verse one", "-Verse two", "+she sang."), ("+Well, that is fine,", "-said Ann.")
        # The first rows are from after #3244. The second ones are from before it, when the unclosed speech ran on.
        for chunk, ended, ran_on in (
                (f"{nested}{unclosed}{turn}", (*lead, *spoken), (*lead, "+" + turn)),
                (f"{nested}{unclosed}He left.\n\n{verse}", (*lead, "-He left.", *inverted), (*lead, "+He left.", *inverted)),
                (f"{verse}\n\n{unclosed}{turn}", (*inverted, lead[-1], *spoken), (*inverted, lead[-1], "+" + turn))):
            for rows, second in ((ended, "-He sat."), (ran_on, "+He sat.")):
                chunks, saved, labels = [chunk, "He sat. “No,” she said."], [rows, (second, "+No,", "-she said.")], ["quote_forced"] * 2
                for done in (1, 2):
                    with self.subTest(chunk=chunk[:40], rows=rows[3:], done=done):
                        self.assertTrue(_resumes(chunks, saved[:done], "quotes", labels[:done]))
                        self.assertTrue(_resumes(chunks, saved[:done], "quotes"))
                        self.assertFalse(_resumes(chunks, [(*rows[:-1], rows[-1] + " Edited."), *saved[1:done]], "quotes", labels[:done]))
                        if chunk.startswith(nested):
                            self.assertFalse(_resumes(chunks, saved[:done], "lexical", ["quote_presegmented"] * done))

    def test_a_nested_turn_behind_a_carried_speech_keeps_its_older_rows(self):
        nested, turn = "'Hello!' Bob said.\n\n'She yelled “Go!”' said Paul.", "'Well, that is fine,' said Ann."
        straight, rows = nested.replace("“", '"').replace("”", '"'), ("+She yelled Go!", "-said Paul.")
        # The rows are what #3244 wrote before #4536.
        for name, chunks, saved in (
                ("the carried speech closes",
                 ["He sat. “Wait for me", f"at the corner,” he said.\n\n{turn}\n\n“Stay.\n\nHe left.\n\n{nested}"],
                 [("-He sat.", "+Wait for me"), ("+at the corner,", "-he said.", "+Well, that is fine,", "-said Ann.",
                                                 "+Stay.", "-He left.\n\n'Hello!' Bob said.", *rows)]),
                ("the carried speech lost its closer",
                 ['"Go on," he said. "Wait for me', f'at the corner.\n\n"Stay here," he said.\n\n{straight}'],
                 [("+Go on,", "-he said.", "+Wait for me"),
                  ("-at the corner.", "+Stay here,", "-he said.\n\n'Hello!' Bob said.", *rows)]),
                ("a lost closer on both sides",
                 ["He sat. “Wait for me", f"at the corner.\n\n{nested}\n\n“Stay.\n\nHe left."],
                 [("-He sat.", "+Wait for me"),
                  ("-at the corner.\n\n'Hello!' Bob said.", *rows, "+Stay.", "-He left.")])):
            labels = ["quote_presegmented_continuation", "quote_forced"]
            with self.subTest(name):
                self.assertTrue(_resumes(chunks, saved, "quotes", labels))
                self.assertTrue(_resumes(chunks, saved, "quotes"))
                self.assertFalse(_resumes(chunks, [saved[0], (*saved[1][:-1], saved[1][-1] + " Edited.")], "quotes", labels))


if __name__ == "__main__":
    unittest.main()
