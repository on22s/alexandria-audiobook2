"""#3244: a speech that lost its closer ends at its paragraph, and a quoted word in narration is not a speech."""
import contextlib
import io
import json
import re
import tracemalloc
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import compact_pass1
import pass_quality as pq
import roxy_single_quote_spans
import roxy_system_quotes
import sylphiette_segment_step
import three_pass_generate as tp
from generate_script import LLMGenParams
from hypothesis import example, given, strategies as st
from tests import hypothesis_profile  # noqa: F401  (loads the shared profile)

N, S = "NARRATOR", "SPOKEN"
POLICY = tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN)
STYLES = (("“", "”"), ('"', '"'), ("«", "»"), ("„", "”"), ("＂", "＂"))
WAIT = "Wait for me, she called, already halfway down the hill."


def get_params(mode, **options):
    params = LLMGenParams(segmentation=mode, quoted_must_be_spoken=True, unquoted_must_be_narrator=True, **options)
    params.auto_quote_roles = POLICY
    return params


def get_analyses(chunks, mode):
    return list(pq.iter_chunk_quote_analyses(
        chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(get_params(mode)), style=""))


def get_decisions(chunks, mode):
    """-> per chunk ((type, text) rows or None, label, reason), as the run decides them before it asks the model."""
    with contextlib.redirect_stdout(io.StringIO()):
        found = tp.get_step1_quote_decisions(chunks, get_params(mode))
    return [(rows and [(row["type"], row["text"]) for row in rows], label, reason) for rows, label, reason in found]


def get_rows(chunks, mode):
    return [rows for rows, _, _ in get_decisions(chunks, mode)]


def get_role(rows, words):
    """-> the type of the row with `words`, or None for a chunk that the model decides."""
    return rows and next(kind for kind, text in rows if words in text)


def make_rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


def get_client(reply):
    """-> a model that always answers with these rows, or with text that is no JSON."""
    message = SimpleNamespace(content=reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False))
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)
    return client


def is_accepted(chunk, rows, mode):
    return pq.get_segment_chunk_quality(chunk, rows, get_analyses([chunk], mode)[0], get_params(mode))["passed"]


def is_resumed(chunks, mode, rows, labels, counts=None):
    params = get_params(mode)
    with contextlib.redirect_stdout(io.StringIO()):
        expected = tp.get_step1_quote_resolutions(chunks, params)
        labels = labels or tp.get_missing_resolutions(expected)
        return pq.is_completed_prefix_matching(
            make_rows(*rows), chunks, len(chunks), auto_quote_roles=tp.get_segment_auto_quote_policy(params),
            segment_controls=params, quote_resolutions=expected, resolutions=labels, segment_chunk_counts=counts)


class UnclosedQuoteTests(unittest.TestCase):
    """(a) An opener without a closer."""

    def test_the_next_paragraph_is_never_speech_by_the_marks_alone(self):
        for opener, _ in STYLES:
            chunk = f"{opener}{WAIT}\n\nThe wind picked up. Nobody answered."
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(opener=opener, mode=mode):
                    self.assertEqual([None], get_rows([chunk], mode))
            with self.subTest(opener=opener, mode="quotes"):
                self.assertEqual([[(S, WAIT), (N, "The wind picked up. Nobody answered.")]], get_rows([chunk], "quotes"))

    def test_the_narration_goes_on_in_later_chunks(self):
        chunks = ['"Wait for me, she called.\n\nThe wind picked up.', "Nobody answered.\n\nHe locked the gate.", "It was late."]
        self.assertEqual([[(S, "Wait for me, she called."), (N, "The wind picked up.")],
                          [(N, "Nobody answered.\n\nHe locked the gate.")], [(N, "It was late.")]], get_rows(chunks, "quotes"))
        for mode in ("auto", "lexical"):
            self.assertEqual([None] * 3, get_rows(chunks, mode))

    def test_the_speeches_after_it_keep_their_own_marks(self):
        # A straight mark opens or closes. With the lost closer still open, every later pair was read inside out.
        for opener, closer in STYLES:
            chunks = [f"{opener}Wait for me, she called.\n\nThe wind picked up.",
                      f"He turned. {opener}Hi,{closer} Bob said.\n\nShe left. {opener}Bye,{closer} Ann said."]
            with self.subTest(opener=opener):
                self.assertEqual([(N, "He turned."), (S, "Hi,"), (N, "Bob said.\n\nShe left."), (S, "Bye,"), (N, "Ann said.")],
                                 get_rows(chunks, "quotes")[1])

    def test_a_new_speech_in_the_same_chunk_is_a_turn_of_its_own(self):
        for opener, closer in STYLES:
            for middle, want in ((f"\n\n{opener}Who is there?{closer} Tom asked.", [(S, "Who is there?"), (N, "Tom asked.")]),
                                 (f" {opener}Hi,{closer} Bob said.", [(S, "Hi,"), (N, "Bob said.")])):
                chunk = f"{opener}Wait for me, she called.\n\nThe wind picked up.{middle}"
                with self.subTest(opener=opener, middle=middle):
                    self.assertEqual([(S, "Wait for me, she called."), (N, "The wind picked up."), *want],
                                     get_rows([chunk], "quotes")[0])
                    self.assertEqual([None], get_rows([chunk], "auto"))
                    self.assertEqual([None], get_rows([chunk], "lexical"))

    def test_two_lost_closers_end_two_speeches(self):
        chunk = "“Wait, she called.\n\nThe wind picked up.\n\nHe said, “Hurry.\n\nNobody came."
        self.assertEqual([(S, "Wait, she called."), (N, "The wind picked up.\n\nHe said,"), (S, "Hurry."), (N, "Nobody came.")],
                         get_rows([chunk], "quotes")[0])

    def test_lexical_does_not_settle_a_lost_closer_inside_one_paragraph(self):
        # Auto leaves this chunk to the model. Lexical gave the tag and the narration to the first speaker.
        for opener, closer in (("“", "”"), ("«", "»")):
            chunk = f"{opener}Wait for me, she called. The wind picked up. {opener}Who is there?{closer} Tom asked."
            with self.subTest(opener=opener):
                self.assertEqual([None], get_rows([chunk], "auto"))
                self.assertEqual([None], get_rows([chunk], "lexical"))

    def test_a_speech_that_closes_later_keeps_its_paragraphs(self):
        cases = {
            "letter": (["He read the letter aloud: “Dear Ann,\n\nAll is well here.\n\nYour brother, Tom.”"],
                       ("Dear Ann", "All is well", "Your brother")),
            "letter over a cut": (["He read the letter aloud: “Dear Ann,\n\nAll is well here.", "Your brother, Tom.”\n\nShe folded it."],
                                  ("Dear Ann", "All is well", "Your brother")),
            "letter over two cuts": (["He read: “Dear Ann,\n\nAll is well here.", "The hens are fat.", "Your brother, Tom.”"],
                                     ("Dear Ann", "All is well", "The hens", "Your brother")),
            "straight": (['"I walked for days.\n\nThen it rained.\n\nIt never stopped," Tom said.'],
                         ("I walked", "Then it rained", "It never stopped")),
            "straight over a cut": (['"I walked for days.\n\nThen it rained.', 'It never stopped," Tom said.'],
                                    ("I walked", "Then it rained", "It never stopped")),
            "with a nested title": (["“I walked for days.\n\nThen I read ‘Hamlet’ twice.", "It never stopped,” Tom said."],
                                    ("I walked", "Then I read", "It never stopped")),
            "closed by a mark of another kind": (["“I walked for days.", 'It never stopped," Tom said.'], ("I walked", "It never stopped")),
            "opened by a mark of another kind": (['"I walked for days.', "It never stopped,” Tom said."], ("I walked", "It never stopped")),
        }
        for name, (chunks, words) in cases.items():
            rows = [row for part in get_rows(chunks, "quotes") for row in part]
            for word in words:
                with self.subTest(name=name, word=word):
                    self.assertEqual(S, get_role(rows, word))
            if "Tom said." in chunks[-1]:
                self.assertEqual((N, "Tom said."), rows[-1])

    def test_a_letter_that_lost_its_closer_runs_to_the_next_quotation(self):
        # The line that opens it is only a start, so the speech can't end there.
        body = ["All is well here.", "Your brother, Tom."]
        for lead in ("Dear Ann,", "Dear Ann:", "Dear Ann,—", "Dear Ann –", "_Dear Ann:_"):
            for cut in range(4):
                parts = [f"She read: “{lead}", *body, "“Is that all?” Bob asked.", "Rain fell."]
                chunks = ["\n\n".join(part) for part in (parts[:cut], parts[cut:]) if part]
                with self.subTest(lead=lead, cut=cut):
                    rows = [row for part in get_rows(chunks, "quotes") for row in part]
                    self.assertEqual([(S, text) for text in body],
                                     [(kind, text) for kind, joined in rows for text in joined.split("\n\n") if text in body])
                    self.assertEqual([(S, "Is that all?"), (N, "Bob asked.\n\nRain fell.")], rows[-2:])
                for mode in ("auto", "lexical"):
                    self.assertIn(None, get_rows(chunks, mode))
        # With no later quotation, nothing says that the narration is a letter.
        self.assertEqual([(N, "She read:"), (S, "Dear Ann,"), (N, "Rain fell.\n\nNobody came.")],
                         get_rows(["She read: “Dear Ann,\n\nRain fell.\n\nNobody came."], "quotes")[0])

    def test_each_part_of_a_chunk_is_read_as_any_other_text(self):
        cases = {
            "a turn in single quotes": (["“Wait, she called.\n\nThe wind rose. ‘Hi,’ Bob said."],
                                        [(S, "Wait, she called."), (N, "The wind rose."), (S, "Hi,"), (N, "Bob said.")]),
            "a speech lost in the chunk that closes another": (
                ["“I am well.\n\nRain fell.", "It stopped,” Tom said. “Wait, Bob said.\n\nNobody came."],
                [(S, "It stopped,"), (N, "Tom said."), (S, "Wait, Bob said."), (N, "Nobody came.")]),
            "a speech in other marks behind two lost ones": (
                ["「Go", 'Rain fell.\n\n"Go on\n\n「Go', "on.」 Rain."], [(S, "on."), (N, "Rain.")]),
            "a letter behind a lost speech": (
                ["“Wait, Bob said.\n\nRain fell. “Dear Ann,\n\nAll is well.", "The hens are fat.", "Yours, Tom.”"],
                [(S, "Yours, Tom.")]),
        }
        for name, (chunks, want) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(want, get_rows(chunks, "quotes")[-1])
        self.assertEqual([(S, "The hens are fat.")], get_rows(chunks, "quotes")[1])
        # A mark without words stays with the speech that it stands in.
        self.assertEqual([(S, "“"), (N, "Rain fell.")], get_rows(["“Go on with the rest,", "“\n\nRain fell."], "quotes")[1])

    def test_each_part_of_a_chunk_has_its_own_neighbours(self):
        chunks = ["It was cold. “Wait, she called.\n\nThe wind rose.", "Rain fell."]
        reads = []
        original = roxy_system_quotes._analyze_chunk_quotes

        def analyze(chunk, context, *args):
            reads.append((chunk, context))
            return original(chunk, context, *args)

        with patch.object(roxy_system_quotes, "_analyze_chunk_quotes", analyze):
            list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))
        head, tail = "It was cold. “Wait, she called.\n\n", "The wind rose."
        contexts = {chunk: context for chunk, context in reads}
        self.assertEqual((tail, True), (contexts[head]["next_head"], contexts[head]["allow_open_end"]))
        self.assertEqual((head, chunks[1], 0), tuple(
            contexts[tail][key] for key in ("previous_tail", "next_head", "initial_depth")))
        # The marks prove that the last chunk is narration, so the doubt of the analysis is not its own.
        self.assertFalse(contexts[chunks[1]]["unverified_continuation"])

    def test_the_cut_plan_and_a_run_with_angle_brackets_keep_their_reading(self):
        # The cuts of a saved book were made with the open speech, and only the full reading masks HTML attributes.
        chunk = "“Wait for me, she called.\n\nThe wind picked up."
        plan = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, earlier_reading=True))
        self.assertNotIn(pq.UNCLOSED_REGIONS_KEY, plan)
        angle = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, bracket_roles={"angle": "system"}))
        self.assertIsNone(angle[pq.UNCLOSED_REGIONS_KEY])

    def test_the_text_before_the_first_chunk_says_whether_a_letter_goes_on(self):
        chunk = "All is well.\n\n“Who?” Tom asked."
        for tail, role in (("She read: “Dear Ann,", S), ("He said, “Wait.", N)):
            analysis = next(pq.iter_chunk_quote_analyses([chunk, "Dear Bob,"], auto_quote_roles=False, initial_depth=1,
                                                         initial_outer_opener="“", previous_tail=tail))
            rows, _ = tp.quote_regions_decision("quotes", chunk, analysis, auto_quote_roles=False)
            with self.subTest(tail=tail):
                self.assertEqual([role, S, N], [row["type"] for row in rows])

    def test_a_reopened_speech_stays_one_turn(self):
        cases = {
            "curly": ["“I walked for days.\n\n“Then it rained,” Tom said."],
            "straight": ['"I walked for days.\n\n"Then it rained," Tom said.'],
            "corner": ["「長い話だ。\n\n「雨が降った」と彼は言った。"],
            "cut": ["“I walked for days.", "“Then it rained,” Tom said."],
        }
        for name, chunks in cases.items():
            for mode in ("auto", "lexical", "quotes"):
                with self.subTest(name=name, mode=mode):
                    rows = get_rows(chunks, mode)
                    if name != "cut" or mode == "quotes":
                        self.assertNotIn(None, rows)  # A cut before the repeated opener is a question for the model.
                        self.assertEqual([S, S, N], [kind for part in rows for kind, _ in part])
                    self.assertEqual({S}, {kind for part in rows for kind, text in part or ()
                                           if "Tom said" not in text and "彼は" not in text})

    def test_a_speech_whose_mark_is_not_known_keeps_its_reading(self):
        # Without its opener nobody can say which mark closes it.
        for chunk in ("Rain fell.\n\nNobody came.", "“Rain fell,” Tom said."):
            analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, initial_depth=1))
            with self.subTest(chunk=chunk):
                self.assertIsNone(analysis[pq.UNCLOSED_REGIONS_KEY])
                self.assertEqual((None, None), tp.quote_regions_decision("lexical", chunk, analysis, auto_quote_roles=POLICY))

    def test_the_reply_may_give_the_next_paragraph_to_the_narrator(self):
        chunk = f"“{WAIT}\n\nThe wind picked up. Nobody answered."
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(mode=mode):
                self.assertTrue(is_accepted(chunk, make_rows((S, WAIT), (N, "The wind picked up. Nobody answered.")), mode))

    def test_the_search_for_a_closer_reads_the_book_once(self):
        # Reading on to the end of the book from every chunk would be quadratic.
        lost = ['He said, “Wait.\n\nThe wind picked up and “the gate” swung.'] * 3000
        letter = ["He read: “Dear Ann,\n\nAll is well."] + ["The hens are fat."] * 3000 + ["Your brother, Tom.”"]
        for chunks in (lost, letter):
            with self.subTest(chunks=chunks[0]):
                self.assertLess(self.count_read_letters(chunks), 4 * sum(map(len, chunks)))

    def count_read_letters(self, chunks):
        reads = []
        original = roxy_system_quotes.find_speech_closer

        def find(texts, *args, **options):
            def count():
                for text in texts:
                    reads.append(len(text))
                    yield text
            return original(count(), *args, **options)

        with patch.object(roxy_system_quotes, "find_speech_closer", find):
            list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))
        return sum(reads)


class SpeechCloserTests(unittest.TestCase):
    """`find_speech_closer` reads the text behind the paragraph that a speech was opened in."""

    def check(self, want, texts, opener="“", **options):
        with self.subTest(texts=texts, opener=opener):
            self.assertEqual(want, roxy_single_quote_spans.find_speech_closer(texts, opener, **options))

    def test_the_closer_and_where_it_is(self):
        self.check((0, 17), ["It never stopped,” Tom said."])
        self.check((1, 11), ["The wind rose.", "It stopped,” he said."])
        self.check((0, 7), ["Er kam.“ Sie ging."], "„")
        self.check((0, 7), ["Er kam.” Sie ging."], "„")
        self.check((0, 7), ["Er kam.“Sie ging."], "„")

    def test_an_inner_quotation_ends_in_its_own_paragraph(self):
        self.check((0, 35), ["I read “Hamlet” twice.\n\nIt stopped,” he said."])
        self.check((0, 35), ['I read "Hamlet" twice.\n\nIt stopped," he said.'], '"')
        self.check(None, ["I read “Hamlet twice.\n\nIt stopped,” he said."])
        self.check(None, ["I read “Hamlet twice.", "It stopped,” he said."])
        self.check(None, ["I read “Hamlet twice.\n\nIt stopped,” he said.” Rain fell."])

    def test_a_mark_of_another_kind_closes_what_it_did_not_open(self):
        self.check((0, 9), ['the rest," he said.'])
        self.check((0, 9), ["the rest,” he said."], '"')
        self.check((0, 9), ["the rest,“ he said."])  # an opener where only a closer can stand
        self.check((0, 13), ["«Hi» he said.”"])
        self.check((0, 25), ['I read "Hamlet" and more," he said.'])
        self.check((0, 20), ["『「A」 and B』 are one.」"])
        self.check((0, 15), ["Rain fell „No“.” he said."])  # the German closer looks like our opener
        self.check((0, 17), ["It was late „No“.”"], '"')
        self.check((0, 20), ["„A“ or „B“ is right,” he said."])
        self.check((0, 21), ['I read "Hamlet twice,” he said.'])  # our closer ends no quotation of another kind
        self.check((0, 47), ['I read "Hamlet twice.\n\nI read „Faust“ and more," he said.'])
        self.check((0, 10), ["彼は『はい』と言った」と書いた。"], "「")
        self.check((0, 34), ['I read "Hamlet twice.\n\nIt stopped," he said.'])  # its own opener is in another paragraph
        self.check((1, 11), ['I read "Hamlet twice.', 'It stopped," he said.'])
        self.check((0, 22), ['I read “Hamlet" twice,” he said.'])
        self.check(None, ['I read “Hamlet twice.\n\nIt stopped," he said.'])

    def test_an_opened_paragraph_is_the_next_turn(self):
        self.check(None, ["“Who?” Tom asked."])
        self.check(None, ["“Who?” Tom asked.” Rain fell."])
        self.check(None, ["The wind rose.\n\n“Who?” Tom asked."])
        self.check(None, ["The wind rose.", '"Who?" Tom asked.'], '"')

    def test_the_next_quotation_ends_a_speech_that_had_only_started(self):
        self.check((0, 12), ["I am well.\n\n“Who?” Tom asked."], is_lead_in=True)
        self.check((1, 0), ["I am well.", "“Who?” Tom asked."], is_lead_in=True)
        self.check(None, ["I am well.", "Rain fell."], is_lead_in=True)

    def test_a_speech_that_nothing_closes(self):
        self.check(None, [])
        self.check(None, ["The wind rose.", "Nobody came."])
        self.check(None, ["The wind rose. He said “no” and left."])

    def test_an_inch_mark_closes_nothing(self):
        self.check((0, 29), ['I cut 6" of rope and it held," he said.'], '"')
        self.check((0, 29), ["I cut 6” of rope and it held,” he said."])
        self.check((0, 29), ['I cut 6" of rope and it held,” he said.'])

    def test_a_straight_mark_that_shows_no_direction_counts_as_the_closer(self):
        self.check((0, 3), ['He " said'], '"')
        self.check((0, 15), ['I read "Hamlet " twice," he said.'], '"')

    def test_directional_openers_and_paragraph_initial_right_curly_never_close(self):
        self.check(None, ["Il a lu l'« autre » hier.\n\nLa pluie tomba."], "«")
        self.check((0, 27), ["Il dit —« Bonjour ».\n\nNon, » dit-il."], "«")
        self.check(None, ["--«¡Qué sorpresa!--\n\nLa lluvia cayó."], "«")
        self.check(None, ["他驚訝道：「\n這件事完了」\n\n雨下了。"], "「")
        self.check(None, ["説明「、」がある\n\n雨だった。"], "「")
        self.check(None, ["He said—“‘No’”.\n\nRain fell."], "“")
        self.check(None, ["The wind rose.\n\n”Who is there?” Tom asked."], "“")
        self.check(None, ["I read “Hamlet twice.", "It stopped,” he said.” Rain fell."], "“")
        # Inside open speech, a digit-preceded quote without a later closer ends the speech (`inside_speech=True`).
        self.check((0, 16), ['I reached page 6" he said.'], '"')

    def test_what_stands_behind_a_curly_opener_shows_a_misprint(self):
        self.check((0, 13), ["But I was so—“ he said."])
        self.check((0, 9), ["It rained“."])
        self.check((0, 17), ["»—Then it rained.» he said."], '"')
        # A quotation or a reply follows, so the mark opens one.
        for text in ("She said—“ ‘No.’ Rain fell.", "She said, “...no and left.", "She said:“...no and left.", "(“ Go) he said."):
            self.check(None, [text])
        for opener, closer in (*STYLES, ("»", "«"), ("„", "“"), ("「", "」"), ("『", "』")):
            self.check(None, [f"He said—“ {opener}No{closer}\n\nWait still.”"])
        self.check(None, ["»—Then it rained."], '"')  # a paragraph that a mark starts goes on with a speech

    def test_many_unclosed_openers_in_one_chunk_stay_linear(self):
        original = roxy_system_quotes._analyze_chunk_quotes
        for lost in ("“Wait {0}, she called.\n\nNarration {0}.", "He said “wait {0}.\n\nNarration {0}."):
            chunk = "\n\n".join(lost.format(i) for i in range(120))
            reads = []

            def count(text, *args, reads=reads):
                reads.append(len(text))
                return original(text, *args)

            with self.subTest(lost=lost), patch.object(roxy_system_quotes, "_analyze_chunk_quotes", count):
                rows = get_rows([chunk], "quotes")[0]
                self.assertLess(sum(reads), 6 * len(chunk))
                self.assertEqual([(N, f"Narration {i}.") for i in range(120)],
                                 [(kind, part) for kind, text in rows for part in re.findall(r"Narration \d+\.", text)])
        # A closed carried speech followed by a new unclosed opener in the same chunk must still cut narration.
        rows = get_rows(["“First speech", "ends here.” He paused. “Second speech\n\nRain fell."], "quotes")
        self.assertEqual((N, "Rain fell."), rows[1][-1])
        self.assertEqual("unclosed_quote", get_decisions(["“Wait, she called.\n\nRain fell."], "quotes")[0][2])

    def test_many_unclosed_openers_in_one_chunk_take_little_memory(self):
        # Each reading holds the text around its part, so all of them together grew with the square of the chunk.
        chunk = "\n\n".join(f"“Wait {i}, she called.\n\nNarration {i}." for i in range(400))
        get_analyses([chunk], "quotes")  # fills the caches
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            get_analyses([chunk], "quotes")
            peak = tracemalloc.get_traced_memory()[1] - before
        finally:
            if not was_tracing:
                tracemalloc.stop()
        self.assertLess(peak, 150 * len(chunk))  # about 43 times the chunk now, and 880 times with every reading kept

    def test_an_empty_chunk_behind_a_lost_closer_is_narration(self):
        speech, narration = [(S, "Open"), (N, "Rain fell.")], [(N, "Next.")]
        for chunks, want in (
                (["“Open\n\nRain fell.", ""], [speech, [(N, "")]]),
                (["“Open\n\nRain fell.", "", "", "Next."], [speech, [(N, "")], [(N, "")], narration]),
                (["“Open\n\nRain fell.", "\n\n  ", "Next."], [speech, [(N, "")], narration]),
                (["", "“Open\n\nRain fell."], [[(N, "")], speech])):
            with self.subTest(chunks=chunks):
                self.assertEqual(want, get_rows(chunks, "quotes"))

    def test_the_rows_of_a_part_say_whether_its_speech_is_still_open(self):
        # `“she left”` alone would close the German speech. In its whole part it is a quoted term.
        chunks = ["Rain fell.\n\n„Wait!\n\n„She left!", "He slept?\n\n„He slept?“ she said.\n\nRain fell… „Go.“ he said. "
                  "It was late.\n\n„Rain fell!\n\nI know —“the gate swung” too.\n\nWe go home!“\n\n„She left.\n\n"
                  "Nobody came “she left” too.", "The gate swung.“"]
        self.assertEqual([(S, "The gate swung.")], get_rows(chunks, "quotes")[2])

    def test_the_closer_of_one_speech_never_stands_for_the_next(self):
        # The next speech opens before, at or behind the mark that the last search found, with no narration between them.
        for chunks, narration in (
                (['"It was late,\n\nhe knew”".\n\nRain fell.'], "Rain fell."),
                (["It was late.“\n\nRain fell.", "Nobody came.“\n\nThe gate swung."], "The gate swung."),
                (['"It was late,\n\nRain fell. "Nobody came."\n\nThe gate swung.\n\n"He left'], "The gate swung.")):
            with self.subTest(chunks=chunks):
                self.assertEqual(N, get_role(get_rows(chunks, "quotes")[-1], narration))

    def test_a_quotation_that_can_stand_inside_the_speech_ends_nothing(self):
        # On labelled novels, an end here lost more speech than it saved narration. Auto and Lexical ask the model.
        letter = "“I expect an answer.\n\n“It is late.\n\nYours faithfully,\n“JOHN HALL.”\n\nHe folded it."
        rows = get_rows([letter], "quotes")[0]
        self.assertEqual((S, "Yours faithfully, JOHN HALL."), (rows[-2][0], " ".join(rows[-2][1].split())))
        self.assertEqual((N, "He folded it."), rows[-1])
        for mode in ("auto", "lexical"):
            self.assertIsNone(get_rows([letter], mode)[0])


class QuotedTermTests(unittest.TestCase):
    """(b) A quoted word or phrase inside narration."""

    # Not one of these is a speech. The first group has a role that Auto's rules settle, the second goes to the model.
    TERMS = (
        ('He had heard the word "tomorrow" so often that it meant nothing now.', "tomorrow"),
        ('Nobody on the farm ever used the word "tomorrow" lightly.', "tomorrow"),
        ('Each page repeated "DRAFT" in red.', "DRAFT"),
        ("The jars were marked “sugar” in blue.", "sugar"),
        ("The so-called “experts” had all gone home.", "experts"),
        ("She was no “hero” to the men who knew her.", "hero"),
        ("The “urgent” letter lay on the desk for a week.", "urgent"),
        ("They called it “the long winter” ever after.", "the long winter"),
    )
    SPEECH = (
        ('"No." She shut the door.', "No."),
        ("“Tomorrow,” she said.", "Tomorrow,"),
        ("She said “no” and left.", "no"),
        ("“He used the word ‘tomorrow’ again,” Ann said.", "He used the word"),
    )
    # A quoted thought or an imitation is that character's turn (owner rule), never the narrator's.
    THOUGHTS = (
        ('Mara thought, "I should have stayed home."', "I should have stayed home."),
        ('Bob mimicked the guard, "Halt!"', "Halt!"),
        ('Alice mimicked, "We are fine."', "We are fine."),
        ("“We are fine,” Tom echoed in a high voice.", "We are fine,"),
    )

    def test_the_marks_alone_never_make_a_term_speech(self):
        for text, term in self.TERMS:
            for mode in ("auto", "lexical"):
                with self.subTest(text=text, mode=mode):
                    self.assertIn(get_role(get_rows([text], mode)[0], term), (N, None))

    def test_lexical_keeps_a_split_whose_marks_pair(self):
        # Auto asks about both. An earlier version settled them, and no mark of a speech is lost.
        reopened = ["“I walked for days.", "“Then it rained,” Tom said."]
        stray = ["He was tired.” “Go,” she said."]
        two_strays = ["He was tired.” Rain fell.” “Go,” she said."]
        for chunks, want in ((reopened, [(S, "Then it rained,"), (N, "Tom said.")]),
                             (stray, [(N, "He was tired."), (S, "Go,"), (N, "she said.")]),
                             (two_strays, [(N, "He was tired. Rain fell."), (S, "Go,"), (N, "she said.")])):
            with self.subTest(chunks=chunks):
                self.assertEqual("auto_quote_unverified", get_decisions(chunks, "auto")[-1][2])
                self.assertEqual(want, get_rows(chunks, "lexical")[-1])
                # A term in the same chunk is still a question.
                self.assertIsNone(get_rows([*chunks[:-1], f"{chunks[-1]} She was no “hero” to them."], "lexical")[-1])

    def test_lexical_asks_nothing_about_a_term_that_it_narrates(self):
        for text in ("The ship was known as “Star” then. “Go,” Tom said.", "She put the tea ‘to draw’. “Go,” Tom said."):
            with self.subTest(text=text):
                self.assertEqual([None], get_rows([text], "auto"))
                rows = get_rows([text], "lexical")[0]
                self.assertEqual([(S, "Go,"), (N, "Tom said.")], rows[-2:])
                self.assertEqual({N}, {kind for kind, _ in rows[:-2]})
        # A heading that may be a speaker, or a single mark that never closes, is still a question.
        for text in ("The ship was known as “Star” then.\n\nChapter II\n\n“Go!” Tom said.", "They knew it as ‘Star. “Go,” Tom said."):
            with self.subTest(text=text):
                self.assertIsNotNone(pq.get_lexical_question(text, get_analyses([text], "lexical")[0]))
                self.assertEqual([None], get_rows([text], "lexical"))

    def test_lexical_asks_nothing_about_what_somebody_told_her(self):
        # Auto leaves these words to the model (#4305). The lexical rules know them as speech.
        for text, words in (("He asked her “Where are you going?” She only laughed.", "Where are you going?"),
                            ("He told her “no, only the old one,” and left.", "no, only the old one,")):
            for style in ("“”", '""'):
                chunk = text.replace("“", style[0]).replace("”", style[1])
                with self.subTest(chunk=chunk):
                    self.assertEqual([None], get_rows([chunk], "auto"))
                    self.assertEqual([(N, S, N)], [tuple(kind for kind, _ in rows) for rows in get_rows([chunk], "lexical")])
                    # Another quotation can still be a question. The model then decides hers too, as in Auto.
                    asked = chunk + " Nobody liked the “new way” of doing things."
                    self.assertEqual([None], get_rows([asked], "lexical"))
                    for role in (S, N):
                        lead, tail = chunk.split(style[0] + words + style[1])
                        rows = make_rows((N, lead.strip()), (role, words), (N, tail.strip()), (N, "Nobody liked the new way of doing things."))
                        self.assertEqual((True, True), (is_accepted(asked, rows, "auto"), is_accepted(asked, rows, "lexical")))
        # Without a verb of speech these rules still narrate her quotation.
        self.assertEqual([[(N, "He turned to her"), (N, "You should go."), (N, "She nodded.")]],
                         get_rows(["He turned to her “You should go.” She nodded."], "lexical"))

    def test_lexical_asks_about_the_words_on_a_sign_as_auto_does(self):
        # Auto leaves a described sign to the model (#4289). Lexical voiced it.
        text = "There was a rusty “Keep out!” sign on the gate."
        reasons = [get_decisions([text], mode)[0] for mode in ("auto", "lexical")]
        self.assertEqual((None, None, "auto_quote_role_undecided"), reasons[0])
        self.assertEqual(reasons[0], reasons[1])
        for role in (S, N):
            rows = make_rows((N, "There was a rusty"), (role, "Keep out!"), (N, "sign on the gate."))
            self.assertTrue(is_accepted(text, rows, "lexical"))

    def test_a_compact_reply_never_hides_a_tagged_speech(self):
        # Beside a quotation that lexical settles, and beside one that it asks about (#4419).
        for text in ("He asked her “Ready?” ", "The matter of “honour” came up again. "):
            for system in (False, True):
                params = replace(get_params("lexical"), pass1_format="compact", model_system=system)
                chunk, attempts = text + "‘Keep going,’ Inez said.", []
                reply = [{"n": n, "type": N} for n in range(1, len(compact_pass1.split_units(chunk)) + 1)]
                with self.subTest(chunk=chunk, system=system), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual([], compact_pass1.segment_chunk_compact(
                        get_client(reply), "stub", chunk, params, attempt_sink=attempts))
                    self.assertEqual(1, len(attempts))
                    self.assertTrue(attempts[0]["failure_codes"])

    def test_lexical_still_finishes_a_book_with_dash_dialogue(self):
        # Auto's gate refuses the right reply for a term beside a dash turn, so a question there would stop the book.
        for text in ("El llamado «experto» se fue.\n\n—Vámonos —dijo Luis.", "The “hero” had left.\n\n—Let’s go, Tom said."):
            with self.subTest(text=text):
                self.assertEqual([None], get_rows([text], "auto"))
                self.assertEqual("quote_presegmented", get_decisions([text], "lexical")[0][1])

    def test_a_term_beside_a_speech_does_not_become_one(self):
        for text, term in self.TERMS:
            for mode in ("auto", "lexical"):
                with self.subTest(text=text, mode=mode):
                    rows = get_rows([f"{text}\n\n“Wait here,” Mara said."], mode)[0]
                    self.assertIn(get_role(rows, term), (N, None))

    def test_speech_and_quoted_thought_are_never_narrated(self):
        for text, words in self.SPEECH + self.THOUGHTS:
            for mode in ("auto", "lexical", "quotes"):
                with self.subTest(text=text, mode=mode):
                    self.assertIn(get_role(get_rows([text], mode)[0], words), (S, None))

    def test_the_marks_still_settle_a_plain_reply(self):
        for text, words in self.SPEECH[:3]:
            for mode in ("auto", "lexical", "quotes"):
                with self.subTest(text=text, mode=mode):
                    self.assertEqual(S, get_role(get_rows([text], mode)[0], words))

    def test_lexical_settles_no_quote_that_auto_reads_another_way(self):
        texts = [text for text, _ in self.TERMS + self.SPEECH + self.THOUGHTS]
        for text in texts:
            auto, lexical = (get_decisions([text], mode)[0] for mode in ("auto", "lexical"))
            with self.subTest(text=text):
                if auto[0] is not None:
                    self.assertEqual(auto[0], lexical[0])
                elif lexical[0] is not None:
                    self.assertNotIn(S, [kind for kind, _ in lexical[0]])

    def test_a_book_with_the_first_auto_roles_still_asks_about_a_term(self):
        text = 'Each page repeated "DRAFT" in red.'
        policy = roxy_single_quote_spans.LEGACY_AUTO_QUOTE_ROLES
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=policy, style=""))
        self.assertEqual((None, None, "auto_quote_roles_legacy"), tp.quote_regions_decision(
            "auto", text, analysis, auto_quote_roles=policy, with_reason=True))

    def test_the_gate_takes_a_term_in_its_sentence_and_refuses_it_as_speech(self):
        text, split = 'Each page repeated "DRAFT" in red.', ("Each page repeated", "DRAFT", "in red.")
        for mode in ("auto", "lexical"):
            with self.subTest(mode=mode):
                self.assertTrue(is_accepted(text, make_rows((N, text)), mode))
                self.assertTrue(is_accepted(text, make_rows(*zip((N, N, N), split, strict=True)), mode))
                self.assertFalse(is_accepted(text, make_rows(*zip((N, S, N), split, strict=True)), mode))

    def test_the_gate_leaves_an_open_term_to_the_reply(self):
        text = "She was no “hero” to the men who knew her."
        for mode in ("auto", "lexical"):
            for rows in ([(N, text)], [(N, "She was no"), (S, "hero"), (N, "to the men who knew her.")]):
                with self.subTest(mode=mode, rows=rows):
                    self.assertTrue(is_accepted(text, make_rows(*rows), mode))

    def test_the_gate_keeps_a_speech_beside_a_term(self):
        text = "She was no “hero” to them. “Wait here,” Mara said."
        for mode in ("auto", "lexical"):
            with self.subTest(mode=mode):
                self.assertTrue(is_accepted(text, make_rows(
                    (N, "She was no “hero” to them."), (S, "Wait here,"), (N, "Mara said.")), mode))
                self.assertFalse(is_accepted(text, make_rows((N, text)), mode))

    def test_lexical_asks_about_a_term_as_auto_does(self):
        text = "She was no “hero” to the men who knew her."
        for reply in ([(N, text)], [(N, "She was no"), (S, "hero"), (N, "to the men who knew her.")]):
            seen = {}
            for mode in ("auto", "lexical"):
                client, labels = get_client(make_rows(*reply)), []
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.segment_chunk_adaptively(client, "stub", text, get_params(mode), resolution_sink=labels)
                calls = client.chat.completions.create.call_args_list
                seen[mode] = (rows, labels, len(calls), [call.kwargs["messages"] for call in calls])
            with self.subTest(reply=reply):
                self.assertEqual((make_rows(*reply), ["clean"], 1), seen["auto"][:3])
                self.assertEqual(seen["auto"], seen["lexical"])

    def test_lexical_asks_as_auto_on_the_other_request_paths(self):
        text = "She was no “hero” to the men who knew her."
        paths = {
            "context": lambda client, mode: tp.rescue_chunk_with_context(
                client, "stub", ["It was cold.", text, "She left."], 1, get_params(mode), windows=[200],
                quote_analysis=get_analyses([text], mode)[0]),
            "compact": lambda client, mode: compact_pass1.segment_chunk_compact(client, "stub", text, get_params(mode)),
        }
        replies = {"context": make_rows((N, text)), "compact": [{"n": 1, "type": N}]}
        for name, call in paths.items():
            seen = []
            for mode in ("auto", "lexical"):
                client = get_client(replies[name])
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = call(client, mode)
                seen.append((rows, [request.kwargs["messages"] for request in client.chat.completions.create.call_args_list]))
            with self.subTest(path=name):
                self.assertTrue(seen[0][0])
                self.assertEqual(seen[0], seen[1])
        # The gate is that of Auto too: it refuses a term that its rules narrate.
        for mode in ("auto", "lexical"):
            with contextlib.redirect_stdout(io.StringIO()):
                rows = compact_pass1.segment_chunk_compact(
                    get_client([{"n": 1, "type": N}]), "stub", 'Each page repeated "DRAFT" in red.', get_params(mode))
            self.assertEqual([], rows, mode)
        # Without both quote controls Auto has no roles to ask about.
        analysis = get_analyses([text], "lexical")[0]
        for controls in ({"quoted_must_be_spoken": False}, {"unquoted_must_be_narrator": False}):
            params = replace(get_params("lexical"), **controls)
            self.assertEqual((params, analysis), sylphiette_segment_step.get_question_params(text, params, analysis))
        params, reading = sylphiette_segment_step.get_question_params(
            text, replace(get_params("lexical"), auto_quote_roles=False), analysis)
        self.assertEqual(("auto", True), (params.segmentation, params.auto_quote_roles))
        self.assertTrue(reading["auto_quote_spans"])

    def test_lexical_splits_a_failed_chunk_as_auto_does(self):
        filler = "The road ran on past the mill and the low stone wall. " * 8
        halves = [f"She was no “hero” to them. {filler}".strip(), f"{filler}They marked it “sugar” in blue."]
        text = "\n\n".join(halves)

        def reply(**request):
            prompt = request["messages"][-1]["content"]
            half = next((half for half in halves if text not in prompt and half in prompt), None)
            content = json.dumps([{"type": N, "text": half}], ensure_ascii=False) if half else "no answer"
            return get_client(content).chat.completions.create()

        seen = []
        for mode in ("auto", "lexical"):
            client, labels = Mock(), []
            client.chat.completions.create.side_effect = reply
            with contextlib.redirect_stdout(io.StringIO()):
                rows = tp.segment_chunk_adaptively(client, "stub", text, get_params(mode), resolution_sink=labels)
            seen.append((rows, labels, [call.kwargs["messages"] for call in client.chat.completions.create.call_args_list]))
        self.assertEqual((make_rows(*((N, half) for half in halves)), ["adaptive_split"]), seen[0][:2])
        self.assertEqual(seen[0], seen[1])

    ROAD = ("The road ran on past the mill and the low stone wall. " * 17).strip()

    def split_chunk(self, paragraphs, replies, mode="lexical"):
        """-> (rows, labels, asked): what a run does when the model fails on every text that has no entry in `replies`."""
        asked, labels = [], []

        def reply(**request):
            prompt = request["messages"][-1]["content"]
            text = max((text for text in texts if text in prompt), key=len, default=None)
            asked.append(text)
            answers = replies.get(text) or ["no answer"]
            return get_client(answers.pop(0) if len(answers) > 1 else answers[0]).chat.completions.create()

        texts = ["\n\n".join(paragraphs[a:b]) for a in range(len(paragraphs)) for b in range(a + 1, len(paragraphs) + 1)]
        client, chunk = Mock(), "\n\n".join(paragraphs)
        client.chat.completions.create.side_effect = reply
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(client, "stub", chunk, get_params(mode), resolution_sink=labels)
        if rows:
            self.assertTrue(is_resumed([chunk], mode, [(row["type"], row["text"]) for row in rows], labels))
        return [(row["type"], row["text"]) for row in rows], labels, set(asked)

    def test_the_marks_settle_a_half_as_they_settle_a_chunk(self):
        # Lexical knows `known as`. Auto asks the model about it.
        term, quiet = f'Each page repeated "DRAFT" in red. {self.ROAD}', f'{self.ROAD} The place was known as "Quiet" to all.'
        settled = [(N, f"{self.ROAD} The place was known as"), (N, "Quiet"), (N, "to all.")]
        self.assertEqual([settled], get_rows([quiet], "lexical"))
        narrated = {term: [make_rows((N, term))]}
        self.assertEqual(([(N, term), *settled], ["adaptive_split"], {f"{term}\n\n{quiet}", term}),
                         self.split_chunk([term, quiet], narrated))
        self.assertEqual(([], ["fail"]), self.split_chunk([term, quiet], narrated, "auto")[:2])
        # The same holds for a half of a half.
        first, second = f"She was no “hero” to them. {self.ROAD}", f"They marked it “sugar” in blue. {self.ROAD}"
        rows, labels, asked = self.split_chunk([first, second, term, quiet], {
            f"{first}\n\n{second}": [make_rows((N, first), (N, second))], **narrated})
        self.assertEqual(([(N, first), (N, second), (N, term), *settled], ["adaptive_split"]), (rows, labels))
        self.assertIn(f"{term}\n\n{quiet}", asked)
        self.assertNotIn(quiet, asked)

    def test_a_half_never_gets_rows_that_its_chunk_refuses(self):
        # The joined halves must pass the gate of Auto. Lexical has no question about single quotes, so its own gate takes
        # them as narration too, and a half that passes only that gate would stop the run.
        first = f"Then came “Mercy” from the crowd. {self.ROAD} “Stay!”"
        settled = [(N, "Then came"), (S, "Mercy"), (N, f"from the crowd. {self.ROAD}"), (S, "Stay!")]
        half = f"The captain says, ‘{self.ROAD}’"
        want = [(N, "The captain says,"), (S, self.ROAD)]
        rows, labels, asked = self.split_chunk([first, half], {
            first: [make_rows(*settled)], half: [make_rows((N, half)), make_rows(*want)]})
        self.assertEqual(([*settled, *want], ["adaptive_split"]), (rows, labels))
        self.assertIn(half, asked)
        # The marks settle a half with a closer that nothing opened. Auto can't pair them, so it would ask.
        half = f"He was tired.” {self.ROAD} ‘Go now,’ she said. “No,” he said."
        want = [(N, f"He was tired. {self.ROAD}"), (S, "Go now,"), (N, "she said."), (S, "No,"), (N, "he said.")]
        rows, labels, asked = self.split_chunk([first, half], {first: [make_rows(*settled)]})
        self.assertEqual(([*settled, *want], ["adaptive_split"], {f"{first}\n\n{half}", first}), (rows, labels, asked))

    def test_the_request_sizes_are_those_of_auto(self):
        source = "\n\n".join(["She was no “hero” to the men who knew her.", "“Wait for me, she called.\n\nThe wind picked up."])
        for pass1_format in ("ordinary", "compact"):
            reports = []
            for mode in ("auto", "lexical"):
                settings = dict(chunk_size=60, max_tokens=2048, hard_max_tokens=2048, segmentation=mode,
                                segment_output_ratio=1.5, attribute_batch_size=25, pass1_format=pass1_format)
                report = tp.build_three_pass_request_preflight(
                    source, settings, 8192, 1, params=get_params(mode, pass1_format=pass1_format))
                self.assertEqual(mode, report["segmentation"].pop("mode"))
                reports.append(report)
            with self.subTest(pass1_format=pass1_format):
                self.assertIn("segment_compact" if pass1_format == "compact" else "segment",
                              {request["stage"] for request in reports[0]["requests"]})
                self.assertEqual(reports[0], reports[1])

    def test_the_forecast_counts_what_lexical_asks(self):
        source = "\n\n".join(f"{text}\n\n“Wait here,” Mara said." for text, _ in self.TERMS)
        for size in (120, 3000):
            settings = dict(chunk_size=size, max_tokens=2048, hard_max_tokens=2048)
            auto, lexical = (tp.get_three_pass_planning_entries(source, dict(settings, segmentation=mode), get_params(mode))
                             for mode in ("auto", "lexical"))
            with self.subTest(size=size):
                self.assertEqual(auto[0], lexical[0])
                self.assertTrue(lexical[2])
                self.assertLessEqual(set(lexical[2]), set(auto[2]))
                if size == 3000:
                    self.assertEqual(auto[1:3], lexical[1:3])

    # Before #3244 the marks settled every chunk of a lexical run, so its length was no reason to refuse a book.
    LONG = "She was no “hero” to the men who knew her."
    FILLER = "The road ran on past the mill and the low stone wall, and nobody was out in the fields that day. "

    def test_the_marks_split_a_chunk_whose_request_cannot_fit(self):
        chunk = "\n\n".join([self.LONG, (self.FILLER * 80).strip(), "“Wait here,” Mara said."])
        params, labels = get_params("lexical", max_tokens=1024, hard_max_tokens=1024, context_length=4096), []
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(get_client("no answer"), "stub", chunk, params, resolution_sink=labels)
        self.assertEqual(["quote_continuation_fallback"], labels)
        self.assertEqual([N, S, N, S, N], [row["type"] for row in rows])
        saved = [(row["type"], row["text"]) for row in rows]
        for counts in ([len(rows)], None):
            self.assertTrue(is_resumed([chunk], "lexical", saved, labels, counts))
        # A chunk that fits has no such answer.
        labels = []
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(get_client("no answer"), "stub", self.LONG, params, resolution_sink=labels)
        self.assertEqual(([], ["fail"]), (rows, labels))

    def test_a_long_book_keeps_its_cuts_and_is_not_refused(self):
        source = "\n\n".join([f"{self.LONG} {self.FILLER * 3}", "“Wait here,” Mara said."] * 60)
        params = get_params("lexical", max_tokens=2048, hard_max_tokens=2048, context_length=8192)
        settings = dict(chunk_size=24000, segmentation="lexical", max_tokens=2048, hard_max_tokens=2048)
        records = tp.get_segment_chunk_records(source, 24000, params, relocate_source_cuts=True)
        self.assertLess(len(records), 4)
        chunks, entries, unresolved, _ = tp.get_three_pass_planning_entries(source, settings, params)
        self.assertEqual([record["text"] for record in records], chunks)
        self.assertEqual([], unresolved)
        self.assertEqual(120, sum(row["type"] == S for row in entries))

    def test_lexical_without_the_quote_controls_is_unchanged(self):
        text = "She was no “hero” to the men who knew her."
        analysis = get_analyses([text], "lexical")[0]
        for controls in ((False, True), (True, False), (False, False)):
            with self.subTest(controls=controls):
                rows, _ = tp.quote_regions_decision("lexical", text, analysis, *controls, auto_quote_roles=POLICY)
                self.assertEqual(["NARRATOR", "SPOKEN", "NARRATOR"], [row["type"] for row in rows])
        lost = "“Come here."
        for kind, controls in ((S, {"quoted_must_be_spoken": False}), (N, {"unquoted_must_be_narrator": False})):
            with self.subTest(controls=controls):
                report = pq.get_segment_chunk_quality(lost, make_rows((kind, lost)), get_analyses([lost], "lexical")[0],
                                                      replace(get_params("lexical"), **controls))
                self.assertFalse(report["passed"])

    def test_lexical_asks_when_a_quoted_term_precedes_a_stray_closer(self):
        cases = (
            ["He had heard the word “tomorrow” so often.\n\nHe was tired.” “Go,” she said."],
            ["Each page repeated “DRAFT” in red.\n\nHe was tired.” “Go,” she said."],
            ["She was no “hero” to them.\n\nHe was tired.” “Go,” she said."],
            ["“I walked on.", "“No” was the answer.\n\nIt was late,” he said."],
        )
        for chunks in cases:
            with self.subTest(chunks=chunks):
                self.assertIsNone(get_rows(chunks, "lexical")[-1])

    def test_a_reply_beside_a_stray_closer_passes_as_it_does_without_one(self):
        # The gate of Auto accepts one reply there, which voices the term and leaves the closer out.
        said, params = [(S, "Go,"), (N, "she said.")], get_params("lexical")
        for before, term, after, more in (
                ("They marked it", "sugar", "in blue.", ""), ("She was no", "hero", "to them.", " Rain fell.”")):
            chunk = f"{before} “{term}” {after}\n\nHe was tired.”{more} “Go,” she said."
            for closer in ("”", ""):
                tail = f"{after}\n\nHe was tired.”{more}".replace("”", closer)
                for rows in ([(N, f"{before} “{term}” {tail}"), *said], [(N, before), (S, term), (N, tail), *said]):
                    with self.subTest(term=term, closer=closer, rows=len(rows)):
                        labels = []
                        with contextlib.redirect_stdout(io.StringIO()):
                            got = tp.segment_chunk_adaptively(
                                get_client(make_rows(*rows)), "stub", chunk, params, resolution_sink=labels)
                        self.assertEqual((rows, ["clean"]), ([(row["type"], row["text"]) for row in got], labels))
                        self.assertTrue(is_resumed([chunk], "lexical", rows, labels))
            asked, analysis = sylphiette_segment_step.get_question_params(chunk, params, get_analyses([chunk], "lexical")[0])
            tail = f"{after}\n\nHe was tired.{more}".replace("”", "")
            for wrong in ([(N, f"{before} “{term}” {tail} Go, she said.")], [(N, f"{before} “{term}”"), (S, tail), *said],
                          [(N, f"{before} “{term}” {tail}"), (S, "Go, she said.")], [(N, f"{before} “{term}” {after}"), *said]):
                with self.subTest(wrong=wrong):
                    self.assertFalse(sylphiette_segment_step.validate_segment_for_params(
                        chunk, make_rows(*wrong), asked, quote_analysis=analysis)["passed"])
            # The findings go into the next request, so they name the wrong row of this reply.
            wrong = make_rows((N, f"{before} “{term}” {after}\n\nHe was tired.”{more}"), (S, "Go, she said."))
            self.assertEqual([2], [finding["entry_number"] for finding in sylphiette_segment_step.validate_segment_for_params(
                chunk, wrong, asked, quote_analysis=analysis)["findings"]])

    def test_the_question_beside_a_stray_closer_is_that_of_the_text_without_it(self):
        def ask(*chunks):
            return roxy_system_quotes.get_lexical_question(chunks[-1], get_analyses(chunks, "lexical")[-1])

        text = "They marked it “sugar” in blue.\n\nHe was tired.” “Go,” she said."
        reading, roles, reason = ask(text)
        self.assertEqual(([(15, 21, None), (48, 52, S)], "auto_quote_role_undecided"), (roles, reason))
        self.assertEqual(ask(text.replace("”", " ", 2).replace("“sugar ", "“sugar”"))[1:], (roles, reason))
        # An opener that is only repeated is no stray mark, so the chunk still goes on with the speech.
        reading, _, _ = ask("“I walked on.", "“And on,” he said. They marked it “sugar” in blue.")
        self.assertEqual(1, reading["initial_depth"])

    def test_a_stray_closer_changes_nothing_else_that_lexical_settles(self):
        # Only the model can tell the label of a speech, or a title in dash dialogue.
        for text in ("He was tired.”\n\nAnne “Wait!” she said.\n\n‘Go,’ he said.",
                     "‘Go,’ he said.\n\n”— Relisez «Le Cid», dit-il."):
            with self.subTest(text=text):
                self.assertIsNotNone(roxy_system_quotes.get_lexical_question(text, get_analyses([text], "lexical")[0]))
        # Without the stray mark lexical asks nothing about a single-quoted term or the quote marks of an HTML tag.
        for chunk, angle in (("He was tired.” Rain fell.\n\nThe ‘hero’ left.", "narration"),
                             ('He was tired.” Rain fell.\n\n<p class="note">\nThe gate swung.\n</p>', "system")):
            for text in (chunk, chunk.replace("”", "")):
                analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=False, bracket_roles={"angle": angle}))
                with self.subTest(text=text):
                    self.assertIsNone(roxy_system_quotes.get_lexical_question(text, analysis))

    def test_lexical_live_and_recovery_gates_agree_on_single_quoted_chunks(self):
        params = get_params("lexical")
        cases = (
            ("‘Go now,’ she said.", make_rows((S, "Go now, she said."))),
            ("‘Go now,’ she said.", make_rows((S, "‘Go now,’"), (N, "she said."))),
            ("‘…’ he said.", make_rows((N, "‘…’ he said."))),
            ("She whispered ‘tomorrow’ softly.", make_rows((N, "She whispered ‘tomorrow’ softly."))),
        )
        for chunk, rows in cases:
            analysis = get_analyses([chunk], "lexical")[0]
            q_params, q_analysis = sylphiette_segment_step.get_question_params(chunk, params, analysis)
            with self.subTest(chunk=chunk, rows=rows):
                self.assertIs(params, q_params)  # the prompt from before #3244
                self.assertEqual(
                    sylphiette_segment_step.validate_segment_for_params(chunk, rows, q_params, quote_analysis=q_analysis)["passed"],
                    pq.get_segment_chunk_quality(chunk, rows, analysis, params)["passed"])

    def test_lexical_unasked_marks_split_uses_asked_prompt_budget(self):
        chunk = "\n\n".join([self.LONG, (self.FILLER * 28).strip(), "“Wait here,” Mara said."])
        params = get_params("lexical", max_tokens=2048, hard_max_tokens=2048, context_length=8192, max_input_tokens=1685)
        settings = dict(chunk_size=len(chunk) + 100, max_tokens=2048, hard_max_tokens=2048, segmentation="lexical",
                        segment_output_ratio=1.5, attribute_batch_size=25, pass1_format="ordinary", max_input_tokens=1685)
        report = tp.build_three_pass_request_preflight(chunk, settings, 8192, 1, params=params)
        self.assertEqual([], [req for req in report["requests"] if req["stage"] == "segment"])
        # When the chunk fits, preflight uses the Auto-role system prompt and lexical returns a string reason.
        fit_settings = dict(chunk_size=4000, max_tokens=2048, hard_max_tokens=2048, segmentation="lexical",
                            segment_output_ratio=1.5, attribute_batch_size=25, pass1_format="ordinary")
        fit_params = get_params("lexical", max_tokens=2048, hard_max_tokens=2048, context_length=8192)
        term_report = tp.build_three_pass_request_preflight("She was no “hero” to them.", fit_settings, 8192, 1, params=fit_params)
        plain_report = tp.build_three_pass_request_preflight("The road was empty all day.", fit_settings, 8192, 1, params=fit_params)
        term_tokens = [req["prompt_tokens"] for req in term_report["requests"] if req["stage"] == "segment"][0]
        plain_tokens = [req["prompt_tokens"] for req in plain_report["requests"] if req["stage"] == "segment"][0]
        self.assertGreater(term_tokens, plain_tokens + 50)
        self.assertEqual("auto_quote_role_undecided", get_decisions(["She was no “hero” to them."], "lexical")[0][2])
        # Compact Pass 1 preserves a passed multi-chunk carried quote_analysis.
        carried_chunks = ["“First paragraph of speech", "Second paragraph still spoken.”\n\nShe was no “hero” to them."]
        carried_analyses = get_analyses(carried_chunks, "lexical")
        with contextlib.redirect_stdout(io.StringIO()):
            compact_rows = compact_pass1.segment_chunk_compact(
                get_client([{"n": 1, "type": S}, {"n": 2, "type": N}]), "stub",
                carried_chunks[1], get_params("lexical"), quote_analysis=carried_analyses[1])
        self.assertTrue(compact_rows and compact_rows[0]["type"] == S)


class ResumeTests(unittest.TestCase):
    """A book that stopped half way before #3244 goes on with its rows, and changed rows are still refused."""

    LOST = ['"Wait for me, she called.\n\nThe wind picked up.', "Nobody answered. He locked the gate."]
    OLD_LOST = [(S, "Wait for me, she called."), (S, "The wind picked up."), (S, "Nobody answered. He locked the gate.")]
    NEW_LOST = [(S, "Wait for me, she called."), (N, "The wind picked up."), (N, "Nobody answered. He locked the gate.")]
    TERM = ['Each page repeated "DRAFT" in red. "Wait here," Mara said.', "The road was empty."]
    OLD_TERM = [(N, "Each page repeated"), (S, "DRAFT"), (N, "in red."), (S, "Wait here,"), (N, "Mara said."),
                (N, "The road was empty.")]
    NEW_TERM = [(N, 'Each page repeated "DRAFT" in red.'), (S, "Wait here,"), (N, "Mara said."), (N, "The road was empty.")]

    def test_quotes_resumes_the_old_the_new_and_a_mixed_book(self):
        forced = ["quote_forced"] * 2
        mixed = [*self.OLD_LOST[:2], self.NEW_LOST[2]]
        for rows in (self.OLD_LOST, self.NEW_LOST, mixed):
            for counts in ([2, 1], None):
                for labels in (forced, None):
                    with self.subTest(rows=rows, counts=counts, labels=labels):
                        self.assertTrue(is_resumed(self.LOST, "quotes", rows, labels, counts))

    def test_quotes_refuses_changed_roles(self):
        for rows in ([(N, self.OLD_LOST[0][1]), *self.OLD_LOST[1:]], [(N, text) for _, text in self.OLD_LOST],
                     [self.OLD_LOST[0], (S, "The wind picked"), (N, "up."), self.OLD_LOST[2]]):
            with self.subTest(rows=rows):
                self.assertFalse(is_resumed(self.LOST, "quotes", rows, ["quote_forced"] * 2))

    def test_lexical_without_the_quote_controls_resumes_its_marks_split(self):
        params = replace(get_params("lexical"), quoted_must_be_spoken=False)
        decisions = tp.get_step1_quote_decisions(self.TERM, params)
        self.assertEqual(["quote_presegmented", None], [label for _, label, _ in decisions])
        self.assertTrue(pq.is_completed_prefix_matching(
            make_rows(*self.OLD_TERM), self.TERM, 2, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=["quote_presegmented", None], resolutions=["quote_presegmented", "clean"]))

        lost, rows = ["“Come here."], make_rows((S, "Come here."))
        for controls in ((False, True), (True, False), (False, False)):
            params = replace(params, quoted_must_be_spoken=controls[0], unquoted_must_be_narrator=controls[1])
            with self.subTest(controls=controls):
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, lost, 1, auto_quote_roles=False, segment_controls=params,
                    quote_resolutions=[None], resolutions=["quote_presegmented"]))

    def test_a_pause_in_a_book_with_a_lost_closer_keeps_its_role(self):
        chunks = ["“… …” he said.", self.LOST[0]]
        for lost in (self.OLD_LOST[:2], self.NEW_LOST[:2]):
            for pause, tag in ((S, N), (N, N), (S, S)):
                rows = [(pause, "… …"), (tag, "he said."), *lost]
                with self.subTest(rows=rows):
                    self.assertEqual((pause, tag) == (S, N), is_resumed(
                        chunks, "quotes", rows, ["quote_presegmented", "quote_forced"], [2, 2]))

    def test_a_run_that_always_asks_the_model_resumes_as_before(self):
        chunks = ["“…\n\nRain fell.", "She was no “hero” to them."]
        rows = [(S, "…"), (S, "Rain fell."), (S, "She was no hero"), (N, "to them.")]
        self.assertTrue(is_resumed(chunks, "llm", rows, ["quote_presegmented", "clean"]))

    def test_a_check_without_decisions_still_answers(self):
        for mode, chunks, rows in (("quotes", self.LOST, self.OLD_LOST), ("lexical", self.TERM, self.OLD_TERM)):
            with self.subTest(mode=mode):
                self.assertTrue(pq.is_completed_prefix_matching(
                    make_rows(*rows), chunks, 2, auto_quote_roles=False, segment_controls=get_params(mode)))

    def test_lexical_resumes_the_old_and_the_new_book(self):
        for rows, labels, counts in ((self.OLD_TERM, ["quote_presegmented", "clean"], [5, 1]),
                                     (self.NEW_TERM, ["clean", "clean"], [3, 1])):
            for saved in (counts, None):
                with self.subTest(rows=rows, counts=saved):
                    self.assertTrue(is_resumed(self.TERM, "lexical", rows, labels, saved))
        self.assertTrue(is_resumed(self.TERM, "lexical", self.OLD_TERM, None))

    def test_lexical_resumes_a_book_that_changed_versions(self):
        chunks, rows = [self.TERM[0], self.TERM[0]], [*self.OLD_TERM[:5], *self.NEW_TERM[:3]]
        for counts in ([5, 3], None):
            with self.subTest(counts=counts):
                self.assertTrue(is_resumed(chunks, "lexical", rows, ["quote_presegmented", "clean"], counts))
                self.assertFalse(is_resumed(chunks, "lexical", rows, ["clean", "clean"], counts))

    def test_a_book_that_saved_no_labels_resumes_again_after_new_chunks(self):
        # The first resume labels its old chunks "resumed" and saves that with the next chunk (#3645).
        chunks, rows = [self.TERM[0]] * 2, [*self.OLD_TERM[:5], *self.NEW_TERM[:3]]
        for counts in ([5, 3], None):
            with self.subTest(counts=counts):
                self.assertTrue(is_resumed(chunks, "lexical", rows, ["resumed", "clean"], counts))
                self.assertFalse(is_resumed(chunks, "lexical", [(N, rows[0][1]), (S, "DRAFT in red."), *rows[3:]],
                                            ["resumed", "clean"], counts and [4, 3]))
                # A chunk that lexical never asked about keeps its label.
                self.assertTrue(is_resumed([*self.TERM, self.TERM[0]], "lexical", [*self.OLD_TERM, *self.NEW_TERM[:3]],
                                           ["resumed", "resumed", "clean"], counts and [5, 1, 3]))

    def test_old_rows_need_a_label_for_every_asked_chunk(self):
        chunks, rows = [self.TERM[0]] * 2, [*self.OLD_TERM[:5]] * 2
        self.assertTrue(is_resumed(chunks, "lexical", rows, ["quote_presegmented"] * 2, [5, 5]))
        # Only an absent key means that a run saved no labels. A saved null is damage (`is_missing_resolutions`).
        for labels in (["quote_presegmented"], ["quote_presegmented", None], ["quote_presegmented", ["clean"]], "xy", 2, None):
            with self.subTest(labels=labels):
                self.assertFalse(pq.is_completed_prefix_matching(
                    make_rows(*rows), chunks, 2, auto_quote_roles=False, segment_controls=get_params("lexical"),
                    quote_resolutions=[None, None], resolutions=labels, segment_chunk_counts=[5, 5]))

    def test_lexical_resumes_a_book_from_before_both_changes(self):
        # Before #4305 the marks gave her words to the narrator, and before #3244 they voiced the term beside them.
        chunks = ["He asked her “Where are you going?” Nobody liked the “new way” of doing things.", "The road was empty."]
        self.assertEqual([None], get_rows(chunks, "lexical")[:1])
        for hers, term in ((N, S), (S, S)):
            rows = [(N, "He asked her"), (hers, "Where are you going?"), (N, "Nobody liked the"), (term, "new way"),
                    (N, "of doing things."), (N, "The road was empty.")]
            for labels in (["quote_presegmented", "clean"], None):
                for counts in ([5, 1], None):
                    with self.subTest(hers=hers, labels=labels, counts=counts):
                        self.assertTrue(is_resumed(chunks, "lexical", rows, labels, counts))
                        for index, kind in ((0, S), (1, "SYSTEM"), (2, S), (3, N), (4, "SYSTEM")):
                            wrong = [*rows]
                            wrong[index] = (kind, rows[index][1])
                            self.assertFalse(is_resumed(chunks, "lexical", wrong, labels, counts), wrong[index])

    def test_lexical_refuses_changed_roles(self):
        old, new = (["quote_presegmented", "clean"], [5, 1]), (["clean", "clean"], [3, 1])
        for rows, (labels, counts) in (
                ([*self.OLD_TERM[:3], (N, "Wait here,"), *self.OLD_TERM[4:]], old),
                ([(S, "Each page repeated"), *self.OLD_TERM[1:]], old),
                ([self.NEW_TERM[0], (N, "Wait here,"), *self.NEW_TERM[2:]], new),
                ([self.NEW_TERM[0], self.NEW_TERM[1], (S, "Mara said."), self.NEW_TERM[3]], new)):
            with self.subTest(rows=rows):
                self.assertFalse(is_resumed(self.TERM, "lexical", rows, labels, counts))

    def test_the_learned_reasoning_never_decides_that_a_chunk_is_too_long(self):
        # A run counts it as it goes. A resume starts without it and would refuse rows that depend on it.
        chunk = "\n\n".join([QuotedTermTests.LONG, (QuotedTermTests.FILLER * 12).strip(), "“Wait here,” Mara said."])
        for allowance in (0, 6000):
            params, labels = get_params("lexical", max_tokens=2048, hard_max_tokens=4096, context_length=8192,
                                        reasoning_allowance=allowance), []
            with self.subTest(allowance=allowance), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual([], tp.segment_chunk_adaptively(get_client("no answer"), "stub", chunk, params, resolution_sink=labels))
                self.assertEqual(["fail"], labels)

    def test_lexical_overflow_fallback_resumes_multi_chunk_and_refuses_tampered_labels(self):
        c0 = self.TERM[0]
        c1 = "\n\n".join([
            'Each page repeated "DRAFT" in red.',
            (QuotedTermTests.FILLER * 80).strip(),
            "“Wait here,” Mara said.",
        ])
        params = get_params("lexical", max_tokens=1024, hard_max_tokens=1024, context_length=4096)
        rows0 = make_rows(*self.NEW_TERM[:3])
        labels1 = []
        with contextlib.redirect_stdout(io.StringIO()):
            rows1 = tp.segment_chunk_adaptively(get_client("no answer"), "stub", c1, params, resolution_sink=labels1)
            expected = tp.get_step1_quote_resolutions([c0, c1], params)
        self.assertEqual(["quote_continuation_fallback"], labels1)
        for counts in ([len(rows0), len(rows1)], None):
            with self.subTest(counts=counts):
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows0 + rows1, [c0, c1], 2, auto_quote_roles=False, segment_controls=params,
                    quote_resolutions=expected, resolutions=["clean", "quote_continuation_fallback"],
                    segment_chunk_counts=counts))
                self.assertFalse(pq.is_completed_prefix_matching(
                    rows0 + rows1, [c0, c1], 2, auto_quote_roles=False, segment_controls=params,
                    quote_resolutions=expected, resolutions=["clean", "clean"], segment_chunk_counts=counts))
        # Exact fast path must refuse tampered non-prior labels on pre-#3244 splits that voice "DRAFT".
        old0 = self.OLD_TERM[:5]
        for bad_label in ("clean", "fail", "compact", "adaptive_split", "quote_continuation_fallback"):
            with self.subTest(bad_label=bad_label):
                self.assertFalse(is_resumed([c0], "lexical", old0, [bad_label], [len(old0)]))
                self.assertFalse(is_resumed([c0, c0], "lexical", [*old0, *old0], [bad_label, bad_label], [len(old0), len(old0)]))


WORDS = st.sampled_from(("the gate swung", "rain fell", "he walked on", "nobody came", "it was late"))
SENTENCE = WORDS.map(lambda words: words.capitalize() + ".")


class UnclosedQuoteProperties(unittest.TestCase):
    @given(style=st.sampled_from(STYLES), speech=SENTENCE, narration=st.lists(SENTENCE, min_size=1, max_size=4),
           cut=st.integers(0, 4), turn=st.booleans())
    @example(style=("“", "”"), speech="Wait for me, she called.", narration=["The wind picked up."], cut=0, turn=False)
    @example(style=('"', '"'), speech="Wait for me, she called.", narration=["The wind picked up.", "Nobody answered."], cut=1, turn=True)
    def test_a_lost_closer_never_gives_a_later_paragraph_to_the_speaker(self, style, speech, narration, cut, turn):
        opener, closer = style
        parts = [opener + speech, *narration]
        if turn:
            parts.append(f"{opener}Who is there?{closer} Tom asked.")
        chunks = ["\n\n".join(part) for part in (parts[:cut], parts[cut:]) if part]
        want = [(S, speech), *((N, text) for text in narration)]
        want += [(S, "Who is there?"), (N, "Tom asked.")] if turn else []
        rows = [row for part in get_rows(chunks, "quotes") for row in part]
        self.assertEqual([(kind, text) for kind, texts in want for text in [texts]],
                         [(kind, text) for kind, joined in rows for text in joined.split("\n\n")])
        for mode in ("auto", "lexical"):
            for found in get_rows(chunks, mode):
                for kind, text in found or ():
                    self.assertFalse(kind == S and any(line in text for line in narration if line != speech))

    @given(style=st.sampled_from(STYLES), paragraphs=st.lists(SENTENCE, min_size=2, max_size=5), cut=st.integers(0, 4),
           reopened=st.booleans(), other=st.sampled_from(("", '"', "”")))
    @example(style=("“", "”"), paragraphs=["Rain fell.", "Nobody came."], cut=1, reopened=False, other='"')
    def test_a_speech_that_closes_keeps_every_paragraph(self, style, paragraphs, cut, reopened, other):
        opener, closer = style[0], other or style[1]
        parts = [(opener if reopened or not i else "") + text for i, text in enumerate(paragraphs)]
        parts[-1] += f"{closer} Tom said."
        chunks = ["\n\n".join(part) for part in (parts[:cut], parts[cut:]) if part]
        rows = [row for part in get_rows(chunks, "quotes") for row in part]
        self.assertEqual([*((S, text) for text in paragraphs), (N, "Tom said.")],
                         [(kind, text) for kind, joined in rows for text in joined.split("\n\n")])


if __name__ == "__main__":
    unittest.main()
