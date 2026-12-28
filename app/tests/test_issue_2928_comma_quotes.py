"""A comma or a full stop does not make a quoted mention speech: Step 1 asks the model about it (#2928)."""
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
import sylphiette_segment_step
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family

TAG = "“Wait here,” Mara said."
TAIL = [{"type": "SPOKEN", "text": "Wait here,"}, {"type": "NARRATOR", "text": "Mara said."}]
FILLER = "The road ran on past the mill and the low stone wall, and nobody was out in the fields that day. "


def get_client(rows):
    """A model that always answers with these rows, or with text that is no JSON."""
    message = SimpleNamespace(content=rows if isinstance(rows, str) else json.dumps(rows, ensure_ascii=False))
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)
    return client


def get_part_client(rows_by_part):
    """A model that answers with the rows of each part it finds in the text that it is asked about."""
    client = get_client([])
    parts = re.compile("|".join(map(re.escape, rows_by_part)))
    client.chat.completions.create.side_effect = lambda **request: get_client(
        [row for part in parts.findall(request["messages"][-1]["content"]) for row in rows_by_part[part]]
    ).chat.completions.create()
    return client


def split_rows(paragraph, role):
    """The rows of a paragraph with one quote, whose text takes `role`."""
    start = next(i for i, c in enumerate(paragraph) if c in "“\"«「")
    end = next(i for i, c in enumerate(paragraph) if c in "”\"»」" and i > start)
    parts = (("NARRATOR", paragraph[:start]), (role, paragraph[start + 1:end]), ("NARRATOR", paragraph[end + 1:]))
    return [{"type": kind, "text": text.strip()} for kind, text in parts if text.strip(" .")]


class CommaQuotesTests(unittest.TestCase):
    params = LLMGenParams(segmentation="auto")

    def run_step1(self, chunk, reply, params=None):
        client, labels = reply if isinstance(reply, Mock) else get_client(reply), []
        rows = worker.segment_chunk_adaptively(client, "stub", chunk, params or self.params, resolution_sink=labels)
        return rows, labels, client.chat.completions.create.call_count

    def test_the_model_decides_a_mention_beside_a_comma_or_a_full_stop(self):
        for paragraph in (
                "Over the door ran the old motto, “We never close” in blue.",
                "He copied the old motto “We never close,” in blue paint.",
                "He copied the old motto “We never close.” in blue paint.",
                "The sign read, in blue, “Closed for the winter, by order.”",
                "He copied the old price “1,200 marks” in blue paint.",
                "He copied the old price “1.200 marks” in blue paint.",
                "They all knew the shop of “Mrs. Rose Hale” by the pier.",
                'Over the door ran the old motto, "We never close" in blue.',
                "Over the door ran the old motto, «We never close» in blue.",
                "门上写着旧的格言，「永不打烊」，用蓝色的字。"):
            chunk = paragraph + "\n\n" + TAG
            for role in ("NARRATOR", "SPOKEN"):
                reply = split_rows(paragraph, role) + TAIL
                with self.subTest(paragraph=paragraph, role=role):
                    self.assertEqual((reply, ["clean"], 1), self.run_step1(chunk, reply))

    def test_a_comma_changes_nothing_where_paragraphs_reopen_a_speech(self):
        # Two paragraphs without a closer: typed marks pair in two ways then, and one way takes the tags for speech.
        for between in ("", '"Did you?" asked Tom.\n\n', "The rain came down.\n\n"):
            chunk = (f'"I was born by the sea.\n\n"And there I stayed," said Mara.\n\n{between}'
                     '"I was born in a town.\n\n"And there I stayed," said Tom.')
            rows = [{"type": "SPOKEN" if i % 2 else "NARRATOR", "text": part.strip()}
                    for paragraph in chunk.split("\n\n") for i, part in enumerate(paragraph.split('"')) if part.strip()]
            with self.subTest(between=between):
                self.assertEqual((rows, ["clean"]), self.run_step1(chunk, rows)[:2])

    def test_the_model_decides_no_other_quote_of_such_a_chunk(self):
        motto = "He copied the old motto “We never close.” in blue paint."
        other = "Then the old man looked up: “The shop is shut, my dear.” He went back in."
        for role in ("SPOKEN", "NARRATOR"):
            rows = split_rows(motto, role) + split_rows(other, "SPOKEN")
            with self.subTest(role=role):
                self.assertEqual((rows, 1), self.run_step1(motto + "\n\n" + other, rows)[::2])
        # The marks settled this speech before, so a reply that narrates it is refused, and the marks split the chunk.
        rows, labels, calls = self.run_step1(motto + "\n\n" + other, split_rows(motto, "NARRATOR") + split_rows(other, "NARRATOR"))
        self.assertEqual((["We never close.", "The shop is shut, my dear."], ["quote_continuation_fallback"]),
                         ([row["text"] for row in rows if row["type"] == "SPOKEN"], labels))
        self.assertGreater(calls, 1)
        # They say little about a single quote that no speech verb names, so the reply decides that one.
        quote = "I would rather sit with the old man than with the little master"
        for role in ("SPOKEN", "NARRATOR"):
            rows = split_rows(motto, "NARRATOR") + [
                {"type": "NARRATOR", "text": "He went by."}, {"type": role, "text": quote}, {"type": "NARRATOR", "text": "and his friend."}]
            with self.subTest(quote=quote, role=role):
                self.assertEqual((rows, 1), self.run_step1(f"{motto}\n\nHe went by. ‘{quote}’ and his friend.", rows)[::2])

    def test_a_reply_that_narrates_the_tagged_line_is_still_refused(self):
        paragraph = "Over the door ran the old motto, “We never close” in blue."
        reply = split_rows(paragraph, "NARRATOR") + [{"type": "NARRATOR", "text": TAIL[0]["text"]}, TAIL[1]]
        rows, labels, calls = self.run_step1(paragraph + "\n\n" + TAG, reply)
        self.assertGreater(calls, 1)
        # The model never gave a usable reply, so the marks decide, as they did before #2928.
        self.assertEqual((split_rows(paragraph, "SPOKEN") + TAIL, ["quote_continuation_fallback"]), (rows, labels))

    def test_the_marks_still_settle_the_shapes_with_better_evidence(self):
        for paragraph in (
                "Over the door ran the old motto: “We never close” in blue.",
                "Over the door ran the old motto; “We never close” in blue.",
                "Over the door ran the old motto— “We never close” in blue.",
                "He copied the old motto “We never close!” in blue paint.",
                "He copied the old motto “We never close…” in blue paint.",
                "He copied the old motto “We never close...” in blue paint.",
                "He copied the old motto “We never close . . .” in blue paint.",
                "He copied the old motto “We never close . . . at all” in blue paint.",
                "He copied the old motto “We never; close” in blue paint.",
                # The invisible mark at the start of a file is no text before the quote.
                "\ufeff“We never close.” Then he left.",
                # A speech verb before the comma.
                "Then the porter added, “We never close” to that.",
                # The first half ends in a comma, so the sentence of the speaker goes on.
                "“The rule is,” and the porter shrugged, “that we never close”"):
            with self.subTest(paragraph=paragraph):
                rows, labels, calls = self.run_step1(paragraph + "\n\n" + TAG, "no answer")
                self.assertEqual(([pq.QUOTE_PRESEGMENTED], 0), (labels, calls))
                self.assertIn("SPOKEN", [row["type"] for row in rows[:-2]])

    def test_a_speech_verb_in_the_sentence_before_the_quote_binds_it(self):
        speech = "“We must leave.” Then she sat."
        leads = [f"She {verb}, " for verb in ("screamed", "gasped", "sighed", "mumbled", "groaned", "uttered", "went", "went on")]
        for paragraph in [lead + speech for lead in (*leads, "Saying, ", "She said to him in a low voice, ")] + [
                "“You said,” he went on, “that we never close.”", "“You said,” said Mr. Hale, “that we never close.”",
                "“Now!” cried Mrs. Hale, quickly, “we must leave.”", "*“We must leave.”* Then she sat."]:
            chunk = paragraph + "\n\n" + TAG
            start = paragraph.rindex("“")
            narrated = [{"type": "NARRATOR", "text": paragraph}] + TAIL
            with self.subTest(paragraph=paragraph):
                self.assertNotEqual(narrated, self.run_step1(chunk, narrated)[0])
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                spans = pq.get_auto_quote_reply_spans(chunk, analysis, True) or [(start, chunk.index("”", start), "SPOKEN")]
                self.assertIn((start, chunk.index("”", start), "SPOKEN"), spans)

    def test_the_model_decides_a_lead_without_a_listed_verb(self):
        # The parser reads `She began, “…”` and `She wrote, “…”` alike, and only the first one is speech.
        for lead in ("She began, ", "She proceeded, ", "She concluded, ", "She wrote, ", "The letter began, ",
                     "Mara shouted. Over the door ran the old motto, ", "Mr. Hale said nothing. The words, "):
            paragraph = lead + "“We must leave” in the end."
            for role in ("NARRATOR", "SPOKEN"):
                reply = split_rows(paragraph, role) + TAIL
                with self.subTest(lead=lead, role=role):
                    self.assertEqual((reply, ["clean"], 1), self.run_step1(paragraph + "\n\n" + TAG, reply))

    def test_without_a_comma_before_the_quote_a_verb_further_away_binds_nothing(self):
        # The owner's decision on #2928: a comma or a full stop inside the quote doesn't show a speech.
        for paragraph in ("He called it “a long, slow winter” in the parish book.", "She said to him “We must leave.” Then she sat.",
                          "Elle dit au revoir et copia «Rien ne presse.» sur le mur."):
            for role in ("NARRATOR", "SPOKEN"):
                reply = split_rows(paragraph, role) + TAIL
                with self.subTest(paragraph=paragraph, role=role):
                    self.assertEqual((reply, ["clean"], 1), self.run_step1(paragraph + "\n\n" + TAG, reply))

    def test_the_quote_before_must_end_with_a_comma_to_bind_the_next_one(self):
        for lead in ("“We rest,” she said. The board, ", "“We rest!” and the porter shrugged, "):
            chunk = lead + "“that we never close”\n\n" + TAG
            start = chunk.index("“that")
            with self.subTest(lead=lead):
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                self.assertIn((start, chunk.index("”", start), None), pq.get_auto_quote_reply_spans(chunk, analysis, True))

    def test_an_interrupted_speech_binds_the_next_quote_in_every_style(self):
        # `“Yes,” she said, “it is.”` with other marks, and with the comma behind the mark.
        for marks in ("“”", "„“", "»«", "«»", "””", "‚‘", "›‹"):
            for first in ("{Die Tür ist zu,} sagte die Köchin, ", "{Die Tür ist zu}, sagte die Köchin, ",
                          "{Die Tür ist zu}, und l'uomo de' campi stand auf, "):
                self.assert_bound(marks, first, "{denn es ist kalt. Der Wind geht.}")
            self.assert_bound(marks, "{Die Tür ist zu?} ", "{Nur angelehnt, gute Frau}")
            # A quote alone, or behind the end of a sentence, still goes to the model.
            for first in ("Über der Tür stand auf blauem Grund, ", "{Die Tür ist zu}, sagte sie. Auf dem Schild stand, "):
                self.assert_bound(marks, first, "{Mehl, Brot und Salz}", bound=False)
        for marks in ("„“", "»«"):
            # Behind a name in marks it can be a second sign. Without a comma the quote behind another one was a question before.
            self.assert_bound(marks, "Über der Tür stand {Zum Eber} ", "{Gutes Bier, gute Betten}", bound=False)
            text = f"{marks[0]}Zu?{marks[1]} {marks[0]}Ja fest{marks[1]}"
            self.assertTrue(all(pq._is_auto_quote_hint(text, 6, len(text) - 1, soft_marks=soft) for soft in (True, False)), text)

    def test_a_speech_verb_on_the_line_before_still_shows_a_speech(self):
        # Plain-text books break their lines at 70 characters or so. The marks settled these speeches before #2928.
        for chunk, *rows in (
                ("Mara said to the old man\nat the mill, “We are going home.” He nodded.",
                 ("NARRATOR", "Mara said to the old man\nat the mill,"), ("SPOKEN", "We are going home."), ("NARRATOR", "He nodded.")),
                ("“I think,” said the old man, looking\nat the mill, “we are going home.” He nodded.",
                 ("SPOKEN", "I think,"), ("NARRATOR", "said the old man, looking\nat the mill,"), ("SPOKEN", "we are going home."), ("NARRATOR", "He nodded.")),
                ("“We are late,” continued M. Hale, “and it is dark.” He nodded.",
                 ("SPOKEN", "We are late,"), ("NARRATOR", "continued M. Hale,"), ("SPOKEN", "and it is dark."), ("NARRATOR", "He nodded.")),
                ("Then old Mr. Hale observed,\nin a low voice, “It is dark.” He nodded.",
                 ("NARRATOR", "Then old Mr. Hale observed,\nin a low voice,"), ("SPOKEN", "It is dark."), ("NARRATOR", "He nodded.")),
                ("Elle se tourna, « Nous rentrons »,\ndit-elle.",
                 ("NARRATOR", "Elle se tourna,"), ("SPOKEN", "Nous rentrons"), ("NARRATOR", ",\ndit-elle."))):
            with self.subTest(chunk=chunk):
                self.assertEqual(([{"type": kind, "text": text} for kind, text in rows], 0), self.run_step1(chunk, "no answer")[::2])
        # A verb in the sentence or in the paragraph before says nothing.
        for lead in ("Mara said nothing.\n", "Mara said\n\n"):
            motto = "Over the door ran\nthe old motto, “We never close” in blue."
            self.assertEqual(1, self.run_step1(lead + motto, [{"type": "NARRATOR", "text": lead.strip()}] + split_rows(motto, "NARRATOR"))[2])

    def test_a_speech_verb_of_another_language_still_shows_a_speech(self):
        # The marks settled these speeches before #2928. No request, so no reply can give them to the narrator.
        for before, said, after in (
                ("Elle dit, «", "Nous rentrons.", "» Elle ferma la porte."), ("Elle dit «", "Nous rentrons.", "» Elle ferma la porte."),
                ("Elle dit au vieil homme, «", "Nous rentrons.", "» Il ferma la porte."),
                ("Elle se tourna, «", "Nous rentrons", "», dit-elle."), ("Sie sagte, „", "Wir gehen nach Hause.", "“ Sie schloss die Tür."),
                ("Er stand auf, »", "Wir gehen nach Hause", "«, sagte er."), ("Er sprach »", "Wir gehen nach Hause.", "« Er schloss die Tür."),
                ("Ella dijo, «", "Volvemos a casa.", "» Cerró la puerta."), ("Lei disse, «", "Torniamo a casa.", "» Chiuse la porta."),
                ("Она сказала, «", "Мы идём домой.", "» Она закрыла дверь."), ("Zij zei, “", "We gaan naar huis.", "” Zij sloot de deur."),
                ("彼女は言った、「", "家に帰ろう。", "」彼女は戸を閉めた。"), ("她说，“", "我们回家。", "”她关上了门。"),
                ("她转过身，“", "我们回家，", "”她说。"), ("그녀가 말했다, “", "집에 가자.", "” 그녀는 문을 닫았다.")):
            rows = [{"type": kind, "text": text} for kind, text in (
                ("NARRATOR", before[:-1].strip()), ("SPOKEN", said), ("NARRATOR", after[1:].strip()))]
            with self.subTest(before=before, after=after):
                self.assertEqual((rows, 0), self.run_step1(before + said + after, "no answer")[::2])
        # `fit` is a French speech verb and an English word.
        motto = "He saw fit to copy the old motto, “We never close.”"
        self.assertEqual(1, self.run_step1(motto, split_rows(motto, "NARRATOR"))[2])
        # A verb in the next paragraph says nothing.
        motto, later = "Sur la porte courait la vieille devise, «On ne ferme jamais»", "Il dit bonjour."
        self.assertEqual(1, self.run_step1(f"{motto}\n\n{later}", [{"type": "NARRATOR", "text": text} for text in (motto, later)])[2])

    def assert_bound(self, marks, first, second, bound=True):
        first, second = ((part.replace("{", marks[0]).replace("}", marks[1])) for part in (first, second))
        text = first + second
        with self.subTest(text=text):
            self.assertEqual(not bound, pq._is_auto_quote_hint(text, len(first), len(text) - 1))
            # Older saved books keep their reading.
            self.assertFalse(pq._is_auto_quote_hint(text, len(first), len(text) - 1, soft_marks=False))

    def test_the_marks_never_answer_for_a_quote_they_show_nothing_about(self):
        plain = "He copied the old motto “We never close” in blue paint."
        soft = "Over the door ran the old motto, “We never close” in blue."
        # The last quote has its closing mark on the wrong side of the space.
        for chunk in (plain, f"{soft}\n\n{plain}", 'Over the door ran the old motto, "We never close "in blue.'):
            with self.subTest(chunk=chunk[:40]):
                self.assertEqual(([], ["fail"]), self.run_step1(chunk, "no answer")[:2])

    def test_the_marks_split_a_chunk_whose_request_cannot_fit(self):
        # A chunk the marks settled had no length limit. It still has none.
        paragraph = "Over the door ran the old motto, “We never close” in blue."
        chunk = paragraph + "\n\n" + FILLER * 80 + "\n\n" + TAG
        params = LLMGenParams(segmentation="auto", max_tokens=1024, hard_max_tokens=1024, context_length=4096)
        rows, labels, _ = self.run_step1(chunk, "no answer", params)
        self.assertEqual(["quote_continuation_fallback"], labels)
        self.assertEqual(split_rows(paragraph, "SPOKEN")[1], rows[1])
        self.assertEqual(1, self.run_step1(chunk, split_rows(paragraph, "NARRATOR")
                                           + [{"type": "NARRATOR", "text": (FILLER * 80).strip()}] + TAIL)[2])
        # Also when the model fails and a speech holds marks of its own, which this split drops.
        rows, labels, _ = self.run_step1(f"{paragraph}\n\n「彼は『走れ』と言った」", "no answer")
        self.assertEqual((["quote_continuation_fallback"], ["彼は走れと言った"]), (labels, [row["text"] for row in rows[-1:]]))
        # A chunk that can be split is split first, and the model decides.
        fillers = [f"Day {day}. " + (FILLER * 4).strip() for day in range(60)]
        chunk = "\n\n".join([paragraph, *fillers, TAG])
        parts = {paragraph: split_rows(paragraph, "NARRATOR"), TAG: TAIL,
                 **{filler: [{"type": "NARRATOR", "text": filler}] for filler in fillers}}
        rows, labels, calls = self.run_step1(chunk, get_part_client(parts), params)
        self.assertEqual((["adaptive_split"], split_rows(paragraph, "NARRATOR")), (labels, rows[:3]))
        self.assertGreater(calls, 1)

    def test_the_marks_do_not_answer_for_a_system_message(self):
        # With model SYSTEM on, the marks never settled a chunk. So its length is still a reason to stop.
        chunk = "Over the door ran the old motto, “We never close” in blue.\n\n" + FILLER * 80 + "\n\n" + TAG
        params = LLMGenParams(segmentation="auto", max_tokens=1024, hard_max_tokens=1024, context_length=4096, model_system=True)
        self.assertEqual(([], ["fail"]), self.run_step1(chunk, "no answer", params)[:2])

    def test_when_a_request_fits(self):
        def is_fitting(chunk, output, retry, context):
            params = LLMGenParams(segmentation="auto", max_tokens=output, hard_max_tokens=retry, context_length=context)
            return sylphiette_segment_step._does_segment_request_fit(chunk, next(pq.iter_chunk_quote_analyses([chunk])), params)

        story = " ".join([FILLER.strip()] * 40)
        # A retry gets more room than the first try.
        self.assertTrue(is_fitting(story, 1024, 4096, 8192))
        self.assertFalse(is_fitting(story, 1024, 1024, 8192))
        # The reply has a row for each line, so short lines need more room than their words.
        self.assertTrue(is_fitting(" ".join(["No."] * 200), 2048, 2048, 8192))
        self.assertFalse(is_fitting("\n".join(["No."] * 200), 2048, 2048, 8192))
        # The instructions, the text and the reply share the context.
        self.assertTrue(is_fitting(story, 4096, 4096, 5600))
        self.assertFalse(is_fitting(story, 4096, 4096, 4600))

    def test_a_long_book_keeps_its_cuts_and_is_not_refused(self):
        # Before #2928 the marks settled every chunk here, so only their text set the cuts. A saved book is cut
        # again when it resumes, and other cuts would refuse it.
        source = "\n\n".join(["Over the door ran the old motto, “We never close” in blue. " + FILLER * 3, TAG] * 60)
        params = LLMGenParams(segmentation="auto", max_tokens=2048, hard_max_tokens=2048, context_length=8192)
        records = worker.get_segment_chunk_records(source, 24000, params, relocate_source_cuts=True)
        with patch_family(PASS_QUALITY_FAMILY, "_AUTO_HINT_LEAD_COMMAS", ""):
            before = worker.get_segment_chunk_records(source, 24000, params, relocate_source_cuts=True)
        self.assertEqual(before, records)
        self.assertLess(len(records), 4)
        settings = dict(chunk_size=24000, segmentation="auto", max_tokens=2048, hard_max_tokens=2048)
        chunks, entries, unresolved, _ = worker.get_three_pass_planning_entries(source, settings, params)
        self.assertEqual([record["text"] for record in records], chunks)
        self.assertEqual([], unresolved)
        self.assertEqual(120, sum(row["type"] == "SPOKEN" for row in entries))

    def test_a_book_that_stopped_before_this_change_resumes(self):
        paragraph = "Over the door ran the old motto, “We never close” in blue."
        plain = ("Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway in the "
                 "evening breeze. She paused beside the wooden gate, and stepped onto the wet cobblestones.")
        # The model dropped a comma here, so only the gate can accept the row.
        plain_row = {"type": "NARRATOR", "text": plain.replace("harbor,", "harbor")}
        chunks = [paragraph + "\n\n" + TAG, plain, paragraph + "\n\n" + TAG]
        settled = split_rows(paragraph, "SPOKEN") + TAIL
        rows, labels = [*settled, plain_row], [pq.QUOTE_PRESEGMENTED, "clean"]

        def is_matching(rows, labels, counts, chunks=chunks, done=None):
            done = done or len(labels)
            return pq.is_completed_prefix_matching(
                rows, chunks, done, auto_quote_roles=True, segment_controls=self.params,
                quote_resolutions=worker.get_step1_quote_resolutions(chunks, self.params, done),
                resolutions=labels, segment_chunk_counts=counts)

        # The marks also settled this one, because the name of a word is narration for sure.
        word = "The word “stop” was red. "
        word_rows = [{"type": "NARRATOR", "text": word + settled[0]["text"]}, *settled[1:], plain_row]
        for counts in (None, [5, 1]):
            with self.subTest(counts=counts):
                self.assertTrue(is_matching(rows, labels, counts))
                self.assertTrue(is_matching(word_rows, labels, counts, chunks=[word + chunks[0], plain]))
                # A run that goes on after the update saves the model's role for the same shape.
                narrated = split_rows(paragraph, "NARRATOR") + TAIL
                self.assertTrue(is_matching(rows + narrated, [*labels, "clean"], counts and [*counts, 5]))
                # Rows that the marks gave are the marks' rows. The label can't cover another split, or other words.
                self.assertFalse(is_matching([*narrated, plain_row], labels, counts))
                changed = [{"type": "NARRATOR", "text": "Over the door ran the old motto"}, *rows[1:]]
                self.assertTrue(is_matching(changed, ["clean", "clean"], counts))
                self.assertFalse(is_matching(changed, labels, counts))
                self.assertFalse(is_matching(rows, [pq.QUOTE_PRESEGMENTED, "fail"], counts))
                self.assertFalse(is_matching(rows, ["fail", "clean"], counts))
                self.assertFalse(is_matching(rows, labels[:1], counts, done=2))
                # The marks don't settle the plain chunk, before or after this change, so this label is wrong.
                self.assertFalse(is_matching(rows, [pq.QUOTE_PRESEGMENTED] * 2, counts))

    def test_only_native_auto_has_an_earlier_reading(self):
        plain = ("Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway in the "
                 "evening breeze. She paused beside the wooden gate, and stepped onto the wet cobblestones.")
        rows = [{"type": "NARRATOR", "text": plain.replace("harbor,", "harbor")}]
        for options in ({"auto_quote_roles": pq.GROUNDED_AUTO_QUOTE_ROLES}, {"auto_quote_roles": False},
                        {"auto_quote_roles": True, "segmentation": "llm"}):
            controls = {"segmentation": "auto", **options}
            with self.subTest(options=options), patch_family(PASS_QUALITY_FAMILY, "_get_earlier_analyses", side_effect=AssertionError):
                for label, matches in (("clean", True), (pq.QUOTE_PRESEGMENTED, False)):
                    self.assertEqual(matches, pq.is_completed_prefix_matching(
                        rows, [plain], 1, auto_quote_roles=options["auto_quote_roles"], segment_controls=controls,
                        quote_resolutions=[None], resolutions=[label]))


if __name__ == "__main__":
    unittest.main()
