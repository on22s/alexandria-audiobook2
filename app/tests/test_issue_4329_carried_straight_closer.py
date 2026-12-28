"""A straight closer can be the first character after a Step 1 cut (#4329)."""
import unittest
from unittest.mock import patch

import pass_quality as pq
import roxy_single_quote_spans as single_spans
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3784_long_single_quotes import read_rows


MODES = ("auto", "llm", "lexical", "quotes")
PADDED = ['" Wait,', '" Before leaving, remember the key.', '" And come straight home. " she said.']


class CarriedStraightCloserTests(unittest.TestCase):
    def test_a_space_before_a_nested_single_quote_keeps_the_continued_speech_open(self):
        for space in (" ", "\u00a0", "\u2009", "\u200a"):
            for left, right in (("‘", "’"), ("'", "'")):
                inner = f"{left}Let them wait outside,{right} he said, and I sat down again."
                chunks = ['"He began to get up, and I pulled him down.', f'"{space}{inner}',
                          '"It was four in the morning by then," she said.']
                rows = read_rows("+" + inner)
                for mode in MODES:
                    with self.subTest(space=space, left=left, mode=mode):
                        params = LLMGenParams(segmentation=mode)
                        policy = worker.get_segment_auto_quote_policy(params)
                        analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
                        self.assertEqual(["SPOKEN"], [row["type"] for row in analyses[1]["regions"]])
                        self.assertTrue(worker.validate_segment_for_params(chunks[1], rows, params, analyses[1])["passed"])
                        narrated = [{**row, "speaker": "NARRATOR", "type": "NARRATOR"} for row in rows]
                        self.assertFalse(
                            worker.validate_segment_for_params(chunks[1], narrated, params, analyses[1])["passed"])

    def test_an_elision_or_quoted_label_after_the_closer_stays_with_the_narrator(self):
        for narration in ("’Twas already dark outside.", "'Twas already dark outside.", "'Em first, she thought.",
                          "‘Closed’ was the word on the sign.", "'Closed' was the word on the sign."):
            chunks = ['"You can leave now.', '" ' + narration]
            for mode in MODES:
                with self.subTest(narration=narration, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    policy = worker.get_segment_auto_quote_policy(params)
                    _, analysis = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                    self.assertEqual([0], analysis.get("outer_quote_closers"))
                    rows = read_rows("-" + narration)
                    self.assertEqual(rows, analysis["regions"])
                    self.assertTrue(worker.validate_segment_for_params(chunks[1], rows, params, analysis)["passed"])
                    wrong = read_rows("+" + narration)
                    self.assertFalse(worker.validate_segment_for_params(chunks[1], wrong, params, analysis)["passed"])

    def test_saved_narration_after_the_closer_resumes_with_and_without_chunk_counts(self):
        for narration in ("’Twas already dark outside.", "'Twas already dark outside."):
            chunks = ['"You can leave now.', '" ' + narration]
            rows = read_rows("+You can leave now.", "-" + narration)
            for mode in ("lexical", "quotes"):
                params = LLMGenParams(segmentation=mode)
                marks = worker.get_step1_quote_resolutions(chunks, params)
                for counts in (None, [1, 1]):
                    with self.subTest(narration=narration, mode=mode, counts=counts):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            rows, chunks, 2, auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                            segment_controls=params, quote_resolutions=marks,
                            resolutions=["quote_presegmented_continuation"] * 2, segment_chunk_counts=counts))

    def test_a_carried_closer_cannot_borrow_single_quotes_across_a_blank_line(self):
        for chunk in ('"\n\n‘Red’ Mira left the room.', '"\n\n‘Wait,’ Mira said."', '" ‘Wait,\n\ncome back,’ Mira said.'):
            for mode in MODES:
                with self.subTest(chunk=chunk, mode=mode):
                    policy = worker.get_segment_auto_quote_policy(LLMGenParams(segmentation=mode))
                    _, analysis = pq.iter_chunk_quote_analyses(['"You can leave now.', chunk], auto_quote_roles=policy)
                    self.assertEqual([0], analysis.get("outer_quote_closers", [])[:1])

    def test_an_independent_speech_does_not_reopen_a_carried_closer_before_a_label(self):
        for body in ("‘Closed’ was the word on the sign.", "‘Stop!’ was painted on the door.", "‘Sold!’ read the sign.",
                     "‘Exit’ said the arrow.", "‘Red’ Mira left the room.", "‘Closed’. The sign hung there.",
                     "'Twas already dark. She heard someone call 'Go!'", "'Em first,' she thought."):
            chunks = ['"You can leave now.', '" ' + body, '"Come back!"']
            for mode in MODES:
                with self.subTest(body=body, mode=mode):
                    policy = worker.get_segment_auto_quote_policy(LLMGenParams(segmentation=mode))
                    _, middle, last = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                    self.assertEqual([0], middle.get("outer_quote_closers"))
                    self.assertEqual(read_rows("-" + body), middle["regions"])
                    self.assertEqual(read_rows("+Come back!"), last["regions"])

    def test_a_written_object_in_a_later_clause_does_not_hide_the_nested_turn(self):
        for body in ("‘No!’ was her answer. She took the letter.", "‘Wait’ she said, pointing to the sign."):
            chunks = ['"Let me tell you.', '" ' + body, '"I stayed."']
            for mode in MODES:
                with self.subTest(body=body, mode=mode):
                    policy = worker.get_segment_auto_quote_policy(LLMGenParams(segmentation=mode))
                    _, middle, last = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                    self.assertEqual(read_rows("+" + body), middle["regions"])
                    self.assertEqual(read_rows("+I stayed."), last["regions"])

    def test_repeated_outer_marks_carry_verse_or_an_elision(self):
        verse = '"I started here.\n\n"I read this.\n\n"\u200a‘The sun sets.\n\nNight falls.’\u200a"'
        story = '"\u200a’Twas dark outside.\n\n"Then it rained.\n\n"\u200a‘Wait!’ he called."'
        for chunk, lines, unsure in (
                (verse, ["I started here.", "I read this.", "‘The sun sets.", "Night falls.’"], 2),
                (story, ["’Twas dark outside.", "Then it rained.", "‘Wait!’ he called."], 0)):
            for mode in MODES:
                with self.subTest(chunk=chunk, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    policy = worker.get_segment_auto_quote_policy(params)
                    _, analysis = pq.iter_chunk_quote_analyses(['"She began.', chunk], auto_quote_roles=policy)
                    self.assertEqual([len(chunk) - 1], analysis.get("outer_quote_closers"))
                    for role in ("+", "-"):
                        rows = read_rows(*[(role if i == unsure else "+") + line for i, line in enumerate(lines)])
                        report = worker.validate_segment_for_params(chunk, rows, params, analysis)
                        self.assertEqual(role == "+", report["passed"])

    def test_an_elision_continues_the_speech_after_a_hair_space_and_follows_a_closer_after_a_word_space(self):
        for later in ('"Then it rained."\n\n"\u200a‘Wait!’ he called."', '"Then it rained.\n\n"Wait!"'):
            for space, role in (("\u200a", "+"), (" ", "-")):
                with self.subTest(later=later, space=space):
                    chunk = '"' + space + "’Twas dark outside.\n\n" + later
                    _, analysis = pq.iter_chunk_quote_analyses(['"She began.', chunk])
                    self.assertEqual(role == "-", 0 in analysis.get("outer_quote_closers", []))
                    self.assertEqual(read_rows(role + "’Twas dark outside.")[0], analysis["regions"][0])

    def test_a_hair_space_before_a_single_quote_keeps_the_speech_open_when_the_cut_splits_its_paragraph(self):
        # The next chunk starts in the middle of the paragraph, so it shows no mark to compare with.
        for body in ("‘Wait here,’ said the guard; ‘and hold the lamp.", "‘I have walked all day. The road was long.",
                     "‘Come at once,’ the letter said.", "‘Red’ Mira was the next to go.",
                     "’Twas late, and the road was long.", "'Wait here,' said the guard; 'and hold the lamp."):
            chunks = ['"He got up, and I followed him.', '"\u200a' + body, "Nobody answered him.", '"So we left," she said.']
            rows = read_rows("+" + body)
            for mode in MODES:
                with self.subTest(body=body, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    policy = worker.get_segment_auto_quote_policy(params)
                    analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))[1]
                    self.assertEqual(rows, analysis["regions"])
                    self.assertTrue(worker.validate_segment_for_params(chunks[1], rows, params, analysis)["passed"])

    def test_a_planned_cut_keeps_nested_paragraphs_and_short_tagged_quotes_in_speech(self):
        first = '"I stood in the square while the mayor read a letter from the village.'
        last = '"\u200a‘We need help.’ Those words stayed with me for many years."'
        for lines in (("‘Dear Mira,", "‘The well is dry.’"), ("‘To the mayor.", "Sir,"),
                      ("‘We have no water.",), ("‘Water’ shouted the other.", "We ran to the well.")):
            middle = "\n\n".join(('"\u200a' if line.startswith("‘") else '"') + line for line in lines)
            source = "\n\n".join((first, middle, last))
            rows = read_rows(*("+" + line for line in lines))
            narrated = [dict(rows[0], type="NARRATOR"), *rows[1:]]
            for mode in MODES:
                for relocate in (False, True):
                    with self.subTest(lines=lines, mode=mode, relocate=relocate):
                        params = LLMGenParams(segmentation=mode)
                        records = worker.get_segment_chunk_records(
                            source, len(first), params, relocate_source_cuts=relocate)
                        chunks = [record["text"] for record in records]
                        self.assertEqual([first, middle, last], chunks)
                        policy = worker.get_segment_auto_quote_policy(params)
                        _, analysis, _ = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                        self.assertEqual(rows, analysis["regions"])
                        self.assertTrue(worker.validate_segment_for_params(middle, rows, params, analysis)["passed"])
                        wrong = worker.validate_segment_for_params(middle, narrated, params, analysis)
                        self.assertFalse(wrong["passed"])

    def test_hair_spacing_also_occurs_at_a_third_mark_and_at_adjacent_closers(self):
        cases = (
            ('"\u200a‘\u200a"Wait until I return.', read_rows("+Wait until I return.")),
            ('"\u200a‘Yes, he is playing "The Lantern,"\u200a’ they reassured one another.',
             read_rows("+Yes, he is playing The Lantern,", "-they reassured one another.")),
            ('"\u200a’ she asked.', read_rows("-she asked.")),
        )
        for chunk, rows in cases:
            for mode in MODES:
                with self.subTest(chunk=chunk, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    policy = worker.get_segment_auto_quote_policy(params)
                    _, analysis = pq.iter_chunk_quote_analyses(['"The others listened.', chunk], auto_quote_roles=policy)
                    report = worker.validate_segment_for_params(chunk, rows, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])

    def test_a_nested_speech_and_its_tag_can_end_in_the_same_paragraph(self):
        for speech in ("'Let them wait,' he said, and I sat down again.", "‘Let them wait,’ he said"):
            chunks = ['"I wanted to leave.', '" ' + speech + '"']
            for mode in MODES:
                with self.subTest(speech=speech, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    policy = worker.get_segment_auto_quote_policy(params)
                    _, analysis = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                    self.assertEqual([len(chunks[1]) - 1], analysis["outer_quote_closers"])
                    rows = read_rows("+" + speech)
                    self.assertEqual(rows, analysis["regions"])
                    self.assertTrue(worker.validate_segment_for_params(chunks[1], rows, params, analysis)["passed"])

    def test_an_ellipsis_between_turns_preserves_narration_and_continued_speech_on_resume(self):
        for first, row in (('"Please wait,', "-. . . Mira hesitated, then put the key back."),
                           ('"Wait', "+. . . I am still here.")):
            self.check_pause_across_cuts(first, row)

    def check_pause_across_cuts(self, first, row):
        parts = [first, '"' + row[1:], '"On second thought, go ahead," she said.']
        middle = read_rows(row)
        last = read_rows("+On second thought, go ahead,", "-she said.")
        for chunks, expected in ((parts, [middle, last]), ([parts[0], "\n\n".join(parts[1:])], [middle + last])):
            for mode in MODES:
                with self.subTest(mode=mode, chunks=chunks):
                    params = LLMGenParams(segmentation=mode)
                    policy = worker.get_segment_auto_quote_policy(params)
                    analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
                    report = worker.validate_segment_for_params(chunks[1], expected[0], params, analyses[1])
                    self.assertTrue(report["passed"], report["findings"])
                    marks = worker.get_step1_quote_resolutions(chunks, params)
                    self.assertEqual("quote_forced" if mode == "quotes" else None, marks[1])
                    saved, labels = [], []
                    groups = [read_rows("+" + first[1:]), *expected]
                    for chunk, analysis, rows in zip(chunks, analyses, groups, strict=True):
                        self.assertFalse(analysis["repairs"])
                        actual = worker.segment_chunk_adaptively(get_client(rows), "stub", chunk, params,
                                                                 quote_analysis=analysis, resolution_sink=labels)
                        self.assertEqual(rows, actual)
                        saved.extend(actual)
                    for counts in (None, list(map(len, groups))):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            saved, chunks, len(chunks), auto_quote_roles=policy, segment_controls=params,
                            quote_resolutions=marks, resolutions=labels, segment_chunk_counts=counts))
                    for wrong in (read_rows("-On second thought, go ahead,", "-she said."),
                                  read_rows("+On second thought, go ahead,", "+she said.")):
                        reply = middle + wrong if len(chunks) == 2 else wrong
                        report = worker.validate_segment_for_params(chunks[-1], reply, params, analyses[-1])
                        self.assertFalse(report["passed"])

    def test_an_ellipsis_at_a_cut_can_close_in_the_next_chunk(self):
        chunks = ['"Wait,', '". . . I am', 'still here," she said.']
        _, middle, last = pq.iter_chunk_quote_analyses(chunks)
        self.assertTrue(worker.is_marks_split_unvouched(middle))
        self.assertEqual(read_rows("+. . . I am"), middle["regions"])
        self.assertEqual(read_rows("+still here,", "-she said."), last["regions"])
        self.assertFalse(last["repairs"])

    def test_a_spoken_pause_stays_open_until_a_closer_beyond_unmarked_cuts(self):
        chunks = ['"I asked you,', '". . . to watch', 'for the gate', 'and keep it shut," he said.']
        rows = [read_rows("+I asked you,"), read_rows("+. . . to watch"), read_rows("+for the gate"),
                read_rows("+and keep it shut,", "-he said.")]
        self.check_spoken_pause(chunks, rows)

    def test_a_pause_can_close_after_padding_or_a_number_across_unmarked_cuts(self):
        chunks = ['"I asked you,', '". . . to watch for', 'the gate and keep']
        rows = [read_rows("+I asked you,"), read_rows("+. . . to watch for"), read_rows("+the gate and keep")]
        for tail, last in ((['it shut, " he said.'], [read_rows("+it shut,", "-he said.")]),
                           (['it shut,', '" he said.'], [read_rows("+it shut,"), read_rows("-he said.")]),
                           (['it shut.', '" She left.'], [read_rows("+it shut."), read_rows("-She left.")]),
                           (['it until 5" Tom said.'], [read_rows("+it until 5", "-Tom said.")]),
                           (['it until 5" he said.', 'She left.'],
                            [read_rows("+it until 5", "-he said."), read_rows("-She left.")])):
            with self.subTest(tail=tail):
                self.check_spoken_pause(chunks + tail, rows + last)

    def test_a_new_padded_turn_can_start_with_words_that_look_like_a_tag(self):
        front = ['"Wait,', '". . . Mira stopped.', 'She reached the gate.']
        front_rows = [read_rows("+Wait,"), read_rows("-. . . Mira stopped."), read_rows("-She reached the gate.")]
        for lead in ("At last she called,", "Mira said:"):
            for end in ([], ['yes this morning," she continued.']):
                with self.subTest(lead=lead, end=end):
                    rows = front_rows + [read_rows("-" + lead, "+He said")]
                    if end:
                        rows.append(read_rows("+yes this morning,", "-she continued."))
                    chunks = front + [lead + ' " He said'] + end
                    for mode in MODES:
                        with self.subTest(mode=mode):
                            params = LLMGenParams(segmentation=mode)
                            policy = worker.get_segment_auto_quote_policy(params)
                            analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
                            self.assertEqual(0, analyses[1]["final_depth"])
                            for chunk, analysis, entries in zip(chunks, analyses, rows, strict=True):
                                actual = worker.segment_chunk_adaptively(
                                    get_client(entries), "stub", chunk, params, quote_analysis=analysis)
                                self.assertEqual(entries, actual)

    def test_a_padded_or_numeric_closer_can_precede_a_new_turn(self):
        front = ['"I asked you,', '". . . to watch', 'for the gate']
        front_rows = [read_rows("+I asked you,"), read_rows("+. . . to watch"), read_rows("+for the gate")]
        for spoken, closer in (("and keep it shut,", ' "'), ("and leave by 5", '"'),
                               ("and that was all she said,", ' "')):
            with self.subTest(spoken=spoken):
                self.check_spoken_pause(
                    front + [spoken + closer + ' he said. "Go now," he continued.'],
                    front_rows + [read_rows("+" + spoken, "-he said.", "+Go now,", "-he continued.")])

    def test_each_nested_term_checks_only_the_text_before_the_next_mark(self):
        text = '"home" by ' * 40 + 'the gate," he said.'
        with patch.object(single_spans, "_is_straight_utterance",
                          wraps=single_spans._is_straight_utterance) as check:
            result = single_spans._get_same_mark_terms_end(text, 0, len(text), stop_at_speech=True)
        self.assertEqual(text.rfind('"home"') + len('"home"'), result)
        self.assertEqual(40, check.call_count)
        self.assertLessEqual(sum(end - close for _, close, end in (call.args for call in check.call_args_list)),
                             len(text))

    def check_spoken_pause(self, chunks, rows):
        for mode in MODES:
            with self.subTest(mode=mode):
                params = LLMGenParams(segmentation=mode)
                policy = worker.get_segment_auto_quote_policy(params)
                analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
                marks = worker.get_step1_quote_resolutions(chunks, params)
                saved, labels = [], []
                for chunk, entries, analysis in zip(chunks, rows, analyses, strict=True):
                    report = worker.validate_segment_for_params(chunk, entries, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    if '"' in chunk and entries[-1]["type"] == "NARRATOR":
                        wrong = entries[:-1] + read_rows("+" + entries[-1]["text"])
                        self.assertFalse(worker.validate_segment_for_params(chunk, wrong, params, analysis)["passed"])
                    actual = worker.segment_chunk_adaptively(
                        get_client(entries), "stub", chunk, params, quote_analysis=analysis, resolution_sink=labels)
                    self.assertEqual(entries, actual)
                    saved.extend(actual)
                for counts in (None, list(map(len, rows))):
                    self.assertTrue(pq.is_completed_prefix_matching(
                        saved, chunks, len(chunks), auto_quote_roles=policy, segment_controls=params,
                        quote_resolutions=marks, resolutions=labels, segment_chunk_counts=counts))

    def test_a_quoted_term_can_precede_the_outer_closer_beyond_an_unmarked_cut(self):
        chunks = ['"I asked you,', '". . . to watch', 'for the gate', 'they call "home" by the door," he said.']
        rows = read_rows('+they call "home" by the door,', "-he said.")
        for mode in MODES:
            with self.subTest(mode=mode):
                params = LLMGenParams(segmentation=mode)
                policy = worker.get_segment_auto_quote_policy(params)
                last = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))[-1]
                report = worker.validate_segment_for_params(chunks[-1], rows, params, last)
                self.assertTrue(report["passed"], report["findings"])

    def test_a_pause_cannot_borrow_a_closer_across_a_paragraph_or_another_turn(self):
        for tail in (['Then she waited.\n\nThe bell rang,', 'once," he said.'],
                     ['Then she waited.', 'The bell rang.\u2029Once," he said.'],
                     ['Then she waited.', '"Stay," he said.'],
                     ['Then she waited.', '" He said. " she repeated.'],
                     ['Then she waited.', '" Listen to me.', '" Go home. " he said.'],
                     ['Then she waited.', '" Listen to me.\n\n" Go home. " he said.'],
                     ['Then she waited.', '“Stay,” he said.', 'once," he said.'],
                     ['Then she waited.', '“Stay,” he said. “Wait," she answered.'],
                     ['Then she waited.', 'The sign read "Closed". "Stay," he said.'],
                     ['Then she waited.', 'The sign read "Closed" in 6" letters.'],
                     ['Then she waited.', 'The frame was 6" wide.', 'once," he said.']):
            with self.subTest(tail=tail):
                pause = list(pq.iter_chunk_quote_analyses(['"Wait,', '". . . Mira stopped.', *tail]))[1]
                self.assertEqual(0, pause["final_depth"])
                self.assertEqual(read_rows("-. . . Mira stopped."), pause["regions"])

    def test_a_saved_spoken_pause_after_a_comma_can_resume_without_freeing_the_next_tag(self):
        parts = ['"Wait,', '". . . I am still here.', '"Stay," he said.']
        rows = read_rows("+Wait,", "+. . . I am still here.", "+Stay,", "-he said.")
        for chunks, counts in ((parts, [1, 1, 2]), ([parts[0], "\n\n".join(parts[1:])], [1, 3])):
            for mode in MODES:
                params = LLMGenParams(segmentation=mode)
                marks = worker.get_step1_quote_resolutions(chunks, params)
                saved = ["clean" if mode == "llm" else "quote_presegmented_continuation"] * len(chunks)
                if mode == "auto":
                    saved[-1] = "clean"
                for stored in (None, counts):
                    with self.subTest(chunks=chunks, mode=mode, counts=stored):
                        options = dict(auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                                       segment_controls=params, quote_resolutions=marks, resolutions=saved,
                                       segment_chunk_counts=stored)
                        self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, len(chunks), **options))
                        if mode != "llm":
                            wrong = rows[:-1] + read_rows("+he said.")
                            self.assertFalse(pq.is_completed_prefix_matching(wrong, chunks, len(chunks), **options))

    def test_an_ellipsis_does_not_free_a_separate_pair_in_the_same_paragraph(self):
        for pair in ('"Stay,"', '“Stay,”'):
            with self.subTest(pair=pair):
                chunk = f'". . . Mira waited. {pair} he said.'
                _, analysis, _ = pq.iter_chunk_quote_analyses(['"Wait,', chunk, "The gate swung shut."])
                rows = read_rows("-. . . Mira waited.", "+Stay,", "-he said.")
                wrong = read_rows("-. . . Mira waited.", "-Stay,", "-he said.")
                self.assertTrue(pq.validate_segment_quality(chunk, rows, analysis)["passed"])
                self.assertFalse(pq.validate_segment_quality(chunk, wrong, analysis)["passed"])

    def test_an_inch_mark_is_neither_a_second_turn_nor_a_closer_after_a_pause(self):
        body = '. . . I am still 6" taller.'
        chunk = '"' + body
        _, analysis, _ = pq.iter_chunk_quote_analyses(['"Wait', chunk, '"Stay," he said.'])
        self.assertEqual([body], [row["text"] for row in analysis["regions"]])
        for role in ("+", "-"):
            with self.subTest(role=role):
                self.assertTrue(pq.validate_segment_quality(chunk, read_rows(role + body), analysis)["passed"])

    def test_a_padded_opener_after_prose_allows_a_spoken_middle_paragraph(self):
        parts = ['Mira reached the gate. " Wait,', *PADDED[1:]]
        for mode in MODES:
            with self.subTest(mode=mode):
                params = LLMGenParams(segmentation=mode)
                _, analysis, _ = pq.iter_chunk_quote_analyses(
                    parts, auto_quote_roles=worker.get_segment_auto_quote_policy(params))
                rows = read_rows("+Before leaving, remember the key.")
                report = worker.validate_segment_for_params(parts[1], rows, params, analysis)
                self.assertTrue(report["passed"], report["findings"])

    def test_a_spaced_ellipsis_can_start_the_next_paragraph_of_a_speech(self):
        for pause in (". . .", ".\xa0.\xa0."):
            speech = pause + " I am still here,"
            chunk = f'"{speech}" she said.'
            rows = read_rows("+" + speech, "-she said.")
            for mode in MODES:
                with self.subTest(pause=pause, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    _, analysis = pq.iter_chunk_quote_analyses(
                        ['"Wait', chunk], auto_quote_roles=worker.get_segment_auto_quote_policy(params))
                    report = worker.validate_segment_for_params(chunk, rows, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    self.assertEqual(rows, analysis["regions"])
                    self.assertEqual([chunk.rindex('"')], analysis.get("outer_quote_closers"))
                    self.assertFalse(analysis["repairs"])

    def test_a_reporting_tag_between_two_padded_turns_stays_with_the_narrator(self):
        parts = ['" Wait,', '" she said.', '" Good night. "']
        tag = read_rows("-she said.")
        speech = read_rows("+Good night.")
        for chunks, expected in ((parts, [tag, speech]), ([parts[0], "\n\n".join(parts[1:])], [tag + speech])):
            for mode in MODES:
                with self.subTest(chunks=chunks, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    analyses = list(pq.iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=worker.get_segment_auto_quote_policy(params)))
                    for chunk, analysis, rows in zip(chunks[1:], analyses[1:], expected, strict=True):
                        report = worker.validate_segment_for_params(chunk, rows, params, analysis)
                        self.assertTrue(report["passed"], report["findings"])
                        self.assertEqual(rows, analysis["regions"])
                        self.assertEqual(0, analysis["final_depth"])
                        self.assertFalse(analysis["repairs"])
                    self.assertEqual([0], analyses[1].get("outer_quote_closers", [])[:1])

    def test_a_spaced_ellipsis_without_a_later_quote_can_follow_a_closer(self):
        _, analysis = pq.iter_chunk_quote_analyses(['"Wait', '". . . Then silence.'])
        self.assertEqual([0], analysis.get("outer_quote_closers"))
        self.assertEqual(read_rows("-. . . Then silence."), analysis["regions"])
        self.assertFalse(analysis["repairs"])

    def test_a_later_chunk_does_not_turn_a_single_stop_or_comma_into_a_pause(self):
        for tail in (". She left.", ", she said."):
            with self.subTest(tail=tail):
                _, analysis, _ = pq.iter_chunk_quote_analyses(['"Wait', '"' + tail, "The gate swung shut."])
                self.assertEqual([0], analysis.get("outer_quote_closers"))
                self.assertEqual(read_rows("-" + tail), analysis["regions"])
                self.assertEqual(0, analysis["final_depth"])

    def test_a_padded_continuation_needs_a_lowercase_tag_after_a_clause_to_close(self):
        for start, middle in (("Wait,", "She said."), ("That was what", "she said."), ("Wait,", "come back.")):
            with self.subTest(start=start, middle=middle):
                _, analysis, _ = pq.iter_chunk_quote_analyses([f'" {start}', f'" {middle}', '" Good night. "'])
                self.assertEqual(read_rows("+" + middle), analysis["regions"])
                self.assertEqual(1, analysis["final_depth"])

    def test_a_padded_middle_paragraph_keeps_the_turn_open_until_the_last_paragraph(self):
        middle = read_rows("+Before leaving, remember the key.")
        last = read_rows("+And come straight home.", "-she said.")
        for chunks, expected in ((PADDED, [middle, last]), ([PADDED[0], "\n\n".join(PADDED[1:])], [middle + last])):
            for mode in MODES:
                with self.subTest(mode=mode, chunks=chunks):
                    params = LLMGenParams(segmentation=mode)
                    analyses = list(pq.iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=worker.get_segment_auto_quote_policy(params)))
                    self.assertEqual([1] * (len(chunks) - 1) + [0], [a["final_depth"] for a in analyses])
                    for chunk, analysis, rows in zip(chunks[1:], analyses[1:], expected, strict=True):
                        self.assertEqual(rows, analysis["regions"])
                        self.assertFalse(analysis["repairs"])
                        report = worker.validate_segment_for_params(chunk, rows, params, analysis)
                        self.assertTrue(report["passed"], report["findings"])

    def test_saved_padded_dialogue_resumes_with_and_without_chunk_counts(self):
        rows = read_rows("+Wait,", "+Before leaving, remember the key.", "+And come straight home.", "-she said.")
        # Keep the worker's saved labels independent of the new reading of the marks.
        for chunks, counts in ((PADDED, [1, 1, 2]), ([PADDED[0], "\n\n".join(PADDED[1:])], [1, 3])):
            for mode in MODES:
                params = LLMGenParams(segmentation=mode)
                marks = worker.get_step1_quote_resolutions(chunks, params)
                saved = ["clean" if mode == "llm" else "quote_presegmented_continuation"] * len(chunks)
                if mode == "auto":
                    saved[-1] = "clean"
                for stored in (None, counts):
                    with self.subTest(mode=mode, chunks=chunks, counts=stored):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            rows, chunks, len(chunks), auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                            segment_controls=params, quote_resolutions=marks, resolutions=saved,
                            segment_chunk_counts=stored))

    def test_a_comma_or_period_outside_a_carried_quote_stays_with_the_narrator(self):
        for mode in MODES:
            params = LLMGenParams(segmentation=mode)
            for tail in (", she said.", ". Next.", ",", "."):
                with self.subTest(mode=mode, tail=tail):
                    chunk = '"' + tail
                    _, analysis = pq.iter_chunk_quote_analyses(
                        ['"Wait', chunk], auto_quote_roles=worker.get_segment_auto_quote_policy(params))
                    self.assertEqual([0], analysis.get("outer_quote_closers"))
                    self.assertFalse(analysis["repairs"])
                    rows = read_rows("-" + tail)
                    self.assertEqual(rows, analysis["regions"])
                    report = worker.validate_segment_for_params(chunk, rows, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    if len(tail) > 1:
                        wrong = worker.validate_segment_for_params(chunk, read_rows("+" + tail), params, analysis)
                        self.assertFalse(wrong["passed"])

    def test_a_dot_starting_an_ellipsis_or_decimal_can_still_open_speech(self):
        for body in ("...Wait.", ".5 miles."):
            with self.subTest(body=body):
                _, analysis = pq.iter_chunk_quote_analyses(['"Wait', f'"{body}"'])
                self.assertEqual(read_rows("+" + body), analysis["regions"])
                self.assertFalse(analysis["repairs"])

    def test_one_padded_neighbor_cannot_reopen_an_unpaired_closer(self):
        for left, right in (('"Wait,', '" Good night. "'), ('" Wait,', '"Good night."'),
                            ('A bell rang. " Wait,', '" Good night. "'), ('" Wait,', 'A bell rang.')):
            with self.subTest(left=left, right=right):
                _, analysis, _ = pq.iter_chunk_quote_analyses([left, '" She left.', right])
                self.assertEqual(read_rows("-She left."), analysis["regions"])
                self.assertEqual(0, analysis["final_depth"])

    def test_padded_neighbors_do_not_override_an_empty_turn_or_a_local_pair(self):
        for middle in ('"', '" She left. "Goodbye," he said.'):
            with self.subTest(middle=middle):
                _, analysis, _ = pq.iter_chunk_quote_analyses(['" Wait,', middle, '" Good night. "'])
                self.assertEqual([0], analysis.get("outer_quote_closers", [])[:1])
                self.assertEqual(0, analysis["final_depth"])

    def test_an_immediate_closer_leaves_the_sign_narrated_and_the_answer_spoken(self):
        chunk = '" She left. The sign read "Closed". "Yes" was the answer.'
        chunks = ['"Wait,', chunk]
        params = LLMGenParams(segmentation="auto")
        first, analysis = pq.iter_chunk_quote_analyses(chunks)
        self.assertEqual((1, 1, 0), (first["final_depth"], analysis["initial_depth"], analysis["final_depth"]))
        self.assertEqual(0, analysis["outer_quote_closers"][0])
        self.assertFalse(analysis["repairs"])
        self.assertFalse(any("source_label" in row for row in analysis["regions"]))
        rows = read_rows('-She left. The sign read "Closed".', "+Yes", "-was the answer.")
        self.assertEqual(rows, worker.get_settled_marks_regions(chunk, analysis))
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
        for wrong in (read_rows("-She left. The sign read", "+Closed", "-.", "+Yes", "-was the answer."),
                      read_rows("-" + chunk[2:])):
            with self.subTest(wrong=wrong):
                report = worker.validate_segment_for_params(chunk, wrong, params, analysis)
                self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])
        marks = worker.get_step1_quote_resolutions(chunks, params)
        for reply, reason in ((rows, "clean"), (read_rows("-Other words."), "quote_continuation_fallback")):
            with self.subTest(reason=reason):
                labels = []
                saved = worker.segment_chunk_adaptively(get_client(reply), "stub", chunk, params,
                                                        quote_analysis=analysis, resolution_sink=labels)
                self.assertEqual([reason], labels)
                self.assertEqual(rows, saved)
                self.assertTrue(pq.is_completed_prefix_matching(
                    read_rows("+Wait,") + saved, chunks, 2, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=marks, resolutions=[worker.get_missing_resolutions(marks)[0], *labels],
                    segment_chunk_counts=[1, len(saved)]))

    def test_a_closer_needs_no_second_pair_and_cannot_borrow_one_in_the_next_paragraph(self):
        for text in ('" She left.', '" She left.\n\n" Bonjour " she said.', '" She left. " Goodbye " she said.',
                     '"', '＂ She left.'):
            with self.subTest(text=text):
                _, analysis = pq.iter_chunk_quote_analyses([text[0] + "Wait,", text])
                self.assertEqual([0], analysis.get("outer_quote_closers", [])[:1])
                self.assertFalse(analysis["repairs"])
                if len(text) > 1:
                    self.assertEqual(read_rows("-She left.")[0], analysis["regions"][0])

    def test_the_next_opener_can_start_a_turn_that_ends_in_another_chunk(self):
        _, middle, last = pq.iter_chunk_quote_analyses(['"Wait,', '" She left. "Goodbye,', 'my friend."'])
        self.assertEqual(read_rows("-She left.", "+Goodbye,"), middle["regions"])
        self.assertEqual(read_rows("+my friend."), last["regions"])

    def test_a_repeated_opener_keeps_the_turn_with_or_without_inner_spaces(self):
        for mark, gap in (('"', ''), ('"', ' '), ('"', '\u202f'), ('＂', '\u3000')):
            body = "Bonjour" if gap else "And then she left."
            quote = mark + gap + body + gap + mark
            for chunks in ([mark + "Wait,", quote + " she said."], [mark + "Wait,\n\n" + quote + " she said."]):
                with self.subTest(chunks=chunks):
                    analysis = list(pq.iter_chunk_quote_analyses(chunks))[-1]
                    self.assertFalse(analysis["repairs"])
                    self.assertEqual(chunks[-1].rindex(mark), analysis["outer_quote_closers"][0])
                    self.assertEqual(read_rows("+" + body, "-she said."), analysis["regions"][-2:])

    def test_a_spaced_closer_can_touch_a_tag_or_precede_a_measurement(self):
        for text, speech, rest in (('" Bonjour " The board was 6" wide.', "Bonjour", 'The board was 6" wide.'),
                                   ('" 你好 "她说。', "你好", "她说。")):
            with self.subTest(text=text):
                _, analysis = pq.iter_chunk_quote_analyses(['"Wait,', text])
                self.assertEqual(read_rows("+" + speech, "-" + rest), analysis["regions"])
                self.assertFalse(analysis["repairs"])

    def test_explicit_labels_can_introduce_a_pause_and_colonless_labels_can_introduce_words(self):
        for text, speech in (('MIRA: "..."', "..."), ('MIRA： "!"', "!"), ("MIRA「…」", "…"),
                             ("MIRA『…』", "…"), ('MIRA "7!"', "7!"), ('MIRA "...Yes!"', "...Yes!")):
            with self.subTest(text=text):
                self.assertEqual([{"type": "SPOKEN", "text": speech, "source_label": "MIRA"}],
                                 pq.analyze_outer_quote_regions(text)["regions"])
