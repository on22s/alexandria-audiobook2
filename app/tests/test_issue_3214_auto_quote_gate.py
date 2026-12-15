"""Step 1 lets a reply settle default roles without changing Auto routing (#3214, #2928)."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import bracket_roles
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams


MOTTO = "He kept the old motto in mind, “We never close.”"
HINT = "Nobody in our house could ever say “sorry” and mean it."
TAG = "“Wait here,” Mara said."
TAIL = [{"type": "SPOKEN", "text": "Wait here,"}, {"type": "NARRATOR", "text": "Mara said."}]
PAUSES = ("…", "…?", "…!", "—…")
# The gate matches the raw quote body, so spaces inside the marks must still bind (« …? » in French).
PADDED_PAUSES = ("…? ", " —…", "\u00a0…!\u00a0")

# #3305. Keep the controls in the same model-routed context as the pauses.
PAUSE_CASES = (
    *((f"“{body}”", True) for body in (
        "...?", "...!", "—...", "……?", "…?!", "?…", "—…?", "…—", "–…", "-…", " …？！ ", "…？", "…！")),
    *((quote, True) for quote in ("「…？」", "「…！」", "『…？』", "『…！』", "‘…’", "‘…?’", "‘ …? ’")),
    *((f"“{body}”", False) for body in (".", "?", "!", "?!", "…A", "2…", "…? Later", "half-way…")),
)
SPLIT_PAUSES = (("“…", "?”"), ("“—", "…”"), ("“.", "..!”"), ("「…", "！」"), ("‘…", "?’"),
                ('"...', '?"'), ("『…", "？』"))


def narrated(*paragraphs):
    return [{"type": "NARRATOR", "text": text} for text in paragraphs]


class AutoQuoteGateTests(unittest.TestCase):
    def setUp(self):
        self.params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.AUTO_QUOTE_CUT_PLAN)

    def test_only_the_chunk_with_a_hint_calls_the_model_and_keeps_its_answer(self):
        client = Mock()
        create = client.chat.completions.create
        for paragraphs in ((MOTTO,), (MOTTO, HINT)):
            with self.subTest(paragraphs=paragraphs):
                chunk = "\n\n".join((*paragraphs, TAG))
                reply = narrated(*paragraphs) + TAIL
                message = SimpleNamespace(content=json.dumps(reply, ensure_ascii=False))
                create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                                      usage=None)
                rows = worker.segment_chunk_adaptively(client, "stub", chunk, self.params)
                if HINT in paragraphs:
                    create.assert_called_once()
                    self.assertEqual(reply, rows)
                else:
                    create.assert_not_called()
                    self.assertEqual(narrated(MOTTO.split("“")[0].strip()) +
                                     [{"type": "SPOKEN", "text": "We never close."}] + TAIL, rows)

    def test_live_and_saved_rows_agree_on_guesses_and_tagged_speech(self):
        chunk = "\n\n".join((MOTTO, HINT, TAG))
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
        start, end = chunk.index("“"), chunk.index("”")
        self.assertIn((start, end, "SPOKEN"), analysis["auto_quote_defaults"])
        spoken = narrated(chunk[:start].strip()) + [{"type": "SPOKEN", "text": "We never close."}]
        for rows, codes in (
                (narrated(MOTTO, HINT) + TAIL, []),
                (spoken + narrated(HINT) + TAIL, []),
                (narrated(MOTTO, HINT, TAG), ["quote_region_misclassified"])):
            with self.subTest(rows=rows):
                report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
                saved = pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=True)
                self.assertEqual(not codes, saved)
                self.assertEqual(saved, report["passed"])
                self.assertEqual(codes, [finding["code"] for finding in report["findings"]])
                if codes:
                    self.assertEqual(3, report["findings"][0]["entry_number"])
        self.assertIn((start, end, "SPOKEN"), pq.get_auto_quote_reply_spans(chunk, analysis, True))

    def test_live_gate_requires_a_spoken_pause_beside_a_narrated_guess(self):
        rows = narrated(MOTTO, HINT)
        for body in (*PAUSES, *PADDED_PAUSES):
            with self.subTest(body=body):
                quote = f"“{body}”"
                chunk = "\n\n".join((MOTTO, HINT, quote))
                spoken = rows + [{"type": "SPOKEN", "text": body.strip()}]
                report = worker.validate_segment_for_params(chunk, spoken, self.params)
                self.assertTrue(report["passed"], report["findings"])
                rejected = worker.validate_segment_for_params(chunk, rows + narrated(quote), self.params)
                self.assertEqual([("quote_region_misclassified", 3)],
                                 [(f["code"], f["entry_number"]) for f in rejected["findings"]])

    def test_a_written_lead_cannot_turn_a_pause_guess_into_a_routing_hint(self):
        for body in (*PAUSES, "Wait…?", "…! Later", "—…Wait"):
            with self.subTest(body=body):
                chunk = f'The words "{body}" faded.\n\n{HINT}'
                analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
                start, end = chunk.index('"'), chunk.rindex('"')
                self.assertIn((start, end, "SPOKEN"), analysis["auto_quote_defaults"])
                spans = pq.get_auto_quote_reply_spans(chunk, analysis, True)
                self.assertIn((start, end, "SPOKEN" if body in PAUSES else None), spans)

    def test_a_single_period_or_words_with_an_ellipsis_are_not_a_lone_pause(self):
        for quote in ("“.”", "“Wait…”", "“...Later”", "“Wait…?”", "“…! Later”", "“—…Wait”"):
            with self.subTest(quote=quote):
                chunk = "\n\n".join((quote, HINT, TAG))
                rows = narrated(quote, HINT) + TAIL
                report = worker.validate_segment_for_params(chunk, rows, self.params)
                self.assertTrue(report["passed"], report["findings"])
                self.assertTrue(pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=True))

    def test_resume_requires_a_spoken_pause_beside_a_narrated_guess(self):
        rows = narrated(MOTTO, HINT)
        for body in (*PAUSES, *PADDED_PAUSES):
            quote = f"“{body}”"
            chunk = "\n\n".join((MOTTO, HINT, quote))
            resolution = worker.get_step1_quote_decisions([chunk], self.params)[0][1]
            self.assertIsNone(resolution)
            for controls in ({}, dict(segment_controls=self.params, quote_resolutions=[resolution],
                                      resolutions=["clean"], segment_chunk_counts=[3])):
                with self.subTest(body=body, saved_counts=bool(controls)):
                    self.assertTrue(pq.is_completed_prefix_matching(
                        rows + [{"type": "SPOKEN", "text": body.strip()}], [chunk], 1, auto_quote_roles=True, **controls))
                    self.assertFalse(pq.is_completed_prefix_matching(
                        rows + narrated(quote), [chunk], 1, auto_quote_roles=True, **controls))

    def test_pause_routing_keeps_speech_only_for_complete_pauses(self):
        for body, role in (("...?", "SPOKEN"), ("…?!", "SPOKEN"), ("–…", "SPOKEN"),
                           ("…？", "SPOKEN"), ("Wait…?!", None), ("half-way…", None)):
            with self.subTest(body=body):
                chunk = f'The words "{body}" faded.\n\n{HINT}'
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                self.assertIn((chunk.index('"'), chunk.rindex('"'), role),
                              pq.get_auto_quote_reply_spans(chunk, analysis, True))
        for chunks in (["‘…", "?’"], ["‘…", "? Later’"], ["‘…", "2?’"], ["‘?", "!’"], ["‘…", "?”"]):
            with self.subTest(chunks=chunks):
                for chunk, analysis in zip(chunks, pq.iter_chunk_quote_analyses(chunks), strict=True):
                    spans = pq.get_auto_quote_reply_spans(chunk, analysis, True)
                    self.assertEqual(["SPOKEN"] if chunks[1] == "?’" else [], [s[2] for s in spans or ()])

    def test_live_pause_shapes_and_near_misses(self):
        for quote, pause in PAUSE_CASES:
            with self.subTest(quote=quote):
                chunk = "\n\n".join((MOTTO, HINT, quote))
                rows = narrated(MOTTO, HINT)
                report = worker.validate_segment_for_params(chunk, rows + narrated(quote), self.params)
                self.assertEqual([] if not pause else [("quote_region_misclassified", 3)],
                                 [(f["code"], f["entry_number"]) for f in report["findings"]])
                if pause:
                    spoken = rows + [{"type": "SPOKEN", "text": quote[1:-1].strip()}]
                    report = worker.validate_segment_for_params(chunk, spoken, self.params)
                    self.assertTrue(report["passed"], report["findings"])

    def test_resume_pause_shapes_and_near_misses(self):
        for quote, pause in PAUSE_CASES:
            for prefix in ((MOTTO, HINT), ()) if pause else ((MOTTO, HINT),):
                chunks = ["\n\n".join((*prefix, quote))]
                rows = narrated(*prefix)
                with self.subTest(quote=quote, prefix=prefix):
                    self.assert_resume(chunks, [len(rows) + 1], rows + narrated(quote), not pause)
                    if pause:
                        self.assert_resume(chunks, [len(rows) + 1],
                                           rows + [{"type": "SPOKEN", "text": quote[1:-1].strip()}], True)

    def assert_resume(self, chunks, counts, rows, accepted):
        expected = [decision[1] for decision in worker.get_step1_quote_decisions(chunks, self.params)]
        for controls in ({}, dict(segment_controls=self.params, quote_resolutions=expected,
                                  resolutions=[r or "clean" for r in expected], segment_chunk_counts=counts)):
            with self.subTest(counts=controls.get("segment_chunk_counts")):
                self.assertEqual(accepted, pq.is_completed_prefix_matching(
                    rows, chunks, len(counts), auto_quote_roles=True, **controls))

    def test_live_split_pause_requires_both_halves_spoken(self):
        for left, right in SPLIT_PAUSES:
            chunks = [left, right]
            analyses = pq.iter_chunk_quote_analyses(chunks)
            for chunk, body, analysis in zip(chunks, (left[1:], right[:-1]), analyses, strict=True):
                with self.subTest(chunks=chunks, chunk=chunk):
                    spoken = [{"type": "SPOKEN", "text": body}]
                    report = worker.validate_segment_for_params(chunk, spoken, self.params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    for text in (body, chunk):
                        report = worker.validate_segment_for_params(chunk, narrated(text), self.params, analysis)
                        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def test_resume_split_pause_checks_each_chunk_and_its_neighbours(self):
        for left, right in SPLIT_PAUSES:
            for context in (False, True):
                chunks = [HINT + "\n\n" + left, right + "\n\n" + TAG] if context else [left, right]
                first = narrated(HINT) if context else []
                last = TAIL if context else []
                counts = [len(first) + 1, len(last) + 1]
                head = [{"type": "SPOKEN", "text": left[1:]}]
                tail = [{"type": "SPOKEN", "text": right[:-1]}]
                with self.subTest(chunks=chunks):
                    self.assert_resume(chunks, counts, first + head + tail + last, True)
                    self.assert_resume(chunks, counts[:1], first + narrated(left), False)
                    self.assert_resume(chunks, counts, first + head + narrated(right) + last, False)
                    if context:
                        bad_tag = narrated("“Wait here,”", "Mara said.")
                        self.assert_resume(chunks, counts, first + head + tail + bad_tag, False)

    def assert_saved_system(self, phrase, message, accepted):
        # The model also narrated an unrelated default in this same chunk.
        hint = "She wrote “A” twice."
        chunk = "\n\n".join((phrase, MOTTO, hint, TAG))
        opening, closing = ("“", "”") if "“" in phrase else ("‘", "’")
        before, rest = phrase.split(opening)
        after = rest.split(closing)[1]
        reply = narrated(before.strip()) + [{"type": "SYSTEM", "text": message}]
        reply += narrated(after.strip(), MOTTO, hint) + TAIL
        saved = bracket_roles.get_model_system_rows(reply)
        self.assertEqual(accepted, pq.is_completed_prefix_matching(saved, [chunk], 1, auto_quote_roles=True))

    def test_saved_system_hint_without_marks_resumes_with_system_off(self):
        self.assert_saved_system(HINT, "sorry", True)

    def test_saved_system_hint_with_marks_resumes_with_system_off(self):
        self.assert_saved_system(HINT, "“sorry”", True)

    def test_saved_system_narrator_rule_without_marks_resumes_with_system_off(self):
        self.assert_saved_system("The sign read “Closed” in red.", "Closed", True)

    def test_saved_system_narrator_guess_without_marks_resumes_with_system_off(self):
        self.assert_saved_system("He copied, ‘never close’ in blue.", "never close", True)

    def test_saved_system_needs_marks_for_a_newly_freed_speech_guess_with_system_off(self):
        phrase = "He copied the old motto “We never close.” in blue."
        self.assert_saved_system(phrase, "We never close.", False)
        self.assert_saved_system(phrase, "“We never close.”", True)

    def test_punctuation_does_not_bind_a_guess_or_free_a_rule(self):
        for phrase, default in (
                ("He swung the blade, “cleaving the air” in one stroke.", True),
                ("He copied the old motto “We never close,” in blue.", True),
                ("He copied the old motto “We never close.” in blue.", True),
                ("She said, “Stay here.”", False),
                ("“Go now,” she said.", False)):
            with self.subTest(phrase=phrase):
                chunk = "\n\n".join((phrase, HINT, TAG))
                analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
                span = (phrase.index("“"), phrase.index("”"), "SPOKEN")
                self.assertEqual(default, span in analysis["auto_quote_defaults"])
                self.assertIn(span, pq.get_auto_quote_reply_spans(chunk, analysis, True))
                if default:
                    # Without the hint Auto saves the guess and never calls the model (#2928).
                    client = Mock()
                    plain = "\n\n".join((phrase, TAG))
                    rows = worker.segment_chunk_adaptively(client, "stub", plain, self.params)
                    client.chat.completions.create.assert_not_called()
                    self.assertIn({"type": "SPOKEN", "text": phrase[span[0] + 1:span[1]]}, rows)

                report = worker.validate_segment_for_params(chunk, narrated(phrase, HINT) + TAIL,
                                                            self.params, analysis)
                self.assertEqual([] if default else ["quote_region_misclassified"],
                                 [finding["code"] for finding in report["findings"]])

    def test_mixed_prefix_uses_the_same_defaults_with_or_without_saved_counts(self):
        # The dropped comma in the second chunk requires B1's per-chunk check.
        first = "Players could pick the ‘Extreme’ mode. " + MOTTO
        second = ("Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway "
                  "in the evening breeze. She paused beside the wooden gate, adjusted her heavy wool cloak, "
                  "and stepped onto the wet cobblestones.")
        chunks = [first + "\n\n" + TAG, second]
        decisions = worker.get_step1_quote_decisions(chunks, self.params)
        self.assertEqual((pq.QUOTE_PRESEGMENTED, "auto_quote_roles_agree"), decisions[0][1:])
        self.assertIn({"type": "SPOKEN", "text": "We never close."}, decisions[0][0])
        self.assertIsNone(decisions[1][1])
        rows = narrated(first) + TAIL + narrated(second.replace("harbor,", "harbor"))
        self.assertFalse(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))
        for counts in (None, [3, 1]):
            with self.subTest(counts=counts):
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, chunks, 2, auto_quote_roles=True, segment_controls=self.params,
                    quote_resolutions=[decision[1] for decision in decisions],
                    resolutions=[pq.QUOTE_PRESEGMENTED, "clean"], segment_chunk_counts=counts))
