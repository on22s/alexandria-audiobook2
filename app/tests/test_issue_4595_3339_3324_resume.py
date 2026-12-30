"""Step 1 resume gives the verdict of the live gate on printed labels, touching quotations and whole speeches.

#3324, #3339, #3353, #3356 and #4595. The tests of #3272 are in `test_issue_3250_3098_step1_recovery`.
"""
import itertools
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_checkpoint_prefix as cp
import three_pass_generate as tp
from bracket_roles import is_model_system_allowed
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.test_issue_4562_4382_4408_4424_resume import MARKS, _checkpoint, _params, _restarts, _retries, _rows

MODES = tuple(itertools.product(("auto", "llm", "lexical"), (False, True)))
EVERY_PATH, NO_PATH = (True,) * 4, (False,) * 4


def _labelled(speech, name):
    return dict(type="SPOKEN", text=speech, source_label=name)


def _get_verdicts(chunks, batches, params):
    """-> does (the live gate, the resume without run controls, Retry, Retry without row counts) take these rows?"""
    policy = tp.get_segment_auto_quote_policy(params)
    analyses = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy, style="")
    live = all(tp.validate_segment_for_params(chunk, rows, params, analysis)["passed"]
               for chunk, rows, analysis in zip(chunks, batches, analyses, strict=True))
    exact = pq.is_completed_prefix_matching(
        sum(batches, []), chunks, len(chunks), auto_quote_roles=policy, model_system=is_model_system_allowed(params))
    labels = [label or "clean" for label in tp.get_step1_quote_resolutions(chunks, vars(params), len(chunks))]
    return live, exact, *(_retries(chunks, _checkpoint(batches, labels, counted), params) for counted in (True, False))


class ResumeVerdictTests(unittest.TestCase):
    def assert_verdicts(self, verdicts, chunks, batches, modes=MODES):
        for mode, system in modes:
            with self.subTest(mode=mode, system=system, rows=[(row["type"], row["text"]) for row in sum(batches, [])]):
                self.assertEqual(verdicts, _get_verdicts(chunks, batches, _params(mode, model_system=system)))


class PrintedLabelTests(ResumeVerdictTests):
    """#3324 and #3356: `source_label` holds the printed speaker that the text of the row leaves out."""

    def assert_only_the_printed_label(self, chunks, get_batches, name):
        self.assert_verdicts(EVERY_PATH, chunks, get_batches(_labelled, name))
        for wrong in ("Rin", name.lower() + "x"):
            self.assert_verdicts(NO_PATH, chunks, get_batches(_labelled, wrong))
        self.assert_verdicts(NO_PATH, chunks, get_batches(lambda speech, _: dict(type="SPOKEN", text=speech), name))

    def test_a_labelled_speech_without_a_pause_resumes(self):
        for chunk, name, lead, tail in (("Intro.\n\nMara「Wait!」\n\nShe left.", "Mara", "Intro.", "She left."),
                                        ("It rained.\n\nTOM: “Wait!”\n\nHe ran.", "TOM", "It rained.", "He ran.")):
            self.assert_only_the_printed_label(
                [chunk], lambda make, name, lead=lead, tail=tail: [[*_rows(("N", lead)), make("Wait!", name), *_rows(("N", tail))]],
                name)

    def test_a_moved_label_is_refused(self):
        rows = _rows(("N", "Intro."), ("S", "Wait!"), ("N", "She left."))
        for index in (0, 2):
            moved = [dict(row, source_label="Mara") if i == index else row for i, row in enumerate(rows)]
            self.assert_verdicts(NO_PATH, ["Intro.\n\nMara「Wait!」\n\nShe left."], [moved])

    def test_a_label_that_is_not_text_is_refused(self):
        chunk, params = "Intro.\n\nMara「Wait!」\n\nShe left.", _params("auto")
        rows = [*_rows(("N", "Intro.")), _labelled("Wait!", 5), *_rows(("N", "She left."))]
        for counted in (True, False):
            self.assertFalse(_retries([chunk], _checkpoint([rows], [MARKS], counted), params))

    def test_a_labelled_speech_resumes_whatever_decided_its_chunk(self):
        for mode, label, counted in itertools.product(("auto", "llm", "lexical"), ("clean", MARKS), (True, False)):
            for name, resumes in (("Mara", True), ("Rin", False)):
                with self.subTest(mode=mode, label=label, counted=counted, name=name):
                    saved = _checkpoint([[_labelled("Wait!", name)]], [label], counted)
                    self.assertEqual(resumes, _retries(["Mara「Wait!」"], saved, _params(mode)))

    def test_a_speech_beside_another_one_needs_its_label_whatever_decided_its_chunk(self):
        for mode, label, counted in itertools.product(("auto", "llm", "lexical"), ("clean", MARKS), (True, False)):
            for speech, resumes in ((_labelled("Wait!", "Mara"), True), (dict(type="SPOKEN", text="Wait!"), False)):
                with self.subTest(mode=mode, label=label, counted=counted, speech=speech):
                    saved = _checkpoint([[speech, *_rows(("S", "Go!"))]], [label], counted)
                    self.assertEqual(resumes, _retries(["Mara「Wait!」 「Go!」"], saved, _params(mode)))

    def test_a_labelled_speech_between_the_halves_of_cut_pauses_resumes(self):
        chunks = ['"...', '?!"\n\nUna: “找找找…”“…！？”\n\n"...', '?!"']
        self.assert_only_the_printed_label(chunks, lambda make, name: [
            _rows(("S", "...")), [*_rows(("S", "?!")), make("找找找…", name), *_rows(("S", "…！？"), ("S", "..."))],
            _rows(("S", "?!"))], "Una")

    def test_a_label_in_a_later_chunk_does_not_excuse_an_earlier_one(self):
        chunks = ["Mara「Wait!」 She ran.", "Rin「Stay!」 He left."]
        right = [[_labelled("Wait!", "Mara"), *_rows(("N", "She ran."))], [_labelled("Stay!", "Rin"), *_rows(("N", "He left."))]]
        self.assert_verdicts(EVERY_PATH, chunks, right)
        for index in (0, 1):
            lost = [[{key: row[key] for key in ("type", "text")} for row in rows] if i == index else rows
                    for i, rows in enumerate(right)]
            self.assert_verdicts(NO_PATH, chunks, lost)

    def test_a_printed_label_does_not_excuse_the_roles_of_another_chunk(self):
        speech = ("Mara「Wait!」", [_labelled("Wait!", "Mara")])
        for mode, system, chunk, right, wrong in (
                ("llm", False, "—I stay.", _rows(("S", "I stay.")), _rows(("N", "—I stay."))),
                ("auto", True, "“—” He ran.", _rows(("S", "—"), ("N", "He ran.")), _rows(("N", "“—” He ran.")))):
            params = _params(mode, model_system=system)
            for (rows, resumes), first, counted in itertools.product(
                    ((right, True), (wrong, False)), (True, False), (True, False)):
                chunks, batches = zip(*((speech, (chunk, rows)) if first else ((chunk, rows), speech)), strict=True)
                with self.subTest(mode=mode, chunks=chunks, rows=rows, counted=counted):
                    saved = _checkpoint(list(batches), ["clean"] * 2, counted)
                    self.assertEqual(resumes, _retries(list(chunks), saved, params))

    def test_a_label_beside_a_cut_pause_does_not_excuse_another_chunk(self):
        # Without the label this older save resumes, as before: a cut pause is no reason to read the other chunks again.
        speech, params = ("Mara「Wait!」", [_labelled("Wait!", "Mara")]), _params("auto")
        halves = [("Mara left. '…", _rows(("N", "Mara left."), ("S", "…"))), ("?' She ran.", _rows(("S", "?"), ("N", "She ran.")))]
        for rows, resumes in ((_rows(("N", "“—” He ran.")), False), (_rows(("S", "—"), ("N", "He ran.")), True)):
            other = ("“—” He ran.", rows)
            for (parts, verdict), counted in itertools.product((
                    ([other, *halves], True), ([*halves, other], True),
                    ([speech, other, *halves], resumes), ([*halves, other, speech], resumes)), (True, False)):
                chunks, batches = zip(*parts, strict=True)
                with self.subTest(chunks=chunks, rows=rows, counted=counted):
                    saved = _checkpoint(list(batches), ["clean"] * len(parts), counted)
                    self.assertEqual(verdict, _retries(list(chunks), saved, params))

    def test_a_row_of_two_chunks_does_not_resume_beside_a_printed_label(self):
        # Without row counts nobody can tell the chunk of the joined row, so the live gate cannot read it.
        firsts = (("Mara「Wait!」", [_labelled("Wait!", "Mara")], False), ("Mara ran.", _rows(("N", "Mara ran.")), True))
        for mode, (first, rows, resumes) in itertools.product(("auto", "llm", "lexical"), firsts):
            with self.subTest(mode=mode, first=first):
                saved = dict(_checkpoint([[*rows, *_rows(("N", "It rained. She left."))]], None, False), chunks_done=3)
                self.assertEqual(resumes, _retries([first, "It rained.", "She left."], saved, _params(mode)))


class TouchingQuotationTests(ResumeVerdictTests):
    """#3353: a reply can put a space where one quotation ends and the next begins."""

    chunk = "Tamar stepped forward. 「Gale…」「…—」「—…」 she called."

    def get_batches(self, speech, kind="S"):
        return [_rows(("N", "Tamar stepped forward."), (kind, speech), ("N", "she called."))]

    def test_each_spacing_of_the_joined_run_resumes(self):
        for speech in ("Gale……——…", "Gale… …——…", "Gale……— —…", "Gale… …— —…"):
            self.assert_verdicts(EVERY_PATH, [self.chunk], self.get_batches(speech))

    def test_other_marks_need_the_live_gate(self):
        # The gate lets a model change marks in some modes, but rows with other marks are never the exact words.
        for speech, (mode, system) in itertools.product(("Gale… —……—", "Gale… …—", "Gale… …——", "Gale… …——… …"), MODES):
            with self.subTest(speech=speech, mode=mode, system=system):
                live, exact, *retries = _get_verdicts(
                    [self.chunk], self.get_batches(speech), _params(mode, model_system=system))
                self.assertFalse(exact)
                self.assertTrue(live or not any(retries))

    def test_other_words_or_roles_are_refused(self):
        self.assert_verdicts(NO_PATH, [self.chunk], self.get_batches("Gail… …——…"))
        self.assert_verdicts(NO_PATH, [self.chunk], self.get_batches("Gale… …——…", "N"))


class WholeSpeechTests(ResumeVerdictTests):
    """#3339 and #4595: exact words do not excuse a speech that is narrated or that shares its row."""

    # The last batch index and row index name the speech.
    CASES = (
        (["The wheel turned. 「…", "?」 “Wait wait!” “—", "...” The axle held."],
         [_rows(("N", "The wheel turned."), ("S", "…")), _rows(("S", "?"), ("S", "Wait wait!"), ("S", "—")),
          _rows(("S", "..."), ("N", "The axle held."))], 1, 1),
        (["“Run now!”"], [_rows(("S", "Run now!"))], 0, 0),
        (["“…” she whispered. “Run now!”"], [_rows(("S", "…"), ("N", "she whispered."), ("S", "Run now!"))], 0, 2),
        (["Tom looked over. “…?” “Run now!” he said."],
         [_rows(("N", "Tom looked over."), ("S", "…?"), ("S", "Run now!"), ("N", "he said."))], 0, 2),
        (["He waited. “…", "?” “Run now!” She left."],
         [_rows(("N", "He waited."), ("S", "…")), _rows(("S", "?"), ("S", "Run now!"), ("N", "She left."))], 1, 1),
    )

    def test_a_narrated_speech_does_not_resume(self):
        for chunks, batches, batch, index in self.CASES:
            self.assert_verdicts(EVERY_PATH, chunks, batches)
            narrated = [[dict(row, type="NARRATOR") if (i, j) == (batch, index) else row for j, row in enumerate(rows)]
                        for i, rows in enumerate(batches)]
            self.assert_verdicts(NO_PATH, chunks, narrated)

    def test_two_speeches_in_one_row_do_not_resume(self):
        for chunk, first, second in (("“Run now!” “Go home!”", "Run now!", "Go home!"),
                                     ("「行け！」「帰れ！」", "行け！", "帰れ！")):
            self.assert_verdicts(EVERY_PATH, [chunk], [_rows(("S", first), ("S", second))])
            for kind, gap in itertools.product("SN", (" ", "")):
                self.assert_verdicts(NO_PATH, [chunk], [_rows((kind, first + gap + second))])

    def test_a_quoted_title_can_stay_narration(self):
        for kind in "NS":
            chunk, rows = "She read “Dune” twice.", _rows(("N", "She read"), (kind, "Dune"), ("N", "twice."))
            for system in (False, True):
                live, *resumes = _get_verdicts([chunk], [rows], _params("auto", model_system=system))
                self.assertEqual([live] * 3, resumes, (kind, system))

    def test_an_utterance_needs_no_final_punctuation(self):
        for prefix, suffix in (("", ""), ("“…” ", ""), ("“…” ", ", she said."), ("", ", she said.")):
            chunk = f"{prefix}“Run now”{suffix}"
            lead = [("S", "…")] if prefix else []
            tail = [("N", suffix)] if suffix else []
            for role, verdicts in (("S", EVERY_PATH), ("N", NO_PATH)):
                self.assert_verdicts(verdicts, [chunk], [_rows(*lead, (role, "Run now"), *tail)])

    def test_a_narrated_utterance_resumes_only_with_both_its_marks(self):
        # An older build narrated a quotation that ends in a letter and kept its marks. A full stop is no narration.
        self.assert_verdicts((False, True, True, True), ["“Run now”"], [_rows(("N", "“Run now”"))])
        self.assert_verdicts(NO_PATH, ["“Run now”"], [_rows(("N", "“Run now"))])
        for kind, verdicts in (("S", EVERY_PATH), ("N", NO_PATH)):
            self.assert_verdicts(verdicts, ["“Run now”."], [_rows((kind, "Run now"), ("N", "."))])

    def test_a_reporting_clause_still_marks_an_unpunctuated_speech(self):
        for lead, tail in (("", ", she said softly."), ("", ", she whispered to the child."),
                           ("", ", she finally said."), ("She said, ", ""), ("She said softly: ", "")):
            before = [("N", lead.strip())] if lead else []
            after = [("N", tail)] if tail else []
            for role, verdicts in (("N", NO_PATH), ("S", EVERY_PATH)):
                self.assert_verdicts(verdicts, [f"“…” {lead}“Run now”{tail}"],
                                     [_rows(("S", "…"), *before, (role, "Run now"), *after)],
                                     modes=(("auto", True),))
        self.assert_verdicts(EVERY_PATH, ["“…” She read “Silver Trails” twice."],
                             [_rows(("S", "…"), ("N", "She read Silver Trails twice."))],
                             modes=(("auto", True),))

    def test_only_a_clause_that_reports_a_quotation_makes_it_a_speech(self):
        pause, modes = ("S", "…"), (("auto", True),)
        for chunk, before, after in (
                ("“…” He ran. She said, “Run now”", [pause, ("N", "He ran. She said,")], []),
                ("“…” A voice said, “Run now”", [pause, ("N", "A voice said,")], []),
                ("I said, “Run now” “…”", [("N", "I said,")], [pause]),
                ("“…” “Run now” , she said softly.", [pause], [("N", ", she said softly.")]),
                ("“…” “Run now” asked Tom.", [pause], [("N", "asked Tom.")])):
            for role, verdicts in (("N", NO_PATH), ("S", EVERY_PATH)):
                self.assert_verdicts(verdicts, [chunk], [_rows(*before, (role, "Run now"), *after)], modes)
        # A narrator can read these titles and words. Resume keeps them, as before, though the live gate is stricter.
        word = "The word home she said softly."
        for chunk, *rows in (
                ("“…” She said “Dune” twice.", ("N", "She said Dune twice.")),
                ("“…” The book was called: “Silver Trails”", ("N", "The book was called: Silver Trails")),
                ("“…” The word “home” she said softly.", ("N", word)),
                ("“…” She said, “Run now” The word “home” she said softly.",
                 ("N", "She said,"), ("S", "Run now"), ("N", word)),
                ("“…” “Run now”, she said softly. The word “home” she said softly.",
                 ("S", "Run now"), ("N", f", she said softly. {word}"))):
            self.assert_verdicts((False, True, True, True), [chunk], [_rows(pause, *rows)], modes)

    def test_a_title_in_one_spoken_row_with_narration_does_not_resume(self):
        for rows in ((("N", "She read"), ("S", "Dune twice.")), (("S", "She read Dune"), ("N", "twice."))):
            self.assert_verdicts(NO_PATH, ["She read “Dune” twice."], [_rows(*rows)])

    def test_the_tag_of_the_next_quotation_leaves_a_title_to_the_narrator(self):
        chunk, rows = "She read “Dune”, “Tom” cried.", _rows(("N", "She read Dune,"), ("S", "Tom"), ("N", "cried."))
        _, *resumes = _get_verdicts([chunk], [rows], _params("lexical", model_system=True))
        self.assertEqual([True] * 3, resumes)

    def test_a_system_half_needs_the_mark_of_a_cut_pause(self):
        chunks, end = ["He waited. “…", "?” She left."], _rows(("S", "?"), ("N", "She left."))
        self.assert_verdicts(EVERY_PATH, chunks, [_rows(("N", "He waited."), ("S", "…")), end])
        self.assert_verdicts(NO_PATH, chunks, [_rows(("N", "He waited."), ("Y", "…")), end])
        self.assert_verdicts(NO_PATH, chunks, [_rows(("N", "He waited."), ("S", "…")), _rows(("Y", "?"), ("N", "She left."))])

    PIECES = {"It rained.": (("N", "It rained."),), "“Run now!”": (("S", "Run now!"),), "「行け！」": (("S", "行け！"),),
              "“Stay,” he said.": (("S", "Stay,"), ("N", "he said.")), "“…”": (("S", "…"),),
              "“—” she whispered.": (("S", "—"), ("N", "she whispered."))}

    @given(pieces=st.lists(st.sampled_from(sorted(PIECES)), min_size=1, max_size=4), index=st.integers(0, 7),
           join=st.booleans(), mode=st.sampled_from(("auto", "llm", "lexical")), system=st.booleans())
    @example(pieces=["“Run now!”"], index=0, join=False, mode="llm", system=True)
    @example(pieces=["“Run now!”", "“Stay,” he said."], index=0, join=True, mode="auto", system=True)
    @example(pieces=["“—” she whispered.", "“Run now!”"], index=2, join=False, mode="auto", system=False)
    def test_resume_takes_no_edited_row_that_the_live_gate_refuses(self, pieces, index, join, mode, system):
        chunk, rows = " ".join(pieces), _rows(*(row for piece in pieces for row in self.PIECES[piece]))
        params, index = _params(mode, model_system=system), index % len(rows)
        self.assertEqual(EVERY_PATH, _get_verdicts([chunk], [rows], params))
        if join:
            joined = [dict(rows[index], text=" ".join(row["text"] for row in rows[index:index + 2]))]
            edited = [*rows[:index], *joined, *rows[index + 2:]]
        else:
            edited = [dict(row, type="NARRATOR") if i == index else row for i, row in enumerate(rows)]
        live, _, *retries = _get_verdicts([chunk], [edited], params)
        if not live:
            self.assertEqual([False] * 2, retries, edited)


class OlderSaveTests(ResumeVerdictTests):
    """A role that an earlier build could save is no reason to refuse its rows."""

    def test_a_chunk_with_words_in_single_quotes_keeps_the_roles_of_the_model(self):
        # Builds up to December 25, 2026 let the model choose every role in such a chunk.
        chunk = "‘Go home,’ said Tom. “Run now!” she shouted."
        rows = _rows(("N", "‘Go home,’ said Tom."), ("S", "Run now!"), ("N", "she shouted."))
        for counted, system in itertools.product((True, False), repeat=2):
            with self.subTest(counted=counted, system=system):
                self.assertTrue(_retries([chunk], _checkpoint([rows], ["clean"], counted), _params("lexical", model_system=system)))

    def test_only_a_save_with_row_counts_is_from_a_build_that_read_each_mark(self):
        for chunk, row in (("«Run now!»", ("N", "Run now!")), ("»Go home!«»Hold on!«", ("S", "»Go home!«»Hold on!«"))):
            for mode, label, counted in itertools.product(("auto", "llm", "lexical"), ("clean", MARKS), (True, False)):
                with self.subTest(chunk=chunk, mode=mode, label=label, counted=counted):
                    saved = _checkpoint([_rows(row)], [label], counted)
                    self.assertEqual(not counted, _retries([chunk], saved, _params(mode)))

    def test_one_closer_behind_two_openers_leaves_the_first_words_open(self):
        # The compact replies of the December 11, 2026 build gave these words either role.
        params = _params("llm", pass1_format="compact", unquoted_must_be_narrator=False)
        for tail, lead, end in (("He said, “Stay,” and left.", "He said,", "and left."), ("“Stay,” he said.", "", "he said.")):
            for kind, counted in itertools.product("SN", (True, False)):
                with self.subTest(tail=tail, kind=kind, counted=counted):
                    first = (("N", f"Unclosed speech here {lead}"),) if kind == "N" and lead else (
                        (kind, "Unclosed speech here"), *((("N", lead),) if lead else ()))
                    rows = _rows(*first, ("S", "Stay,"), ("N", end))
                    self.assertTrue(_retries(
                        [f"“Unclosed speech here\n\n{tail}"], _checkpoint([rows], ["compact"], counted), params))

    def test_a_chunk_behind_a_carried_turn_keeps_its_older_roles(self):
        # Before #3787 the open mark of the first chunk swapped the roles of the second one.
        chunks = ['"Two?\n"One."', 'she said. "Come back." and then”']
        batches = [_rows(("S", "Two?\nOne.")), _rows(("S", "she said."), ("N", "Come back."), ("S", "and then"))]
        for label, counted in itertools.product(("clean", MARKS), (True, False)):
            with self.subTest(label=label, counted=counted):
                self.assertTrue(_retries(chunks, _checkpoint(batches, [label] * 2, counted), _params("auto")))

    def test_a_row_without_words_belongs_to_the_chunk_of_its_marks(self):
        # The letters of the rows alone would put the `?` into the first chunk.
        second = _rows(("S", "?"), ("N", "I heard the bell and copied the warning Turn back!"), ("N", "twice."))
        for lead, label, pair in (("", [], "“”"), ("", [], "‘’"), ("TOM: “Go!” ", [_labelled("Go!", "TOM")], "“”")):
            chunks = [f"{lead}The wheel turned. {pair[0]}…", f"?{pair[1]} I heard the bell and copied the warning “Turn back!” twice."]
            self.assert_verdicts(EVERY_PATH, chunks, [[*label, *_rows(("N", "The wheel turned."), ("S", "…"))], second],
                                 modes=(("auto", False), ("auto", True)))

    def test_a_mark_in_another_spelling_does_not_hide_a_narrated_speech(self):
        chunks = ["The cat... was full.", "“Run now!” she said."]
        for kind, verdicts in (("S", EVERY_PATH), ("N", NO_PATH)):
            self.assert_verdicts(verdicts, chunks, [_rows(("N", "The cat… was full.")), _rows((kind, "Run now!"), ("N", "she said."))],
                                 modes=(("auto", True), ("llm", True), ("lexical", True)))

    def test_a_run_without_one_of_the_role_rules_resumes_what_it_allows(self):
        for rule, chunk, rows, modes in (
                ("quoted_must_be_spoken", "“Run now!”", _rows(("N", "Run now!")), ("auto", "llm", "lexical")),
                ("quoted_must_be_spoken", "“Run now!” she shouted.", _rows(("N", "Run now!"), ("N", "she shouted.")),
                 ("auto", "llm")),
                ("unquoted_must_be_narrator", "“Go home!” “Hold on!”", _rows(("S", "Go home! Hold on!")),
                 ("auto", "llm", "lexical"))):
            for mode, label, counted, allowed in itertools.product(modes, ("clean", MARKS), (True, False), (True, False)):
                with self.subTest(chunk=chunk, mode=mode, label=label, counted=counted, allowed=allowed):
                    self.assertEqual(allowed, _retries(
                        [chunk], _checkpoint([rows], [label], counted), _params(mode, **{rule: not allowed})))

    def test_a_label_in_the_text_and_in_its_field_counts_once(self):
        chunk, rest = "Nia: “Turn it now!”\n\nShe ran.", _rows(("N", "She ran."))
        params = _params("auto")
        for text, kind, resumes in (("Nia: Turn it now!", "SPOKEN", True), ("Nia: Turn it now!", "NARRATOR", False)):
            for counted in (True, False):
                with self.subTest(text=text, kind=kind, counted=counted):
                    rows = [dict(type=kind, text=text, source_label="Nia"), *rest]
                    self.assertEqual(resumes, _retries([chunk], _checkpoint([rows], [MARKS], counted), params))

    def test_a_joined_row_that_repeats_another_speech_resumes(self):
        # The live gate before #3938 took a row whose words one speech holds, wherever that speech stood.
        for last, resumes in (("Tom and Ann, sir,", True), ("The gate, sir,", False)):
            chunk = f"“Tom and Ann.”\n\n“Sir!” he shouted.\n\n“{last}” she said."
            rows = _rows(("S", "Tom and Ann. Sir!"), ("N", "he shouted."), ("S", last), ("N", "she said."))
            for (mode, system), label, counted in itertools.product(MODES, ("clean", MARKS), (True, False)):
                if (mode, system) == ("llm", True):
                    continue  # Its strict check has never taken such a row.
                with self.subTest(last=last, mode=mode, system=system, label=label, counted=counted):
                    saved = _checkpoint([rows], [label], counted)
                    self.assertEqual(resumes, _retries([chunk], saved, _params(mode, model_system=system)))


class CompactFollowUpTests(unittest.TestCase):
    """#4595: the leftovers of the compact checks from #4424 and #4562."""

    LABELLED = ("TOM: “Go,” he said.", [_labelled("Go,", "TOM"), *_rows(("N", "he said."))])
    DASHED = ("Il sourit. — Va, dit-il.", _rows(("S", "Il sourit."), ("N", "— Va, dit-il.")), _rows(("S", "Il sourit. — Va, dit-il.")))

    def get_params(self, mode="llm"):
        return _params(mode, pass1_format="compact")

    def test_a_printed_label_does_not_hide_the_rows_of_a_later_chunk(self):
        (first, first_rows), (chunk, _, edited) = self.LABELLED, self.DASHED
        right = _rows(("N", "Il sourit."), ("S", "— Va, dit-il."))
        for mode, counted in itertools.product(("llm", "auto", "lexical"), (True, False)):
            params = self.get_params(mode)
            labels = [label or "compact" for label in tp.get_step1_quote_resolutions([first, chunk], vars(params), 2)]
            with self.subTest(mode=mode, counted=counted):
                self.assertFalse(_retries([first, chunk], _checkpoint([first_rows, edited], labels, counted), params))
                self.assertEqual(_retries([chunk], _checkpoint([right], labels[1:]), params),
                                 _retries([first, chunk], _checkpoint([first_rows, right], labels, counted), params))

    def test_the_marks_of_a_quotation_split_a_line_that_starts_with_a_dash(self):
        for chunk, edits in (
                ("— “Go,” — she said.", (("S", "Go, — she said."), ("N", "Go, — she said."))),
                ("— «Иди», — сказал он.", (("S", "«Иди», — сказал он."),))):
            for mode, edited in itertools.product(("llm", "auto", "lexical"), edits):
                params = self.get_params(mode)
                with self.subTest(mode=mode, edited=edited):
                    self.assertFalse(_restarts([chunk], _checkpoint([_rows(edited)], ["compact"]), params))

    def test_every_chunk_of_a_save_without_counts_gets_its_own_rows(self):
        chunks = ["It rained.", "“Go,” he said.", "Il sourit. — Va, dit-il.", "She left."]
        batches = [_rows(("N", "It rained.")), _rows(("S", "Go,"), ("N", "he said.")),
                   _rows(("N", "Il sourit."), ("S", "— Va, dit-il.")), _rows(("N", "She left."))]
        self.assertEqual([1, 2, 2, 1], cp._get_compact_chunk_counts(sum(batches, []), chunks))
        params, labels = self.get_params(), ["compact"] * 4
        self.assertTrue(_retries(chunks, _checkpoint(batches, labels, False), params))
        edited = [*batches[:2], _rows(("S", "Il sourit. — Va, dit-il.")), batches[3]]
        self.assertFalse(_retries(chunks, _checkpoint(edited, labels, False), params))

    def test_rows_that_lost_a_word_do_not_hide_an_edited_compact_chunk(self):
        long = " ".join(f"The rain fell on the old road for the {day} day." for day in ("first", "second", "third", "fourth"))
        chunks, first = [long, "Il sourit. — Va, dit-il."], _rows(("N", long.replace(" old", "", 1)))
        right, edited = _rows(("N", "Il sourit."), ("S", "— Va, dit-il.")), _rows(("S", "Il sourit. — Va, dit-il."))
        self.assertIsNone(cp._get_compact_chunk_counts([*first, *right], chunks))
        params = self.get_params()
        for rows, resumes in ((right, True), (edited, False)):
            with self.subTest(resumes=resumes):
                self.assertEqual(resumes, _retries(chunks, _checkpoint([first, rows], ["clean", "compact"], False), params))

    def test_a_dash_line_that_lost_one_mark_of_its_quote_does_not_resume(self):
        params = _params("lexical", model_system=True)
        # Without the space, a letter stands right before the last mark in front of the quote.
        for dash in ("—He left. 'Go!'—said Paul.", "—He left.'Go!'—said Paul."):
            chunk = f"{dash}\n‘Hello!’ Bob said.\n“Stop!” she cried."
            for line, resumes in ((dash, True), (dash.replace("'—", "—"), False), (dash.replace("'G", "G"), False)):
                for counted in (True, False):
                    with self.subTest(line=line, counted=counted):
                        rows = _rows(("N", line), ("S", "Hello!"), ("N", "Bob said."), ("S", "Stop!"), ("N", "she cried."))
                        self.assertEqual(resumes, _retries([chunk], _checkpoint([rows], ["clean"], counted), params))

    def test_a_dash_line_whose_quote_the_reply_decides_resumes(self):
        # `lexical_dash_singles` holds None for such a line, and Retry failed on it with a TypeError.
        chunk = "—He left. ‘Go’—said Paul.\n“Stop!” she cried."
        rows = _rows(("N", "—He left. ‘Go’—said Paul."), ("S", "Stop!"), ("N", "she cried."))
        analysis = next(iter(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="")))
        self.assertEqual({0: None}, analysis["lexical_dash_singles"])
        for system, label, counted in itertools.product((False, True), ("clean", None), (True, False)):
            params, labels = _params("lexical", model_system=system), label and [label]
            with self.subTest(system=system, label=label, counted=counted):
                self.assertTrue(tp.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
                self.assertTrue(_retries([chunk], _checkpoint([rows], labels, counted), params))
                self.assertFalse(_retries([chunk], _checkpoint([[*rows[:1], *rows[2:]]], labels, counted), params))
