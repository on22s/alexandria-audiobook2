"""Step 1 recovery must keep spoken words and reporting tags in their own roles."""
import sys
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from roxy_quote_vocabulary import STEP1_QUOTE_MARK_RESOLUTIONS
from tests import hypothesis_profile
from tests.test_issue_2928_comma_quotes import TAG, TAIL, split_rows


class CheckpointPrefixTests(unittest.TestCase):
    @example(marks="‘’", mixed=False, counted=True)
    @example(marks="''", mixed=True, counted=False)
    @given(marks=st.sampled_from(("‘’", "''")), mixed=st.booleans(), counted=st.booleans())
    def test_compact_resume_keeps_the_worker_split_with_system_lines(self, marks, mixed, counted):
        from compact_pass1 import get_compact_entries, split_units

        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=True)
        word = f"{marks[0]}stop{marks[1]}"
        speech = f"{marks[0]}Stop now!{marks[1]}"
        chunk = f"{speech} Inez said. “Ready?” Ada asked." if mixed else f"He saw the word {word} on the wall."
        units = split_units(chunk)
        labels = [dict(n=i, type="SPOKEN" if "Ready?" in unit else "NARRATOR")
                  for i, unit in enumerate(units, 1)]
        saved = get_compact_entries(labels, units, pq.analyze_outer_quote_regions, params=params)["entries"]
        self.assertTrue(worker.validate_segment_for_params(chunk, saved, params)["passed"])
        if mixed:
            # The compact worker retains the single marks in this narrator row.
            self.assertEqual(f"{speech} Inez said.", saved[0]["text"])
            edited = [dict(type="NARRATOR", text="Stop now! Inez said."), *saved[1:]]
        else:
            self.assertEqual([dict(type="NARRATOR", text=chunk)], saved)
            edited = [dict(type="NARRATOR", text="He saw the word"), dict(type="SPOKEN", text=word),
                      dict(type="NARRATOR", text="on the wall.")]
        for rows, expected in ((saved, True), (edited, False)):
            self.assertEqual(expected, pq.is_completed_prefix_matching(
                rows, [chunk], 1, model_system=True, segment_controls=params, quote_resolutions=[None],
                resolutions=["compact"], segment_chunk_counts=[len(rows)] if counted else None))

    @example(marks="‘’", mixed=True, counted=True)
    @example(marks="''", mixed=False, counted=False)
    @given(marks=st.sampled_from(("‘’", "''")), mixed=st.booleans(), counted=st.booleans())
    def test_an_older_lexical_reply_can_keep_the_reading_that_strict_llm_rejects(self, marks, mixed, counted):
        from tests.test_issue_3250_3098_step1_recovery import PARA_A, _drop_comma

        joined = f"{marks[0]}Stop now!{marks[1]} Inez said."
        first = [dict(type="NARRATOR", text=joined)]
        if mixed:
            first.extend([dict(type="SPOKEN", text="Ready?"), dict(type="NARRATOR", text="Ada asked.")])
        # The missing comma in the next chunk forces the per-chunk check.
        chunks = [joined + (" “Ready?” Ada asked." if mixed else ""), PARA_A]
        saved = first + _drop_comma(PARA_A)
        for mode in ("lexical", "llm"):
            params = LLMGenParams(segmentation=mode, model_system=True)
            expected = worker.get_step1_quote_resolutions(chunks, params)
            self.assertEqual([None, None], expected)
            self.assertEqual(mode == "lexical", pq.is_completed_prefix_matching(
                saved, chunks, 2, segment_controls=params, model_system=True, quote_resolutions=expected,
                resolutions=["clean", "clean"], segment_chunk_counts=[len(first), 1] if counted else None), mode)

    @example(marks="‘’", body="Stop now!", retain=True, counted=True, system=False)
    @example(marks="''", body="Stop now!", retain=False, counted=False, system=True)
    @given(marks=st.sampled_from(("‘’", "''")), body=st.sampled_from(("Stop now!", "Keep going,", "Wait here.")),
           retain=st.booleans(), counted=st.booleans(), system=st.booleans())
    def test_a_tagged_single_quote_does_not_settle_the_next_reply(self, marks, body, retain, counted, system):
        params = LLMGenParams(segmentation="llm", model_system=system)
        speech = f"{marks[0]}{body}{marks[1]}"
        reply = f"{marks[0]}All right.{marks[1]}"
        chunk = f"{speech} Inez said. {reply}"
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False))
        first = speech if retain else body
        for role in ("SPOKEN", "NARRATOR"):
            tail = [dict(type="NARRATOR", text="Inez said."), dict(type=role, text=reply)]
            for kind in ("SPOKEN", "NARRATOR"):
                rows = [dict(type=kind, text=first), *tail]
                live = worker.validate_segment_for_params(chunk, rows, params, analysis)
                self.assertEqual(kind == "SPOKEN", live["passed"], live["findings"])
                self.assertEqual(live["passed"], pq.is_completed_prefix_matching(
                    rows, [chunk], 1, segment_controls=params, model_system=system,
                    quote_resolutions=worker.get_step1_quote_resolutions([chunk], params),
                    resolutions=["clean"], segment_chunk_counts=[len(rows)] if counted else None))

    @example(text="“Go!” Tom said.", mode="auto", retain=True, counted=True, role="SPOKEN")
    @example(text="« Va ! » dit Paul.", mode="auto", retain=False, counted=False, role="SPOKEN")
    @example(text="— “Go!” said Jo. “Never!” was the reply.", mode="lexical", retain=True,
             counted=False, role="NARRATOR")
    @given(text=st.sampled_from(("“Go!” Tom said.", "« Va ! » dit Paul.", "— “Go!” said Jo. “Never!” was the reply.",
                                "“Listen,” said Ray. “Hurry!” she added.")),
           mode=st.sampled_from(("auto", "lexical", "quotes")), retain=st.booleans(), counted=st.booleans(),
           role=st.sampled_from(("SPOKEN", "NARRATOR")))
    def test_joining_speech_to_a_tag_loses_a_required_role(self, text, mode, retain, counted, role):
        params = LLMGenParams(segmentation=mode)
        rows, label, _ = worker.get_step1_quote_decisions([text], params)[0]
        self.assertEqual("quote_presegmented", label)

        def matches(saved):
            return pq.is_completed_prefix_matching(
                saved, [text], 1, auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                segment_controls=params, quote_resolutions=[label], resolutions=[label],
                segment_chunk_counts=[len(saved)] if counted else None)

        self.assertTrue(matches(rows))
        start = 1 if len(rows) > 2 else 0
        self.assertEqual({"SPOKEN", "NARRATOR"}, {r["type"] for r in rows[start:]})
        joined = " ".join(r["text"] for r in rows[start:])
        if retain:
            joined = text if not start else text[text.index(rows[start]["text"]):]
        else:
            joined = " ".join(pq.get_checkpoint_source_words(joined))
        self.assertFalse(matches([*rows[:start], dict(type=role, text=joined)]))

    @example(term=True, tail=False, counted=True, label="quote_presegmented")
    @example(term=False, tail=False, counted=False, label="quote_forced")
    @example(term=True, tail=True, counted=False, label="quote_presegmented")
    @example(term=False, tail=True, counted=True, label="quote_presegmented_repaired")
    @given(term=st.booleans(), tail=st.booleans(), counted=st.booleans(),
           label=st.sampled_from(sorted(STEP1_QUOTE_MARK_RESOLUTIONS)))
    def test_only_a_model_reply_can_narrate_a_comma_quote(self, term, tail, counted, label):
        word = "The word “stop” was red. " if term else ""
        motto = "Over the door ran the old motto, “We never close” in blue."
        chunks = [word + motto + "\n\n" + TAG]
        spoken = split_rows(motto, "SPOKEN") + TAIL
        spoken[0]["text"] = word + spoken[0]["text"]
        counts = [len(spoken)]
        if tail:
            # A dropped comma requires the per-chunk gate even when the first chunk matches exactly.
            plain = ("Ella went to the harbor, watching the boats rock in the wind. "
                     "She waited for the driver to finish loading the cart and walked on.")
            chunks.append(plain)
            spoken.append(dict(type="NARRATOR", text=plain.replace("harbor,", "harbor")))
            counts.append(1)
        params = LLMGenParams(segmentation="auto")
        expected = worker.get_step1_quote_resolutions(chunks, params)
        self.assertEqual([None] * len(chunks), expected)

        def matches(rows, first, row_counts=counts):
            return pq.is_completed_prefix_matching(
                rows, chunks, len(chunks), auto_quote_roles=True, segment_controls=params,
                quote_resolutions=expected, resolutions=[first, "clean"] if tail else [first],
                segment_chunk_counts=row_counts if counted else None)

        narrated = [spoken[0], dict(spoken[1], type="NARRATOR"), *spoken[2:]]
        self.assertTrue(matches(narrated, "clean"))
        self.assertFalse(matches(narrated, label))
        self.assertEqual(label == "quote_presegmented", matches(spoken, label))
        if term:
            # The old reading does not let the plain split turn the named word into speech.
            plain_rows = pq.split_outer_quote_regions(chunks[0])
            self.assertFalse(matches([*plain_rows, *spoken[5:]], label, [len(plain_rows), *counts[1:]]))
        self.assertFalse(matches([*spoken[:3], dict(spoken[3], type="NARRATOR"), *spoken[4:]], "clean"))

    def test_one_word_after_a_comma_can_already_be_a_model_hint(self):
        params = LLMGenParams(segmentation="auto")
        for paragraph, undecided in (("The board read, “Welcome” in blue.", True),
                                     ("门上写着旧的格言，「永不打烊」，用蓝色的字。", False)):
            chunks = [paragraph + "\n\n" + TAG]
            rows = split_rows(paragraph, "NARRATOR") + TAIL
            expected = worker.get_step1_quote_resolutions(chunks, params)
            self.assertEqual([None], expected)
            for label in ("clean", *sorted(STEP1_QUOTE_MARK_RESOLUTIONS)):
                with self.subTest(paragraph=paragraph, label=label):
                    self.assertEqual(label == "clean", pq.is_completed_prefix_matching(
                        rows, chunks, 1, auto_quote_roles=True, segment_controls=params,
                        quote_resolutions=expected, resolutions=[label]))
                    if undecided:
                        # Bare "read" already left this to the model in December.
                        self.assertEqual(label == "clean", pq.is_completed_prefix_matching(
                            split_rows(paragraph, "SPOKEN") + TAIL, chunks, 1, auto_quote_roles=True,
                            segment_controls=params, quote_resolutions=expected, resolutions=[label]))

    def test_a_comma_quote_before_a_japanese_particle_keeps_its_marks_split(self):
        # The marks settled these until the naming rule of #3148 left them to the model.
        params = LLMGenParams(segmentation="auto")
        for paragraph in ("名刺には「港町、三番地」という住所があった。", "彼は『青い海、白い船』と云ふ本を読んだ。",
                          "名刺には「港町、三番地」っていう住所があった。", "그는 “푸른 밤, 바다”라고 하는 책을 읽었다."):
            chunks = [paragraph + "\n\n" + TAG]
            rows = [dict(type=region["type"], text=region["text"]) for region in pq.split_outer_quote_regions(chunks[0])]
            self.assertEqual(["NARRATOR", "SPOKEN", "NARRATOR"], [row["type"] for row in rows[:3]])
            expected = worker.get_step1_quote_resolutions(chunks, params)
            self.assertEqual([None], expected)
            narrated = [rows[0], dict(rows[1], type="NARRATOR"), *rows[2:]]
            merged = [dict(type="NARRATOR", text=paragraph), *rows[3:]]
            for saved, label, accepted in ((rows, "quote_presegmented", True), (rows, "clean", True),
                                           (rows, "quote_forced", False), (narrated, "clean", True),
                                           (narrated, "quote_presegmented", False), (merged, "quote_presegmented", False)):
                for counts in ([len(saved)], None):
                    with self.subTest(paragraph=paragraph, label=label, rows=len(saved), counts=counts):
                        self.assertEqual(accepted, pq.is_completed_prefix_matching(
                            saved, chunks, 1, auto_quote_roles=True, segment_controls=params,
                            quote_resolutions=expected, resolutions=[label], segment_chunk_counts=counts))

    def test_a_quotative_particle_does_not_free_a_narrated_word(self):
        params = LLMGenParams(segmentation="auto")
        # With and without another quote whose role Auto only guesses.
        for guess in ("", " “Please stop,” in blue."):
            chunk = f"He saw the word “stop” on the wall.{guess} 名刺には「港町、三番地」という住所があった。"
            rows = pq.split_outer_quote_regions(chunk)
            self.assertEqual(dict(type="SPOKEN", text="stop"), rows[1])
            self.assertEqual(dict(type="SPOKEN", text="港町、三番地"), rows[-2])
            narrated = [rows[0], dict(rows[1], type="NARRATOR"), *rows[2:]]
            expected = worker.get_step1_quote_resolutions([chunk], params)
            self.assertEqual([None], expected)
            for counts in (None, [len(rows)]):
                for saved, label, accepted in ((narrated, "clean", True), (rows, "clean", False),
                                               (rows, "quote_presegmented", False)):
                    with self.subTest(guess=guess, counts=counts, label=label, role=saved[1]["type"]):
                        self.assertEqual(accepted, pq.is_completed_prefix_matching(
                            saved, [chunk], 1, auto_quote_roles=True, segment_controls=params,
                            quote_resolutions=expected, resolutions=[label], segment_chunk_counts=counts))

    def test_an_older_dash_reply_does_not_settle_a_separate_motto(self):
        params = LLMGenParams(segmentation="auto")
        dialogue = "— I read the old book, “The Red Sun.”\n— Me too — said Bob."
        turns = [dict(type="SPOKEN", text="I read the old book, “The Red Sun.”"),
                 dict(type="SPOKEN", text="Me too"), dict(type="NARRATOR", text="said Bob.")]
        motto = "Over the door ran the old motto, “We never close” in blue."
        for prefix in ("", motto):
            chunks = [prefix + "\n\n" + dialogue if prefix else dialogue]
            rows = split_rows(prefix, "NARRATOR") + turns if prefix else turns
            expected = worker.get_step1_quote_resolutions(chunks, params)
            self.assertEqual([None], expected)
            for label in ("clean", "quote_presegmented"):
                with self.subTest(prefix=prefix, label=label):
                    self.assertEqual(not prefix or label == "clean", pq.is_completed_prefix_matching(
                        rows, chunks, 1, auto_quote_roles=True, segment_controls=params,
                        quote_resolutions=expected, resolutions=[label]))

    def test_long_legacy_retry_refuses_a_role_swap_without_recursion(self):
        from fastapi import HTTPException
        from routers import script

        records = [dict(text=f"“Go {i},” said Tom.", continues_paragraph_to_next=False) for i in range(600)]
        controls = dict(segmentation="auto", auto_quote_roles=True, quoted_must_be_spoken=True,
                        unquoted_must_be_narrator=True)
        spec = dict(params=controls, relocate_source_cuts=worker.AUTO_QUOTE_CUT_PLAN,
                    chunk_digests=worker.get_segment_chunk_digests(records))
        decisions = worker.get_step1_quote_decisions([r["text"] for r in records], controls)
        rows = [r for group, _, _ in decisions for r in group]
        checkpoint = dict(stage="segment", chunks_done=len(records), segmented=rows,
                          resolutions=[label for _, label, _ in decisions])
        self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
        rows[-2:] = [dict(rows[-2], type="NARRATOR"), dict(rows[-1], type="SPOKEN")]
        with self.assertRaises(HTTPException) as caught:
            script._get_verified_checkpoint_cut(checkpoint, records, spec)
        self.assertEqual(409, caught.exception.status_code)

    def test_plain_split_cannot_certify_a_spoken_named_word(self):
        chunk = "He saw the word “stop” on the wall. “Please stop,” in blue."
        rows = pq.split_outer_quote_regions(chunk)
        self.assertIn(dict(type="SPOKEN", text="stop"), rows)
        params = LLMGenParams(segmentation="auto")
        expected = worker.get_step1_quote_resolutions([chunk], params)
        self.assertEqual([None], expected)
        for counts in (None, [len(rows)]):
            with self.subTest(counts=counts):
                self.assertFalse(pq.is_completed_prefix_matching(
                    rows, [chunk], 1, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=expected, resolutions=["quote_presegmented"], segment_chunk_counts=counts))

    def test_a_split_that_the_marks_settled_before_still_resumes(self):
        # Actual Auto splits from December 7 and 11. On December 21 the
        # model decided the title, but the dash turn still had this split.
        plain = "Rain fell on the harbor all night."
        turn = "Αργήσατε, είπεν ο 'γούμενος. Ελάτε."
        after = "Ο 'γούμενος έκλεισε την πόρτα, άναψ' ένα φανάρι κ' επήγε στο μαγαζί."
        modifier_after = after.replace("άναψ'", "άναψʼ")
        params = LLMGenParams(segmentation="auto")
        for text, rows in (
                ("She sat in the inn called “The Bell Arms,” making plans. “Go home!” he said.",
                 [dict(type="NARRATOR", text="She sat in the inn called"), dict(type="SPOKEN", text="The Bell Arms,"),
                  dict(type="NARRATOR", text="making plans."), dict(type="SPOKEN", text="Go home!"),
                  dict(type="NARRATOR", text="he said.")]),
                (f"— {turn}\n\n{after}", [dict(type="SPOKEN", text=turn), dict(type="NARRATOR", text=after)]),
                (f"— {turn}\n\n{modifier_after}",
                 [dict(type="SPOKEN", text=turn), dict(type="NARRATOR", text=modifier_after)])):
            other = {"SPOKEN": "NARRATOR", "NARRATOR": "SPOKEN"}
            changed = [[*rows[:i], dict(row, type=other[row["type"]]), *rows[i + 1:]] for i, row in enumerate(rows)]
            changed += [[*rows[:-2], dict(type=role, text=rows[-2]["text"] + " " + rows[-1]["text"])] for role in other]
            changed += [[dict(type=role, text=text)] for role in other]  # Retaining the marks cannot excuse a join.
            changed.append([*rows[:-1], dict(rows[-1], text=rows[-1]["text"].split(" ", 1)[1])])
            changed.append([dict(rows[0], source_label="INVENTED"), *rows[1:]])
            for saved, expected in [(rows, True), *((wrong, False) for wrong in changed)]:
                for chunks, entries, labels, counts in (
                        ([text], saved, [], [len(saved)]),
                        ([text, plain], [*saved, dict(type="NARRATOR", text=plain)], ["clean"], [len(saved), 1])):
                    for segment_chunk_counts in (counts, None):
                        with self.subTest(text=text[:12], saved=saved, counts=segment_chunk_counts):
                            now = worker.get_step1_quote_resolutions(chunks, params, len(chunks))
                            self.assertIsNone(now[0])
                            self.assertEqual(expected, pq.is_completed_prefix_matching(
                                entries, chunks, len(chunks), auto_quote_roles=True, segment_controls=params,
                                quote_resolutions=now, resolutions=["quote_presegmented", *labels],
                                segment_chunk_counts=segment_chunk_counts))
            # The current model can narrate the whole dash passage. Its
            # decision cannot stand in for a split certified by the marks.
            if text.startswith("—"):
                for label in ["clean", *sorted(STEP1_QUOTE_MARK_RESOLUTIONS)]:
                    self.assertEqual(label == "clean", pq.is_completed_prefix_matching(
                        [dict(type="NARRATOR", text=text)], [text], 1, auto_quote_roles=True,
                        segment_controls=params, quote_resolutions=[None], resolutions=[label]))


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(5, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)
