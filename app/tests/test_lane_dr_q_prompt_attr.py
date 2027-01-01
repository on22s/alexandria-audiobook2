"""Lane DR-Q-Prompt-Attr tests (#4260, #3463, #2622).

Synthetic fixtures only. Covers:
- #4260: non-breaking channel metadata (foreign_phrase, spell_chant, dream_void,
  diary) in dialogue_spans mapping and Review fragment splitting.
- #3463: compact Pass 1 prompt alignment with rule 7 (quoted thought and
  mimicked speech are SPOKEN; only unquoted thought is NARRATOR).
- #2622: unified passage-level attribution state across playback devices,
  pronouns, bystanders, withdrawn speakers, and superseded names.
"""
import asyncio
import json
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import cliff_review_source_order as review_order
import compact_pass1 as cp
import dialogue_spans as ds
from generate_script import LLMGenParams
import pass_quality as pq
import roxy_quote_source_evidence as rq
import roxy_speaker_phrases as rsp
from routers import system as system_router


def _compact_client(content):
    captured = []

    class Msg:
        pass

    class Choice:
        finish_reason = "stop"

    class Resp:
        usage = None

    def create(**kwargs):
        captured.append(kwargs)
        msg = Msg()
        msg.content = content
        choice = Choice()
        choice.message = msg
        resp = Resp()
        resp.choices = [choice]
        return resp

    client = type(
        "C",
        (),
        {"chat": type("Ch", (), {"completions": type("Co", (), {"create": staticmethod(create)})()})()},
    )()
    return client, captured


class Issue3463CompactPromptTests(unittest.TestCase):
    def test_compact_system_prompt_instructs_quoted_thought_and_mimicry_as_spoken(self):
        prompt = cp.COMPACT_SYSTEM
        self.assertIn("quoted thought", prompt.lower())
        self.assertIn("mimicked speech", prompt.lower())
        self.assertIn("unquoted thought", prompt.lower())
        self.assertNotIn("(description, action, thought,", prompt)
        spoken_line = next(line for line in prompt.splitlines() if line.startswith("- SPOKEN:"))
        narrator_line = next(line for line in prompt.splitlines() if line.startswith("- NARRATOR:"))
        self.assertIn("quoted thought", spoken_line.lower())
        self.assertIn("mimicked speech", spoken_line.lower())
        self.assertIn("unquoted thought", narrator_line.lower())

    def test_compact_prompt_reaches_requests_and_defaults_endpoint(self):
        defaults = asyncio.run(system_router.get_default_prompts())
        self.assertEqual(cp.COMPACT_SYSTEM, defaults["pass1_compact_system_prompt"])
        self.assertIn("quoted thought", defaults["pass1_compact_system_prompt"].lower())

        source = 'She sat down. "I should leave now," Mara thought. "Leave now," Tom mimicked.'
        reply = json.dumps([
            {"n": 1, "type": "NARRATOR"},
            {"n": 2, "type": "SPOKEN"},
            {"n": 3, "type": "SPOKEN"},
        ])
        client, calls = _compact_client(reply)
        entries = cp.segment_chunk_compact(client, "m", source, LLMGenParams(segmentation="llm"))
        self.assertEqual(1, len(calls))
        system_sent = calls[0]["messages"][0]["content"]
        self.assertIn("quoted thought", system_sent.lower())
        self.assertIn("mimicked speech", system_sent.lower())
        self.assertIn("unquoted thought", system_sent.lower())
        self.assertEqual(
            ["NARRATOR", "SPOKEN", "NARRATOR", "SPOKEN", "NARRATOR"],
            [row["type"] for row in entries],
        )

        # Mislabeling quoted thought as NARRATOR in a standalone unit is rejected by the gate.
        thought_only = 'She paused. "I must return soon."'
        bad_client, _ = _compact_client(json.dumps([{"n": 1, "type": "NARRATOR"}, {"n": 2, "type": "NARRATOR"}]))
        attempts = []
        self.assertEqual(
            [],
            cp.segment_chunk_compact(
                bad_client, "m", thought_only, LLMGenParams(segmentation="llm"), attempt_sink=attempts
            ),
        )
        self.assertTrue(attempts and attempts[0].get("failure_codes"))


class Issue4260NonBreakingDialogueSpansTests(unittest.TestCase):
    ANCHORS = "\n\n".join(f'“Anchor line {i}.”' for i in range(6)) + "\n\n"

    def test_detects_all_four_non_breaking_channels_and_avoids_ordinary_false_positives(self):
        self.assertEqual(
            ("foreign_phrase", "spell_chant", "dream_void", "diary"),
            tuple(ds.NON_BREAKING_CHANNELS),
        )

        # 1. Foreign phrase: explicit language cue AND inline secondary script in dominant-script text.
        cued_foreign = (
            self.ANCHORS
            + 'He lowered his lantern and murmured in Latin, “Memento mori.”\n\n'
            + '“Stay close,” she whispered in French, “bonne nuit.”\n\n'
            + '“Stay close,” she whispered in French — “bonne nuit.”\n\n'
            + '“Carpe diem,” she murmured in Latin.\n\n'
            + 'He sighed in French, *mon dieu*, before closing the ledger.'
        )
        cued_spans = ds.get_non_breaking_spans(cued_foreign, "paired_quotes")
        cued_texts = [(s.channel, cued_foreign[s.start:s.end]) for s in cued_spans]
        self.assertIn(("foreign_phrase", "Memento mori."), cued_texts)
        self.assertEqual(2, sum(1 for item in cued_texts if item == ("foreign_phrase", "bonne nuit.")))
        self.assertNotIn(("foreign_phrase", "Stay close,"), cued_texts)
        self.assertIn(("foreign_phrase", "Carpe diem,"), cued_texts)
        self.assertIn(("foreign_phrase", "mon dieu"), cued_texts)

        script_foreign = (
            self.ANCHORS
            + "The traveler bowed beside the timber gate and read ありがとう from the ribbon softly.\n\n"
            + '“Remember Μολὼν λαβέ before the dawn watch,” he said quietly.\n\n'
            + "The pilgrim bowed by the stone gate and whispered नमस्ते and नमस्कार and สวัสดี and שָׁלוֹם and مَرْحَبًا softly."
        )
        script_spans = ds.get_non_breaking_spans(script_foreign, "paired_quotes")
        script_texts = [(s.channel, script_foreign[s.start:s.end]) for s in script_spans]
        self.assertIn(("foreign_phrase", "ありがとう"), script_texts)
        self.assertIn(("foreign_phrase", "Μολὼν λαβέ"), script_texts)
        self.assertIn(("foreign_phrase", "नमस्ते"), script_texts)
        self.assertIn(("foreign_phrase", "नमस्कार"), script_texts)
        self.assertIn(("foreign_phrase", "สวัสดี"), script_texts)
        self.assertIn(("foreign_phrase", "שָׁלוֹם"), script_texts)
        self.assertIn(("foreign_phrase", "مَرْحَبًا"), script_texts)

        # Combining marks in NFD stay glued to their base letters instead of slicing words.
        import unicodedata
        nfd_greek = self.ANCHORS + "He read " + unicodedata.normalize("NFD", "Μολὼν λαβέ") + " on the bronze shield."
        nfd_spans = ds.get_non_breaking_spans(nfd_greek, "paired_quotes")
        self.assertEqual(
            [("foreign_phrase", unicodedata.normalize("NFD", "Μολὼν λαβέ"))],
            [(s.channel, nfd_greek[s.start:s.end]) for s in nfd_spans],
        )

        # 2. Spell chant (and nested foreign script or italic cues do not emit overlapping spans).
        chant_src = (
            self.ANCHORS
            + 'Mira raised her oak staff and chanted, “Ignis, lumen, arde!”\n\n'
            + '“Vaelor, bind the frost and hold the iron gate!” she incanted.\n\n'
            + 'Mira chanted, “Μολὼν λαβέ!”\n\n'
            + 'Mira chanted, “He murmured in Latin, *ignis arde*!”'
        )
        chant_spans = ds.get_non_breaking_spans(chant_src, "paired_quotes")
        chant_texts = [(s.channel, chant_src[s.start:s.end]) for s in chant_spans]
        self.assertIn(("spell_chant", "Ignis, lumen, arde!"), chant_texts)
        self.assertIn(("spell_chant", "Vaelor, bind the frost and hold the iron gate!"), chant_texts)
        self.assertEqual(1, sum(1 for _, txt in chant_texts if "Μολὼν" in txt))
        self.assertIn(("spell_chant", "Μολὼν λαβέ!"), chant_texts)
        self.assertEqual(1, sum(1 for _, txt in chant_texts if "ignis arde" in txt))
        self.assertIn(("spell_chant", "He murmured in Latin, *ignis arde*!"), chant_texts)

        # 3. Dream-space / void exchange.
        dream_src = (
            self.ANCHORS
            + 'Inside the dream-space:\n“Who walks here?”\n“Only an echo of the watch.”\n\n'
            + 'From the dark void, a voice whispered, “Wake before the bell rings.”'
        )
        dream_spans = ds.get_non_breaking_spans(dream_src, "paired_quotes")
        dream_texts = [(s.channel, dream_src[s.start:s.end]) for s in dream_spans]
        self.assertIn(("dream_void", "Who walks here?"), dream_texts)
        self.assertIn(("dream_void", "Only an echo of the watch."), dream_texts)
        self.assertIn(("dream_void", "Wake before the bell rings."), dream_texts)

        # 4. Quoted diary block (lead cue, tail cue, and multi-paragraph block).
        diary_src = (
            self.ANCHORS
            + 'The diary read: “October 4. The mist never lifted from the harbor.”\n\n'
            + '“October 5. Frost on the quay,” the diary read.\n\n'
            + 'She opened the journal and read aloud:\n'
            + '“Day 12. Provisions ran low.\n\nDay 13. Footsteps crossed the ridge.”'
        )
        diary_spans = ds.get_non_breaking_spans(diary_src, "paired_quotes")
        diary_texts = [(s.channel, diary_src[s.start:s.end]) for s in diary_spans]
        self.assertIn(("diary", "October 4. The mist never lifted from the harbor."), diary_texts)
        self.assertIn(("diary", "October 5. Frost on the quay,"), diary_texts)
        self.assertIn(("diary", "Day 12. Provisions ran low.\n\nDay 13. Footsteps crossed the ridge."), diary_texts)

        # Nested italic foreign cue or stray asterisk crossing a diary boundary emits zero overlapping spans.
        diary_italic = (
            self.ANCHORS
            + 'The diary read: “October 4. He murmured in Latin, *memento mori*.”'
        )
        diary_italic_spans = ds.get_non_breaking_spans(diary_italic, "paired_quotes")
        self.assertEqual(
            [("diary", "October 4. He murmured in Latin, *memento mori*.")],
            [(s.channel, diary_italic[s.start:s.end]) for s in diary_italic_spans],
        )
        stray_star = self.ANCHORS + 'The diary read: “He murmured in Latin, *a” and murmured in Latin, *b*.'
        stray_spans = ds.get_non_breaking_spans(stray_star, "paired_quotes")
        self.assertEqual([("diary", "He murmured in Latin, *a")], [(s.channel, stray_star[s.start:s.end]) for s in stray_spans])

        # _FOREIGN_TAIL_RE and _FOREIGN_LEAD_RE stay linear on long space-padded inputs (no O(N^2) backtracking).
        import time
        tail_500 = " " * 500 + "she said softly in French" + " " * 500 + "X"
        tail_2000 = " " * 2000 + "she said softly in French" + " " * 2000 + "X"
        t0 = time.process_time()
        self.assertIsNone(ds._FOREIGN_TAIL_RE.search(tail_500))
        t_500 = time.process_time() - t0
        t1 = time.process_time()
        self.assertIsNone(ds._FOREIGN_TAIL_RE.search(tail_2000))
        t_2000 = time.process_time() - t1
        self.assertLess(t_2000, max(t_500 * 10.0, 0.1))
        lead_2000 = "He murmured in Latin" + " " * 2000 + "X"
        t2 = time.process_time()
        self.assertIsNone(ds._FOREIGN_LEAD_RE.search(lead_2000))
        self.assertLess(time.process_time() - t2, 0.1)

        # An unclosed diary quote (single-line, blank-line, or multi-paragraph) must not swallow standalone dialogue.
        for unclosed_diary in (
            self.ANCHORS + 'The diary read: “Day 1. Rain fell.\n“Hello,” Tom said.',
            self.ANCHORS + 'The diary read: “Day 1. Rain fell.\n\n“Hello,” Tom said as he entered the room.',
            self.ANCHORS + 'The diary read: “Day 1. Rain fell.\n\nDay 2. Wind blew.\n\n“Hello,” Tom said.',
        ):
            self.assertEqual([], ds.get_non_breaking_spans(unclosed_diary, "paired_quotes"))

        # Ordinary prose mentioning dream/diary/spell/void or language compounds/objects triggers zero channels.
        ordinary = (
            self.ANCHORS
            + '“It was my dream to sail north,” he said.\n\n'
            + 'She closed her diary and stood up. “Let us go,” she said.\n\n'
            + 'He spoke of the old spell yesterday. “Good morning,” Clara replied.\n\n'
            + 'He stared through the void of the ruined arch and asked, “Is anyone there?”\n\n'
            + '“Pass the salt,” she said, setting down her book in French.\n\n'
            + '“Pass the chalk,” she said in Latin class.\n\n'
            + '“Meet me at noon,” he whispered in French Quarter.\n\n'
            + '“Hello,” she said about the book in French.\n\n'
            + '“Yes,” she replied to the letter in French.\n\n'
            + 'She opened the book in French, “Hello,” Tom said.\n\n'
            + 'She dropped *Les Miserables* and sighed in French.\n\n'
            + 'She dropped *Les Miserables* and sighed about reading in French.'
        )
        self.assertEqual([], ds.get_non_breaking_spans(ordinary, "paired_quotes"))

        # Native non-Latin book (Japanese) with a bare Latin name does NOT false-trigger foreign_phrase.
        native_ja = "\n\n".join(f"「今日は風が強いですね、{i}番の門へ行きましょう。」とTomが言った。" for i in range(6))
        self.assertEqual([], ds.get_non_breaking_spans(native_ja, "paired_quotes"))

    def test_mark_entries_and_apply_dialogue_map_preserve_contracts_and_channel_hints(self):
        body = (
            'He murmured in Latin, “Memento mori.”\n\n'
            'Mira raised her staff and chanted, “Ignis, lumen, arde!”\n\n'
            'Inside the dream-space:\n“Who walks here?”\n\n'
            'She read from her diary:\n“Entry 4. Rain filled the lane.\n\nEntry 5. The lantern failed.”\n\n'
            '“Plain speech,” Clara said.'
        )
        source = self.ANCHORS + body
        entries = [
            {"speaker": "NARRATOR", "text": "He murmured in Latin,"},
            {"speaker": "ALDO", "text": "Memento mori."},
            {"speaker": "NARRATOR", "text": "Mira raised her staff and chanted,"},
            {"speaker": "MIRA", "text": "Ignis, lumen, arde!"},
            {"speaker": "NARRATOR", "text": "Inside the dream-space:"},
            {"speaker": "ECHO", "text": "Who walks here?"},
            {"speaker": "NARRATOR", "text": "She read from her diary:"},
            {"speaker": "CLARA", "text": "Entry 4. Rain filled the lane."},
            {"speaker": "CLARA", "text": "Entry 5. The lantern failed."},
            {"speaker": "CLARA", "text": "Plain speech,"},
            {"speaker": "NARRATOR", "text": "Clara said."},
            {
                "speaker": "CLARA",
                "text": "Missing line not in source.",
                "dialogue_channel": "stale",
                "non_breaking_span": [0, 1],
            },
        ]
        result = ds.apply_dialogue_map(entries, source)
        self.assertEqual(
            {"entries", "convention", "located", "spoken", "ambiguous", "speaker_changes", "narration_changes"},
            set(result.keys()),
        )
        mapped = result["entries"]
        self.assertEqual("foreign_phrase", mapped[1]["dialogue_channel"])
        self.assertIs(True, mapped[1]["spoken"])
        self.assertEqual("spell_chant", mapped[3]["dialogue_channel"])
        self.assertIs(True, mapped[3]["spoken"])
        self.assertEqual("dream_void", mapped[5]["dialogue_channel"])
        self.assertIs(True, mapped[5]["spoken"])
        # Multi-paragraph quoted diary block preserves both paragraphs without clobbering CLARA to NARRATOR.
        self.assertEqual("diary", mapped[7]["dialogue_channel"])
        self.assertEqual("diary", mapped[8]["dialogue_channel"])
        self.assertEqual(mapped[7]["non_breaking_span"], mapped[8]["non_breaking_span"])
        self.assertEqual("CLARA", mapped[7]["speaker"])
        self.assertEqual("CLARA", mapped[8]["speaker"])
        # Plain speech and plain narration carry NO extra channel keys.
        self.assertNotIn("dialogue_channel", mapped[9])
        self.assertNotIn("non_breaking_span", mapped[9])
        self.assertNotIn("dialogue_channel", mapped[10])
        # Unlocated entry has stale channel hints stripped cleanly.
        self.assertEqual({"speaker": "CLARA", "text": "Missing line not in source."}, mapped[11])

    def test_get_source_span_fragments_and_review_refuse_splitting_inside_non_breaking_span(self):
        source = (
            self.ANCHORS
            + 'Mira raised her staff and chanted, “Ignis, lumen, arde!” Then she stepped back.\n\n'
            + 'He bowed by the oak gate. He read Μολὼν λαβέ on the bronze shield softly.'
        )
        chant_text = "Ignis, lumen, arde!"
        chant_start = source.index(chant_text)
        chant_span = [chant_start, chant_start + len(chant_text)]
        # Single-fragment verification stays valid.
        self.assertEqual(
            [chant_span],
            ds.get_source_span_fragments(source, chant_text, chant_span, [chant_text]),
        )
        # Splitting inside the spell chant is refused with non_breaking_span_split.
        with self.assertRaises(ds.SourceSpanError) as ctx:
            ds.get_source_span_fragments(source, chant_text, chant_span, ["Ignis, lumen,", "arde!"])
        self.assertEqual("non_breaking_span_split", ctx.exception.reason_code)

        # Splitting a narration entry OUTSIDE an embedded foreign phrase succeeds; cutting INSIDE fails.
        narr_text = "He bowed by the oak gate. He read Μολὼν λαβέ on the bronze shield softly."
        narr_start = source.index(narr_text)
        narr_span = [narr_start, narr_start + len(narr_text)]
        ok_spans = ds.get_source_span_fragments(
            source,
            narr_text,
            narr_span,
            ["He bowed by the oak gate.", "He read Μολὼν λαβέ on the bronze shield softly."],
        )
        self.assertEqual(2, len(ok_spans))
        with self.assertRaises(ds.SourceSpanError) as ctx2:
            ds.get_source_span_fragments(
                source,
                narr_text,
                narr_span,
                ["He bowed by the oak gate. He read Μολὼν", "λαβέ on the bronze shield softly."],
            )
        self.assertEqual("non_breaking_span_split", ctx2.exception.reason_code)

        # Review binding rejects splitting inside the chant and preserves metadata when kept whole.
        batch_entry = {
            "speaker": "MIRA",
            "text": chant_text,
            "instruct": "steady",
            "spoken": True,
            "source_span": chant_span,
            "dialogue_channel": "spell_chant",
            "non_breaking_span": chant_span,
        }
        kept_reply = [{"speaker": "MIRA", "text": chant_text, "instruct": "intense"}]
        bound_ok, rep_ok = review_order.get_review_source_binding([batch_entry], kept_reply, source_text=source)
        self.assertTrue(rep_ok["passed"], rep_ok)
        self.assertEqual("spell_chant", bound_ok[0]["dialogue_channel"])
        self.assertEqual(chant_span, bound_ok[0]["non_breaking_span"])

        split_reply = [
            {"speaker": "MIRA", "text": "Ignis, lumen,", "instruct": "intense"},
            {"speaker": "MIRA", "text": "arde!", "instruct": "intense"},
        ]
        bound_bad, rep_bad = review_order.get_review_source_binding([batch_entry], split_reply, source_text=source)
        self.assertFalse(rep_bad["passed"])
        self.assertIsNone(bound_bad)
        self.assertEqual("review_source_span_unverified", rep_bad["findings"][0]["code"])
        self.assertEqual("non_breaking_span_split", rep_bad["findings"][0]["reason_code"])

        # Pre-existing saved scripts with shared source_span rows remain valid under scope/review readers.
        import project_scope_literal as psl
        shared_chant_rows = [
            {"speaker": "MIRA", "text": "Ignis, lumen,", "source_span": chant_span},
            {"speaker": "MIRA", "text": "arde!", "source_span": chant_span},
        ]
        ordered, resolved = psl._resolved_row_spans(source, shared_chant_rows)
        self.assertEqual(2, len(ordered))
        self.assertEqual(2, len(resolved))
        self.assertEqual(2, len(review_order.get_review_source_entries(shared_chant_rows, source)))
        self.assertTrue(review_order.get_review_scope_coverage(source, shared_chant_rows))


class Issue2622SharedAttributionStateTests(unittest.TestCase):
    def _assert_sibling_reading(self, context, tail, expected_kind):
        self.assertEqual(expected_kind, rq._get_sibling_source_kind(context, tail))

    def _assert_recovery_pair(self, lead_context, tail, allowed):
        question = "Who put 「the silver compass」 under the stairs?"
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            source = f"{outer}{lead_context}{close} {sibling}{question}{end} {tail}"
            exact = [
                {"type": "SPOKEN", "text": lead_context},
                {"type": "SPOKEN", "text": question},
                {"type": "NARRATOR", "text": tail},
            ]
            analysis = pq.analyze_outer_quote_regions(source)
            for supplied in (None, analysis):
                report = pq.validate_segment_quality(source, exact, quote_analysis=supplied)
                with self.subTest(outer=outer, tail=tail, allowed=allowed, supplied=supplied is not None):
                    self.assertEqual("ran", report["quote_gate"])
                    self.assertEqual(allowed, report["passed"], report)

    def test_shared_record_exists_and_is_exposed_through_facades(self):
        self.assertTrue(hasattr(rq, "_build_passage_attribution_record"))
        self.assertTrue(hasattr(pq, "_build_passage_attribution_record"))
        self.assertIs(rq._build_passage_attribution_record, pq._build_passage_attribution_record)
        self.assertTrue(hasattr(rsp, "_PassageIdentityState"))

    def test_withdrawn_speaker_uses_shared_pronoun_and_alias_state(self):
        # Bystander with a proven distinct pronoun does NOT withdraw Vera.
        bystander_withdraw = (
            "Ira was the only man in the room. Vera was the only woman in the room. "
            "The next question comes from the radio. Vera stepped forward to speak. "
            "Ira hesitated. He chose silence."
        )
        self._assert_sibling_reading(bystander_withdraw, "Vera asked.", "live")
        self._assert_recovery_pair(bystander_withdraw, "Vera asked.", True)

        # Vera's own proven pronoun DOES withdraw Vera.
        own_withdraw = (
            "Ira was the only man in the room. Vera was the only woman in the room. "
            "The next question comes from the radio. Vera stepped forward to speak. "
            "She chose silence."
        )
        self._assert_sibling_reading(own_withdraw, "Vera asked.", "conflict")
        self._assert_recovery_pair(own_withdraw, "Vera asked.", False)

        # Unproven pronoun keeps safe withdrawal (unresolved -> conflict).
        ambig_withdraw = (
            "The porter Vera waited. The next question comes from the radio. "
            "Vera stepped forward to speak. He chose silence."
        )
        self._assert_sibling_reading(ambig_withdraw, "Vera asked.", "conflict")

        # Active alias withdrawal withdraws the prospective speaker.
        alias_withdraw = (
            "Vera is the porter. The next question comes from the radio. "
            "The porter stepped forward to speak. Vera stayed silent."
        )
        self._assert_sibling_reading(alias_withdraw, "The porter asked.", "conflict")

        # Unique-role direct pronoun owners ground bystander withdrawal too.
        role_bystander_withdraw = (
            "The clerk was the only man in the room. The porter was the only woman in the room. "
            "The next question comes from the radio. The porter stepped forward to speak. "
            "The clerk hesitated. He chose silence."
        )
        self._assert_sibling_reading(role_bystander_withdraw, "The porter asked.", "live")

    def test_pronoun_grounded_renames_survive_intervening_sentences_and_direct_gestures(self):
        # Unique woman survives an unrelated ambient sentence before pronoun rename.
        intervening = (
            "Vera was the only woman in the room. The lamp flickered. "
            "She was renamed Finch. The next question comes from Vera."
        )
        self._assert_sibling_reading(intervening, "Finch asked.", "live")
        self._assert_recovery_pair(intervening, "Finch asked.", True)

        # Direct gesture grounds a unique pronoun rename.
        direct_gesture = (
            "Vera raised her hand. She was renamed Finch. The next question comes from Vera."
        )
        self._assert_sibling_reading(direct_gesture, "Finch asked.", "live")

        # Two people sharing the same pronoun keep the pronoun rename unresolved.
        competing = (
            "Vera raised her hand. Nora raised her hand. She was renamed Finch. "
            "The next question comes from Vera."
        )
        self._assert_sibling_reading(competing, "Finch asked.", "conflict")

        # Superseded name is retired across an intervening ambient sentence too.
        superseded_intervening = (
            "The porter Vera was named Alden. Vera was the only woman in the room. "
            "The lamp flickered. She was renamed Finch. The next question comes from the porter Vera."
        )
        self._assert_sibling_reading(superseded_intervening, "Alden asked.", "conflict")
        self._assert_sibling_reading(superseded_intervening, "Finch asked.", "live")

    def test_superseded_names_retire_across_role_alias_chains(self):
        chain = (
            "Vera is the porter. The porter was named Finch. Vera was renamed Wren. "
            "The next question comes from the porter."
        )
        self._assert_sibling_reading(chain, "Finch asked.", "conflict")
        self._assert_sibling_reading(chain, "Wren asked.", "live")
        self._assert_recovery_pair(chain, "Finch asked.", False)
        self._assert_recovery_pair(chain, "Wren asked.", True)

        # Reverse direction: role renamed after alias established authorizes new name for original name.
        reverse_chain = (
            "Vera is the porter. The porter was renamed Wren. "
            "The next question comes from Vera."
        )
        self._assert_sibling_reading(reverse_chain, "Wren asked.", "live")

        # Direct _has_role_identity_pairs agrees with _get_sibling_source_kind.
        stmts = [
            "Vera is the porter",
            "The porter was named Finch",
            "Vera was renamed Wren",
        ]
        self.assertFalse(rsp._has_role_identity_pairs(stmts, [("the porter", "finch")]))
        self.assertTrue(rsp._has_role_identity_pairs(stmts, [("the porter", "wren")]))
        self.assertTrue(rsp._has_role_identity_pairs(stmts, [("vera", "wren")]))

        # A retired alias cannot later be used as subject to authorize a third name for the entity.
        retired_subj = (
            "Vera is the porter. The porter was named Finch. Vera was renamed Wren. "
            "Finch was renamed Lark. The next question comes from the porter."
        )
        self._assert_sibling_reading(retired_subj, "Lark asked.", "conflict")
        self._assert_sibling_reading(retired_subj, "Wren asked.", "live")

        # Explicit denial preserves the surviving entity's assigned name and never transfers it.
        sever_keep_porter = (
            "Vera is the porter. The porter was named Finch. Vera is not the porter. "
            "Vera was renamed Wren. The next question comes from the porter."
        )
        self._assert_sibling_reading(sever_keep_porter, "Finch asked.", "live")
        sever_rename_finch_porter = (
            "The porter was named Finch. Vera is the porter. Vera is not the porter. "
            "Finch was renamed Wren. The next question comes from the porter."
        )
        sever_rename_finch_vera = (
            "The porter was named Finch. Vera is the porter. Vera is not the porter. "
            "Finch was renamed Wren. The next question comes from Vera."
        )
        self._assert_sibling_reading(sever_rename_finch_porter, "Wren asked.", "live")
        self._assert_sibling_reading(sever_rename_finch_vera, "Wren asked.", "conflict")

        # Denied merges immediately invalidate transitive names and roles even without a later rename.
        sever_no_rename_before = (
            "The porter was named Finch. Vera is the porter. Vera is not the porter. "
            "The next question comes from Vera."
        )
        sever_no_rename_during = (
            "Vera is the porter. The porter was named Finch. Vera is not the porter. "
            "The next question comes from Vera."
        )
        sever_pronoun_porter = (
            "Vera was the only woman in the room. Vera is the porter. She was named Finch. "
            "Vera is not the porter. The next question comes from the porter."
        )
        sever_pronoun_vera = (
            "Vera was the only woman in the room. Vera is the porter. She was named Finch. "
            "Vera is not the porter. The next question comes from Vera."
        )
        self._assert_sibling_reading(sever_no_rename_before, "Finch asked.", "conflict")
        self._assert_recovery_pair(sever_no_rename_before, "Finch asked.", False)
        self._assert_sibling_reading(sever_no_rename_during, "Finch asked.", "conflict")
        self._assert_sibling_reading(sever_pronoun_porter, "Finch asked.", "conflict")
        self._assert_sibling_reading(sever_pronoun_vera, "Finch asked.", "live")

        # Three-way core split keeps intact edges together regardless of denial order.
        sever_three_way = (
            "The clerk is the porter. Vera is the porter. Vera is not the porter. "
            "The next question comes from Vera."
        )
        sever_three_way_rev = (
            "The clerk is the porter. Vera is the porter. The porter is not Vera. "
            "The next question comes from Vera."
        )
        sever_three_way_keep = (
            "The clerk is the porter. Vera is the porter. Vera is not the porter. "
            "The next question comes from the porter."
        )
        self._assert_sibling_reading(sever_three_way, "The clerk asked.", "conflict")
        self._assert_sibling_reading(sever_three_way_rev, "The clerk asked.", "conflict")
        self._assert_sibling_reading(sever_three_way_keep, "The clerk asked.", "live")

        # Re-asserting an identity after denial re-establishes the link; chained aliases keep owner provenance.
        sever_reassert = (
            "The porter was named Finch. Vera is the porter. Vera is not the porter. "
            "Actually, Vera is the porter. The next question comes from Vera."
        )
        sever_chained_rename = (
            "The porter was named Finch. Finch was renamed Wren. Vera is the porter. "
            "Vera is not the porter. Wren was renamed Lark. The next question comes from the porter."
        )
        sever_chained_alias = (
            "The porter was named Finch. Finch was also called Wren. Vera is the porter. "
            "Vera is not the porter. Wren was renamed Lark. The next question comes from the porter."
        )
        self._assert_sibling_reading(sever_reassert, "Finch asked.", "live")
        self._assert_sibling_reading(sever_chained_rename, "Lark asked.", "live")
        self._assert_sibling_reading(sever_chained_alias, "Lark asked.", "live")

        # Retracted core merges restore both entities without transferring aliases across the retracted link.
        for retract_stmt in ("That is not true.", "That was only true on the red team."):
            retract_merge = (
                f"The porter was named Finch. Vera was named Lark. Vera is the porter. {retract_stmt} "
                "Lark was renamed Sable. The next question comes from the porter."
            )
            self._assert_sibling_reading(retract_merge, "Sable asked.", "conflict")
            self._assert_sibling_reading(retract_merge, "Finch asked.", "live")
        for alias_sever_ctx in (
            "The porter was named Finch. Vera was named Lark. Finch is Lark. That is not true. "
            "Lark was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. Finch is Lark. That is not true. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. Finch is Lark. Finch is not Lark. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. The porter is Lark. The porter is not Lark. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. Lark is the porter. Lark is not the porter. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. Vera is Finch. Vera is not Finch. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. Finch is Lark. The porter is not Lark. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. The porter is Lark. The porter is Lark's sister. "
            "Vera was renamed Sable. The next question comes from the porter.",
            "The clerk is the porter. The porter was named Finch. The guard is Vera. Vera was named Lark. "
            "The clerk is Lark. The porter is not Lark. The guard was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. Vera was named Lark. Vera is the porter. That is not true. "
            "The porter is Lark. The porter is not Lark. Vera was renamed Sable. The next question comes from the porter.",
            "The clerk is the porter. The clerk was also called Finch. The porter was also called Finch. "
            "The guard is Vera. The guard was also called Lark. Vera was also called Lark. "
            "Finch is Lark. Finch is not Lark. Vera was renamed Sable. The next question comes from the porter.",
            "The porter was named Finch. The guard is Vera. The guard was also called Lark. "
            "Vera was also called Lark. Finch is Lark. That is not true. "
            "Vera was renamed Sable. The next question comes from the porter.",
        ):
            self._assert_sibling_reading(alias_sever_ctx, "Sable asked.", "conflict")
            self._assert_sibling_reading(alias_sever_ctx, "Finch asked.", "live")
        # Plural denial after core-to-assigned merge, immediate post-sever without rename, same-owner alias denial,
        # 3-way assigned-alias chain split, and assigned-to-core proper-name denials preserve exact ownership.
        core_assigned_plural = (
            "The porter was named Finch. Vera was named Lark. The porter is Lark. "
            "They are two different people. Vera was renamed Sable. The next question comes from the porter."
        )
        assigned_no_rename = (
            "The porter was named Finch. Vera was named Lark. Finch is Lark. Finch is not Lark. "
            "The next question comes from the porter."
        )
        same_owner_two_aliases = (
            "The porter was named Finch. The porter was also called Lark. Finch is not Lark. "
            "The next question comes from the porter."
        )
        three_way_assigned_chain = (
            "The porter was named Finch. The warden was named Lark. The clerk was named Wren. "
            "Finch is Lark. Lark is Wren. Finch is not Lark. The clerk was renamed Sable. "
            "The next question comes from the warden."
        )
        direct_preexisting_alias_deny = (
            "Vera was named Lark. The porter was named Finch. Vera is the porter. Vera is not Finch. "
            "The next question comes from the porter."
        )
        direct_core_merge_two_aliases = (
            "The porter was named Finch. Vera is the porter. Vera was also called Lark. Finch is not Lark. "
            "Vera was renamed Sable. The next question comes from the porter."
        )
        self._assert_sibling_reading(core_assigned_plural, "Sable asked.", "conflict")
        self._assert_sibling_reading(assigned_no_rename, "Lark asked.", "conflict")
        self._assert_sibling_reading(assigned_no_rename, "Finch asked.", "live")
        self._assert_sibling_reading(same_owner_two_aliases, "Lark asked.", "conflict")
        self._assert_sibling_reading(same_owner_two_aliases, "Finch asked.", "live")
        self._assert_sibling_reading(three_way_assigned_chain, "Sable asked.", "live")
        self._assert_sibling_reading(direct_preexisting_alias_deny, "Finch asked.", "conflict")
        self._assert_sibling_reading(direct_core_merge_two_aliases, "Sable asked.", "conflict")
        self._assert_sibling_reading(direct_core_merge_two_aliases, "Finch asked.", "live")
        self.assertFalse(
            rsp._has_role_identity_pairs(
                ["Vera was named Lark", "Clara was named Finch", "Lark is Clara", "Lark is not Clara",
                 "Clara was renamed Sable"],
                [("vera", "sable")],
            )
        )
        self.assertTrue(
            rsp._has_role_identity_pairs(
                ["Vera was named Lark", "Clara was named Finch", "Lark is Clara", "Lark is not Clara",
                 "Clara was renamed Sable"],
                [("vera", "lark")],
            )
        )
        # Indirect-chain splits clean up cross-cut edges, keep right-side tails intact, preserve shared multi-owner
        # aliases, honor denials over retired aliases, and enforce direct-component multi-hop and appositive bounds.
        for clean_sever_ctx, live_name in (
            (
                "The porter is the warden. The warden is the clerk. The porter is not the clerk. "
                "The porter was named Finch. The clerk was named Wren. The porter is Wren. "
                "The porter is not Wren. The clerk was renamed Sable. The next question comes from the porter.",
                "Finch",
            ),
            (
                "The porter was named Finch. The warden was named Lark. The clerk was named Wren. "
                "The porter is the warden. The warden is the clerk. The porter is not the clerk. "
                "The porter is the clerk. The warden is not the porter. The clerk was renamed Sable. "
                "The next question comes from the warden.",
                "Lark",
            ),
            (
                "The porter was named Finch. The warden was named Lark. Vera was named Wren. "
                "The porter is Lark. The warden is Wren. The porter is not Wren. "
                "The porter is Wren. The warden is not Finch. Vera was renamed Sable. "
                "The next question comes from the warden.",
                "Lark",
            ),
            (
                "The porter was named Finch. Vera is the porter. The guard is Vera. "
                "The guard was also called Lark. Finch is not Lark. The porter is Lark. "
                "The porter is not Lark. The guard was renamed Sable. The next question comes from the porter.",
                "Finch",
            ),
            (
                "The clerk is the porter. The porter is Vera. The clerk is Vera. That is not true. "
                "The porter was named Finch. Vera was named Lark. The porter is Lark. "
                "The porter is not Lark. Vera was renamed Sable. The next question comes from the porter.",
                "Finch",
            ),
            (
                "The porter was named Finch. Vera was named Lark. The porter is Lark. "
                "The porter was renamed Wren. The porter is not Lark. Vera was renamed Sable. "
                "The next question comes from the porter.",
                "Wren",
            ),
            (
                "The porter was named Finch. Vera was named Lark. The porter is Lark. "
                "The porter was renamed Wren. The porter is Lark's sister. Vera was renamed Sable. "
                "The next question comes from the porter.",
                "Wren",
            ),
            (
                "The porter was named Finch. Vera was named Lark. The porter is Lark. "
                "The porter was renamed Wren. Finch is not Lark. Vera was renamed Sable. "
                "The next question comes from the porter.",
                "Wren",
            ),
            (
                "The clerk is the porter. The porter is the steward. The steward was named Finch. "
                "The guard is Vera. Vera is the captain. The captain was named Lark. "
                "The clerk is Lark. The steward is not Lark. The guard was renamed Sable. "
                "The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The porter was named Finch. The guard is Vera. Vera was named Lark. "
                "The guard is Finch. The porter is not Lark. The guard was renamed Sable. "
                "The next question comes from the porter.",
                "Finch",
            ),
        ):
            self._assert_sibling_reading(clean_sever_ctx, "Sable asked.", "conflict")
            self._assert_sibling_reading(clean_sever_ctx, f"{live_name} asked.", "live")
        four_chain_direct = (
            "The porter is the warden. The warden is the clerk. The clerk is Vera. "
            "The porter is not the clerk. Vera was named Sable. The next question comes from the porter."
        )
        four_chain_direct_clerk = (
            "The porter is the warden. The warden is the clerk. The clerk is Vera. "
            "The porter is not the clerk. Vera was named Sable. The next question comes from the clerk."
        )
        four_chain_mixed = (
            "The porter is the warden. The warden is the clerk. The clerk was named Lark. "
            "Vera was named Wren. The clerk is Wren. The porter is not the clerk. "
            "Vera was renamed Sable. The next question comes from the porter."
        )
        retired_target_rename_deny = (
            "The porter was named Finch. Vera was named Lark. The porter is Lark. "
            "Vera was renamed Sable. The porter is not Lark. The next question comes from the porter."
        )
        retired_stays_retired = (
            "The porter was named Finch. The porter was renamed Wren. Vera was named Lark. "
            "The porter is Lark. The porter is not Lark. The next question comes from the porter."
        )
        shared_alias_split = (
            "The clerk is the porter. The clerk was named Finch. The porter was also called Finch. "
            "The clerk is not the porter. The clerk was renamed Sable. The next question comes from the porter."
        )
        multi_owner_reattach_keep = (
            "The clerk is the porter. The clerk was also called Finch. The porter was also called Finch. "
            "The guard is the clerk. The guard is not the clerk. The clerk is not the porter. "
            "The clerk was renamed Sable. The next question comes from the porter."
        )
        assigned_pair_comp_keep = (
            "The clerk is the steward. The steward is the porter. The porter was named Finch. "
            "The guard is Vera. Vera was named Lark. The clerk is Lark. Finch is not Lark. "
            "The clerk was renamed Sable. The next question comes from the porter."
        )
        appositive_seed_direct = (
            "The porter Vera was named Finch. Vera is Clara. Clara was also called Lark. "
            "The porter Vera is not Lark. The porter Vera was renamed Sable. The next question comes from Clara."
        )
        appositive_name_direct = (
            "The porter Vera waited. The clerk was named Finch. The clerk is Vera. "
            "The porter Vera was also called Lark. The clerk is not Lark. "
            "The porter Vera was renamed Sable. The next question comes from the clerk."
        )
        mixed_core_assigned_target = (
            "Vera was named Lark. The porter was named Vera. The clerk is Vera. "
            "The clerk is not the porter. Lark was renamed Sable. The next question comes from the clerk."
        )
        self_denial_noop = (
            "Vera is the porter. The porter was named Finch. Vera is not Vera. Finch is not Finch. "
            "The next question comes from Vera."
        )
        appositive_split_no_dup = (
            "The porter Vera is Clara. Clara is not Vera. The porter is Vera. "
            "The porter Vera was renamed Sable. The next question comes from Clara."
        )
        self._assert_sibling_reading(four_chain_direct, "Sable asked.", "conflict")
        self._assert_sibling_reading(four_chain_direct_clerk, "Sable asked.", "live")
        self._assert_sibling_reading(four_chain_mixed, "Sable asked.", "conflict")
        self._assert_sibling_reading(retired_target_rename_deny, "Sable asked.", "conflict")
        self._assert_sibling_reading(retired_stays_retired, "Finch asked.", "conflict")
        self._assert_sibling_reading(retired_stays_retired, "Wren asked.", "live")
        self._assert_sibling_reading(shared_alias_split, "Sable asked.", "conflict")
        self._assert_sibling_reading(shared_alias_split, "Finch asked.", "live")
        self._assert_sibling_reading(multi_owner_reattach_keep, "Finch asked.", "live")
        self._assert_sibling_reading(assigned_pair_comp_keep, "Sable asked.", "live")
        self._assert_sibling_reading(appositive_seed_direct, "Sable asked.", "live")
        self._assert_sibling_reading(appositive_seed_direct, "Lark asked.", "conflict")
        self._assert_sibling_reading(appositive_name_direct, "Sable asked.", "live")
        self._assert_sibling_reading(appositive_name_direct, "Lark asked.", "conflict")
        self._assert_sibling_reading(mixed_core_assigned_target, "Sable asked.", "live")
        self._assert_sibling_reading(self_denial_noop, "Finch asked.", "live")
        self._assert_sibling_reading(appositive_split_no_dup, "Sable asked.", "live")
        # Mixed core/assigned merges stay connected and disjoint, 0-1 BFS preserves direct edges symmetrically,
        # appositive aliases resolve across denials/renames/retirements, and owner alias denials sever alias bridges.
        for score7_ctx, live_name in (
            (
                "The porter Finch waited. The guard was named Finch. Vera was named Lark. "
                "The guard is Lark. The porter Finch is not Lark. Vera was renamed Sable. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The porter Finch waited. The guard was named Finch. Vera was named Lark. "
                "The guard is Lark. The guard was renamed Wren. The porter Finch is not Lark. "
                "Vera was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The porter Finch waited. The guard was named Finch. Vera was named Lark. "
                "The guard is Lark. The porter Finch is Lark's sister. Vera was renamed Sable. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The porter Finch waited. The guard was named Finch. Vera was named Lark. "
                "The guard is Lark. The guard was renamed Wren. The porter Finch is Lark's sister. "
                "Vera was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The porter is the warden. The warden was named Lark. Vera was named Wren. "
                "The warden is Wren. Vera is not the porter. Vera was renamed Sable. "
                "The next question comes from the warden.",
                "Lark",
            ),
            (
                "The guard was named Finch. The clerk is Finch. The guard was renamed Wren. "
                "The guard is not Finch. The clerk was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The porter was named Finch. The clerk is the porter. Vera was named Lark. "
                "The porter is Lark. The porter was renamed Wren. The clerk is not the porter. "
                "The porter is not Lark. Vera was renamed Sable. The next question comes from the porter.",
                "Wren",
            ),
            (
                "The porter was named Wren. Vera was named Finch. Vera was renamed Lark. "
                "The porter is Lark. The porter is not Finch. Vera was renamed Sable. "
                "The next question comes from the porter.",
                "Wren",
            ),
            (
                "Vera was named Lark. The porter was named Vera. The clerk is Vera. "
                "The clerk is not Vera. The clerk was renamed Sable. The next question comes from the porter.",
                "Vera",
            ),
        ):
            self._assert_sibling_reading(score7_ctx, "Sable asked.", "conflict")
            self._assert_sibling_reading(score7_ctx, f"{live_name} asked.", "live")
        for score7_conflict_ctx in (
            "Vera was named Lark. The porter was named Vera. The clerk is Vera. "
            "The porter is not Vera. The guard is Vera. Vera was renamed Sable. "
            "The next question comes from the porter.",
            "The porter was named Vera. The porter was renamed Wren. Vera was named Lark. "
            "The porter was also called Vera. The clerk is Vera. The porter is not Vera. "
            "The guard is Vera. Vera was renamed Sable. The next question comes from the porter.",
            "The clerk is Lark. The clerk is not Lark. Vera was also called Lark. "
            "The guard is Lark. Vera is not Lark. The steward is Lark. Lark was renamed Sable. "
            "The next question comes from Vera.",
            "The porter is Rowan. The porter was named Rowan. The porter is not Rowan. "
            "The guard is Rowan. Rowan was renamed Sable. The next question comes from the porter.",
            "The guard was named Finch. The clerk is Finch. The guard is not Finch. "
            "The clerk was renamed Sable. The next question comes from the guard.",
            "The warden is the guard. The guard was named Finch. The clerk is Finch. "
            "The warden is not Finch. The clerk was renamed Sable. The next question comes from the guard.",
            "The guard was named Finch. Vera was named Lark. Finch is Lark. "
            "The guard is not Finch. Vera was renamed Sable. The next question comes from the guard.",
            "The guard was named Wren. The clerk is Wren. The guard is not the clerk. "
            "The guard was also called Finch. The clerk is Finch. The guard is not Finch. "
            "The clerk was renamed Sable. The next question comes from the guard.",
            "The porter Vera waited. The guard was named Vera. The clerk is the porter Vera. "
            "The guard is not the porter Vera. The clerk was renamed Sable. The next question comes from the guard.",
            "The porter Finch waited. The guard was named Finch. Vera was named Lark. "
            "The porter Finch is Lark. The guard is not Finch. Vera was renamed Sable. "
            "The next question comes from the guard.",
            "The steward was named Vera. The porter was named Vera. The porter is Vera. "
            "That is not true. The steward was renamed Sable. The next question comes from the porter.",
            "The porter Vera waited. Vera was also called Rowan. The porter was renamed Vera. "
            "Rowan is Vera. That is not true. The porter was renamed Sable. "
            "The next question comes from Vera.",
        ):
            self._assert_sibling_reading(score7_conflict_ctx, "Sable asked.", "conflict")
        for score7_live_ctx, live_name in (
            (
                "Vera was named Lark. The porter was named Vera. The clerk is Vera. "
                "The porter is not Vera. Vera was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
            (
                "Vera was named Lark. The porter was named Vera. The clerk is Vera. "
                "The porter is not the clerk. Lark was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
            (
                "The porter is the warden. The warden was named Lark. Vera was named Wren. "
                "The warden is Wren. Vera is not the porter. The warden was renamed Sable. "
                "The next question comes from the porter.",
                "Sable",
            ),
            (
                "The porter is the warden. The clerk is the steward. The guard is Vera. "
                "The warden was named Finch. The clerk was named Lark. The guard was named Wren. "
                "The porter is Lark. The steward is Wren. The porter is not Vera. "
                "The clerk was renamed Sable. The next question comes from the steward.",
                "Sable",
            ),
            (
                "The clerk is Lark. The clerk is not Lark. Vera was also called Lark. "
                "The guard is Lark. The guard is the steward. The steward is not the guard. "
                "Vera was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The porter Finch waited. The guard was named Finch. The porter Finch was renamed Wren. "
                "The clerk is the guard. The clerk is not the guard. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The porter Finch waited. The guard was named Finch. The porter Finch is not Finch. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk is the guard. The clerk is Finch. "
                "The guard is not Finch. The clerk was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. Vera was named Lark. Finch is Lark. The guard is Lark. "
                "The guard is not Finch. Vera was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk is Finch. The clerk is the steward. "
                "The steward is the guard. The guard is not Finch. The clerk was renamed Sable. "
                "The next question comes from the guard.",
                "Sable",
            ),
            (
                "The porter was named Finch. The porter was renamed Wren. Vera was named Lark. "
                "The porter is Lark. Vera was also called Finch. Vera is not Finch. Vera is not Finch. "
                "Vera was renamed Sable. The next question comes from the porter.",
                "Sable",
            ),
            (
                "The porter was named Finch. Vera is the porter. The porter was renamed Wren. "
                "Vera is not Finch. Vera was renamed Sable. The next question comes from the porter.",
                "Sable",
            ),
            (
                "Vera was named Finch. Vera was also called Lark. The porter was named Finch. "
                "The porter was renamed Wren. The porter is Lark. Vera is not Finch. Vera is not Finch. "
                "Vera was renamed Sable. The next question comes from the porter.",
                "Sable",
            ),
            (
                "The porter was named Vera. The porter was renamed Wren. Vera was named Lark. "
                "The porter is Vera. The clerk is the porter. The clerk is not Vera. "
                "The porter was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
        ):
            self._assert_sibling_reading(score7_live_ctx, f"{live_name} asked.", "live")
        inv_state = rsp._PassageIdentityState()
        for stmt in (
            "Vera was named Lark",
            "The porter was named Vera",
            "The clerk is Vera",
            "The porter is not Vera",
        ):
            inv_state.advance(stmt)
            for grp in inv_state._groups:
                self.assertFalse(grp["core"] & grp["assigned"])
                self.assertFalse(grp["core"] & grp["retired"])
                self.assertFalse(grp["assigned"] & grp["retired"])
                self.assertLessEqual(set(grp["assigned_by"]), grp["assigned"])
                self.assertLessEqual(set(grp["retired_by"]), grp["retired"])
        # Score 8: same-owner alias/retired bridge denials, ambiguous shared-alias target equations,
        # partial multi-owner alias denials, and direct invariant/resolution edge cases.
        for score8_ctx, live_name in (
            (
                "The guard was named Finch. The guard was also called Wren. The clerk is Wren. "
                "Finch is not Wren. The clerk was renamed Sable. The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The guard was also called Wren. The clerk is Wren. "
                "Wren is not Finch. The clerk was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The guard was named Finch. The guard was also called Wren. The clerk is Wren. "
                "Finch is Wren's sister. The clerk was renamed Sable. The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk is Finch. The guard was renamed Wren. "
                "Wren is not Finch. The clerk was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The guard was named Finch. The clerk is Finch. The guard was renamed Wren. "
                "Finch is not Wren. The clerk was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The guard was named Finch. The clerk is Finch. The guard was renamed Wren. "
                "Wren is Finch's sister. The clerk was renamed Sable. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The guard was named Finch. The clerk is Finch. The guard was also called Lark. "
                "The guard was renamed Wren. Lark is not Finch. The clerk was renamed Sable. "
                "The next question comes from the guard.",
                "Wren",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. The steward is Finch. "
                "The guard was renamed Sable. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. The steward is Finch. "
                "The clerk was renamed Sable. The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. Finch is the steward. "
                "The guard was renamed Sable. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. Vera is Finch. "
                "The guard was renamed Sable. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. The guard was renamed Sable. "
                "The next question comes from Finch.",
                "The clerk",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The guard was renamed Lark. The guard is not Finch. "
                "The clerk was renamed Sable. The next question comes from the guard.",
                "Lark",
            ),
            (
                "The guard was named Finch. The guard was also called Lark. The clerk was named Wren. "
                "The guard is Wren. The clerk was also called Finch. Lark is not Finch. "
                "The clerk was renamed Sable. The next question comes from the guard.",
                "Lark",
            ),
            (
                "The guard was named Finch. The guard was also called Lark. The clerk was named Wren. "
                "The guard is Wren. The clerk was also called Finch. Finch is not Lark. "
                "The clerk was renamed Sable. The next question comes from the guard.",
                "Lark",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The guard was renamed Lark. Lark is not Finch. "
                "The clerk was renamed Sable. The next question comes from the guard.",
                "Lark",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The guard was renamed Lark. Finch is not Lark. "
                "The clerk was renamed Sable. The next question comes from the guard.",
                "Lark",
            ),
        ):
            self._assert_sibling_reading(score8_ctx, "Sable asked.", "conflict")
            self._assert_sibling_reading(score8_ctx, f"{live_name} asked.", "live")
        for score8_conflict_ctx, target_name in (
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The guard is not Finch. The clerk was renamed Sable. "
                "The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The steward is Finch. The guard is not Finch. "
                "The steward was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The steward is Finch. The guard was renamed Lark. "
                "The guard is not Finch. The steward was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The guard was also called Lark. The clerk was named Wren. "
                "The guard is Wren. The clerk was also called Finch. The steward is Finch. "
                "Lark is not Finch. The steward was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The steward is Finch. The guard was also called Lark. "
                "The clerk was named Wren. The guard is Wren. The clerk was also called Finch. "
                "Finch is not Lark. The steward was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The steward is Finch. The guard was renamed Lark. "
                "Lark is not Finch. The steward was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The steward is Finch. The clerk was named Wren. "
                "The guard is Wren. The clerk was also called Finch. The guard was renamed Lark. "
                "Finch is not Lark. The steward was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "Alden is the warden. Alden was named Finch. The warden was also called Finch. "
                "Finch is Alden. That is not true. Alden was renamed Sable. The next question comes from the warden.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. The steward is Finch. "
                "The steward was renamed Sable. The next question comes from the steward.",
                "Finch",
            ),
        ):
            self._assert_sibling_reading(score8_conflict_ctx, f"{target_name} asked.", "conflict")
        for score8_live_ctx, live_name in (
            (
                "The guard was named Finch. The guard was renamed Wren. The porter is Wren. "
                "Wren is not Finch. The porter was renamed Sable. The next question comes from the guard.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. The steward is Finch. "
                "The guard was renamed Sable. The next question comes from the steward.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Finch. The steward is Finch. "
                "The steward was renamed Sable. The next question comes from the steward.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The guard is not Finch. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The steward is Finch. The guard is not Finch. "
                "The steward was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
            (
                "The guard was named Finch. The guard was also called Lark. The clerk was named Wren. "
                "The guard is Wren. The clerk was also called Finch. Lark is not Finch. "
                "The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The guard was named Finch. The guard was also called Lark. The clerk was named Wren. "
                "The guard is Wren. The clerk was also called Finch. Finch is not Lark. "
                "The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The porter was named Vera. Vera was named Lark. The clerk is Vera. "
                "The porter is not Vera. Vera was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also called Finch. The steward is Finch. The guard was renamed Lark. "
                "The guard is not Finch. The steward was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
            (
                "The porter Finch waited. The guard was named Finch. The clerk is Finch. "
                "The guard was renamed Wren. The porter Finch is not Finch. The clerk was renamed Sable. "
                "The next question comes from the guard.",
                "Sable",
            ),
        ):
            self._assert_sibling_reading(score8_live_ctx, f"{live_name} asked.", "live")
        # Direct invariant checks for core/retired/assigned_by disjointness and retired/appositive resolution.
        for inv_stmts in (
            ("The porter was named Finch", "Vera was named Lark", "The porter was also called Vera", "The clerk is Vera"),
            ("The porter was named Vera", "The porter was renamed Wren", "Vera was named Lark", "The porter is Vera"),
            ("Vera is the guard", "The porter was named Vera", "The porter was renamed Wren", "The porter is the guard"),
            ("The porter is Rowan", "The porter was named Rowan"),
        ):
            chk_state = rsp._PassageIdentityState()
            for stmt in inv_stmts:
                chk_state.advance(stmt)
                expected_assigned = {}
                for cgid, grp in enumerate(chk_state._groups):
                    self.assertFalse(grp["core"] & grp["assigned"])
                    self.assertFalse(grp["core"] & grp["retired"])
                    self.assertFalse(grp["assigned"] & grp["retired"])
                    self.assertLessEqual(set(grp["assigned_by"]), grp["assigned"])
                    self.assertLessEqual(set(grp["retired_by"]), grp["retired"])
                    for lbl in grp["assigned"]:
                        expected_assigned.setdefault(lbl, set()).add(cgid)
                actual_assigned = {k: v for k, v in chk_state._assigned_to_groups.items() if v}
                self.assertEqual(expected_assigned, actual_assigned)
        ret_res_state = rsp._PassageIdentityState([
            "The porter Vera waited",
            "The porter Vera is the clerk",
            "The porter Vera is not Vera",
            "The clerk was named Vera",
        ])
        clerk_gid = next(iter(ret_res_state._find_groups_for_label("the clerk")))
        self.assertEqual("vera", ret_res_state._resolve_group_label(clerk_gid, "vera"))
        ret_res_state.advance("The clerk was renamed Wren")
        self.assertEqual("vera", ret_res_state._resolve_group_label(clerk_gid, "vera", include_retired=True))
        inc_appos_state = rsp._PassageIdentityState()
        for stmt in ("Vera is the guard", "The porter was named Vera", "The porter Vera waited", "The clerk is the porter Vera"):
            inc_appos_state.advance(stmt)
        self.assertTrue(
            any({"the clerk", "the porter vera", "vera"} <= grp["core"] for grp in inc_appos_state._groups)
        )
        # Differential safety: retracting a secondary owner's shared-alias addition preserves the prior owner's
        # ownership, and retracting an unrelated equation does not retract an already-equated pair that survives.
        retract_also_base = (
            "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
            "The clerk was also called Finch. That is not true."
        )
        self._assert_sibling_reading(
            f"{retract_also_base} The next question comes from the guard.", "Finch asked.", "live",
        )
        self._assert_sibling_reading(
            f"{retract_also_base} The clerk is not the guard. The next question comes from the guard.",
            "Finch asked.",
            "live",
        )
        self._assert_sibling_reading(
            f"{retract_also_base} The clerk is not the guard. The next question comes from the clerk.",
            "Finch asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            f"{retract_also_base} The clerk is not the guard. Finch was renamed Sable. "
            "The next question comes from the clerk.",
            "Sable asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            f"{retract_also_base} The clerk is not the guard. Finch was renamed Sable. "
            "The next question comes from the guard.",
            "Sable asked.",
            "live",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The guard was also called Finch. That is not true. "
            "The next question comes from the guard.",
            "Finch asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The guard was also called Finch. That is not true. "
            "The clerk is the guard. Finch was renamed Sable. The next question comes from the clerk.",
            "Sable asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The guard is known as Finch. That is not true. "
            "The clerk is the guard. Finch was renamed Sable. The next question comes from the clerk.",
            "Sable asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The clerk is the guard. The clerk was renamed Sable. "
            "The next question comes from the guard.",
            "Finch asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
            "The clerk is known as Finch. That is not true. The clerk is not the guard. "
            "The next question comes from the guard.",
            "Finch asked.",
            "live",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
            "The clerk is known as Finch. That is not true. The clerk is not the guard. "
            "The next question comes from the clerk.",
            "Finch asked.",
            "conflict",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
            "The guard is the clerk. That is not true. The next question comes from the clerk.",
            "Wren asked.",
            "live",
        )
        self._assert_sibling_reading(
            "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
            "The clerk was also called Finch. Wren is the guard. Wren is Finch. That is not true. "
            "The next question comes from the guard.",
            "Finch asked.",
            "live",
        )
        # Score 9: direct-first matching over reversed/multi-pair equations, foreign-only scope
        # cancellation, indirect naming promotion, and `was also named` secondary-owner retraction.
        for score9_conflict_ctx, target_name in (
            (
                "The guard was named Finch. Finch is the guard. That is not true. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The guard is Finch. That is not true. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The guard was also named Finch. That is not true. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The guard was also named Finch. That is not true. "
                "The clerk is the guard. Finch was renamed Sable. The next question comes from the clerk.",
                "Sable",
            ),
            (
                "The porter Vera was named Finch. Vera is Finch. That is not true. "
                "The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "The porter Vera was named Finch. Vera was also called Finch. That is not true. "
                "The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "The porter Vera was named Finch. Vera was also named Finch. That is not true. "
                "The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "The porter Vera was named Finch. Vera is known as Finch. That is not true. "
                "The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "The porter Vera was named Finch. The clerk is the porter Vera. Vera is Finch. "
                "That is not true. The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "The porter Vera waited. Vera is Wren. Vera was named Lark. "
                "The next question comes from the porter Vera.",
                "Wren",
            ),
            (
                "Our team is the west team. The clerk is Lark. Only on the east team, Lark is the clerk. "
                "The next question comes from the clerk.",
                "Lark",
            ),
            (
                "Our team is the west team. Lark is the steward. Only on the east team, Lark is the steward. "
                "The next question comes from the steward.",
                "Lark",
            ),
            (
                "Our team is the west team. The guard was named Finch. Only on the east team, Finch is the guard. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "Our team is the west team. The guard was named Finch. Finch is the guard only on the east team. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "Our team is the west team. The porter Vera was named Finch. "
                "Only on the east team, Vera is Finch. The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "Our team is the west team. The steward is the guard. The steward was named Wren. "
                "Only on the east team, the steward was named Wren. The next question comes from the guard.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the guard. The steward was named Wren. "
                "Only on the east team, the steward is Wren. The next question comes from the guard.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the guard. The steward was named Wren. "
                "Only on the east team, Wren is the steward. The next question comes from the guard.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the guard. The steward was also called Wren. "
                "Only on the east team, the steward is Wren. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The steward is the guard. The steward was named Wren. The steward is Wren. "
                "That is not true. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The steward is the guard. The steward was also called Wren. The steward is Wren. "
                "That is not true. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The steward is the guard. The steward is known as Wren. Wren is the steward. "
                "That is not true. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The clerk is the guard. The guard is known as Wren. The guard was named Wren. "
                "The guard was named Lark. The next question comes from the clerk.",
                "Wren",
            ),
            (
                "The clerk is the steward. The steward is the guard. The guard is known as Wren. "
                "The steward was named Wren. The steward was named Lark. The next question comes from the clerk.",
                "Wren",
            ),
            (
                "The guard is Finch. The clerk is the guard. The clerk was named Finch. "
                "The clerk was named Lark. The next question comes from the guard.",
                "Finch",
            ),
            (
                "The steward is the guard. The steward was named Wren. The steward is Wren. "
                "The steward was named Lark. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The guard is Finch. The clerk is the guard. The clerk is not the guard. "
                "The warden is the guard. The warden is Finch. The warden was renamed Sable. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also named Finch. That is not true. The clerk is not the guard. "
                "The next question comes from the clerk.",
                "Finch",
            ),
        ):
            self._assert_sibling_reading(score9_conflict_ctx, f"{target_name} asked.", "conflict")
        for score9_live_ctx, live_name in (
            (
                "The guard was named Finch. The clerk was named Wren. The guard is Wren. "
                "The clerk was also named Finch. That is not true. The clerk is not the guard. "
                "The next question comes from the guard.",
                "Finch",
            ),
            (
                "The clerk is the guard. The guard was named Finch. The clerk was also called Finch. "
                "That is not true. The next question comes from the guard.",
                "Finch",
            ),
            (
                "Our team is the west team. The guard was named Finch. The clerk was named Wren. "
                "The guard is Wren. Only on the east team, the guard is the clerk. "
                "The next question comes from the clerk.",
                "Wren",
            ),
            (
                "Our team is the west team. The guard is Finch. The clerk is the guard. "
                "Only on the east team, the clerk was named Finch. The clerk was named Lark. "
                "The next question comes from the guard.",
                "Finch",
            ),
        ):
            self._assert_sibling_reading(score9_live_ctx, f"{live_name} asked.", "live")
        # Score 10: resolved pronoun-subject equations, canonicalized unique-appositive provenance,
        # and first-indirect-pair precedence.
        for score10_conflict_ctx, target_name in (
            (
                "The juror was named “Wren”. We play for the home team. The juror was the only woman present. "
                "She is “Wren” only on the visiting team. The next question comes from the juror.",
                "Wren",
            ),
            (
                "The juror was named “Wren”. The juror was the only woman present. She is “Wren”. "
                "That is not true. The next question comes from the juror.",
                "Wren",
            ),
            (
                "The juror was named “Wren”. We play for the home team. The juror was the only woman present. "
                "Only on the visiting team, she is known as “Wren”. The next question comes from the juror.",
                "Wren",
            ),
            (
                "The juror was named “Wren”. We play for the home team. The juror was the only woman present. "
                "Only on the visiting team, she was also called “Wren”. The next question comes from the juror.",
                "Wren",
            ),
            (
                "We play for the home team. The steward is the juror. The steward was the only woman present. "
                "She is known as “Wren”. Only on the visiting team, the steward is “Wren”. "
                "The next question comes from the juror.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is Wren. The steward is the only man here. "
                "Only on the east team, he is Wren. The next question comes from the steward.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the guard. The steward is the only man here. "
                "He is Wren. Only on the east team, the steward is Wren. The next question comes from the guard.",
                "Wren",
            ),
            (
                "The steward is the guard. The steward was named Wren. The steward is the only man here. "
                "He is Wren. That is not true. The next question comes from the guard.",
                "Wren",
            ),
            (
                "Vera raised her hand. Vera was renamed Finch. She is Finch. That is not true. "
                "The next question comes from Vera.",
                "Finch",
            ),
            (
                "Our team is the west team. Vera raised her hand. Vera was renamed Finch. "
                "Only on the east team, she is Finch. The next question comes from Vera.",
                "Finch",
            ),
            (
                "Our team is the west team. Vera is the porter. Vera raised her hand. She is known as Finch. "
                "Only on the east team, Vera is Finch. The next question comes from the porter.",
                "Finch",
            ),
            (
                "Our team is the west team. The clerk is the porter Vera. The porter Vera was named Finch. "
                "Only on the east team, Vera is Finch. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The clerk is the porter Vera. The porter Vera was named Finch. Vera is Finch. "
                "That is not true. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "Our team is the west team. The clerk is the porter Vera. Vera was named Finch. "
                "Only on the east team, the porter Vera is Finch. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "Our team is the west team. The porter Vera was named Finch. Vera was the only woman present. "
                "Only on the east team, she is Finch. The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "Our team is the west team. The clerk is the porter Vera. The porter Vera was named Finch. "
                "Vera was the only woman present. Only on the east team, she is Finch. "
                "The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The clerk is the porter Vera. The clerk is Wren. The porter Vera was named Lark. "
                "The next question comes from the porter Vera.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the juror. The steward was named Wren. "
                "The juror was the only woman present. Only on the east team, she is Wren. "
                "The next question comes from the juror.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the guard. The steward was named Wren. "
                "Only on the east team, the guard was named Wren. The next question comes from the guard.",
                "Wren",
            ),
            (
                "Our team is the west team. The steward is the porter Vera. The clerk Finch waited. "
                "The steward is Finch. Only on the east team, the steward is the clerk Finch. "
                "The next question comes from the porter Vera.",
                "Finch",
            ),
        ):
            self._assert_sibling_reading(score10_conflict_ctx, f"{target_name} asked.", "conflict")
        for score10_live_ctx, live_name in (
            (
                "The juror was named “Wren”. We play for the home team. The juror was the only woman present. "
                "The next question comes from the juror.",
                "Wren",
            ),
            (
                "We play for the home team. The steward is the juror. The steward was the only woman present. "
                "She is known as “Wren”. The next question comes from the juror.",
                "Wren",
            ),
            (
                "Our team is the west team. The clerk is the porter Vera. The porter Vera was named Finch. "
                "The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The clerk is the porter Vera. The clerk was named Finch. Vera was also called Finch. "
                "That is not true. The next question comes from the clerk.",
                "Finch",
            ),
            (
                "The porter Vera was named Finch. The clerk is the porter Vera. The clerk was also called Finch. "
                "That is not true. The next question comes from the porter Vera.",
                "Finch",
            ),
            (
                "Vera raised her hand. Vera was renamed Finch. The next question comes from Vera.",
                "Finch",
            ),
        ):
            self._assert_sibling_reading(score10_live_ctx, f"{live_name} asked.", "live")
        retract_appositive_rename = (
            "The porter Vera was named Finch. The clerk is Vera. That is not true. "
            "Vera was renamed Wren. The next question comes from the porter Vera."
        )
        self._assert_sibling_reading(retract_appositive_rename, "Wren asked.", "live")
        self._assert_sibling_reading(retract_appositive_rename, "Finch asked.", "conflict")

        # Kinship denials sever merged pairs locally while preserving unmerged equations and foreign scope.
        for rel_denial in ("Vera is the porter's sister.", "The porter is Vera's sister."):
            rel_ctx = (
                f"The porter was named Finch. Vera is the porter. {rel_denial} "
                "The next question comes from Vera."
            )
            self._assert_sibling_reading(rel_ctx, "Finch asked.", "conflict")
        rel_porter_kept = (
            "The porter was named Finch. Vera is the porter. Vera is the porter's sister. "
            "The next question comes from the porter."
        )
        rel_foreign = (
            "We are on the blue team. The porter was named Finch. Vera is the porter. "
            "On the red team, Vera is the porter's sister. The next question comes from Vera."
        )
        rel_unmerged = "Vera is the porter's sister. The next question comes from the porter's sister."
        rel_post_merge_identity = (
            "The porter was named Finch. Vera is the porter. Vera is the porter's sister. "
            "The next question comes from the porter's sister."
        )
        rel_non_human = (
            "The porter was named Finch. Vera is the porter. Vera is the porter's shadow. "
            "The next question comes from Vera."
        )
        self._assert_sibling_reading(rel_porter_kept, "Finch asked.", "live")
        self._assert_sibling_reading(rel_foreign, "Finch asked.", "live")
        self._assert_sibling_reading(rel_unmerged, "Vera asked.", "live")
        self._assert_sibling_reading(rel_post_merge_identity, "Vera asked.", "live")
        self._assert_sibling_reading(rel_post_merge_identity, "Finch asked.", "conflict")
        self._assert_sibling_reading(rel_non_human, "Finch asked.", "live")
        self.assertTrue(
            rsp._has_role_identity_pairs(
                ["The porter was named Finch", "Vera is the porter", "The porter is Vera's sister"],
                [("vera's sister", "finch")],
            )
        )
        self.assertFalse(
            rsp._has_role_identity_pairs(
                ["The porter was named Finch", "Vera is the porter", "The porter is Vera's sister"],
                [("vera", "finch")],
            )
        )

        # Plural focus denials (two-sentence, colon continuation, and role-pair descriptions) sever merged pairs.
        for plural_ctx in (
            "The porter was named Finch. Vera is the porter. Vera and the porter spoke. "
            "They are two different people. The next question comes from Vera.",
            "The porter was named Finch. Vera is the porter. Vera and the porter spoke: "
            "they are not the same person. The next question comes from Vera.",
            "The night porter is the day porter. The night porter was named Finch. The two porters spoke. "
            "They are two different people. The next question comes from the day porter.",
            "The night porter is the day porter. The night porter was named Finch. "
            "Both porters are two different people. The next question comes from the day porter.",
        ):
            self._assert_sibling_reading(plural_ctx, "Finch asked.", "conflict")
        plural_direct_after_merge = (
            "The porter was named Finch. Vera is the porter. They are two different people. "
            "Finch was renamed Wren. The next question comes from Vera."
        )
        plural_distractor = (
            "The porter was named Finch. Vera is the porter. Vera and the porter spoke. "
            "Clara met two guards. They are two different people. The next question comes from Vera."
        )
        self._assert_sibling_reading(plural_direct_after_merge, "Wren asked.", "conflict")
        self._assert_sibling_reading(plural_distractor, "Finch asked.", "live")

        # Non-edge 3-way denial, assigned-alias denial, and appositive-seeded sever preserve exact ownership.
        nonedge_3way = (
            "The clerk is the porter. Vera is the porter. Vera was named Finch. "
            "The clerk is not Vera. The next question comes from the clerk."
        )
        assigned_denial = (
            "The porter was named Finch. Vera is the porter. Vera is not Finch. "
            "The next question comes from the porter."
        )
        appositive_sever_clerk = (
            "The porter Vera was named Finch. Vera is the clerk. Vera is not the clerk. "
            "The next question comes from the clerk."
        )
        appositive_sever_porter = (
            "The porter Vera was named Finch. Vera is the clerk. Vera is not the clerk. "
            "The next question comes from the porter Vera."
        )
        self._assert_sibling_reading(nonedge_3way, "Finch asked.", "conflict")
        self._assert_sibling_reading(assigned_denial, "Finch asked.", "conflict")
        self._assert_sibling_reading(appositive_sever_clerk, "Finch asked.", "conflict")
        self._assert_sibling_reading(appositive_sever_porter, "Finch asked.", "live")
        self.assertTrue(
            rsp._has_role_identity_pairs(
                ["The porter Vera was named Finch", "Vera is the clerk", "Vera is not the clerk"],
                [("vera", "finch")],
            )
        )

    def test_bystander_blocks_proximity_pronoun_while_direct_evidence_still_binds(self):
        # Bystander Nils present before bare proximity continuation "He nodded." -> ambiguous (conflict).
        bystander_prox = (
            "Nils stood by the door. Soren sat. He nodded. "
            "The next question comes from Soren."
        )
        self._assert_sibling_reading(bystander_prox, "he asked.", "conflict")
        self._assert_recovery_pair(bystander_prox, "he asked.", False)

        # Direct possessive gesture binds Soren despite bystander Nils.
        bystander_direct = (
            "Nils stood by the door. Soren raised his hand. "
            "The next question comes from Soren."
        )
        self._assert_sibling_reading(bystander_direct, "he asked.", "live")
        self._assert_recovery_pair(bystander_direct, "he asked.", True)

        # Direct exclusion of bystander Nils via explicit object ("He nodded to Nils.") still binds Soren.
        bystander_object = (
            "Nils stood by the door. Soren sat. He nodded to Nils. "
            "The next question comes from Soren."
        )
        self._assert_sibling_reading(bystander_object, "he asked.", "live")

        # Bystander proven to be a different pronoun ("Nora was the only woman...") does not block "he".
        distinct_gender_bystander = (
            "Nora was the only woman in the room. Soren sat. He nodded. "
            "The next question comes from Soren."
        )
        self._assert_sibling_reading(distinct_gender_bystander, "he asked.", "live")

        # Dropping a dream-framed sentence must not fabricate pronoun adjacency across non-adjacent sentences.
        dream_gap = (
            "Nils sat. In a dream, the radio spoke. She nodded. "
            "The next question comes from Nils."
        )
        self._assert_sibling_reading(dream_gap, "he asked.", "live")

    def test_restarted_bound_device_vs_second_playback_device(self):
        # A second radio introduced and starting via "It started playing." does NOT resurrect muted gallery radio.
        second_starts = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat in the lobby. It started playing."
        )
        self._assert_sibling_reading(second_starts, "Vera asked.", "cleared")
        self._assert_recovery_pair(second_starts, "Vera asked.", True)

        # Bound gallery radio explicitly starting playing DOES resurrect playback -> conflict.
        bound_restarts = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat in the lobby. The gallery radio started playing."
        )
        self._assert_sibling_reading(bound_restarts, "Vera asked.", "conflict")
        self._assert_recovery_pair(bound_restarts, "Vera asked.", False)

        # Bound gallery radio hummed then "It started playing." -> conflict.
        bound_hum_restarts = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat in the lobby. The gallery radio hummed. It started playing."
        )
        self._assert_sibling_reading(bound_hum_restarts, "Vera asked.", "conflict")

        # Second radio in the lobby starting again vs gallery radio starting again.
        rival_lobby = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio stayed in the lobby. The radio in the lobby started playing again."
        )
        bound_gallery = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio stayed in the lobby. The radio in the gallery started playing again."
        )
        self._assert_sibling_reading(rival_lobby, "Vera asked.", "cleared")
        self._assert_sibling_reading(bound_gallery, "Vera asked.", "conflict")

        # When the rival introduction also names or references the bound device, "It" stays ambiguous (conflict).
        for ambig_rival in (
            "A second radio sat beside the gallery radio.",
            "A second radio sat beside the radio.",
            "A second radio sat beside the old gallery radio.",
            "A second radio sat beside the very old brass gallery radio.",
            "A second radio sat beside the very old muted radio.",
            "A second radio sat beside the muted radio.",
            "A second radio sat beside the first radio.",
            "A second radio sat beside it.",
            "A second radio stood near it.",
            "A second radio sat on top of it.",
            "A second radio was wired to it.",
        ):
            same_sentence_ambiguous = (
                "The next question comes from the gallery radio. The gallery radio was muted. "
                f"{ambig_rival} It started playing."
            )
            self._assert_sibling_reading(same_sentence_ambiguous, "Vera asked.", "conflict")
        for recovery_rival in (
            "A second radio sat beside the gallery radio.",
            "A second radio sat beside it.",
        ):
            self._assert_recovery_pair(
                "The next question comes from the gallery radio. The gallery radio was muted. "
                f"{recovery_rival} It started playing.",
                "Vera asked.",
                False,
            )
        # Distinct third room or weather "it" keeps the rival introduction cleared.
        third_room_rival = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat beside the cellar radio. It started playing."
        )
        weather_it_rival = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat in the lobby while it rained. It started playing."
        )
        distinct_mod_rival = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat beside the dusty second radio. It started playing."
        )
        dust_on_it_rival = (
            "The next question comes from the gallery radio. The gallery radio was muted. "
            "A second radio sat in the lobby with dust on it. It started playing."
        )
        self._assert_sibling_reading(third_room_rival, "Vera asked.", "cleared")
        self._assert_sibling_reading(weather_it_rival, "Vera asked.", "cleared")
        self._assert_sibling_reading(distinct_mod_rival, "Vera asked.", "cleared")
        self._assert_sibling_reading(dust_on_it_rival, "Vera asked.", "cleared")

        # Possessive bound devices stay ambiguous on matching owner/pronoun mentions and clear distinct owners.
        for poss_ambig in (
            "A second radio sat beside Vera's radio.",
            "A second radio sat beside Vera’s radio.",
            "A second radio touched Vera's radio.",
            "Another radio touched Vera's radio.",
            "A second radio sat beside Vera's old radio.",
            "A second radio sat on a shelf beside Vera's radio.",
            "A second radio sat beside her radio.",
        ):
            poss_ctx = (
                "The next question comes from Vera's radio. Vera's radio was muted. "
                f"{poss_ambig} It started playing."
            )
            self._assert_sibling_reading(poss_ctx, "Clara asked.", "conflict")
        for poss_cleared in (
            "The next question comes from Vera's radio. Vera's radio was muted. "
            "A second radio sat beside Clara's radio. It started playing.",
            "The next question comes from Vera's gallery radio. Vera's gallery radio was muted. "
            "A second radio sat beside Vera's cellar radio. It started playing.",
            "The next question comes from Vera's radio. Vera's radio was muted. "
            "A second radio sat beside Vera's second radio. It started playing.",
            "The next question comes from Vera's radio. Vera's radio was muted. "
            "A second radio sat beside her dusty second radio. It started playing.",
        ):
            self._assert_sibling_reading(poss_cleared, "Nora asked.", "cleared")

    def test_retracted_dream_rename_never_authorizes_reply(self):
        retracted = (
            "The porter Vera was named Finch. In a dream, Vera was renamed Wren. None of it happened. "
            "The next question comes from the porter Vera."
        )
        self._assert_sibling_reading(retracted, "Finch asked.", "live")
        self._assert_sibling_reading(retracted, "Wren asked.", "conflict")

        # Retraction of a plain (non-dream) rename also discards the retracted rename.
        plain_retracted = (
            "The porter Vera was named Finch. Vera was renamed Wren. None of it happened. "
            "The next question comes from the porter Vera."
        )
        self._assert_sibling_reading(plain_retracted, "Finch asked.", "live")
        self._assert_sibling_reading(plain_retracted, "Wren asked.", "conflict")

    def test_shared_state_asgi_recovery_preserves_tokens_on_refusal_and_rotates_on_save(self):
        from pathlib import Path
        from tests import test_recovery_validation_matrix as rvm

        question = "Who put 「the silver compass」 under the stairs?"
        cases = (
            (
                "superseded_refused",
                "Vera is the porter. The porter was named Finch. Vera was renamed Wren.",
                "The next question comes from the porter.",
                "Finch asked.",
                False,
            ),
            (
                "current_accepted",
                "Vera is the porter. The porter was named Finch. Vera was renamed Wren.",
                "The next question comes from the porter.",
                "Wren asked.",
                True,
            ),
            (
                "second_device_accepted",
                "The next question comes from the gallery radio. The gallery radio was muted.",
                "A second radio sat in the lobby. It started playing.",
                "Vera asked.",
                True,
            ),
            (
                "bound_restart_refused",
                "The next question comes from the gallery radio. The gallery radio was muted.",
                "A second radio sat in the lobby. The gallery radio started playing.",
                "Vera asked.",
                False,
            ),
        )
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for label, first, second, tail, allowed in cases:
                lead = f"{first}\n\n***\n\n{second}"
                source = f"{outer}{lead}{close} {sibling}{question}{end} {tail}"
                exact = [
                    {"type": "SPOKEN", "text": lead},
                    {"type": "SPOKEN", "text": question},
                    {"type": "NARRATOR", "text": tail},
                ]
                split = [
                    {"type": "SPOKEN", "text": first},
                    {"type": "SPOKEN", "text": "***"},
                    {"type": "SPOKEN", "text": second},
                    *exact[1:],
                ]
                for row_kind, rows in (("exact", exact), ("split", split)):
                    with self.subTest(outer=outer, label=label, row_kind=row_kind):
                        harness = rvm._Harness(
                            {}, config=rvm._config(force_segment_llm=True), source_text=source
                        )
                        try:
                            harness.script_path.write_text(
                                json.dumps([{"type": "NARRATOR", "text": "Prior draft."}]),
                                encoding="utf-8",
                            )
                            command, *_ = harness.admit()
                            self.assertEqual(
                                1,
                                harness.worker(
                                    command,
                                    rvm._factory(rvm._payloads(), fail=("segment",)),
                                    policy="fail",
                                ),
                            )
                            paths = {k: Path(p) for k, p in harness.artifact_paths().items()}
                            before_bytes = {k: p.read_bytes() for k, p in paths.items()}
                            before_cp = json.loads(before_bytes["checkpoint"])
                            before_token = rvm.script.get_script_recovery_token(before_cp)
                            response = harness.api(
                                "post",
                                "/api/generate_script/inject",
                                {"chunk": before_cp["failed"]["chunk"], "entries": rows},
                            )
                            after_bytes = {k: p.read_bytes() for k, p in paths.items()}
                            after_cp = json.loads(after_bytes["checkpoint"])
                            after_token = rvm.script.get_script_recovery_token(after_cp)
                            if not allowed:
                                self.assertEqual(422, response.status_code, response.text)
                                self.assertEqual(before_bytes, after_bytes)
                                self.assertEqual(before_token, after_token)
                            else:
                                self.assertEqual(200, response.status_code, response.text)
                                self.assertEqual(rows, after_cp["segmented"])
                                self.assertNotEqual(before_token, after_token)
                                self.assertEqual(
                                    ["checkpoint", "manifest"],
                                    sorted(k for k in after_bytes if after_bytes[k] != before_bytes[k]),
                                )
                        finally:
                            harness.close()


class LanePropertyTests(unittest.TestCase):
    def test_property_tests_use_the_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item, name)

    @given(
        channel=st.sampled_from(("foreign_phrase", "spell_chant", "dream_void", "diary")),
        left_part=st.sampled_from(("Ignis lumen", "Aether wind", "Vaelor hold")),
        right_part=st.sampled_from(("arde now!", "wake fast!", "stay still!")),
    )
    @example(channel="spell_chant", left_part="Ignis lumen", right_part="arde now!")
    @example(channel="diary", left_part="Aether wind", right_part="stay still!")
    @example(channel="dream_void", left_part="Vaelor hold", right_part="wake fast!")
    @example(channel="foreign_phrase", left_part="Ignis lumen", right_part="arde now!")
    def test_non_breaking_spans_preserve_metadata_and_forbid_interior_splits(self, channel, left_part, right_part):
        anchors = "\n\n".join(f'“Anchor {i}.”' for i in range(6)) + "\n\n"
        body = f"{left_part}, {right_part}"
        if channel == "foreign_phrase":
            lead = "He murmured in Latin,"
            snippet = f"{lead} “{body}”"
        elif channel == "spell_chant":
            lead = "Mira chanted,"
            snippet = f"{lead} “{body}”"
        elif channel == "dream_void":
            lead = "Inside the dream-space:"
            snippet = f"{lead}\n“{body}”"
        else:
            lead = "The diary read:"
            snippet = f"{lead} “{body}”"
        source = anchors + snippet
        found = [span for span in ds.get_non_breaking_spans(source, "paired_quotes") if span.channel == channel]
        self.assertTrue(found, f"expected {channel} span in {snippet!r}")
        for span in found:
            self.assertTrue(0 <= span.start < span.end <= len(source))
        entries = [{"speaker": "NARRATOR", "text": lead}, {"speaker": "MIRA", "text": body}]
        mapped = ds.mark_entries(entries, source, "paired_quotes")
        self.assertEqual(channel, mapped[1].get("dialogue_channel"))
        self.assertIs(True, mapped[1].get("spoken"))
        span = mapped[1]["source_span"]
        with self.assertRaises(ds.SourceSpanError) as ctx:
            ds.get_source_span_fragments(source, body, span, [f"{left_part},", right_part])
        self.assertEqual("non_breaking_span_split", ctx.exception.reason_code)

    @given(
        person=st.sampled_from(("Vera", "Clara", "Mina")),
        role=st.sampled_from(("porter", "curator", "warden")),
        old_alias=st.sampled_from(("Finch", "Alden", "Sable")),
        new_alias=st.sampled_from(("Wren", "Lark", "Rowan")),
        room_a=st.sampled_from(("gallery", "vestibule", "foyer")),
        room_b=st.sampled_from(("lobby", "cellar", "library")),
    )
    @example(person="Vera", role="porter", old_alias="Finch", new_alias="Wren", room_a="gallery", room_b="lobby")
    def test_superseded_alias_always_refuses_and_second_device_never_resurrects_muted_bound(
        self, person, role, old_alias, new_alias, room_a, room_b
    ):
        if room_a == room_b:
            return
        ctx = (
            f"{person} is the {role}. The {role} was named {old_alias}. "
            f"{person} was renamed {new_alias}. The next question comes from the {role}."
        )
        self.assertEqual("conflict", rq._get_sibling_source_kind(ctx, f"{old_alias} asked."))
        self.assertEqual("live", rq._get_sibling_source_kind(ctx, f"{new_alias} asked."))

        dev_second = (
            f"The next question comes from the {room_a} radio. The {room_a} radio was muted. "
            f"A second radio sat in the {room_b}. It started playing."
        )
        dev_bound = (
            f"The next question comes from the {room_a} radio. The {room_a} radio was muted. "
            f"A second radio sat in the {room_b}. The {room_a} radio started playing."
        )
        self.assertEqual("cleared", rq._get_sibling_source_kind(dev_second, f"{person} asked."))
        self.assertEqual("conflict", rq._get_sibling_source_kind(dev_bound, f"{person} asked."))


if __name__ == "__main__":
    unittest.main()
