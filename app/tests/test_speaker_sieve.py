"""Synthetic Pass 2 windows, with the actual request builder and validator."""
import contextlib
import io
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from tests import hypothesis_profile  # noqa: F401
from hypothesis import example, given, strategies as st

import attribution_prompt_variants as prompts
import three_pass_generate as tp
from generate_script import LLMGenParams
from tests.test_pass_boundary_retry_regressions import client_for
from tests.test_three_pass_generate import _load_orchestration_fixture_cast


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def narration(text):
    return {"type": "NARRATOR", "text": text}


def answer(*speakers):
    return [{"n": i, "speaker": name} for i, name in enumerate(speakers)]


SOURCE = '“Run,” Mara said. “Take the lantern.”'
BATCH = [spoken("Run,"), narration("Mara said."), spoken("Take the lantern.")]
PARAMS = LLMGenParams(max_tokens=800, structured_output="off", attribute_user_prompt_template="{batch}")


class SpeakerSieveTests(unittest.TestCase):
    def attribute(self, rows, source, replies, roster=("MARA", "TOM"), **kwargs):
        client, calls = client_for([(reply, "stop") for reply in replies])
        before = deepcopy(rows)
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
            result, confidence = tp.attribute_batch_voted(
                client, "fixture", rows, PARAMS, list(roster), source_text=source,
                max_retries=0, **kwargs)
        self.assertEqual(before, rows)
        self.assertEqual([r["text"] for r in rows], [r["text"] for r in result])
        return result, confidence, calls

    def test_production_run_skips_only_the_speaker_request(self):
        client, calls = client_for([([{"n": i, "instruct": "Calm voice."} for i in range(3)], "stop")])
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
            result = tp.run_three_pass(
                client, "m", SOURCE, LLMGenParams(max_tokens=800, segmentation="auto"),
                chunk_size=6000, cast=_load_orchestration_fixture_cast(("MARA", "TOM")),
                attribute_prompt_variant="michel2_full")
        self.assertEqual([r["text"] for r in BATCH], [r["text"] for r in result])
        self.assertEqual(["MARA", "NARRATOR", "MARA"], [r["speaker"] for r in result])
        self.assertEqual(1, len(calls))
        self.assertIn("instruct", calls[0]["messages"][-1]["content"])

    @given(st.sampled_from(["Mara", "Mira", "Zoë", "Émile", "Jin", "Nia"]),
           st.sampled_from(["said", "whispered", "replied"]), st.booleans(),
           st.sampled_from([('"', '"'), ("“", "”")]))
    @example("Mara", "said", False, ('"', '"'))
    def test_known_tags_and_continuations_need_no_vote(self, name, verb, inverted, quotes):
        left, right = quotes
        tag = f"{verb} {name}" if inverted else f"{name} {verb}"
        source = f"{left}Run,{right} {tag}. {left}Take the lantern.{right}"
        batch = [dict(spoken("Run,"), pause_after=0.5), narration(tag + "."), spoken("Take the lantern.")]
        result, confidence, calls = self.attribute(batch, source, [], roster=[name.upper()], votes=3)
        self.assertEqual([], calls)
        self.assertEqual([name.upper(), "NARRATOR", name.upper()], [r["speaker"] for r in result])
        self.assertEqual(0.5, result[0]["pause_after"])
        self.assertEqual([1.0] * 3, confidence)

    def test_alias_is_canonical_and_provider_remembers_the_complete_turn(self):
        cast = tp.get_cast_from_data([{"name": "Maria Vale", "aliases": ["Mara"]}])
        provider = prompts.make_provider("michel2_full")
        surround = {"before": "", "after": ""}
        result, _, calls = self.attribute(BATCH, SOURCE, [], roster=[], cast=cast,
                                          entries_provider=provider, surround=surround)
        self.assertEqual(["MARIA VALE", "NARRATOR", "MARIA VALE"], [r["speaker"] for r in result])
        self.assertFalse(calls)
        _, body = provider.build_request([spoken("What?")], PARAMS, [], surround=surround)
        self.assertIn('MARIA VALE: "Take the lantern."', body)

    def test_mixed_batch_keeps_context_indexes_metadata_and_real_votes(self):
        batch = [spoken("Wait!"), *BATCH, dict(spoken("Why?"), uid=4)]
        source = 'Tom stood by the fire. “Wait!”\n' + SOURCE + '\n“Why?”'
        good = answer("TOM", "NARRATOR", "TOM")
        context = [{"previous_context": narration("Rain fell.")}, {}, {}, {}, {}]
        result, confidence, calls = self.attribute(
            batch, source, [good[::-1], good, answer("MARA", "NARRATOR", "TOM")],
            votes=3, neighbor_contexts=context)
        self.assertEqual(3, len(calls))
        for call in calls:
            sent = json.loads(call["messages"][-1]["content"])
            self.assertEqual(["Wait!", "Mara said.", "Why?"], [r["text"] for r in sent])
            self.assertEqual([0, 1, 2], [r["n"] for r in sent])
            self.assertEqual(context[0]["previous_context"], sent[0]["previous_context"])
            self.assertEqual(BATCH[0], sent[0]["next_context"])
            self.assertEqual(BATCH[2], sent[2]["previous_context"])
        self.assertEqual(["TOM", "MARA", "NARRATOR", "MARA", "TOM"], [r["speaker"] for r in result])
        self.assertEqual(4, result[4]["uid"])
        self.assertEqual([2 / 3, 1., 1., 1., 1.], confidence)

    def test_keep_marks_only_the_unresolved_position(self):
        sink = []
        batch = [spoken("Run,"), spoken("Why?")]
        result, _, calls = self.attribute(
            batch, '“Run,” Mara said.\n“Why?”', [answer("NARRATOR")],
            on_exhaustion="keep", exhaustion_sink=sink)
        self.assertEqual(1, len(calls))
        self.assertEqual([(1, None)], sink)
        self.assertEqual({"text": "Run,", "speaker": "MARA"}, result[0])
        self.assertIn("attribution_unchecked", result[1])

    def test_two_known_speakers_never_supply_untagged_turns(self):
        rows = [spoken("Run,"), spoken("Stop,"), spoken("I refuse."), spoken("Come back!")]
        source = '“Run,” Mara said.\n“Stop,” Tom replied.\n“I refuse.”\n“Come back!”'
        result, _, calls = self.attribute(rows, source, [answer("TOM", "TOM")])
        self.assertEqual(["MARA", "TOM", "TOM", "TOM"], [r["speaker"] for r in result])
        self.assertEqual(["I refuse.", "Come back!"],
                         [r["text"] for r in json.loads(calls[0]["messages"][-1]["content"])])

    def test_ambiguous_or_incomplete_evidence_stays_with_model(self):
        for source, text, names in [
            ('“Run,” Mara said.', "Run,", []),
            ('“Run,” she said.', "Run,", ["MARA"]),
            ('“Run,” Mara said. “Run,” Tom said.', "Run,", ["MARA", "TOM"]),
            ('“Run,” Mara said.', "Run,", ["MARA VALE", "MARA BELL"]),
            ('“Run,” Mara said.', "Run,", ["MARA VALE"]),
            ('“Run,” said Miss Vale.', "Run,", ["MISS VALE", "LUCY VALE"]),
            ('“Run,” said Mr. Vale.', "Run,", ["MR. VALE"]),
            ('“Run,” Zoë said.', "Run,", ["ZOE"]),
            ('“Run,” Unknown said.', "Run,", ["UNKNOWN"]),
            ('“Run,” Guards said.', "Run,", ["GUARDS"]),
            ('“Run,” Twins said.', "Run,", ["TWINS"]),
            ('“Run,” System said.', "Run,", ["SYSTEM"]),
            ('“Run,”\nMara said.', "Run,", ["MARA"]),
            ('Tom called, “Run,” Mara said.', "Run,", ["MARA", "TOM"]),
            ('“Run,” Mara said.\n“Take the lantern.”', "Take the lantern.", ["MARA"]),
            ('“Will you?” Mara asked. “Yes.”', "Yes.", ["MARA"]),
            ('“Run,” Mara said. “Stop!” Tom cried.', "Stop!", ["MARA"]),
            ('“Run,” Mara said. “Take the lantern.”', "Take the lantern.", ["TOM"]),
        ]:
            with self.subTest(source=source, names=names):
                rows, _, calls = self.attribute([spoken(text)], source, [answer("UNKNOWN")], roster=names)
                self.assertEqual(1, len(calls))
                self.assertEqual("UNKNOWN", rows[0]["speaker"])

    def test_an_accent_only_cast_match_stays_with_model(self):
        cast = tp.get_cast_from_data([{"name": "Zoe", "aliases": []}])
        _, _, calls = self.attribute([spoken("Run,")], '“Run,” Zoë said.', [answer("ZOE")], roster=[], cast=cast)
        self.assertEqual(1, len(calls))

    def test_a_deferred_tag_does_not_hide_a_later_known_tag(self):
        rows = [spoken("Run,"), spoken("Stop,")]
        for source, roster in [
            ('“Run,” Twins said.\n“Stop,” Tom replied.', ("TWINS", "TOM")),
            ('“Run,”\nMara said.\n“Stop,” Tom replied.', ("MARA", "TOM")),
        ]:
            with self.subTest(source=source):
                result, _, calls = self.attribute(rows, source, [answer(roster[0])], roster=roster)
                self.assertEqual(list(roster), [r["speaker"] for r in result])
                self.assertEqual(["Run,"], [r["text"] for r in json.loads(calls[0]["messages"][-1]["content"])])

    def test_a_continuation_needs_its_own_tagged_quotation_in_the_batch(self):
        # The nearer tag proves the last quotation. The batch leaves out the quotation it follows.
        for source, texts, settled in [
            ('“Run,” Mara said. “Stop,” Mara said. “Take the lantern.”', ["Run,", "Take the lantern."], 1),
            ('“Run,” Mara said. “Go left.” “Stop,” Mara said. “Take the lantern.”',
             ["Run,", "Go left.", "Take the lantern."], 2),
        ]:
            with self.subTest(source=source):
                rows = [spoken(text) for text in texts]
                reply = answer(*["MARA"] * (len(texts) - settled))
                result, _, calls = self.attribute(rows, source, [reply])
                self.assertEqual(["MARA"] * len(texts), [r["speaker"] for r in result])
                self.assertEqual(texts[settled:],
                                 [r["text"] for r in json.loads(calls[0]["messages"][-1]["content"])])

    def test_silent_characters_do_not_hide_a_continuation(self):
        for source, text in [
            ('“Run,” Mara said. “Take the lan\u00adtern.”', "Take the lantern."),
            ('“Run,” Mara said. “Take the lantern.”', "Take the lan\u00adtern."),
            # Offsets shift after earlier silent characters.
            ('Tom wait\u00aded\u2060 near\u00adby in\u00adside.\n“Run,” Mara said. “Take the lantern.”', "Take the lantern."),
        ]:
            with self.subTest(source=source, text=text):
                result, _, calls = self.attribute([spoken("Run,"), spoken(text)], source, [])
                self.assertEqual([], calls)
                self.assertEqual(["MARA", "MARA"], [r["speaker"] for r in result])

    def test_an_unresolved_title_on_a_remaining_row_still_fails_validation(self):
        rows = [spoken("Run,"), spoken("Wait,")]
        with self.assertRaises(tp.PassExhausted) as raised:
            self.attribute(rows, 'Mrs. Vale sat.\n“Run,” Mara said.\n“Wait,” said Mr. Vale.',
                           [answer("MRS. VALE")], roster=["MARA", "MRS. VALE"])
        self.assertEqual(answer("MRS. VALE"), raised.exception.last_entries)

    def test_an_exhausted_batch_leaves_the_provider_memory_alone(self):
        batch = [spoken("Run,"), spoken("Why?")]
        for policy in ("keep", "fallback"):
            for reply, remembered in [(answer("NARRATOR"), 0), (answer("TOM"), 1)]:
                with self.subTest(policy=policy, reply=reply):
                    provider = prompts.make_provider("michel2_full")
                    with patch.object(provider, "remember_speakers") as remember:
                        self.attribute(batch, 'Tom sat.\n“Run,” Mara said.\n“Why?”', [reply],
                                       on_exhaustion=policy, entries_provider=provider, surround={"before": "", "after": ""})
                    self.assertEqual(remembered, remember.call_count)

    def test_source_proof_does_not_promote_a_fragment_or_a_detached_continuation(self):
        for source, rows, previous in [
            ('“Please run,” Mara said.', [spoken("run,")], [spoken("Please")]),
            (SOURCE, [BATCH[2]], [BATCH[1]]),
        ]:
            with self.subTest(source=source):
                result, _, calls = self.attribute(rows, source, [answer("MARA")],
                                                  preceding_entries=iter(previous))
                self.assertEqual(1, len(calls))
                self.assertEqual("MARA", result[0]["speaker"])

    def test_remaining_tag_conflict_still_fails_validation_at_its_new_index(self):
        rows = [spoken("Run,"), spoken("Wait,")]
        source = '“Run,” Mara said.\n“Wait,” Tom said.'
        # Only Mara is on the roster. The second name is still source evidence.
        with self.assertRaises(tp.PassExhausted) as raised:
            self.attribute(rows, source, [answer("MARA")], roster=["MARA"])
        self.assertEqual(answer("MARA"), raised.exception.last_entries)

    def test_system_context_keeps_the_original_window(self):
        batch = [BATCH[0], dict(narration("[Notice]"), bracket_role="system")]
        _, _, calls = self.attribute(batch, '“Run,” Mara said.\n[Notice]', [answer("MARA", "NARRATOR")])
        self.assertEqual(["Run,", "[Notice]"], [r["text"] for r in json.loads(calls[0]["messages"][-1]["content"])])

    def test_traits_and_judge_still_require_model_evidence(self):
        for options, extra in [
            ({"speaker_traits": True}, {"gender": "female", "age_group": "adult", "ageless": False}),
            ({"entries_provider": prompts.make_provider("judge")}, {"why": "Mara said it."}),
            ({"entries_provider": prompts.make_provider("continuity")}, {}),
        ]:
            with self.subTest(options=options), patch.object(prompts, "record_judge_reasons"), \
                    patch.object(prompts, "rolling_summary", return_value=""):
                result, _, calls = self.attribute(
                    [BATCH[0]], SOURCE, [[dict(n=0, speaker="MARA", **extra)]], **options)
                self.assertEqual(1, len(calls))
                self.assertEqual("MARA", result[0]["speaker"])

    def test_mixed_sieved_batch_votes_isolate_ballots_and_commit_complete_window(self):
        batch = [spoken("Run,"), narration("Mara said."), spoken("Why?"), spoken("Never mind.")]
        source = 'Tom stood by. “Run,” Mara said.\n“Why?”\n“Never mind.”'
        surround = {"before": "", "after": ""}
        for variant in ("michel2_full", "incremental"):
            with self.subTest(variant=variant):
                provider = prompts.make_provider(variant)
                replies = [
                    answer("NARRATOR", "TOM", "MARA"),
                    answer("NARRATOR", "TOM", "MARA"),
                    answer("NARRATOR", "MARA", "TOM"),
                ]
                real_remember = provider.remember_speakers
                remember_calls = []

                def spy_remember(frozen_batch, ordered, fn=real_remember, log=remember_calls):
                    log.append((frozen_batch, ordered))
                    return fn(frozen_batch, ordered)

                with patch.object(provider, "remember_speakers", side_effect=spy_remember):
                    result, conf, calls = self.attribute(
                        batch, source, replies, votes=3,
                        entries_provider=provider, surround=surround)
                self.assertEqual(3, len(calls))
                self.assertEqual(["MARA", "NARRATOR", "TOM", "MARA"], [r["speaker"] for r in result])
                self.assertEqual([1.0, 1.0, 2 / 3, 2 / 3], conf)
                prompts_sent = [call["messages"][-1]["content"] for call in calls]
                self.assertEqual(prompts_sent[0], prompts_sent[1])
                self.assertEqual(prompts_sent[0], prompts_sent[2])
                self.assertNotIn("PREVIOUS PASSAGE ENDED", prompts_sent[0])
                self.assertNotIn("already decided", prompts_sent[0])
                self.assertEqual(1, len(remember_calls))
                _, next_prompt = provider.build_request([spoken("Later?")], PARAMS, ["MARA", "TOM"], surround=surround)
                if variant == "incremental":
                    self.assertIn("0: MARA; 2: TOM; 3: MARA", next_prompt)
                else:
                    self.assertIn('MARA: "Run,"', next_prompt)
                    self.assertIn('TOM: "Why?"', next_prompt)
                    self.assertIn('MARA: "Never mind."', next_prompt)

    def test_mixed_sieved_batch_exhausted_or_raised_votes_preserve_prior_memory(self):
        seed_batch = [spoken("Start here.")]
        batch = [spoken("Run,"), spoken("Why?")]
        source = 'Tom sat.\n“Run,” Mara said.\n“Why?”'
        surround = {"before": "", "after": ""}
        for variant in ("michel2_full", "incremental"):
            for mode in ("fallback_all", "fail_on_vote2"):
                with self.subTest(variant=variant, mode=mode):
                    provider = prompts.make_provider(variant)
                    self.attribute(seed_batch, "Tom stood by. Start here.", [answer("TOM")],
                                   entries_provider=provider, surround=surround)
                    before = provider.build_request(batch, PARAMS, ["MARA", "TOM"], surround=surround)
                    if mode == "fallback_all":
                        sink = []
                        _, conf, calls = self.attribute(
                            batch, source, [answer("NARRATOR")] * 3, votes=3,
                            on_exhaustion="fallback", exhaustion_sink=sink,
                            entries_provider=provider, surround=surround)
                        self.assertEqual([1.0, 0.0], conf)
                        self.assertEqual(3, len(calls))
                    else:
                        with self.assertRaises(tp.PassExhausted):
                            self.attribute(
                                batch, source, [answer("TOM"), answer("NARRATOR")], votes=3,
                                on_exhaustion="fail", entries_provider=provider, surround=surround)
                    self.assertEqual(before, provider.build_request(batch, PARAMS, ["MARA", "TOM"], surround=surround))

    def test_mixed_sieved_single_vote_runtime_split_failure_preserves_prior_memory(self):
        seed_batch = [spoken("Start here.")]
        batch = [spoken("Run,"), spoken("Why?"), spoken("Never mind.")]
        source = 'Tom sat.\n“Run,” Mara said.\n“Why?”\n“Never mind.”'
        surround = {"before": "", "after": ""}
        provider = prompts.make_provider("michel2_full")
        self.attribute(seed_batch, "Tom stood by. Start here.", [answer("TOM")],
                       entries_provider=provider, surround=surround)
        before = provider.build_request(batch, PARAMS, ["MARA", "TOM"], surround=surround)
        # Pending has 2 spoken lines: full batch truncates -> splits into [0:1] (ok) + [1:2] (fails).
        client, calls = client_for([
            (answer("TOM"), "length"),
            (answer("TOM"), "stop"),
            (answer("NARRATOR"), "stop"),
        ])
        client.switched = True
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"), \
                self.assertRaises(tp.PassExhausted):
            tp.attribute_batch_voted(
                client, "fixture", batch, PARAMS, ["MARA", "TOM"],
                source_text=source, max_retries=0, votes=1,
                entries_provider=provider, surround=surround)
        self.assertEqual(3, len(calls))
        self.assertEqual(before, provider.build_request(batch, PARAMS, ["MARA", "TOM"], surround=surround))

    def test_mixed_sieved_runtime_split_shows_the_first_half_to_the_second(self):
        batch = [spoken("Run,"), spoken("Why?"), spoken("Never mind.")]
        source = 'Tom sat.\n“Run,” Mara said.\n“Why?”\n“Never mind.”'
        surround = {"before": "", "after": ""}
        for variant in ("michel2_full", "incremental"):
            for votes in (1, 3):
                with self.subTest(variant=variant, votes=votes):
                    provider = prompts.make_provider(variant)
                    provider.remember_speakers([spoken("Start here."), spoken("Start now.")],
                                               [{"speaker": "MARA"}] * 2)
                    # Each ballot truncates on both pending lines, then answers them one at a time.
                    client, calls = client_for([
                        (answer("TOM"), "length"), (answer("TOM"), "stop"), (answer("MARA"), "stop"),
                    ] * votes)
                    client.switched = True
                    with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
                        result, _ = tp.attribute_batch_voted(
                            client, "fixture", batch, PARAMS, ["MARA", "TOM"],
                            source_text=source, max_retries=0, votes=votes,
                            entries_provider=provider, surround=surround)
                    self.assertEqual(["MARA", "TOM", "MARA"], [row["speaker"] for row in result])
                    sent = [call["messages"][-1]["content"] for call in calls]
                    for ballot in range(votes):
                        whole, first, second = sent[3 * ballot:3 * ballot + 3]
                        self.assertEqual(sent[:2], [whole, first])
                        if variant == "incremental":
                            self.assertIn("(most recent last): 0: TOM", second)
                        else:
                            self.assertIn('TOM: "Why?"', second)
                            self.assertNotIn("Start here.", second)
                    _, after = provider.build_request(
                        [spoken("Later?")], PARAMS, ["MARA", "TOM"], surround=surround)
                    if variant == "incremental":
                        self.assertIn("0: MARA; 1: TOM; 2: MARA", after)
                    else:
                        self.assertIn('MARA: "Run,"', after)
                        self.assertIn('TOM: "Why?"', after)
                        self.assertIn('MARA: "Never mind."', after)
