"""Fail-first regression and property tests for lane UL-Q-Parity (#4773, #4774, #4776, #4817).

Synthetic text only (Rule 27). Covers:
- #4773: Manual recovery Skip preserves full saved or book-aware chunk_analysis
  instead of re-analyzing with default arguments unless four narrow keys appear.
- #4774: Five Step 1 checkpoint-resume parity bugs across Quotes, SYSTEM pauses,
  Lexical plain-said, and counted-resume older-reading coverage (while preserving
  #4781 strict `step1_reading` enforcement and legacy compatibility).
- #4776: Five single-quote speech follow-ups (SYSTEM on joined speech, single-quote
  style books in Auto, digits before closing inner double quotes, two-paragraph
  single-quoted speech without inner double quotes, U+2029 and titled subjects
  without a comma).
- #4817: Live and recovery parity for narrated guillemets in lexical+compact and
  llm+compact modes.
"""

import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

from bracket_roles import get_model_system_rows
import compact_pass1
from generate_script import LLMGenParams
import lara_sibling_sources as sibling_sources
import pass_quality as pq
import quotation_style as qs
from routers import script
import roxy_checkpoint_legacy as legacy
import roxy_checkpoint_prefix as prefix
import roxy_quote_marks as quote_marks
import roxy_quote_vocabulary as vocab
import roxy_system_quotes as system_quotes
import ruijerd_script_recovery_admission as recovery_admission
import sylphiette_segment_step as segment_step
import three_pass_generate as tp
from tests import hypothesis_profile
from tests import test_issue_2901_single_quote_doubts as recovery_harness
from tests.test_issue_4311_plain_dash_beside_quotation import _get_decision, _get_params, _passes_gate
from tests import test_older_source_label_resume as older_labels_mod
from tests.test_older_source_label_resume import FALSE_NAMES
from tests.test_single_quote_boundaries import JOINED, LOST_WORD, RAIN


def _make_compact_client(labels):
    """Minimal scripted client returning compact label JSON."""
    payload = json.dumps(labels, ensure_ascii=False)

    def create(**_kwargs):
        return SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=payload))],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _is_recoverable(chunks, params, saved):
    records = [{"text": chunk} for chunk in chunks]
    spec = {
        "chunk_digests": tp.get_segment_chunk_digests(records),
        "params": vars(params),
        **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params),
        **tp.get_quotation_style_fields(params),
    }
    try:
        script._get_verified_checkpoint_cut({"stage": "segment", **saved}, records, spec, legacy=False)
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
        return False
    return True


class SkipChunkAnalysisPreservationTests(unittest.TestCase):
    """#4773: Manual recovery Skip preserves full chunk_analysis without narrow 4-flag gating."""

    def test_skip_preserves_chunk_analysis_without_four_narrow_flags(self):
        # A failed chunk whose analysis depends on paragraph joining / settled marks
        # without any of the four old narrow flags (initial_depth, html_lines, "marks", tagged_single_speech).
        chunk = JOINED
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(mode=mode):
                harness, path, _ = recovery_harness.RecoveryRouteTests._failed(self, chunk, mode)
                policy = tp.get_segment_auto_quote_policy(LLMGenParams(segmentation=mode))
                real_iter = recovery_admission.iter_chunk_quote_analyses

                def iter_without_narrow_flags(*args, _real=real_iter, **kwargs):
                    for analysis in _real(*args, **kwargs):
                        cleaned = dict(analysis)
                        cleaned.pop("marks", None)
                        cleaned.pop("tagged_single_speech", None)
                        cleaned["initial_depth"] = 0
                        cleaned.pop("html_lines", None)
                        yield cleaned

                with mock.patch.object(recovery_admission, "iter_chunk_quote_analyses", side_effect=iter_without_narrow_flags):
                    response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
                self.assertEqual(200, response.status_code, response.text)
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual("SPOKEN", saved["segmented"][0]["type"])
                self.assertIn("Then we left,", saved["segmented"][0]["text"])
                params = LLMGenParams(segmentation=mode)
                self.assertTrue(prefix.is_completed_prefix_matching(
                    saved["segmented"], [chunk], 1, auto_quote_roles=policy,
                    segment_controls=params,
                    quote_resolutions=tp.get_step1_quote_resolutions([chunk], params, 1),
                    resolutions=saved["resolutions"],
                    segment_chunk_counts=saved["segment_chunk_counts"],
                ))

    def test_skip_uses_passed_chunk_analysis_for_reads_settled_marks_without_marks_hack(self):
        chunk = "The word “closed” hung there.\n\n— Excerpt from “War and Peace”."
        analysis = next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style=""))
        self.assertTrue(analysis.get("reads_settled_marks"))
        self.assertNotIn("marks", analysis)
        harness, path, _ = recovery_harness.RecoveryRouteTests._failed(self, chunk, "llm")
        response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            [
                {"type": "NARRATOR", "text": "The word"},
                {"type": "SPOKEN", "text": "closed"},
                {"type": "NARRATOR", "text": "hung there.\n\n— Excerpt from “War and Peace”."},
            ],
            saved["segmented"],
        )

    def test_get_settled_marks_regions_handles_marks_none_safely(self):
        chunk = "“Go,” he said."
        analysis = {
            "regions": [{"type": "SPOKEN", "text": "Go,"}, {"type": "NARRATOR", "text": "he said."}],
            "post_carry_start": 0,
            "marks": None,
            "auto_quote_spans": [(0, 4, "SPOKEN")],
        }
        regions = segment_step.get_settled_marks_regions(chunk, analysis)
        self.assertEqual([{"type": "SPOKEN", "text": "Go,"}, {"type": "NARRATOR", "text": "he said."}], regions)


class Step1CheckpointResumeParityTests(unittest.TestCase):
    """#4774: Five Step 1 checkpoint-resume parity bugs."""

    def test_case1_quotes_accepts_own_unclosed_quote_save_on_exact_and_live_checks(self):
        chunk = '"Go on!" "Wait," said Rin. "No.\n\nShe read: "The Lamp That Wept!"\n\nMara left.'
        params = LLMGenParams(segmentation="quotes")
        rows, resolution, reason = tp.get_step1_quote_decisions([chunk], params)[0]
        self.assertEqual(("quote_forced", "unclosed_quote"), (resolution, reason))

        # Exact check without segment_controls must accept Quotes' own unclosed split.
        self.assertTrue(prefix.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=False))
        # Controlled counted, uncounted, and marked v1 checks must all accept it.
        for reading in (None, vocab.STEP1_READING_CURRENT):
            for counts in ([len(rows)], None):
                with self.subTest(reading=reading, counts=counts):
                    self.assertTrue(prefix.is_completed_prefix_matching(
                        rows, [chunk], 1, auto_quote_roles=False, segment_controls=params,
                        quote_resolutions=[resolution], resolutions=[resolution],
                        segment_chunk_counts=counts, step1_reading=reading,
                    ))
        # Even when is_live=True in _are_exact_rows_plausible, Quotes' own unclosed split is valid.
        controls = prefix._get_gate_controls(params, auto_quote_roles=False, bracket_roles=None, model_system=False)
        self.assertTrue(legacy._are_exact_rows_plausible(
            rows, [chunk], [len(rows)], controls, None, True, True,
            frozenset(), frozenset(), None, marked_chunks=frozenset({0}),
        ))
        # Tampering a spoken row to narrator is still refused.
        tampered = [{**rows[0], "type": "NARRATOR"}, *rows[1:]]
        self.assertFalse(prefix.is_completed_prefix_matching(tampered, [chunk], 1, auto_quote_roles=False))
        self.assertFalse(prefix.is_completed_prefix_matching(
            tampered, [chunk], 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=[resolution], resolutions=[resolution],
            segment_chunk_counts=[len(tampered)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))

    def test_case2_quotes_refuses_narrated_speaker_cue_flipped_to_spoken(self):
        chunk = "Tomas: “We leave at dawn.”"
        params = LLMGenParams(segmentation="quotes")
        saved, resolution, _ = tp.get_step1_quote_decisions([chunk], params)[0]
        bad = [{"type": "SPOKEN", "text": "Tomas:"}, {"type": "SPOKEN", "text": "We leave at dawn."}]
        narrated_cue = [{"type": "NARRATOR", "text": "Tomas:"}, {"type": "SPOKEN", "text": "We leave at dawn."}]

        # Flipped speaker cue must fail live and every resume mode.
        analysis = next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style=""))
        self.assertFalse(tp.validate_segment_for_params(chunk, bad, params, analysis)["passed"])
        self.assertFalse(prefix.is_completed_prefix_matching(bad, [chunk], 1, auto_quote_roles=False))
        for reading in (None, vocab.STEP1_READING_CURRENT):
            for counts in ([len(bad)], None):
                with self.subTest(reading=reading, counts=counts):
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        bad, [chunk], 1, auto_quote_roles=False, segment_controls=params,
                        quote_resolutions=[resolution], resolutions=[resolution],
                        segment_chunk_counts=counts, step1_reading=reading,
                    ))
        # Valid Quotes save (with source_label) and narrated cue row still resume cleanly.
        self.assertTrue(prefix.is_completed_prefix_matching(
            saved, [chunk], 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=[resolution], resolutions=[resolution],
            segment_chunk_counts=[len(saved)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        self.assertTrue(prefix.is_completed_prefix_matching(narrated_cue, [chunk], 1, auto_quote_roles=False))
        # Marked v1 Quotes resume must also refuse merging the speaker cue into a SPOKEN row.
        merged_cue = [{"type": "SPOKEN", "text": "Tomas: We leave at dawn."}]
        self.assertFalse(tp.validate_segment_for_params(chunk, merged_cue, params, analysis)["passed"])
        self.assertFalse(prefix.is_completed_prefix_matching(
            merged_cue, [chunk], 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=[resolution], resolutions=[resolution],
            segment_chunk_counts=[1], step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        # Marked v1 Auto resume and recovery must also refuse standalone or merged SPOKEN speaker cues.
        auto_params = LLMGenParams(segmentation="auto")
        for auto_chunk, bad_auto, valid_auto in (
            (
                "Nia: “Turn it now!”\n\nShe ran.",
                (
                    [{"type": "SPOKEN", "text": "Nia:"}, {"type": "SPOKEN", "text": "Turn it now!"},
                     {"type": "NARRATOR", "text": "She ran."}],
                    [{"type": "SPOKEN", "text": "Nia: Turn it now!"}, {"type": "NARRATOR", "text": "She ran."}],
                ),
                [{"type": "SPOKEN", "text": "Turn it now!", "source_label": "Nia"},
                 {"type": "NARRATOR", "text": "She ran."}],
            ),
            (
                "Tomas: “We leave.” Mara: “Now.”",
                (
                    [{"type": "NARRATOR", "text": "Tomas:"}, {"type": "SPOKEN", "text": "We leave."},
                     {"type": "SPOKEN", "text": "Mara:"}, {"type": "SPOKEN", "text": "Now."}],
                    [{"type": "NARRATOR", "text": "Tomas:"}, {"type": "SPOKEN", "text": "We leave."},
                     {"type": "SPOKEN", "text": "Mara: Now."}],
                ),
                [{"type": "SPOKEN", "text": "We leave.", "source_label": "Tomas"},
                 {"type": "SPOKEN", "text": "Now.", "source_label": "Mara"}],
            ),
        ):
            auto_qres = tp.get_step1_quote_resolutions([auto_chunk], auto_params, 1)
            auto_res = [auto_qres[0] or "clean"]
            auto_analysis = next(system_quotes.iter_chunk_quote_analyses([auto_chunk], auto_quote_roles=True))
            self.assertTrue(prefix.is_completed_prefix_matching(
                valid_auto, [auto_chunk], 1, auto_quote_roles=True, segment_controls=auto_params,
                quote_resolutions=auto_qres, resolutions=auto_res,
                segment_chunk_counts=[len(valid_auto)], step1_reading=vocab.STEP1_READING_CURRENT,
            ))
            for bad_rows in bad_auto:
                self.assertFalse(tp.validate_segment_for_params(auto_chunk, bad_rows, auto_params, auto_analysis)["passed"])
                for counts in ([len(bad_rows)], None):
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        bad_rows, [auto_chunk], 1, auto_quote_roles=True, segment_controls=auto_params,
                        quote_resolutions=auto_qres, resolutions=auto_res,
                        segment_chunk_counts=counts, step1_reading=vocab.STEP1_READING_CURRENT,
                    ))
                self.assertFalse(_is_recoverable([auto_chunk], auto_params, {
                    "chunks_done": 1, "segmented": bad_rows, "segment_chunk_counts": [len(bad_rows)],
                    "resolutions": auto_res, "step1_reading": vocab.STEP1_READING_CURRENT,
                }))

    def test_case3_resume_refuses_narrated_pause_behind_system_pause_keeping_quotes(self):
        chunk = "“…!” “…!” “Go on.”"
        params = LLMGenParams(segmentation="auto", model_system=True)
        analysis = next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=True, style=""))
        bad_quoted = [
            {"type": "SYSTEM", "text": "“…!”"},
            {"type": "NARRATOR", "text": "“…!”"},
            {"type": "SPOKEN", "text": "Go on."},
        ]
        bad_plain = [
            {"type": "SYSTEM", "text": "“…!”"},
            {"type": "NARRATOR", "text": "…!"},
            {"type": "SPOKEN", "text": "Go on."},
        ]
        good = [
            {"type": "SYSTEM", "text": "“…!”"},
            {"type": "SPOKEN", "text": "…!"},
            {"type": "SPOKEN", "text": "Go on."},
        ]
        for bad in (bad_quoted, bad_plain):
            self.assertFalse(tp.validate_segment_for_params(chunk, bad, params, analysis)["passed"])
            self.assertFalse(prefix.is_completed_prefix_matching(
                bad, [chunk], 1, auto_quote_roles=True, model_system=True,
            ))
            for reading in (None, vocab.STEP1_READING_CURRENT):
                for counts in ([len(bad)], None):
                    with self.subTest(bad=bad[1]["text"], reading=reading, counts=counts):
                        self.assertFalse(prefix.is_completed_prefix_matching(
                            bad, [chunk], 1, auto_quote_roles=True, model_system=True,
                            segment_controls=params, quote_resolutions=[None],
                            resolutions=["clean"], segment_chunk_counts=counts,
                            step1_reading=reading,
                        ))
            self.assertFalse(_is_recoverable([chunk], params, {
                "chunks_done": 1, "segmented": bad, "segment_chunk_counts": [len(bad)], "resolutions": ["clean"],
            }))
        # Valid spoken pause behind SYSTEM pause passes everywhere.
        self.assertTrue(tp.validate_segment_for_params(chunk, good, params, analysis)["passed"])
        self.assertTrue(prefix.is_completed_prefix_matching(
            good, [chunk], 1, auto_quote_roles=True, model_system=True,
            segment_controls=params, quote_resolutions=[None],
            resolutions=["clean"], segment_chunk_counts=[len(good)],
            step1_reading=vocab.STEP1_READING_CURRENT,
        ))

    def test_case4_lexical_plain_said_live_and_marked_resume_agree(self):
        c4a = "Bob said, ‘now,’ and left."
        r4a = [{"type": "NARRATOR", "text": c4a}]
        c4b = "Bob said, ‘now,’ and left.\n\nTitle Hero earned."
        r4b = [
            {"type": "NARRATOR", "text": "Bob said,"},
            {"type": "NARRATOR", "text": "'now,'"},
            {"type": "NARRATOR", "text": "and left.\n\nTitle Hero earned."},
        ]
        good4a = [
            {"type": "NARRATOR", "text": "Bob said,"},
            {"type": "SPOKEN", "text": "now,"},
            {"type": "NARRATOR", "text": "and left."},
        ]
        for seg in ("lexical", "llm"):
            for ms in (False, True):
                for fmt in ("ordinary", "compact"):
                    params = LLMGenParams(segmentation=seg, model_system=ms, pass1_format=fmt)
                    res_label = "compact" if fmt == "compact" else "clean"
                    for ch, bad in ((c4a, r4a), (c4b, r4b)):
                        analysis = next(system_quotes.iter_chunk_quote_analyses([ch], auto_quote_roles=False, style=""))
                        live = tp.validate_segment_for_params(ch, bad, params, analysis)["passed"]
                        self.assertFalse(live, (seg, ms, fmt, ch))
                        with self.subTest(seg=seg, ms=ms, fmt=fmt, ch=ch[:15]):
                            self.assertFalse(prefix.is_completed_prefix_matching(
                                bad, [ch], 1, auto_quote_roles=False, model_system=ms,
                                segment_controls=params, quote_resolutions=[None],
                                resolutions=[res_label], segment_chunk_counts=[len(bad)],
                                step1_reading=vocab.STEP1_READING_CURRENT,
                            ))
        # Valid spoken reply passes live and marked resume in Lexical, including when
        # auto_quote_roles=True is inherited on controls while segmentation=="lexical".
        p_lex = LLMGenParams(segmentation="lexical")
        a4a = next(system_quotes.iter_chunk_quote_analyses([c4a], auto_quote_roles=False, style=""))
        self.assertTrue(tp.validate_segment_for_params(c4a, good4a, p_lex, a4a)["passed"])
        self.assertTrue(prefix.get_segment_chunk_quality(c4a, good4a, a4a, p_lex)["passed"])
        inherited_lex = {"segmentation": "lexical", "auto_quote_roles": True}
        self.assertFalse(prefix.get_segment_chunk_quality(c4a, r4a, a4a, inherited_lex)["passed"])
        self.assertTrue(prefix.get_segment_chunk_quality(c4a, good4a, a4a, inherited_lex)["passed"])
        self.assertTrue(prefix.is_completed_prefix_matching(
            good4a, [c4a], 1, auto_quote_roles=False, segment_controls=p_lex,
            quote_resolutions=[None], resolutions=["clean"],
            segment_chunk_counts=[len(good4a)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))

    def test_case5_counted_resume_covers_older_quotes_and_lexical_readings_only_when_unmarked(self):
        c_dmg = '" she said. The door shut.\n\n"No."" she said.'
        p_q = LLMGenParams(segmentation="quotes")
        p_lex = LLMGenParams(segmentation="lexical")

        # 1. Mixed Quotes counted save: chunk 0 from BEFORE_LATER_MARKS, chunk 1 from current reading.
        c_tail = "“Go home,” she said."
        a_blm_2 = list(system_quotes.iter_chunk_quote_analyses(
            [c_dmg, c_tail], auto_quote_roles=False, style="", earlier_reading=vocab.BEFORE_LATER_MARKS))
        a_now_2 = list(system_quotes.iter_chunk_quote_analyses(
            [c_dmg, c_tail], auto_quote_roles=False, style=""))
        rows_blm, dec_blm, _ = tp.quote_regions_decision("quotes", c_dmg, a_blm_2[0], with_reason=True)
        rows_now, dec_now, _ = tp.quote_regions_decision("quotes", c_tail, a_now_2[1], with_reason=True)
        qres_q2 = tp.get_step1_quote_resolutions([c_dmg, c_tail], p_q, 2)
        # Unmarked legacy counted save resumes cleanly.
        self.assertTrue(prefix.is_completed_prefix_matching(
            rows_blm + rows_now, [c_dmg, c_tail], 2, auto_quote_roles=False,
            segment_controls=p_q, quote_resolutions=qres_q2,
            resolutions=[dec_blm, dec_now],
            segment_chunk_counts=[len(rows_blm), len(rows_now)],
        ))
        # Marked v1 save refuses the older BEFORE_LATER_MARKS split (#4781).
        self.assertFalse(prefix.is_completed_prefix_matching(
            rows_blm + rows_now, [c_dmg, c_tail], 2, auto_quote_roles=False,
            segment_controls=p_q, quote_resolutions=qres_q2,
            resolutions=[dec_blm, dec_now],
            segment_chunk_counts=[len(rows_blm), len(rows_now)],
            step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        # Tampered role in chunk 0 is still refused even when unmarked.
        tampered_blm = [{**rows_blm[0], "type": "NARRATOR" if rows_blm[0]["type"] == "SPOKEN" else "SPOKEN"}, *rows_blm[1:]]
        self.assertFalse(prefix.is_completed_prefix_matching(
            tampered_blm + rows_now, [c_dmg, c_tail], 2, auto_quote_roles=False,
            segment_controls=p_q, quote_resolutions=qres_q2,
            resolutions=[dec_blm, dec_now],
            segment_chunk_counts=[len(tampered_blm), len(rows_now)],
        ))

        # 1b. Mixed-upgrade Quotes counted save where chunk 0 is uniquely BEFORE_DAMAGED_MARKS
        # and chunk 1 is current reading (so no whole-book exact stream matches both chunks).
        c_both = '" she said. The door shut.\n\n"No."" she said.\n\n"Verse one\n"Verse two\n"she sang."'
        a_bdm_both = next(system_quotes.iter_chunk_quote_analyses(
            [c_both], auto_quote_roles=False, style="", earlier_reading=vocab.BEFORE_DAMAGED_MARKS))
        a_now_both = next(system_quotes.iter_chunk_quote_analyses(
            [c_both], auto_quote_roles=False, style=""))
        rows_bdm, dec_bdm, _ = tp.quote_regions_decision("quotes", c_both, a_bdm_both, with_reason=True)
        rows_now_both, dec_now_both, _ = tp.quote_regions_decision("quotes", c_both, a_now_both, with_reason=True)
        self.assertNotEqual(rows_bdm, rows_now_both)
        qres_both = tp.get_step1_quote_resolutions([c_both, c_both], p_q, 2)
        self.assertTrue(prefix.is_completed_prefix_matching(
            rows_bdm + rows_now_both, [c_both, c_both], 2, auto_quote_roles=False,
            segment_controls=p_q, quote_resolutions=qres_both,
            resolutions=[dec_bdm, dec_now_both],
            segment_chunk_counts=[len(rows_bdm), len(rows_now_both)],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            rows_bdm + rows_now_both, [c_both, c_both], 2, auto_quote_roles=False,
            segment_controls=p_q, quote_resolutions=qres_both,
            resolutions=[dec_bdm, dec_now_both],
            segment_chunk_counts=[len(rows_bdm), len(rows_now_both)],
            step1_reading=vocab.STEP1_READING_CURRENT,
        ))

        # 2. Counted Lexical save: chunk 0 from earlier_reading=True, chunk 1 lost 1 word (forces counted gate).
        c_verse_closed = '"Verse one\n"Verse two\n"she sang."'
        lost_row = [{"type": "NARRATOR", "text": LOST_WORD[0][1:]}]
        for ch in (c_dmg, c_verse_closed):
            a_ear_2 = list(system_quotes.iter_chunk_quote_analyses(
                [ch, RAIN], auto_quote_roles=False, style="", earlier_reading=True))
            rows_ear, dec_ear, _ = tp.quote_regions_decision("lexical", ch, a_ear_2[0], with_reason=True)
            self.assertIsNotNone(dec_ear)
            qres_l2 = tp.get_step1_quote_resolutions([ch, RAIN], p_lex, 2)
            with self.subTest(chunk=ch[:18]):
                self.assertTrue(prefix.is_completed_prefix_matching(
                    rows_ear + lost_row, [ch, RAIN], 2, auto_quote_roles=False,
                    segment_controls=p_lex, quote_resolutions=qres_l2,
                    resolutions=[dec_ear, "clean"],
                    segment_chunk_counts=[len(rows_ear), 1],
                ))
                # Marked v1 refuses the pre-#3244 reading.
                self.assertFalse(prefix.is_completed_prefix_matching(
                    rows_ear + lost_row, [ch, RAIN], 2, auto_quote_roles=False,
                    segment_controls=p_lex, quote_resolutions=qres_l2,
                    resolutions=[dec_ear, "clean"],
                    segment_chunk_counts=[len(rows_ear), 1],
                    step1_reading=vocab.STEP1_READING_CURRENT,
                ))

        # 3. Lexical Retry after Skip on pre-fix lead-in labels succeeds.
        helper = older_labels_mod.OlderSourceLabelResumeTests()
        self.addCleanup(helper.doCleanups)
        for line, _label in FALSE_NAMES:
            with self.subTest(lead_in=line[:20]):
                try:
                    harness, _, _ = helper._save_a_failed_run(line, "lexical")
                    self.assertEqual(200, harness.api("post", "/api/generate_script/skip", {"chunk": 2}).status_code)
                    self.assertEqual(200, harness.api("post", "/api/generate_script/retry", {}).status_code)
                finally:
                    helper.doCleanups()

        # 4. Pre-#3073 carried-depth Lexical save resumes via BEFORE_SETTLED_MARKS when unmarked
        # even though chunk 2 now starts at initial_depth=0, while marked v1 still refuses it.
        p_lex_sys = LLMGenParams(segmentation="lexical", model_system=True)
        carry_chunks = [
            "「Go home,」 Ma said.\n\n“I am ‘the boss,” Ma said. ‘No.’\n\n[Level up]\n\n— Go on, “now",
            "or never.”\n\n“We read «Home again,” Jem called.",
            '6" of snow fell. ‘Go home,’ Ann said.',
        ]
        carry_batches = [
            [
                {"type": "SPOKEN", "text": "Go home,"},
                {"type": "NARRATOR", "text": "Ma said."},
                {"type": "SPOKEN", "text": "I am ‘the boss,"},
                {"type": "NARRATOR", "text": "Ma said. ‘No.’\n\n[Level up]\n\n— Go on,"},
                {"type": "NARRATOR", "text": "now"},
            ],
            [
                {"type": "SPOKEN", "text": "or never."},
                {"type": "SPOKEN", "text": "We read Home again, Jem called."},
            ],
            [
                {"type": "SPOKEN", "text": "6"},
                {"type": "NARRATOR", "text": "of snow fell."},
                {"type": "SPOKEN", "text": "Go home,"},
                {"type": "NARRATOR", "text": "Ann said."},
            ],
        ]
        carry_qres = tp.get_step1_quote_resolutions(carry_chunks, p_lex_sys, 3)
        carry_rows = sum(carry_batches, [])
        carry_counts = list(map(len, carry_batches))
        self.assertTrue(prefix.is_completed_prefix_matching(
            carry_rows, carry_chunks, 3, auto_quote_roles=False, model_system=True,
            segment_controls=p_lex_sys, quote_resolutions=carry_qres,
            resolutions=["clean"] * 3, segment_chunk_counts=carry_counts,
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            carry_rows, carry_chunks, 3, auto_quote_roles=False, model_system=True,
            segment_controls=p_lex_sys, quote_resolutions=carry_qres,
            resolutions=["clean"] * 3, segment_chunk_counts=carry_counts,
            step1_reading=vocab.STEP1_READING_CURRENT,
        ))

    def test_marked_cut_crossing_resume_refuses_merged_narration_and_speech(self):
        # Regression check for #4781: cut-delimiter retention only excuses pure SPOKEN cut-edge rows
        # on the exact Auto path (PR #4863 keeps open-cut Lexical chunks with asked_prior on the
        # live gate, matching unmarked Lexical), and never narration/speech merges emitting mixed_quote_region.
        chunks = ["“Hello,” she said. “Wait", "here!” she cried."]
        c0_clean = [{"type": "SPOKEN", "text": "Hello,"}, {"type": "NARRATOR", "text": "she said."}, {"type": "SPOKEN", "text": "Wait"}]
        c1 = [{"type": "SPOKEN", "text": "here!"}, {"type": "NARRATOR", "text": "she cried."}]
        c1_ret_closer = [{"type": "SPOKEN", "text": "here!”"}, {"type": "NARRATOR", "text": "she cried."}]
        for mode in ("auto", "lexical"):
            params = LLMGenParams(segmentation=mode)
            policy = tp.get_segment_auto_quote_policy(params)
            qres = tp.get_step1_quote_resolutions(chunks, params, 2)
            resolutions = [item or "clean" for item in qres]
            for label, c0, want in (
                ("clean", c0_clean, True),
                ("merged_narr", [{"type": "SPOKEN", "text": "Hello,"}, {"type": "NARRATOR", "text": "she said. “Wait"}], False),
                ("merged_spoken", [{"type": "SPOKEN", "text": "Hello,"}, {"type": "SPOKEN", "text": "she said. “Wait"}], False),
                ("retained_opener", [{"type": "SPOKEN", "text": "Hello,"}, {"type": "NARRATOR", "text": "she said."}, {"type": "SPOKEN", "text": "“Wait"}], mode == "auto"),
            ):
                with self.subTest(mode=mode, case=label):
                    self.assertEqual(want, prefix.is_completed_prefix_matching(
                        c0 + c1, chunks, 2, auto_quote_roles=policy, segment_controls=params,
                        quote_resolutions=qres, resolutions=resolutions,
                        segment_chunk_counts=[len(c0), len(c1)],
                        step1_reading=vocab.STEP1_READING_CURRENT,
                    ))
            with self.subTest(mode=mode, case="retained_closer"):
                self.assertEqual(mode == "auto", prefix.is_completed_prefix_matching(
                    c0_clean + c1_ret_closer, chunks, 2, auto_quote_roles=policy, segment_controls=params,
                    quote_resolutions=qres, resolutions=resolutions,
                    segment_chunk_counts=[len(c0_clean), len(c1_ret_closer)],
                    step1_reading=vocab.STEP1_READING_CURRENT,
                ))


class SingleQuoteFollowUpTests(unittest.TestCase):
    """#4776: Five single-quote speech follow-ups."""

    def test_case1_system_cannot_claim_tagged_joined_single_quoted_speech(self):
        tail = [
            {"type": "NARRATOR", "text": "she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        # Both one-row and two-row SYSTEM attempts must be refused in Auto, Lexical, and LLM.
        scenarios = [
            ("joined_nn_two_sys", JOINED, [
                {"type": "SYSTEM", "text": "‘He said “run” and ran."},
                {"type": "SYSTEM", "text": "Then we left,’"},
                *tail,
            ]),
            ("joined_nn_one_sys", JOINED, [
                {"type": "SYSTEM", "text": "‘He said “run” and ran.\n\nThen we left,’"},
                *tail,
            ]),
            ("joined_u2029_one_sys", "‘He said “run” and ran.\u2029Then we left’ she said. “Fine,” Ma said.", [
                {"type": "SYSTEM", "text": "‘He said “run” and ran.\u2029Then we left’"},
                *tail,
            ]),
            ("joined_1984_one_sys", "‘He said “1984” and ran.\n\nThen we left,’ she said. “Fine,” Ma said.", [
                {"type": "SYSTEM", "text": "‘He said “1984” and ran.\n\nThen we left,’"},
                *tail,
            ]),
            ("joined_plain_one_sys", "‘He ran.\n\nThen we left,’ she said. “Fine,” Ma said.", [
                {"type": "SYSTEM", "text": "‘He ran.\n\nThen we left,’"},
                *tail,
            ]),
            ("joined_title_one_sys", "‘We heard “fire” all night.\n\nNobody came’ Mr. Vale replied. “Fine,” Ma said.", [
                {"type": "SYSTEM", "text": "‘We heard “fire” all night.\n\nNobody came’"},
                {"type": "NARRATOR", "text": "Mr. Vale replied."},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]),
        ]
        for label, chunk, rows in scenarios:
            for mode in ("auto", "lexical", "llm"):
                params = LLMGenParams(segmentation=mode, model_system=True)
                policy = tp.get_segment_auto_quote_policy(params)
                analysis = next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=policy, style=""))
                with self.subTest(case=label, mode=mode):
                    self.assertFalse(tp.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        get_model_system_rows(rows), [chunk], 1, auto_quote_roles=policy,
                        model_system=True, segment_controls=params,
                        quote_resolutions=tp.get_step1_quote_resolutions([chunk], params, 1),
                        resolutions=["clean"], segment_chunk_counts=[len(rows)],
                        step1_reading=vocab.STEP1_READING_CURRENT,
                    ))

    def test_case2_single_quote_style_book_joins_multi_paragraph_speech_in_auto(self):
        # Synthetic Gaskell-style single-quote book with a two-paragraph single-quoted speech.
        intro = "\n\n".join(
            f"‘Good morning {i},’ said Mara. ‘The boats are ready.’" for i in range(6)
        )
        speech_chunk = (
            "‘And so all material power must yield to science. Your boast reminds me of the old lines--\n\n"
            "“I have a hundred captains,” he said, “as good as ever was he.”’\n\n"
            "At her father's quotation Margaret looked suddenly up."
        )
        tagged_chunk = "‘He said “run” and ran.\n\nThen we left,’ she said. ‘Fine,’ Ma said."
        params = LLMGenParams(segmentation="auto", quotation_style="‘’")

        for chunk, good_rows, bad_rows in (
            (
                tagged_chunk,
                [
                    {"type": "SPOKEN", "text": "He said “run” and ran.\n\nThen we left,"},
                    {"type": "NARRATOR", "text": "she said."},
                    {"type": "SPOKEN", "text": "Fine,"},
                    {"type": "NARRATOR", "text": "Ma said."},
                ],
                [
                    {"type": "NARRATOR", "text": "‘He said"},
                    {"type": "SPOKEN", "text": "run"},
                    {"type": "NARRATOR", "text": "and ran.\n\nThen we left,’ she said."},
                    {"type": "SPOKEN", "text": "Fine,"},
                    {"type": "NARRATOR", "text": "Ma said."},
                ],
            ),
            (
                speech_chunk,
                [
                    {"type": "SPOKEN", "text": (
                        "And so all material power must yield to science. Your boast reminds me of the old lines--\n\n"
                        "“I have a hundred captains,” he said, “as good as ever was he.”"
                    )},
                    {"type": "NARRATOR", "text": "At her father's quotation Margaret looked suddenly up."},
                ],
                [
                    {"type": "SPOKEN", "text": "And so all material power must yield to science. Your boast reminds me of the old lines--"},
                    {"type": "NARRATOR", "text": "“I have a hundred captains,” he said, “as good as ever was he.”’\n\nAt her father's quotation Margaret looked suddenly up."},
                ],
            ),
        ):
            self.assertEqual("‘’", qs.get_book_style(f"{intro}\n\n{chunk}"))
            analyses = list(system_quotes.iter_chunk_quote_analyses([intro, chunk], auto_quote_roles=True, style="‘’"))
            analysis = analyses[1]
            with self.subTest(chunk=chunk[:25]):
                self.assertFalse(analysis.get("auto_quote_unverified"))
                self.assertTrue(tp.validate_segment_for_params(chunk, good_rows, params, analysis)["passed"])
                self.assertFalse(tp.validate_segment_for_params(chunk, bad_rows, params, analysis)["passed"])

        # Marked v1 resume and recovery must preserve joined_breaks on single-quote-style books.
        intro_rows = [
            row
            for i in range(6)
            for row in (
                {"type": "SPOKEN", "text": f"Good morning {i},"},
                {"type": "NARRATOR", "text": "said Mara."},
                {"type": "SPOKEN", "text": "The boats are ready."},
            )
        ]
        for label, chunk, good_rows in (
            ("speech", speech_chunk, [
                {"type": "SPOKEN", "text": (
                    "And so all material power must yield to science. Your boast reminds me of the old lines--\n\n"
                    "“I have a hundred captains,” he said, “as good as ever was he.”"
                )},
                {"type": "NARRATOR", "text": "At her father's quotation Margaret looked suddenly up."},
            ]),
            ("tagged", tagged_chunk, [
                {"type": "SPOKEN", "text": "He said “run” and ran.\n\nThen we left,"},
                {"type": "NARRATOR", "text": "she said."},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]),
        ):
            chunks = [intro, chunk]
            qres = tp.get_step1_quote_resolutions(chunks, params, 2)
            resolutions = [item or "clean" for item in qres]
            rows_all = intro_rows + good_rows
            counts = [len(intro_rows), len(good_rows)]
            with self.subTest(resume_case=label):
                for count_arg in (counts, None):
                    self.assertTrue(prefix.is_completed_prefix_matching(
                        rows_all, chunks, 2, auto_quote_roles=True, segment_controls=params,
                        quote_resolutions=qres, resolutions=resolutions,
                        segment_chunk_counts=count_arg, step1_reading=vocab.STEP1_READING_CURRENT,
                    ))
                self.assertTrue(_is_recoverable(chunks, params, {
                    "chunks_done": 2, "segmented": rows_all, "segment_chunk_counts": counts,
                    "resolutions": resolutions, "step1_reading": vocab.STEP1_READING_CURRENT,
                }))

        # Pre-#4776 unmarked legacy single-quote-style saves still resume; marked v1 refuses them.
        legacy_speech = [
            {"type": "NARRATOR", "text": "‘And so all material power must yield to science. Your boast reminds me of the old lines--"},
            {"type": "SPOKEN", "text": "I have a hundred captains,"},
            {"type": "NARRATOR", "text": "he said,"},
            {"type": "SPOKEN", "text": "as good as ever was he."},
            {"type": "NARRATOR", "text": "’\n\nAt her father's quotation Margaret looked suddenly up."},
        ]
        qres_sp = tp.get_step1_quote_resolutions([intro, speech_chunk], params, 2)
        self.assertTrue(prefix.is_completed_prefix_matching(
            intro_rows + legacy_speech, [intro, speech_chunk], 2, auto_quote_roles=True,
            segment_controls=params, quote_resolutions=qres_sp, resolutions=["clean", "clean"],
            segment_chunk_counts=[len(intro_rows), len(legacy_speech)],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            intro_rows + legacy_speech, [intro, speech_chunk], 2, auto_quote_roles=True,
            segment_controls=params, quote_resolutions=qres_sp, resolutions=["clean", "clean"],
            segment_chunk_counts=[len(intro_rows), len(legacy_speech)],
            step1_reading=vocab.STEP1_READING_CURRENT,
        ))

        # Windows CRLF blank lines inside joined single-quote-style speeches keep Auto spans verified.
        crlf_chunk = tagged_chunk.replace("\n\n", "\r\n\r\n")
        crlf_analysis = list(system_quotes.iter_chunk_quote_analyses([intro, crlf_chunk], auto_quote_roles=True, style="‘’"))[1]
        self.assertFalse(crlf_analysis.get("auto_quote_unverified"))
        self.assertTrue(crlf_analysis.get("auto_quote_spans"))

        # SYSTEM rows cannot claim any part of a joined single-quoted speech in a single-quote-style book.
        params_sys = LLMGenParams(segmentation="auto", quotation_style="‘’", model_system=True)
        sys_analysis = list(system_quotes.iter_chunk_quote_analyses([intro, tagged_chunk], auto_quote_roles=True, style="‘’"))[1]
        for sys_name, sys_rows in (
            ("two_sys", [
                {"type": "SYSTEM", "text": "‘He said “run” and ran."},
                {"type": "SYSTEM", "text": "Then we left,’"},
                {"type": "NARRATOR", "text": "she said."},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]),
            ("p1_sys", [
                {"type": "SYSTEM", "text": "‘He said “run” and ran."},
                {"type": "SPOKEN", "text": "Then we left,"},
                {"type": "NARRATOR", "text": "she said."},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]),
        ):
            with self.subTest(sys_case=sys_name):
                self.assertFalse(tp.validate_segment_for_params(tagged_chunk, sys_rows, params_sys, sys_analysis)["passed"])
        # Doubt closer insertion before a joined speech remaps joined_breaks for both live and marked v1 resume.
        doubt_joined = "‘The boys’ hats fell on the floor.\n\nMara paused.\n\n‘He said “run” and ran.\n\nThen we left,’ she said."
        dj_rows = [
            {"type": "SPOKEN", "text": "The boys’ hats fell on the floor."},
            {"type": "NARRATOR", "text": "Mara paused."},
            {"type": "SPOKEN", "text": "He said “run” and ran.\n\nThen we left,"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        dj_analysis = list(system_quotes.iter_chunk_quote_analyses([intro, doubt_joined], auto_quote_roles=True, style="‘’"))[1]
        dj_copy, _, dj_read = system_quotes.get_marks_reading(doubt_joined, dj_rows, dj_analysis)
        self.assertGreater(len(dj_copy), len(doubt_joined))
        self.assertFalse(dj_read.get("auto_quote_unverified"))
        self.assertTrue(dj_read.get("auto_quote_spans"))
        self.assertTrue(tp.validate_segment_for_params(doubt_joined, dj_rows, params, dj_analysis)["passed"])
        dj_two_sys = [
            {"type": "SPOKEN", "text": "The boys’ hats fell on the floor."},
            {"type": "NARRATOR", "text": "Mara paused."},
            {"type": "SYSTEM", "text": "‘He said “run” and ran."},
            {"type": "SYSTEM", "text": "Then we left,’"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        self.assertFalse(tp.validate_segment_for_params(doubt_joined, dj_two_sys, params_sys, dj_analysis)["passed"])
        dj_qres = tp.get_step1_quote_resolutions([intro, doubt_joined], params, 2)
        self.assertTrue(prefix.is_completed_prefix_matching(
            intro_rows + dj_rows, [intro, doubt_joined], 2, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=dj_qres, resolutions=[item or "clean" for item in dj_qres],
            segment_chunk_counts=[len(intro_rows), len(dj_rows)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            intro_rows + dj_two_sys, [intro, doubt_joined], 2, auto_quote_roles=True, model_system=True,
            segment_controls=params_sys, quote_resolutions=dj_qres, resolutions=[item or "clean" for item in dj_qres],
            segment_chunk_counts=[len(intro_rows), len(dj_two_sys)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        # NFD characters before a joined single-quoted speech keep _get_model_system_mismatch aligned.
        nfd_prefix = "Cafe\u0301 " * 20
        nfd_chunk = nfd_prefix + "\n\n" + tagged_chunk
        nfd_two_sys = [
            {"type": "NARRATOR", "text": nfd_prefix.strip()},
            {"type": "SYSTEM", "text": "‘He said “run” and ran."},
            {"type": "SYSTEM", "text": "Then we left,’"},
            {"type": "NARRATOR", "text": "she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        nfd_analysis = list(system_quotes.iter_chunk_quote_analyses([intro, nfd_chunk], auto_quote_roles=True, style="‘’"))[1]
        nfd_copy, nfd_entries, nfd_read = system_quotes.get_marks_reading(nfd_chunk, nfd_two_sys, nfd_analysis)
        self.assertIsNotNone(system_quotes._get_model_system_mismatch(
            nfd_copy, pq.tokens(nfd_copy), nfd_entries, nfd_read))

    def test_case3_digit_before_closing_inner_double_quote_joins_while_real_inches_stay_inches(self):
        for inner in ("“1984”", '"1984"'):
            chunk = f"‘He said {inner} and ran.\n\nThen we left,’ she said. “Fine,” Ma said."
            good = [
                {"type": "SPOKEN", "text": f"He said {inner} and ran.\n\nThen we left,"},
                {"type": "NARRATOR", "text": "she said."},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]
            bad = [
                {"type": "NARRATOR", "text": "‘He said"},
                {"type": "SPOKEN", "text": "1984"},
                {"type": "NARRATOR", "text": "and ran.\n\nThen we left,’ she said."},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]
            self.assertTrue(quote_marks._contains_paired_quote(chunk, 1, chunk.index("’")))
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(inner=inner, mode=mode):
                    self.assertTrue(_passes_gate(chunk, good, mode))
                    self.assertFalse(_passes_gate(chunk, bad, mode))
            q_rows, q_res = _get_decision(chunk, "quotes")
            self.assertEqual("quote_presegmented", q_res)
            self.assertEqual("SPOKEN", q_rows[0]["type"])
            self.assertIn("Then we left,", q_rows[0]["text"])

        # Negative controls: real inch marks must NOT look like paired quotes.
        for inch_text in ('The board was 5" tall.', 'The frame was 6” wide.', 'Cut 6" by 8" pine.'):
            with self.subTest(inch_text=inch_text):
                self.assertFalse(quote_marks._contains_paired_quote(inch_text))

    def test_case4_two_paragraph_single_quote_speech_without_inner_double_quotes(self):
        chunk = "‘He ran.\n\nThen we left,’ she said. “Fine,” Ma said."
        good = [
            {"type": "SPOKEN", "text": "He ran.\n\nThen we left,"},
            {"type": "NARRATOR", "text": "she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        good_split = [
            {"type": "SPOKEN", "text": "He ran."},
            {"type": "SPOKEN", "text": "Then we left,"},
            {"type": "NARRATOR", "text": "she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        bad_narrated = [
            {"type": "NARRATOR", "text": "‘He ran.\n\nThen we left,’ she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        for mode in ("quotes", "lexical", "auto", "llm"):
            with self.subTest(mode=mode):
                self.assertTrue(_passes_gate(chunk, good, mode))
                self.assertTrue(_passes_gate(chunk, good_split, mode))
                self.assertFalse(_passes_gate(chunk, bad_narrated, mode))
        for mode in ("quotes", "lexical"):
            rows, res = _get_decision(chunk, mode)
            self.assertEqual("quote_presegmented", res)
            self.assertEqual(good, rows)
        # Negative control: untagged two-paragraph single quote without inner double quotes does NOT join.
        self.assertEqual([], pq.get_single_quoted_speech_spans("‘He ran.\n\nThen we left.’ “Fine,” Ma said.", joins_paragraphs=True))
        # Backward compatibility: pre-fix unmarked legacy checkpoint that narrated it still resumes.
        for mode in ("quotes", "lexical", "auto"):
            params = _get_params(mode)
            policy = tp.get_segment_auto_quote_policy(params)
            self.assertTrue(prefix.is_completed_prefix_matching(
                bad_narrated, [chunk], 1, auto_quote_roles=policy, segment_controls=params,
                quote_resolutions=tp.get_step1_quote_resolutions([chunk], params, 1),
                resolutions=["quote_presegmented"], segment_chunk_counts=[len(bad_narrated)],
            ))
            # Marked v1 save refuses the narrated split.
            self.assertFalse(prefix.is_completed_prefix_matching(
                bad_narrated, [chunk], 1, auto_quote_roles=policy, segment_controls=params,
                quote_resolutions=tp.get_step1_quote_resolutions([chunk], params, 1),
                resolutions=["quote_presegmented" if mode in ("quotes", "lexical") else "clean"],
                segment_chunk_counts=[len(bad_narrated)],
                step1_reading=vocab.STEP1_READING_CURRENT,
            ))

    def test_case5_u2029_without_comma_and_titled_subject_without_comma(self):
        # 5a: U+2029 paragraph break without comma must join in Quotes and LLM too (not just Auto/Lexical).
        chunk_u2029 = "‘He said “run” and ran.\u2029Then we left’ she said. “Fine,” Ma said."
        good_u2029 = [
            {"type": "SPOKEN", "text": "He said “run” and ran.\u2029Then we left"},
            {"type": "NARRATOR", "text": "she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        bad_u2029 = [
            {"type": "NARRATOR", "text": "‘He said"},
            {"type": "SPOKEN", "text": "run"},
            {"type": "NARRATOR", "text": "and ran.\u2029Then we left’ she said."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        q_rows, q_res = _get_decision(chunk_u2029, "quotes")
        self.assertEqual("quote_presegmented", q_res)
        self.assertEqual("SPOKEN", q_rows[0]["type"])
        self.assertIn("Then we left", q_rows[0]["text"])
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(case="u2029", mode=mode):
                self.assertTrue(_passes_gate(chunk_u2029, good_u2029, mode))
                self.assertFalse(_passes_gate(chunk_u2029, bad_u2029, mode))

        # 5b: Titled subject without comma (`Mr. Vale replied.`).
        chunk_title = "‘We heard “fire” all night.\n\nNobody came’ Mr. Vale replied. “Fine,” Ma said."
        good_title = [
            {"type": "SPOKEN", "text": "We heard “fire” all night.\n\nNobody came"},
            {"type": "NARRATOR", "text": "Mr. Vale replied."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        bad_title = [
            {"type": "NARRATOR", "text": "‘We heard"},
            {"type": "SPOKEN", "text": "fire"},
            {"type": "NARRATOR", "text": "all night.\n\nNobody came’ Mr. Vale replied."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        self.assertTrue(sibling_sources._is_mixed_sibling_reporting_tag(" Mr. Vale replied."))
        # Real sentence boundary dot, lone dotted titles, and a.m./p.m. must still be rejected.
        self.assertFalse(sibling_sources._is_mixed_sibling_reporting_tag(" He left. Vale replied."))
        self.assertFalse(sibling_sources._is_mixed_sibling_reporting_tag(" Mr. replied."))
        self.assertFalse(sibling_sources._is_mixed_sibling_reporting_tag(" Rev. replied."))
        self.assertFalse(sibling_sources._is_mixed_sibling_reporting_tag(" Mr. Dr. replied."))
        self.assertTrue(sibling_sources._is_mixed_sibling_reporting_tag(" Rev. Dr. Vale replied."))
        self.assertFalse(sibling_sources._is_dotted_title_at("6 p.m. Vale", 5))

        # 5c: Comma-less two-paragraph tagged speeches without inner double quotes agree across all four modes.
        for label, ch in (
            ("nn_nocomma_noinner", "‘He ran.\n\nThen we left’ she said. “Fine,” Ma said."),
            ("u2029_nocomma_noinner", "‘He ran.\u2029Then we left’ she said. “Fine,” Ma said."),
            ("title_nocomma_noinner", "‘We heard fire all night.\n\nNobody came’ Mr. Vale replied. “Fine,” Ma said."),
        ):
            body_end = ch.index("’")
            before_fine, _, after_fine = ch[body_end + 1:].strip().partition("“Fine,”")
            good_rows = [
                {"type": "SPOKEN", "text": ch[1:body_end]},
                {"type": "NARRATOR", "text": before_fine.strip()},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": after_fine.strip()},
            ]
            bad_rows = [
                {"type": "NARRATOR", "text": ch[:ch.find("“Fine,”")].strip()},
                {"type": "SPOKEN", "text": "Fine,"},
                {"type": "NARRATOR", "text": "Ma said."},
            ]
            for mode in ("quotes", "lexical", "auto", "llm"):
                with self.subTest(case=label, mode=mode):
                    self.assertTrue(_passes_gate(ch, good_rows, mode))
                    self.assertFalse(_passes_gate(ch, bad_rows, mode))
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(case="title", mode=mode):
                self.assertTrue(_passes_gate(chunk_title, good_title, mode))
                self.assertFalse(_passes_gate(chunk_title, bad_title, mode))
        qt_rows, qt_res = _get_decision(chunk_title, "quotes")
        self.assertEqual("quote_presegmented", qt_res)
        self.assertEqual("SPOKEN", qt_rows[0]["type"])
        self.assertIn("Nobody came", qt_rows[0]["text"])

    @example(title="Mr.", gap="\n\n", year="1984")
    @example(title="Dr.", gap="\u2029", year="2020")
    @given(
        title=st.sampled_from(("Mr.", "Mrs.", "Ms.", "Dr.", "Rev.")),
        gap=st.sampled_from(("\n\n", "\r\n\r\n", "\u2029")),
        year=st.sampled_from(("1984", "1999", "2020")),
    )
    def test_property_joined_single_quote_titles_years_and_gaps(self, title, gap, year):
        chunk = f"‘We heard “{year}” all night.{gap}Nobody came’ {title} Vale replied. “Fine,” Ma said."
        good = [
            {"type": "SPOKEN", "text": f"We heard “{year}” all night.{gap}Nobody came"},
            {"type": "NARRATOR", "text": f"{title} Vale replied."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        bad = [
            {"type": "NARRATOR", "text": "‘We heard"},
            {"type": "SPOKEN", "text": year},
            {"type": "NARRATOR", "text": f"all night.{gap}Nobody came’ {title} Vale replied."},
            {"type": "SPOKEN", "text": "Fine,"},
            {"type": "NARRATOR", "text": "Ma said."},
        ]
        q_rows, q_res = _get_decision(chunk, "quotes")
        self.assertEqual("quote_presegmented", q_res)
        self.assertEqual("SPOKEN", q_rows[0]["type"])
        for mode in ("auto", "lexical", "llm"):
            self.assertTrue(_passes_gate(chunk, good, mode), mode)
            self.assertFalse(_passes_gate(chunk, bad, mode), mode)


class CompactGuillemetParityTests(unittest.TestCase):
    """#4817: Live and recovery parity for narrated guillemets in lexical+compact and llm+compact."""

    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)

    @example(mode="lexical", model_system=False, label="NARRATOR")
    @example(mode="llm", model_system=False, label="NARRATOR")
    @example(mode="lexical", model_system=True, label="SPOKEN")
    @given(
        mode=st.sampled_from(("lexical", "llm", "auto")),
        model_system=st.booleans(),
        label=st.sampled_from(("NARRATOR", "SPOKEN")),
    )
    def test_property_compact_guillemet_live_resume_and_recovery_agree(self, mode, model_system, label):
        chunk = "«The boat is late.»"
        params = LLMGenParams(segmentation=mode, pass1_format="compact", model_system=model_system)
        policy = tp.get_segment_auto_quote_policy(params)
        analysis = next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=policy, style=""))
        client = _make_compact_client([{"n": 1, "type": label}])
        entries = compact_pass1.segment_chunk_compact(client, "fixture", chunk, params, quote_analysis=analysis)
        live_accepted = bool(entries)
        self.assertEqual(label == "SPOKEN", live_accepted)

        rows = [{"type": label, "text": "The boat is late."}]
        saved = {
            "chunks_done": 1,
            "segmented": rows,
            "segment_chunk_counts": [1],
            "resolutions": ["compact"],
            "step1_reading": vocab.STEP1_READING_CURRENT,
        }
        qres = tp.get_step1_quote_resolutions([chunk], params, 1)
        resumable = prefix.is_completed_prefix_matching(
            rows, [chunk], 1, auto_quote_roles=policy, model_system=model_system,
            segment_controls=params, quote_resolutions=qres,
            resolutions=["compact"], segment_chunk_counts=[1],
            step1_reading=vocab.STEP1_READING_CURRENT,
        )
        recoverable = _is_recoverable([chunk], params, saved)
        self.assertEqual((live_accepted, live_accepted), (resumable, recoverable))

    def test_compact_system_row_with_guillemets_still_passes(self):
        for chunk, expected in (
            ("«Quest updated.»", [{"type": "SYSTEM", "text": "Quest updated."}]),
            (
                "[Notice: «West»]",
                [
                    {"type": "SYSTEM", "text": "[Notice:"},
                    {"type": "SYSTEM", "text": "West"},
                    {"type": "SYSTEM", "text": "]"},
                ],
            ),
        ):
            params = LLMGenParams(segmentation="lexical", pass1_format="compact", model_system=True)
            analysis = next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style=""))
            units, _ = compact_pass1.get_compact_units(chunk, analysis)
            client = _make_compact_client([{"n": i, "type": "SYSTEM"} for i in range(1, len(units) + 1)])
            entries = compact_pass1.segment_chunk_compact(client, "fixture", chunk, params, quote_analysis=analysis)
            with self.subTest(chunk=chunk):
                self.assertEqual(expected, entries)


if __name__ == "__main__":
    unittest.main()
