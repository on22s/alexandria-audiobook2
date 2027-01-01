"""Fail-first regression and property tests for lane UL-Q-Edges (#4777, #4778, #4779).

Synthetic text only (Rule 27). Covers:
- #4777: Step 1 _PAUSE_BODY 3-sign and full-width two-dot pauses, valid SYSTEM pause
  shapes (marked SYSTEM before two-dot pauses, two marked SYSTEM pauses, unspaced and
  guillemet/single-quoted marked SYSTEM pauses before words), and swapped pauses across
  words across live, exact resume, counted resume, and recovery paths.
- #4778: Printed source-label edge cases (corner-bracket thoughts and sentence openers,
  own-line determiner time/scene headers, and chunk-end cut source_label_hints) with
  positive and negative controls plus older-save resume compatibility.
- #4779: Line-ending comma in dash reporting tag, LLM-only repair_typed wrapped inner
  single-quoted marks, and position-0 combined divider beside a moved divider.
"""

import json
from types import SimpleNamespace
import unittest

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import aisha_dash_dialogue as add
import core
from generate_script import LLMGenParams
import pass_quality as pq
import quotation_style as qs
from routers import script
import roxy_checkpoint_prefix as rcp
import roxy_divider_rows as rdr
import roxy_quote_regions as rqr
import roxy_system_quotes as rsq2
import sylphiette_segment_step as segment_step
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401 - register shared profile
from tests.test_text_check_growth import GrowthCase
from tests.test_issue_3271_divider_rewrites import _get_pauses


def _make_llm_client(entries):
    payload = json.dumps(entries, ensure_ascii=False)

    def create(**_kwargs):
        return SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=payload))],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _verdicts(chunks, batches, target, *, mode="auto", system=True, style=None):
    """-> (live, exact_resume, counted_resume, counted_recovery) booleans for chunk `target`."""
    params = LLMGenParams(
        segmentation=mode,
        model_system=system,
        quoted_must_be_spoken=True,
        unquoted_must_be_narrator=True,
    )
    if style is not None:
        params.quotation_style = style
    policy = tp.get_segment_auto_quote_policy(params)
    analyses = list(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy, style=style))
    live = tp.validate_segment_for_params(chunks[target], batches[target], params, analyses[target])["passed"]
    done = target + 1
    labels = [decision[1] for decision in tp.get_step1_quote_decisions(chunks, params, quote_analyses=analyses)][:done]
    saved = sum(batches[:done], [])
    counts = [len(batch) for batch in batches[:done]]
    resolutions = [label or "clean" for label in labels]
    counted_opts = dict(
        segment_controls=params,
        quote_resolutions=labels,
        resolutions=resolutions,
        segment_chunk_counts=counts,
    )
    exact = pq.is_completed_prefix_matching(
        saved, chunks, done, auto_quote_roles=policy, model_system=system,
    )
    counted = pq.is_completed_prefix_matching(
        saved, chunks, done, auto_quote_roles=policy, model_system=system, **counted_opts,
    )
    records = [{"text": text} for text in chunks]
    spec = {
        "chunk_digests": tp.get_segment_chunk_digests(records),
        "params": vars(params),
        **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params),
        **tp.get_quotation_style_fields(params),
    }
    if style is not None:
        spec["quotation_style"] = style
    checkpoint = {
        "stage": "segment",
        "chunks_done": done,
        "segmented": saved,
        "resolutions": resolutions,
        "segment_chunk_counts": counts,
    }
    try:
        script._get_verified_checkpoint_cut(checkpoint, records, spec, legacy=False)
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
        recovered = False
    else:
        recovered = True
    return live, exact, counted, recovered


class Issue4777PauseBodyAndSystemShapesTests(unittest.TestCase):
    """#4777: _PAUSE_BODY 3-sign / full-width two-dot pauses, valid SYSTEM shapes, and cross-word swaps."""

    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(found)
        for name, configured in found.items():
            self.assertIs(configured, hypothesis_profile.ACTIVE_SETTINGS, name)

    def test_three_sign_and_fullwidth_two_dot_pauses_are_refused_as_narration_and_accepted_as_speech(self):
        ctrls = {"auto_quote_roles": True, "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True}
        for src, body in (
            ("“……??!” “Go on.”", "……??!"),
            ("“．．” “Go on.”", "．．"),
            ("“??!……” “Go on.”", "??!……"),
            ("“……?!!” “Go on.”", "……?!!"),
            ("“． ．” “Go on.”", "． ．"),
        ):
            with self.subTest(src=src):
                analysis = rqr.analyze_outer_quote_regions(src, auto_quote_roles=True)
                self.assertTrue(analysis.get("auto_quote_pauses"), analysis)
                bad_rows = [{"type": "NARRATOR", "text": body}, {"type": "SPOKEN", "text": "Go on."}]
                good_rows = [{"type": "SPOKEN", "text": body}, {"type": "SPOKEN", "text": "Go on."}]
                self.assertFalse(pq.get_segment_chunk_quality(src, bad_rows, analysis, ctrls)["passed"])
                self.assertTrue(pq.get_segment_chunk_quality(src, good_rows, analysis, ctrls)["passed"])
                for system in (False, True):
                    self.assertEqual((False,) * 4, _verdicts([src], [bad_rows], 0, mode="auto", system=system))
                    self.assertEqual((True,) * 4, _verdicts([src], [good_rows], 0, mode="auto", system=system))
                for mode in ("quotes", "lexical", "llm"):
                    for system in (False, True):
                        params = LLMGenParams(
                            segmentation=mode, model_system=system,
                            quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                        )
                        policy = tp.get_segment_auto_quote_policy(params)
                        live_analysis = next(tp.iter_chunk_quote_analyses([src], auto_quote_roles=policy))
                        self.assertTrue(tp.validate_segment_for_params(src, good_rows, params, live_analysis)["passed"])
        # Full-width dot pauses split across a chunk boundary also stay spoken (#4777 _PAUSE_HALF).
        split_chunks = ["Tom looked over. “．", "．” he said."]
        split_a0, split_a1 = list(tp.iter_chunk_quote_analyses(split_chunks, auto_quote_roles=True))
        self.assertTrue(split_a0.get("auto_quote_pauses"), split_a0)
        self.assertTrue(split_a1.get("auto_quote_pauses"), split_a1)
        split_good = [
            [{"type": "NARRATOR", "text": "Tom looked over."}, {"type": "SPOKEN", "text": "．"}],
            [{"type": "SPOKEN", "text": "．"}, {"type": "NARRATOR", "text": "he said."}],
        ]
        split_bad = [
            [{"type": "NARRATOR", "text": "Tom looked over."}, {"type": "NARRATOR", "text": "．"}],
            [{"type": "SPOKEN", "text": "．"}, {"type": "NARRATOR", "text": "he said."}],
        ]
        self.assertEqual((True,) * 4, _verdicts(split_chunks, split_good, 1, mode="auto", system=False))
        self.assertEqual((False,) * 4, _verdicts(split_chunks, split_bad, 0, mode="auto", system=False))
        # Joined full-width two-dot pauses split cleanly via NFKC grouping when the reply adds a sign.
        joined_src = "Tom looked over. “．．” “．．” “Go on.”"
        joined_rows = [
            {"type": "NARRATOR", "text": "Tom looked over."},
            {"type": "SPOKEN", "text": "．． ．．!"},
            {"type": "SPOKEN", "text": "Go on."},
        ]
        joined_params = LLMGenParams(
            segmentation="auto", model_system=False, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
        )
        joined_analysis = next(tp.iter_chunk_quote_analyses([joined_src], auto_quote_roles=True))
        self.assertTrue(tp.validate_segment_for_params(joined_src, joined_rows, joined_params, joined_analysis)["passed"])

    def test_valid_system_pause_shapes_pass_live_and_recovery(self):
        lead = {"type": "NARRATOR", "text": "Tom looked over."}
        go = {"type": "SPOKEN", "text": "Go on."}
        valid_cases = [
            ("chunk1 straight SYSTEM pause before two-dot pause",
             '"…?" “。。”', [{"type": "SYSTEM", "text": '"…?"'}, {"type": "SPOKEN", "text": "。。"}], None),
            ("chunk1 curly SYSTEM pause before two-dot pause",
             "“…?” “。。”", [{"type": "SYSTEM", "text": "“…?”"}, {"type": "SPOKEN", "text": "。。"}], None),
            ("two marked SYSTEM two-dot pauses with lead",
             "Tom looked over. “。。?” “。。”", [lead, {"type": "SYSTEM", "text": "“。。?”"}, {"type": "SYSTEM", "text": "“。。”"}], None),
            ("two marked SYSTEM two-dot pauses in chunk 1",
             "“。。?” “。。”", [{"type": "SYSTEM", "text": "“。。?”"}, {"type": "SYSTEM", "text": "“。。”"}], None),
            ("unspaced curly marked SYSTEM pause before words",
             "Tom looked over. “…?”“Go on.”", [lead, {"type": "SYSTEM", "text": "“…?”"}, go], None),
            ("unspaced corner marked SYSTEM pause before words",
             "「Hello,」 he said. 「…？」「Go on.」",
             [{"type": "SPOKEN", "text": "Hello,"}, {"type": "NARRATOR", "text": "he said."},
              {"type": "SYSTEM", "text": "「…？」"}, go], None),
            ("marked SYSTEM pause + bare SYSTEM pause before words",
             "Tom looked over. “…?” “…” “Go on.”",
             [lead, {"type": "SYSTEM", "text": "“…?”"}, {"type": "SYSTEM", "text": "…"}, go], None),
            ("one SYSTEM row holding two marked pauses before words",
             "Tom looked over. “…” “…” “Go on.”",
             [lead, {"type": "SYSTEM", "text": "“…” “…”"}, go], None),
            ("guillemet book marked SYSTEM pause before words",
             "Tom looked over. «…?» «Go on.»",
             [lead, {"type": "SYSTEM", "text": "«…?»"}, go], "«»"),
            ("guillemet book unspaced marked SYSTEM pause before words",
             "Tom looked over. «…?»«Go on.»",
             [lead, {"type": "SYSTEM", "text": "«…?»"}, go], "«»"),
            ("guillemet book marked SYSTEM pause between worded quotes",
             "«Wait.» «…?» «Go on.»",
             [{"type": "SPOKEN", "text": "Wait."}, {"type": "SYSTEM", "text": "«…?»"}, go], "«»"),
            ("single-quote book marked SYSTEM pause before words",
             "Tom looked over. ‘…?’ ‘Go on.’",
             [lead, {"type": "SYSTEM", "text": "‘…?’"}, go], "‘’"),
            ("single-quote book unspaced marked SYSTEM pause before words",
             "Tom looked over. ‘…?’‘Go on.’",
             [lead, {"type": "SYSTEM", "text": "‘…?’"}, go], "‘’"),
            ("single-quote book marked SYSTEM pause between worded quotes",
             "‘Wait.’ ‘…?’ ‘Go on.’",
             [{"type": "SPOKEN", "text": "Wait."}, {"type": "SYSTEM", "text": "‘…?’"}, go], "‘’"),
            ("single-quote book unspaced marked SYSTEM pause between worded quotes",
             "‘Wait.’‘…?’‘Go on.’",
             [{"type": "SPOKEN", "text": "Wait."}, {"type": "SYSTEM", "text": "‘…?’"}, go], "‘’"),
        ]
        for label, src, rows, style in valid_cases:
            with self.subTest(label=label):
                live, _exact, counted, recovered = _verdicts([src], [rows], 0, mode="auto", system=True, style=style)
                self.assertTrue(live, f"live refused: {label}")
                self.assertTrue(counted, f"counted resume refused: {label}")
                self.assertTrue(recovered, f"recovery refused: {label}")
                for mode in ("lexical", "llm"):
                    m_live, _m_exact, m_counted, m_rec = _verdicts([src], [rows], 0, mode=mode, system=True, style=style)
                    self.assertTrue(m_live, f"{mode} live refused: {label}")
                    self.assertTrue(m_counted, f"{mode} counted refused: {label}")
                    self.assertTrue(m_rec, f"{mode} recovery refused: {label}")
        # Wordless SYSTEM rows locate their literal marks in source order: a stray cut-half closer is masked
        # while a following paired SYSTEM pause stays unmasked, and a worded SYSTEM row still drops outer quotes.
        cut_chunks = ["Tom said, “…?", "!” “……” “Go on.” he said."]
        cut_batches = [
            [{"type": "NARRATOR", "text": "Tom said,"}, {"type": "SPOKEN", "text": "…?"}],
            [{"type": "SYSTEM", "text": "!”"}, {"type": "SYSTEM", "text": "“……”"}, go,
             {"type": "NARRATOR", "text": "he said."}],
        ]
        self.assertEqual((True,) * 4, _verdicts(cut_chunks, cut_batches, 1, mode="auto", system=True))
        level_src = "Tom looked over. “。。” “Level up.”"
        level_good = [lead, {"type": "SYSTEM", "text": "“。。”"}, {"type": "SYSTEM", "text": "Level up."}]
        level_bad = [lead, {"type": "SYSTEM", "text": "“。。”"}, {"type": "SYSTEM", "text": "“Level up.”"}]
        self.assertEqual((True,) * 4, _verdicts([level_src], [level_good], 0, mode="auto", system=True))
        self.assertEqual((False,) * 4, _verdicts([level_src], [level_bad], 0, mode="auto", system=True))
        stray_src = "Tom looked over. “…?” ” “Go on.”"
        stray_rows = [lead, {"type": "SYSTEM", "text": "“…?”"}, {"type": "SYSTEM", "text": "”"}, go]
        stray_base = next(tp.iter_chunk_quote_analyses([stray_src], auto_quote_roles=True))
        stray_masked = pq.get_system_quote_analysis(stray_src, stray_rows, stray_base, auto_quote_roles=True)
        self.assertEqual("Tom looked over. “…?”   “Go on.”", stray_masked.get("system_masked_source"))
        self.assertEqual((True,) * 4, _verdicts([stray_src], [stray_rows], 0, mode="auto", system=True))
        # Unspaced wordless SYSTEM pause stops at its own closer instead of consuming the next quote opener
        # (direct _get_model_system_mismatch check and spaced/unspaced exact resume parity).
        unspaced_sys_src = "“…?”“Level up.”"
        unspaced_sys_rows = [{"type": "SYSTEM", "text": "…?"}, {"type": "SYSTEM", "text": "Level up."}]
        unspaced_sys_analysis = next(tp.iter_chunk_quote_analyses([unspaced_sys_src], auto_quote_roles=True))
        self.assertIsNone(
            rsq2._get_model_system_mismatch(
                unspaced_sys_src, pq.tokens(unspaced_sys_src), unspaced_sys_rows, unspaced_sys_analysis,
            )
        )
        shortened_rows = [{"type": "SPOKEN", "text": "…"}, {"type": "SYSTEM", "text": "…?"}, go]
        for parity_src in ("“……” “…?” “Go on.”", "“……” “…?”“Go on.”"):
            with self.subTest(parity_src=parity_src):
                self.assertTrue(
                    pq.is_completed_prefix_matching(
                        shortened_rows, [parity_src], 1, auto_quote_roles=True, model_system=True,
                    )
                )

    def test_invalid_system_two_dot_and_swapped_pauses_remain_refused(self):
        # Negative controls: dropped or swapped two-dot SYSTEM pauses and narrated pauses stay refused.
        for label, src, rows in (
            ("dropped second two-dot pause",
             "Tom looked over. “。。?” “。。”",
             [{"type": "NARRATOR", "text": "Tom looked over."}, {"type": "SYSTEM", "text": "“。。?”"}]),
            ("swapped two-dot SYSTEM pauses",
             "Tom looked over. “。。?” “。。”",
             [{"type": "NARRATOR", "text": "Tom looked over."}, {"type": "SYSTEM", "text": "“。。”"}, {"type": "SYSTEM", "text": "“。。?”"}]),
            ("narrated two-dot pause after marked SYSTEM pause",
             '"…?" “。。”',
             [{"type": "SYSTEM", "text": '"…?"'}, {"type": "NARRATOR", "text": "。。"}]),
            ("half-kept mark on SYSTEM two-dot pause",
             "“。。?” “。。”",
             [{"type": "SYSTEM", "text": "“。。?"}, {"type": "SYSTEM", "text": "“。。”"}]),
        ):
            with self.subTest(label=label):
                live, exact, counted, recovered = _verdicts([src], [rows], 0, mode="auto", system=True)
                self.assertEqual((False, False, False, False), (live, exact, counted, recovered))
        # SPOKEN rows retaining outer non-single-curly marks beside a SYSTEM pause stay refused live,
        # on counted resume, and on recovery; single-curly pauses stay allowed.
        lead = {"type": "NARRATOR", "text": "Tom looked over."}
        go = {"type": "SPOKEN", "text": "Go on."}
        for label, src, rows in (
            ("curly SPOKEN keeping outer marks", "Tom looked over. “…” “……?” “Go on.”",
             [lead, {"type": "SYSTEM", "text": "“…”"}, {"type": "SPOKEN", "text": "“……?”"}, go]),
            ("curly SPOKEN keeping bang marks", "Tom looked over. “…” “!” “Go on.”",
             [lead, {"type": "SYSTEM", "text": "“…”"}, {"type": "SPOKEN", "text": "“!”"}, go]),
            ("corner SPOKEN keeping outer marks", "Tom looked over. 「…」 「…？」 「Go on.」",
             [lead, {"type": "SYSTEM", "text": "「…」"}, {"type": "SPOKEN", "text": "「…？」"}, go]),
            ("straight SPOKEN keeping outer marks", 'Tom looked over. "..." "…?" "Go on."',
             [lead, {"type": "SYSTEM", "text": '"..."'}, {"type": "SPOKEN", "text": '"…?"'}, go]),
        ):
            with self.subTest(label=label):
                live, _exact, counted, recovered = _verdicts([src], [rows], 0, mode="auto", system=True)
                self.assertEqual((False, False, False), (live, counted, recovered))
        single_curly_src = "Tom looked over. “…” ‘…?’ “Go on.”"
        single_curly_rows = [lead, {"type": "SYSTEM", "text": "“…”"}, {"type": "SPOKEN", "text": "‘…?’"}, go]
        self.assertEqual(
            (True,) * 4,
            _verdicts([single_curly_src], [single_curly_rows], 0, mode="auto", system=True),
        )
        single_curly_analysis = next(tp.iter_chunk_quote_analyses([single_curly_src], auto_quote_roles=True))
        self.assertTrue(rcp._are_exact_system_rows_matching(single_curly_rows, single_curly_src, single_curly_analysis, True))
        # Fabricated narrator punctuation before or after a SYSTEM pause cannot match inside that pause on exact resume.
        fab_src = "Tom looked over. “…?” “Go on.”"
        fab_before_rows = [lead, {"type": "NARRATOR", "text": "?"}, {"type": "SYSTEM", "text": "“…?”"}, go]
        fab_after_rows = [lead, {"type": "SYSTEM", "text": "“…?”"}, {"type": "NARRATOR", "text": "?"}, go]
        self.assertFalse(pq.is_completed_prefix_matching(fab_before_rows, [fab_src], 1, auto_quote_roles=True, model_system=True))
        self.assertFalse(pq.is_completed_prefix_matching(fab_after_rows, [fab_src], 1, auto_quote_roles=True, model_system=True))
        # Wordless middle rows never double-claim a mark offset assigned to `ahead` or to an earlier fallback row.
        qs_src = "Wait. “Go.”"
        qs_rows = [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": '"Go."'}]
        qs_places = qs._get_mark_places(qs_rows, qs_src, qs._get_letter_places(qs_rows, qs_src))
        self.assertEqual({(2, 0): 6, (2, 4): 10}, qs_places)
        mixed_qs_src = "Wait. “…” 「…」 “Go.”"
        mixed_qs_rows = [
            {"type": "NARRATOR", "text": "Wait."},
            {"type": "SYSTEM", "text": '"..."'},
            {"type": "SYSTEM", "text": '"…"'},
            {"type": "SPOKEN", "text": "Go."},
        ]
        mixed_places = qs._get_mark_places(mixed_qs_rows, mixed_qs_src, qs._get_letter_places(mixed_qs_rows, mixed_qs_src))
        self.assertEqual(len(mixed_places.values()), len(set(mixed_places.values())))
        mixed_respelled = qs.respell_marks(mixed_qs_rows, mixed_qs_src)
        self.assertEqual(["Wait.", "“...”", "「…」", "Go."], [row["text"] for row in mixed_respelled])
        mixed_params = LLMGenParams(
            segmentation="auto", model_system=True, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
        )
        mixed_analysis = next(tp.iter_chunk_quote_analyses([mixed_qs_src], auto_quote_roles=True))
        self.assertTrue(tp.validate_segment_for_params(mixed_qs_src, mixed_respelled, mixed_params, mixed_analysis)["passed"])
        # Spelling-folded middle matching and suffix reservation keep earlier pauses from stealing later marks.
        dots_mixed_src = "Wait. “...” 「…」 “Go.”"
        dots_mixed_rows = [
            {"type": "NARRATOR", "text": "Wait."},
            {"type": "SYSTEM", "text": '"…"'},
            {"type": "SYSTEM", "text": '"…"'},
            {"type": "SPOKEN", "text": "Go."},
        ]
        dots_mixed_respelled = qs.respell_marks(dots_mixed_rows, dots_mixed_src)
        self.assertEqual(["Wait.", "“…”", "「…」", "Go."], [row["text"] for row in dots_mixed_respelled])
        dots_mixed_analysis = next(tp.iter_chunk_quote_analyses([dots_mixed_src], auto_quote_roles=True))
        self.assertTrue(tp.validate_segment_for_params(dots_mixed_src, dots_mixed_respelled, mixed_params, dots_mixed_analysis)["passed"])
        for resp_label, resp_src, resp_rows, expected_resp in (
            ("ellipsis fold with trailing dropped mark", "Wait. “……” 「…」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“…”", "「…」", "!", "Go."]),
            ("dash spelling fold with trailing dropped mark", "Wait. “--” 「—」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"—"'},
              {"type": "SYSTEM", "text": '"—"'}, {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“—”", "「—」", "!", "Go."]),
            ("unmarked middle row advances cursor past duplicate punctuation", "Wait. “...” “!” 「!」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"..."'},
              {"type": "SPOKEN", "text": "!"}, {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“...”", "!", "「!」", "Go."]),
            ("fallback reserves suffix marks when body does not match", "Wait. “。。” 「…」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“…”", "「…」", "Go."]),
            ("unquoted intervening middle row advances without stealing quoted mark", "Wait. “...” ! “!” 「!」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"..."'},
              {"type": "NARRATOR", "text": "!"}, {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“...”", "!", "“!”", "Go."]),
            ("unquoted spoken middle row advances bare before quoted duplicate", "Wait. “...” ! “!” 「!」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"..."'},
              {"type": "SPOKEN", "text": "!"}, {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“...”", "!", "“!”", "Go."]),
            ("forward narrator divider after mismatched quote never steals pause opener", "Wait. “?!”\n\n◇◇◇\n\n「…」\n\n“Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "NARRATOR", "text": "◇◇◇"}, {"type": "SYSTEM", "text": "「…」"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "◇◇◇", "「…」", "Go."]),
            ("same-line unquoted narrator tail never trims German closer", "Wait. “!” „…“ Go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SYSTEM", "text": "„…“"}, {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "?", "„…“", "Go."]),
            ("overlapping prefix tokens match via KMP fallback", "Wait. “...” ! ! ! ? “! ! ?” 「! ! ?」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"..."'},
              {"type": "NARRATOR", "text": "! ! ?"}, {"type": "SYSTEM", "text": '"! ! ?"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“...”", "! ! ?", "“! ! ?”", "Go."]),
            ("dot folding matches past earlier mismatched dropped quote", "Wait. “?!” 「...」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "「…」", "Go."]),
            ("dash folding matches past earlier mismatched dropped quote", "Wait. “?!” 「--」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"—"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "「—」", "Go."]),
            ("unmarked middle row never orphans closing quote inside mismatching span", "Wait. ‚...!‘ ‚。.’ ‚Go.‘",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "..."},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "...", "‚…‘", "Go."]),
            ("trailing unmarked quoted row reserves marks for earlier fallback", "Wait. “。。” 「…」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“…”", "「…」", "!", "Go."]),
            ("dropped opener on next worded row stays excluded from single-mark budget", "Wait. “。。” 「…」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“…”", "「", "Go."]),
            ("single period stays literal instead of folding into ellipsis", "Wait. “.” 「…」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "「…」", "Go."]),
            ("box-drawing and spaced dashes fold cleanly", "Wait. “──” 「— —」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"—"'},
              {"type": "SYSTEM", "text": '"--"'}, {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“—”", "「--」", "!", "Go."]),
            ("nbsp ellipsis folds past earlier mismatched dropped quote", "Wait. “?!” 「.\u00a0.\u00a0.」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '". . ."'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "「. . .」", "Go."]),
            ("trailing trim chooses rightmost match instead of earlier duplicate", "Wait. “。” “!” 「…」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "?", "「…」", "!", "Go."]),
            ("trailing trim respects prefix mark budget", "Wait. “!” 「。。」 “?” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“…”", "!", "Go."]),
            ("left closer trim removes dropped closer before fallback pause", "「Halt!」 「。。」 「…」 「Go.」",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "「…」", "「…」", "Go."]),
            ("left closer trim never trims opener after narrator row", "Wait.« … » 「…」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "«…»", "「…」", "Go."]),
            ("left closer trim never crosses newline for prev punctuation", "Wait\n\n! “!” 「!」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait!"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait!", "!", "“!”", "Go."]),
            ("left closer trim keeps inner quotes after em-dash or space", "“Wait—‘…’” “Go.”",
             [{"type": "SPOKEN", "text": "Wait—"}, {"type": "SYSTEM", "text": "'…'"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait—", "‘…’", "Go."]),
            ("left closer trim keeps spaced inner guillemets and ascii quotes", '“Wait! " ... "” “Go.”',
             [{"type": "SPOKEN", "text": "Wait!"}, {"type": "SYSTEM", "text": '"..."'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait!", '"..."', "Go."]),
            ("left closer trim keeps no-space inner ascii quote after em-dash", '„Wait—"— —"“ „Go.“',
             [{"type": "SPOKEN", "text": "Wait—"}, {"type": "SYSTEM", "text": '"──"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait—", '"──"', "Go."]),
            ("left closer trim keeps French spaced inner double quote", "« Wait! “ … ” » « Go. »",
             [{"type": "SPOKEN", "text": "Wait!"}, {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait!", "“…”", "Go."]),
            ("left closer trim strips French closer before fallback pause", "« Halt ! » « 。。 » « … » « Go. »",
             [{"type": "SPOKEN", "text": "Halt !"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt !", "«…»", "«…»", "Go."]),
            ("left closer trim keeps adjacent CJK closer stripped before no-space pause", "「Halt!」「。。」「…」「Go.」",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "「…」", "「…」", "Go."]),
            ("right opener trim never strips mark before narrator row", "Wait. 「!」 “Go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"'}, {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "!", "“", "Go."]),
            ("right opener trim never strips mark followed by space before spoken row", "Wait. 「!」 “ go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "go."}],
             ["Wait.", "!", "“", "go."]),
            ("right opener trim strips adjacent non-closer opener after previous quote", "Wait. 「。。」“…”“Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "「…」", "“", "Go."]),
            ("right opener trim never crosses newline before spoken row", "Wait. 「!」 «\nGo.»",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "«", "Go."]),
            ("right opener trim checks leading punctuation match", "Wait. 「!」 “! Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "“", "Go."]),
            ("right opener trim keeps closing mark of inner pause before spoken tail", "‘He said «!» “…”—go.’",
             [{"type": "SPOKEN", "text": "He said"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "—go."}],
             ["He said", "!", "“…”", "—go."]),
            ("forward wrapped search never straddles adjacent quotes", "Wait. “?!” ! 「…」 「Go.」",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SPOKEN", "text": "!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "?", "!", "「…」", "Go."]),
            ("forward wrapped search requires compatible closer for opener", "Wait. “!「…」 「Go.」",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "!", "「…」", "Go."]),
            ("trailing narrator row never trims quoted match needed by earlier pause", "Wait. “?!” 「* * *」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"* * *"'},
              {"type": "NARRATOR", "text": "* * *"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "「* * *」", "* * *", "Go."]),
            ("forward narrator row advances past unclosed quote mark before fallback", "Wait. “?! ◇◇◇ 「。。」 「…」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "NARRATOR", "text": "◇◇◇"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "?", "◇◇◇", "「…」", "「…」", "Go."]),
            ("right opener trim keeps closing dash pause before dash continuation", "“He said ‘!’ “—”—go.”",
             [{"type": "SPOKEN", "text": "He said"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"—"'}, {"type": "SPOKEN", "text": "—go."}],
             ["He said", "!", "“—”", "—go."]),
            ("right opener trim keeps closing ascii dash pause before dash continuation", '“He said ‘!’ "--"—go.”',
             [{"type": "SPOKEN", "text": "He said"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"--"'}, {"type": "SPOKEN", "text": "—go."}],
             ["He said", "!", '"--"', "—go."]),
            ("right opener trim keeps spaced curly pause before dash continuation", "“He said ‘!’ “ … ”—go.”",
             [{"type": "SPOKEN", "text": "He said"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "—go."}],
             ["He said", "!", "“…”", "—go."]),
            ("right opener trim keeps Danish dash pause before spoken continuation", "“He said ‘!’ »—« go.”",
             [{"type": "SPOKEN", "text": "He said"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"—"'}, {"type": "SPOKEN", "text": "go."}],
             ["He said", "!", "»—«", "go."]),
            ("right opener trim keeps closing-only CJK closer before dash continuation", "Wait. 「。。」 “…” 」—go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "—go."}],
             ["Wait.", "“…”", "」", "—go."]),
            ("right opener trim still strips symmetric ascii opener after unclosed ascii quote", 'Wait. "?! ◇◇◇ 「。。」 “…” "Go.',
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "NARRATOR", "text": "◇◇◇"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "?", "◇◇◇", "「…」", "“", "Go."]),
            ("forward wrapped search never straddles dash-ended quote into next quote", "Wait. “?—”! “…” 「Go.」",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SPOKEN", "text": "!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "?", "!", "“…”", "Go."]),
            ("trailing wrapped search never straddles dash-ended quote into next quote", "Wait. 「?」 “—”! “??” Go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SYSTEM", "text": '"—"'}, {"type": "SPOKEN", "text": "!"},
              {"type": "SPOKEN", "text": "?!"}, {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "?", "“—”", "!", "?!", "Go."]),
            ("middle opener allows ellipsis prefix before inner quote", "“Wait…‘!’” “!” “Go.”",
             [{"type": "SPOKEN", "text": "Wait…"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait…", "!", "“!”", "Go."]),
            ("middle opener allows horizontal bar and colon prefixes before quote", "He said:“!” ‘!’ “Wait―‘?’” “?” “Go.”",
             [{"type": "NARRATOR", "text": "He said:"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Wait―"},
              {"type": "SPOKEN", "text": "?"}, {"type": "SYSTEM", "text": '"?"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["He said:", "!", "‘!’", "Wait―", "?", "“?”", "Go."]),
            ("middle opener allows CJK character directly before opener", "彼は「!」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "彼は"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["彼は", "!", "“!”", "Go."]),
            ("middle opener allows spaced single guillemet opener", "Wait. ‹ ! › 「。。」 ‹Go.›",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "「…」", "Go."]),
            ("middle opener allows spaced Danish guillemet opener", "Wait. » ? « 「。。」 »Go.«",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "?", "「…」", "Go."]),
            ("middle opener rejects closing mark in also-closers after another mark", "Wait. ‘!’” —go. “…” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SPOKEN", "text": "—go."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "—go.", "“…”", "Go."]),
            ("right opener trim rejects closer in also-closers after another mark", "Wait. 「。。」 “…”’—go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"'}, {"type": "SPOKEN", "text": "—go."}],
             ["Wait.", "“…”", "’", "—go."]),
            ("wrapped search rejects unpaired non-opener closing mark before next quote", "Wait. ?” ! “…” 「Go.」",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "!", "“…”", "Go."]),
            ("row_open uses outermost opener on nested quotes and leading elisions", "“’Twas good!” “?!” “Go.”",
             [{"type": "SPOKEN", "text": "’Twas good!"}, {"type": "SYSTEM", "text": '"?"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["’Twas good!", "“?”", "Go."]),
            ("row_open uses outermost opener across space for French nested opener", "« “Hey,” wait! » « ?! » « Go. »",
             [{"type": "SPOKEN", "text": "“Hey,” wait!"}, {"type": "SYSTEM", "text": '"?"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["“Hey,” wait!", "«?»", "Go."]),
            ("row_open keeps nested ascii spaced inner quote after em-dash", '‘"Hey" wait—" ... "’ ‘Go.’',
             [{"type": "SPOKEN", "text": '"Hey" wait—'}, {"type": "SYSTEM", "text": '"..."'},
              {"type": "SPOKEN", "text": "Go."}],
             ['"Hey" wait—', '"..."', "Go."]),
            ("row_open does not walk past French closing guillemet into previous speech", "« Halt! » « “Hey” wait! » « ?! » « Go. »",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SPOKEN", "text": "“Hey” wait!"},
              {"type": "SYSTEM", "text": '"?"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "“Hey” wait!", "«?»", "Go."]),
            ("left closer trim strips adjacent Western closer matching gap_cursor", "“Halt!” 「。。」 「…」 “Go.”",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "「…」", "「…」", "Go."]),
            ("left closer trim strips spaced closing-only CJK closer", "「Halt! 」 「。。」 「…」 「Go.」",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "「…」", "「…」", "Go."]),
            ("left closer trim strips closer when prev row has no same-line opener", "“\nHalt!” 「。。」 「…」 “Go.”",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "「…」", "「…」", "Go."]),
            ("left closer trim stops probe across bare carriage return", "Wait\r\r! “!” 「!」 “Go.”",
             [{"type": "NARRATOR", "text": "Wait!"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait!", "!", "“!”", "Go."]),
            ("row_open ignores non-opener closing mark on same line before next speech", "“Hello!” Wait!’ 「。。」 「…」 “Go.”",
             [{"type": "SPOKEN", "text": "Hello!"}, {"type": "SPOKEN", "text": "Wait!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["Hello!", "Wait!", "「…」", "「…」", "Go."]),
            ("row_open newline floor blocks unclosed prior-line opener from leaking", "Hello! “!\nWait!’ 「。。」 「…」 “Go.”",
             [{"type": "NARRATOR", "text": "Hello!"}, {"type": "SPOKEN", "text": "Wait!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SYSTEM", "text": '"…"'},
              {"type": "SPOKEN", "text": "Go."}],
             ["Hello!", "Wait!", "「…」", "「…」", "Go."]),
            ("leading row quote aligns monotonically with dropped opener before words", "‘Halt!’\n\n‘…’\n\n‘Go.’",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": "‘…’ Go."}],
             ["Halt!", "‘…’ Go."]),
            ("leading row quote falls back monotonically when punctuation differs", "‘Halt!’\n\n‘?!’\n\n‘Go.’",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"?" "Go."'}],
             ["Halt!", "‘?’ ‘Go.’"]),
            ("leading row quote never straddles dash-ended quote before words", "Wait. “!” “?—”! “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?—"},
              {"type": "SYSTEM", "text": '"!" Go.'}],
             ["Wait.", "?—", "“!” Go."]),
        ):
            with self.subTest(resp_label=resp_label):
                self.assertEqual(expected_resp, [row["text"] for row in qs.respell_marks(resp_rows, resp_src)])
        # NBSP and spaced-ellipsis pauses with trailing unmarked rows keep exact book marks and pass live validation.
        for nbsp_label, nbsp_src, nbsp_rows, nbsp_expected in (
            ("nbsp ellipsis with trailing bang", "Wait. “.\u00a0.\u00a0.” 「…」 “!” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '". . ."'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "!"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“. . .”", "「…」", "!", "Go."]),
            ("nbsp ellipsis with trailing ellipsis", "Wait. “.\u00a0.\u00a0.” 「…」 “…” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '". . ."'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "…"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“. . .”", "「…」", "…", "Go."]),
            ("spaced ellipses with trailing ellipsis", "Wait. “… …” 「…」 “…” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"……"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "…"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“……”", "「…」", "…", "Go."]),
            ("inner pause before continuing spoken tail keeps exact marks", "“He said ‘!’ “…” go.”",
             [{"type": "SPOKEN", "text": "He said"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "go."}],
             ["He said", "!", "“…”", "go."]),
            ("trailing unmarked row never straddles closer and opener across quotes", "Wait. 「?」 “...” ! “??” Go.",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "?"},
              {"type": "SYSTEM", "text": '"..."'}, {"type": "SPOKEN", "text": "!"},
              {"type": "SPOKEN", "text": "?!"}, {"type": "NARRATOR", "text": "Go."}],
             ["Wait.", "?", "“...”", "!", "?!", "Go."]),
        ):
            with self.subTest(nbsp_label=nbsp_label):
                nbsp_respelled = qs.respell_marks(nbsp_rows, nbsp_src)
                self.assertEqual(nbsp_expected, [row["text"] for row in nbsp_respelled])
                nbsp_analysis = next(tp.iter_chunk_quote_analyses([nbsp_src], auto_quote_roles=True))
                self.assertTrue(tp.validate_segment_for_params(nbsp_src, nbsp_respelled, mixed_params, nbsp_analysis)["passed"])
        # Linear-time middle alignment avoids backtracking on long dot, ellipsis, and spaced-dash runs.
        for run_label, run_src, run_rows, run_expected in (
            ("long spaced dashes vs contiguous dashes", "Wait. “" + ("—" * 40) + "!” “…” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"' + " ".join(["—"] * 14) + '?"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“" + " ".join(["—"] * 14) + "?”", "“…”", "Go."]),
            ("long spaced ellipses vs contiguous ellipses", "Wait. “" + ("…" * 40) + "!” “…” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SYSTEM", "text": '"' + " ".join(["…"] * 14) + '?"'},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "“" + " ".join(["…"] * 14) + "?”", "“…”", "Go."]),
            ("unmarked long midline dots", "Wait. " + ("⋯" * 1200) + "! “…” “Go.”",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "…?"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "…?", "“…”", "Go."]),
            ("unmarked narrator spaced dashes vs 80 dashes", "Wait.\n\n" + ("-" * 80) + "\n\n„…“\n\n„Go.“",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "NARRATOR", "text": "- - - - - *"},
              {"type": "SYSTEM", "text": "„…“"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "- - - - - *", "„…“", "Go."]),
            ("unmarked narrator spaced ellipses vs 80 ellipses", "Wait.\n\n" + ("…" * 80) + "\n\n„…“\n\n„Go.“",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "NARRATOR", "text": "… … … … … *"},
              {"type": "SYSTEM", "text": "„…“"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "… … … … … *", "„…“", "Go."]),
            ("trailing unmarked narrator divider does not trim preceding closer",
             "Wait. “!” 「。。」\n\n◇◇◇\n\n「…」 「Go.」",
             [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "NARRATOR", "text": "◇◇◇"},
              {"type": "SPOKEN", "text": "?"}, {"type": "SPOKEN", "text": "Go."}],
             ["Wait.", "!", "「…」", "◇◇◇", "?", "Go."]),
            ("leading narrator divider after dropped closer advances past closer for fallback pause",
             "「Halt!」\n\n◇◇◇\n\n「。。」\n\n「Go.」",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "NARRATOR", "text": "◇◇◇"},
              {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "◇◇◇", "「…」", "Go."]),
            ("narrator divider followed by unquoted narrator tail never trims pause closer",
             "「Halt!」\n\n◇◇◇\n\n「…」\n\nGo.",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "NARRATOR", "text": "◇◇◇"},
              {"type": "SYSTEM", "text": "「…」"}, {"type": "NARRATOR", "text": "Go."}],
             ["Halt!", "◇◇◇", "「…」", "Go."]),
            ("dropped closer and punctuation on prior speech never steal unmarked pause match",
             "‚Halt!‘ “!” ‘!’ 『Go.』",
             [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SPOKEN", "text": "!"},
              {"type": "SYSTEM", "text": '"!"'}, {"type": "SPOKEN", "text": "Go."}],
             ["Halt!", "!", "‘!’", "Go."]),
        ):
            with self.subTest(run_label=run_label):
                self.assertEqual(run_expected, [row["text"] for row in qs.respell_marks(run_rows, run_src)])
        GrowthCase().check_growth(
            lambda payload: qs.respell_marks(payload[0], payload[1]),
            lambda n: (
                [{"type": "NARRATOR", "text": "Wait."}, {"type": "SPOKEN", "text": "…?"},
                 {"type": "SYSTEM", "text": '"…"'}, {"type": "SPOKEN", "text": "Go."}],
                "Wait. " + ("⋯" * n) + "! “…” “Go.”",
            ),
            start=150,
        )
        adj_fb_src = "Wait. “。。?”「…」 “Go.”"
        adj_fb_rows = [
            {"type": "NARRATOR", "text": "Wait."},
            {"type": "SYSTEM", "text": '"...?"'},
            {"type": "SYSTEM", "text": '"'},
            {"type": "SPOKEN", "text": "Go."},
        ]
        adj_fb_places = qs._get_mark_places(adj_fb_rows, adj_fb_src, qs._get_letter_places(adj_fb_rows, adj_fb_src))
        self.assertEqual({(1, 0): 6, (1, 5): 10, (2, 0): 11}, adj_fb_places)
        inner_cont_src = "‘He said “!” “…” go.’"
        inner_cont_rows = [
            {"type": "SPOKEN", "text": "He said"},
            {"type": "SPOKEN", "text": "!"},
            {"type": "SYSTEM", "text": '"…"'},
            {"type": "SPOKEN", "text": "go."},
        ]
        self.assertEqual(
            {(2, 0): 13, (2, 2): 15},
            qs._get_mark_places(inner_cont_rows, inner_cont_src, qs._get_letter_places(inner_cont_rows, inner_cont_src)),
        )
        for style, chunk, reply, expected_texts in (
            (
                "‘’",
                "‘Wait—“…”’ ‘Go.’",
                [
                    {"type": "SPOKEN", "text": "Wait—"},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait—", "“…”", "Go."],
            ),
            (
                "‚‘",
                "‚Wait—“…”‘ ‚Go.‘",
                [
                    {"type": "SPOKEN", "text": "Wait—"},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait—", "“…”", "Go."],
            ),
            (
                "「」",
                "「Wait—“…”」 「Go.」",
                [
                    {"type": "SPOKEN", "text": "Wait—"},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait—", "“…”", "Go."],
            ),
            (
                "‘’",
                "‘Halt!’\n\n* * *\n\n‘…’\n\n‘Go.’",
                [
                    {"type": "SPOKEN", "text": "Halt!"},
                    {"type": "NARRATOR", "text": "* * *"},
                    {"type": "SYSTEM", "text": "‘…’"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Halt!", "* * *", "‘…’", "Go."],
            ),
            (
                "„“",
                "„Halt!“\n\n- - -\n\n„…“\n\n„Go.“",
                [
                    {"type": "SPOKEN", "text": "Halt!"},
                    {"type": "NARRATOR", "text": "- - -"},
                    {"type": "SYSTEM", "text": "„…“"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Halt!", "- - -", "„…“", "Go."],
            ),
            (
                "「」",
                "「Halt!」\n\n◇◇◇\n\n「…」\n\n「Go.」",
                [
                    {"type": "SPOKEN", "text": "Halt!"},
                    {"type": "NARRATOR", "text": "◇◇◇"},
                    {"type": "SYSTEM", "text": "「…」"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Halt!", "◇◇◇", "「…」", "Go."],
            ),
            (
                "‚‘",
                "Wait. ‚…‘ “…” ‚Go.‘",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": '"..."'},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "‚...‘", "“…”", "Go."],
            ),
            (
                "‚‘",
                "Wait. ‚.\u00a0.\u00a0.‘ “…” ‚!‘ ‚Go.‘",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": '". . ."'},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": "!"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "‚. . .‘", "“…”", "!", "Go."],
            ),
            (
                "‚‘",
                "Wait. ‚...‘ ‚…‘ ‚Go.‘",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "‚…‘", "‚…‘", "Go."],
            ),
            (
                "‚‘",
                "Wait. ‚!‘ “…” ‚Go.‘",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SPOKEN", "text": "!"},
                    {"type": "SYSTEM", "text": '"..."'},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "!", "“...”", "Go."],
            ),
            (
                "„“",
                "Wait. „...“ „…“ „Go.“",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "„…“", "„…“", "Go."],
            ),
            (
                "«»",
                "Wait. «...» «…» «Go.»",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "«…»", "«…»", "Go."],
            ),
            (
                "｢｣",
                "Wait. ｢...｣ ｢…｣ ｢Go.｣",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SYSTEM", "text": "“…”"},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "｢…｣", "｢…｣", "Go."],
            ),
            (
                "｢｣",
                "Wait. ｢…｣ ｢!｣ “…” ｢Go.｣",
                [
                    {"type": "NARRATOR", "text": "Wait."},
                    {"type": "SYSTEM", "text": '"..."'},
                    {"type": "SPOKEN", "text": "!"},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": "Go."},
                ],
                ["Wait.", "｢...｣", "!", "“…”", "Go."],
            ),
        ):
            with self.subTest(style=style, chunk=chunk):
                style_params = LLMGenParams(
                    segmentation="auto", model_system=True, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                )
                style_params.quotation_style = style
                entries = segment_step.segment_chunk(_make_llm_client(reply), "test-model", chunk, style_params, max_retries=1)
                self.assertEqual(expected_texts, [row["text"] for row in entries])
        # A pause in one row with the next words keeps exact non-reversed book marks (matching the American twin),
        # even after a scene divider or earlier pause.
        for chunk, reply, expected_texts in (
            (
                "‘Halt!’\n\n‘…’\n\n‘Go.’",
                [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": "‘…’ ‘Go.’"}],
                ["Halt!", "‘…’ ‘Go.’"],
            ),
            (
                "‘Halt!’\n\n‘…!’\n\nThen rain.",
                [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": "‘…!’ Then rain."}],
                ["Halt!", "‘…!’ Then rain."],
            ),
            (
                "‘Halt!’\n\n* * *\n\n‘…’\n\n‘Go.’",
                [{"type": "SPOKEN", "text": "Halt!"}, {"type": "NARRATOR", "text": "* * *"}, {"type": "SYSTEM", "text": "‘…’ ‘Go.’"}],
                ["Halt!", "* * *", "‘…’ ‘Go.’"],
            ),
            (
                "‘Halt!’\n\n* * *\n\n‘…!’\n\nThen rain.",
                [{"type": "SPOKEN", "text": "Halt!"}, {"type": "NARRATOR", "text": "* * *"}, {"type": "SYSTEM", "text": "‘…!’ Then rain."}],
                ["Halt!", "* * *", "‘…!’ Then rain."],
            ),
            (
                "‘Halt!’\n\n‘…’\n\n‘!’\n\n‘Go.’",
                [{"type": "SPOKEN", "text": "Halt!"}, {"type": "SYSTEM", "text": '"…"'}, {"type": "SYSTEM", "text": "‘!’ ‘Go.’"}],
                ["Halt!", "‘…’", "‘!’ ‘Go.’"],
            ),
        ):
            with self.subTest(joined_chunk=chunk):
                style_params = LLMGenParams(
                    segmentation="auto", model_system=True, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                )
                style_params.quotation_style = "‘’"
                saved = segment_step.segment_chunk(_make_llm_client(reply), "test-model", chunk, style_params, max_retries=1)
                self.assertEqual(expected_texts, [row["text"] for row in saved])
        # A valid SPOKEN row starting with an inner quoted pause after an earlier pause keeps exact inner marks in every style.
        for style, o, c, io_, ic in (
            ("‘’", "‘", "’", "“", "”"),
            ("„“", "„", "“", "‚", "‘"),
            ("‚‘", "‚", "‘", "“", "”"),
            ("«»", "«", "»", "“", "”"),
            ("「」", "「", "」", "『", "』"),
            ("『』", "『", "』", "「", "」"),
        ):
            with self.subTest(inner_start_style=style):
                chunk = f"{o}Halt!{c}\n\n{o}…{c}\n\n{o}{io_}!{ic} Go.{c}"
                reply = [
                    {"type": "SPOKEN", "text": "Halt!"},
                    {"type": "SYSTEM", "text": '"…"'},
                    {"type": "SPOKEN", "text": '"!" Go.'},
                ]
                style_params = LLMGenParams(
                    segmentation="auto", model_system=True, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                )
                style_params.quotation_style = style
                saved = segment_step.segment_chunk(_make_llm_client(reply), "test-model", chunk, style_params, max_retries=1)
                self.assertEqual(["Halt!", f"{o}…{c}", f"{io_}!{ic} Go."], [row["text"] for row in saved])
        # Spaced Danish guillemets keep exact marks in segment_chunk.
        danish_params = LLMGenParams(
            segmentation="auto", model_system=True, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
        )
        danish_params.quotation_style = "»«"
        danish_reply = [
            {"type": "NARRATOR", "text": "Wait."},
            {"type": "SPOKEN", "text": "!"},
            {"type": "SYSTEM", "text": '"!"'},
            {"type": "SPOKEN", "text": "Go."},
        ]
        danish_saved = segment_step.segment_chunk(
            _make_llm_client(danish_reply), "test-model", "Wait. » ! « ›!‹ »Go.«", danish_params, max_retries=1
        )
        self.assertEqual(["Wait.", "!", "›!‹", "Go."], [row["text"] for row in danish_saved])

    def test_swapped_pauses_across_words_are_refused_while_valid_order_passes(self):
        for src, good_rows, swapped_rows in (
            ("“…” HP +5 “……?”",
             [{"type": "SPOKEN", "text": "…"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "……?"}],
             [{"type": "SPOKEN", "text": "……?"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "…"}]),
            ("Tom looked over. “…” HP +5 “……?”",
             [{"type": "NARRATOR", "text": "Tom looked over."}, {"type": "SPOKEN", "text": "…"},
              {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "……?"}],
             [{"type": "NARRATOR", "text": "Tom looked over."}, {"type": "SPOKEN", "text": "……?"},
              {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "…"}]),
            ("“…” HP +5 “……”",
             [{"type": "SPOKEN", "text": "…"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "……"}],
             [{"type": "SPOKEN", "text": "……"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "…"}]),
            ("“…?” HP +5 “?…”",
             [{"type": "SPOKEN", "text": "…?"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "?…"}],
             [{"type": "SPOKEN", "text": "?…"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "…?"}]),
        ):
            for system in (False, True):
                with self.subTest(src=src, system=system):
                    self.assertEqual((True,) * 4, _verdicts([src], [good_rows], 0, mode="auto", system=system))
                    self.assertEqual((False,) * 4, _verdicts([src], [swapped_rows], 0, mode="auto", system=system))
        # Faithful shortening without swapping stays accepted (LLM-routed chunk with system=True and live gate).
        faithful_src = "“……” HP +5 “…”"
        faithful_shortened = [
            {"type": "SPOKEN", "text": "…"}, {"type": "NARRATOR", "text": "HP +5"}, {"type": "SPOKEN", "text": "…"},
        ]
        live_off, *_ = _verdicts([faithful_src], [faithful_shortened], 0, mode="auto", system=False)
        self.assertTrue(live_off)
        live_on, _exact_on, counted_on, recovered_on = _verdicts(
            [faithful_src], [faithful_shortened], 0, mode="auto", system=True,
        )
        self.assertEqual((True, True, True), (live_on, counted_on, recovered_on))

    @given(
        first=st.sampled_from(("…", "…?", "…!", "……", "……?", "……??!")),
        second=st.sampled_from(("…", "…?", "…!", "……", "……?", "……??!")),
        middle=st.sampled_from(("HP +5", "He blinked.", "Tom paused.")),
        system=st.booleans(),
    )
    @example(first="…", second="……?", middle="HP +5", system=True)
    @example(first="…", second="……?", middle="HP +5", system=False)
    @example(first="…", second="……", middle="HP +5", system=False)
    @example(first="……??!", second="…", middle="He blinked.", system=True)
    def test_property_swapping_distinct_pauses_across_words_is_refused(self, first, second, middle, system):
        src = f"“{first}” {middle} “{second}”"
        good = [{"type": "SPOKEN", "text": first}, {"type": "NARRATOR", "text": middle}, {"type": "SPOKEN", "text": second}]
        swapped = [{"type": "SPOKEN", "text": second}, {"type": "NARRATOR", "text": middle}, {"type": "SPOKEN", "text": first}]
        self.assertEqual((True,) * 4, _verdicts([src], [good], 0, mode="auto", system=system))
        if first != second:
            self.assertEqual((False,) * 4, _verdicts([src], [swapped], 0, mode="auto", system=system))

    @given(
        dots=st.sampled_from(("……", "…", "．．．", "．．")),
        signs=st.sampled_from(("??!", "?!?", "!!!", "???", "？！!")),
    )
    @example(dots="……", signs="??!")
    @example(dots="．．", signs="")
    def test_property_three_sign_and_fullwidth_dot_pauses_never_narrate(self, dots, signs):
        body = dots if dots == "．．" else f"{dots}{signs}"
        src = f"“{body}” “Go on.”"
        analysis = rqr.analyze_outer_quote_regions(src, auto_quote_roles=True)
        ctrls = {"auto_quote_roles": True, "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True}
        bad = [{"type": "NARRATOR", "text": body}, {"type": "SPOKEN", "text": "Go on."}]
        good = [{"type": "SPOKEN", "text": body}, {"type": "SPOKEN", "text": "Go on."}]
        self.assertFalse(pq.get_segment_chunk_quality(src, bad, analysis, ctrls)["passed"])
        self.assertTrue(pq.get_segment_chunk_quality(src, good, analysis, ctrls)["passed"])


class Issue4778SourceLabelEdgeCasesTests(unittest.TestCase):
    """#4778: Corner-bracket thoughts/openers, own-line determiner headers, and chunk-end cut hints."""

    def test_corner_bracket_thoughts_and_openers_stay_in_narration(self):
        for txt, expected_lead, expected_speech in (
            ("Huh? 「Wait a second.」", "Huh?", "Wait a second."),
            ("But… 『No way.』", "But…", "No way."),
            ("But— 「No.」", "But—", "No."),
            ("But― 「No.」", "But―", "No."),
            ("But 「Wait a second.」", "But", "Wait a second."),
            ("Then 『No way.』", "Then", "No way."),
            ("However 「Wait a second.」", "However", "Wait a second."),
            ("The 「Wait a second.」", "The", "Wait a second."),
            ("On 「Wait a second.」", "On", "Wait a second."),
            ("What? Tomas 「Wait a second.」", "What? Tomas", "Wait a second."),
        ):
            with self.subTest(txt=txt):
                analysis = rqr.analyze_outer_quote_regions(txt, auto_quote_roles=True)
                self.assertEqual(
                    [{"type": "NARRATOR", "text": expected_lead}, {"type": "SPOKEN", "text": expected_speech}],
                    analysis["regions"],
                )
                self.assertTrue(analysis.get("source_label_hints"), analysis)
                # Older-save compatibility still recognizes the historical label reading.
                older = rqr.analyze_outer_quote_regions(txt, auto_quote_roles=True, before_label_doubts=True)
                self.assertEqual(expected_lead, older["regions"][0].get("source_label"))

    def test_own_line_determiner_time_and_scene_headers_stay_in_narration(self):
        for header in (
            "The Next Morning:",
            "The Next Day:",
            "That Night:",
            "The Following Evening:",
            "This Afternoon:",
            "The Next Year:",
            "The Second Chapter:",
            "The Final Scene:",
            "The Red Door:",
        ):
            txt = f"{header}\n\n“We leave at dawn.”"
            with self.subTest(header=header):
                analysis = rqr.analyze_outer_quote_regions(txt, auto_quote_roles=True)
                self.assertEqual(
                    [{"type": "NARRATOR", "text": header}, {"type": "SPOKEN", "text": "We leave at dawn."}],
                    analysis["regions"],
                )
                self.assertEqual([len(header) + 2], analysis.get("source_label_hints"))
        # Time headers stay narration even beside a real neighbouring cue.
        for header in ("The Next Morning:", "The Next Year:", "The Next Second:", "That Second:"):
            beside = f"{header}\n\n“We leave at dawn.”\n\nAlice: “Ready when you are.”"
            with self.subTest(beside=header):
                analysis = rqr.analyze_outer_quote_regions(beside, auto_quote_roles=True)
                labels = [row.get("source_label") for row in analysis["regions"] if row.get("source_label")]
                self.assertEqual(["Alice"], labels)
        # Bare 2-word ordinal role title "The Second:" stays a valid speaker cue (inline or beside another cue),
        # while a lone own-line "The Second:" defers via source_label_hints.
        lone_second = "The Second:\n\n“We leave at dawn.”"
        lone_analysis = rqr.analyze_outer_quote_regions(lone_second, auto_quote_roles=True)
        self.assertEqual([13], lone_analysis.get("source_label_hints"))
        # Bare single-word opener names before corner brackets defer via source_label_hints without text loss.
        for bare_name in ("So", "An"):
            bare_txt = f"{bare_name} 「Go now.」"
            bare_analysis = rqr.analyze_outer_quote_regions(bare_txt, auto_quote_roles=True)
            self.assertEqual(
                [{"type": "NARRATOR", "text": bare_name}, {"type": "SPOKEN", "text": "Go now."}],
                bare_analysis["regions"],
            )
            self.assertEqual([len(bare_name) + 1], bare_analysis.get("source_label_hints"))
        # Pre-#4696 older-save replay keeps both #4696 and #4778 cues resumable via before_label_doubts=True.
        pre_4696_src = "Moreover— “We go.”\n\nHuh? 「Wait a second.」"
        pre_4696_rows = [
            {"type": "SPOKEN", "text": "We go.", "source_label": "Moreover—"},
            {"type": "SPOKEN", "text": "Wait a second.", "source_label": "Huh?"},
        ]
        self.assertTrue(
            pq.is_completed_prefix_matching(pre_4696_rows, [pre_4696_src], 1, auto_quote_roles=True)
        )
        single_4778_src = "Huh? 「Wait a second.」"
        single_4778_old = [{"type": "SPOKEN", "text": "Wait a second.", "source_label": "Huh?"}]
        self.assertTrue(
            pq.is_completed_prefix_matching(single_4778_old, [single_4778_src], 1, auto_quote_roles=True)
        )

    def test_positive_controls_preserve_genuine_japanese_and_english_speaker_labels(self):
        positive_cases = [
            ("Rin: 「Wait.」", ["Rin"]),
            ("Rin 「Wait.」", ["Rin"]),
            ("Girl? 「Find the key.」", ["Girl?"]),
            ("Tomas… 「Find the key.」", ["Tomas…"]),
            ("Mara…「…？」", ["Mara…"]),
            ("Quest 「Find the key.」", ["Quest"]),
            ("??? 「Find the key.」", ["???"]),
            ("Girl??? 「Find the key.」", ["Girl???"]),
            ("She 「Wait.」", ["She"]),
            ("Alice: “Go.”", ["Alice"]),
            ("ALICE:\n\n“Go.”", ["ALICE"]),
            ("Alice:\n\n“Go.”\n\nBob:\n\n“Stay.”", ["Alice", "Bob"]),
            ("The Judge:\n\n“Nobody leaves this room.”", ["The Judge"]),
            ("The Old Man:\n\n“Come in.”", ["The Old Man"]),
            ("The Guard:\n\n“Halt!”", ["The Guard"]),
            ("The Second: “We leave at dawn.”", ["The Second"]),
            ("The First:\n\n“Stay back.”\n\nThe Second:\n\n“We leave at dawn.”", ["The First", "The Second"]),
            ("So: 「Go now.」\n\nRin: 「Wait.」", ["So", "Rin"]),
            ("An: 「Go now.」\n\nRin: 「Wait.」", ["An", "Rin"]),
        ]
        for txt, expected_labels in positive_cases:
            with self.subTest(txt=txt):
                analysis = rqr.analyze_outer_quote_regions(txt, auto_quote_roles=True)
                labels = [row["source_label"] for row in analysis["regions"] if row.get("source_label")]
                self.assertEqual(expected_labels, labels)
                self.assertIsNone(analysis.get("source_label_hints"))

    def test_chunk_end_cut_doubtful_cues_populate_source_label_hints(self):
        for chunk, tail, expected_opener in (
            ("Huh? 「Wait a second", "right there.」", 5),
            ("But… 『No way", "at all.』", 5),
            ("But 「Wait a second", "right there.」", 4),
            ("The 「Wait a second", "right there.」", 4),
            ("On 「Wait a second", "right there.」", 3),
            ("The Next Morning:\n\n“We leave at dawn", "before sunrise.”", 19),
            ("Side Story: “The Lantern Room", "was dark.”", 12),
            ("Alice:\n\n“We leave at dawn", "before sunrise.”", 8),
        ):
            with self.subTest(chunk=chunk):
                analysis = next(tp.iter_chunk_quote_analyses([chunk, tail], auto_quote_roles=True))
                self.assertEqual([expected_opener], analysis.get("source_label_hints"))
                self.assertEqual("NARRATOR", analysis["regions"][0]["type"])
                self.assertNotIn("source_label", analysis["regions"][1])
                self.assertEqual((None, None), tp.quote_regions_decision("auto", chunk, analysis))
                # Historical replay suppresses new cut doubts.
                older = next(tp.iter_chunk_quote_analyses([chunk, tail], auto_quote_roles=True, before_label_doubts=True))
                self.assertNotIn("source_label_hints", older)

    @given(
        lead=st.sampled_from(("Huh?", "But…", "Then…", "What?", "But", "Then", "However", "The")),
        marks=st.sampled_from(("「」", "『』")),
        speech=st.sampled_from(("Wait a second.", "No way.", "Hold on.")),
    )
    @example(lead="Huh?", marks="「」", speech="Wait a second.")
    @example(lead="But…", marks="『』", speech="No way.")
    def test_property_corner_bracket_thought_or_opener_never_becomes_speaker_label(self, lead, marks, speech):
        txt = f"{lead} {marks[0]}{speech}{marks[1]}"
        analysis = rqr.analyze_outer_quote_regions(txt, auto_quote_roles=True)
        self.assertFalse(any(row.get("source_label") for row in analysis["regions"]))
        self.assertEqual(lead, analysis["regions"][0]["text"])
        self.assertEqual("NARRATOR", analysis["regions"][0]["type"])

    @given(
        det=st.sampled_from(("The", "That", "This")),
        adj=st.sampled_from(("", "Next ", "Following ", "Same ")),
        noun=st.sampled_from(("Morning", "Day", "Night", "Evening", "Afternoon", "Week", "Year", "Chapter", "Scene")),
    )
    @example(det="The", adj="Next ", noun="Morning")
    def test_property_own_line_determiner_time_header_never_becomes_speaker_label(self, det, adj, noun):
        header = f"{det} {adj}{noun}:"
        txt = f"{header}\n\n“We leave at dawn.”"
        analysis = rqr.analyze_outer_quote_regions(txt, auto_quote_roles=True)
        self.assertFalse(any(row.get("source_label") for row in analysis["regions"]))
        self.assertEqual(header, analysis["regions"][0]["text"])
        self.assertEqual([len(header) + 2], analysis.get("source_label_hints"))


class Issue4779DashRepairAndDividerEdgeCasesTests(unittest.TestCase):
    """#4779: Line-ending comma dash tag, wrapped inner marks in LLM-only repair_typed, and pos-0 divider."""

    def test_line_ending_comma_dash_tag_is_verified_narration(self):
        src = "—Yes — said Jo Hale,\nand left the room."
        self.assertEqual([], add.dash_line_unverified_ranges(src))
        analysis = rqr.analyze_outer_quote_regions(src, auto_quote_roles=True)
        ctrls = {"auto_quote_roles": True, "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True}
        # Marking part of the verified reporting tag ("Hale,") as SPOKEN must be refused.
        bad_rows = [
            {"type": "SPOKEN", "text": "Yes"},
            {"type": "NARRATOR", "text": "said Jo"},
            {"type": "SPOKEN", "text": "Hale,"},
            {"type": "NARRATOR", "text": "and left the room."},
        ]
        good_rows = [
            {"type": "SPOKEN", "text": "Yes"},
            {"type": "NARRATOR", "text": "said Jo Hale,"},
            {"type": "NARRATOR", "text": "and left the room."},
        ]
        self.assertFalse(pq.get_segment_chunk_quality(src, bad_rows, analysis, ctrls)["passed"])
        self.assertTrue(pq.get_segment_chunk_quality(src, good_rows, analysis, ctrls)["passed"])
        # Controls: genuinely unverified breaks and trailing comma tails still report unverified ranges.
        self.assertEqual([(5, 19)], add.dash_line_unverified_ranges("—Yes — no tag here."))
        self.assertEqual([(21, 29)], add.dash_line_unverified_ranges("—Yes — said Jo Hale, smiling."))
        self.assertEqual([(5, 28)], add.dash_line_unverified_ranges("— Oui, dit, — répondit Paul."))
        self.assertEqual([(5, 28)], add.dash_line_unverified_ranges("— Oui, dit, — répondit Paul,"))
        self.assertEqual(
            [(5, 34)],
            add.dash_line_unverified_ranges("—Yes — no tag here — said Jo Hale,\nand left the room."),
        )

    def test_llm_only_repair_typed_preserves_wrapped_inner_single_quote_marks(self):
        chunk = "‘He yelled “run\nfast” at us,’ Tom said."
        params = LLMGenParams(
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
            model_system=False,
        )
        analysis = rqr.analyze_outer_quote_regions(chunk, auto_quote_roles=False)
        self.assertTrue(analysis.get("adopted_single_quote_spans"), analysis)
        model_reply = [
            {"type": "SPOKEN", "text": "He yelled"},
            {"type": "SPOKEN", "text": "“run fast”"},
            {"type": "SPOKEN", "text": "at us,"},
            {"type": "NARRATOR", "text": "Tom said."},
        ]
        client = _make_llm_client(model_reply)
        entries = segment_step.segment_chunk(client, "test-model", chunk, params, max_retries=1, quote_analysis=analysis)
        self.assertEqual(4, len(entries))
        self.assertEqual("“run fast”", entries[1]["text"])

    def test_llm_only_repair_typed_keeps_duplicate_inner_vs_outer_turns_distinct(self):
        chunk = "‘He yelled “run\nfast” at us,’ Tom said.\n\n“run fast”"
        params = LLMGenParams(
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
            model_system=False,
        )
        analysis = rqr.analyze_outer_quote_regions(chunk, auto_quote_roles=False)
        model_reply = [
            {"type": "SPOKEN", "text": "He yelled"},
            {"type": "SPOKEN", "text": "“run fast”"},
            {"type": "SPOKEN", "text": "at us,"},
            {"type": "NARRATOR", "text": "Tom said."},
            {"type": "SPOKEN", "text": "“run fast”"},
        ]
        client = _make_llm_client(model_reply)
        entries = segment_step.segment_chunk(client, "test-model", chunk, params, max_retries=1, quote_analysis=analysis)
        self.assertEqual(5, len(entries))
        self.assertEqual("“run fast”", entries[1]["text"])
        self.assertEqual("run fast", entries[4]["text"])

    def test_pos0_combined_divider_beside_moved_divider_adds_no_extra_pause(self):
        src = "〇 〇 〇\n\n[◆]\n\nHello world.\n\nNext line."
        rows = [
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Hello"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "world."},
            {"type": "NARRATOR", "text": "Next line."},
        ]
        reconciled = rdr.get_divider_reconciled_rows(src, rows)
        self.assertEqual("〇 〇 〇 [◆]", reconciled[0]["text"])
        self.assertEqual([(1, 500)], _get_pauses(reconciled))
        # Control: when NO divider moved, pos-0 combined divider still restores the book's pause.
        src_unmoved = "〇 〇 〇\n\n[◆]\n\nHello world.\n\n***\n\nNext line."
        rows_unmoved = [
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Hello world."},
            {"type": "NARRATOR", "text": "Next line."},
        ]
        reconciled_unmoved = rdr.get_divider_reconciled_rows(src_unmoved, rows_unmoved)
        self.assertEqual("〇 〇 〇\n\n[◆]", reconciled_unmoved[0]["text"])
        self.assertEqual([(0, 1000), (2, 500)], _get_pauses(reconciled_unmoved))
        # Control: reversed [◆]\n\n〇 〇 〇 at pos 0 is silent and does not consume a moved divider for a later gap.
        src_rev = "[◆]\n\n〇 〇 〇\n\nHello world.\n\n〇 〇 〇\n\n[◆]\n\nNext line."
        rows_rev = [
            {"type": "NARRATOR", "text": "[◆] 〇 〇 〇"},
            {"type": "NARRATOR", "text": "Hello world."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "line."},
        ]
        reconciled_rev = rdr.get_divider_reconciled_rows(src_rev, rows_rev)
        self.assertEqual([(3, 500)], _get_pauses(reconciled_rev))
        # Pos-0 ornament glued to the first sentence after a numeral stays silent beside a moved divider.
        rows_glued = [
            {"type": "NARRATOR", "text": "〇 〇 〇"},
            {"type": "NARRATOR", "text": "[◆] Hello"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "world."},
            {"type": "NARRATOR", "text": "Next line."},
        ]
        reconciled_glued = rdr.get_divider_reconciled_rows(src, rows_glued)
        self.assertEqual("[◆] Hello", reconciled_glued[1]["text"])
        self.assertEqual([(1, 500)], _get_pauses(reconciled_glued))
        # Two runs (pos 0 and pos 2) with one moved divider restore only the further run (2 == 2 pauses).
        src_two = "〇 〇 〇\n\n[◆]\n\nHello world.\n\n〇 〇 〇\n\n[◆]\n\nNext line."
        rows_two = [
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Hello world."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "line."},
        ]
        reconciled_two = rdr.get_divider_reconciled_rows(src_two, rows_two)
        self.assertEqual("〇 〇 〇\n\n[◆]", reconciled_two[0]["text"])
        self.assertEqual("〇 〇 〇 [◆]", reconciled_two[2]["text"])
        self.assertEqual([(0, 1000), (3, 500)], _get_pauses(reconciled_two))
        # When pos 0 already makes an inline typed pause (single-line or multi-line), pos 0 is not lacking
        # and does not steal the moved divider from pos 2.
        rows_two_inline = [
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆] ◆"},
            {"type": "NARRATOR", "text": "Hello world."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "line."},
        ]
        reconciled_inline = rdr.get_divider_reconciled_rows(src_two, rows_two_inline)
        self.assertEqual("〇 〇 〇 [◆]", reconciled_inline[2]["text"])
        self.assertEqual([(0, 1000), (3, 500)], _get_pauses(reconciled_inline))
        rows_two_multiline = [
            {"type": "NARRATOR", "text": "〇 〇 〇"},
            {"type": "NARRATOR", "text": "◆ Hello world."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "line."},
        ]
        reconciled_multiline = rdr.get_divider_reconciled_rows(src_two, rows_two_multiline)
        self.assertEqual("〇 〇 〇 [◆]", reconciled_multiline[2]["text"])
        self.assertEqual([(0, 1000), (3, 500)], _get_pauses(reconciled_multiline))
        # A leading ornament before audible `〇 〇 〇` on the same line does not mask a later inline pause.
        for lead_src, lead_pos0 in (
            (src_two, "◆ 〇 〇 〇 [◆] ◆"),
            ("◆\n\n〇 〇 〇\n\n[◆]\n\nHello world.\n\n〇 〇 〇\n\n[◆]\n\nNext line.", "◆ 〇 〇 〇 [◆] [◆] ◆"),
        ):
            with self.subTest(lead_pos0=lead_pos0):
                rows_lead = [
                    {"type": "NARRATOR", "text": lead_pos0},
                    {"type": "NARRATOR", "text": "Hello world."},
                    {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
                    {"type": "NARRATOR", "text": "Next"},
                    {"type": "NARRATOR", "text": "***"},
                    {"type": "NARRATOR", "text": "line."},
                ]
                reconciled_lead = rdr.get_divider_reconciled_rows(lead_src, rows_lead)
                self.assertEqual("〇 〇 〇 [◆]", reconciled_lead[2]["text"])
                self.assertEqual([(0, 1000), (3, 500)], _get_pauses(reconciled_lead))
        # Nonverbal prefixes before a pos-0 ornament (same line or prior line) produce no audible pos-0 pause,
        # so pos 0 remains lacking and pos 2 still restores the book's second pause.
        for label, silent_pos0_rows in (
            ("same-line nonverbal prefix", [{"type": "NARRATOR", "text": "— [◆] ◆"}, {"type": "NARRATOR", "text": "Hello world."}]),
            ("prior-line nonverbal prefix", [{"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "[◆] [◆] ◆ Hello world."}]),
            ("same-entry multiline nonverbal prefix", [{"type": "NARRATOR", "text": "—\n[◆] [◆] ◆ Hello world."}]),
            ("leading ornament before zeros without trailing pause", [{"type": "NARRATOR", "text": "◆ [◆] 〇 〇 〇"}, {"type": "NARRATOR", "text": "Hello world."}]),
            ("leading ornament line glued above first words without prior text", [{"type": "NARRATOR", "text": "[◆]\n[◆] [◆] Hello world."}]),
            ("glued ornament after zeros stays silent beside moved divider", [{"type": "NARRATOR", "text": "〇 〇 〇"}, {"type": "NARRATOR", "text": "[◆] Hello world."}]),
        ):
            with self.subTest(silent_pos0=label):
                rows_nv = [
                    *silent_pos0_rows,
                    {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
                    {"type": "NARRATOR", "text": "Next"},
                    {"type": "NARRATOR", "text": "***"},
                    {"type": "NARRATOR", "text": "line."},
                ]
                reconciled_nv = rdr.get_divider_reconciled_rows(src_two, rows_nv)
                self.assertEqual("〇 〇 〇\n\n[◆]", reconciled_nv[-4]["text"])
                self.assertEqual([(2, 1000), (3, 500)], _get_pauses(reconciled_nv))
        # Inline divider after the first word belongs to pos 1 rather than pos 0, so pos 0 stays lacking.
        rows_after_word = [
            {"type": "NARRATOR", "text": "◆ [◆] 〇 〇 〇 Hello ◆ world."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next line."},
        ]
        reconciled_after_word = rdr.get_divider_reconciled_rows(src_two, rows_after_word)
        self.assertEqual("〇 〇 〇\n\n[◆]", reconciled_after_word[1]["text"])
        self.assertEqual([(1, 1000), (2, 1000)], _get_pauses(reconciled_after_word))
        # Standalone ornament on a later line inside the first-word entry belongs after words, not pos 0.
        rows_after_word_line = [
            {"type": "NARRATOR", "text": "Hello\n[◆]\nworld."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next line."},
        ]
        reconciled_after_word_line = rdr.get_divider_reconciled_rows(src_two, rows_after_word_line)
        self.assertEqual("〇 〇 〇\n\n[◆]", reconciled_after_word_line[1]["text"])
        self.assertEqual([(1, 1000), (2, 1000)], _get_pauses(reconciled_after_word_line))
        # Prior-line audible `〇 〇 〇` turns a leading ornament on the unrepaired first-word line into a pos-0 pause.
        rows_unrepaired_multi = [
            {"type": "NARRATOR", "text": "〇 〇 〇"},
            {"type": "NARRATOR", "text": "◆ [◆] ◆ Hello world."},
            {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
            {"type": "NARRATOR", "text": "Next"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "line."},
        ]
        reconciled_unrepaired_multi = rdr.get_divider_reconciled_rows(src_two, rows_unrepaired_multi)
        self.assertEqual("〇 〇 〇 [◆]", reconciled_unrepaired_multi[2]["text"])
        self.assertEqual([(0, 1000), (3, 500)], _get_pauses(reconciled_unrepaired_multi))
        # Separate nonverbal rows after audible `〇 〇 〇` already emit a pos-0 pause, and displaced pos-0
        # dash dividers that restore `〇 〇 〇` ahead of `[◆]` do not also consume the moved divider for pos 2.
        for label, div_src, div_pos0_rows, expected_pauses, expected_first_repair in (
            ("nonverbal dash row after zeros", src_two,
             [{"type": "NARRATOR", "text": "〇 〇 〇"}, {"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "Hello world."}],
             [(0, 500), (3, 500)], "[◆]"),
            ("nonverbal ellipsis row after zeros", src_two,
             [{"type": "NARRATOR", "text": "〇 〇 〇"}, {"type": "NARRATOR", "text": "…"}, {"type": "NARRATOR", "text": "Hello world."}],
             [(0, 500), (3, 500)], "…"),
            ("displaced single dash restoring zeros", src_two,
             [{"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "Hello world."}],
             [(0, 500), (3, 500)], "[◆]"),
            ("displaced double dash restoring zeros", src_two,
             [{"type": "NARRATOR", "text": "— —"}, {"type": "NARRATOR", "text": "Hello world."}],
             [(0, 500), (3, 500)], "[◆]"),
            ("displaced leading dash with glued ornament restoring zeros",
             "***\n\n〇 〇 〇\n\n[◆]\n\nHello world.\n\n〇 〇 〇\n\n[◆]\n\nNext line.",
             [{"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "[◆] Hello world."}],
             [(0, 1000), (3, 500)], "〇 〇 〇"),
            ("non-displaced dash before glued ornament restores pos-0 pause", src_two,
             [{"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "[◆] Hello world."}],
             [(0, 1000), (3, 500)], "[◆]\n\nHello world."),
            ("non-displaced dash-zeros-dash restores pos-0 pause",
             "〇 〇 〇\n\n[◆]\n\n〇 〇 〇\n\nHello world.\n\n〇 〇 〇\n\n[◆]\n\nNext line.",
             [{"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "〇 〇 〇"},
              {"type": "NARRATOR", "text": "— Hello world."}],
             [(0, 500), (3, 500)], "[◆]"),
            ("non-displaced dash-zeros-newline-dash restores pos-0 pause",
             "〇 〇 〇\n\n[◆]\n\n〇 〇 〇\n\nHello world.\n\n〇 〇 〇\n\n[◆]\n\nNext line.",
             [{"type": "NARRATOR", "text": "—"}, {"type": "NARRATOR", "text": "〇 〇 〇"},
              {"type": "NARRATOR", "text": "—\nHello world."}],
             [(0, 500), (3, 500)], "[◆]"),
        ):
            with self.subTest(pos0_pause=label):
                rows_p = [
                    *div_pos0_rows,
                    {"type": "NARRATOR", "text": "〇 〇 〇 [◆]"},
                    {"type": "NARRATOR", "text": "Next"},
                    {"type": "NARRATOR", "text": "***"},
                    {"type": "NARRATOR", "text": "line."},
                ]
                reconciled_p = rdr.get_divider_reconciled_rows(div_src, rows_p)
                self.assertEqual("〇 〇 〇 [◆]", reconciled_p[-4]["text"])
                self.assertEqual(expected_first_repair, reconciled_p[1]["text"])
                self.assertEqual(expected_pauses, _get_pauses(reconciled_p))
        # Nonverbal non-ornament text before a pos-0 ornament stays silent and does not count as audible text.
        src_silent_dash = "—\n\n[◆]\n\nHello world.\n\nNext line."
        rows_silent_dash = [
            {"type": "NARRATOR", "text": "— [◆]"},
            {"type": "NARRATOR", "text": "Hello"},
            {"type": "NARRATOR", "text": "***"},
            {"type": "NARRATOR", "text": "world."},
            {"type": "NARRATOR", "text": "Next line."},
        ]
        reconciled_silent_dash = rdr.get_divider_reconciled_rows(src_silent_dash, rows_silent_dash)
        self.assertEqual("—\n\n[◆]", reconciled_silent_dash[0]["text"])
        self.assertEqual([(1, 500)], _get_pauses(reconciled_silent_dash))

    @given(
        first_word=st.sampled_from(("run", "stay", "come", "stop")),
        second_word=st.sampled_from(("fast", "now", "here", "close")),
        sep=st.sampled_from(("\n", "\r\n", "\n  ", "  \n\t")),
    )
    @example(first_word="run", second_word="fast", sep="\n")
    def test_property_wrapped_inner_quote_keeps_marks_in_llm_mode(self, first_word, second_word, sep):
        chunk = f"‘He yelled “{first_word}{sep}{second_word}” at us,’ Tom said."
        params = LLMGenParams(
            segmentation="llm", quoted_must_be_spoken=True, unquoted_must_be_narrator=True, model_system=False,
        )
        analysis = rqr.analyze_outer_quote_regions(chunk, auto_quote_roles=False)
        model_reply = [
            {"type": "SPOKEN", "text": "He yelled"},
            {"type": "SPOKEN", "text": f"“{first_word} {second_word}”"},
            {"type": "SPOKEN", "text": "at us,"},
            {"type": "NARRATOR", "text": "Tom said."},
        ]
        client = _make_llm_client(model_reply)
        entries = segment_step.segment_chunk(client, "test-model", chunk, params, max_retries=1, quote_analysis=analysis)
        self.assertEqual(f"“{first_word} {second_word}”", entries[1]["text"])

    def test_process_state_keys_remain_intact(self):
        self.assertIn("voicelab", core.process_state)
        self.assertIn("script", core.process_state)


if __name__ == "__main__":
    unittest.main()
