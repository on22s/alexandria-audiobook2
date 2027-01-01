"""Hypothesis property tests for three-pass checkpoint resume validation (#3916).

Kept in its own module so existing Windows-CI test modules stay free of
top-level ``hypothesis`` imports. Uses ``tests.hypothesis_profile`` for
bounded, deterministic CI execution; run with ``HYPOTHESIS_PROFILE=thorough``
for deeper local exploration.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from generate_script import LLMGenParams
from lilia_turn_slip import build_recheck_plan, get_rows_with_speakers
import three_pass_generate as tp
from tests import hypothesis_profile
from tests import test_lilia_turn_slip as pages       # its classes by name would be collected here a second time
from tests.test_three_pass_checkpoint_recovery import delivery_client
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


def _diagnostic_case_strategy():
    @st.composite
    def build(draw):
        chunk_count = draw(st.integers(min_value=1, max_value=8))
        raw_counts = draw(st.lists(st.integers(min_value=1, max_value=4),
                                   min_size=chunk_count, max_size=chunk_count))
        failed_indices = sorted(draw(st.sets(st.integers(min_value=0, max_value=chunk_count - 1),
                                             min_size=1, max_size=chunk_count)))
        return raw_counts, failed_indices
    return build()


def _build_diagnostic_checkpoint(raw_counts, failed_indices, *,
                                 include_counts=True, include_resolutions=True,
                                 stage='segment_incomplete'):
    failed_set = set(failed_indices)
    chunk_counts = [0 if index in failed_set else count for index, count in enumerate(raw_counts)]
    segmented = [
        {'type': 'NARRATOR', 'text': f'Chunk {chunk_idx + 1} row {row_idx + 1}.'}
        for chunk_idx, count in enumerate(chunk_counts)
        for row_idx in range(count)
    ]
    first_failed = failed_indices[0]
    true_resume_entries = sum(chunk_counts[:first_failed])
    checkpoint = {
        'stage': stage,
        'chunks_done': len(raw_counts),
        'segmented': segmented,
        'named': [],
        'annotated': [],
        'diagnostic_failures': [{'pass': 'segment', 'chunk': index + 1} for index in failed_indices],
        'diagnostic_segment_resume': {
            'chunks_done': first_failed,
            'segmented_entries': true_resume_entries,
        },
    }
    if include_counts:
        checkpoint['segment_chunk_counts'] = list(chunk_counts)
    if include_resolutions:
        checkpoint['resolutions'] = ['fail' if index in failed_set else 'clean'
                                     for index in range(len(raw_counts))]
    return checkpoint, chunk_counts, true_resume_entries


class ThreePassResumePropertyTests(unittest.TestCase):
    @given(
        case=_diagnostic_case_strategy(),
        include_counts=st.booleans(),
        include_resolutions=st.booleans(),
        stage=st.sampled_from(('segment_incomplete', 'segment', 'done')),
    )
    @example(case=([1, 1, 1, 1], [2]), include_counts=True, include_resolutions=False, stage='segment_incomplete')
    @example(case=([1, 1, 1, 1], [2]), include_counts=False, include_resolutions=False, stage='segment_incomplete')
    @example(case=([2, 3, 1, 2], [2]), include_counts=True, include_resolutions=True, stage='segment_incomplete')
    @example(case=([1, 2], [0]), include_counts=False, include_resolutions=True, stage='segment_incomplete')
    @example(case=([2, 2, 1], [2]), include_counts=False, include_resolutions=False, stage='segment_incomplete')
    def test_valid_diagnostic_checkpoint_accepted_and_invalid_resume_entries_refused(
            self, case, include_counts, include_resolutions, stage):
        raw_counts, failed_indices = case
        checkpoint, _, true_entries = _build_diagnostic_checkpoint(
            raw_counts, failed_indices,
            include_counts=include_counts,
            include_resolutions=include_resolutions,
            stage=stage,
        )
        chunk_count = len(raw_counts)
        tp.validate_three_pass_checkpoint(checkpoint, chunk_count)

        total_rows = len(checkpoint['segmented'])
        resume_chunks = failed_indices[0]
        succeeded_after = chunk_count - resume_chunks - len(failed_indices)

        for candidate in range(total_rows + 1):
            mutated = {
                **checkpoint,
                'diagnostic_segment_resume': {
                    'chunks_done': resume_chunks,
                    'segmented_entries': candidate,
                },
            }
            if include_counts:
                should_accept = candidate == true_entries
            else:
                should_accept = (
                    (resume_chunks > 0 or candidate == 0)
                    and (succeeded_after > 0 or candidate == total_rows)
                    and resume_chunks <= candidate <= total_rows - succeeded_after
                )
            if should_accept:
                tp.validate_three_pass_checkpoint(mutated, chunk_count)
            else:
                with self.assertRaises(ValueError):
                    tp.validate_three_pass_checkpoint(mutated, chunk_count)

    @given(case=_diagnostic_case_strategy())
    @example(case=([1, 1, 1, 1], [2]))
    @example(case=([2, 1, 1, 2], [2]))
    def test_segment_chunk_counts_zero_mismatch_refused_even_when_sums_match(self, case):
        raw_counts, failed_indices = case
        checkpoint, chunk_counts, _ = _build_diagnostic_checkpoint(
            raw_counts, failed_indices, include_counts=True, include_resolutions=False)
        chunk_count = len(raw_counts)
        failed_set = set(failed_indices)
        succeeded_indices = [i for i in range(chunk_count) if i not in failed_set]

        # Move a succeeded chunk's count onto another chunk (leaving 0 on a non-failed chunk).
        if len(succeeded_indices) >= 2:
            src, dst = succeeded_indices[0], succeeded_indices[-1]
            tampered_counts = list(chunk_counts)
            tampered_counts[dst] += tampered_counts[src]
            tampered_counts[src] = 0
            mutated = {
                **checkpoint,
                'segment_chunk_counts': tampered_counts,
                'diagnostic_segment_resume': {
                    'chunks_done': failed_indices[0],
                    'segmented_entries': sum(tampered_counts[:failed_indices[0]]),
                },
            }
            with self.assertRaises(ValueError):
                tp.validate_three_pass_checkpoint(mutated, chunk_count)

        # Move 1 row from a succeeded chunk onto a failed chunk (leaving >0 on a failed chunk).
        if succeeded_indices:
            src = succeeded_indices[0]
            dst = failed_indices[0]
            tampered_counts = list(chunk_counts)
            tampered_counts[src] -= 1
            tampered_counts[dst] += 1
            mutated = {
                **checkpoint,
                'segment_chunk_counts': tampered_counts,
                'diagnostic_segment_resume': {
                    'chunks_done': failed_indices[0],
                    'segmented_entries': sum(tampered_counts[:failed_indices[0]]),
                },
            }
            with self.assertRaises(ValueError):
                tp.validate_three_pass_checkpoint(mutated, chunk_count)

    @given(
        case=_diagnostic_case_strategy(),
        flip_index=st.integers(min_value=0, max_value=7),
    )
    @example(case=([1, 1, 1, 1], [2]), flip_index=2)
    @example(case=([1, 1, 1, 1], [2]), flip_index=1)
    def test_resolutions_mismatch_and_duplicate_failed_chunk_refused(self, case, flip_index):
        raw_counts, failed_indices = case
        checkpoint, _, _ = _build_diagnostic_checkpoint(
            raw_counts, failed_indices, include_counts=True, include_resolutions=True)
        chunk_count = len(raw_counts)
        target = flip_index % chunk_count

        bad_resolutions = list(checkpoint['resolutions'])
        bad_resolutions[target] = 'clean' if bad_resolutions[target] == 'fail' else 'fail'
        with self.assertRaises(ValueError):
            tp.validate_three_pass_checkpoint({**checkpoint, 'resolutions': bad_resolutions}, chunk_count)

        dup_failures = [*checkpoint['diagnostic_failures'], {'pass': 'segment', 'chunk': failed_indices[0] + 1}]
        with self.assertRaises(ValueError):
            tp.validate_three_pass_checkpoint({**checkpoint, 'diagnostic_failures': dup_failures}, chunk_count)

    @given(
        rows_per_chunk=st.lists(st.integers(min_value=1, max_value=2), min_size=2, max_size=4),
        failed_mask=st.integers(min_value=1, max_value=15),
    )
    @example(rows_per_chunk=[1, 1, 1, 1], failed_mask=4)
    @example(rows_per_chunk=[2, 1, 1, 2], failed_mask=4)
    def test_end_to_end_collect_all_failures_resume_parity_and_tamper_refusal(
            self, rows_per_chunk, failed_mask):
        chunk_count = len(rows_per_chunk)
        failed_indices = {i for i in range(chunk_count) if (failed_mask >> i) & 1}
        if not failed_indices:
            failed_indices = {chunk_count - 1}
        paragraphs = [
            (f'Chunk{i}Line0SteadyLanternWatch.' if row_count == 1
             else f'Chunk{i}Line0. Chunk{i}Line1Watch.')
            for i, row_count in enumerate(rows_per_chunk)
        ]
        source = '\n\n'.join(paragraphs)
        chunk_size = max(len(p) for p in paragraphs) + 2
        chunks = [r['text'] for r in tp.split_into_chunk_records(source, max_size=chunk_size)]
        self.assertEqual(paragraphs, chunks)
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')

        def make_rows(chunk):
            return [{'type': 'NARRATOR', 'text': part} for part in chunk.split()]

        with tempfile.TemporaryDirectory() as tmp:
            clean_out = str(Path(tmp) / 'clean.json')
            diag_out = str(Path(tmp) / 'diag.json')

            with contextlib.redirect_stdout(io.StringIO()), \
                 patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively',
                              side_effect=lambda c, m, ch, p, **kw: make_rows(ch)):
                clean_result = tp.run_three_pass(
                    delivery_client(), 'fixture', source, params, chunk_size,
                    output_path=clean_out, collect_all_failures=True)

            def failing_first_run(client, model, chunk, call_params, **kwargs):
                idx = chunks.index(chunk)
                if idx in failed_indices:
                    kwargs['failure_sink'].append({'low_source_token_recall'})
                    return []
                return make_rows(chunk)

            with contextlib.redirect_stdout(io.StringIO()), \
                 patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively', side_effect=failing_first_run):
                tp.run_three_pass(
                    delivery_client(), 'fixture', source, params, chunk_size,
                    output_path=diag_out, collect_all_failures=True)

            cp_path = Path(tp.three_pass_checkpoint_path(diag_out))
            saved_raw = cp_path.read_text(encoding='utf-8')
            saved = json.loads(saved_raw)
            tp.validate_three_pass_checkpoint(saved, chunk_count)

            true_entries = saved['diagnostic_segment_resume']['segmented_entries']
            total_rows = len(saved['segmented'])
            bad_entries = true_entries + 1 if true_entries < total_rows else max(0, true_entries - 1)
            if bad_entries == true_entries:
                bad_entries = 1
            tampered = json.loads(saved_raw)
            tampered['diagnostic_segment_resume']['segmented_entries'] = bad_entries
            tampered_raw = json.dumps(tampered)
            cp_path.write_text(tampered_raw, encoding='utf-8')
            with patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively') as segment:
                with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                    tp.run_three_pass(
                        delivery_client(), 'fixture', source, params, chunk_size,
                        output_path=diag_out, collect_all_failures=True)
                segment.assert_not_called()
            self.assertEqual(tampered_raw, cp_path.read_text(encoding='utf-8'))

            cp_path.write_text(saved_raw, encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()), \
                 patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively',
                              side_effect=lambda c, m, ch, p, **kw: make_rows(ch)):
                resumed_result = tp.run_three_pass(
                    delivery_client(), 'fixture', source, params, chunk_size,
                    output_path=diag_out, collect_all_failures=True)
            self.assertEqual(clean_result, resumed_result)
            final_cp = json.loads(cp_path.read_text(encoding='utf-8'))
            self.assertEqual(rows_per_chunk, final_cp['segment_chunk_counts'])
            self.assertEqual([], final_cp['diagnostic_failures'])
            self.assertEqual('complete',
                             json.loads(Path(tp.three_pass_manifest_path(diag_out)).read_text(encoding='utf-8'))['status'])


# What can stand between two quotations of one paragraph, and whether the first speaker must go on. {a} and {b}
# are the two speakers, {he} is the first one's pronoun.
_BETWEEN_QUOTES = {
    ",” said {a}, “": True, ",” {he} said, “": True, "?” {a} asked, “": True, ",” said {a} quietly, “": True,
    "?” asked {a}. “": False, ",” said {a}. The door shut. “": False, ",” said {a}.-- “": False, ",” said {a}; “": False,
    ",” said {a}—“": False, ".” “": False, ",” and {b} said, “": False, ",” then {b} said, “": False,
    ",” said {a}, upon {b} saying “": False, ",” said {a}, and the other, “": False,
    "—” {a} began, but {b} cut in, “": False, "—” {he} began; and then {b}, who had heard it all, replied: “": False,
    "—” {a} began, as {b} cut in, “": False, "—” {b} began to pack. “": False, "!” {b} went on packing. “": False,
    "—” {b} interrupted. “": False}


@st.composite
def _draw_paragraph(draw):
    """-> (a paragraph of one to five quotations, who really says each)."""
    who, spoken, page = draw(st.sampled_from(("Olaf", "Nita"))), [], "“Line 0"
    spoken.append(who.upper())
    for number, between in enumerate(draw(st.lists(st.sampled_from(sorted(_BETWEEN_QUOTES)), max_size=4)), 1):
        after = who if _BETWEEN_QUOTES[between] else draw(st.sampled_from(("Olaf", "Nita")))
        page += between.format(a=who, b=after, he={"Olaf": "he", "Nita": "she"}[who]) + f"Line {number}"
        spoken.append(after.upper())
        who = after
    return page + ".”\n", spoken


_SPOKEN_WORDS = st.text(alphabet="aéİz 012…'!", max_size=18)


class TurnSlipBoundaryProperties(unittest.TestCase):
    """The free repair of split paragraphs (#4633) on pages whose real speakers are known."""

    @given(words=st.lists(st.tuples(_SPOKEN_WORDS, _SPOKEN_WORDS), min_size=1, max_size=4),
           reverse=st.booleans(), settled=st.sets(st.sampled_from([0, 2])))
    @example(words=[("Come", "stay")], reverse=False, settled=set())
    @example(words=[("Wait", "wait")], reverse=True, settled={0})
    def test_only_an_unambiguous_join_changes_a_split_paragraph(self, words, reverse, settled):
        """A shared surname cannot choose between two speakers, even with different titles."""
        pair = ["MR JON BERG", "MRS IVA BERG"]
        if reverse:
            pair.reverse()
        for tag, who in (("said Jon,", "MR JON BERG"), ("Iva said,", "MRS IVA BERG"),
                         ("said Berg,", None), ("said Dale,", None), ("said Jon.", None),
                         ("said Iva,\n\n", None), ("the bell rang,", None)):
            source, entries, speakers, expected, protected = [], [], [], {}, set()
            for n, (left, right) in enumerate(words):
                offset = len(entries)
                left, right = f"Wait {n} {left},", f"then {right} go."
                source.append(f"“{left}” {tag} “{right}”")
                entries.extend([{"type": "SPOKEN", "text": left}, {"type": "NARRATOR", "text": tag.strip()},
                                {"type": "SPOKEN", "text": right}])
                speakers.extend([pair[0], "NARRATOR", pair[1]])
                protected.update(offset + index for index in settled)
                if who:
                    change = offset + (2 if who == pair[0] else 0)
                    if change not in protected:
                        expected[change] = who
            page = "\n\n".join(source)
            named = [dict(row, speaker=who) for row, who in zip(entries, speakers, strict=True)]
            before = copy.deepcopy((entries, speakers, named))
            plan = build_recheck_plan(entries, speakers, page, protected, asks=False)
            after = plan["found"]["speakers"]
            rows, changed = get_rows_with_speakers(named, after)
            self.assertEqual(before, (entries, speakers, named))
            self.assertEqual(expected, plan["repairs"], tag)
            self.assertEqual({i: named[i] for i in expected}, changed)
            self.assertEqual([dict(row, speaker=expected.get(i, row["speaker"])) for i, row in enumerate(named)], rows)
            self.assertEqual({}, build_recheck_plan(entries, after, page, protected, asks=False)["repairs"])

    @staticmethod
    def get_repairs(page, spoken, settled=()):
        """-> (entry types, speakers before, {entry index: new speaker}, the plan of a second repair)."""
        page, spoken = pages.SplitRepairTests.GENDERS + page, pages.SplitRepairTests.KNOWN + spoken
        entries = pages.get_page_entries(page)
        speakers = pages.get_speakers(entries, spoken)
        repairs = build_recheck_plan(entries, speakers, page, settled, asks=False)["repairs"]
        after = [repairs.get(index, who) for index, who in enumerate(speakers)]
        return ([entry["type"] for entry in entries], speakers, repairs,
                build_recheck_plan(entries, after, page, settled, asks=False)["repairs"])

    @given(end=st.sampled_from((".", ". He sat down.", ".--", ";", "—")))
    @example(end=".")
    def test_a_tag_that_ends_before_a_reply_cannot_reassign_the_reply(self, end):
        tag = f"asked Olaf{end}"
        page = f"“Can you hear me?” {tag} “Yes, I can hear you now.”"
        rows = [{"type": "SPOKEN", "text": "Can you hear me?"},
                {"type": "NARRATOR", "text": tag},
                {"type": "SPOKEN", "text": "Yes, I can hear you now."}]
        plan = build_recheck_plan(rows, ["OLAF", "NARRATOR", "NITA"], page, asks=False)
        self.assertEqual({}, plan["repairs"])

    @given(paragraph=_draw_paragraph())
    @example(paragraph=("“Can you hear me?” asked Olaf. “Yes, I can hear you now.”\n", ["OLAF", "NITA"]))
    @example(paragraph=("“Come,” said Olaf, “it is late,” and Nita said, “No.”\n", ["OLAF", "OLAF", "NITA"]))
    def test_a_right_paragraph_is_never_changed(self, paragraph):
        self.assertEqual({}, self.get_repairs(*paragraph)[2])

    @given(paragraph=_draw_paragraph())
    @example(paragraph=("“But I—” Olaf began, but Nita cut in, “No!”\n", ["OLAF", "NITA"]))
    def test_no_tag_speaks_against_a_right_speaker(self, paragraph):
        page, spoken = pages.SplitRepairTests.GENDERS + paragraph[0], pages.SplitRepairTests.KNOWN + paragraph[1]
        entries = pages.get_page_entries(page)
        found = build_recheck_plan(entries, pages.get_speakers(entries, spoken), page, asks=False)["found"]
        self.assertEqual([], [index for index, cues in found["cues"].items() if "tag" in cues])

    @given(paragraph=_draw_paragraph(), names=st.lists(st.sampled_from(("OLAF", "NITA", "PETER", "UNKNOWN")), min_size=5,
                                                       max_size=5), settled=st.sets(st.integers(12, 24), max_size=3))
    @example(paragraph=("“It is far,” said Nita, “and it is cold.”\n", ["NITA", "NITA"]),
             names=["OLAF", "NITA"] * 2 + ["OLAF"], settled=set())
    @example(paragraph=("“Come,” he said, “quickly!” Olaf went on packing. "
                        "“Stay,” he said, “still,” said Olaf quietly, “please.”\n",
                        ["OLAF", "OLAF", "OLAF", "OLAF", "OLAF"]),
             names=["NITA", "OLAF", "NITA", "OLAF", "OLAF"], settled=set())
    def test_a_repair_only_spreads_a_speaker_of_the_paragraph(self, paragraph, names, settled):
        page, real = paragraph
        types, before, repairs, again = self.get_repairs(page, names[:len(real)], settled)
        self.assertEqual({}, again)
        for index, who in repairs.items():
            self.assertEqual("SPOKEN", types[index])
            self.assertNotIn(index, settled)
            self.assertIn(who, set(names[:len(real)]) - {before[index], "UNKNOWN"})


if __name__ == '__main__':
    unittest.main()
