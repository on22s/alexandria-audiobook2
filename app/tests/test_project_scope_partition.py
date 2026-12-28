"""A scope preview must never guess chunk provenance or change authored rows."""
import copy
import unittest
from unittest.mock import patch

import project
from project import group_into_chunks
from project_scope_partition import get_scope_partition
from tests.refactor_patch_helpers import get_project_family, patch_family


class ScopePartitionTests(unittest.TestCase):
    def fixture(self, entries=None):
        script = entries or [{'speaker': 'NARRATOR', 'text': 'Chapter One', 'instruct': ''},
            {'speaker': 'ALICE', 'text': 'First synthetic line.', 'instruct': ''},
            {'speaker': 'NARRATOR', 'text': 'Chapter Two', 'instruct': ''},
            {'speaker': 'ALICE', 'text': 'Retained synthetic line.', 'instruct': ''}]
        chunks = [{**row, 'id': i, 'uid': f'uid-{i}', 'status': 'done',
                   'audio_path': f'{i}.wav', 'take': 4} for i, row in enumerate(group_into_chunks(script))]
        return script, chunks

    def test_exact_suffix_provenance_preserves_all_caller_bytes_and_take_fields(self):
        script, chunks = self.fixture(); before = copy.deepcopy((script, chunks))
        plan = get_scope_partition(script, chunks, 2)
        self.assertEqual({'script_start': 2, 'chunk_start': 2, 'source_entry_indices': [[0], [1]],
                          'literal_policy_rebind_required': False}, plan)
        self.assertEqual(before, (script, chunks))

    def test_merged_entry_boundary_is_refused_instead_of_regenerating_saved_audio(self):
        script, chunks = self.fixture([{'speaker': 'ALICE', 'text': text, 'instruct': ''}
                                      for text in ['First line.', 'Second line.', 'Third line.']])
        with self.assertRaisesRegex(ValueError, 'splits a saved chunk'):
            get_scope_partition(script, chunks, 1)

    def test_identity_or_authored_drift_and_invalid_selection_are_refused(self):
        for edit in ({'uid': 'uid-0'}, {'id': 0}, {'id': True}, {'text': 'Edited words.'},
                     {'instruct': 'Changed direction'}, {'pause_after': 900}):
            with self.subTest(edit=edit):
                script, chunks = self.fixture(); chunks[2].update(edit)
                with self.assertRaises(ValueError):get_scope_partition(script, chunks, 2)
        script, chunks = self.fixture()
        for value in (0, -1, True, 4, '2'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                get_scope_partition(script, chunks, value)

    def test_malformed_script_text_is_a_refusal_before_grouping(self):
        for value in (None, 7, ['unexpected'], {'text': 'nested'}):
            with self.subTest(value=value):
                script, chunks = self.fixture(); script[2]['text'] = value
                with self.assertRaises(ValueError):get_scope_partition(script, chunks, 2)

    def test_literal_boundary_requires_a_new_scope_proof_and_retains_original_policy(self):
        from literal_policy import bind_literal_policy, CHUNK_POLICY_KEY
        script, _ = self.fixture()
        source = ' '.join(row['text'] for row in script)
        script = bind_literal_policy(source, script)
        script, chunks = self.fixture(script)
        before = copy.deepcopy((script, chunks))
        plan = get_scope_partition(script, chunks, 2)
        self.assertTrue(plan['literal_policy_rebind_required'])
        self.assertEqual([[0], [1]], plan['source_entry_indices'])
        self.assertEqual(before, (script, chunks))
        chunks[2][CHUNK_POLICY_KEY]['source_policy_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'no longer match'):
            get_scope_partition(script, chunks, 2)

    def test_legacy_long_paragraph_layout_is_recognised_for_scope(self):
        # #2476 F2: the same pre-sentence-cut layout must pass the scope
        # partition's boundary check, and the suffix grouping must reuse the
        # matched legacy profile rather than the current sentence cuts.
        text = (
            "The rain fell hard against the window while the old house settled "
            "and the wind pushed at every shutter. Mara counted the drops on the "
            "glass and waited for the storm to pass before she lit the lamp. "
            "Then she left the room without a word, and the door closed behind "
            "her. Outside the road turned to mud and the last cart of the day "
            "rolled slowly toward the village, its wheels throwing water. "
            "Nobody followed her that night, and the house stayed quiet until "
            "morning. " * 3)
        script = [{'speaker': 'NARRATOR', 'text': 'Prelude.', 'instruct': ''},
                  {'speaker': 'ALICE', 'text': text, 'instruct': ''}]
        legacy = group_into_chunks(script, include_source_indices=True,
                                   sentence_cuts=False)
        current = group_into_chunks(script, include_source_indices=True)
        self.assertGreater(len(legacy), 2)
        self.assertNotEqual([row['text'] for row in legacy],
                            [row['text'] for row in current])
        chunks = [{**row, 'id': i, 'uid': f'legacy-{i}', 'status': 'done',
                   'audio_path': f'{i}.wav'}
                  for i, row in enumerate(legacy)]
        before = copy.deepcopy((script, chunks))
        plan = get_scope_partition(script, chunks, 1)
        self.assertEqual({'script_start': 1, 'chunk_start': 1,
                          'literal_policy_rebind_required': False}, {
            key: plan[key] for key in
            ('script_start', 'chunk_start', 'literal_policy_rebind_required')})
        self.assertEqual(len(legacy) - 1, len(plan['source_entry_indices']))
        self.assertTrue(all(indices == [0]
                            for indices in plan['source_entry_indices']))
        self.assertEqual(before, (script, chunks))
        edited = copy.deepcopy(chunks)
        edited[-1]['text'] = 'Editor correction.'
        with self.assertRaisesRegex(ValueError, 'no longer match'):
            get_scope_partition(script, edited, 1)

    def test_legacy_spoken_flags_preserve_scope_and_delivery_layouts(self):
        from delivery_review import get_delivery_retry_chunks

        for first, second in ((1, {}), (0, {}), ('true', {'spoken': 'false'}),
                              (1, {'spoken': 0}), (None, {})):
            script = [{'speaker': 'NARRATOR', 'text': 'Rain fell.', 'instruct': '',
                       'spoken': first},
                      {'speaker': 'NARRATOR', 'text': 'Wind rose.', 'instruct': '', **second}]
            legacy = group_into_chunks(script, include_source_indices=True,
                                       coalesce_unlocated=False)
            self.assertEqual(2, len(legacy))
            self.assertEqual(1, len(group_into_chunks(script)))
            chunks = [dict(row, id=i, uid=f'legacy-{i}', status='done',
                           audio_path=f'{i}.wav') for i, row in enumerate(legacy)]
            with self.subTest(first=first, second=second, caller='scope'):
                plan = get_scope_partition(script, chunks, 1)
                self.assertEqual(1, plan['chunk_start'])
                self.assertEqual([[0]], plan['source_entry_indices'])
            with self.subTest(first=first, second=second, caller='delivery'):
                self.assertEqual(chunks, get_delivery_retry_chunks(script, script, chunks))

    def test_pre_2495_sentence_layout_is_recognised_for_scope(self):
        # #2495: a layout saved after #2465 with the old abbreviation policy
        # must still pass the boundary check. Current grouping prefers the
        # abbreviation boundary, so only the historical profile matches.
        text = "word " * 97 + "roads at 5 p.m. The door closed."
        script = [{'speaker': 'NARRATOR', 'text': 'Prelude.', 'instruct': ''},
                  {'speaker': 'ALICE', 'text': text, 'instruct': ''}]
        legacy = group_into_chunks(script, include_source_indices=True,
                                   terminal_abbreviations=False)
        current = group_into_chunks(script, include_source_indices=True)
        self.assertEqual([8, 496, 21], [len(row['text']) for row in legacy])
        self.assertEqual([8, 500, 16], [len(row['text']) for row in current])
        self.assertNotEqual([row['text'] for row in legacy],
                            [row['text'] for row in current])
        chunks = [{**row, 'id': i, 'uid': f'pre-2495-{i}', 'status': 'done',
                   'audio_path': f'{i}.wav'}
                  for i, row in enumerate(legacy)]
        before = copy.deepcopy((script, chunks))
        plan = get_scope_partition(script, chunks, 1)
        self.assertEqual({'script_start': 1, 'chunk_start': 1,
                          'literal_policy_rebind_required': False}, {
            key: plan[key] for key in
            ('script_start', 'chunk_start', 'literal_policy_rebind_required')})
        self.assertEqual(len(legacy) - 1, len(plan['source_entry_indices']))
        self.assertTrue(all(indices == [0]
                            for indices in plan['source_entry_indices']))
        self.assertEqual(before, (script, chunks))
        edited = copy.deepcopy(chunks)
        edited[1]['text'] = 'Editor correction.'
        with self.assertRaisesRegex(ValueError, 'no longer match'):
            get_scope_partition(script, edited, 1)

    def test_pre_2546_company_layout_survives_scope_and_delivery(self):
        # #2546: layouts saved by main (68bd895) cut after "Vale Co." before
        # "And" and after an opening-quote "“Co.". With null and absent
        # spoken flags (#2541) both coalescing profiles stay candidates, and
        # each saved layout must still match exactly. The current layout cuts
        # before the quotation and keeps it whole (#2491).
        from delivery_review import get_delivery_retry_chunks
        from qwen_align import TTS_UNGUARDED_COMPANY_SUFFIXES

        texts = {
            'and': ('word ' * 95 + 'Vale Co. And Sons for a job. Then the door closed.',
                    [484, 41], [499, 26]),
            'quote': ('word ' * 93 + '“Co. The door closed behind the old clerk.” Then rain fell.',
                      [470, 54], [465, 59]),
        }
        for name, (text, saved_lengths, current_lengths) in texts.items():
            for spoken in ('absent', 'null'):
                for coalesce in (True, False):
                    first = {'speaker': 'NARRATOR', 'text': 'Rain fell.', 'instruct': ''}
                    if spoken == 'null':
                        first['spoken'] = None
                    script = [first,
                              {'speaker': 'NARRATOR', 'text': 'Wind rose.', 'instruct': ''},
                              {'speaker': 'NARRATOR', 'text': text, 'instruct': ''}]
                    saved = group_into_chunks(
                        script, include_source_indices=True,
                        coalesce_unlocated=coalesce, keep_together=False,
                        terminal_abbreviations=TTS_UNGUARDED_COMPANY_SUFFIXES)
                    heads = [21] if coalesce or spoken == 'absent' else [10, 10]
                    current = group_into_chunks(script, include_source_indices=True,
                                                coalesce_unlocated=coalesce)
                    with self.subTest(name=name, spoken=spoken, coalesce=coalesce):
                        self.assertEqual(heads + saved_lengths,
                                         [len(row['text']) for row in saved])
                        self.assertEqual(heads + current_lengths,
                                         [len(row['text']) for row in current])
                        chunks = [{**row, 'id': i, 'uid': f'pre-2546-{i}', 'status': 'done',
                                   'audio_path': f'{i}.wav'} for i, row in enumerate(saved)]
                        before = copy.deepcopy((script, chunks))
                        plan = get_scope_partition(script, chunks, 2)
                        self.assertEqual(len(heads), plan['chunk_start'])
                        self.assertEqual([[0], [0]], plan['source_entry_indices'])
                        self.assertEqual(chunks, get_delivery_retry_chunks(script, script, chunks))
                        self.assertEqual(before, (script, chunks))
                        edited = copy.deepcopy(chunks)
                        edited[-1]['text'] = 'Editor correction.'
                        with self.assertRaisesRegex(ValueError, 'no longer match'):
                            get_scope_partition(script, edited, 2)
                        with self.assertRaisesRegex(ValueError, 'Editor text or delivery changed'):
                            get_delivery_retry_chunks(script, script, edited)

    def test_long_entry_splits_keep_each_exact_source_owner(self):
        script, _ = self.fixture(); script[3]['text'] = 'Long synthetic sentence. ' * 100
        script, chunks = self.fixture(script)
        plan = get_scope_partition(script, chunks, 2)
        self.assertGreater(len(plan['source_entry_indices']), 2)
        self.assertEqual([0], plan['source_entry_indices'][0])
        self.assertTrue(all(indices == [1] for indices in plan['source_entry_indices'][1:]))

    def test_scene_split_and_narrator_context_are_retained_and_checked(self):
        script, _ = self.fixture()
        script[3].update(text='First sentence. <Second sentence.> ■ Last sentence.',
                         focus_speaker='ALICE', narrator_gender='female')
        script, chunks = self.fixture(script)
        before = copy.deepcopy((script, chunks))
        plan = get_scope_partition(script, chunks, 2)
        self.assertGreater(len(plan['source_entry_indices']), 2)
        self.assertTrue(all(indices == [1] for indices in plan['source_entry_indices'][1:]))
        self.assertEqual(before, (script, chunks))
        chunks[-1]['focus_speaker'] = 'BOB'
        with self.assertRaisesRegex(ValueError, 'no longer match'):
            get_scope_partition(script, chunks, 2)

    def test_edited_long_layout_is_refused_after_one_grouping(self):
        # #2496: an edited stored chunk cannot match any grouping profile, so
        # the refusal must not regroup the whole script once per historical
        # profile. The unedited layout still matches and keeps its owners.
        text = (
            "The rain fell hard against the window while the old house settled "
            "and the wind pushed at every shutter. Mara counted the drops on the "
            "glass and waited for the storm to pass before she lit the lamp. "
            "Then she left the room without a word, and the door closed behind "
            "her. Outside the road turned to mud and the last cart of the day "
            "rolled slowly toward the village, its wheels throwing water. "
            "Nobody followed her that night, and the house stayed quiet until "
            "morning. " * 3)
        script = [{'speaker': 'NARRATOR', 'text': 'Prelude.', 'instruct': ''},
                  {'speaker': 'ALICE', 'text': text, 'instruct': ''}]
        chunks = [{**row, 'id': i, 'uid': f'edited-{i}', 'status': 'done',
                   'audio_path': f'{i}.wav'}
                  for i, row in enumerate(group_into_chunks(
                      script, include_source_indices=True))]
        plan = get_scope_partition(script, chunks, 1)
        self.assertEqual(1, plan['chunk_start'])
        self.assertTrue(all(indices == [0] for indices in plan['source_entry_indices']))
        edited = copy.deepcopy(chunks)
        edited[-1]['text'] = 'Editor correction.'
        calls = []
        new_grouping = project.group_into_chunks

        def counted(*args, **kwargs):
            calls.append(kwargs)
            return new_grouping(*args, **kwargs)

        with patch_family(get_project_family(), 'group_into_chunks', counted):
            with self.assertRaisesRegex(ValueError, 'no longer match'):
                get_scope_partition(script, edited, 1)
        self.assertEqual(1, len(calls))

    def test_grouping_profiles_drop_flags_that_cannot_change_the_result(self):
        from project import get_chunk_grouping_profiles

        latin = [{'speaker': 'ALICE', 'text': 'Plain synthetic line.', 'instruct': ''}]
        with patch('orsted_chunk_builder.is_han_or_kana_letter') as lookup:
            latin_profiles = list(get_chunk_grouping_profiles(latin))
        lookup.assert_not_called()
        self.assertEqual({True}, {profile['cjk_limits'] for profile in latin_profiles})
        self.assertEqual({True}, {profile['coalesce_unlocated']
                                  for profile in latin_profiles})
        self.assertEqual({True, False}, {profile['sentence_cuts']
                                         for profile in latin_profiles})
        cjk = [{'speaker': 'ALICE', 'text': '汉' * 300, 'instruct': ''}]
        self.assertEqual({True, False}, {profile['cjk_limits']
                                         for profile in get_chunk_grouping_profiles(cjk)})
        unlocated = [{'speaker': 'ALICE', 'text': 'One.', 'instruct': '', 'spoken': False},
                     {'speaker': 'BOB', 'text': 'Two.', 'instruct': ''}]
        self.assertEqual({True, False}, {profile['coalesce_unlocated']
                                         for profile in get_chunk_grouping_profiles(
                                             unlocated)})
        # Without a script every historical profile is still offered, current
        # rules first.
        full = list(get_chunk_grouping_profiles())
        self.assertEqual({True, False}, {profile['cjk_limits'] for profile in full})
        self.assertEqual({True, False}, {profile['coalesce_unlocated']
                                         for profile in full})
        self.assertEqual({True, False}, {profile['sentence_cuts'] for profile in full})
        for flag in ('cjk_limits', 'coalesce_unlocated', 'sentence_cuts', 'keep_together'):
            self.assertIs(True, full[0][flag], flag)

    def test_layout_cut_inside_a_quotation_is_recognised_for_scope(self):
        # Saved before #2491.
        script = [{'speaker': 'NARRATOR', 'instruct': '', 'text': (
                      'He walked along the lane until the light went. ' * 10
                      + '"I will not go back there. Not for them. Not for anyone in that house." He left.')},
                  {'speaker': 'ALICE', 'text': 'She stayed.', 'instruct': ''}]
        current = group_into_chunks(script, include_source_indices=True)
        saved = group_into_chunks(script, include_source_indices=True, keep_together=False)
        self.assertNotEqual(current, saved)
        for layout in (current, saved):
            chunks = [{**row, 'id': i, 'uid': f'quoted-{i}', 'status': 'done', 'audio_path': f'{i}.wav'}
                      for i, row in enumerate(layout)]
            plan = get_scope_partition(script, chunks, 1)
            self.assertEqual((2, 1, [[0]]), (plan['chunk_start'], plan['script_start'], plan['source_entry_indices']))
            chunks[0]['text'] = 'Editor correction.'
            with self.assertRaisesRegex(ValueError, 'no longer match'):
                get_scope_partition(script, chunks, 1)

    def test_pre_cjk_limit_layout_is_recognised_for_scope(self):
        # #2496: a layout written before the CJK limits (#1353) still matches,
        # and the suffix grouping reuses that profile's source ownership.
        script = [{'speaker': 'NARRATOR', 'text': '汉' * 900 + '。', 'instruct': ''},
                  {'speaker': 'ALICE', 'text': '汉' * 120 + '。', 'instruct': ''}]
        legacy = group_into_chunks(script, include_source_indices=True,
                                   cjk_limits=False)
        current = group_into_chunks(script, include_source_indices=True)
        self.assertNotEqual([row['text'] for row in legacy],
                            [row['text'] for row in current])
        chunks = [{**row, 'id': i, 'uid': f'pre-cjk-{i}', 'status': 'done',
                   'audio_path': f'{i}.wav'}
                  for i, row in enumerate(legacy)]
        before = copy.deepcopy((script, chunks))
        plan = get_scope_partition(script, chunks, 1)
        self.assertEqual(1, plan['script_start'])
        self.assertEqual(len(legacy) - plan['chunk_start'],
                         len(plan['source_entry_indices']))
        self.assertTrue(all(indices == [0]
                            for indices in plan['source_entry_indices']))
        self.assertEqual(before, (script, chunks))
