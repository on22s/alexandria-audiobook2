"""Synthetic series, with a disguise and a title that changes hands (#4257)."""
import copy
import json
import unittest

from hypothesis import example, given, strategies as st

import alias_registry_apply
import character_roster as roster
from character_roster_apply import apply_character_roster, apply_character_roster_undo, get_character_roster_undo_status
from character_roster_import import get_roster_import_reconciliation
from character_roster_snapshot import get_character_roster_preview, get_character_roster_snapshot
from tests import hypothesis_profile
from tests import test_character_roster_apply as storage
from tests.test_character_roster import A, B, C, D, SOURCE1, entry, decision, proposal


def person(identity, name, *aliases, tier=2):
    return dict(entry(SOURCE1, identity, name, 'Alice', aliases), tier=tier)


def series(*rows):
    return {'schema': 2, 'series_id': 'harbor', 'entries': list(rows), 'retired_ids': [],
            'source_characters': len(SOURCE1), 'source_sha256': proposal(SOURCE1, [], [])['source_sha256']}


def draft(rows, speakers, book=1):
    return dict(proposal(SOURCE1, rows, [decision('add', [], [row['id']]) for row in rows]),
                schema=2, series_id='harbor', book_number=book, speakers=speakers, mentions=[])


def view(data, book, speakers=(), **options):
    from fitts_series_cast import get_book_cast_view
    return get_book_cast_view(data, book, speakers=speakers, **options)


def mask():
    return {'name': 'RAVEN', 'scope': 'series', 'valid_from_book': 4, 'reveal_at_book': 9}


class SeriesCastTests(unittest.TestCase):
    @given(st.integers(1, 20))
    @example(4)
    @example(8)
    @example(9)
    def test_disguise_is_separate_until_revealed(self, book):
        data = series(person(A, 'ALICE', mask(), 'ALLY'))
        before = copy.deepcopy(data)
        result = view(data, book, ['Raven'], approved_voices={A: 'lead'})
        if book < 9:
            self.assertEqual(result, {'cast': [] if book < 4 else [{'name': 'RAVEN', 'aliases': []}],
                                      'aliases': {}, 'voices': {}})
        else:
            self.assertEqual(result, {'cast': [{'name': 'ALICE', 'aliases': ['RAVEN', 'ALLY']}],
                                      'aliases': {'RAVEN': 'ALICE', 'ALLY': 'ALICE'}, 'voices': {'ALICE': 'lead'}})
        if result['cast']:
            result['cast'][0]['aliases'].append('NEW')
        self.assertEqual(data, before)

    def test_no_implicit_voice_or_disguise_link(self):
        data = series(person(A, 'ALICE', mask()))
        self.assertEqual(view(data, 5, ['ALICE'])['cast'], [{'name': 'ALICE', 'aliases': []}])
        self.assertEqual(view(data, 5)['cast'], [])
        early = view(data, 5, ['ALICE', 'RAVEN'], approved_voices={A: 'lead'})
        self.assertCountEqual(early['cast'], [{'name': name, 'aliases': []} for name in ('ALICE', 'RAVEN')])
        self.assertEqual(early['voices'], {'ALICE': 'lead'})
        self.assertEqual(view(data, 9, ['RAVEN'])['voices'], {})

    @given(st.integers(1, 20), st.booleans())
    @example(10, False)
    @example(11, True)
    def test_handoff_resolves_ownership_before_attendance(self, book, reverse):
        rows = [person(A, 'ALICE', {'name': 'Captain', 'valid_from_book': 1}),
                person(B, 'BOB', {'name': 'CAPTAIN', 'valid_from_book': 11})]
        data = series(*(reversed(rows) if reverse else rows))
        expected = 'ALICE' if book <= 10 else 'BOB'
        result = view(data, book, ['captain'])
        self.assertEqual([row['name'] for row in result['cast']], [expected])
        self.assertEqual(list(result['aliases'].values()), [expected])
        if book > 10:
            self.assertEqual(view(data, book, ['ALICE'])['aliases'], {})

    def test_book_only_and_later_disguised_owner(self):
        data = series(person(A, 'ALICE', 'CAPTAIN', {'name': 'FOX', 'valid_from_book': 3, 'scope': 'book'}),
                      person(B, 'BOB', {'name': 'CAPTAIN', 'valid_from_book': 4, 'reveal_at_book': 7}))
        get_aliases = alias_registry_apply.get_book_alias_registry
        for book, aliases in [(2, {'CAPTAIN': 'ALICE'}), (3, {'CAPTAIN': 'ALICE', 'FOX': 'ALICE'}),
                              (4, {}), (7, {'CAPTAIN': 'BOB'})]:
            self.assertEqual(get_aliases(data, book, speakers=['ALICE', 'CAPTAIN']), aliases)
        with self.assertRaises(ValueError):
            get_aliases(series(person(A, 'ALICE', 'JOSÉ'), person(B, 'BOB', 'JOSE')),
                        1, speakers=['ALICE', 'BOB'])
        with self.assertRaises(ValueError):
            get_aliases(series(person(A, 'ALICE', '众人')), 1, speakers=['ALICE'])

    def test_mentions_only_pin_core_and_extras_share_a_pool(self):
        extra = 'character_' + 'e' * 20
        data = series(person(A, 'ALICE', tier=1), person(B, 'BOB'), person(C, 'CAL', tier=3),
                      person(D, 'DOOR GUARD', tier=4), person(extra, 'ARCHER', tier=4))
        all_names = [row['canonical_name'] for row in data['entries']]
        self.assertEqual(view(data, 1)['cast'], [])
        pinned = view(data, 1, mentions=all_names, approved_voices={A: 'lead'})
        self.assertEqual([row['name'] for row in pinned['cast']], ['ALICE', 'BOB'])
        self.assertEqual(pinned['voices'], {})
        untiered = series(entry(SOURCE1, A, 'ALICE', 'Alice'))
        self.assertEqual(view(untiered, 1, mentions=['ALICE'])['cast'], [])
        self.assertEqual([row['name'] for row in view(untiered, 1, speakers=['ALICE'])['cast']], ['ALICE'])
        group = ('adult', 'female')
        result = view(data, 2, all_names[2:], voice_profiles={D: group, extra: group, C: group},
                      voice_pool={group: 'shared'}, approved_voices={C: 'guest'})
        self.assertEqual(result['voices'], {'CAL': 'guest', 'DOOR GUARD': 'shared', 'ARCHER': 'shared'})
        self.assertEqual(view(data, 2, ['CAL'], voice_profiles={C: group}, voice_pool={group: 'shared'})['voices'], {})
        self.assertEqual(view(data, 2, ['ARCHER'], voice_profiles={extra: group})['voices'], {})
        self.assertEqual(view(data, 2, ['ARCHER'], voice_profiles={extra: group}, voice_pool={group: 'shared'},
                              approved_voices={extra: 'custom'})['voices'], {'ARCHER': 'custom'})
        for field in ('approved_voices', 'voice_profiles', 'voice_pool'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                view(data, 1, **{field: []})
        for bad_kwargs in ({'voice_profiles': {extra: ('adult', '')}}, {'voice_profiles': {extra: 'adult'}}, {'approved_voices': ['lead']},
                           {'voice_profiles': ['bad']}, {'voice_pool': ['bad']},
                           {'approved_voices': {extra: ''}},
                           {'voice_profiles': {extra: group}, 'voice_pool': {group: ''}}):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                view(data, 2, ['ARCHER'], **bad_kwargs)

    @given(st.integers(1, 4), st.integers(1, 12), st.booleans())
    @example(3, 2, False)
    def test_tier_and_book_scope(self, tier, book, speaking):
        data = series(person(A, 'ALICE', {'name': 'ACE', 'scope': 'book', 'valid_from_book': 2}, tier=tier))
        result = view(data, book, ['Ace'] if speaking else [], mentions=['Ace'])
        self.assertEqual(bool(result['cast']), book == 2 and (speaking or tier <= 2))

    def test_strict_legacy_round_trip_and_explicit_metadata_changes(self):
        old = entry(SOURCE1, A, 'ALICE', 'Alice', ['ALLY'])
        value = proposal(SOURCE1, [old], [decision('add', [], [A])])
        legacy = roster.get_character_roster_review(SOURCE1, None, value)['roster']
        self.assertEqual(set(legacy), {'schema', 'source_sha256', 'source_characters', 'entries', 'retired_ids'})
        self.assertEqual(legacy['schema'], 1)
        replay = roster.get_character_roster_review(SOURCE1, legacy, dict(value, decisions=[]))
        self.assertEqual(replay['roster'], legacy)
        for invalid in (dict(legacy, series_id='harbor'), dict(legacy, entries=[dict(old, tier=2)]),
                        dict(legacy, entries=[dict(old, aliases=[mask()])])):
            with self.assertRaises(ValueError):
                roster.validate_character_roster(invalid)
        new = dict(draft([person(A, 'ALICE', mask())], ['ALICE']), decisions=[])
        with self.assertRaisesRegex(ValueError, 'explicit'):
            roster.get_character_roster_review(SOURCE1, legacy, new)
        new['decisions'] = [decision('update', [A], [A])]
        review = roster.get_character_roster_review(SOURCE1, legacy, new)
        self.assertEqual(review['roster'], series(*new['entries']))
        with self.assertRaises(ValueError):
            roster.get_character_roster_review(SOURCE1, review['roster'], dict(new, series_id='other'))
        with self.assertRaises(ValueError):
            roster.get_character_roster_review(SOURCE1, review['roster'], dict(value, decisions=new['decisions']))

    def test_series_limits_and_cross_packet_validation(self):
        rows = [person(f'character_{i:020x}', f'GUARD {i}', tier=4) for i in range(260)]
        data = series(*rows)
        roster.validate_character_roster(data)
        self.assertEqual(view(data, 1, ['GUARD 245'])['cast'], [{'name': 'GUARD 245', 'aliases': []}])
        for bad in (dict(data, series_id=' '), {k: v for k, v in data.items() if k != 'series_id'},
                    series(*rows, rows[0]), series(*rows, dict(rows[0], id=A)),
                    series(*rows, dict(rows[0], canonical_name='LAST')),
                    series(*rows, dict(rows[0], id=A, canonical_name='LAST', evidence=[])),
                    series(*rows * 10)):
            with self.assertRaises(ValueError):
                roster.validate_character_roster(bad)
        pinned_rows = [person(f'character_{i:020x}', f'HERO {i}', tier=1) for i in range(201)]
        pinned_series = series(*pinned_rows)
        self.assertEqual(len(view(pinned_series, 1, speakers=[f'HERO {i}' for i in range(100)],
                                  mentions=[f'HERO {i}' for i in range(100, 200)])['cast']), 200)
        with self.assertRaisesRegex(ValueError, '200 entries'):
            view(pinned_series, 1, speakers=[f'HERO {i}' for i in range(101)],
                 mentions=[f'HERO {i}' for i in range(101, 201)])
        with self.assertRaises(ValueError):
            view(data, 1, [row['canonical_name'] for row in rows])
        alias_rows = [person(f'character_{i:020x}', f'CHAR {i}', *[f'A{i}_{j}' for j in range(32)], tier=4)
                      for i in range(200)]
        roster.validate_character_roster(series(*alias_rows))
        with self.assertRaisesRegex(ValueError, 'alias budget'):
            roster.validate_character_roster(series(*alias_rows, person(f'character_{200:020x}', 'CHAR 200', 'EXTRA')))
        oversized = series(*(dict(row, aliases=[str(i) + 'z' * 1000 for i in range(10)]) for row in rows))
        with self.assertRaisesRegex(ValueError, 'byte limit'):
            roster.validate_character_roster(oversized)

    def test_large_series_decisions_are_explicit_and_never_become_book_import_history(self):
        rows = [person(f'character_{i:020x}', f'GUARD {i}', tier=4) for i in range(201)]
        value = draft(rows, ['GUARD 200'])
        with self.assertRaisesRegex(ValueError, 'explicit decision'):
            roster.get_character_roster_review(SOURCE1, None, dict(value, decisions=value['decisions'][:-1]))
        review = roster.get_character_roster_review(SOURCE1, None, value)
        self.assertEqual(review['roster'], series(*rows))
        self.assertTrue(review['can_approve'])
        self.assertEqual(review['evidence']['counts']['exact'], 201)
        self.assertEqual(review['cast'], [{'name': 'GUARD 200', 'aliases': []}])
        mapping = {row['id']: rows[0]['id'] for row in rows}
        with self.assertRaises(ValueError):
            get_roster_import_reconciliation(review['roster'], mapping, rows[:1])
        with self.assertRaises(ValueError):
            roster.validate_character_roster_proposal(value)
        with self.assertRaisesRegex(ValueError, 'No cast members'):
            roster.get_character_roster_review(SOURCE1, None, draft(rows[:1], ['NOBODY']))
        with self.assertRaises(ValueError):
            roster.get_character_roster_review(SOURCE1, None, dict(value,
                entries=[dict(row, evidence=row['evidence'] * 8) for row in rows]))

    def test_preflight_refuses_bad_book_context(self):
        value = draft([person(A, 'ALICE')], ['ALICE'])
        roster.validate_character_roster_proposal(value)
        nested = []
        cursor = nested
        for _ in range(1500):
            child = []
            cursor.append(child)
            cursor = child
        for change in ({'book_number': False}, {'speakers': 'ALICE'}, {'speakers': {'ALICE'}},
                       {'mentions': [None]}, {'speakers': ['ALICE'] * 201}, {'mentions': ['\u200b']},
                       {'speakers': nested}, {'entries': [object()]}):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                roster.validate_character_roster_proposal(dict(value, **change))
        for bad_roster in (dict(series(person(A, 'ALICE')), entries=nested),
                           dict(series(person(A, 'ALICE')), retired_ids=nested),
                           series(person(A, 'ALICE', nested)), series(object())):
            with self.assertRaises(ValueError):
                roster.validate_character_roster(bad_roster)
        with self.assertRaises(ValueError):
            roster.get_alias_edge({'name': 123})
        with self.assertRaises(ValueError):
            roster.get_alias_edge('   ')

    def test_corrupt_metadata_and_ambiguous_ownership_are_rejected(self):
        for field, values in [('tier', [0, 5, None, True, 1.0, '2']), ('typo', [True])]:
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    roster.validate_character_roster(series(dict(person(A, 'ALICE'), **{field: value})))
        for change in ({'scope': 'all'}, {'scope': []}, {'scope': 'book'}, {'valid_from_book': True},
                       {'valid_from_book': 0}, {'reveal_at_book': 3}, {'reveal_at_book': 4.0},
                       {'reveal_at_book': None}, {'name': 'UNKNOWN'}, {'name': '  '}, {'typo': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                roster.validate_character_roster(series(person(A, 'ALICE', dict(mask(), **change))))
        for bad in (series(person(A, 'ALICE', mask()), person(B, 'BOB', mask())),
                    series(person(A, 'ALICE', mask()), person(B, 'RAVEN')),
                    series(person(A, 'ALICE', {'name': 'RAVEN', 'scope': 'book'})),
                    series(person(A, 'ALICE', mask(), 'raven'))):
            with self.assertRaises(ValueError):
                roster.validate_character_roster(bad)
        with self.assertRaisesRegex(ValueError, 'same alias only once'):
            roster.validate_character_roster(series(person(A, 'ALICE', 'FOX', {'name': 'Fox', 'valid_from_book': 7})))
        with self.assertRaises(ValueError):
            view(series(person(A, 'ALICE', tier=5)), 1)
        for book in (0, True, 1.5, '2'):
            with self.assertRaises(ValueError):
                view(series(person(A, 'ALICE')), book)
        legacy_base = {'schema': 1, 'source_sha256': proposal(SOURCE1, [], [])['source_sha256'],
                       'source_characters': len(SOURCE1), 'retired_ids': []}
        for entries in (
            [entry(SOURCE1, A, 'ALICE', 'Alice', ['THE  CAPTAIN']), entry(SOURCE1, B, 'BOB', 'Bob', ['THE CAPTAIN'])],
            [entry(SOURCE1, B, 'BOB', 'Bob', ['THE CAPTAIN']), entry(SOURCE1, A, 'ALICE', 'Alice', ['THE  CAPTAIN'])],
            [entry(SOURCE1, A, 'THE  CAPTAIN', 'Alice'), entry(SOURCE1, B, 'BOB', 'Bob', ['THE CAPTAIN'])],
            [entry(SOURCE1, A, 'THE  CAPTAIN', 'Alice'), entry(SOURCE1, B, 'THE CAPTAIN', 'Bob')],
        ):
            legacy = dict(legacy_base, entries=entries)
            roster.validate_character_roster(legacy)
            with self.assertRaises(ValueError):
                view(legacy, 1, speakers=['THE CAPTAIN'])


class SeriesApprovalTests(unittest.TestCase):
    setUp = storage.CharacterRosterApplyTests.setUp
    admission = storage.CharacterRosterApplyTests.admission
    files = storage.CharacterRosterApplyTests.files

    def test_real_book_approval_only_publishes_the_visible_cast(self):
        value = draft([person(A, 'ALICE', mask())], ['RAVEN'], 5)
        with self.admission():
            before = self.files()
            big_series = series(*(person(f'character_{i:020x}', f'GUARD {i}', tier=4) for i in range(201)))
            with self.assertRaisesRegex(ValueError, 'read-only'):
                get_character_roster_preview(self.root, value, big_series)
            with self.assertRaisesRegex(ValueError, 'series differs'):
                get_character_roster_preview(self.root, value, dict(series(*value['entries']), series_id='other'))
            preview = get_character_roster_preview(self.root, value)
            with self.assertRaises(ValueError):
                apply_character_roster(self.root, dict(value, book_number=9), preview['revision'])
            self.assertEqual(before, self.files())
            apply_character_roster(self.root, value, preview['revision'])
            _, _, data, saved = get_character_roster_snapshot(self.root)
            self.assertEqual(saved['roster'], series(*value['entries']))
            other = dict(saved['roster'], series_id='other')
            update = dict(value, decisions=[decision('update', [A], [A])])
            with self.assertRaises(ValueError):
                get_character_roster_preview(self.root, update, other, {A: A})
            self.assertEqual(json.loads(data['cast'])['cast'], [{'name': 'RAVEN', 'aliases': []}])
            self.assertNotIn(b'ALICE', data['cast'])
            self.assertFalse((self.root / 'character_aliases.json').exists())
            apply_character_roster_undo(self.root, get_character_roster_undo_status(self.root)['revision'])
            self.assertEqual(self.files(), before)
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from routers import character_roster as api
        application = FastAPI()
        application.include_router(api.router)
        with patch.object(api.core, 'DATA_DIR', str(self.root)), patch.object(api.core, 'process_state', {}), \
                TestClient(application) as client:
            meta = client.get('/api/character_roster').json()
            for bad_import in (big_series, dict(series(*value['entries']), series_id='other')):
                body = {'context_revision': meta['context_revision'], 'proposal': value,
                        'imported_roster': bad_import, 'import_id_mapping': None}
                for action, guard in (('preview', 'ensure_scope_admission'), ('apply', 'ensure_character_roster_admission')):
                    request = dict(body, expected_revision='0' * 64) if action == 'apply' else body
                    with patch.object(api, guard, side_effect=AssertionError('preflight must reject')):
                        response = client.post('/api/character_roster/' + action, json=request)
                    self.assertEqual(409, response.status_code, response.text)
                    expected = 'read-only' if bad_import is big_series else 'series differs'
                    self.assertIn(expected, response.text)
