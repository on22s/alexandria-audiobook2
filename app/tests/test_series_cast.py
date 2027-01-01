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
from tests import hypothesis_profile  # noqa: F401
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
    from series_cast import get_book_cast_view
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

    def test_mentions_only_pin_core_and_extras_share_a_pool(self):
        extra = 'character_' + 'e' * 20
        data = series(person(A, 'ALICE', tier=1), person(B, 'BOB'), person(C, 'CAL', tier=3),
                      person(D, 'DOOR GUARD', tier=4), person(extra, 'ARCHER', tier=4))
        all_names = [row['canonical_name'] for row in data['entries']]
        self.assertEqual(view(data, 1)['cast'], [])
        pinned = view(data, 1, mentions=all_names)
        self.assertEqual([row['name'] for row in pinned['cast']], ['ALICE', 'BOB'])
        group = ('adult', 'female')
        result = view(data, 2, all_names[2:], voice_profiles={D: group, extra: group, C: group},
                      voice_pool={group: 'shared'}, approved_voices={C: 'guest'})
        self.assertEqual(result['voices'], {'CAL': 'guest', 'DOOR GUARD': 'shared', 'ARCHER': 'shared'})
        self.assertEqual(view(data, 2, ['ARCHER'], voice_profiles={extra: group})['voices'], {})
        self.assertEqual(view(data, 2, ['ARCHER'], voice_profiles={extra: group}, voice_pool={group: 'shared'},
                              approved_voices={extra: 'custom'})['voices'], {'ARCHER': 'custom'})
        with self.assertRaises(ValueError):
            view(data, 2, ['ARCHER'], voice_profiles={extra: 'adult'})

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
                    series(*rows, dict(rows[0], id=A, canonical_name='LAST', evidence=[])),
                    series(*rows * 10)):
            with self.assertRaises(ValueError):
                roster.validate_character_roster(bad)
        with self.assertRaises(ValueError):
            view(data, 1, [row['canonical_name'] for row in rows])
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
        with self.assertRaises(ValueError):
            roster.get_character_roster_review(SOURCE1, None, dict(value,
                entries=[dict(row, evidence=row['evidence'] * 8) for row in rows]))

    def test_preflight_refuses_bad_book_context(self):
        value = draft([person(A, 'ALICE')], ['ALICE'])
        for change in ({'book_number': False}, {'speakers': 'ALICE'}, {'mentions': [None]},
                       {'speakers': ['ALICE'] * 201}, {'mentions': ['\u200b']}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                roster.validate_character_roster_proposal(dict(value, **change))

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
        for book in (0, True, 1.5, '2'):
            with self.assertRaises(ValueError):
                view(series(person(A, 'ALICE')), book)


class SeriesApprovalTests(unittest.TestCase):
    setUp = storage.CharacterRosterApplyTests.setUp
    admission = storage.CharacterRosterApplyTests.admission
    files = storage.CharacterRosterApplyTests.files

    def test_real_book_approval_only_publishes_the_visible_cast(self):
        value = draft([person(A, 'ALICE', mask())], ['RAVEN'], 5)
        with self.admission():
            before = self.files()
            with self.assertRaisesRegex(ValueError, 'series differs'):
                get_character_roster_preview(self.root, value, dict(series(*value['entries']), series_id='other'))
            preview = get_character_roster_preview(self.root, value)
            with self.assertRaises(ValueError):
                apply_character_roster(self.root, dict(value, book_number=9), preview['revision'])
            self.assertEqual(before, self.files())
            apply_character_roster(self.root, value, preview['revision'])
            _, _, data, saved = get_character_roster_snapshot(self.root)
            self.assertEqual(saved['roster'], series(*value['entries']))
            self.assertEqual(json.loads(data['cast'])['cast'], [{'name': 'RAVEN', 'aliases': []}])
            self.assertNotIn(b'ALICE', data['cast'])
            self.assertFalse((self.root / 'character_aliases.json').exists())
            apply_character_roster_undo(self.root, get_character_roster_undo_status(self.root)['revision'])
            self.assertEqual(self.files(), before)
