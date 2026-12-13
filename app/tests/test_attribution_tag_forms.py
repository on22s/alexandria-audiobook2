"""Exact source tags resolve names without inventing or merging characters."""
import unittest
from pass_quality import get_attribution_tag_evidence, validate_attribution


class TagFormsTests(unittest.TestCase):
    entry = [{'type': 'SPOKEN', 'text': 'Bring the lantern.'}]

    def evidence(self, tag, names, extra=''):
        return get_attribution_tag_evidence(self.entry,
            '“Bring the lantern.” ' + tag + ' ' + extra, names)

    def test_titled_first_and_surname_forms(self):
        for tag, expected in [('said Lord Henry.', 'LORD HENRY WOTTON'),
                              ('Hallward whispered.', 'BASIL HALLWARD')]:
            with self.subTest(tag=tag):
                self.assertEqual({0: expected}, self.evidence(tag,
                    ['LORD HENRY WOTTON', 'BASIL HALLWARD']))

    def test_ambiguous_title_and_surname_abstain_even_if_attested(self):
        for tag, names in [('said Lord Henry.', ['LORD HENRY WOTTON', 'LORD HENRY JONES']),
                           ('said Hallward.', ['BASIL HALLWARD', 'MARY HALLWARD'])]:
            with self.subTest(tag=tag):
                self.assertEqual({}, self.evidence(tag, names, tag * 3))

    def test_aliases_of_one_identity_do_not_create_ambiguity(self):
        source = '“Bring the lantern.” said Hallward.'
        self.assertEqual({0: 'BASIL HALLWARD'}, get_attribution_tag_evidence(
            self.entry, source, ['BASIL HALLWARD', 'HALLWARD'],
            {'HALLWARD': 'BASIL HALLWARD'}))

    def test_new_source_attested_name_with_empty_or_partial_roster(self):
        for names in ([], ['LORD HENRY WOTTON']):
            self.assertEqual({0: 'LADY AGATHA'}, self.evidence(
                'whispered Lady Agatha.', names, 'Lady Agatha waited.'))

    def test_unattested_long_source_abstains(self):
        self.assertEqual({}, self.evidence('said Imaginary.', [], 'ordinary prose ' * 2000))

    def test_period_titles_are_part_of_the_name(self):
        # #2386: _TAG_WORD cannot cross the title's period, so the direct read
        # used to stop at "Mr" and reject it as a bare title. A dotted title
        # followed by a name must resolve that name instead.
        for title in ('Mr.', 'Mrs.', 'Ms.', 'Dr.'):
            name = f'{title.upper()} VALE'
            for tag in (f'said {title} Vale.', f'{title} Vale said.'):
                with self.subTest(tag=tag):
                    self.assertEqual({0: name}, self.evidence(tag, [name, 'BEN']))
        # The title still needs a name: a bare title is not evidence.
        self.assertEqual({}, self.evidence('said Mr.', ['MR. VALE']))

    def test_dotted_title_resolves_the_established_roster_identity(self):
        # The issue's reproducer and main's accepted bare surname (F1): the
        # dotted candidate must be an established identity or its whole
        # title-stripped form, never a new titled label.
        cases = [
            ('said Mr. Vale.', ['MR. VALE', 'BEN'], 'MR. VALE'),
            ('said Mr. Vale.', ['MR VALE', 'BEN'], 'MR VALE'),
            ('said Mr. Vale.', ['VALE', 'BEN'], 'VALE'),
            ('said Mrs. Watson.', ['HOLMES', 'WATSON'], 'WATSON'),
            ('said Mrs. Watson.', ['MRS. WATSON', 'HOLMES'], 'MRS. WATSON'),
            ('said Dr. No.', ['DR NO', 'BEN'], 'DR NO'),
        ]
        for tag, names, expected in cases:
            with self.subTest(tag=tag, names=names):
                self.assertEqual({0: expected}, self.evidence(tag, names))

    def test_dotted_title_does_not_invent_a_source_attested_name(self):
        # F4: the template attested a bare name in the source, but a dotted
        # title cannot create the titled identity across the period.
        for tag in ('said Mr. Then.', 'said Mr. The Old Road.'):
            with self.subTest(tag=tag):
                self.assertEqual({}, self.evidence(tag, ['MR. VALE', 'BEN']))
        self.assertEqual({}, self.evidence('said Mr. Vale.', []))

    def test_dotted_title_keeps_married_and_conflicting_titles_apart(self):
        # "Mrs. Vale" is the wife, not MR VALE; with both established, the
        # exact titled label wins instead of merging them.
        self.assertEqual({}, self.evidence('said Mrs. Vale.', ['MR VALE', 'BEN']))
        self.assertEqual({0: 'MRS VALE'}, self.evidence(
            'said Mrs. Vale.', ['MR VALE', 'MRS VALE', 'BEN']))
        self.assertEqual({}, self.evidence(
            'said Mrs. John Vale.', ['JOHN VALE', 'BEN']))

    def test_dotted_title_alias_controls_use_the_identity_index(self):
        entry = [{'type': 'SPOKEN', 'text': 'Gone,'}]
        source = '"Gone," said Mrs. Watson. Watson waited.'
        self.assertEqual({0: 'WATSON'}, get_attribution_tag_evidence(
            entry, source, {'HOLMES', 'WATSON'}))
        self.assertEqual({0: 'WATSON'}, get_attribution_tag_evidence(
            entry, source, {'HOLMES', 'WATSON'}, {'MRS. WATSON': 'WATSON'}))
        self.assertEqual({0: 'MRS. WATSON'}, get_attribution_tag_evidence(
            entry, source, {'HOLMES'}, {'WATSON': 'MRS. WATSON'}))

    def test_equivalent_titles_on_bare_aliases_and_chains(self):
        for short, full in (("Dr.", "DOCTOR"), ("Mr.", "MISTER"),
                            ("Mrs.", "MISSUS"), ("St.", "SAINT")):
            target = full + " ADA VALE"
            for aliases in ({"VALE": target}, {"VALE": "ADA", "ADA": target}):
                for tag in (f"said {short} Vale.", f"{short} Vale said."):
                    with self.subTest(tag=tag, aliases=aliases):
                        source = '“Bring the lantern.” ' + tag
                        names = {"BEA", target}
                        self.assertEqual({0: target}, get_attribution_tag_evidence(
                            self.entry, source, names, aliases))
                        for answer in (target, short + " Vale", "BEA"):
                            report = validate_attribution(
                                self.entry, [{"n": 0, "speaker": answer}], source,
                                known_names=names, speaker_aliases=aliases)
                            self.assertEqual(answer != "BEA", report["passed"], report)

    def test_title_fallback_preserves_conflicts_order_and_ambiguity(self):
        def evidence(tag, aliases, names=()):
            return get_attribution_tag_evidence(
                self.entry, '“Bring the lantern.” said ' + tag + '.', names, aliases)

        self.assertEqual({}, evidence("Mr. Vale", {"VALE": "MISSUS ADA VALE"}))
        self.assertEqual({}, evidence("Mrs. Vale", {"VALE": "ADA", "ADA": "MISTER VALE"}))
        self.assertEqual({}, evidence("Dr. Vale", {"VALE": "MR. DR. VALE"}))
        self.assertEqual({}, evidence("Dr. Vale", {"VALE": "MR. ADA", "MR. ADA": "DOCTOR ADA"}))
        self.assertEqual({}, evidence("Dr. Vale", {"VALE": "DOCTOR ADA"}, {"DOCTOR VALE"}))
        self.assertEqual({}, evidence("St. Vale", {}, {"VALE"}))
        self.assertEqual({0: "ADA"}, evidence("Dr. Vale", {"VALE": "ADA"}))
        self.assertEqual({0: "ADA"}, evidence("Vale", {"VALE": "ADA"}, {"VALE"}))

    def test_dotted_title_checks_the_target_of_a_bare_alias(self):
        source = ('"Where is he?" said Holmes. "Gone," said Mr. Watson. '
                  'Mr. John Watson waited by the gate.')
        frozen = [{'type': 'SPOKEN', 'text': 'Where is he?'},
                  {'type': 'NARRATOR', 'text': 'said Holmes.'},
                  {'type': 'SPOKEN', 'text': 'Gone,'},
                  {'type': 'NARRATOR', 'text': 'said Mr. Watson.'}]
        names = {'HOLMES', 'MR. JOHN WATSON'}
        answers = [{'n': 0, 'speaker': 'HOLMES'},
                   {'n': 1, 'speaker': 'NARRATOR'},
                   {'n': 2, 'speaker': 'MR. JOHN WATSON'},
                   {'n': 3, 'speaker': 'NARRATOR'}]
        conflicting_alias = {'WATSON': 'MRS. WATSON'}
        self.assertEqual({0: 'HOLMES'}, get_attribution_tag_evidence(
            frozen, source, names, conflicting_alias))
        self.assertTrue(validate_attribution(
            frozen, answers, source, known_names=names,
            speaker_aliases=conflicting_alias)['passed'])
        self.assertEqual({0: 'HOLMES', 2: 'MR. JOHN WATSON'},
                         get_attribution_tag_evidence(
                             frozen, source, names, {'WATSON': 'MR. JOHN WATSON'}))

    def test_dotted_tag_gate_pins_bare_dotted_undotted_and_wrong_person(self):
        # F1: the real gate must keep main's accepted bare surname while
        # pinning every alternative the old test avoided.
        source = ('"Where is he?" said Holmes. "Gone," said Mrs. Watson. '
                  'Mrs. Watson waited by the gate. Holmes waited too. '
                  + 'filler words here ' * 400)
        frozen = [{'type': 'SPOKEN', 'text': 'Where is he?'},
                  {'type': 'NARRATOR', 'text': 'said Holmes.'},
                  {'type': 'SPOKEN', 'text': 'Gone,'},
                  {'type': 'NARRATOR', 'text': 'said Mrs. Watson.'}]

        def report(answer):
            return validate_attribution(
                frozen,
                [{'n': 0, 'speaker': 'HOLMES'},
                 {'n': 1, 'speaker': 'NARRATOR'},
                 {'n': 2, 'speaker': answer},
                 {'n': 3, 'speaker': 'NARRATOR'}],
                source, known_names={'HOLMES', 'WATSON'},
                established_names={'HOLMES', 'WATSON'})

        self.assertTrue(report('WATSON')['passed'])
        self.assertTrue(report('MRS. WATSON')['passed'])
        undotted = report('MRS WATSON')
        self.assertFalse(undotted['passed'])
        self.assertEqual(['speaker_not_in_source'],
                         [finding['code'] for finding in undotted['findings']])
        wrong = report('HOLMES')
        self.assertFalse(wrong['passed'])
        self.assertEqual(['speaker_contradicts_source_tag'],
                         [finding['code'] for finding in wrong['findings']])

    def test_pronouns_and_title_alone_do_not_become_names(self):
        for tag in ('said He.', 'said She.', 'said Lord.'):
            self.assertEqual({}, self.evidence(tag, ['LORD HENRY WOTTON'], tag * 3))

    def test_tag_contradiction_rejects_known_wrong_speaker(self):
        source = '“Bring the lantern.” said Lord Henry. Dorian Gray listened.'
        report = validate_attribution(self.entry, [{'n': 0, 'speaker': 'DORIAN GRAY'}],
            source, known_names=['LORD HENRY WOTTON', 'DORIAN GRAY'])
        self.assertFalse(report['passed'])
        self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])

    def test_repeated_quote_remains_uncheckable(self):
        self.assertEqual({}, self.evidence('said Hallward.', ['BASIL HALLWARD'],
            '“Bring the lantern.” said Hallward.'))
