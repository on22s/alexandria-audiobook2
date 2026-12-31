"""Exact source tags resolve names without inventing or merging characters."""
import unittest
from pass_quality import (get_attribution_tag_evidence, get_attribution_tag_proofs,
                          validate_attribution)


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

    def test_spelled_titles_resolve_the_roster_and_reject_the_other_speaker(self):
        for tag, name, expected, other, aliases in (
                ("said Doctor Vale.", "Doctor Vale", "DR. VALE", "BEA", {}),
                ("said Doctor Vale.", "Doctor Vale", "DR. VALE", "BEA", {"VALE": "DR. VALE"}),
                ("Doctor Vale said.", "Doctor Vale", "DR. VALE", "BEA", {"VALE": "DR. VALE"}),
                ("said Dr. Vale.", "Dr. Vale", "DR. VALE", "BEA", {}),
                ("said Mister Vale.", "Mister Vale", "MR. BEN VALE", "MRS. ADA VALE",
                 {"VALE": "MR. BEN VALE"}),
                ("said Saint James.", "Saint James", "ST. JAMES", "JAMES", {})):
            with self.subTest(tag=tag, aliases=aliases):
                source = f'“Bring the lantern.” {tag} {name} nodded. {name} left. {name} sat.'
                names = {expected, other}
                self.assertEqual({0: expected}, get_attribution_tag_evidence(
                    self.entry, source, names, aliases))
                for answer in (expected, other):
                    report = validate_attribution(
                        self.entry, [{"n": 0, "speaker": answer}], source,
                        known_names=names, speaker_aliases=aliases)
                    self.assertEqual(answer == expected, report["passed"], report)
                    if answer == other:
                        self.assertEqual("speaker_contradicts_source_tag", report["findings"][0]["code"])

    def test_title_before_st_preserves_the_roster_name_and_alias(self):
        others = {"JANE EYRE", "DIANA RIVERS"}
        for tag, expected, alternatives, aliases in (
                ("Mr. St. John", "MR. ST. JOHN", others, {}),
                ("Mr. St. John", "ST. JOHN RIVERS", others | {"MARY RIVERS"},
                 {"MR. ST. JOHN": "ST. JOHN RIVERS"}),
                ("Mr. St. John", "MR. ST. JOHN RIVERS", others, {}),
                ("Mrs. St. Clare", "MRS. ST. CLARE", {"ST. CLARE"}, {}),
                ("Mr. St. Clare", "MR. ST. CLARE", {"MRS. ST. CLARE"}, {}),
                ("Dr. St. Clare", "DR. ST. CLARE", {"MR. ST. CLARE"}, {}),
                ("Mister St. John", "MR. ST. JOHN", {"MR. ST. CLARE"}, {}),
                ("Mr. St. John Rivers", "MR. ST. JOHN RIVERS", {"MR. ST. CLARE"}, {})):
            with self.subTest(tag=tag, expected=expected):
                source = f'“Bring the lantern.” said {tag}.'
                names = alternatives | {expected}
                self.assertEqual({0: expected}, get_attribution_tag_evidence(
                    self.entry, source, names, aliases))
                for answer in names:
                    report = validate_attribution(
                        self.entry, [{"n": 0, "speaker": answer}], source,
                        known_names=names, speaker_aliases=aliases)
                    self.assertEqual(answer == expected, report["passed"], report)

    def test_st_surname_with_and_without_a_title(self):
        for tag, expected, other, compatible in (
                ("Mr. St. Clare", "MR. ST. CLARE", "ST. CLARE", True),
                ("St. Clare", "ST. CLARE", "MR. ST. CLARE", True),
                ("Dr. St. Clare", "DR. ST. CLARE", "ST. CLARE", True),
                ("Mr. St. Clare", "MR. ST. CLARE", "AUGUSTINE ST. CLARE", False),
                ("Mr. St. Clare", "MR. ST. CLARE", "ST. JOHN", False),
                ("St. James", "SAINT JAMES", "JAMES", False)):
            with self.subTest(tag=tag, other=other):
                names = {expected, other}
                source = f'“Bring the lantern.” said {tag}.'
                self.assertEqual({0: expected}, get_attribution_tag_evidence(self.entry, source, names))
                report = validate_attribution(
                    self.entry, [{"n": 0, "speaker": other}], source, known_names=names)
                self.assertEqual(compatible, report["passed"], report)

    def test_identity_join_folds_saint_after_a_title(self):
        source = '“Bring the lantern.” said Mr. Saint Clare.'
        names = {"MR. SAINT CLARE", "DR. SAINT CLARE", "SAINT CLARE"}
        evidence = get_attribution_tag_evidence(self.entry, source, names)
        self.assertEqual({0: "MR. SAINT CLARE"}, evidence)
        for cached in (None, evidence):
            for answer, passed in (("MR. SAINT CLARE", True), ("SAINT CLARE", True), ("DR. SAINT CLARE", False)):
                with self.subTest(cached=cached is not None, answer=answer):
                    report = validate_attribution(
                        self.entry, [{"n": 0, "speaker": answer}], source,
                        known_names=names, tag_evidence=cached)
                    self.assertEqual(passed, report["passed"], report)

    def test_titled_st_names_use_the_whole_subject_in_both_orders(self):
        names = {"MR. ST. JOHN", "MR. ST. CLARE"}
        for name in ("Mr. St. John", "Mr. St. Clare"):
            for tag in (f"said {name}", f"{name} asked"):
                with self.subTest(tag=tag):
                    source = f'“Bring the lantern.” {tag}.'
                    proofs, _ = get_attribution_tag_proofs(self.entry, source, names)
                    self.assertIn(0, proofs)
                    self.assertEqual(name.upper(), proofs[0]["speaker"])
                    start, end = proofs[0]["name_bounds"]
                    self.assertEqual(name, source[start:end])
        self.assertEqual({}, self.evidence("said Mr. St. John.", {"MR. ST. CLARE"}))

    def test_first_name_after_mrs_blocks_attestation_and_ambiguous_matches(self):
        for first, names in (
                ("Adele", {"MRS. ADÈLE VALE", "BEA"}),
                ("Ada", {"MRS. ADA VALE", "ADA LEE"}),
                ("Ada", {"MRS. ADA VALE", "ADA"}),
                ("Ada", {"MRS. ADA VALE", "BEA"}),
                ("Ada", {"MISSUS ADA VALE", "BEA"}),
                ("John", {"MRS. JOHN VALE", "BEA"})):
            with self.subTest(names=names):
                source = f'“Bring the lantern.” {first} said.'
                self.assertEqual({}, get_attribution_tag_evidence(self.entry, source, names))
                for answer in names:
                    report = validate_attribution(
                        self.entry, [{"n": 0, "speaker": answer}], source, known_names=names)
                    self.assertTrue(report["passed"], report)
        self.assertEqual({0: "MRS. ADA VALE"}, get_attribution_tag_evidence(
            self.entry, '“Bring the lantern.” Ada said.', {"MRS. ADA VALE", "BEA"},
            {"ADA": "MRS. ADA VALE"}))

    def test_unresolved_title_keeps_nonconflicting_labels_open(self):
        for tag, names in (
                ("said Dr. Vale.", {"THE DOCTOR", "PROFESSOR ADA VALE", "BEA"}),
                ("said Dr. King Vale.", {"DR. KING A. VALE", "BEA"}),
                ("said Mrs. Vale.", {"MOTHER", "THE WIDOW VALE", "BEA"}),
                ("said Mr. Vale.", {"FATHER", "REVEREND VALE", "CAPTAIN VALE", "BEA"}),
                ("said Ms. Vale.", {"MISS VALE", "BEA"}),
                ("said Mr. and Mrs. Vale.", {"MR. VALE", "MRS. VALE"}),
                ("said St. Clare.", {"MR. ST. CLARE", "MISS ST. CLARE"}),
                ("said St. Clare.", {"MR. ST. CLARE", "DR. ST. CLARE"}),
                ("said St. Clare.", {"MR. SAINT CLARE", "DR. SAINT CLARE", "BEA"}),
                ("said Mr. Saint John.", {"ST. JOHN", "DIANA"}),
                ("St. Clare said.", {"MR. ST. CLARE", "DR. ST. CLARE"}),
                ("said Mrs. Vale.", {"VALE", "MRS. VALE", "MRS VALE"}),
                ("said Mrs. Adà Vale.", {"ADÀ VALE", "ADA VALE", "MRS. ADA VALE", "MRS ADA VALE"})):
            source = '“Bring the lantern.” ' + tag
            evidence = get_attribution_tag_evidence(self.entry, source, names)
            self.assertEqual({}, evidence)
            for answer in names:
                for cached in (None, evidence):
                    with self.subTest(tag=tag, names=names, answer=answer, cached=cached is not None):
                        report = validate_attribution(
                            self.entry, [{"n": 0, "speaker": answer}], source,
                            known_names=names, tag_evidence=cached)
                        self.assertTrue(report["passed"], report)

    def test_married_full_name_needs_distinct_roster_labels_to_refuse(self):
        for title, name in (("Mrs.", "Ada Vale"), ("Missus", "John Vale"),
                            ("Mrs.", "John Vale"), ("Mrs.", "St. Clare")):
            source = f'“Bring the lantern.” said {title} {name}.'
            bare = name.upper()
            married = "MRS. " + bare
            # Two spellings of the titled label leave the proof unresolved.
            variants = {married, "MRS " + bare}
            for labels, proof, answer, accepted in (
                    ({bare}, {}, bare, True),
                    ({bare, "MRS. BEA LEE"}, {}, bare, True),
                    ({bare, married}, {0: married}, bare, False),
                    (variants, {}, bare, True),
                    (variants | {bare}, {}, bare, False),
                    (variants | {bare}, {}, "BEA", True),
                    ({bare, "DR. " + bare, "DR " + bare}, {}, bare, True)):
                with self.subTest(title=title, name=name, labels=labels, answer=answer):
                    names = {"BEA"} | labels
                    evidence = get_attribution_tag_evidence(self.entry, source, names)
                    self.assertEqual(proof, evidence)
                    for cached in (None, evidence):
                        report = validate_attribution(
                            self.entry, [{"n": 0, "speaker": answer}], source,
                            known_names=names, tag_evidence=cached)
                        self.assertEqual(accepted, report["passed"], report)
                        if not accepted:
                            self.assertEqual("speaker_contradicts_source_tag",
                                             report["findings"][0]["code"])

    def test_unresolved_title_refuses_only_conflicting_answers(self):
        for tag, conflict, compatible in (
                ("said Mister Vale.", "MRS. ADA VALE", "MR. BEN VALE"),
                ("Mr. Vale said.", "MISSUS ADA VALE", "MR. BEN VALE"),
                ("said Dr. Vale.", "SAINT ADA VALE", "DR. BEN VALE"),
                ("said Mr. Clare.", "ST. CLARE", "BEA"),
                ("said St. Vale.", "DR. ADA VALE", "BEA"),
                ("said St. John.", "ST. DR. ST. JOHN", "BEA"),
                ("said Mr. St. John.", "ST. DOCTOR JOHN", "BEA"),
                ("said Saint Clare.", "MR. ST. CLARE", "BEA"),
                ("said Mr. St. Clare.", "MRS. ST. CLARE", "ST. CLARE")):
            with self.subTest(tag=tag):
                source = '“Bring the lantern.” ' + tag
                names = {conflict, compatible, "BEA"}
                evidence = get_attribution_tag_evidence(self.entry, source, names)
                self.assertEqual({}, evidence)
                for cached in (None, evidence):
                    for answer in names:
                        report = validate_attribution(
                            self.entry, [{"n": 0, "speaker": answer}], source,
                            known_names=names, tag_evidence=cached)
                        self.assertEqual(answer != conflict, report["passed"], report)
                        if answer == conflict:
                            self.assertEqual("speaker_contradicts_source_tag",
                                             report["findings"][0]["code"])

    def test_married_title_needs_more_than_a_surname_alias_to_an_untitled_full_name(self):
        for title in ("Mrs.", "Missus"):
            source = f'“Bring the lantern.” said {title} Vale.'
            for target, expected in (("JOHN VALE", {}), ("MRS. ADA VALE", {0: "MRS. ADA VALE"})):
                with self.subTest(title=title, target=target):
                    self.assertEqual(expected, get_attribution_tag_evidence(
                        self.entry, source, {target, "BEA"}, {"VALE": target}))

    def test_title_comparison_keeps_distinct_people_apart(self):
        for answer, evidence, same in (
                ("DR. VALE", "DOCTOR VALE", True),
                ("DOCTOR VALE", "DR. VALE", True),
                ("MISSUS JOHN VALE", "MRS. JOHN VALE", True),
                ("JOHN VALE", "MISSUS JOHN VALE", False),
                ("MISTER VALE", "MRS. VALE", False)):
            with self.subTest(answer=answer, evidence=evidence):
                report = validate_attribution(
                    self.entry, [{"n": 0, "speaker": answer}],
                    known_names={answer, evidence}, tag_evidence={0: evidence})
                self.assertEqual(same, report["passed"], report)

        # A spelled-out answer must follow the same personal alias as its tag.
        source = '“Bring the lantern.” said Bea. Doctor Vale nodded. Doctor Vale left.'
        report = validate_attribution(
            self.entry, [{"n": 0, "speaker": "Doctor Vale"}], source,
            known_names={"BEA", "DR. ADA VALE"}, speaker_aliases={"VALE": "DR. ADA VALE"})
        self.assertFalse(report["passed"], report)
        self.assertEqual("speaker_contradicts_source_tag", report["findings"][0]["code"])

        for title in ("Mrs.", "Missus", "St.", "Saint"):
            for name in ("John", "John Vale"):
                with self.subTest(title=title, name=name):
                    withheld = title in ("Mrs.", "Missus") and name == "John"
                    expected = {} if withheld else {0: name.upper()}
                    self.assertEqual(expected, self.evidence(
                        f"{name} said.", {f"{title.upper()} JOHN VALE", "BEA"}))

    def test_title_fallback_preserves_conflicts_order_and_ambiguity(self):
        def evidence(tag, aliases, names=()):
            return get_attribution_tag_evidence(
                self.entry, '“Bring the lantern.” said ' + tag + '.', names, aliases)

        self.assertEqual({}, evidence("Mr. Vale", {"VALE": "MISSUS ADA VALE"}))
        self.assertEqual({}, evidence("Mister Vale", {"VALE": "MRS. ADA VALE"}))
        self.assertEqual({}, evidence("Mister Vale", {}, {"MRS. ADA VALE"}))
        self.assertEqual({}, evidence("Mrs. Vale", {"VALE": "MISS ADA VALE"}))
        self.assertEqual({}, evidence("Ms. Vale", {"VALE": "MISSUS ADA VALE"}))
        self.assertEqual({}, evidence("Sr. Vale", {"VALE": "SAINT ADA VALE"}))
        self.assertEqual({}, evidence("Sr. Vale", {"VALE": "SISTER ADA VALE"}))
        self.assertEqual({}, evidence("St. Vale", {"VALE": "SISTER ADA VALE"}))
        self.assertEqual({}, evidence("Mrs. Vale", {"VALE": "ADA", "ADA": "MISTER VALE"}))
        self.assertEqual({}, evidence("Dr. Vale", {"VALE": "MR. DR. VALE"}))
        self.assertEqual({}, evidence("Dr. Vale", {"VALE": "MR. ADA", "MR. ADA": "DOCTOR ADA"}))
        self.assertEqual({}, evidence("Dr. Vale", {"VALE": "DOCTOR ADA"}, {"DOCTOR VALE"}))
        self.assertEqual({}, evidence("St. Vale", {}, {"VALE"}))
        # Only the accent-folded titled first name can match this alias.
        self.assertEqual({}, evidence("St. Jose", {"ST. JOSÉ VALE": "ADA"}))
        self.assertEqual({0: "ST. ADA"}, evidence("St. Jose", {"ST. JOSÉ VALE": "ST. ADA"}))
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


class SourceProofTests(unittest.TestCase):
    def check_tag(self, source, names, expected, refused, *, text="Wait,", aliases=None):
        entries = [{"type": "SPOKEN", "text": text}]
        proofs, continuations = get_attribution_tag_proofs(entries, source, names, aliases)
        self.assertEqual({}, continuations)
        evidence = get_attribution_tag_evidence(entries, source, names, aliases)
        self.assertEqual({0: expected} if expected else {}, evidence)
        for answer in names:
            for cached in (None, evidence):
                with self.subTest(source=source, answer=answer, cached=cached is not None):
                    report = validate_attribution(
                        entries, [{"n": 0, "speaker": answer}], source, known_names=names,
                        tag_evidence=cached, speaker_aliases=aliases)
                    self.assertEqual(answer not in refused, report["passed"], report)
                    if answer in refused:
                        self.assertEqual(["speaker_contradicts_source_tag"],
                                         [finding["code"] for finding in report["findings"]])
        return proofs

    def test_british_tags_keep_offsets_and_ignore_apostrophes(self):
        names = {"MARA", "BEN"}
        for opening, closing in (("‘", "’"), ("'", "'")):
            for text in ("Wait,", "Can't O'Brien wait?"):
                with self.subTest(opening=opening, text=text):
                    source = f"{opening}{text}{closing} Mara said. Ben left."
                    proof = self.check_tag(source, names, "MARA", {"BEN"}, text=text)[0]
                    self.assertEqual("Mara", source[slice(*proof["name_bounds"])])
                    self.assertEqual(text, source[slice(*proof["quote_bounds"])])
        for source, text in (("Can't O'Brien wait? Mara said.", "t O"),
                             ("'Wait!' Mara said, 'Go.'", "Wait!"),
                             ("‘Wait,’ Mara said. ‘Wait,’ Ben said.", "Wait,"),
                             ("“She cried, ‘Wait,’ Mara said.”", "Wait,"),
                             ("“Wait,” Mara said. ‘Go.’", "Go."),
                             ("‘Wait,’ Mara said. “Go.”", "Go."),
                             ("‘Wait,’ Mara said, ‘Go.’", "Go.")):
            with self.subTest(source=source):
                self.check_tag(source, names, None, set(), text=text)
        self.check_tag("'Wait,' said O'Brien.", {"O'BRIEN", "BEN"}, "O'BRIEN", {"BEN"})

    def test_closing_tag_on_a_carried_quote_needs_a_known_opening(self):
        names = {"MARA", "BEN"}
        text = "under the stone,"
        chunk = text + "” Mara whispered. Ben left."
        self.check_tag(chunk, names, None, set(), text=text)
        self.check_tag("“Look " + chunk, names, None, set(), text=text)
        entries = [{"type": "SPOKEN", "text": part} for part in ("Look", text)]
        self.assertEqual({0: "MARA", 1: "MARA"}, get_attribution_tag_evidence(entries, "“Look " + chunk, names))
        self.check_tag("“Thunder the stone,” Mara said.", names, None, set(), text=text)
        self.check_tag("“Look " + chunk + " " + text, names, None, set(), text=text)

    def test_split_needs_the_matching_spoken_prefix_and_a_word_break(self):
        for kind, prefix, opening in (("SPOKEN", "Hi,", "“Hi,” Ben said. “Look "),
                                      ("NARRATOR", "Look", "“Look "),
                                      ("SPOKEN", "Look-", "“Look-")):
            with self.subTest(kind=kind, prefix=prefix):
                entries = [{"type": kind, "text": prefix}, {"type": "SPOKEN", "text": "under the stone,"}]
                source = opening + "under the stone,” Mara whispered."
                self.assertNotIn(1, get_attribution_tag_evidence(entries, source, {"MARA", "BEN"}))

    def test_crossing_quotes_leave_clean_siblings_on_both_sides(self):
        source = "‘Wait,’ Mara said. ‘Stop “Stay,’ Ben said.” Bea said. ‘Go,’ Nita said."
        names = {"MARA", "BEN", "BEA", "NITA"}
        for text, expected in (("Wait,", "MARA"), ("Go,", "NITA"),
                               ("Stop “Stay,", None), ("Stay,’ Ben said.", None)):
            with self.subTest(text=text):
                self.check_tag(source, names, expected, names - {expected} if expected else set(), text=text)

    def test_crossing_chain_cannot_expose_nested_tags_or_change_auto(self):
        from pass_quality import _get_outer_quote_intervals

        paired = [(2, 10), (12, 16), (18, 30), (33, 36)]
        singles = [(0, 1, 5, 5), (6, 7, 8, 8), (9, 10, 14, 14), (15, 16, 20, 20),
                   (21, 22, 24, 24), (25, 26, 29, 29)]
        self.assertIsNone(_get_outer_quote_intervals(paired, singles))
        self.assertEqual([(33, 36)], _get_outer_quote_intervals(paired, singles, skip_crossings=True))

    def test_saint_spellings_join_without_erasing_title_or_accent_conflicts(self):
        for printed, listed in (("St.", "SAINT"), ("Saint", "ST.")):
            source = f"“Wait,” said Mr. {printed} Clare."
            titled = f"MR. {listed} CLARE"
            for bare in ("ST. CLARE", "SAINT CLARE"):
                with self.subTest(printed=printed, bare=bare):
                    self.check_tag(source, {titled, bare, "BEA"}, titled, {"BEA"})
        self.check_tag("“Wait,” said Mr. Saint Clare.", {"MR. ST. CLARE", "MR. SAINT CLÀRE"},
                       "MR. ST. CLARE", {"MR. SAINT CLÀRE"})
        self.check_tag("“Wait,” said St. Clare.", {"ST. DR. CLARE", "BEA"}, None, {"ST. DR. CLARE"})
        self.check_tag("“Wait,” said St. Clàre.", {"MR. ST. CLARE", "DR. ST. JOHN"},
                       None, {"DR. ST. JOHN"})
        self.check_tag("“Wait,” said St. Clare.", {"MR. SAINT CLARE", "ST. CLARE", "BEA"},
                       "ST. CLARE", {"BEA"})

    def test_dotted_titles_keep_initials_and_the_surname(self):
        for title in ("Mr.", "Ms.", "Dr.", "Mrs.", "Missus"):
            for initials in ("J.", "J. R."):
                name = f"{title} {initials} Vale"
                expected = name.replace("Missus", "Mrs.").upper()
                for tag in (f"said {name}.", f"{name} said."):
                    with self.subTest(tag=tag):
                        source = "“Wait,” " + tag
                        proof = self.check_tag(source, {expected, "BEA"}, expected, {"BEA"})[0]
                        self.assertEqual(name, source[slice(*proof["name_bounds"])])
        self.check_tag("“Wait,” said Mrs. J. R. Vale.", {"MRS. J. R. VALE", "MRS. J. VALE"},
                       "MRS. J. R. VALE", {"MRS. J. VALE"})
        self.check_tag("“Wait,” said Mr. J. Vale.", {"MR. J. VALE", "MRS. J. VALE"},
                       "MR. J. VALE", {"MRS. J. VALE"})
        for title in ("Mr.", "Ms.", "Dr."):
            with self.subTest(title=title):
                self.check_tag(f"“Wait,” said {title} J. Vale.", {"J. VALE", "BEA"}, "J. VALE", {"BEA"})

    def test_lowercase_letter_does_not_extend_the_tag_past_a_period(self):
        from pass_quality import _get_direct_speech_tag

        self.assertIsNone(_get_direct_speech_tag(" said Mrs. j. Vale.", set()))

    def test_unresolved_st_surnames_with_an_initial_do_not_conflict(self):
        for subject, answer in (("St. J. Rivers", "ST. JOHN RIVERS"),
                                ("St. J. Rivers", "ST. RIVERS"),
                                ("Mr. St. J. Rivers", "MR. ST. RIVERS"),
                                ("St. A. Moss", "ST. MOSS"),
                                ("St. Moss", "ST. A. MOSS"),
                                ("St. Moss", "ST. A MOSS")):
            with self.subTest(subject=subject, answer=answer):
                self.check_tag(f"“Wait,” said {subject}.", {answer, "BEA"}, None, set())
        self.check_tag("“Wait,” said Mr. St. J. Rivers.", {"MRS. ST. RIVERS", "BEA"},
                       None, {"MRS. ST. RIVERS"})

    def test_only_a_single_letter_st_surname_word_is_an_initial(self):
        self.check_tag("“Wait,” said St. Jo. Rivers.", {"ST. CLARE", "BEA"}, None, {"ST. CLARE"})
        self.check_tag("“Wait,” said St. Clare.", {"ST. JOHN A. RIVERS", "BEA"},
                       None, {"ST. JOHN A. RIVERS"})

    def test_unresolved_st_surnames_distinguish_clare_from_john(self):
        self.check_tag("“Wait,” said St. John.", {"MR. ST. JOHN RIVERS", "BEA"}, None, set())
        for spelling in ("St.", "Saint"):
            for first, other in (("Clare", "John"), ("John", "Clare")):
                with self.subTest(spelling=spelling, first=first):
                    same = f"MR. {spelling} {first}".upper()
                    wrong = f"DR. {spelling} {other}".upper()
                    self.check_tag(f"“Wait,” said St. {first}.",
                                   {same, f"DR. {spelling} {first}".upper(), wrong, "BEA"}, None, {wrong})
                    bare = f"ST. {first}".upper()
                    different = f"SAINT {other}".upper()
                    self.check_tag(f"“Wait,” said Mr. {spelling} {first}.",
                                   {bare, different, "BEA"}, None, {different})

    def test_mrs_st_clare_does_not_identify_the_untitled_person(self):
        source = "“Wait,” said Mrs. St. Clare."
        names = {"ST. CLARE", "MR. ST. CLARE", "BEA"}
        self.check_tag(source, names, None, {"MR. ST. CLARE"})
        self.check_tag(source, names | {"MRS. ST. CLARE"}, "MRS. ST. CLARE", names)

    def test_saint_after_a_title_needs_one_compatible_roster_name(self):
        for printed, listed in (("Saint", "ST."), ("St.", "SAINT")):
            for surname in ("John", "Clare"):
                with self.subTest(printed=printed, surname=surname):
                    source = f"“Wait,” said Mr. {printed} {surname}."
                    names = {f"MR. {listed} JOHN", f"MR. {listed} CLARE"}
                    expected = f"MR. {listed} {surname}".upper()
                    self.check_tag(source, names, expected, names - {expected})
                    self.check_tag(source, {"ST. " + surname.upper(), "BEA"}, None, set())
        self.check_tag("“Wait,” said Mr. Saint John.", {"MR. ST. JOHN", "MR ST JOHN", "BEA"},
                       None, set())
        self.check_tag("“Wait,” said Mr. Saint John.", {"MR. SAINT JOHN RIVERS", "BEA"},
                       "MR. SAINT JOHN RIVERS", {"BEA"})
        self.check_tag("“Wait,” said Saint Clare.", {"MR. ST. CLARE", "BEA"}, None, {"MR. ST. CLARE"})

    def test_mrs_initial_keeps_surname_in_proof_and_unresolved_subject(self):
        for tag in ("said Mrs. J. Vale.", "Mrs. J. Vale said."):
            with self.subTest(tag=tag):
                source = "“Wait,” " + tag
                names = {"MR. J. VALE", "MRS. J. VALE", "J. VALE", "BEA"}
                proof = self.check_tag(source, names, "MRS. J. VALE", names - {"MRS. J. VALE"})[0]
                self.assertEqual("Mrs. J. Vale", source[slice(*proof["name_bounds"])])
                unresolved = self.check_tag(source, {"J. VALE", "BEA"}, None, set())
                self.assertEqual({0: "Mrs. J. Vale"}, unresolved.unresolved_titles)
                self.check_tag(source, names | {"MRS J VALE"}, None, {"MR. J. VALE", "J. VALE"})

    def test_sr_alias_abstains_but_sister_does_not_mean_senior(self):
        for target in ("SISTER ADA VALE", "SAINT ADA VALE"):
            self.check_tag("“Wait,” said Sr. Vale.", {target, "BEA"}, None, set(),
                           aliases={"VALE": target})
        self.check_tag("“Wait,” said Sister Mary.", {"SR MARY", "MARY SR", "BEA LEE"},
                       "SISTER MARY", {"MARY SR", "BEA LEE"})
