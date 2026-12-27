"""A real name can still contradict the speaker named by a source tag."""
import unittest
from unittest.mock import patch

import three_pass_generate as tp
from generate_script import LLMGenParams
from pass_quality import (get_attribution_tag_evidence, get_attribution_tag_proofs,
                          validate_attribution)
from tests.test_three_pass_generate import _client_returning
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


class SourceTagTests(unittest.TestCase):
    TEXT = 'Bring the silver lantern.'
    FROZEN = [{'type': 'SPOKEN', 'text': TEXT}]
    NAMES = {'MARA', 'ELENA'}

    def report(self, source, speaker='ELENA', names=None, aliases=None):
        return validate_attribution(self.FROZEN, [{'n': 0, 'speaker': speaker}],
                                    source_text=source, known_names=names or self.NAMES,
                                    speaker_aliases=aliases)

    def test_both_tag_orders_reject_another_real_character(self):
        for tag in ('Mara said.', 'said Mara.', 'Mara whispered, looking away.'):
            source = f'“{self.TEXT}” {tag} Elena watched Mara.'
            with self.subTest(tag=tag):
                report = self.report(source)
                self.assertFalse(report['passed'])
                self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])
                self.assertEqual('MARA', report['findings'][0]['expected'])
                self.assertTrue(self.report(source, 'MARA')['passed'])

    def test_abbreviated_and_full_titles_remain_the_same_identity(self):
        # #2388 regression guard: the continuation guard must NOT extend the
        # shared title vocabulary. If it does, a correct abbreviated answer to
        # a full-title tag is rejected as a different character.
        for answered, tag in (
                ('CAPT WENTWORTH', 'Captain Wentworth'),
                ('REV COLLINS', 'Reverend Collins'),
                ('ST JOHN', 'Saint John'),
                ('PROF HIGGINS', 'Professor Higgins')):
            with self.subTest(answered=answered):
                for narration in (f'said {tag}.', f'{tag} said.'):
                    source = (f'{answered.title()} came in. {answered.title()} sat. '
                              f'{tag} came in. {tag} sat down. Anne waved. '
                              f'Anne smiled. “Go,” {narration}')
                    frozen = [{'type': 'SPOKEN', 'text': 'Go,'},
                              {'type': 'NARRATOR', 'text': narration}]
                    with self.subTest(narration=narration):
                        report = validate_attribution(
                            frozen,
                            [{'n': 0, 'speaker': answered},
                             {'n': 1, 'speaker': 'NARRATOR'}],
                            source_text=source,
                            known_names={answered, 'ANNE'})
                        self.assertTrue(report['passed'], report)

    def test_uncertain_sources_abstain(self):
        sources = (
            f'“{self.TEXT}” Mara said. “{self.TEXT}” Elena said.',
            f'“First, {self.TEXT}” Mara said.',
            f'“{self.TEXT} Then we leave.” Mara said.',
            f'“{self.TEXT}”\n\nMara said.',
            f'“{self.TEXT}” she said.',
            f'“{self.TEXT}” He said.',
            f'“{self.TEXT}” Mara’s said.',
            f'“{self.TEXT}” Mara’s voice rang out.',
            f'“{self.TEXT}” Mara said the final words of the spell.',
            f'“{self.TEXT}” said Mara the enchantment.',
            f'“{self.TEXT}” Mara dijo.',
            f'{self.TEXT} Mara said.',
            f'“Elena recalled \"{self.TEXT}\" Mara said.”',
            f'\"Elena recalled “{self.TEXT}” Mara said.\"',
            f'“{self.TEXT}\" Mara said.',
        )
        for source in sources:
            with self.subTest(source=source):
                self.assertTrue(self.report(source, names=self.NAMES | {'HE', 'MARAS'})['passed'])

    def test_aliases_and_first_name_ambiguity(self):
        source = f'“{self.TEXT}” Mara said.'
        self.assertTrue(self.report(source, 'MARA JONES',
            {'MARA JONES', 'MARA SMITH', 'ELENA'})['passed'])
        self.assertTrue(self.report(source, 'ELENA',
            {'MARA JONES', 'MARA SMITH', 'ELENA'})['passed'])
        self.assertTrue(self.report(source, 'MARY',
            {'MARA', 'MARY', 'ELENA'}, {'MARY': 'MARA'})['passed'])
        report = self.report(f'“{self.TEXT}” Mary said.', 'ELENA',
            {'MARA', 'MARY', 'ELENA'}, {'MARY': 'MARA'})
        self.assertEqual('MARA', report['findings'][0]['expected'])
        self.assertTrue(self.report(source, 'MARA JONES',
            {'MARA JONES', 'ELENA'})['passed'])

    def test_unresolved_proposed_name_and_unknown_abstain(self):
        source = f'“{self.TEXT}” Mara said. Louise arrived.'
        self.assertTrue(self.report(source, 'LOUISE')['passed'])
        self.assertTrue(self.report(source, 'UNKNOWN')['passed'])

    def test_batches_reuse_only_the_current_books_quote_index(self):
        import dialogue_spans
        import pass_quality as pq
        pq._get_tag_source_index.cache_clear()
        self.addCleanup(pq._get_tag_source_index.cache_clear)
        source = '“Wait,” Mara said. “Go\u00adod.” Elena said.'
        second = [{'type': 'SPOKEN', 'text': 'Good.'}]
        with patch.object(dialogue_spans, 'spoken_spans', wraps=dialogue_spans.spoken_spans) as scan:
            first, _ = get_attribution_tag_proofs([{'type': 'SPOKEN', 'text': 'Wait,'}], source, self.NAMES)
            proof, _ = get_attribution_tag_proofs(second, source, self.NAMES)
            self.assertEqual('MARA', first[0]['speaker'])
            self.assertIn(0, proof)
            self.assertEqual('ELENA', proof[0]['speaker'])
            self.assertEqual('Go\u00adod.', source[slice(*proof[0]['quote_bounds'])])
            self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
                second, source, {'MARA'}, {'ELENA': 'MARA'}))
            self.assertEqual(1, scan.call_count)
            self.assertEqual({}, get_attribution_tag_evidence(second, source + ' Good.', self.NAMES))
            self.assertEqual(2, scan.call_count)
            # Evicting the previous book confirms maxsize=1.
            self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
                second, source, {'MARA'}, {'ELENA': 'MARA'}))
            self.assertEqual(3, scan.call_count)
            plain = '“Good.” Elena said.'
            proof, _ = get_attribution_tag_proofs(second, plain, self.NAMES)
            self.assertIn(0, proof)
            self.assertEqual([1, 6], proof[0]['quote_bounds'])

    def test_an_abbreviated_title_never_supplies_the_speaker(self):
        names = {'VALE', 'BEN', 'KIT'}
        for title in ('Col.', 'Capt.', 'Gen.', 'Rev.', 'St.', 'Prof.',
                      'Lt.', 'Sgt.', 'Maj.', 'M.', 'Pvt.', 'Cpl.'):
            for tag in (f'says {title} Ben.', f'says {title}\nBen with a nod,'):
                with self.subTest(tag=tag):
                    source = f'“Wait,” returns Vale, “{self.TEXT}” {tag}'
                    self.assertEqual(({}, {}), get_attribution_tag_proofs(self.FROZEN, source, names))
                    self.assertTrue(self.report(source, 'BEN', names)['passed'])
        for title in ('Capt', 'Col', 'Cpl', 'Pvt'):
            with self.subTest(undotted=title):
                source = f'{title} Ben entered. “{self.TEXT}” says {title}. Ben.'
                self.assertEqual(({}, {}), get_attribution_tag_proofs(self.FROZEN, source, {'VALE', 'BEN'}))
                self.assertTrue(self.report(source, 'BEN', {'VALE', 'BEN'})['passed'])
        source = f'Capt Ben entered. “{self.TEXT}” says Capt. Ben with the air of a tired man.'
        self.assertEqual(({}, {}), get_attribution_tag_proofs(self.FROZEN, source, names))
        source = f'“{self.TEXT}” says Mlle. Anne.'
        proof, _ = get_attribution_tag_proofs(self.FROZEN, source, {'MLLE ANNE', 'MLLE LUCY'})
        self.assertIn(0, proof)
        self.assertEqual('MLLE ANNE', proof[0]['speaker'])
        self.assertEqual('Mlle. Anne', source[slice(*proof[0]['name_bounds'])])
        source = f'“{self.TEXT}” says Kit. Vale left.'
        self.assertEqual({0: 'KIT'}, get_attribution_tag_evidence(self.FROZEN, source, names))
        source = f'“First,” says Col. Ben with a nod. “Wait,” returns Vale, “{self.TEXT}”'
        self.assertEqual(({}, {}), get_attribution_tag_proofs(self.FROZEN, source, names, {'COL': 'VALE'}))

    def test_a_period_only_spelling_cannot_prove_its_own_speaker(self):
        names = {'VALE', 'BEN', 'KIT', 'HUDDLE'}
        titles = ('Lieut.', 'Mdlle.', 'Mons.', 'Insp.', 'Sen.', 'Gov.', 'Pres.', 'Det.',
                  'Bro.', 'Sra.', 'Srta.', 'Rt.', 'Comdr.', 'Serg.', 'Sergt.', 'Adjt.',
                  'Ens.', 'Msgr.', 'Bp.', 'Hr.', 'Frl.', 'Sig.', 'Dña.', "Gen'l.",
                  'Lieut.-Col.', 'Lt.-Col.', 'Cpt.', 'Cdr.', 'J.', 'J. R.')
        for title in (*titles, 'J. P.'):
            speaker = 'Huddle' if title == 'J. P.' else 'Ben'
            prior = f'{title} {speaker} arrived. {title} {speaker} waited.'
            for tag in (f'said {title} {speaker}.', f'says {title}\n{speaker} with a nod,'):
                with self.subTest(tag=tag):
                    source = f'{prior} “Wait,” returns Vale, “{self.TEXT}” {tag}'
                    self.assertTrue(self.report(source, speaker.upper(), names)['passed'])
                    self.assertEqual(({}, {}), get_attribution_tag_proofs(self.FROZEN, source, names))

    def test_undotted_names_need_a_whole_word_at_the_folded_offset(self):
        for prior, name, expected in (('Jo came.', 'Jo', {0: 'JO'}),
                                      ('The chil\u00add left.', 'Jo', {}),
                                      ('2Kit came.', 'Kit', {})):
            with self.subTest(prior=prior):
                source = f'{prior} “{self.TEXT}” said {name}. Vale left.'
                self.assertEqual(expected, get_attribution_tag_evidence(self.FROZEN, source))

    def test_undotted_index_pins_boundaries_folding_case_and_period_spacing(self):
        cases = (
            # One-letter names and lone letters with combining marks stay blocked.
            ('J came.', 'J', {}),
            ('A\u0301 came.', 'A\u0301', {}),
            ('A\u0903 came.', 'A\u0903', {}),
            ('A\u20dd came.', 'A\u20dd', {}),
            # Dotted and undotted names after or containing silent word characters.
            ('The chil\u00add left. Jo.', 'Jo', {}),
            ('The chil\u00add left. Jo arrived.', 'Jo', {0: 'JO'}),
            ('Ki\u00adt came.', 'Kit', {0: 'KIT'}),
            ('Ki\u2060t came.', 'Kit', {0: 'KIT'}),
            ('The chil\u2060d left.', 'Jo', {}),
            # Prefix and suffix word characters prevent matching a bare name.
            ('_Kit came.', 'Kit', {}),
            ('aKit came.', 'Kit', {}),
            ("Jo's hat fell.", 'Jo', {}),
            ('Jo’s hat fell.', 'Jo', {}),
            ('Jo-Ann came.', 'Jo', {}),
            ('Jo-Ann came.', 'Jo-Ann', {0: 'JO-ANN'}),
            ("O'Neil came.", "O'Neil", {0: "O'NEIL"}),
            ('O’Neil came.', 'O’Neil', {0: 'O’NEIL'}),
            ("X'Jo came. Jo. Jo.", 'Jo', {}),
            ('X’Jo came. Jo. Jo.', 'Jo', {}),
            ('X-Jo came. Jo. Jo.', 'Jo', {}),
            ('Jo_ came.', 'Jo', {}),
            ('Jo2 came.', 'Jo', {}),
            # Initial capitalization, NFC normalization, and Unicode casefolding.
            # Two dotted forms satisfy attestation, so only isupper() blocks "bill"
            # and the titlecase (Lt) initial "ǅ" while Lu initials pass.
            ('The bill paid. Bill. Bill.', 'Bill', {}),
            ('ǅo came. Ǆo. Ǆo.', 'Ǆo', {}),
            ('Éd came.', 'Éd', {0: 'ÉD'}),
            ('JO came.', 'Jo', {0: 'JO'}),
            ('ÉD came.', 'Éd', {0: 'ÉD'}),
            ('É came.', 'É', {}),
            ('Éva came.', 'Éva', {0: 'ÉVA'}),
            ('Ǆo came.', 'Ǆo', {0: 'ǄO'}),
            ('jO came. Jo. Jo.', 'Jo', {}),
            ('Ｊｏ came. Jo. Jo.', 'Jo', {}),
            ('Aǰ came.', 'Aǰ', {0: 'AJ\u030c'}),
            ('KIT came.', 'Kit', {0: 'KIT'}),
            ('McLeod came.', 'McLeod', {0: 'MCLEOD'}),
            ('Jose\u0301 came.', 'José', {0: 'JOSÉ'}),
            ('José came.', 'Jose\u0301', {0: 'JOSE\u0301'}),
            ('Straße came.', 'Straße', {0: 'STRASSE'}),
            # Same-line period spacing, occurrence order, and adjacent punctuation.
            ('Ben .', 'Ben', {}),
            ('Ben\t.', 'Ben', {}),
            ('Ben \t .', 'Ben', {}),
            ('Ben  .', 'Ben', {}),
            ('Ben\t\t.', 'Ben', {}),
            ('Ben\t  \t  .', 'Ben', {}),
            ('Ben...', 'Ben', {}),
            ('Ben \n\t.', 'Ben', {0: 'BEN'}),
            ('Ben\n.', 'Ben', {0: 'BEN'}),
            ('Ben\r.', 'Ben', {0: 'BEN'}),
            ('Ben\v.', 'Ben', {0: 'BEN'}),
            ('Ben\f.', 'Ben', {0: 'BEN'}),
            ('Ben\xa0.', 'Ben', {0: 'BEN'}),
            ('Ben. Ben arrived.', 'Ben', {0: 'BEN'}),
            ('Ben arrived. Ben.', 'Ben', {0: 'BEN'}),
            ('Ben, waiting.', 'Ben', {0: 'BEN'}),
            ('Ben’s hat fell.', 'Ben', {}),
            ('Ben-hur arrived.', 'Ben', {}),
            ('Jo.Vi', 'Vi', {0: 'VI'}),
            ('Jo.2', 'Jo', {}),
            ('“Jo.”', 'Jo', {}),
            ('‘Jo.’', 'Jo', {}),
            ('"Jo."', 'Jo', {}),
            ("'Jo.'", 'Jo', {}),
            ('«Jo.»', 'Jo', {}),
        )
        for prior, name, expected in cases:
            with self.subTest(prior=prior, name=name):
                source = f'{prior} “{self.TEXT}” said {name}. Vale left.'
                self.assertEqual(expected, get_attribution_tag_evidence(self.FROZEN, source))

    def test_only_spaces_and_tabs_can_separate_a_name_from_its_period(self):
        # Other Unicode whitespace, invisible format characters and punctuation end the name.
        for separator in ('\x1c\x1d\x1e\x1f\x85\u1680\u2000\u2001\u2002\u2003\u2004\u2005'
                          '\u2006\u2007\u2008\u2009\u200a\u200b\u200c\u200d\u200e\u200f'
                          '\u2028\u2029\u202f\u205f\u3000\ufeff;:!?…．。'):
            with self.subTest(separator=separator):
                source = f'Ben{separator}. “{self.TEXT}” said Ben. Vale left.'
                self.assertEqual({0: 'BEN'}, get_attribution_tag_evidence(self.FROZEN, source))

    def test_undotted_keys_preserve_the_whole_token_before_speaker_resolution(self):
        import pass_quality as pq

        # Roster and attestation checks can hide changes to the indexed spelling.
        for source, expected in (
            ('Jo. Wait. Jo', {'jo'}),
            ('Jo. JO. ÉD. Éva. Ǆo. Jo\t .', set()),
            ('jo ben éva ǅ ǅoo JoE', {'joe'}),
            ('Jo\u00ad. Kit. Ben.', set()),
            ('Jo\u00ad. J\u2060o. K\u00ad\u2060it', {'kit'}),
            ('J É ẞ A\u0301\u20dd ǅo jO 中a', set()),
            ('JO ÉD Éva Ǆo Ⅲo İo Βο Дя', {'jo', 'éd', 'éva', 'ǆo', 'ⅲo', 'i\u0307o', 'βο', 'дя'}),
            # NFC composes the capital I before casefold expands it again.
            ('I\u0307\u0316o', {'i\u0307\u0316o'}),
            ('A-ı JoʼVi', {'a-ı', 'joʼvi'}),
            ('E\u0301d Xı Aǰ Straße Ｊｏ', {'éd', 'xı', 'aj\u030c', 'strasse', 'ｊｏ'}),
            ('2Jo _Jo xJo २Jo éJo', set()),
            ('.Vi 2-Jo _-Bo -Ed', {'jo', 'bo', 'vi', 'ed'}),
            ("2'Jo 2’Bo", {'jo', 'bo'}),
            ("'Jo ’Bo", {'jo', 'bo'}),
            ("A_ B2 C’ D' E-", {'a_', 'b2', 'c’', "d'", 'e-'}),
            ('Aʼ A² A中 Aǅ AⅢ', {'aʼ', 'a²', 'a中', 'aǆ', 'aⅲ'}),
            ('Jo_ Jo2 Jo२ Jo²', {'jo_', 'jo2', 'jo२', 'jo²'}),
            ("Jo’ Jo' Jo- Jo’s Jo's Jo-Kit", {'jo’', "jo'", 'jo-', 'jo’s', "jo's", 'jo-kit'}),
            ('Jo\u0903 Jo\u20dd Jo\U000e0100', {'jo\u0903', 'jo\u20dd', 'jo\U000e0100'}),
            ('Alexandria-Silverstone', {'alexandria-silverstone'}),
            ('Jo.Vi', {'vi'}),
            ('Jo.2', set()),
            ('“Jo.”', set()),
            ('‘Jo.’', set()),
            ('"Jo."', set()),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, pq._get_tag_source_index(source)[-1])

        for separator in '‘‐‑–—·/:\u200b\u200c\u200d\t&(“”"\u201a\ufeff\u200e\u200f\u061c`\u2032':
            with self.subTest(separator=separator):
                self.assertEqual({'jo', 'vi'}, pq._get_tag_source_index(f'Jo{separator}Vi')[-1])

    @staticmethod
    def _combining_mark_runs():
        import unicodedata

        runs = []
        start = end = None
        for lo, hi in ((0x0300, 0x20000), (0xE0100, 0xE01F0)):
            for cp in range(lo, hi):
                if unicodedata.category(chr(cp)) in ('Mn', 'Mc', 'Me'):
                    if start is None:
                        start = end = cp
                    elif cp == end + 1:
                        end = cp
                    else:
                        runs.append((start, end))
                        start = end = cp
        if start is not None:
            runs.append((start, end))
        return runs

    def test_undotted_index_keeps_words_joined_across_all_combining_mark_range_endpoints(self):
        import unicodedata
        import pass_quality as pq

        # Compute every contiguous combining-mark run independently so deleting
        # or shrinking any range or singleton in _TAG_WORD fails both direct
        # index checks and public attribution checks.
        runs = self._combining_mark_runs()

        endpoints = []
        for lo, hi in runs:
            endpoints.append(chr(lo))
            if hi != lo:
                endpoints.append(chr(hi))

        for required in ('\u0300', '\u0591', '\u0610', '\u1ab0',
                         '\u1dc0', '\u20d0', '\ufe00', '\U000e0100'):
            self.assertIn(required, endpoints)

        parsed = []
        chars = pq._COMBINING_MARK_CHARS
        i = 0
        while i < len(chars):
            if i + 2 < len(chars) and chars[i + 1] == '-':
                parsed.extend((chars[i], chars[i + 2]))
                i += 3
            else:
                parsed.append(chars[i])
                i += 1
        self.assertEqual(endpoints, parsed)

        for ch in endpoints:
            token = f'Jo{ch}Vi'
            expected_key = unicodedata.normalize('NFC', token).casefold()
            with self.subTest(codepoint=f'U+{ord(ch):04X}'):
                undotted = pq._get_tag_source_index(token)[-1]
                self.assertEqual({expected_key}, undotted)
                self.assertNotIn('jo', undotted)
                self.assertNotIn('vi', undotted)
                source = f'{token} “{self.TEXT}” said Vi. Vale left.'
                self.assertEqual({}, get_attribution_tag_evidence(self.FROZEN, source))

    def test_undotted_index_splits_words_across_all_outer_combining_mark_boundaries(self):
        import re
        import unicodedata
        import pass_quality as pq
        from silent_word_characters import SILENT_WORD_CHARACTERS

        # Derive every code point immediately outside the contiguous
        # combining-mark runs independently so widening any range or singleton
        # in _TAG_WORD fails both direct index checks and public attribution
        # checks.
        runs = self._combining_mark_runs()
        outer = []
        for cp in sorted({bound for lo, hi in runs for bound in (lo - 1, hi + 1)
                          if 0 <= bound <= 0x10FFFF and not 0xD800 <= bound <= 0xDFFF}):
            ch = chr(cp)
            if (unicodedata.category(ch) in ('Mn', 'Mc', 'Me')
                    or ch in ("'", '’', '-')
                    or ch in SILENT_WORD_CHARACTERS
                    or re.fullmatch(r'\w', ch)):
                continue
            outer.append(ch)

        for required in ('\u02ff', '\u0482', '\u05be', '\u061b',
                         '\u0964', '\u1aaf', '\u20f1', '\ufe10'):
            self.assertIn(required, outer)

        for ch in outer:
            token = f'Jo{ch}Vi'
            with self.subTest(codepoint=f'U+{ord(ch):04X}'):
                undotted = pq._get_tag_source_index(token)[-1]
                self.assertEqual({'jo', 'vi'}, undotted)
                source = f'{token} “{self.TEXT}” said Vi. Vale left.'
                self.assertEqual({0: 'VI'}, get_attribution_tag_evidence(self.FROZEN, source))

    def test_undotted_index_skips_unicode_digits_before_word_connectors(self):
        import unicodedata
        import pass_quality as pq

        # Non-ASCII decimal digits (Nd) must stay excluded from _TAG_WORD's leading
        # class [^\W\d_]; otherwise a digit plus connector ('-', "'", '’') swallows
        # the following name and the uppercase gate drops the whole token.
        non_ascii_digits = [
            chr(cp) for cp in range(0x80, 0x110000)
            if unicodedata.category(chr(cp)) == 'Nd'
        ]
        sample_digits = (
            '\u0968', '\u0662', '\u06f2', '\uff12', '\u09e8',
            '\u0a68', '\u0be8', '\u0e52', '\U0001d7ce',
        )
        for required in sample_digits:
            self.assertIn(required, non_ascii_digits)

        for digit in non_ascii_digits:
            self.assertEqual(
                {'vi'}, pq._get_tag_source_index(f'{digit}-Vi')[-1],
                f'U+{ord(digit):04X}',
            )

        for lead in (*sample_digits, '_'):
            for connector in ('-', "'", '’'):
                prefix = f'{lead}{connector}Vi arrived.'
                with self.subTest(lead=f'U+{ord(lead):04X}', connector=connector):
                    self.assertEqual({'vi'}, pq._get_tag_source_index(prefix)[-1])
                    source = f'{prefix} “{self.TEXT}” said Vi. Vale left.'
                    self.assertEqual({0: 'VI'}, get_attribution_tag_evidence(self.FROZEN, source))

        for digit in sample_digits:
            prefix = f'{digit}Vi arrived.'
            with self.subTest(attached=f'U+{ord(digit):04X}'):
                self.assertEqual(set(), pq._get_tag_source_index(prefix)[-1])
                source = f'{prefix} “{self.TEXT}” said Vi. Vale left.'
                self.assertEqual({}, get_attribution_tag_evidence(self.FROZEN, source))

    def test_undotted_index_splits_words_across_bmp_non_word_punctuation_and_symbols(self):
        import re
        import unicodedata
        import pass_quality as pq
        from silent_word_characters import SILENT_WORD_CHARACTERS

        # Derive every BMP non-word punctuation, dash, quote, connector, space/separator,
        # symbol, format, and control character independently so adding any lookalike to
        # _TAG_WORD's tail class or _TAG_PERIOD fails both direct and public checks.
        categories = (
            'Pd', 'Ps', 'Pe', 'Pi', 'Pf', 'Po', 'Pc',
            'Sm', 'Sc', 'Sk', 'So', 'Zs', 'Zl', 'Zp', 'Cf', 'Cc',
        )
        non_word_chars = [
            chr(cp) for cp in range(0x10000)
            if unicodedata.category(chr(cp)) in categories
            and unicodedata.category(chr(cp)) not in ('Mn', 'Mc', 'Me')
            and chr(cp) not in ("'", '’', '-', '.')
            and chr(cp) not in SILENT_WORD_CHARACTERS
            and not re.fullmatch(r'\w', chr(cp))
        ]
        round7_chars = ('\u2212', '\uff0d', '\u30fb', '\u00ab', '\u2012')
        for required in round7_chars:
            self.assertIn(required, non_word_chars)

        for ch in (*non_word_chars, '\U00010100', '\U00010101', '\U0001f642'):
            self.assertEqual(
                {'jo', 'vi'}, pq._get_tag_source_index(f'Jo{ch}Vi')[-1],
                f'U+{ord(ch):04X}',
            )

        public_chars = []
        seen = set()
        for ch in non_word_chars:
            cat = unicodedata.category(ch)
            if (cat == 'Pd'
                    or (cat in ('Pi', 'Pf') and ch != '\u201c')
                    or (cat == 'Sm' and (ord(ch) < 0x100
                                         or 0x2200 <= ord(ch) <= 0x22FF
                                         or ord(ch) >= 0xFE00))):
                if ch not in seen:
                    seen.add(ch)
                    public_chars.append(ch)
        for ch in (
            '\u00b7', '\u2027', '\u30fb', '\u22c5', '\uff65',
            '(', '[', '{', '\uff08', ')', ']', '}', '\uff09',
            ',', ';', ':', '!', '?', '/', '\u2024', '\u2026', '\u3002', '\uff0e',
            '\u203f', '\u2040', '\uff3f',
            ' ', '\xa0', '\u2000', '\u3000', '\u2028', '\u2029',
            '$', '\u20ac', '^', '`', '\u00a9', '\u2605',
            '\u200b', '\u200c', '\u200d', '\ufeff', '\t', '\n', '\r',
            '\U00010100', '\U00010101', '\U0001f642',
        ):
            if ch not in seen:
                seen.add(ch)
                public_chars.append(ch)
        for required in round7_chars:
            self.assertIn(required, public_chars)

        for ch in public_chars:
            source = f'Jo{ch}Vi “{self.TEXT}” said Vi. Vale left.'
            self.assertEqual(
                {0: 'VI'}, get_attribution_tag_evidence(self.FROZEN, source),
                f'U+{ord(ch):04X}',
            )
        # U+201C needs a matching closer so the following speech quote stays paired.
        self.assertEqual(
            {0: 'VI'},
            get_attribution_tag_evidence(
                self.FROZEN, f'Jo\u201cVi\u201d “{self.TEXT}” said Vi. Vale left.',
            ),
        )

    def test_undotted_index_keeps_names_before_unicode_period_lookalikes(self):
        import pass_quality as pq

        # Only an ASCII period after horizontal spaces/tabs marks a dotted title.
        self.assertEqual({'vale'}, pq._get_tag_source_index('Vi. Vale arrived.')[-1])
        self.assertEqual(
            {},
            get_attribution_tag_evidence(
                self.FROZEN, f'Vi. Vale arrived. “{self.TEXT}” said Vi. Vale left.',
            ),
        )

        lookalikes = (
            '\u2024', '\u2025', '\u2026', '\uff0e', '\u3002', '\ufe52', '\u06d4',
            '\u0964', '\u0589', '\u1362', '\u16eb', '\u1803', '\u00b7', '\u2027',
            '\u30fb', '\u22c5', '\uff61', '\ufe12', '\ufe50', '\ufe54', '\ufe55',
            '\ufe56', '\ufe57',
        )
        for ch in lookalikes:
            prefix = f'Vi{ch} Vale arrived.'
            with self.subTest(codepoint=f'U+{ord(ch):04X}'):
                self.assertEqual({'vale', 'vi'}, pq._get_tag_source_index(prefix)[-1])
                source = f'{prefix} “{self.TEXT}” said Vi. Vale left.'
                self.assertEqual({0: 'VI'}, get_attribution_tag_evidence(self.FROZEN, source))

    def test_source_index_maps_folded_text_back_to_raw_positions(self):
        from array import array
        import pass_quality as pq

        for source, folded, positions in (
            ('', '', []),
            ('\u00ad\u2060', '', []),
            ('Jo\u200bVi', 'Jo\u200bVi', [0, 1, 2, 3, 4]),
            ('Jo\ufeffVi', 'Jo\ufeffVi', [0, 1, 2, 3, 4]),
            ('J\u00ado\u200bV\u2060i', 'Jo\u200bVi', [0, 2, 3, 4, 6]),
            ('\u2060J\u00ad\u2060o\u00ad', 'Jo', [1, 4]),
            ('🙂Jo', '🙂Jo', [0, 1, 2]),
            ('Jo\U000e0100', 'Jo\U000e0100', [0, 1, 2]),
            ('🙂J\u00ado', '🙂Jo', [0, 1, 3]),
        ):
            with self.subTest(source=source):
                _, _, text, offsets, _ = pq._get_tag_source_index(source)
                self.assertEqual(folded, text)
                self.assertEqual(positions, list(offsets))
                # Keep identity offsets lazy and folded offsets compact and indexable.
                if source == folded:
                    self.assertIsInstance(offsets, range)
                else:
                    self.assertIsInstance(offsets, array)
                    self.assertGreaterEqual(offsets.itemsize, 8)
                    if offsets:
                        self.assertIsInstance(offsets[0], int)

    def test_quote_index_trims_only_horizontal_padding_inside_raw_spans(self):
        import pass_quality as pq

        # Only the first quote has removable padding; non-horizontal spaces and
        # format/invisible characters stay untouched on both boundaries.
        for pad in ('\n\r\v\f\x1c\x1d\x1e\x1f\x85\u1680\u2000\u2001\u2002\u2003\u2004'
                    '\u2005\u2006\u2007\u2008\u2009\u200a\u200b\u200c\u200d\u200e\u200f'
                    '\u00ad\u034f\u061c\u180e\u2028\u205f\u2060\u3000\ufeff'):
            with self.subTest(pad=pad):
                source = f'“\t\xa0Go, \u202f” “{pad}Stop.{pad}”'
                spans, index, *_ = pq._get_tag_source_index(source)
                self.assertEqual([(1, 8), (11, 18)], spans)
                self.assertEqual({6: (3, 0), 18: (11, 1)}, index)
                padded_source = f'“ {pad}Stop.{pad} ”'
                spans, index, *_ = pq._get_tag_source_index(padded_source)
                self.assertEqual([(1, 10)], spans)
                self.assertEqual({9: (2, 0)}, index)
        # Asymmetric and multi-character horizontal padding trims each side independently.
        for source, expected_spans, expected_index in (
            ('“ \t\xa0\u202fStop.”', [(1, 10)], {10: (5, 0)}),
            ('“Stop.\u202f\xa0\t ”', [(1, 10)], {6: (1, 0)}),
            ('“\t Go, \xa0\u202f”', [(1, 9)], {6: (3, 0)}),
            # Whitespace-only spans stay indexed with content_start > content_end;
            # empty double quotes and whitespace-only single quotes produce no span.
            ('\u201c \t \u201d', [(1, 4)], {1: (4, 0)}),
            ('“ ”', [(1, 2)], {1: (2, 0)}),
            ('“\t\xa0\u202f ”', [(1, 5)], {1: (5, 0)}),
            ('“”', [], {}),
            ('‘ \t ’', [], {}),
            ("' \t '", [], {}),
            ('“ \t ” “Go.”', [(1, 4), (7, 10)], {1: (4, 0), 10: (7, 1)}),
            ('“Go.” “ \t ”', [(1, 4), (7, 10)], {4: (1, 0), 7: (10, 1)}),
            ('“ \t ” ‘Go.’', [(1, 4), (7, 10)], {1: (4, 0), 10: (7, 1)}),
            ('‘Go.’ “ \t ”', [(1, 4), (7, 10)], {4: (1, 0), 7: (10, 1)}),
            ("“ \t ” 'Go.'", [(1, 4), (7, 10)], {1: (4, 0), 10: (7, 1)}),
            ("'Go.' “ \t ”", [(1, 4), (7, 10)], {4: (1, 0), 7: (10, 1)}),
            ('“ \t ” “ \t ”', [(1, 4), (7, 10)], {1: (4, 0), 7: (10, 1)}),
            ('“\u00ad”', [(1, 2)], {2: (1, 0)}),
            ('“\u2060”', [(1, 2)], {2: (1, 0)}),
            ('“\u00ad\u2060”', [(1, 3)], {3: (1, 0)}),
            ('“I”', [(1, 2)], {2: (1, 0)}),
            ('“A”', [(1, 2)], {2: (1, 0)}),
        ):
            with self.subTest(source=source):
                spans, index, *_ = pq._get_tag_source_index(source)
                self.assertEqual(expected_spans, spans)
                self.assertEqual(expected_index, index)
        # Format/invisible characters are not quote padding in the public helper,
        # while horizontal spaces on either side are trimmed.
        for pad in ('\ufeff', '\u200b', '\u2060', '\u00ad'):
            for source in (
                f'“{self.TEXT}{pad}” Mara said.',
                f'“{pad}{self.TEXT}” Mara said.',
                f'“{self.TEXT}{pad} ” Mara said.',
                f'“ {pad}{self.TEXT}” Mara said.',
            ):
                with self.subTest(pad=pad, source=source):
                    self.assertEqual({}, get_attribution_tag_evidence(
                        self.FROZEN, source, {'MARA'}))
        for pad in ('\ufeff', '\u200b', '\u200c', '\u200d', '\u2060', '\u00ad'):
            for source in (
                f'‘{pad}{self.TEXT}’ Mara said.',
                f"'{pad}{self.TEXT}' Mara said.",
            ):
                with self.subTest(pad=pad, source=source):
                    self.assertEqual({}, get_attribution_tag_evidence(
                        self.FROZEN, source, {'MARA'}))
        for ws in (' ', '\t', '\xa0', '\u202f'):
            for source in (
                f'“{self.TEXT}{ws}” Mara said.',
                f'“{ws}{self.TEXT}” Mara said.',
                f'‘{self.TEXT}{ws}’ Mara said.',
                f"'{self.TEXT}{ws}' Mara said.",
            ):
                with self.subTest(ws=ws, source=source):
                    self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
                        self.FROZEN, source, {'MARA'}))
        # One-character spoken spans remain indexed and matchable publicly.
        for text in ('I', 'A'):
            with self.subTest(text=text):
                self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
                    [{'type': 'SPOKEN', 'text': text}],
                    f'“{text}” Mara said.', {'MARA'}))
        # A paragraph break inside a continuing quote needs a second opener.
        spans, index, *_ = pq._get_tag_source_index('“\u2029“Stop.”')
        self.assertEqual([(1, 8)], spans)
        self.assertEqual({8: (1, 0)}, index)
        spans, index, *_ = pq._get_tag_source_index('“Stop.\u2029”')
        self.assertEqual([(1, 7)], spans)
        self.assertEqual({7: (1, 0)}, index)

    def test_quote_index_keeps_outer_siblings_and_discards_both_crossing_spans(self):
        import pass_quality as pq

        for source, expected in (
            ('“First. ‘Second.” Third.’', []),
            ('‘First. “Second.’ Third.”', []),
            ('"First. ‘Second." Third.’', []),
            ("'First. “Second.' Third.”", []),
            ('“Wait.” ‘First. “Second.’ Third.” ‘Fourth.’', ['Wait.', 'Fourth.']),
            ('“First. ‘Second.’ End.”', ['First. ‘Second.’ End.']),
            ('‘First. “Second.” End.’', ['First. “Second.” End.']),
            ('“First. ‘Second.” Third.’ “Fourth. ‘Fifth.” Sixth.’', []),
            ('“Go.” ‘Wait.’ “Stay.” ‘Stop.’', ['Go.', 'Wait.', 'Stay.', 'Stop.']),
            ('“Go.”‘Wait.’', ['Go.', 'Wait.']),
            ('‘Wait.’“Go.”', ['Wait.', 'Go.']),
            ('«First. ‘Second.» Third.’', []),
        ):
            with self.subTest(source=source):
                try:
                    spans, index, *_ = pq._get_tag_source_index(source)
                except TypeError as error:
                    self.fail(f'Crossing quotes must leave a usable index even if no spans remain: {error}')
                self.assertEqual(expected, [source[a:b] for a, b in spans])
                self.assertEqual({b: (a, pos) for pos, (a, b) in enumerate(spans)}, index)
        # Guillemet crossings abstain publicly instead of falling back to paired spans.
        self.assertEqual({}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'First. ‘Second.'}],
            '«First. ‘Second.» Third.’ Mara said.', {'MARA'}))

    def test_tag_source_index_handles_single_quotes_and_crossings(self):
        for source in (
            f'‘{self.TEXT}’ Mara said.',
            f"'{self.TEXT}' Mara said.",
            f"Jo's hat fell. ‘{self.TEXT}’ Mara said.",
            f"Jo's hat fell. '{self.TEXT}' Mara said.",
            f"Jo’s hat fell. ‘{self.TEXT}’ Mara said.",
            f"Jo’s hat fell. '{self.TEXT}' Mara said.",
            f"‘Wait.’ '{self.TEXT}' Mara said.",
            f"'Wait.' ‘{self.TEXT}’ Mara said.",
            f"‘Wait.’ ‘{self.TEXT}’ Mara said.",
            f"'Wait.' '{self.TEXT}' Mara said.",
            f'“Wait.” ‘{self.TEXT}’ Mara said.',
            f"“Wait.” '{self.TEXT}' Mara said.",
            f'"Wait." ‘{self.TEXT}’ Mara said.',
            f'"Wait." \'{self.TEXT}\' Mara said.',
            f'«Wait.» ‘{self.TEXT}’ Mara said.',
            f"“Wait.” Jo's hat fell. ‘{self.TEXT}’ Mara said.",
            f'“First. ‘Second.” Third.’ “{self.TEXT}” Mara said.',
            f'“First. ‘Second.” Third.’ ‘{self.TEXT}’ Mara said.',
        ):
            with self.subTest(source=source):
                self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
                    self.FROZEN, source, {'MARA'}))
        # Straight apostrophe inside curly single-quoted speech keeps both marks present.
        self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': "Bring Jo's silver lantern."}],
            "‘Bring Jo's silver lantern.’ Mara said.", {'MARA'}))
        # A plural possessive inside a single-quoted line needs paired_openers
        # to locate the following double-quoted speech span.
        possessive_source = '‘Bring the boys’ silver lantern,’ Mara said. “Now.”'
        possessive_frozen = [{'type': 'SPOKEN', 'text': 'Bring the boys’ silver lantern,'}]
        self.assertEqual({0: 'MARA'}, get_attribution_tag_evidence(
            possessive_frozen, possessive_source, self.NAMES))

        # At the 160-character limit the next opener still counts.
        # Using its content start or closer puts it outside the reporting window.
        for distance, expected in ((160, {0: 'MARA'}), (161, {})):
            with self.subTest(distance=distance):
                gap = ' Mara said.'.ljust(distance - 1)
                source = f'“Wait.” ‘Bring the boys’ silver lantern,’{gap}“Now.” “Done.”'
                self.assertEqual(expected, get_attribution_tag_evidence(
                    possessive_frozen, source, self.NAMES))

    def test_only_an_exact_roster_label_can_override_a_period_only_spelling(self):
        source = f'K. arrived. K. waited. “{self.TEXT}” said K. “Go.”'
        entries = self.FROZEN + [{'type': 'SPOKEN', 'text': 'Go.'}]
        for names, aliases in (((), {}), ({'K VALE'}, {}), ({'VALE'}, {'K': 'VALE'})):
            with self.subTest(names=names):
                self.assertEqual(({}, {}), get_attribution_tag_proofs(entries, source, names, aliases))
        self.assertEqual({0: 'K', 1: 'K'}, get_attribution_tag_evidence(entries, source, {'K'}))
        source = f'The letter J was missing. “{self.TEXT}” said J. P. Huddle.'
        self.assertEqual({}, get_attribution_tag_evidence(self.FROZEN, source))
        source = f'“First,” says Lieut. Ben with a nod. “Wait,” returns Vale, “{self.TEXT}”'
        self.assertEqual(({}, {}), get_attribution_tag_proofs(
            self.FROZEN, source, {'VALE', 'BEN'}, {'LIEUT': 'VALE'}))
        # A separate whole word without a period is ordinary name evidence.
        source = f'Kitten waited. “{self.TEXT}” said Kit. Vale left.'
        self.assertEqual({}, get_attribution_tag_evidence(self.FROZEN, source))
        self.assertEqual({0: 'KIT'}, get_attribution_tag_evidence(self.FROZEN, 'Kit came. ' + source))

    def test_a_roster_name_can_end_a_sentence_even_if_it_looks_like_a_rank(self):
        for name in ('Gen', 'Maj', 'Hon', 'Col', 'Lt', 'Fr', 'St'):
            for following in ('Vale left.', '“Go.”'):
                with self.subTest(name=name, following=following):
                    source = f'“{self.TEXT}” said {name}. {following}'
                    proof, _ = get_attribution_tag_proofs(self.FROZEN, source, {name.upper(), 'VALE'})
                    self.assertIn(0, proof)
                    self.assertEqual(name.upper(), proof[0]['speaker'])
                    self.assertEqual(name, source[slice(*proof[0]['name_bounds'])])
                    self.assertEqual(f' said {name}', source[slice(*proof[0]['reporting_tag_bounds'])])

    def test_a_titled_name_cannot_prove_the_short_roster_name(self):
        for rank in ("Gen", "Col", "St"):
            names = {rank.upper(), "VALE"}
            for tail in ("Vale, smiling.", "Vale.", "Vale with a nod.", "Vale with a little smile."):
                source = f'Vale came. “{self.TEXT}” said {rank}. {tail}'
                with self.subTest(source=source):
                    self.assertEqual({}, get_attribution_tag_evidence(self.FROZEN, source, names))
                    self.assertTrue(self.report(source, "VALE", names)["passed"])
            source = f'Vale came. “{self.TEXT}” said {rank}. Vale left.'
            self.assertEqual({0: rank.upper()}, get_attribution_tag_evidence(self.FROZEN, source, names))

    def test_a_short_tail_keeps_only_same_speaker_continuations(self):
        names = {'VALE', 'BEN'}
        frozen = [{'type': 'SPOKEN', 'text': 'go on,'}]
        for tag, expected in (('Vale with a nod', {0: 'VALE'}), ('Ben with a nod', {}),
                              ('Vale and Ben', {}), ('Vale de Vere', {}),
                              ('Vale with a smile', {0: 'VALE'})):
            with self.subTest(tag=tag):
                source = f'“Wait,” returns Vale, “go on,” says {tag}, “and stop.”'
                self.assertEqual(({}, expected), get_attribution_tag_proofs(frozen, source, names))
        source = '“Wait,” returns Vale, “go on,” says Mary Vale, “and stop.”'
        proof, continuation = get_attribution_tag_proofs(frozen, source, names | {'MARY VALE'})
        self.assertEqual('MARY VALE', proof[0]['speaker'])
        self.assertEqual('Mary Vale', source[slice(*proof[0]['name_bounds'])])
        self.assertEqual({}, continuation)

    def test_own_tag_boundaries_after_an_inverted_verb(self):
        # A hard wrap leaves the folded name unattested as a literal string.
        for earlier, subject, outside, names, aliases, expected in (
                ('Vale', 'Vale or Ben', False, {'VALE', 'BEN'}, {}, {}),
                ('Vale', 'Ben', True, {'VALE', 'BEN'}, {}, {}),
                ('Vale', 'Vale', True, {'VALE', 'BEN'}, {}, {0: 'VALE'}),
                ('Kit Vale', 'Kit Vale and Ben', False, {'KIT VALE', 'BEN'}, {}, {}),
                ('Vale', 'Kit\nVale', False, (), {}, {}),
                ('Vale', 'Kit Vale', False, (), {}, {0: 'VALE'}),
                ('Tom', 'Ben', False, (), {'TOM': 'VALE', 'BEN': 'KIT VALE'}, {})):
            with self.subTest(earlier=earlier, subject=subject, outside=outside):
                text = 'go on' if outside else 'go on,'
                quote = '“go on”,' if outside else '“go on,”'
                source = (f'“Wait,” returns {earlier}, {quote} says {subject} '
                          'with the air of a tired man, “and stop.”')
                self.assertEqual(({}, expected), get_attribution_tag_proofs(
                    [{'type': 'SPOKEN', 'text': text}], source, names, aliases))

    def test_matching_is_shared_across_the_batch(self):
        with patch('dialogue_spans.get_source_match_positions', wraps=__import__('dialogue_spans').get_source_match_positions) as locate:
            evidence = get_attribution_tag_evidence(self.FROZEN * 2,
                f'“{self.TEXT}” Mara said.', self.NAMES)
        self.assertEqual({0: 'MARA', 1: 'MARA'}, evidence)
        self.assertEqual(1, locate.call_count)

    def run_batch(self, answers, mode='fail', retries=2, requests=None):
        params = LLMGenParams(system_prompt='s', user_prompt_template='{roster}{batch}',
                              max_tokens=500, temperature=0.0)
        client = _client_returning(answers)
        create = client.chat.completions.create
        def record(**kwargs):
            if requests is not None:
                requests.append(kwargs)
            return create(**kwargs)
        client.chat.completions.create = record
        return tp.attribute_batch(client, 'fixture', self.FROZEN,
            params, roster=list(self.NAMES), source_text=f'“{self.TEXT}” Mara said.',
            max_retries=retries, on_exhaustion=mode,
            cast={'known_names': self.NAMES})

    def test_real_retry_corrects_the_label_without_changing_text(self):
        wrong, right = [{'n': 0, 'speaker': 'ELENA'}], [{'n': 0, 'speaker': 'MARA'}]
        with patch('generate_script.time.sleep'), patch_family(THREE_PASS_FAMILY, 'get_attribution_tag_evidence', wraps=get_attribution_tag_evidence) as evidence:
            requests = []
            result = self.run_batch([wrong, right], requests=requests)
        self.assertEqual([{'text': self.TEXT, 'speaker': 'MARA'}], result)
        self.assertEqual(1, evidence.call_count)
        self.assertEqual(2, len(requests))
        self.assertIn('MARA', str(requests[1]['messages']))
        self.assertIn('source speech tag', str(requests[1]['messages']))

    def test_keep_exhaustion_is_flagged_and_cannot_seed_roster(self):
        wrong = [{'n': 0, 'speaker': 'ELENA'}]
        result = self.run_batch([wrong] * 10, 'keep', 1)
        self.assertEqual(self.TEXT, result[0]['text'])
        self.assertEqual('ELENA', result[0]['speaker'])
        self.assertEqual(['speaker_contradicts_source_tag'], result[0]['attribution_unchecked'])
        self.assertEqual([], tp.build_roster(result, 'Elena spoke. ' * 400))

    def test_fail_and_fallback_keep_existing_policies(self):
        wrong = [{'n': 0, 'speaker': 'ELENA'}]
        with self.assertRaises(tp.PassExhausted):
            self.run_batch([wrong] * 10, 'fail', 1)
        result = self.run_batch([wrong] * 10, 'fallback', 1)
        self.assertEqual(self.TEXT, result[0]['text'])
        self.assertNotEqual('ELENA', result[0]['speaker'])

    def test_continuation_after_bare_tag_catches_wrong_speaker(self):
        source = '“Go,” Nita said. “Now.” She looked at Nita. Kit left with Nita.'
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'Now.'},
        ]
        names = {'NITA', 'KIT'}
        first_wrong = validate_attribution(
            frozen,
            [{'n': 0, 'speaker': 'KIT'}, {'n': 1, 'speaker': 'NARRATOR'}, {'n': 2, 'speaker': 'NITA'}],
            source_text=source, known_names=names)
        self.assertFalse(first_wrong['passed'])
        self.assertEqual('speaker_contradicts_source_tag', first_wrong['findings'][0]['code'])
        self.assertEqual(1, first_wrong['findings'][0]['entry_number'])
        self.assertEqual('NITA', first_wrong['findings'][0]['expected'])

        second_wrong = validate_attribution(
            frozen,
            [{'n': 0, 'speaker': 'NITA'}, {'n': 1, 'speaker': 'NARRATOR'}, {'n': 2, 'speaker': 'KIT'}],
            source_text=source, known_names=names)
        self.assertFalse(second_wrong['passed'])
        self.assertEqual('speaker_contradicts_source_tag', second_wrong['findings'][0]['code'])
        self.assertEqual(3, second_wrong['findings'][0]['entry_number'])
        self.assertEqual('NITA', second_wrong['findings'][0]['expected'])

        both_right = validate_attribution(
            frozen,
            [{'n': 0, 'speaker': 'NITA'}, {'n': 1, 'speaker': 'NARRATOR'}, {'n': 2, 'speaker': 'NITA'}],
            source_text=source, known_names=names)
        self.assertTrue(both_right['passed'])
        self.assertEqual({0: 'NITA', 2: 'NITA'},
                         get_attribution_tag_evidence(frozen, source, names))

        longer_source = '“Go,” Anna said. “Now we leave.”'
        longer_frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Anna said.'},
            {'type': 'SPOKEN', 'text': 'Now we leave.'},
        ]
        self.assertEqual({0: 'ANNA', 2: 'ANNA'},
                         get_attribution_tag_evidence(longer_frozen, longer_source, {'ANNA'}))
        self.assertEqual({0: 'ANNA'},
                         get_attribution_tag_evidence([longer_frozen[2]], longer_source, {'ANNA'}))

        for tag_text, expected, tag_names in (
            ('said Nita,', 'NITA', {'NITA', 'KIT'}),
            ('Nita quietly said.', 'NITA', {'NITA', 'KIT'}),
            ('Nita said quietly.', 'NITA', {'NITA', 'KIT'}),
            ('said Nita quietly,', 'NITA', {'NITA', 'KIT'}),
            ('Anna Billy said.', 'ANNA BILLY', {'ANNA BILLY', 'ANNA SMITH', 'KIT'}),
            ('Son\u00adya said.', 'SONYA', {'SONYA', 'KIT'}),
        ):
            with self.subTest(tag_text=tag_text):
                cont_source = f'“Go,” {tag_text} “Now.”'
                self.assertEqual({0: expected}, get_attribution_tag_evidence(
                    [{'type': 'SPOKEN', 'text': 'Now.'}], cont_source, tag_names))
        # Guillemet and low-high quote pairs inherit exactly like curly quotes
        # (the continuation pairing is _TAG_QUOTE_PAIRS, not a literal dict).
        guillemet_frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'Now.'},
        ]
        for source in ('«Go,» Nita said. «Now.»',
                       '„Go,“ Nita said. „Now.“'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA', 2: 'NITA'},
                                 get_attribution_tag_evidence(
                                     guillemet_frozen, source, {'NITA', 'KIT'}))

    def test_continuation_after_a_padded_quote_rejects_a_conflicting_speaker(self):
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'SPOKEN', 'text': 'Stop.'},
        ]
        names = {'MARY', 'PORTER'}
        for before, after in (
            (' ', ''), ('', ' '), ('\t', ''), ('', '\t'),
            ('\xa0', ''), ('', '\xa0'), ('\u202f', ''), ('', '\u202f'),
        ):
            source = f'Porter waited. “{before}Go,{after}” Mary said. “Stop.” End.'
            with self.subTest(before=before, after=after):
                report = validate_attribution(
                    frozen, [{'n': 0, 'speaker': 'MARY'}, {'n': 1, 'speaker': 'PORTER'}],
                    source_text=source, known_names=names, established_names=names)
                self.assertFalse(report['passed'])
                self.assertEqual(
                    [('speaker_contradicts_source_tag', 2, 'MARY')],
                    [(finding['code'], finding['entry_number'], finding['expected'])
                     for finding in report['findings']])
                correct = validate_attribution(
                    frozen, [{'n': 0, 'speaker': 'MARY'}, {'n': 1, 'speaker': 'MARY'}],
                    source_text=source, known_names=names, established_names=names)
                self.assertTrue(correct['passed'])
                self.assertEqual({0: 'MARY', 1: 'MARY'},
                                 get_attribution_tag_evidence(frozen, source, names))

    def test_continuation_own_tag_rule_and_broader_clause_verbs(self):
        names = {'NITA', 'KIT'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
        ]
        # A tag shape the direct check recognises is B's own tag: the speaker
        # comes from that tag (not from the continuation), so #2388's wider
        # verb list and its adverbs/objects apply here unchanged.
        for source in (
                '“Go,” Nita said. “No,” Kit muttered.',
                '“Go,” Nita said. “No,” Kit continued.',
                '“Go,” Nita said. “No,” Kit added, without looking up.',
                '“Go,” Nita said. “No,” Kit said, shaking his head.',
                '“Go,” Nita said. “No,” Kit replied quietly.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA', 2: 'KIT'},
                                 get_attribution_tag_evidence(frozen, source, names))
        # Clause-shaped own tags that the direct rule does not carry ("began",
        # "went on", "cut in") still mean B has its own tag, so B must not
        # inherit Nita - and the clause must not invent direct evidence.
        for source in (
                '“Go,” Nita said. “No,” Kit began.',
                '“Go,” Nita said. “No,” Kit began to speak.',
                '“Go,” Nita said. “No,” Kit Vance began.',
                '“Go,” Nita said. “No,” Kit went on.',
                '“Go,” Nita said. “No,” Kit cut in.',
                '“Go,” Nita said. “No,” he began.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    frozen, source, names | {'KIT VANCE'}))
        # An articled/possessive subject is a named subject too: "the man" and
        # "his mother" must be recognised exactly like "Kit", or a correct
        # answer inherits Nita's speaker.
        for source in (
                '“Go,” Nita said. “No,” his mother began.',
                '“Go,” Nita said. “No,” the man began.',
                '“Go,” Nita said. “No,” the old man went on.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    frozen, source, names))
        # Control: a lowercase non-determiner subject is not treated as a name,
        # so the guard is not simply "any subject" (the mutant that returns
        # True for every subject dies here).
        self.assertEqual({0: 'NITA', 2: 'NITA'}, get_attribution_tag_evidence(
            frozen, '“Go,” Nita said. “No,” somebody began.', names))
        # The continuation matcher itself reads the tag shape main recognises,
        # not only the nine old reporting verbs (#2388, Rule 15).
        now = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'Now.'},
        ]
        for source in (
                '“Go,” Nita muttered. “Now.”',
                '“Go,” Nita continued. “Now.”',
                '“Go,” Nita added quietly. “Now.”'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA', 2: 'NITA'},
                                 get_attribution_tag_evidence(now, source, names))

    def test_continuation_own_tag_with_a_dotted_honorific(self):
        # Prose abbreviates titles with a period ("Mrs.", "Dr.", "St.",
        # "Col.", "M.", "Messrs."). _TAG_WORD cannot cross that period, so a
        # dotted own tag was invisible: B inherited A's speaker and a correct
        # answer was rejected (gate 1 BLOCKER). The guard flattens the period
        # as a shape, so a title outside #2388's vocabulary works too.
        names = {'NITA', 'KIT', 'MRS BENNET', 'MR BENNET', 'MS BENNET', 'DR KIT'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
        ]
        in_vocabulary = {'Mr.', 'Mrs.', 'Ms.', 'Dr.'}
        titled_name = {'Mr.': 'MR BENNET', 'Mrs.': 'MRS BENNET',
                       'Ms.': 'MS BENNET', 'Dr.': 'DR KIT'}
        for title, subject in (
                ('Mr.', 'Bennet'), ('Mrs.', 'Bennet'), ('Ms.', 'Bennet'),
                ('Dr.', 'Kit'), ('St.', 'John'), ('Prof.', 'Vale'),
                ('Rev.', 'Vale'), ('Capt.', 'Vale'), ('Col.', 'Brandon'),
                ('Gen.', 'Vale'), ('Lt.', 'Vale'), ('Sgt.', 'Vale'),
                ('M.', 'Vale'), ('Mlle.', 'Vale'), ('Mme.', 'Vale'),
                ('Fr.', 'Vale'), ('Hon.', 'Vale'), ('Sr.', 'Vale'),
                ('Messrs.', 'Vale')):
            # Unknown titles block inheritance in either order. The
            # abbreviation alone can never name the speaker (#2918).
            source = f'“Go,” Nita said. “No,” {title} {subject} said.'
            expected = ({0: 'NITA', 2: titled_name[title]}
                        if title in in_vocabulary else {0: 'NITA'})
            with self.subTest(title=title, source=source):
                self.assertEqual(expected, get_attribution_tag_evidence(
                    frozen, source, names))
            source = f'“Go,” Nita said. “No,” said {title} {subject}.'
            with self.subTest(title=title, source=source):
                self.assertEqual(expected, get_attribution_tag_evidence(
                    frozen, source, names))
        # Undotted spellings still resolve as B's own direct tag.
        for title, subject, expected in (
                ('Mrs', 'Bennet', 'MRS BENNET'), ('Dr', 'Kit', 'DR KIT')):
            with self.subTest(title=title):
                self.assertEqual({0: 'NITA', 2: expected},
                                 get_attribution_tag_evidence(
                                     frozen,
                                     f'“Go,” Nita said. “No,” {title} {subject} said.',
                                     names))
        # The own-tag clause also sees the dotted title.
        for source in ('“Go,” Nita said. “No,” Mrs. Bennet began.',
                       '“Go,” Nita said. “No,” Dr. Kit went on.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    frozen, source, names))
        # #2391 r6 BLOCKER 2: the coordinated form has a lowercase "and" after
        # the first dotted title. Stripping the period only before a capitalised
        # word was how r4 lost the gate-2 fix, so every title is pinned in both
        # orders here. A coordinated tag never identifies a single speaker.
        # #2391 r7 LOW 2: "&" is the same coordinated form; the guard
        # normalises it to "and" before matching, so every title and both orders
        # must behave exactly as for "and".
        titles = [title for title, _subject in (
                ('Mr.', 'Bennet'), ('Mrs.', 'Bennet'), ('Ms.', 'Bennet'),
                ('Dr.', 'Kit'), ('St.', 'John'), ('Prof.', 'Vale'),
                ('Rev.', 'Vale'), ('Capt.', 'Vale'), ('Col.', 'Brandon'),
                ('Gen.', 'Vale'), ('Lt.', 'Vale'), ('Sgt.', 'Vale'),
                ('M.', 'Vale'), ('Mlle.', 'Vale'), ('Mme.', 'Vale'),
                ('Fr.', 'Vale'), ('Hon.', 'Vale'), ('Sr.', 'Vale'),
                ('Messrs.', 'Vale'))]
        for conjunction in ('and', '&'):
            for title in titles:
                source = (f'“Go,” Nita said. “No,” {title} {conjunction} '
                          'Mrs. Brandon said.')
                with self.subTest(title=title, conjunction=conjunction,
                                  source=source):
                    self.assertEqual({0: 'NITA'},
                                     get_attribution_tag_evidence(
                                         frozen, source, names))
                source = (f'“Go,” Nita said. “No,” said {title} '
                          f'{conjunction} Mrs. Brandon.')
                expected = {0: 'NITA'}
                with self.subTest(title=title, conjunction=conjunction,
                                  source=source):
                    self.assertEqual(expected, get_attribution_tag_evidence(
                        frozen, source, names))

    def test_continuation_abstains_on_an_action_beat_naming_another_character(self):
        # A clause after the quotation that names a different character is an
        # action beat, not evidence that the quotation continues the tag
        # (gate 1 LOW 1). "No." Kit crossed his arms. must not reject KIT.
        names = {'NITA', 'KIT', 'MRS BENNET'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No.'},
        ]
        for source in (
                '“Go,” Nita said. “No.” Kit crossed his arms.',
                '“Go,” Nita said. “No.” Kit shook his head.',
                '“Go,” Nita said. “No.” Kit, however, crossed his arms.',
                '“Go,” Nita said. “No.” Mrs. Bennet smiled.',
                # #2391 r7 LOW 2: the "&" coordinated beat is read like "and",
                # so the named character still abstains.
                '“Go,” Nita said. “No.” Mr. & Mrs. Bennet smiled.',
                '“Go,” Nita said. “No.” Bram crossed his arms.',
                # A sentence-opening conjunction/adverb before the subject does
                # not hide the beat (LOW 1).
                '“Go,” Nita said. “No.” Then Kit laughed.',
                '“Go,” Nita said. “No.” But Kit laughed.',
                '“Go,” Nita said. “No.” However Kit laughed.',
                # LOW 1: an -ly adverb with a comma, two openers, and a
                # repeat word after the opener all hide nothing.
                '“Go,” Nita said. “No.” Quietly, Kit laughed.',
                '“Go,” Nita said. “No.” Slowly, Kit shook his head.',
                '“Go,” Nita said. “No.” Then again Kit laughed.',
                '“Go,” Nita said. “No.” And then Kit laughed.',
                '“Go,” Nita said. “No.” But once Kit laughed.',
                # #2391 r6 LOW 2: an opener with a comma, and an opener followed
                # by one adverb, hide nothing either.
                '“Go,” Nita said. “No.” Then, Kit laughed.',
                '“Go,” Nita said. “No.” Still, Kit laughed.',
                '“Go,” Nita said. “No.” Then suddenly Kit laughed.',
                '“Go,” Nita said. “No.” Yet quietly, Kit laughed.',
                # #2391 r7 LOW 1: a coordinated adverb phrase before the
                # subject is the adverb slot, not the beat's subject.
                '“Go,” Nita said. “No.” Slowly and carefully, Kit shook his '
                'head.',
                '“Go,” Nita said. “No.” Quietly and slowly, Kit laughed.',
                '“Go,” Nita said. “No.” Slowly, carefully, Kit shook his head.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    frozen, source, names))
        # Controls that keep the inherited speaker: a pronoun subject after the
        # opener, A's own name (a beat about A adds nothing), and an opener
        # whose subject is a pronoun.
        for source in (
                '“Go,” Nita said. “No.” She shook her head.',
                '“Go,” Nita said. “No.” Nita smiled.',
                '“Go,” Nita said. “No.” Then she left.',
                '“Go,” Nita said. “No.” But she left.',
                '“Go,” Nita said. “No.” Then again she left.',
                '“Go,” Nita said. “No.” Quietly, she left.',
                '“Go,” Nita said. “No.” Slowly and carefully, she shook her '
                'head.',
                '“Go,” Nita said. “No.” Then, she left.',
                '“Go,” Nita said. “No.” Still, she left.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA', 2: 'NITA'},
                                 get_attribution_tag_evidence(
                                     frozen, source, names))
        # A dotted honorific beat names the same spelling the own-tag guard
        # reads; A's own titled name keeps the inherited speaker.
        import pass_quality as pq
        self.assertEqual('Mrs Bennet',
                         pq._get_continuation_action_beat_subject(
                             ' Mrs. Bennet smiled.'))
        self.assertIsNone(pq._get_continuation_action_beat_subject(
            ' She shook her head.'))
        self.assertEqual({0: 'MRS BENNET', 2: 'MRS BENNET'},
                         get_attribution_tag_evidence(
                             frozen, '“Go,” Bennet said. “No.” Mrs. Bennet smiled.',
                             {'MRS BENNET'}))

    def test_continuation_own_tag_inverted_phrasal_and_interjected(self):
        # Own-tag shapes outside the decided list (gate 1 LOW 2): verb-first
        # clauses, phrasal reporting verbs, a comma-delimited interjection
        # between subject and verb, and a capitalised subject with any verb.
        names = {'NITA', 'KIT'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
        ]
        for source in (
                '“Go,” Nita said. “No,” began Kit.',
                '“Go,” Nita said. “No,” went on Kit.',
                '“Go,” Nita said. “No,” put in Kit.',
                '“Go,” Nita said. “No,” cut in Kit.',
                '“Go,” Nita said. “No,” Kit put in.',
                '“Go,” Nita said. “No,” Kit, however, said.',
                '“Go,” Nita said. “No,” Kit, however, began.',
                # LOW 2: a lowercase modifier before a dotted title, a verb-first
                # tag with a verb outside both lists, a longer interjection, a
                # parenthetical, and a possessive reply noun.
                '“Go,” Nita said. “No,” old Mr. Bennet said.',
                '“Go,” Nita said. “No,” interposed Kit.',
                '“Go,” Nita said. “No,” Kit (smiling) said.',
                '“Go,” Nita said. “No,” Kit, who had been silent, said.',
                '“Go,” Nita said. “No,” came Kit’s reply.',
                '“Go,” Nita said. “No,” was Kit’s answer.',
                # NIT 1: a subject longer than the shared four-word cap is
                # still B's own tag, so B abstains rather than inherits.
                '“Go,” Nita said. “No,” the stranger in the cloak said.',
                '“Go,” Nita said. “No,” said the man in the cloak.',
                '“Go,” Nita said. “No,” the old man by the door said.',
                # #2391 r6 LOW 3: a dash-bracketed interruption, an interjection
                # longer than six words, and a subject longer than eight words
                # are all still B's own tag.
                '“Go,” Nita said. “No,” Kit — smiling — said.',
                '“Go,” Nita said. “No,” Kit – smiling – said.',
                '“Go,” Nita said. “No,” Kit - smiling - said.',
                '“Go,” Nita said. “No,” Kit, who had been silent for a long '
                'while now, said.',
                '“Go,” Nita said. “No,” said the tall man in the grey coat by '
                'the door.',
                # A pronoun or A's own name isolates the interjection rule from
                # the action-beat rule, which would abstain anyway for Kit.
                '“Go,” Nita said. “No,” Nita, however, said.',
                '“Go,” Nita said. “No,” he, however, said.',
                '“Go,” Nita said. “No,” the man, however, said.',
                '“Go,” Nita said. “No,” Kit laughed.',
                '“Go,” Nita said. “No,” Kit sighed.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    frozen, source, names))
        # Control: a lowercase non-determiner subject is still not a name, so
        # the guard is not simply "any subject".
        self.assertEqual({0: 'NITA', 2: 'NITA'}, get_attribution_tag_evidence(
            frozen, '“Go,” Nita said. “No,” somebody began.', names))
        # A pronoun plus a direct verb is not an own tag without the
        # interjection: "she said this after a pause" is narration, not a
        # speech tag (found on TheGambler when the interjection path was
        # shared with the plain clause).
        reported = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No?'},
        ]
        self.assertEqual({0: 'NITA', 2: 'NITA'}, get_attribution_tag_evidence(
            reported, '“Go,” Nita said. “No?” She said this after a pause.',
            names))
        # The clause list deliberately repeats added/adds/continued/continues:
        # the direct rule's adverb slot accepts only a lowercase -ly adverb, so
        # a non-ly adverb ("she added afterwards,") is an own tag only through
        # this list.
        self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
            frozen, '“Go,” Nita said. “No,” she added afterwards, “I suppose.”',
            names))

    def test_continuation_own_tag_period_title_resolves_direct_and_guard(self):
        # "No," Mrs. Bennet said. names A's own speaker (MRS BENNET), and the
        # direct read now resolves the period title too (#2386). The own-tag
        # guard's period-stripping remains covered above for titles outside
        # the identity vocabulary.
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Bennet said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
        ]
        self.assertEqual({0: 'MRS BENNET', 2: 'MRS BENNET'},
                         get_attribution_tag_evidence(
                             frozen, '“Go,” Bennet said. “No,” Mrs. Bennet said.',
                             {'MRS BENNET'}))
        import pass_quality as pq
        self.assertEqual('Mrs Bennet',
                         pq._get_continuation_action_beat_subject(
                             ' Mrs. Bennet said.'))

    def test_continuation_own_tag_rarer_spellings_and_beat_openers(self):
        # #2454: a quotation with its own tag, or a beat naming another
        # character, must not inherit Nita, so a correct KIT is never flagged.
        names = {'NITA', 'KIT', 'MR BENNET', 'MRS BENNET'}

        def evidence(text, source):
            frozen = [{'type': 'SPOKEN', 'text': 'Go,'},
                      {'type': 'NARRATOR', 'text': 'Nita said.'},
                      {'type': 'SPOKEN', 'text': text}]
            return get_attribution_tag_evidence(frozen, source, names)

        for text, source in (
                # An inverted tag whose subject is an unnamed determiner phrase.
                ('No,', '“Go,” Nita said. “No,” came the reply.'),
                ('No,', '“Go,” Nita said. “No,” was her answer.'),
                ('No,', '“Go,” Nita said. “No,” came his quiet answer.'),
                ('No,', '“Go,” Nita said. “No,” came the quiet reply.'),
                # A tag in parentheses, or behind a colon with words after the
                # verb that the direct rule cannot read.
                ('No', '“Go,” Nita said. “No” (Kit said).'),
                ('No', '“Go,” Nita said. “No” (Kit said quietly).'),
                # A title outside the dotted vocabulary inside the
                # parentheses: its period is dropped before the read.
                ('No', '“Go,” Nita said. “No” (Col. Vale said).'),
                ('No', '“Go,” Nita said. “No”: Kit said it flatly.'),
                ('No,', '“Go,” Nita said. “No,” Kit said it flatly.'),
                # A coordinated title written with "&" and no spaces.
                ('No,', '“Go,” Nita said. “No,” Mr.&Mrs. Bennet said.'),
                # A coordinated adverb list before the beat's subject.
                ('No.', '“Go,” Nita said. “No.” Slowly and somewhat '
                        'reluctantly, Kit laughed.'),
                ('No.', '“Go,” Nita said. “No.” Slowly, carefully and '
                        'quietly, Kit laughed.'),
                ('No.', '“Go,” Nita said. “No.” Slowly, carefully, and '
                        'quietly, Kit laughed.'),
                ('No.', '“Go,” Nita said. “No.” Then, slowly, carefully, Kit '
                        'laughed.')):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'}, evidence(text, source))
        # Controls: the same shapes without a tag or a named subject keep the
        # continuation. A preposition, a participle or a sentence opener
        # before a determiner phrase is the same speaker's action, and so is
        # a stage direction in parentheses; a pronoun with a direct verb and
        # more words may be Nita herself ("She said this after a pause."), and
        # a beat whose subject is a pronoun names nobody.
        for text, source in (
                ('No,', '“Go,” Nita said. “No,” with a sudden smile.'),
                ('No,', '“Go,” Nita said. “No,” turning her head.'),
                ('No,', '“Go,” Nita said. “No,” and the man left.'),
                ('No', '“Go,” Nita said. “No” (addressing Kit).'),
                ('No', '“Go,” Nita said. “No” (with a faltering voice).'),
                ('No,', '“Go,” Nita said. “No,” she said it flatly.'),
                ('No.', '“Go,” Nita said. “No.” And she said it flatly.'),
                ('No,', '“Go,” Nita said. “No,” The man said it flatly.'),
                # A lowercase subject that is not a pronoun or a determiner is
                # not a name either, so the named clause does not read it.
                ('No,', '“Go,” Nita said. “No,” somebody said it flatly.'),
                # The determiner-inverted subject is the determiner and at
                # most two words; "came the quiet reply." above is the
                # positive side of this boundary.
                ('No,', '“Go,” Nita said. “No,” came the quiet old reply.'),
                ('No', '“Go,” Nita said. “No” (she smiled).'),
                ('No.', '“Go,” Nita said. “No.” Slowly and somewhat '
                        'reluctantly, she laughed.'),
                ('No.', '“Go,” Nita said. “No.” Slowly, carefully and '
                        'quietly, Nita laughed.')):
            with self.subTest(control=source):
                self.assertEqual({0: 'NITA', 2: 'NITA'}, evidence(text, source))

    def test_continuation_abstains_when_the_paragraph_has_two_tagged_speakers(self):
        # LOW 3: a third quotation in a paragraph that already carries two
        # different tagged speakers must not inherit the nearer one.
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
            {'type': 'NARRATOR', 'text': 'said Kit.'},
            {'type': 'SPOKEN', 'text': 'Yes.'},
        ]
        names = {'NITA', 'KIT', 'MARA'}
        self.assertEqual({0: 'NITA', 2: 'KIT'}, get_attribution_tag_evidence(
            frozen, '“Go,” Nita said. “No,” said Kit. “Yes.”', names))
        # One hard line break is only a space inside a paragraph, so a wrap
        # before the second tagged speaker, or inside its tag, still counts
        # both speakers and abstains here (#2391 r5). The first form keeps the
        # second speaker on the first speaker's line, so its third quotation
        # still sees two tagged speakers in one paragraph (#2391 r6).
        for wrapped, expected in (
                ('“Go,” Nita said.\n“No,” said Kit. “Yes.”',
                 {0: 'NITA', 2: 'KIT'}),
                # #2391 r7 BLOCKER 1: CRLF is one line break, so the backward
                # two-speaker gap is not cut at it; CRLF and lone-CR spellings
                # behave exactly like LF.
                ('“Go,” Nita said.\r\n“No,” said Kit. “Yes.”',
                 {0: 'NITA', 2: 'KIT'}),
                ('“Go,” Nita said.\r“No,” said Kit. “Yes.”',
                 {0: 'NITA', 2: 'KIT'}),
                # A wrap inside B's own tag is read by the direct tag too
                # (#2387), so B keeps its own evidence, exactly as on one line.
                ('“Go,” Nita said. “No,” said\nKit. “Yes.”',
                 {0: 'NITA', 2: 'KIT'}),
                ('“Go,” Nita said. “No,” said Kit.\n“Yes.”',
                 {0: 'NITA', 2: 'KIT'}),
                # The following-tag read folds its line wrap: without the fold
                # the first speaker's tag is unreadable and the third quotation
                # inherits the second speaker (NIT 2, #2391 r6). The direct read
                # reads the wrapped first tag as well (#2387).
                ('“Go,” Nita\nsaid. “No,” said Kit. “Yes.”',
                 {0: 'NITA', 2: 'KIT'}),
                ('“Go,” said\nNita. “No,” said Kit. “Yes.”',
                 {0: 'NITA', 2: 'KIT'})):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(expected,
                                 get_attribution_tag_evidence(
                                     frozen, wrapped, names))
                self.assertNotIn(4, get_attribution_tag_evidence(
                    frozen, wrapped, names))
        # One speaker throughout still continues: the third quotation inherits
        # Nita from the second tag.
        same_speaker = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'Yes.'},
        ]
        self.assertEqual({0: 'NITA', 2: 'NITA', 4: 'NITA'},
                         get_attribution_tag_evidence(
                             same_speaker,
                             '“Go,” Nita said. “No,” Nita said. “Yes.”', names))
        # The third quotation starts its own line, so it is a new turn and
        # inherits nothing (#2391 r6).
        self.assertEqual({0: 'NITA', 2: 'NITA'},
                         get_attribution_tag_evidence(
                             same_speaker,
                             '“Go,” Nita said.\n“No,” Nita said.\n“Yes.”',
                             names))

    def test_continuation_abstains_when_a_tagged_speaker_cannot_be_read(self):
        # #2391 r6 LOW 1: the direct read cannot resolve a verb-first dotted
        # title or a long subject, but such a tag still names a speaker. A
        # paragraph holding it and the nearer tag has two tagged speakers, so
        # the continuation abstains instead of inheriting the nearer one.
        names = {'NITA', 'KIT', 'MRS BENNET'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
            {'type': 'NARRATOR', 'text': 'said Kit.'},
            {'type': 'SPOKEN', 'text': 'Yes.'},
        ]
        for source in (
                '“Go,” said Mrs. Bennet. “No,” said Kit. “Yes.”',
                '“Go,” said the old man by the door. “No,” said Kit. “Yes.”'):
            with self.subTest(source=source):
                evidence = get_attribution_tag_evidence(
                    frozen, source, names)
                self.assertNotIn(4, evidence)
                accepted = validate_attribution(
                    frozen,
                    [{'n': 0, 'speaker': 'MRS BENNET'},
                     {'n': 1, 'speaker': 'NARRATOR'},
                     {'n': 2, 'speaker': 'KIT'},
                     {'n': 3, 'speaker': 'NARRATOR'},
                     {'n': 4, 'speaker': 'MRS BENNET'}],
                    source_text=source, known_names=names)
                self.assertTrue(accepted['passed'])
        # Control: the same paragraph with a readable first tag still abstains
        # through the two-speaker rule, not through this one.
        self.assertNotIn(4, get_attribution_tag_evidence(
            frozen, '“Go,” said Nita. “No,” said Kit. “Yes.”', names))

    def test_a_named_clause_in_the_paragraph_names_its_speaker(self):
        # #2454, owner decision of 2026-12-11: an earlier named clause ("Kit
        # asked herself.") is an own tag the direct read cannot resolve. The
        # paragraph two-speaker check now resolves its subject. It abstains
        # only when the subject names another speaker or cannot be resolved.
        frozen = [
            {'type': 'SPOKEN', 'text': 'Is it late?'},
            {'type': 'NARRATOR', 'text': 'Kit asked herself.'},
            {'type': 'SPOKEN', 'text': 'It is late,'},
            {'type': 'NARRATOR', 'text': 'continued Kit,'},
            {'type': 'SPOKEN', 'text': 'and cold.'},
        ]
        names = {'KIT', 'BEN', 'MRS VALE'}
        for source, speaker in (
                ('“Is it late?” Kit asked herself. “It is late,” continued '
                 'Kit, “and cold.”', 'KIT'),
                ('“Is it late?” Kit\nasked herself. “It is late,” continued '
                 'Kit, “and cold.”', 'KIT'),
                ('“Is it late?”: Kit asked herself. “It is late,” continued '
                 'Kit, “and cold.”', 'KIT'),
                ('“Is it late?” Mrs. Vale asked herself. “It is late,” '
                 'continued Mrs. Vale, “and cold.”', 'MRS VALE')):
            with self.subTest(agrees=source):
                self.assertEqual({2: speaker, 4: speaker},
                                 get_attribution_tag_evidence(
                                     frozen, source, names))
        # The clause names another speaker: Ben from the roster, or Zork,
        # whom only the source attests.
        for source in (
                '“Is it late?” Ben asked himself. “It is late,” continued '
                'Kit, “and cold.”',
                '“Is it late?” Zork asked himself. “It is late,” continued '
                'Kit, “and cold.”'):
            with self.subTest(abstains=source):
                self.assertEqual({2: 'KIT'}, get_attribution_tag_evidence(
                    frozen, source, names))
        # The subject does not resolve to one speaker: "Kit" fits both Kits
        # of the roster, so the clause may name the other one.
        self.assertEqual({2: 'KIT VALE'}, get_attribution_tag_evidence(
            frozen, '“Is it late?” Kit asked herself. “It is late,” continued '
                    'Kit Vale, “and cold.”', {'KIT VALE', 'KIT BROWN'}))

    def test_a_dotted_title_period_does_not_end_the_tag_name(self):
        # Leftover A of #2387: when the words after "Mr. Vale" do not complete
        # a direct tag, the name used to back off to the bare title "Mr", with
        # the title's period read as the tag's full stop. The unresolvable
        # title then counted as the quotation's own tag and blocked the
        # continuation the previous tag gives.
        import pass_quality as pq
        names = {'VALE', 'BEN', 'KIT'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Wait,'},
            {'type': 'NARRATOR', 'text': 'returns Vale,'},
            {'type': 'SPOKEN', 'text': 'go on,'},
            {'type': 'NARRATOR', 'text': 'says Vale with the air of a man,'},
            {'type': 'SPOKEN', 'text': 'and stop.'},
        ]
        for title in ('Mr', 'Mrs', 'Ms', 'Dr'):
            for gap in (' ', '\n'):
                source = (f'“Wait,” returns Vale, “go on,” says{gap}{title}. '
                          'Vale with the air of a tired man, “and stop.”')
                with self.subTest(title=title, gap=gap):
                    self.assertEqual({0: 'VALE', 2: 'VALE'},
                                     get_attribution_tag_evidence(
                                         frozen, source, names))
                    self.assertIsNone(pq._SOURCE_SPEECH_TAG.match(
                        f' says {title}. Vale with the air of a tired man,'))
            with self.subTest(direct=title):
                self.assertEqual({0: 'VALE'}, get_attribution_tag_evidence(
                    [{'type': 'SPOKEN', 'text': 'Go,'}],
                    f'“Go,” says {title}. Vale. Ben looked at Vale.', names))
        # The guard rejects a bare title only when a space or tab follows its
        # period. At the end of the text or before a line break, the bare
        # title is still read as the tag's whole name.
        for ending in (' says Mr.', ' says Mr.\n', ' says Mr.\n\nVale left.'):
            with self.subTest(ending=ending):
                self.assertEqual('Mr', pq._SOURCE_SPEECH_TAG.match(ending)
                                 .group('after'))
        # A period after any other word still ends the tag, even when a
        # capitalised word follows it as it would follow a title.
        self.assertEqual(
            'Kit', pq._SOURCE_SPEECH_TAG.match(' says Kit. Vale nodded.')
            .group('after'))
        self.assertEqual({0: 'KIT'}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'Go,'}],
            '“Go,” says Kit. Vale nodded at Kit.', names))
        self.assertEqual({0: 'VALE', 2: 'KIT'}, get_attribution_tag_evidence(
            frozen, '“Wait,” returns Vale, “go on,” says Kit. Vale left with '
                    'the air of a tired man, “and stop.”', names))
        # A coordinated title names two people. Its tag does not resolve, so
        # the quotation keeps its own-tag abstention and inherits nothing.
        self.assertEqual({0: 'VALE'}, get_attribution_tag_evidence(
            frozen, '“Wait,” returns Vale, “go on,” says Mr. and Mrs. Vale '
                    'with the air of tired people, “and stop.”', names))

    def test_an_inverted_tag_with_a_long_tail_names_its_own_speaker(self):
        # #2387 F1: "says Mr. Ben with the air of a tired man," is the
        # quotation's own tag, however long its tail. The quotation inherits
        # the earlier "returns Vale," only when its own tag names Vale too.
        # Before the fix it inherited Vale whatever its tag named, and the
        # validator then told a right BEN answer that the tag names VALE.
        names = {'VALE', 'BEN', 'KIT'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Wait,'},
            {'type': 'NARRATOR', 'text': 'returns Vale,'},
            {'type': 'SPOKEN', 'text': 'go on,'},
            {'type': 'NARRATOR', 'text': 'says Ben with the air of a man,'},
            {'type': 'SPOKEN', 'text': 'and stop.'},
        ]

        def source(verb, name, gap=' '):
            return (f'“Wait,” returns Vale, “go on,” {verb}{gap}{name} with '
                    'the air of a tired man, “and stop.”')

        def answers(speaker):
            return [{'n': 0, 'speaker': 'VALE'}, {'n': 1, 'speaker': 'NARRATOR'},
                    {'n': 2, 'speaker': speaker},
                    {'n': 3, 'speaker': 'NARRATOR'}, {'n': 4, 'speaker': speaker}]

        # A lowercase subject after a lowercase title is the bare title, and
        # abstains: it must not inherit Vale either.
        # `mrs. Vale` abstains rather than keeping Vale, which is safe.
        for lower in (source('says', 'mr. ben'), source('says', 'mrs. Ben')):
            with self.subTest(other=lower):
                self.assertEqual({0: 'VALE'}, get_attribution_tag_evidence(frozen, lower, names))
                self.assertTrue(validate_attribution(frozen, answers('BEN'), source_text=lower,
                                                     known_names=names)['passed'])
        for title in ('', 'Mr. ', 'Mrs. ', 'Ms. ', 'Dr. ', 'MR. ', 'MRS. ',
                      'DR. ', 'mr. '):
            for verb, gap in (('says', ' '), ('says', '\n'),
                              ('observes', ' ')):
                other = source(verb, f'{title}Ben', gap)
                same = source(verb, f'{title}Vale', gap)
                with self.subTest(other=other):
                    self.assertEqual({0: 'VALE'}, get_attribution_tag_evidence(
                        frozen, other, names))
                    report = validate_attribution(
                        frozen, answers('BEN'), source_text=other,
                        known_names=names)
                    self.assertTrue(report['passed'], report)
                with self.subTest(same=same):
                    self.assertEqual({0: 'VALE', 2: 'VALE'},
                                     get_attribution_tag_evidence(
                                         frozen, same, names))
                    # The same-speaker tag still corrects a wrong answer.
                    report = validate_attribution(
                        frozen, answers('BEN'), source_text=same,
                        known_names=names)
                    self.assertEqual(
                        ['speaker_contradicts_source_tag'],
                        [finding['code'] for finding in report['findings']])
                    self.assertEqual('VALE', report['findings'][0]['expected'])
        # A tag that does not name exactly one person inherits nothing: a
        # coordinated subject that starts with Vale, a possessive, and a name
        # only the source attests.
        for name in ('Vale and Ben', 'Vale & Ben', 'Vale’s brother',
                     'Mary Vale'):
            with self.subTest(abstains=name):
                self.assertEqual({0: 'VALE'}, get_attribution_tag_evidence(
                    frozen, source('says', name), names))
        # A pronoun is not a name, so it may be Vale and keeps the
        # continuation, as before.
        self.assertEqual({0: 'VALE', 2: 'VALE'}, get_attribution_tag_evidence(
            frozen, source('says', 'he'), names))
        # With no cast, "Mr. Vale" cannot resolve, because source attestation
        # never establishes a titled name. It is compared as written and joins
        # "Vale" the way validation would join it, so the continuation stays.
        # "Mrs. Vale" is the wife and does not join, and a full name joins a
        # tag that spells only its first word.
        for name, expected in (('Mr. Vale', {0: 'VALE', 2: 'VALE'}),
                               ('Mrs. Vale', {0: 'VALE'}),
                               ('Mr. Ben', {0: 'VALE'})):
            with self.subTest(no_cast=name):
                self.assertEqual(expected, get_attribution_tag_evidence(
                    frozen, source('says', name), ()))
        self.assertEqual({0: 'TOM', 2: 'TOM'}, get_attribution_tag_evidence(
            frozen, '“Wait,” returns Tom, “go on,” says Tom Smart with the air '
                    'of a tired man, “and stop.”', ()))
        # The subject is every capitalised word after the verb. With two Kits
        # in the roster, "Kit Vale" names one of them and "Kit" alone names
        # neither.
        two_kits = {'KIT VALE', 'KIT BROWN'}
        for name, expected in (('Kit Vale', {0: 'KIT VALE', 2: 'KIT VALE'}),
                               ('Kit Brown', {0: 'KIT VALE'})):
            text = (f'“Wait,” returns Kit Vale, “go on,” says {name} with the '
                    'air of a tired man, “and stop.”')
            with self.subTest(two_kits=name):
                self.assertEqual(expected, get_attribution_tag_evidence(
                    frozen, text, two_kits))
        # In the paragraph check, an earlier inverted tag with a long tail
        # names its speaker too. A third quotation inherits Kit only when that
        # tag names Kit.
        frozen = [
            {'type': 'SPOKEN', 'text': 'Wait,'},
            {'type': 'NARRATOR', 'text': 'says Kit with the air of a man.'},
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Kit said.'},
            {'type': 'SPOKEN', 'text': 'Now.'},
        ]
        for name, roster, expected in (
                ('Kit', names, {2: 'KIT', 4: 'KIT'}),
                ('Mr. Ben', names, {2: 'KIT'}),
                # No cast: the titled subject is compared as written.
                ('Mr. Kit', (), {2: 'KIT', 4: 'KIT'}),
                ('Mrs. Kit', (), {2: 'KIT'})):
            paragraph = (f'“Wait,” says {name} with the air of a tired man. '
                         '“Go,” Kit said. “Now.”')
            with self.subTest(paragraph=paragraph, roster=roster):
                self.assertEqual(expected, get_attribution_tag_evidence(
                    frozen, paragraph, roster))

    def test_continuation_hard_wrap_matches_the_one_line_form(self):
        # Gutenberg prose is hard-wrapped. A single line break inside a
        # paragraph is only a space for every continuation guard (#2391 r5).
        names = {'NITA', 'KIT'}
        own_tag = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No,'},
        ]
        # A wrap inside B's own tag: the tag is still B's own tag, so B must
        # not inherit Nita (the reviewer's repro, straight and curly quotes).
        for one_line, one_line_expected, wrapped in (
                ('"Go," Nita said. "No," Kit said.',
                 {0: 'NITA', 2: 'KIT'},
                 '"Go," Nita said. "No," Kit\nsaid.'),
                ('“Go,” Nita said. “No,” Kit said.',
                 {0: 'NITA', 2: 'KIT'},
                 '“Go,” Nita said. “No,” Kit\nsaid.'),
                ('“Go,” Nita said. “No,” the doctor said.',
                 {0: 'NITA'},
                 '“Go,” Nita said. “No,” the doctor\nsaid.')):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(one_line_expected,
                                 get_attribution_tag_evidence(
                                     own_tag, one_line, names))
                # The direct read folds the wrap (#2387), so B keeps its own
                # evidence exactly as on one line and never inherits Nita.
                self.assertEqual(one_line_expected, get_attribution_tag_evidence(
                    own_tag, wrapped, names))
        # Wrapping at every space is the strongest hard-wrap form. A wrap that
        # does not put the continuation's opening quote at the start of a line
        # is only a space, so the decision is identical to the one-line form
        # (#2391 r6). The opening quotes are kept on the preceding line for this
        # comparison.
        cont = [{'type': 'SPOKEN', 'text': 'No.'}]
        for source in (
                '“Go,” Nita said. “No.”',
                '“Go?” Nita said. “No.”',
                '“Go,” Nita asked. “No.”',
                '“Go,” Nita said. “No.” She shook her head.',
                '“Go,” Nita said. “No.” Then she left.',
                '“Go,” Nita said. “No.” Kit crossed his arms.',
                '“Go,” Nita said. “No.” Then Kit laughed.',
                '“Go,” Nita said. “No.” Quietly, Kit laughed.',
                '“Go,” Nita said. “No.” Then again Kit laughed.',
                '“Go,” Nita said. “No.” And then Kit laughed.',
                '“Go,” Nita said. “No,” Kit began.',
                '“Go,” Nita said. “No,” Mrs. Bennet said.',
                '“Go,” Nita said. “No,” the stranger in the cloak said.',
                '“Go,” Nita said. “No,” said the man in the cloak.'):
            with self.subTest(source=source):
                wrapped = source.replace(" ", "\n")
                for opener in ('“', '"'):
                    wrapped = wrapped.replace("\n" + opener, " " + opener)
                expected = get_attribution_tag_evidence(cont, wrapped, names)
                self.assertEqual(
                    get_attribution_tag_evidence(cont, source, names),
                    expected)
                # #2391 r7 BLOCKER 1: CRLF is ONE line break, so both the CRLF
                # and the lone-CR spelling of this wrap behave exactly like LF.
                for break_form in ('\r\n', '\r'):
                    with self.subTest(source=source, break_form=break_form):
                        self.assertEqual(
                            expected,
                            get_attribution_tag_evidence(
                                cont, wrapped.replace("\n", break_form), names))
        # A quotation that starts its own line is a new turn even without a
        # blank line, so the continuation inherits nothing (#2391 r6).
        started_own_line = '“Go,” Nita said. “No.”'.replace(" ", "\n")
        self.assertEqual(
            get_attribution_tag_evidence(cont, started_own_line, names), {})
        # A blank line still ends the paragraph: no inheritance across it. A
        # CRLF blank line is two CRLF breaks, not three (#2391 r7).
        self.assertEqual({}, get_attribution_tag_evidence(
            cont, '“Go,” Nita said.\n\n“No.”', names))
        self.assertEqual({}, get_attribution_tag_evidence(
            cont, '“Go,” Nita said.\r\n\r\n“No.”', names))
        # #2391 r7 BLOCKER 1: the reviewer's three CRLF repros. A bare CRLF is
        # one hard wrap, not a paragraph break, so each source is one paragraph
        # and never inherits Nita: the correct answer is not flagged. The wrap
        # sits inside B's own tag, inside a long subject, and before an action
        # beat. The direct read folds the CRLF too, so B's wrapped own tag is
        # B's evidence, as on one line (#2387).
        for source, no_text, expected in (
                ('“Go,” Nita said. “No,” Kit\r\nsaid.', 'No,',
                 {0: 'NITA', 2: 'KIT'}),
                ('“Go,” Nita said. “No.” Kit\r\ncrossed his arms.', 'No.',
                 {0: 'NITA'}),
                ('“Go,” Nita said. “No,” the stranger\r\nin the cloak said.',
                 'No,', {0: 'NITA'})):
            entries = [{'type': 'SPOKEN', 'text': 'Go,'},
                       {'type': 'NARRATOR', 'text': 'Nita said.'},
                       {'type': 'SPOKEN', 'text': no_text}]
            with self.subTest(source=source):
                self.assertEqual(expected,
                                 get_attribution_tag_evidence(
                                     entries, source,
                                     names | {'THE STRANGER'}))
        # The following-tag read folds its wrap too (NIT 2, #2391 r6): a wrap
        # inside the earlier bare tag still counts Nita as the paragraph's one
        # tagged speaker, so the continuation keeps her instead of abstaining.
        for break_form in ('\n', '\r\n', '\r'):
            with self.subTest(break_form=break_form):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    cont, f'“Go,” Nita{break_form}said. “No.”', names))
        # The same shared line-break reading drives the following-quote guard:
        # a tag followed by another quotation on the next line takes no
        # evidence, and a lone CR is a line break exactly like LF and CRLF
        # (#2391 r7 NIT 2).
        for break_form in ('\n', '\r\n', '\r'):
            with self.subTest(break_form=break_form):
                self.assertEqual({}, get_attribution_tag_evidence(
                    [{'type': 'SPOKEN', 'text': 'No.'}],
                    f'“No.” Nita said,{break_form}“Yes.”', names))

    def test_continuation_abstains_before_a_quotation_that_starts_its_line(self):
        # #2391 r6 BLOCKER 1: the user's light novels put one paragraph per line
        # (the format repair_source_encoding.py is calibrated on). A quotation
        # that starts its own line is a new turn, so the tag before the line
        # break must not reach it. A line break with tag text after it is still
        # only a space inside the paragraph.
        names = {'NITA', 'KIT'}
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No.'},
        ]
        # The gate's canonical alternating reply: the correct KIT answer is
        # accepted exactly as on main (main has no continuation evidence, so it
        # abstains too).
        accepted = validate_attribution(
            frozen,
            [{'n': 0, 'speaker': 'NITA'}, {'n': 1, 'speaker': 'NARRATOR'},
             {'n': 2, 'speaker': 'KIT'}],
            source_text='“Go,” Nita said.\n“No.”', known_names=names)
        self.assertTrue(accepted['passed'])
        cont = [{'type': 'SPOKEN', 'text': 'No.'}]
        # Every new-turn form in its LF spelling; the CRLF and lone-CR
        # spellings must behave exactly the same (#2391 r7 BLOCKER 1).
        for start_line in (
                '“You should go home,” Nita said.\n“No.”',
                '“Go,” Nita said.\n“No.” She sighed.',
                '“Go,” Nita said.\n“No.”\n“Why not?”',
                # One paragraph per line, the #628 chunk shape.
                '“Go,” Nita said.\n“No.”\n“Wait.”\n“Never.”',
                # Trailing blanks before the quote.
                '“Go,” Nita said.\n \t“No.”'):
            for break_form in ('\n', '\r\n', '\r'):
                source = start_line.replace('\n', break_form)
                with self.subTest(source=source):
                    self.assertEqual({}, get_attribution_tag_evidence(
                        cont, source, names))
        # Control: a wrap inside the bare tag does not start a quotation, so it
        # still folds to a space and the continuation inherits Nita.
        self.assertEqual({0: 'NITA'},
                         get_attribution_tag_evidence(
                             cont, '“Go,” Nita\nsaid. “No.”', names))
        self.assertEqual({0: 'NITA'},
                         get_attribution_tag_evidence(
                             cont, '“Go,” Nita said. “No.”', names))
        # A lone CR and a CRLF are line breaks too, so a tag wrapped on either
        # is still B's own tag (#2391 r6 NIT 1, r7 BLOCKER 1): B never
        # inherits Nita, and the direct read takes B's own name (#2387).
        for break_form in ('\r', '\r\n'):
            with self.subTest(break_form=break_form):
                self.assertEqual({0: 'KIT'},
                                 get_attribution_tag_evidence(
                                     [{'type': 'SPOKEN', 'text': 'No,'}],
                                     '“Go,” Nita said. “No,” Kit'
                                     f'{break_form}said.', names))

    def test_direct_tag_split_across_one_hard_wrap_is_read(self):
        # #2387: a hard-wrapped source can split the tag at any space. One line
        # break (LF, CRLF or a lone CR) inside the tag is only a space, so the
        # direct tag reads it exactly as the one-line form.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        for tag, names, expected in (
                ('said Anna{}Vale.', {'ANNA VALE', 'BEN'}, 'ANNA VALE'),
                ('said{}Anna.', {'ANNA', 'BEN'}, 'ANNA'),
                ('Anna{}said.', {'ANNA', 'BEN'}, 'ANNA'),
                ('Anna Vale{}said quietly.', {'ANNA VALE', 'BEN'}, 'ANNA VALE')):
            one_line = f'“Let us go,” {tag.format(" ")} Ben looked at Anna Vale.'
            self.assertEqual({0: expected},
                             get_attribution_tag_evidence(entry, one_line, names))
            for break_form in ('\n', '\r\n', '\r', ' \n\t'):
                source = (f'“Let us go,” {tag.format(break_form)}'
                          ' Ben looked at Anna Vale.')
                with self.subTest(source=source):
                    self.assertEqual({0: expected},
                                     get_attribution_tag_evidence(
                                         entry, source, names))
                    # The proof keeps raw-source offsets: its name and tag
                    # bounds slice the wrapped source itself.
                    proofs, _ = get_attribution_tag_proofs(entry, source, names)
                    name = source[slice(*proofs[0]['name_bounds'])]
                    self.assertEqual(expected.split(),
                                     name.upper().split())
                    self.assertTrue(source[slice(
                        *proofs[0]['reporting_tag_bounds'])].strip().startswith(
                            tag.split('{}')[0].split()[0]))
        # A paragraph break still ends the tag read: no evidence across it, in
        # any spelling, wherever it falls.
        for source in ('“Let us go,” said\n\nAnna. Ben looked at Anna.',
                       '“Let us go,” said\r\n\r\nAnna. Ben looked at Anna.',
                       '“Let us go,” said\r\rAnna. Ben looked at Anna.',
                       '“Let us go,” said\n \t\nAnna. Ben looked at Anna.',
                       '“Let us go,”\n\nsaid Anna. Ben looked at Anna.',
                       '“Let us go,” Anna\n\nsaid. Ben looked at Anna.'):
            with self.subTest(paragraph_break=source):
                self.assertEqual({}, get_attribution_tag_evidence(
                    entry, source, {'ANNA', 'BEN'}))
        # The next-quotation guard still reads past a wrapped subject-first
        # tag: a full-stop quotation followed by "Anna / said," and the next
        # quotation takes no evidence, as on one line (#2388 gate 2).
        stop = [{'type': 'SPOKEN', 'text': 'We leave now.'}]
        for source in ('“We leave now.” Anna said, “and fast.”',
                       '“We leave now.” Anna\nsaid, “and fast.”',
                       '“We leave now.” Anna\nsaid,\n“and fast.”'):
            with self.subTest(next_quote=source):
                self.assertEqual({}, get_attribution_tag_evidence(
                    stop, source, {'ANNA', 'BEN'}))

    def test_continuation_abstains_after_a_question(self):
        names = {'NITA', 'KIT'}
        cont = [{'type': 'SPOKEN', 'text': 'No.'}]
        question_frozen = [
            {'type': 'SPOKEN', 'text': 'Go?'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No.'},
        ]
        # A bare reply after a question is very often the other speaker, so a
        # question quotation abstains even when its own tag is not a question
        # verb (the body asks about the question mark, not only the verb).
        for source in (
                '“Go?” Nita said. “No.”',
                '“Go?!” Nita said. “No.”',
                # Tag verb is a question verb while the quotation is not a
                # question: abstain too.
                '“Go,” Nita asked. “No.”',
                '“Go,” Nita inquired. “No.”',
                '“Go,” Nita enquired. “No.”',
                '“Go,” Nita demanded. “No.”'):
            with self.subTest(source=source):
                self.assertEqual({}, get_attribution_tag_evidence(
                    cont, source, names))
        # Control: a non-question continuation still inherits the tag speaker.
        self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
            cont, '“Go,” Nita said. “No.”', names))
        self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
            question_frozen, '“Go?” Nita said. “No.”', names))

    def test_dash_attached_tag_is_own_tag_but_never_direct_evidence(self):
        names = {'NITA', 'KIT'}
        # #2388 deliberately leaves the em-dash gap in the direct tag rule; an
        # entry with only the dash-attached tag therefore has no evidence.
        self.assertEqual({}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'No'}],
            '“Go,” Nita said. “No”—Kit said.', names))
        # In the continuation path the same tag is still B's own tag, so "No"
        # does not inherit Nita (and still gets no direct evidence of its own).
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No'},
        ]
        for source in (
                '“Go,” Nita said. “No”—Kit said.',
                '“Go,” Nita said. “No” — Kit said.',
                '“Go,” Nita said. “No”-Kit said.'):
            with self.subTest(source=source):
                self.assertEqual({0: 'NITA'},
                                 get_attribution_tag_evidence(frozen, source, names))
        # Positive half: an untagged continuation in the same shape inherits
        # its tag speaker. origin/main has no continuation path, so the test as
        # a whole fails before the fix, not only kills a mutant.
        positive_frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'No.'},
        ]
        self.assertEqual({0: 'NITA', 2: 'NITA'}, get_attribution_tag_evidence(
            positive_frozen, '“Go,” Nita said. “No.”', names))

    def test_continuation_abstains_on_action_other_name_paragraph_own_tag_and_uncertain_quotes(self):
        frozen_cont = [{'type': 'SPOKEN', 'text': 'Now.'}]
        names = {'NITA', 'KIT', 'MARA JONES', 'MARA SMITH'}
        abstaining_sources = (
            '“Go,” Kit said. Nita shook her head. “Now.”',
            '“Go,” Nita said. She paused. “Now.”',
            '“Go,” Nita said, looking away. “Now.”',
            '“Go,” Nita said to Kit. “Now.”',
            '“Go,” Nita said, facing Kit. “Now.”',
            '“Go,” Nita said. Kit waited. “Now.”',
            '“Go,” Nita said Billy. “Now.”',
            '“Go,” Nita said.\n\n“Now.”',
            '“Go,” Nita quietly said softly. “Now.”',
            '“Go,” she said. “Now.”',
            '“Go,” Nita’s said. “Now.”',
            '“Go,” Lord said. “Now.”',
            '“Go,” Nita said. “Now.” “Wait,” Kit said. “Now.”',
            '“Go,” Nita said. “Now."',
            '“Go, Nita said. “Now.”',
            '“Go,” Nita said. “Kit recalled "Now."”',
            '“Kit recalled "Go," Nita said.” “Now.”',
        )
        for source in abstaining_sources:
            with self.subTest(source=source):
                self.assertEqual({}, get_attribution_tag_evidence(
                    frozen_cont, source, names | {'LORD HENRY'}))

        # A quotation that starts its own line is a new turn, so it inherits
        # nothing even without a blank line (#2391 r6). A blank line still ends
        # the paragraph as before.
        self.assertEqual({}, get_attribution_tag_evidence(
            frozen_cont, '“Go,” Nita said.\n“Now.”', names))
        self.assertEqual({}, get_attribution_tag_evidence(
            frozen_cont, '“Go,” Nita said.\n\n“Now.”', names))

        # Continuation with its own tag keeps its own (or abstains if its own tag is uncertain).
        own_tag_frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'Now,'},
        ]
        self.assertEqual({0: 'NITA', 2: 'KIT'}, get_attribution_tag_evidence(
            own_tag_frozen, '“Go,” Nita said. “Now,” Kit replied.', names))
        # #2388 resolves an adverb-modified tag, so it is direct evidence too.
        self.assertEqual({0: 'NITA', 2: 'KIT'}, get_attribution_tag_evidence(
            own_tag_frozen, '“Go,” Nita said. “Now,” Kit replied quietly.', names))
        for own_uncertain in (
            '“Go,” Nita said. “Now,” Mara said.',
            '“Go,” Nita said. “Now,” he said.',
        ):
            with self.subTest(own_uncertain=own_uncertain):
                self.assertEqual({0: 'NITA'}, get_attribution_tag_evidence(
                    own_tag_frozen, own_uncertain, names))

        # A third quotation in the same paragraph does not inherit A's tag.
        three_frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Nita said.'},
            {'type': 'SPOKEN', 'text': 'Now.'},
            {'type': 'SPOKEN', 'text': 'Later.'},
        ]
        self.assertEqual({0: 'NITA', 2: 'NITA'}, get_attribution_tag_evidence(
            three_frozen, '“Go,” Nita said. “Now.” “Later.”', names))

    def test_issue_2332_rows_and_w1_tag_forms(self):
        names = {'ANNA', 'BEN'}
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        for tag in (
            'Anna said.', 'Anna said, smiling.', 'Anna says.', 'says Anna.',
            'Anna called.', 'Anna muttered.', 'Anna added.', 'Anna continued.',
            'Anna told Ben.', 'Anna tells Ben.', 'Anna told him.',
            'Anna told Ben quietly.', 'Anna quietly told Ben.',
            'Anna said quietly.', 'said Anna quietly.', 'Anna quietly said.',
            'Anna said to Ben.', 'said Anna to him.', 'Anna said quietly to her.',
            'Anna whispers.', 'Anna replies.', 'Anna answers.', 'Anna asks.',
            'Anna cries.', 'Anna shouts.', 'Anna exclaims.',
            'Anna observed.', 'Anna remarked.', 'Anna rejoined.', 'Anna returned.',
            'Anna retorted.', 'Anna repeated.', 'Anna resumed.', 'Anna interrupted.',
            'Anna inquired.', 'Anna enquired.', 'Anna protested.', 'Anna declared.',
            'Anna insisted.', 'Anna demanded.', 'Anna explained.', 'Anna faltered.',
            'Anna stammered.', 'Anna responded.', 'Anna urged.', 'Anna pleaded.',
            'Anna begged.', 'Anna mutters.', 'Anna calls.', 'Anna adds.', 'Anna continues.',
        ):
            source = f'“Let us go,” {tag} Ben looked at Anna.'
            with self.subTest(tag=tag):
                self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(entry, source, names))
        report = validate_attribution(
            [{'type': 'SPOKEN', 'text': 'Go,'}], [{'n': 0, 'speaker': 'KIT'}],
            source_text='“Go,” Nita says. Kit watched Nita.',
            known_names={'NITA', 'KIT'})
        self.assertFalse(report['passed'])
        self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])
        self.assertEqual('NITA', report['findings'][0]['expected'])

    def test_w1_names_ending_in_ly_unicode_and_abstentions(self):
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        self.assertEqual({0: 'ANNA BILLY'}, get_attribution_tag_evidence(
            entry, '“Let us go,” Anna Billy said. Ben waited.', {'ANNA BILLY', 'BEN'}))
        self.assertEqual({0: 'ANNA BILLY'}, get_attribution_tag_evidence(
            entry, '“Let us go,” said Anna Billy. Ben waited.', {'ANNA BILLY', 'BEN'}))
        self.assertEqual({0: 'ÉLÉNA'}, get_attribution_tag_evidence(
            entry, '“Let us go,” Éléna quietly said. Ben waited.', {'ÉLÉNA', 'BEN'}))
        self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
            entry, '“Let us go,” Anna said to Éléna. Ben waited.', {'ANNA', 'ÉLÉNA'}))
        self.assertEqual({0: 'SONYA'}, get_attribution_tag_evidence(
            entry, '“Let us go,” Son\u00adya says. Ben waited.', {'SONYA', 'BEN'}))
        for source in (
            '“Let us go,” Mara called the dog.',
            '“Let us go,” Mara added sugar.',
            '“Let us go,” Mara continued walking.',
            '“Let us go,” Mara returned home.',
            '“Let us go,” Mara told the story.',
            '“Let us go,” Mara said to her mother.',
            '“Let us go,” Mara sighed.',
            '“Let us go,” Mara laughed.',
            '“Let us go,” Mara groaned.',
            '“Let us go,” Anna quietly said quietly. Ben waited.',
            '“Let us go,” Anna said quietly softly. Ben waited.',
            '“Let us go,” Anna quietly told Ben quietly. Ben waited.',
        ):
            with self.subTest(source=source):
                self.assertEqual({}, get_attribution_tag_evidence(
                    entry, source, {'MARA', 'ELENA'}))
        # _REPORTING_VERBS drives quote recovery, lexical quotes and name context
        # and must stay narrowed to the nine core past-tense verbs.
        import pass_quality as pq
        import re
        self.assertIsNone(re.fullmatch(pq._REPORTING_VERBS, 'says'))
        self.assertIsNone(re.fullmatch(pq._REPORTING_VERBS, 'muttered'))

    def test_object_pronoun_list_is_complete(self):
        # _TAG_OBJECT's pronoun branch is behaviourally redundant because
        # _TAG_NAME also matches every pronoun, so pin the list itself: a
        # shrink to him|her must fail (#2388 gate 2 nit).
        import pass_quality as pq
        expected = {'him', 'her', 'them', 'me', 'us', 'you',
                    'himself', 'herself'}
        self.assertLessEqual(expected, pq._TAG_OBJECT_PRONOUNS)
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        for pronoun in sorted(expected):
            with self.subTest(pronoun=pronoun):
                self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
                    entry, f'“Let us go,” Anna said to {pronoun}.',
                    {'ANNA', 'BEN'}))

    def test_guillemets_and_low_high_quote_pairs(self):
        entry = [{'type': 'SPOKEN', 'text': 'Let us go'}]
        for source in (
            '«Let us go», said Anna. Ben looked at Anna.',
            '»Let us go«, said Anna. Ben looked at Anna.',
            '„Let us go“, said Anna. Ben looked at Anna.',
            '„Let us go”, said Anna. Ben looked at Anna.',
        ):
            with self.subTest(source=source):
                self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
                    entry, source, {'ANNA', 'BEN'}))
        for bad in (
            '«Let us go”, said Anna. Ben looked at Anna.',
            '„Let us go», said Anna. Ben looked at Anna.',
        ):
            with self.subTest(bad=bad):
                self.assertEqual({}, get_attribution_tag_evidence(entry, bad, {'ANNA', 'BEN'}))

    def test_next_quote_guard_pins_ambiguous_split_quotes_and_keeps_clear_ones(self):
        # Subject-first tag after a finished sentence introducing the NEXT quote abstains.
        # The ?/!/… cases are genuinely ambiguous: the tag can introduce the next
        # quotation or continue this one. The guard abstains instead of guessing,
        # and these subtests pin that ambiguity rather than discriminate it.
        for text, source in (
            ('Will you walk back?', '“Will you walk back?” Zella said, “I have the key.”'),
            ('Will you walk back?', '"Will you walk back?" Zella said, "I have the key."'),
            ('Do you hear that?', '“Do you hear that?” Anna said, “It came from the hall.”'),
            ('Mind the step.', '“Mind the step.” Zella said: “The lamp is lit.”'),
            ('Look out!', '“Look out!” Zella whispered, “The floor is wet.”'),
            ('Keep the gate shut.', '«Keep the gate shut.» Zella said, «The wind is rising.»'),
            ('Keep the gate shut.', '„Keep the gate shut.“ Zella said, „The wind is rising.“'),
            # Gutenberg texts are hard-wrapped, and `‘` opens the next
            # quotation in them without being a PAIRED convention (#2388 gate 2).
            ('Will you walk back?', '“Will you walk back?” Zella said,\n“I have the key.”'),
            # One blank line between the comma/colon and the next quotation is
            # still the same guard shape (#2388 gate 3).
            ('Will you walk back?', '“Will you walk back?” Zella said,\n\n“I have the key.”'),
            ('Mind the step.', '“Mind the step.” Zella said:\n\n“The lamp is lit.”'),
            ('Will you walk back?', '“Will you walk back?” Zella said, ‘I have the key.’'),
        ):
            with self.subTest(source=source):
                self.assertEqual({}, get_attribution_tag_evidence(
                    [{'type': 'SPOKEN', 'text': text}], source, {'ZELLA', 'BRAM'}))
        # `‘tis` is read as a `‘` opener, so the guard abstains and drops the
        # evidence; this errs safe and is documented in Limits (#2388 gate 5).
        self.assertEqual({}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'Are you in town?'}],
            '“Are you in town?” Anna said, ‘tis late.', {'ANNA', 'BEN'}))
        # A period-ending tag is the disclosed unguarded shape: a blank line
        # after it changes nothing (#2388 gate 3).
        self.assertEqual({0: 'ZELLA'}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'Will you walk back?'}],
            '“Will you walk back?” Zella said.\n\n“I have the key.”',
            {'ZELLA', 'BRAM'}))
        # Split quotations by the same speaker must still yield evidence.
        for text, source in (
            ('Let us go,', '“Let us go,” Anna said, “before dark.”'),
            ('Do you think so?', '“Do you think so?” said Anna: “I doubt it.”'),
            ('What happened?', '“What happened?” Anna exclaimed. “Everything!”'),
        ):
            with self.subTest(split=source):
                self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
                    [{'type': 'SPOKEN', 'text': text}], source, {'ANNA', 'BEN'}))

    def test_alias_and_identity_joining_prevents_same_character_false_flags(self):
        # 1. Title-stripped full name resolves to the titled roster entry.
        source_full = '“Let us go,” replied John Vale. Emma watched.'
        self.assertEqual({0: 'MR. JOHN VALE'}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'Let us go,'}], source_full, {'MR. JOHN VALE', 'EMMA'}))
        self.assertTrue(validate_attribution(
            [{'type': 'SPOKEN', 'text': 'Let us go,'}], [{'n': 0, 'speaker': 'MR. JOHN VALE'}],
            source_text=source_full, known_names={'MR. JOHN VALE', 'EMMA'})['passed'])
        # 2. Case/punctuation-normalized aliases join both predicted and tag speakers.
        self.assertTrue(validate_attribution(
            [{'type': 'SPOKEN', 'text': 'Let us go,'}], [{'n': 0, 'speaker': 'MARY VALE'}],
            source_text='“Let us go,” said Miss Vale. Ben waited.',
            known_names={'MARY VALE', 'BEN'},
            tag_evidence={0: 'MISS VALE'},
            speaker_aliases={'Miss Vale': 'Mary Vale'})['passed'])
        self.assertTrue(validate_attribution(
            [{'type': 'SPOKEN', 'text': 'Let us go,'}], [{'n': 0, 'speaker': 'MR HOLMES'}],
            source_text='“Let us go,” said Holmes. Watson waited.',
            known_names={'SHERLOCK HOLMES', 'MR HOLMES', 'WATSON'},
            tag_evidence={0: 'SHERLOCK HOLMES'},
            speaker_aliases={'Mr. Holmes': 'Sherlock Holmes'})['passed'])
        # 3. Deliberate duplicate-label join: the tag label SHERLOCK HOLMES is
        # established, but it also names the same character as the established
        # MR. SHERLOCK HOLMES. Unestablished titled/partial tags join by
        # surname as well; that is the trade-off disclosed in Limits.
        for speaker, tag, roster in (
            ('MARY VALE', 'said Miss Vale.', {'MARY VALE', 'HENRY VALE', 'BEN'}),
            ('JOHN MIDDLETON', 'cried Sir John.', {'JOHN MIDDLETON', 'BEN'}),
            ('MR. SHERLOCK HOLMES', 'said Sherlock Holmes.', {'MR. SHERLOCK HOLMES', 'SHERLOCK HOLMES', 'BEN'}),
            # The join also covers a parent/child pair and a title whose gender
            # conflicts with the predicted first name; both are disclosed in
            # Limits, and pinned here so a change to the join fails a test.
            ('TOM VALE', 'said Colonel Vale.', {'TOM VALE', 'BEN'}),
            ('LUCY VALE', 'said Mr Vale.', {'LUCY VALE', 'BEN'}),
        ):
            source = f'“Let us go,” {tag} Ben watched.'
            with self.subTest(speaker=speaker, tag=tag):
                report = validate_attribution(
                    [{'type': 'SPOKEN', 'text': 'Let us go,'}], [{'n': 0, 'speaker': speaker}],
                    source_text=source, known_names=roster)
                self.assertTrue(report['passed'], report)
        for speaker in ('LUCY VALE', 'ANNE VALE'):
            with self.subTest(tradeoff_speaker=speaker):
                self.assertTrue(validate_attribution(
                    [{'type': 'SPOKEN', 'text': 'Let us go,'}],
                    [{'n': 0, 'speaker': speaker}],
                    source_text='“Let us go,” said Miss Vale. Ben waited.',
                    known_names={'LUCY VALE', 'ANNE VALE', 'BEN'})['passed'])
        # 4. Real contradictions must STILL fail: distinct established roster entries,
        # conflicting titles, and different first names sharing a surname. When the
        # tag label itself is established, naming one sibling still contradicts the
        # other even though both share the surname.
        for speaker, tag, roster in (
            ('MARY VALE', 'continued Mrs Vale.', {'MARY VALE', 'MRS VALE', 'BEN'}),
            ('LUCY VALE', 'said Miss Vale.', {'LUCY VALE', 'ANNE VALE', 'MISS VALE', 'BEN'}),
            ('FREDERICK VALE', 'said Henry Vale.', {'FREDERICK VALE', 'HENRY VALE', 'BEN'}),
            ('MR VALE', 'said Mrs Vale.', {'MR VALE', 'BEN'}),
            ('LORD VALE', 'said Lady Vale.', {'LORD VALE', 'BEN'}),
            ('JOHN VALE', 'said Alice Vale.', {'JOHN VALE', 'BEN'}),
        ):
            source = f'“Let us go,” {tag} Ben watched. Alice Vale waited. Mrs Vale waited. Lady Vale waited.'
            with self.subTest(contradict_speaker=speaker, tag=tag):
                report = validate_attribution(
                    [{'type': 'SPOKEN', 'text': 'Let us go,'}], [{'n': 0, 'speaker': speaker}],
                    source_text=source, known_names=roster)
                self.assertFalse(report['passed'], report)
                self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])

    def test_married_woman_alias_does_not_claim_the_husbands_name(self):
        # "Mrs. John Vale" aliases to the wife, Fanny. The title-stripped
        # "John Vale" must not also become an identity key for her husband,
        # or the gate abstains exactly when the source names John.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        roster = {'JOHN VALE', 'FANNY VALE', 'BEN'}
        aliases = {'MRS. JOHN VALE': 'FANNY VALE'}
        husband_source = '“Let us go,” said John Vale. Ben waited.'
        self.assertEqual({0: 'JOHN VALE'}, get_attribution_tag_evidence(
            entry, husband_source, roster, aliases))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'BEN'}], source_text=husband_source,
            known_names=roster, speaker_aliases=aliases)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])
        self.assertEqual('JOHN VALE', report['findings'][0]['expected'])
        # The wife's own tag still resolves through the same alias.
        wife_source = '“Let us go,” said Mrs John Vale. Ben waited.'
        self.assertEqual({0: 'FANNY VALE'}, get_attribution_tag_evidence(
            entry, wife_source, roster, aliases))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'FANNY VALE'}], source_text=wife_source,
            known_names=roster, speaker_aliases=aliases)['passed'])

    def test_married_woman_title_prevents_same_words_label_join(self):
        # Both labels are established and share the same personal words, but a
        # married-woman title makes one of them the wife: neither can be
        # predicted from the other's tag (#2388 gate 2). The duplicate-label
        # join for a non-married title (MR. SHERLOCK HOLMES) stays.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        for roster, wife in (
            ({'JOHN VALE', 'MRS JOHN VALE', 'BEN'}, 'MRS JOHN VALE'),
            ({'JOHN VALE', 'MRS. JOHN VALE', 'BEN'}, 'MRS. JOHN VALE'),
        ):
            source = '“Let us go,” said John Vale. Ben waited.'
            with self.subTest(roster=roster, wife=wife):
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': wife}], source_text=source,
                    known_names=roster)
                self.assertFalse(report['passed'], report)
                self.assertEqual('speaker_contradicts_source_tag',
                                 report['findings'][0]['code'])
        # The reverse direction: the husband is not the wife named by the tag.
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOHN VALE'}],
            source_text='“Let us go,” said Mrs John Vale. Ben waited.',
            known_names={'JOHN VALE', 'MRS JOHN VALE', 'BEN'})
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])

    def test_same_words_distinct_labels_need_data_and_are_disclosed_joins(self):
        # Disclosed in Limits, no code change: these pairs have the same
        # personal words but may be different characters. Telling them apart
        # needs gender or relationship data the check does not have, so the
        # same-words join keeps them compatible. Each pair is pinned here in
        # both directions so a change to the rule fails a test (#2388 gate 2).
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        for roster, first_label, second_label, first_tag, second_tag in (
            ({'LADY BERTRAM', 'BERTRAM', 'BEN'},
             'LADY BERTRAM', 'BERTRAM', 'said Bertram.', 'said Lady Bertram.'),
            ({'DR JOHN VALE', 'JOHN VALE', 'BEN'},
             'DR JOHN VALE', 'JOHN VALE', 'said John Vale.', 'said Dr John Vale.'),
            ({'LADY MARY VALE', 'MARY VALE', 'BEN'},
             'LADY MARY VALE', 'MARY VALE', 'said Mary Vale.', 'said Lady Mary Vale.'),
            # LADY JOHN VALE here is the established spelling, not an alias.
            ({'LADY JOHN VALE', 'JOHN VALE', 'BEN'},
             'LADY JOHN VALE', 'JOHN VALE', 'said John Vale.', 'said Lady John Vale.'),
        ):
            for speaker, tag in ((first_label, first_tag), (second_label, second_tag)):
                source = f'“Let us go,” {tag} Ben waited.'
                with self.subTest(roster=roster, speaker=speaker, tag=tag):
                    self.assertTrue(validate_attribution(
                        entry, [{'n': 0, 'speaker': speaker}],
                        source_text=source, known_names=roster)['passed'])

    def test_married_woman_alias_stays_the_wife_without_the_husband_on_the_roster(self):
        # Decision 2's own rule (_MARRIED_WOMAN_TITLES) with no collision to
        # hide it: the husband is not on the roster, so only excluding the
        # title-stripped form keeps "said John Vale." from resolving to the
        # wife. Emptying _MARRIED_WOMAN_TITLES makes this case pass (#2388 gate 2).
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        roster = {'FANNY VALE', 'BEN'}
        aliases = {'MRS. JOHN VALE': 'FANNY VALE'}
        source = '“Let us go,” said John Vale. Ben waited.'
        self.assertEqual({0: 'JOHN VALE'}, get_attribution_tag_evidence(
            entry, source, roster, aliases))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'FANNY VALE'}], source_text=source,
            known_names=roster, speaker_aliases=aliases)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        self.assertEqual('JOHN VALE', report['findings'][0]['expected'])

    def test_lady_husband_alias_targets_the_wife_without_the_husband_on_the_roster(self):
        # Disclosed in Limits, no code change: "Lady" also precedes a woman's
        # own first name ("Lady Mary Vale"), so it is not a married-woman title.
        # With the husband absent from the roster, her alias still owns
        # "John Vale": the tag points at the wife and a wrong husband
        # prediction cannot be contradicted (#2388 gate 2).
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        roster = {'FANNY VALE', 'BEN'}
        aliases = {'LADY JOHN VALE': 'FANNY VALE'}
        source = '“Let us go,” said John Vale. Ben waited.'
        self.assertEqual({0: 'FANNY VALE'}, get_attribution_tag_evidence(
            entry, source, roster, aliases))
        self.assertFalse(validate_attribution(
            entry, [{'n': 0, 'speaker': 'BEN'}], source_text=source,
            known_names=roster, speaker_aliases=aliases)['passed'])
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'FANNY VALE'}], source_text=source,
            known_names=roster, speaker_aliases=aliases)['passed'])

    def test_tag_with_more_name_words_than_the_prediction_is_not_joined(self):
        # The prefix/suffix join is one-directional: an unestablished SHORTER
        # tag may join a prediction ("Miss Vale" -> LUCY VALE), but a tag that
        # carries more name words than the prediction is a different or more
        # specific label. Main contradicts every shape below; #2388 gate 3
        # found the head had started accepting them.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        roster = {'JOHN VALE', 'BEN'}
        for tag in (
            'said Frau John Vale.',
            'said Madame John Vale.',
            'said Mme John Vale.',
            'said Señora John Vale.',
            'said John Vale Junior.',
            'said Young John Vale.',
        ):
            source = f'“Let us go,” {tag} Ben waited.'
            with self.subTest(tag=tag):
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': 'JOHN VALE'}],
                    source_text=source, known_names=roster)
                self.assertFalse(report['passed'], report)
                self.assertEqual('speaker_contradicts_source_tag',
                                 report['findings'][0]['code'])
        # A first name plus surname against a bare predicted first name.
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOHN'}],
            source_text='“Let us go,” said John Vale. Ben waited.',
            known_names={'JOHN', 'JOHN SMITH', 'BEN'})
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        # "Lady" is a title, so this unrostered tag joins the same personal
        # words. That is the disclosed Lady join (Limits), pinned here.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOHN VALE'}],
            source_text='“Let us go,” said Lady John Vale. Ben waited.',
            known_names={'JOHN VALE', 'BEN'})['passed'])
        # The shorter-tag join is unchanged.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'LUCY VALE'}],
            source_text='“Let us go,” said Miss Vale. Ben waited.',
            known_names={'LUCY VALE', 'BEN'})['passed'])

    def test_longer_prediction_with_a_different_person_word_is_not_joined(self):
        # FINDING 1 (#2388 gate 5). Mirror of the longer-tag guard: an
        # unestablished "said John Vale." tag used to join a LONGER established
        # prediction carrying a generational word or a foreign address title.
        # Main before #2388 contradicted all 26 rows in the table below; current
        # main passes 15 of them (the 13 added shapes, plus the two decomposed
        # rows; SENORA and SIGNORA already contradicted on main). Variant V6
        # keeps the pre-#2388 verdict by refusing the join when the prediction's
        # extra words are those markers, at no measured PDNC cost. #2406 adds
        # the common short forms of both classes (jr/sr, II/III, the elder,
        # minor, master; doña, mademoiselle/mlle, fräulein) to the one list, and
        # adds rows for senora and signora, which were already listed.
        # The two decomposed rows pin that NFD input is refused; they do not
        # discriminate the NFC fold, because with the fold's NFC step removed
        # they still key to the plain dona/fraulein that are also listed. NFC
        # itself is pinned in test_speaker_identity by the kana and nukta
        # lookups; #2460's composed/decomposed DOÑA MARIA join keys the same
        # way without NFC, so that row does not pin it either.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        source = '“Let us go,” said John Vale. Ben waited.'
        for label in (
            'FRAU JOHN VALE',
            'MADAME JOHN VALE',
            'MME JOHN VALE',
            'SEÑORA JOHN VALE',
            'SENORA JOHN VALE',
            'SIGNORA JOHN VALE',
            'YOUNG JOHN VALE',
            'JOHN VALE JUNIOR',
            'JOHN VALE JR',
            'JOHN VALE SENIOR',
            'JOHN VALE SR',
            'OLD JOHN VALE',
            'LITTLE JOHN VALE',
            'JOHN VALE II',
            'JOHN VALE III',
            'JOHN VALE THE ELDER',
            'JOHN VALE MINOR',
            'MASTER JOHN VALE',
            'DOÑA JOHN VALE',
            'DONA JOHN VALE',
            'DON\u0303A JOHN VALE',
            'MADEMOISELLE JOHN VALE',
            'MLLE JOHN VALE',
            'FRÄULEIN JOHN VALE',
            'FRAULEIN JOHN VALE',
            'FRA\u0308ULEIN JOHN VALE',
        ):
            roster = {label, 'BEN'}
            with self.subTest(label=label):
                self.assertEqual({0: 'JOHN VALE'}, get_attribution_tag_evidence(
                    entry, source, roster))
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': label}],
                    source_text=source, known_names=roster)
                self.assertFalse(report['passed'], report)
                self.assertEqual('speaker_contradicts_source_tag',
                                 report['findings'][0]['code'])
        # The disclosed bare-name refusal (Limits) is pinned at the identity
        # join with explicit evidence, the same way the LADY row pins its
        # comparison: the tag form "Mary" resolves to the established "SR MARY"
        # label in get_attribution_tag_proofs before this check, so the explicit
        # "MARY" evidence is what reaches it. The prediction's extra "Sr" word
        # then refuses the join. This head refuses; current main passes.
        self.assertFalse(validate_attribution(
            entry, [{'n': 0, 'speaker': 'SR MARY'}],
            source_text='“Let us go,” said Mary. Ben waited.',
            known_names={'SR MARY', 'BEN'},
            tag_evidence={0: 'MARY'})['passed'])
        # The Spanish "Sr." = Señor abbreviation makes the same two-word
        # plain-name shape refuse: the tag carries "Juan Lopez", the prediction
        # adds "Sr". Pre-#2388 parity, 0 PDNC rows, and current main passes it.
        # The single-word "SR LOPEZ" against "said Lopez." still joins because
        # the tag resolves to the full roster label.
        spanish_source = '“Let us go,” said Juan Lopez. Ben waited.'
        spanish_roster = {'SR JUAN LOPEZ', 'BEN'}
        self.assertEqual({0: 'JUAN LOPEZ'}, get_attribution_tag_evidence(
            entry, spanish_source, spanish_roster))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'SR JUAN LOPEZ'}],
            source_text=spanish_source, known_names=spanish_roster)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'SR LOPEZ'}],
            source_text='“Let us go,” said Lopez. Ben waited.',
            known_names={'SR LOPEZ', 'BEN'})['passed'])
        # Variant M (the English married-woman title) is unchanged by V6.
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'MRS JOHN VALE'}],
            source_text=source, known_names={'MRS JOHN VALE', 'BEN'})
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        # A qualifying title that names the SAME person still joins: the
        # measured "MARQIS DE GRIERS" / "De Griers" shape keeps its evidence.
        self.assertEqual({0: 'DE GRIERS'}, get_attribution_tag_evidence(
            entry, '“Let us go,” said De Griers. Ben waited.',
            {'MARQIS DE GRIERS', 'BEN'}))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'MARQIS DE GRIERS'}],
            source_text='“Let us go,” said De Griers. Ben waited.',
            known_names={'MARQIS DE GRIERS', 'BEN'})['passed'])
        # The disclosed LADY row is unchanged: Lady is a title, so the
        # same-words join still applies (Limits). Explicit evidence pins the
        # comparison even though this head's title-stripped indexing already
        # resolves the tag to the full label.
        for evidence in ('JOHN VALE', 'LADY JOHN VALE'):
            with self.subTest(lady_evidence=evidence):
                self.assertTrue(validate_attribution(
                    entry, [{'n': 0, 'speaker': 'LADY JOHN VALE'}],
                    source_text=source, known_names={'LADY JOHN VALE', 'BEN'},
                    tag_evidence={0: evidence})['passed'])

    def test_tag_carrying_the_extra_person_word_still_joins(self):
        # The negative of the refusing table above: when the tag spells the
        # same word, the personal words are equal and the join is unchanged
        # (#2406). "Jr." keeps its period.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        for label, tag in (
            ('JOHN VALE JR', 'said John Vale Jr.'),
            ('JOHN VALE SR', 'said John Vale Sr.'),
            ('JOHN VALE II', 'said John Vale II.'),
            ('JOHN VALE III', 'said John Vale III.'),
            ('JOHN VALE ELDER', 'said John Vale Elder.'),
            ('JOHN VALE MINOR', 'said John Vale Minor.'),
            ('MASTER JOHN VALE', 'said Master John Vale.'),
            ('MARY VALE SR', 'said Mary Vale Sr.'),
            ('DOÑA MARIA', 'said Doña Maria.'),
            ('DONA MARIA', 'said Dona Maria.'),
            ('MADEMOISELLE ANNE', 'said Mademoiselle Anne.'),
            ('MLLE ANNE', 'said Mlle Anne.'),
            ('MLLE ANNE', 'said Mlle. Anne.'),
            ('FRÄULEIN ANNE', 'said Fräulein Anne.'),
            ('FRAULEIN ANNE', 'said Fraulein Anne.'),
            ('SEÑORA ANNE', 'said Señora Anne.'),
            ('SENORA ANNE', 'said Senora Anne.'),
            ('SIGNORA ANNE', 'said Signora Anne.'),
        ):
            source = f'“Let us go,” {tag} Ben waited.'
            roster = {label, 'BEN'}
            with self.subTest(label=label, tag=tag):
                self.assertEqual({0: label}, get_attribution_tag_evidence(
                    entry, source, roster))
                self.assertTrue(validate_attribution(
                    entry, [{'n': 0, 'speaker': label}],
                    source_text=source, known_names=roster)['passed'])
        # The composed prediction and the decomposed tag evidence are one
        # identity through the accent fold: both key to "dona" (#2378). Before
        # that fold the equality depended on the NFC step; without it the tag's
        # DON\u0303A keyed as "dona" while the prediction kept "doña". The word
        # list is not what decides this row. The decomposed refusing rows above
        # only pin that NFD input is refused.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'DOÑA MARIA'}],
            source_text='“Let us go,” said Doña Maria. Ben waited.',
            known_names={'DOÑA MARIA', 'BEN'},
            tag_evidence={0: 'DON\u0303A MARIA'})['passed'])
        # "Sister" is the spelled-out form of the "SR" abbreviation (#2406
        # L1): the tag strips the title and its evidence keeps the tag's own
        # spelling, but the join to the established "SR MARY" is restored.
        source = '“Let us go,” said Sister Mary. Ben waited.'
        roster = {'SR MARY', 'BEN'}
        self.assertEqual({0: 'SISTER MARY'},
                         get_attribution_tag_evidence(entry, source, roster))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'SR MARY'}],
            source_text=source, known_names=roster)['passed'])
        # The carry is the title position only (#2466). A trailing "Sr" is the
        # Senior suffix, a different person from the tag's Sister, and is
        # refused like "Jr"; the leading "SR" abbreviation still joins.
        source = '“Let us go,” said Sister Mary Vale. Ben waited.'
        for label, joins in (('SR MARY VALE', True), ('MARY VALE', True),
                             ('MARY VALE SR', False), ('MARY VALE JR', False)):
            roster = {label, 'BEN'}
            with self.subTest(sister_label=label):
                self.assertEqual({0: 'SISTER MARY VALE'},
                                 get_attribution_tag_evidence(entry, source, roster))
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': label}],
                    source_text=source, known_names=roster)
                self.assertIs(joins, report['passed'], report)
                if not joins:
                    self.assertEqual('speaker_contradicts_source_tag',
                                     report['findings'][0]['code'])
        # The same rule with a one-word name: "SR VALE" joins the tag's
        # "Sister Vale", and the trailing Senior suffix "VALE SR" does not.
        source = '“Let us go,” said Sister Vale. Ben waited.'
        for label, joins in (('SR VALE', True), ('VALE SR', False)):
            roster = {label, 'BEN'}
            with self.subTest(short_sister_label=label):
                self.assertEqual({0: 'SISTER VALE'},
                                 get_attribution_tag_evidence(entry, source, roster))
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': label}],
                    source_text=source, known_names=roster)
                self.assertIs(joins, report['passed'], report)
        # "the Elder" cannot reach the join: the tag matcher rejects the
        # lowercase "the" in the name, so the tag abstains instead. The verdict
        # is still a pass, and "JOHN VALE ELDER" above covers the word itself.
        source = '“Let us go,” said John Vale the Elder. Ben waited.'
        roster = {'JOHN VALE THE ELDER', 'BEN'}
        self.assertEqual({}, get_attribution_tag_evidence(entry, source, roster))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOHN VALE THE ELDER'}],
            source_text=source, known_names=roster)['passed'])

    def test_tag_join_answers_with_main_key_for_both_fold_spellings(self):
        # L1 `pq_tag_join_folded`: the tag is looked up through the same ordered
        # index as the canonical sets, so an accented tag answers its own
        # main-key spelling (JOSÉ), not the folded group's first label.
        entry = [{'type': 'SPOKEN', 'text': 'Hello.'}]
        roster = {'JOSÉ', 'JOSE', 'BOB'}
        self.assertEqual({0: 'JOSÉ'}, get_attribution_tag_evidence(
            entry, '“Hello.” said José.', roster))
        self.assertEqual({0: 'JOSE'}, get_attribution_tag_evidence(
            entry, '“Hello.” said Jose.', roster))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOSÉ'}],
            source_text='“Hello.” said José.', known_names=roster)['passed'])
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'BOB'}],
            source_text='“Hello.” said José.', known_names=roster)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])

    def test_nfc_alone_joins_composed_and_decomposed_kana(self):
        # r6 N8: NFC is the only step that joins ガ and カ+゙; the #2378 accent
        # fold touches only Latin/Greek/Cyrillic. Removing NFC fails this
        # module, which the decomposed Latin rows alone could not do.
        from speaker_identity import get_speaker_identity_key
        self.assertEqual(get_speaker_identity_key('ガ'),
                         get_speaker_identity_key('カ\u3099'))

    def test_non_manner_ly_word_fills_the_adverb_slot(self):
        # _TAG_ADVERB accepts any lowercase -ly word ("Anna family said.").
        # Kept as a disclosed limit: on PDNC it produced no false flag, and a
        # noun list would be a second guess (#2388 gate 3 nit). Pinned so a
        # narrower rule is a deliberate change.
        self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'Let us go,'}],
            '“Let us go,” Anna family said. Ben waited.',
            {'ANNA', 'BEN'}))

    def test_lady_husband_name_alias_does_not_claim_the_husbands_name(self):
        # "Lady John Vale" is John's wife, the same convention decision 2 fixed
        # for "Mrs. John Vale". Her title-stripped JOHN VALE must not become an
        # identity key for her husband.
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        roster = {'JOHN VALE', 'FANNY VALE', 'BEN'}
        aliases = {'LADY JOHN VALE': 'FANNY VALE'}
        husband_source = '“Let us go,” said John Vale. Ben waited.'
        self.assertEqual({0: 'JOHN VALE'}, get_attribution_tag_evidence(
            entry, husband_source, roster, aliases))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'BEN'}], source_text=husband_source,
            known_names=roster, speaker_aliases=aliases)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])
        self.assertEqual('JOHN VALE', report['findings'][0]['expected'])
        # A Lady bearing her own first name keeps the stripped form when no
        # other established character owns "Mary Vale".
        self.assertEqual({0: 'LADY MARY VALE'}, get_attribution_tag_evidence(
            entry, '“Let us go,” said Mary Vale. Ben waited.',
            {'LADY MARY VALE', 'BEN'}))
        # The wife's own tag still resolves through the alias.
        self.assertEqual({0: 'FANNY VALE'}, get_attribution_tag_evidence(
            entry, '“Let us go,” said Lady John Vale. Ben waited.',
            roster, aliases))

    def test_alias_chain_through_the_fold_accepts_mains_correct_answer(self):
        # F2 (#2464 r4): main's index resolved the accepted legacy chain
        # {"JOSE": "JOSÉ", "JOSÉ": "BOB"} to BOB for either spelling. The one
        # main-key-first order keeps that, so the gate does not refuse an
        # answer main accepted.
        entry = [{'type': 'SPOKEN', 'text': 'Hello there.'}]
        source = '\u201cHello there.\u201d Bob said. JOSE waved.'
        roster = {'JOSE', 'JOS\u00c9', 'BOB'}
        aliases = {'JOSE': 'JOS\u00c9', 'JOS\u00c9': 'BOB'}
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOSE'}], source_text=source,
            known_names=roster, speaker_aliases=aliases)['passed'])

    def test_folded_alias_evidence_and_answer_lookup_keep_exact_personal_names(self):
        # #2509: the tag `Mr. Jose` proves the established JOSE even when
        # `MR. JOSÉ` aliases to ANNA, and the same spelling as an answer must
        # follow that exact personal evidence instead of the fold-only alias.
        entry = [{'type': 'SPOKEN', 'text': 'Yes,'}]
        source = '“Yes,” said Mr. Jose.'
        roster = {'JOSE', 'ANNA', 'MR. JOSÉ'}
        aliases = {'MR. JOSÉ': 'ANNA'}
        self.assertEqual({0: 'JOSE'}, get_attribution_tag_evidence(
            entry, source, roster, aliases))
        for answer in ('MR. JOSE', 'JOSE'):
            with self.subTest(answer=answer):
                self.assertTrue(validate_attribution(
                    entry, [{'n': 0, 'speaker': answer}], source_text=source,
                    known_names=roster, speaker_aliases=aliases)['passed'])
        for answer in ('ANNA', 'MR. JOSÉ'):
            with self.subTest(answer=answer):
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': answer}], source_text=source,
                    known_names=roster, speaker_aliases=aliases)
                self.assertFalse(report['passed'], report)
                self.assertEqual('speaker_contradicts_source_tag',
                                 report['findings'][0]['code'])
                self.assertEqual('JOSE', report['findings'][0]['expected'])
        # A fold-only alias must not supply an undotted tag's evidence when
        # main's key finds only the alias's bare form; the source spelling is
        # kept, exactly as on main. The exact unaccented spelling still follows
        # the saved alias, and an exact dotted alias target is unchanged.
        copied_roster = {'ANNA', 'MR. JOSE'}
        copied_aliases = {'MR. JOSE': 'ANNA'}
        # Neither spelling is a whole roster label. Give each an undotted
        # mention before testing the alias and accent rules below.
        for spelling in ('José', 'Jose'):
            self.assertEqual({}, get_attribution_tag_evidence(
                entry, f'“Yes,” said {spelling}.', copied_roster, copied_aliases))
        accented_source = 'José waited. “Yes,” said José.'
        self.assertEqual({0: 'JOSÉ'}, get_attribution_tag_evidence(
            entry, accented_source, copied_roster, copied_aliases))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'ANNA'}],
            source_text=accented_source, known_names=copied_roster,
            speaker_aliases=copied_aliases)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOSÉ'}],
            source_text=accented_source, known_names=copied_roster,
            speaker_aliases=copied_aliases)['passed'])
        plain_source = 'Jose waited. “Yes,” said Jose.'
        self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
            entry, plain_source, copied_roster, copied_aliases))
        exact_roster = {'ANNA', 'JOSE', 'MS. JOSE'}
        exact_aliases = {'MS. JOSE': 'ANNA'}
        exact_source = '“Yes,” said Ms. Jose.'
        self.assertEqual({0: 'ANNA'}, get_attribution_tag_evidence(
            entry, exact_source, exact_roster, exact_aliases))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'ANNA'}], source_text=exact_source,
            known_names=exact_roster, speaker_aliases=exact_aliases)['passed'])
        # The #2464 unique cast fallback still supplies a fold-only speaker.
        self.assertEqual({0: 'JOSE'}, get_attribution_tag_evidence(
            entry, accented_source, {'JOSE'}))
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOSÉ'}],
            source_text=accented_source, known_names={'JOSE'})['passed'])

    def test_roster_holding_both_fold_spellings_keeps_mains_tag_proof(self):
        # F1 (#2464 r4): with both JOSÉ and JOSE on the roster, the tag "Jose"
        # resolves by main's key first, so main's contradiction proof is kept
        # instead of the tag join abstaining.
        #
        # #2464 A2: once the roster establishes BOTH spellings as different
        # characters, the exact tag spelling is authoritative. JOSÉ is the
        # other established identity here, so the fold can no longer accept
        # it against the tag's JOSE (main refused it too); a roster with only
        # JOSE keeps the fold fallback, pinned in the accent-evidence test
        # below.
        entry = [{'type': 'SPOKEN', 'text': 'Hello there.'}]
        source = '\u201cHello there.\u201d Jose said. Jose waved. Jose sat.'
        roster = {'JOS\u00c9', 'JOSE', 'BOB'}
        self.assertEqual({0: 'JOSE'},
                         get_attribution_tag_evidence(entry, source, roster))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'BOB'}], source_text=source,
            known_names=roster)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        self.assertEqual('JOSE', report['findings'][0]['expected'])
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOS\u00c9'}], source_text=source,
            known_names=roster)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag',
                         report['findings'][0]['code'])
        self.assertEqual('JOSE', report['findings'][0]['expected'])

    def test_title_stripping_preserves_separate_accented_roster_identities(self):
        cases = (
            ("Mr. José", "MR. JOSÉ", "JOSE", False),
            ("José", "JOSÉ", "MR. JOSE", False),
            ("Mr. Jose", "MR. JOSE", "JOSE", True),
        )
        for tag, expected, speaker, passes in cases:
            with self.subTest(tag=tag, speaker=speaker):
                source = f'“Yes,” said {tag}.'
                entries = [{"type": "SPOKEN", "text": "Yes,"}]
                roster = {expected, speaker}
                self.assertEqual({0: expected}, get_attribution_tag_evidence(
                    entries, source, roster))
                report = validate_attribution(entries, [{"n": 0, "speaker": speaker}],
                                              source_text=source, known_names=roster)
                self.assertEqual(passes, report["passed"])
                self.assertEqual(
                    [] if passes else ["speaker_contradicts_source_tag"],
                    [finding["code"] for finding in report["findings"]])

    def test_exact_accent_tag_evidence_rejects_the_other_established_spelling(self):
        # #2464 A2 (Sol gate 4, high): the source writes the exact accent, so
        # the tag names one established identity and the answer names another.
        # The fold joins their keys, but it must not override exact evidence.
        # Both directions of the pair are checked, plus the cases that must
        # keep working: ordinary case normalization, an explicit compatible
        # alias, and the fold fallback when the roster establishes only one of
        # the two spellings.
        entry = [{'type': 'SPOKEN', 'text': 'Yes,'}]
        roster = {'JOSE', 'JOS\u00c9', 'BOB'}
        accented = '\u201cYes,\u201d said Jos\u00e9.'
        plain = '\u201cYes,\u201d said Jose.'
        self.assertEqual({0: 'JOS\u00c9'},
                         get_attribution_tag_evidence(entry, accented, roster))
        self.assertEqual({0: 'JOSE'},
                         get_attribution_tag_evidence(entry, plain, roster))
        for source, expected, wrong, right in (
            (accented, 'JOS\u00c9', 'JOSE', 'JOS\u00c9'),
            (plain, 'JOSE', 'JOS\u00c9', 'JOSE'),
        ):
            with self.subTest(source=source):
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': wrong}], source_text=source,
                    known_names=roster)
                self.assertFalse(report['passed'], report)
                self.assertEqual('speaker_contradicts_source_tag',
                                 report['findings'][0]['code'])
                self.assertEqual(expected, report['findings'][0]['expected'])
                self.assertTrue(validate_attribution(
                    entry, [{'n': 0, 'speaker': right}], source_text=source,
                    known_names=roster)['passed'])
        # Ordinary spelling normalization is not the accent fold: a case
        # variant of the tag's own spelling is the same established identity,
        # while a case variant of the other spelling still contradicts.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'jos\u00e9'}], source_text=accented,
            known_names=roster)['passed'])
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'Jose'}], source_text=plain,
            known_names=roster)['passed'])
        self.assertFalse(validate_attribution(
            entry, [{'n': 0, 'speaker': 'Jose'}], source_text=accented,
            known_names=roster)['passed'])
        # An explicit compatible alias is a human decision, so the two
        # spellings are one character and the answer is not a contradiction.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'JOSE'}], source_text=accented,
            known_names=roster, speaker_aliases={'JOSE': 'JOS\u00c9'})['passed'])
        # The unique fallback: with only one of the two spellings
        # established, an accent variant of it is the same character.
        for only, source in (({'JOSE'}, accented), ({'JOS\u00c9'}, plain)):
            with self.subTest(only=only, source=source):
                other = ({'JOS\u00c9'} if only == {'JOSE'} else {'JOSE'}).pop()
                self.assertTrue(validate_attribution(
                    entry, [{'n': 0, 'speaker': other}], source_text=source,
                    known_names=only)['passed'])

    def test_alias_chains_follow_to_the_final_label_and_cycles_terminate(self):
        import pass_quality as pq
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        source = '“Let us go,” said Miss Vale. Ben waited.'
        # A -> B -> C: the tag resolves to the final label, not the middle hop.
        self.assertEqual({0: 'MARY VALE'}, get_attribution_tag_evidence(
            entry, source, {'MARY VALE', 'BEN'},
            {'Miss Vale': 'Mistress Vale', 'Mistress Vale': 'MARY VALE'}))
        # A cycle stops instead of recursing forever.
        cycle = {'Miss Vale': 'Mary Vale', 'Mary Vale': 'Miss Vale'}
        self.assertIn(pq._resolve_alias_canonical('Miss Vale', cycle),
                      {'Miss Vale', 'Mary Vale'})

    def test_caller_supplied_tag_evidence_is_canonicalised(self):
        # A caller may supply the raw tag label instead of the proof's
        # canonical label; the alias must be resolved before comparing.
        aliases = {'AUNT VALE': 'MARY VALE'}
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'MARY VALE'}],
            source_text='“Let us go,” said Mary Vale. Ben waited.',
            known_names={'MARY VALE', 'BEN'},
            tag_evidence={0: 'AUNT VALE'},
            speaker_aliases=aliases)
        self.assertTrue(report['passed'], report)

    def test_unestablished_title_surname_abstains_against_a_first_name(self):
        # A predicted bare first name cannot be compared with a title+surname
        # that is not on the roster: they may or may not be the same person, so
        # no contradiction is emitted (the #2388 new-false-flag fix).
        source = '“It has been a very agreeable day,” said Miss Bennet to Elizabeth.'
        entry = [{'type': 'SPOKEN', 'text': 'It has been a very agreeable day,'}]
        self.assertEqual({0: 'MISS BENNET'}, get_attribution_tag_evidence(
            entry, source, {'JANE', 'ELIZABETH'}))
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'JANE'}], source_text=source,
            known_names={'JANE', 'ELIZABETH'})
        self.assertTrue(report['passed'], report)

    def test_unnamed_sibling_join_discloses_silenced_wrong_sibling(self):
        # FINDING 1 (#2388 rev1 blocker). The unnamed-sibling join is KEPT (it
        # removes 630 false flags on the measured recording) at the disclosed
        # cost of silencing real contradictions it cannot see. An UNESTABLISHED
        # title+surname tag ("said Miss Steele") cannot name which sibling
        # speaks, so a wrong-sibling prediction is NOT contradicted. On the
        # measured recording this silences 2 real catches (gold ANNE STEELE,
        # model named LUCY STEELE, tag "said Miss Steele"). The trade-off is
        # disclosed in the PR body and pinned here.
        source = '“Let us go,” said Miss Steele. Ben waited.'
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        siblings = {'ANNE STEELE', 'LUCY STEELE', 'BEN'}
        # The tag evidence is the unnamed sibling label itself...
        self.assertEqual({0: 'MISS STEELE'},
                         get_attribution_tag_evidence(entry, source, siblings))
        # ...and a model that named the wrong sibling is not contradicted.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'LUCY STEELE'}], source_text=source,
            known_names=siblings)['passed'])
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'ANNE STEELE'}], source_text=source,
            known_names=siblings)['passed'])
        # But the trade-off is bounded: an ESTABLISHED sibling tag label still
        # contradicts the other sibling, and a spelled-out first name + surname
        # that differs is not silenced (see test_unnamed_sibling_negative...).
        established = {'ANNE STEELE', 'LUCY STEELE', 'MISS STEELE', 'BEN'}
        self.assertFalse(validate_attribution(
            entry, [{'n': 0, 'speaker': 'LUCY STEELE'}], source_text=source,
            known_names=established)['passed'])

    def test_unnamed_sibling_negative_case_contradicts(self):
        # FINDING 5 (#2388 rev1). Pin the sibling NEGATIVE case: an
        # implementation that joins EVERY unestablished surname match would
        # silence this. An unestablished tag that spells a different first name
        # + surname names a different sibling and still contradicts; only a
        # shorter title+surname / bare-surname tag joins (finding 1).
        entry = [{'type': 'SPOKEN', 'text': 'Let us go,'}]
        source = '“Let us go,” said Anne Vale. Ben waited.'
        # Sibling spelled out, NOT on the roster, model names the other sibling.
        roster = {'LUCY VALE', 'BEN'}
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'LUCY VALE'}], source_text=source,
            known_names=roster)
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])
        # And with the sibling also established.
        report = validate_attribution(
            entry, [{'n': 0, 'speaker': 'LUCY VALE'}], source_text=source,
            known_names={'LUCY VALE', 'ANNE VALE', 'BEN'})
        self.assertFalse(report['passed'], report)
        self.assertEqual('speaker_contradicts_source_tag', report['findings'][0]['code'])
        # Same result for a bare-surname-only comparison is NOT this case: an
        # unnamed "said Miss Vale" sibling tag is the finding-1 trade-off, not
        # the sibling negative; that is pinned separately.
        self.assertTrue(validate_attribution(
            entry, [{'n': 0, 'speaker': 'LUCY VALE'}],
            source_text='“Let us go,” said Miss Vale. Ben waited.',
            known_names={'LUCY VALE', 'BEN'})['passed'])
