"""Ordered transcript evidence retains source, ambiguity and authored repeats."""
import json
import sys
import time
import unicodedata
import unittest
from decimal import Decimal
from unittest.mock import patch

from hypothesis import assume, example, given, settings, strategies as st

import speech_verification_compare as comparison_module
from speech_verification_compare import (get_speech_comparison, get_material_regions,
    get_corroborated_regions, SpeechComparisonUnavailable, MAX_TEXT, MAX_TOKENS,
    MAX_CELLS, MAX_BLOCKS)
from speech_text import get_speech_normalization
from tests import hypothesis_profile


class SpeechVerificationComparisonTests(unittest.TestCase):
    def test_exact_comparison_normalizes_only_comparison_typography(self):
        source="Jose\u0301 said, ‘I can’t leave.’"
        result=get_speech_comparison(source,"JOSÉ said I can't leave")
        self.assertEqual('no_transcript_difference',result['status'])
        self.assertEqual([],result['differences'])
        self.assertEqual("Jose\u0301 said, ‘I can’t leave.’",source)
        self.assertEqual(result['expected_words'],result['matched_words'])

    def test_equal_counts_do_not_hide_missing_and_extra_words(self):
        result=get_speech_comparison('alpha beta gamma delta epsilon zeta',
                                     'alpha beta beta gamma delta zeta')
        self.assertEqual(result['expected_words'],result['observed_words'])
        self.assertEqual('review',result['status'])
        self.assertGreater(result['unmatched_expected'],0)
        self.assertGreater(result['unmatched_observed'],0)
        self.assertTrue(any(block['kind']=='insert' for block in result['differences']))
        self.assertTrue(any(block['kind']=='delete' for block in result['differences']))

    def test_authored_repetition_permits_only_its_actual_multiplicity(self):
        source='Please go now. Please go now.'
        exact=get_speech_comparison(source,source)
        extra=get_speech_comparison(source,source+' Please go now.')
        self.assertEqual([],exact['differences'])
        self.assertEqual(3,extra['unmatched_observed'])
        self.assertTrue(any(block['transcript_repetition'] for block in extra['differences']))

    def test_spelling_similarity_does_not_erase_negation_or_names(self):
        for source,heard in [('The door is locked.','The door is unlocked.'),
                             ('Louis greeted Louis.','Louie greeted Louie.')]:
            with self.subTest(source=source):
                result=get_speech_comparison(source,heard)
                self.assertEqual('review',result['status'])
                self.assertGreater(result['unmatched_expected'],0)
                self.assertEqual([],get_material_regions(result))

    def test_numeric_regions_remain_ambiguous_and_changed_values_are_not_forgiven(self):
        cases=[('25','twenty five'),('2024','twenty twenty four'),('007','seven'),
               ('1.05','one point five'),('21st','twenty first'),('25','26')]
        for source,heard in cases:
            with self.subTest(source=source):
                result=get_speech_comparison('We carefully read the value '+source,
                                            'We carefully read the value '+heard)
                self.assertEqual('review',result['status'])
                self.assertTrue(any('numeric_normalization' in b['ambiguity'] for b in result['differences']))
                self.assertEqual([],get_material_regions(result))

    def test_pronunciation_ambiguity_does_not_hide_an_unrelated_omission(self):
        source='LOO ee greeted the quiet guide beside the garden gate.'
        result=get_speech_comparison(source,'Louis greeted the quiet guide.',
                                    ambiguous_expected_tokens=['loo','ee'])
        self.assertTrue(any('pronunciation_projection' in b['ambiguity'] for b in result['differences']))
        material=get_material_regions(result)
        self.assertEqual(1,len(material))
        self.assertEqual(['beside','the','garden','gate'],material[0]['expected_tokens'])

    def test_empty_transcript_never_becomes_confirmed_lexical_loss(self):
        result=get_speech_comparison('The calm guide quietly closed the garden gate.','')
        self.assertTrue(result['empty_transcript'])
        self.assertEqual('review',result['status'])
        self.assertEqual([],get_material_regions(result))

    def test_adjacent_pronunciation_and_numeric_uncertainty_preserves_missing_tail(self):
        for protected,regions in [('LOO ee',[(3,5)]),('twenty five',[])]:
            with self.subTest(protected=protected):
                source='The guide thanked '+protected+' beneath the quiet garden gate today.'
                result=get_speech_comparison(source,'The guide thanked.',ambiguous_expected_regions=regions)
                self.assertEqual(1,len(result['differences']))
                self.assertEqual(3,result['differences'][0]['expected_from'])
                material=get_material_regions(result)
                self.assertEqual(1,len(material))
                self.assertEqual(['beneath','the','quiet','garden','gate','today'],material[0]['expected_tokens'])
                self.assertEqual(5,material[0]['expected_from'])
                self.assertEqual(material,get_corroborated_regions(result,result))

    def test_concordance_requires_same_expected_projection_and_region(self):
        source='The calm guide quietly closed the garden gate before leaving.'
        primary=get_speech_comparison(source,'The calm guide quietly closed the garden gate.')
        self.assertEqual([],get_material_regions(primary))
        primary=get_speech_comparison(source,'The calm guide quietly closed.')
        confirmation=get_speech_comparison(source,'The calm guide quietly closed.')
        other=get_speech_comparison(source,'quietly closed the garden gate before leaving.')
        self.assertTrue(get_corroborated_regions(primary,confirmation))
        self.assertEqual([],get_corroborated_regions(primary,other))
        with self.assertRaisesRegex(ValueError,'changed'):
            get_corroborated_regions(primary,get_speech_comparison('Different actual speech.','Different actual speech.'))

    def test_short_lines_have_no_ratio_material_verdict(self):
        result=get_speech_comparison('Go now.','Go now. Go now. Go now.')
        self.assertEqual('review',result['status'])
        self.assertTrue(result['differences'][0]['transcript_repetition'])
        self.assertEqual([],get_material_regions(result))

    def test_shared_respelling_replacements_remain_review_evidence(self):
        source='Louis Louis Louis Louis Louis Louis.'
        comparison=get_speech_comparison(source,'Louie Louie Louie Louie Louie Louie.')
        self.assertEqual('review',comparison['status'])
        self.assertEqual([],get_corroborated_regions(comparison,comparison))
        ordinal=get_speech_comparison('We heard fifteenth fifteenth fifteenth on the recording.',
                                     'We heard next next next on the recording.')
        self.assertIn('numeric_normalization',ordinal['differences'][0]['ambiguity'])

    def test_extra_passage_corroborates_only_exact_shared_ordered_subregions(self):
        source='Louis greeted Louis beside the quiet garden gate.'
        primary=get_speech_comparison(source,source+' '+source)
        confirmation=get_speech_comparison(source,(source+' '+source).replace('Louis','Louie'))
        regions=get_corroborated_regions(primary,confirmation)
        self.assertEqual(1,len(regions))
        self.assertEqual([['beside','the','quiet','garden','gate']],regions[0]['exact_shared_extra_regions'])
        unrelated=get_speech_comparison(source,source+' Louie found Louie under a distant bridge.')
        self.assertEqual([],get_corroborated_regions(primary,unrelated))
        authored=get_speech_comparison(source+' '+source,(source+' '+source).replace('Louis','Louie'))
        self.assertEqual([],get_material_regions(authored))

    def test_resource_caps_refuse_whole_comparison_without_prefix_pass(self):
        cases=[('x'*20001,'x'),('a '*2049,'a'),('a '*1024,'a '*1024),('', 'heard'),
               ('bad\ud800','bad'),('\u0301text','text')]
        for source,heard in cases:
            with self.subTest(length=len(source)),self.assertRaises(SpeechComparisonUnavailable):
                get_speech_comparison(source,heard)
        result=get_speech_comparison('a '*1023,'a '*1023)
        self.assertEqual('no_transcript_difference',result['status'])
        self.assertEqual(MAX_TOKENS,get_speech_comparison('a '*MAX_TOKENS,'')['expected_words'])
        for bad in ('่ไทย','क ्ष','َبيت','ש ׁ','1ִ','xि','กَ','ב่','دि','word\u0301','x\u20dd','\ufe0f',
                    'ก่้','ก่่','กาิ','เกาุ','กีุ','กืุ','กัิ','काि','कि्','अि','अ्','आु','ॠा','ॲि',
                    'قَُ','بَْ','אׁ','אׂ','שׁׂ','שׁׁ','בּֿ','בַַ',
                    'ب\u0656','א\u0591','தமிழ்'):
            for pair in ((bad,'word'),('word',bad)):
                with self.subTest(pair=pair),self.assertRaisesRegex(
                        SpeechComparisonUnavailable,'unsupported_combining_notation'):
                    get_speech_comparison(*pair)

    def test_reference_scoring_keeps_marked_words_and_allows_unpointed_transcripts(self):
        from persona_ref_check import score_reference_transcript

        for written, heard in [
                ('วันนี้ ฟ้าใส','วันนี้ ฟ้าใส'), ('हिन्दी भाषा','हिन्दी भाषा'), ('अँ क्रांति','अँ क्रांति'),
                ('अं आँ','अं आँ'), ('เก่งขึ้น กี้','เก่งขึ้น กี้'),
                ('قِطٌّ صَغِيرٌ','قط صغير'), ('שָׁלוֹם עוֹלָם','שלום עולם'),
                ('كَتَبَ يَوْمًا','كَتب يوْمًا'), ('שָׁלוֹם עוֹלָם','שׁלום עוֹלם'),
                ('مُدَرِّس كِتَاب','مدرّس كتاب'), ('שָּׁם בַּיִת','שׁם בית'),
                ('كَتَبَ كتب','كتب كَتَبَ'), ('שָׁם שם','שם שָׁם'),
                ('לִַם שָׁם','לִם שׁם'), ('كَتب كتِب','كتُب كَتب')]:
            for source, transcript in ((written,heard),(heard,written)):
                with self.subTest(source=source,transcript=transcript):
                    result=get_speech_comparison(source,transcript)
                    self.assertEqual('no_transcript_difference',result['status'])
                    self.assertEqual(2,result['matched_words'])
                    self.assertEqual(1.0,score_reference_transcript(source,transcript)['score'])
                    self.assertLess(score_reference_transcript(source,'other words')['score'],.8)
                    if source!=transcript:
                        self.assertNotEqual(result['expected_sha256'],result['transcript_sha256'])

    def test_tone_and_vowel_changes_are_not_boundary_changes(self):
        from persona_ref_check import score_reference_transcript

        for source, heard in [('ป่า','ป้า'),('दिन','दीन'),('कल','काल'),('कला','क्ला'),
                              ('كَتَبَ','كُتِبَ'),('שָׂם','שָׁם'),('שָׁם','שֵׁם'),
                              ('בּ','בֿ'),('كُتب','كَتب'),('كتبَ','كتبُ')]:
            with self.subTest(source=source):
                block,=get_speech_comparison(source,heard)['differences']
                self.assertEqual([source],block['expected_tokens'])
                self.assertEqual([heard],block['observed_tokens'])
                self.assertNotIn('word_boundary_normalization',block['ambiguity'])
                self.assertNotIn('numeric_normalization',block['ambiguity'])
                self.assertEqual(0.0,score_reference_transcript(source,transcript=heard)['score'])
        self.assertEqual(1,score_reference_transcript('كَتَبَ كُتِبَ','كُتِبَ')['matched_words'])

    def test_partial_points_preserve_the_positions_of_other_differences(self):
        from persona_ref_check import score_reference_transcript

        source='مَرْحَبًا كَتَبَ قَلَم שָׁלוֹם שָׂם'
        heard='مرحبا كُتب قلم שׁלום שׁם'
        for expected, transcript in ((source,heard),(heard,source)):
            result=get_speech_comparison(expected,transcript)
            self.assertEqual(3,result['matched_words'])
            self.assertEqual([('replace',1,1),('replace',4,4)],[
                (b['kind'],b['expected_from'],b['observed_from']) for b in result['differences']])
            self.assertEqual(.6,score_reference_transcript(expected,transcript)['score'])
        line='كَتَبَ قَلَم שָׁלוֹם'
        for transcript,kind in [('كتب extra قلم שלום','insert'),('كتب שלום','delete'),
                                ('كتب other שלום','replace')]:
            block,=get_speech_comparison(line,transcript)['differences']
            self.assertEqual((kind,1,1),(block['kind'],block['expected_from'],block['observed_from']))
        self.assertEqual(1,score_reference_transcript('كَتَبَ كُتِبَ','كُتب')['matched_words'])
        repeated=get_speech_comparison('كتب كَتب كتب كَتب كتب','كتب كُتب كتب كُتب كتب')
        self.assertEqual(3,repeated['matched_words'])
        self.assertEqual([(1,2,1,2),(3,4,3,4)],[
            (b['expected_from'],b['expected_to'],b['observed_from'],b['observed_to'])
            for b in repeated['differences']])

    def test_marked_repeats_keep_the_best_compatible_occurrences(self):
        from persona_ref_check import score_reference_transcript

        for source, transcript, omitted in [
                ('قبل كتب كَتَبَ كُتِبَ بعد','قبل كَتَبَ كُتِبَ بعد','كتب'),
                ('לפני שם שָׁם שָׂם אחרי','לפני שָׁם שָׂם אחרי','שם'),
                ('قبل كتب كَتَبَ كُتِبَ بعد','قبل كَتب كُتب بعد','كتب'),
                ('לפני שם שָׁם שָׂם אחרי','לפני שׁם שׂם אחרי','שם'),
                ('قبل كَتَبَ كتب كُتِبَ بعد','قبل كَتب كُتب بعد','كتب'),
                ('قبل كَتَبَ كُتِبَ كتب بعد','قبل كَتب كُتب بعد','كتب')]:
            for expected, heard, kind in ((source,transcript,'delete'),(transcript,source,'insert')):
                with self.subTest(expected=expected,heard=heard):
                    block,=get_speech_comparison(expected,heard)['differences']
                    self.assertEqual(kind,block['kind'])
                    self.assertEqual(omitted,block['expected'] or block['observed'])
                    score=score_reference_transcript(expected,heard)
                    self.assertEqual((.8889,4,1),(score['score'],score['matched_words'],score['differences']))
        for source,transcript,omitted in [
                ('كَتَبَ كَتب','كَتب','كَتَبَ'),('كَتب كَتَبَ','كَتب','كَتَبَ'),
                ('كَتب كُتب','كُتِبَ','كَتب'),('كَتب كُتب','كَتَبَ','كُتب'),
                ('كتَب كَتِب','كَتب','كتَب'),
                ('كتب كَتب قلم','كَتب كتب','قلم')]:
            block,=get_speech_comparison(source,transcript)['differences']
            self.assertEqual(omitted,block['expected'])
        repeated=['كَتب','كَتب','كَتب']
        self.assertEqual([('equal',0,2,0,2),('delete',2,3,2,2)],
                         list(comparison_module.get_speech_token_opcodes(repeated,repeated[:2])))

    def test_marked_matches_keep_gaps_separate_from_other_changes(self):
        source='extra قبل كتب كَتَبَ كُتِبَ بعد old end'
        transcript='قبل كَتب كُتب بعد new end more'
        expected=[('delete',0,1,0,0),('delete',2,3,1,1),('replace',6,7,4,5),('insert',8,8,6,7)]
        for a,b,changes in [(source,transcript,expected),(transcript,source,[
                ('insert',0,0,0,1),('insert',1,1,2,3),('replace',4,5,6,7),('delete',6,7,8,8)])]:
            result=get_speech_comparison(a,b)
            self.assertEqual(5,result['matched_words'])
            self.assertEqual(changes,[
                (d['kind'],d['expected_from'],d['expected_to'],d['observed_from'],d['observed_to'])
                for d in result['differences']])

    def test_reference_selection_prefers_omission_over_conflicting_vowels(self):
        from pathlib import Path
        import persona_ref_check as refs

        omission,conflict=Path('omission.wav'),Path('conflict.wav')
        clips={conflict:'قبل كتب كُتب كُتِبَ بعد',omission:'قبل كَتَبَ كُتِبَ بعد'}
        with patch.object(refs,'get_reference_runtime',return_value=({'available':True},'ar')), \
                patch.object(refs,'trim_reference_clip',return_value=False), \
                patch.object(refs,'transcribe_reference_clip',side_effect=lambda path,*_: clips[path]):
            winner,best,reports=refs.trim_and_select_best_reference_take(
                clips,'قبل كتب كَتَبَ كُتِبَ بعد',Path('.'),language='ar')
        self.assertEqual(omission,winner)
        self.assertEqual('ok',best['status'])
        self.assertEqual([.8,.8889],[r['score'] for r in reports])

    def test_too_many_difference_blocks_is_unavailable_not_partial_evidence(self):
        source=' '.join('anchor'+str(i)+' apple' for i in range(40))
        heard=' '.join('anchor'+str(i)+' pear' for i in range(40))
        with self.assertRaisesRegex(SpeechComparisonUnavailable,'block_limit'):
            get_speech_comparison(source,heard)

    def test_evidence_snippets_are_bounded_but_token_regions_are_complete(self):
        source=' '.join('word'+str(i) for i in range(100))
        result=get_speech_comparison(source,'')
        block=result['differences'][0]
        self.assertLessEqual(len(block['expected']),160)
        self.assertEqual(100,len(block['expected_tokens']))
        self.assertEqual(100,block['expected_to'])

    def test_word_boundary_resplits_are_tagged_without_rewriting_tokens(self):
        cases=[
            ('The calm guide quietly noticed can not beside the garden gate.',
             'The calm guide quietly noticed cannot beside the garden gate.',
             ['can','not'],['cannot']),
            ('The calm guide quietly noticed all right beside the garden gate.',
             'The calm guide quietly noticed alright beside the garden gate.',
             ['all','right'],['alright']),
            ('The calm guide quietly noticed alright beside the garden gate.',
             'The calm guide quietly noticed all right beside the garden gate.',
             ['alright'],['all','right']),
            ('The calm guide quietly noticed well-known beside the garden gate.',
             'The calm guide quietly noticed wellknown beside the garden gate.',
             ['well','known'],['wellknown']),
            ('The calm guide quietly noticed do not beside the garden gate.',
             "The calm guide quietly noticed don't beside the garden gate.",
             ['do','not'],["don't"]),
            ('The calm guide quietly noticed will not beside the garden gate.',
             "The calm guide quietly noticed won't beside the garden gate.",
             ['will','not'],["won't"]),
            ('The calm guide quietly noticed can not beside the garden gate.',
             "The calm guide quietly noticed can't beside the garden gate.",
             ['can','not'],["can't"]),
            ('The calm guide quietly noticed cannot beside the garden gate.',
             "The calm guide quietly noticed can't beside the garden gate.",
             ['cannot'],["can't"]),
            ('The calm guide quietly noticed shall not beside the garden gate.',
             "The calm guide quietly noticed shan't beside the garden gate.",
             ['shall','not'],["shan't"]),
            ('The calm guide quietly noticed let us beside the garden gate.',
             "The calm guide quietly noticed let's beside the garden gate.",
             ['let','us'],["let's"]),
            ("The calm guide quietly noticed I'm beside the garden gate.",
             'The calm guide quietly noticed I am beside the garden gate.',
             ["i'm"],['i','am']),
            ("The calm guide quietly noticed you're beside the garden gate.",
             'The calm guide quietly noticed you are beside the garden gate.',
             ["you're"],['you','are']),
            ("The calm guide quietly noticed we've beside the garden gate.",
             'The calm guide quietly noticed we have beside the garden gate.',
             ["we've"],['we','have']),
            ("The calm guide quietly noticed they'll beside the garden gate.",
             'The calm guide quietly noticed they will beside the garden gate.',
             ["they'll"],['they','will']),
            ("The calm guide quietly noticed he's beside the garden gate.",
             'The calm guide quietly noticed he is beside the garden gate.',
             ["he's"],['he','is']),
            ("The calm guide quietly noticed he's beside the garden gate.",
             'The calm guide quietly noticed he has beside the garden gate.',
             ["he's"],['he','has']),
            ("The calm guide quietly noticed she'd beside the garden gate.",
             'The calm guide quietly noticed she would beside the garden gate.',
             ["she'd"],['she','would']),
            ("The calm guide quietly noticed she'd beside the garden gate.",
             'The calm guide quietly noticed she had beside the garden gate.',
             ["she'd"],['she','had']),
            ("The calm guide quietly noticed O'Brien beside the garden gate.",
             'The calm guide quietly noticed OBrien beside the garden gate.',
             ["o'brien"],['obrien']),
            ('Он тихо сказал не правда возле старого сада сегодня утром.',
             'Он тихо сказал неправда возле старого сада сегодня утром.',
             ['не','правда'],['неправда']),
            ('Der Junge spielte Fußball neben dem alten Tor am Morgen.',
             'Der Junge spielte Fuß ball neben dem alten Tor am Morgen.',
             ['fussball'],['fuss','ball']),
            ('Le chat a dit aujourd hui que tout allait bien.',
             "Le chat a dit aujourd'hui que tout allait bien.",
             ['aujourd','hui'],["aujourd'hui"]),
            ('El guía dijo sin fin que todo estaba bien.',
             'El guía dijo sinfin que todo estaba bien.',
             ['sin','fin'],['sinfin']),
            ('今天 天气 很 好 我们 一起 去 公园 散步 看 花。',
             '今天天气 很 好 我们 一起 去 公园 散步 看 花。',
             ['今天','天气'],['今天天气']),
        ]
        for source, heard, expected_tokens, observed_tokens in cases:
            with self.subTest(source=source):
                result=get_speech_comparison(source,heard)
                self.assertEqual('review',result['status'])
                self.assertEqual(1,len(result['differences']))
                block=result['differences'][0]
                self.assertEqual('replace',block['kind'])
                self.assertIn('word_boundary_normalization',block['ambiguity'])
                self.assertEqual(expected_tokens,block['expected_tokens'])
                self.assertEqual(observed_tokens,block['observed_tokens'])
                self.assertEqual(' '.join(expected_tokens)[:160],block['expected'])
                self.assertEqual(' '.join(observed_tokens)[:160],block['observed'])
                self.assertEqual([],get_material_regions(result))

    def test_boundary_normalization_rejects_negation_and_multiple_content_changes(self):
        cases=[
            ('The door is locked.','The door is unlocked.'),
            ('Louis greeted Louis.','Louie greeted Louie.'),
            ('The calm guide quietly noticed cat dog beside the garden gate.',
             'The calm guide quietly noticed hat fog beside the garden gate.'),
            ('The calm guide quietly noticed well known beside the garden gate.',
             'The calm guide quietly noticed wellknownnn beside the garden gate.'),
            ('The calm guide quietly noticed well known beside the garden gate.',
             'The calm guide quietly noticed wellknownnnn beside the garden gate.'),
            ('The calm guide quietly noticed well known beside the garden gate.',
             'The calm guide quietly noticed wellkzzzz beside the garden gate.'),
            ('The calm guide quietly noticed well known beside the garden gate.',
             'The calm guide quietly noticed wellk nownz beside the garden gate.'),
            ('The calm guide quietly noticed foo bar beside the garden gate.',
             'The calm guide quietly noticed foob arzz beside the garden gate.'),
            ('The calm guide quietly noticed cat a dog beside the garden gate.',
             'The calm guide quietly noticed catad beside the garden gate.'),
            ('The calm guide quietly noticed x ab beside the garden gate.',
             'The calm guide quietly noticed xccc beside the garden gate.'),
            ('Он тихо сказал не правда возле старого сада сегодня утром.',
             'Он тихо сказал правда возле старого сада сегодня утром.'),
            ('Он тихо сказал не правда возле старого сада сегодня утром.',
             'Он тихо сказал даправда возле старого сада сегодня утром.'),
            ('The calm guide quietly noticed a cat beside the garden gate.',
             'The calm guide quietly noticed cat beside the garden gate.'),
        ]
        for source, heard in cases:
            with self.subTest(source=source):
                result=get_speech_comparison(source,heard)
                self.assertEqual('review',result['status'])
                self.assertTrue(result['differences'])
                self.assertFalse(any('word_boundary_normalization' in block['ambiguity']
                                     for block in result['differences']))
                self.assertEqual([],get_material_regions(result))

    def test_a_changed_letter_digit_or_semantic_swap_is_not_a_moved_boundary(self):
        cases=[
            ('as possible','impossible'),('be able','unable'),('was he','she'),
            ('he had','head'),('no one','noon'),('him self','herself'),
            ('Jo Ann','Joan'),('should not','shoulder'),('be all','Beal'),
            ('all day','alday'),('is no','isok'),('he is','hewas'),
            ('it is','itwas'),('to be','toby'),('do not','donow'),
            ('not bad','nowbad'),('no way','okway'),('big no','bigx'),
            ('can go','canx'),('I am','yam'),('a cat','ocat'),
            ('mr smith','mrsmyth'),('jo al','joed'),('page iv','pagevi'),
            ('part ii','partiv'),('chapter ix','chapterxi'),
            ('aa a bb','aabb'),('ab','a _'),('_ _','__'),('___','a b'),
            ('a_','a'),('_a','a'),('a_ _b','ab'),('a _ b','ab'),
            ("he'll",'hell'),("she'll",'shell'),("we'll",'well'),("i'll",'ill'),
            ("she'd",'shed'),("we'd",'wed'),("we're",'were'),("it's",'its'),
            ("won't",'wont'),("can't",'cant'),("i'd",'id'),("cat's",'cats'),
            ("let's",'let is'),("let's",'let has'),
            ('19 84','1985'),('10 5','105'),('1 5','16'),('1998-05-01','19980501'),
        ]
        for expected, heard in cases:
            with self.subTest(expected=expected,heard=heard):
                block,=get_speech_comparison(
                    f'The calm guide quietly noticed {expected} beside the old garden gate.',
                    f'The calm guide quietly noticed {heard} beside the old garden gate.')['differences']
                self.assertEqual('replace',block['kind'])
                self.assertNotIn('word_boundary_normalization',block['ambiguity'])
        for expected, heard in (('xa a','xa'),('mama a','mama'),('ab','ab _')):
            with self.subTest(expected=expected,heard=heard):
                result=get_speech_comparison(
                    f'The calm guide quietly noticed {expected} beside the old garden gate.',
                    f'The calm guide quietly noticed {heard} beside the old garden gate.')
                self.assertFalse(any('word_boundary_normalization' in block['ambiguity']
                                     for block in result['differences']))
                self.assertFalse(comparison_module._is_word_boundary_resplit(
                    expected.split(),heard.split()))
        for contraction, written, other in [
                ("I'm",'I am','I was'),("we're",'we are','we were'),("I've",'I have','I had'),
                ("we'll",'we will','we would'),("he's",'he is','he was'),("he's",'he has','he had'),
                ("don't",'do not','do'),("can't",'can not','can'),("won't",'will not','want'),
                ("shan't",'shall not','shall'),("let's",'let us','let is')]:
            for expected, heard, same in [(contraction,written,True),(written,contraction,True),
                                          (contraction,other,False),(other,contraction,False)]:
                with self.subTest(expected=expected,heard=heard):
                    self.assertIs(same,comparison_module._is_word_boundary_resplit(
                        expected.lower().split(),heard.lower().split()))
        self.assertFalse(comparison_module._is_word_boundary_resplit(['a','_','b'],['ab']))
        self.assertFalse(comparison_module._is_word_boundary_resplit(['ab'],['a','_','b']))
        self.assertFalse(comparison_module._is_word_boundary_resplit(['!'],['!']))
        self.assertFalse(comparison_module._is_word_boundary_resplit([],['a']))
        self.assertFalse(comparison_module._is_word_boundary_resplit(['a'],[]))
        cjk=get_speech_comparison(
            '今天 天气 很 好 我们 一起 去 公园 散步 看 花。',
            '今天天坏 很 好 我们 一起 去 公园 散步 看 花。')
        self.assertEqual('replace',cjk['differences'][0]['kind'])
        self.assertNotIn('word_boundary_normalization',cjk['differences'][0]['ambiguity'])

    def test_a_correct_take_written_with_other_number_words_is_not_material(self):
        rest=' for the lamp and carried it home in the rain.'
        money=get_speech_normalization('He paid $5.50'+rest)['text']
        us_money=get_speech_normalization('He paid US$5.50'+rest)['text']
        money_range=get_speech_normalization('He paid $1.50-$2.00'+rest)['text']
        big_money=get_speech_normalization('He paid $1,250.50'+rest)['text']
        cad_whole=get_speech_normalization('He paid CAD$5.00'+rest)['text']
        us_whole=get_speech_normalization('He paid US$5.00'+rest)['text']
        au_whole=get_speech_normalization('He paid AU$5.00'+rest)['text']
        hk_whole=get_speech_normalization('He paid HK$5.00'+rest)['text']
        nz_whole=get_speech_normalization('He paid NZ$5.00'+rest)['text']
        sg_whole=get_speech_normalization('He paid SG$5.00'+rest)['text']
        nt_whole=get_speech_normalization('He paid NT$5.00'+rest)['text']
        mag_dollar=get_speech_normalization('They paid $5 million'+rest)['text']
        mag_decimal=get_speech_normalization('They paid $1.25 million'+rest)['text']
        mag_us=get_speech_normalization('They paid US$5.50 million'+rest)['text']
        mag_pound=get_speech_normalization('They paid £20 thousand'+rest)['text']
        mag_euro=get_speech_normalization('They paid €10 billion'+rest)['text']
        self.assertIn('5 dollars and 50 cents',money)
        cases=[
            (money,'He paid $5.50'+rest),
            (us_money,'He paid $5.50'+rest),
            (money_range,'He paid $1.50-$2.00'+rest),
            (big_money,'He paid $1,250.50'+rest),
            (cad_whole,'He paid $5'+rest),
            (us_whole,'He paid $5'+rest),
            (us_whole,'He paid US$5'+rest),
            (au_whole,'He paid $5'+rest),
            (hk_whole,'He paid $5'+rest),
            (nz_whole,'He paid $5'+rest),
            (sg_whole,'He paid $5'+rest),
            (nt_whole,'He paid $5'+rest),
            (mag_dollar,'They paid 5 million dollars'+rest),
            (mag_dollar,'They paid five million dollars'+rest),
            (mag_decimal,'They paid 1.25 million dollars'+rest),
            (mag_us,'They paid 5.50 million US dollars'+rest),
            (mag_pound,'They paid 20 thousand pounds'+rest),
            (mag_euro,'They paid 10 billion euros'+rest),
            ('£5 million was enough'+rest,'5 million pounds was enough'+rest),
            ('5 million was enough'+rest,'5 million pounds was enough'+rest),
            ('He paid 500 British pounds'+rest,'He paid £500'+rest),
            ('He paid 500 British pounds'+rest,'He paid 500'+rest),
            ('She paid £5 million'+rest,'She paid 5 million pounds'+rest),
            ('She paid £5 million'+rest,'She paid five million pounds'+rest),
            ('She paid £3 hundred thousand'+rest,'She paid 3 hundred thousand pounds'+rest),
            ('She paid £5 trillion'+rest,'She paid 5 trillion pounds'+rest),
            ('She paid £5'+rest,'She paid 5 pounds'+rest),
            ('She paid £12.75'+rest,'She paid 12 pounds and 75 pence'+rest),
            ('She paid €20'+rest,'She paid 20 euros'+rest),
            ('She took room #7'+rest,'She took room number 7'+rest),
            ('The rate was 5%'+rest,'The rate was 5 percent'+rest),
            ('It stayed at 20°'+rest,'It stayed at 20 degrees'+rest),
        ]
        for expected, heard in cases:
            with self.subTest(heard=heard):
                result=get_speech_comparison(expected,heard)
                self.assertEqual('review',result['status'])
                self.assertFalse(any(block.get('internal_defect') for block in result['differences']))
                self.assertEqual([],get_material_regions(result))
                self.assertEqual([],get_corroborated_regions(result,result))
        for expected, heard in [
                ('He had 3 brown dogs beside the house and 2 cats behind it.',
                 'He had 3 beside the house and 2 cats behind it.'),
                ('He had 3 dogs beside the quiet garden gate and carried them home.',
                 'He had 3 carried them home dogs beside the quiet garden gate and carried them home.'),
                ('He had brown dogs 2 cats behind the house today.',
                 'He had 2 cats behind the house today.'),
                ('He had three brown dogs seven cats behind the house today.',
                 'He had three seven cats behind the house today.'),
                ('He had one brown dog 7 cats behind the house today.',
                 'He had one 7 cats behind the house today.'),
                ('He had 1 brown dog seven cats behind the house today.',
                 'He had 1 seven cats behind the house today.'),
                ('He paid seven Canadian dollars'+rest,'He paid seven'+rest),
                ('He paid 5 dollars yesterday'+rest,'He paid 5'+rest),
                ('He paid 5 million dollars yesterday'+rest,'He paid $5 million'+rest),
                ('Million birds passed over the roof of house 5.',
                 'Million banana birds passed over the roof of house 5.'),
                ('He had 5 brown dogs beside the gate 3 cats behind the old stone wall before leaving home today.',
                 'He had 5 3 cats behind the old stone wall before leaving home today.'),
                ('He visited 5 Hong Kong temples beside the old stone wall before leaving today.',
                 'He visited 5 temples beside the old stone wall before leaving today.'),
                ('She paid £5 million for the quiet garden and carried the keys home at last.',
                 'She paid £5 million for the quiet for the quiet garden and carried the keys home at last.'),
                ('She paid £5 million for the lamp and carried it home in the rain.',
                 'She paid £5 million for the banana lamp and carried it home in the rain.'),
                ('A hundred men and a million birds crossed the quiet river before dawn.',
                 'A hundred banana men and a million birds crossed the quiet river before dawn.'),
                ('One hundred men crossed the quiet river before dawn today.',
                 'One hundred banana men crossed the quiet river before dawn today.'),
                ('She saw a million bright stars beside the quiet garden gate before leaving today.',
                 'She saw a million banana bright stars beside the quiet garden gate before leaving today.'),
                ('Million million million million million million.',
                 'Million million million banana million million million.'),
                ('The million birds crossed the quiet river before dawn.',
                 'The million banana birds crossed the quiet river before dawn.')]:
            with self.subTest(heard=heard):
                self.assertEqual(1,len(get_material_regions(get_speech_comparison(expected,heard))))

    def test_currency_readings_require_the_unit_and_leave_other_speech_visible(self):
        for written, heard in [
                ('£½ million','half a million pounds'),('£five million','five million pounds'),
                ('£ five million','five million pounds'),
                ('£half a million','half a million pounds'),
                ('£a quarter million','a quarter million pounds'),
                ('£a hundred and fifty','a hundred and fifty pounds'),
                ('€one and a half million','one and a half million euros'),
                ('€one-and-a-half million','one and a half million euros'),
                ('£1,500 and a quarter million','1,500 and a quarter million pounds'),
                ('£5 hundred and fifty','5 hundred and fifty British pounds'),
                ('£twenty‑five million','twenty five million pounds'),
                ('£twenty‐five million','twenty five million pounds'),
                ('£five trillion','five trillion pounds'),
                ('£5 hundred and fifty','5 hundred and fifty pounds'),
                ('£1,500 thousand and fifty','1,500 thousand and fifty pounds'),
                ('5 hundred and fifty British pounds','£5 hundred and fifty'),
                ('HK$five million','five million dollars'),
                ('HK$5\u00ad million','5 million Hong Kong dollars'),
                ('HK$\u20605\u200bmillion','5 million Hong Kong dollars'),
                ('£half\u00ad a million','half a million pounds'),
                ('£twenty-five million','twenty five million pounds'),
                ('£twenty-five million','twenty-five million British pounds'),
                ('£five-million','five-million pounds'),
                ('£20–30 million','20–30 million British pounds'),
                ('£five million','five million [music – softly | pause] British pounds'),
                ('£twenty five million','twenty five million pounds'),
                ('£one hundred and twenty five million','one hundred and twenty five million pounds'),
                ('HK$5 million','5 million [music] Hong Kong dollars'),
                ('HK$ 5 million','5 million, [music.] Hong Kong dollars.'),
                ('HK$\t1,500.25 million','1,500.25 million Hong (sighs!) Kong dollars'),
                ('£5 million','5 [music.] million British pounds'),
                ('ten. £5 million','ten. 5 million British pounds.'),
                ('5 million, British pounds','£\u202f5 million'),
                ('HK$5 million','5 million Hong Kong dollars [music]'),
                ('HK$5 million','$5 million'),('$5 million','5 million dollars'),
                ('£five million','5 million pounds'),('5 million US dollars','US$5 million'),
                ('HK$1,500.25 million','1,500.25 million Hong Kong dollars'),
                ('€five million','five million euros'),('$five million','five million dollars'),
                ('5 Canadian dollars','$5'),('5 million US dollars','$5 million'),
                ('5 million Canadian dollars','$5 million'),
                ('5 million British pounds','£5 million'),('5 million Hong Kong dollars','HK$5 million'),
                ('5 million New Zealand dollars','$5 million')]:
            with self.subTest(written=written,heard=heard):
                result=get_speech_comparison(f'She paid {written} for rent.',f'She paid {heard} for rent.')
                self.assertEqual('review',result['status'])
                self.assertFalse(any(b.get('internal_defect') for b in result['differences']))
                if written.endswith((' dollars',' pounds')):
                    block,=[b for b in result['differences'] if b['kind']=='delete']
                    self.assertIn('numeric_normalization',block['ambiguity'])
                self.assertEqual([],get_material_regions(result))
                self.assertEqual([],get_corroborated_regions(result,result))
        for written, heard in [
                ('five million','five million pounds'),('£five million','five million parrots'),
                ('£five million','five million pounds yesterday'),('£five million','five million dollars'),
                ('HK$500','500 Hong Kong again'),('500','500 Hong Kong dollars'),
                ('NZ$500','500 Hong Kong dollars'),('HK$500','500 Hong Kong dollars yesterday'),
                ('$5 million','5 million Hong Kong dollars'),
                ('$1,500.20','1,500.20 Hong Kong dollars'),
                ('$5 million','5 million Canadian dollars'),('$5 million','5 million US dollars'),
                ('R$five million','five million dollars'),('MX$five million','five million dollars'),
                ('R$5 million','5 million dollars'),('MX$1,200','1,200 dollars'),
                ('MX$\xa05 million','5 million dollars'),
                ('MX$\u202f5 million','5 million [sound 1] dollars'),
                ('R\u2060$five million','five million dollars'),
                ('£half, a million','half a million pounds'),('£one and a new million','one and a new million pounds'),
                ('£five and a thousand','five and a thousand pounds'),('£one and, a half','one and a half pounds'),
                ('£one a million','one a million pounds'),('£one and a five','one and a five pounds'),
                ('£million','million pounds'),('£and a half','and a half pounds'),
                ('£coffee','coffee pounds'),('£5 five million','5 five million pounds'),
                ('£a five million','a five million pounds'),
                ('£5 hundred and fifty','5 hundred and fifty pounds yesterday'),
                ('HK$500','500 [music] New Zealand dollars'),
                ('£twenty, five million','twenty five million pounds'),
                ('£twenty and five million','twenty and five million pounds'),
                ('£one hundred, and five million','one hundred and five million pounds'),
                ('£about five million','about five million pounds'),
                ('£twenty five million','twenty five million pounds yesterday'),
                ('HK$5 million','5 million Hong Kong dollars Hong Kong dollars'),
                ('HK$5 million','5 million Hong Kong vanished')]:
            with self.subTest(written=written,heard=heard):
                line='In Hong Kong she paid {} for the lamp before leaving the shop that afternoon.'
                result=get_speech_comparison(line.format(written),line.format(heard))
                self.assertEqual(1,len(get_corroborated_regions(result,result)))
        for line in ('She paid for the lamp with $5','$5 was enough for the lamp'):
            first,=get_speech_comparison(line,'Dollars '+line)['differences']
            self.assertNotIn('numeric_normalization',first['ambiguity'])
        for written, heard, kind in [
                ('She collected £five million. She filled the sack.',
                 'She collected five million. [music] British pounds she filled the sack.', 'insert'),
                ('She collected five million. British pounds filled the sack.',
                 'She collected £five million. Filled the sack.', 'delete'),
                ('She collected £five million. She filled the sack.',
                 'She collected five million British. Pounds she filled the sack.', 'insert'),
                ('She collected £5 million. She filled the sack.',
                 'She collected 5. [music] million British pounds she filled the sack.', 'insert'),
                ('She collected £5 million. She filled the sack.',
                 'She collected 5 million. [sound 1] British pounds she filled the sack.', 'insert')]:
            with self.subTest(written=written, heard=heard):
                result=get_speech_comparison(written,heard)
                regions=get_corroborated_regions(result,result)
                self.assertEqual([kind],[region['kind'] for region in regions])

    def test_currency_and_hashtag_readings_stay_in_one_clause(self):
        line='The guide collected {} before leaving the shop later.'
        for joined in ('twenty-five','five-million','hash-tag','20–30','20‒30','1.25'):
            with self.subTest(joined=joined):
                self.assertFalse(comparison_module._has_reading_break(joined,0,len(joined)))
        for split in ('5--pounds','hashtag--7','5. Pounds','tag.7','20--30','20---30'):
            with self.subTest(split=split):
                self.assertTrue(comparison_module._has_reading_break(split,0,len(split)))
        for mark in ('.','!','?',';',':','/','…','—','。','！','？','；','：',
                     '\n','\r','\v','\f','\x1c','\x85','\u2028','\u2029'):
            for written, heard, kind in [
                    ('£5 million',f'5 million [music.]{mark} British pounds','insert'),
                    ('£5 million',f'5 million British{mark} pounds','insert'),
                    ('£five million',f'five{mark} million pounds','insert'),
                    (f'5 British{mark} pounds','£5','delete'),
                    (f'five{mark} million British pounds','£five million','delete'),
                    ('5 #winning',f'5 hashtag{mark} Winning','insert'),
                    ('#winning',f'hash{mark} tag winning','insert')]:
                with self.subTest(written=written, heard=heard):
                    result=get_speech_comparison(line.format(written),line.format(heard))
                    block,=result['differences']
                    self.assertNotIn('numeric_normalization',block['ambiguity'])
                    self.assertEqual([kind],[r['kind'] for r in get_corroborated_regions(result,result)])
            if mark.isspace():
                for written in (f'£{mark}5 million',f'£5{mark}million'):
                    with self.subTest(written=written):
                        result=get_speech_comparison(line.format(written),line.format('5 million pounds'))
                        self.assertEqual(1,len(get_corroborated_regions(result,result)))

    def test_only_an_authored_hash_allows_the_spoken_hashtag(self):
        line='She wrote {} on the bright blue sign.'
        for written, heard, material in [
                ('#winning','hashtag winning',False),('#winning','hash tag winning',False),
                ('#winning','[music] hashtag winning',False),
                ('. #winning','[music.] . hash (sighs!) tag winning',False),
                ('#winning','hash winning',False),('winning','hash winning',True),
                ('#winning','hash-tag winning',False),('#winning','Hashtag. Winning',True),
                ('#winning','hash‐tag winning',False),('#winning','hash‑tag winning',False),
                ('#winning','hashtag–winning',False),('#winning','hash [music -- softly] tag winning',False),
                ('#winning','hash- tag winning',True),('#winning','hash -tag winning',True),
                ('#7','hashtag--7',True),
                ('winning','hashtag winning',True),('#winning','hashtag banana winning',True),
                ('#winning today','winning hashtag today',True),('#winning','banana winning',True)]:
            with self.subTest(written=written,heard=heard):
                result=get_speech_comparison(line.format(written),line.format(heard))
                self.assertEqual('review',result['status'])
                if not material:
                    block,=result['differences']
                    self.assertNotIn('internal_defect',block)
                    self.assertIn('word_boundary_normalization',block['ambiguity'])
                self.assertEqual(material,bool(get_corroborated_regions(result,result)))

    def test_reading_breaks_require_an_allowed_character_in_context(self):
        for joined in ('#€£$','a\tb\u00a0c\u202fd\u200be','a,b，c،d、e',"a'b’cʼd",
                       'éहिंदीกี่عَلَى','٥.٢','A‐B','1‑2','3‒4','x–y'):
            with self.subTest(joined=joined):
                self.assertFalse(comparison_module._has_reading_break(joined,0,len(joined)))
        for split in ('-x','y-','x-,y','a,-b','a－b','a﹣b','a―b','a⸺b','a⸻b','a—b',
                      'a\u200b–b','a–\u200bb','a.-b','a.1','1.a','².³','3/4','3\\4',
                      'a·b','a•b','¡a','¿a','«b»','।','a+b','a^b','a☃b',
                      'a\x00b','\u2066','\ue000','\u0378','_'):
            with self.subTest(split=split):
                self.assertTrue(comparison_module._has_reading_break(split,0,len(split)))
        note='five [music | softly] million'
        self.assertTrue(comparison_module._has_reading_break(note,0,len(note)))
        self.assertFalse(comparison_module._has_reading_break(note,0,len(note),skip_sound_notes=True))
        note='five [music] million-pounds'
        self.assertTrue(comparison_module._has_reading_break(
            note,0,len(note),skip_sound_notes=True,currency_unit_at=note.index('pounds')))

    def test_dropped_separator_applies_only_inside_the_aligned_reading(self):
        source='The guide collected five million British pounds before leaving the shop.'
        heard='The guide collected £five million before leaving the shop.'
        for position in (3,4,5,6,7):
            with self.subTest(position=position):
                result=get_speech_comparison(source,heard,reading_break_positions=(position,))
                self.assertEqual(3<position<7,bool(get_corroborated_regions(result,result)))
        for invalid in (None,1,[True],[0],[11],[-1],['5'],[5]*(MAX_TOKENS+1)):
            with self.subTest(invalid=invalid),self.assertRaises(SpeechComparisonUnavailable):
                get_speech_comparison(source,heard,reading_break_positions=invalid)
        written='The guide collected £5 million before leaving the shop.'
        for position in (3,4,5):
            result=get_speech_comparison(written,'The guide collected 5 million pounds before leaving the shop.',
                                         reading_break_positions=(position,))
            self.assertEqual(position==4,bool(get_corroborated_regions(result,result)))

    def test_dropped_separator_positions_follow_the_correct_prepared_occurrence(self):
        locate=comparison_module.get_reading_break_positions
        for source,positions in (
                ('Five million British pounds, then five million|British pounds.',(7,)),
                ('Five million|British pounds, then five million British pounds.',(2,)),
                ('Five million | British pounds, then five million|British pounds.',(2,7)),
                ('She collected $5.50 then five million|British pounds today.',(10,)),
                ('Five million|British pounds, then she paid $5.50.',(2,)),
                ('The guide ⚡️ collected five million|British pounds today.',(2,5)),
                ('One ❤️two|three.',(3,)),
                ('The guide collected £5|million before leaving the shop.',(4,))):
            with self.subTest(source=source):
                prepared=get_speech_normalization(source)
                self.assertEqual(positions,locate(source,prepared['text'],prepared['transformations']))
        dropped=[dict(type='dropped_unspeakable',symbols=['|'])]
        self.assertEqual((),locate('a|b','a b',[]))
        self.assertEqual((),locate('a|b','a new b',dropped))
        self.assertEqual((),locate('a|b','a b',[dict(type='dropped_unspeakable',symbols=['+'])]))
        self.assertEqual((),locate('a$b','a b',[dict(type='dropped_unspeakable',symbols=['$'])]))
        self.assertEqual((),locate('a\u200bb','a b',[dict(type='dropped_unspeakable',symbols=['\u200b'])]))
        with self.assertRaisesRegex(SpeechComparisonUnavailable,'comparison_limit'):
            locate('a|b '+'c '*1024,'a b '+'d '*1024,dropped)

    def test_strikethrough_removes_only_the_deleted_reading_break(self):
        source = 'The guide ~~hated|every~~ collected five million|British pounds.'
        prepared = get_speech_normalization(source)
        spoken = 'The guide collected five million British pounds.'
        self.assertEqual(spoken, prepared['text'])
        self.assertIn({'type': 'delivery_cues', 'hints': []}, prepared['transformations'])
        positions = comparison_module.get_reading_break_positions(
            source, spoken, prepared['transformations'])
        self.assertEqual((5,), positions)
        self.assertEqual([], get_speech_comparison(
            spoken, spoken, reading_break_positions=positions)['differences'])

    def test_separator_alignment_requires_a_recorded_adjacent_replacement(self):
        locate = comparison_module.get_reading_break_positions
        source = 'Five mil·British pounds, then five million British pounds.'
        actual = 'Five million British pounds, then five million British pounds.'
        trace = [dict(type='structural_break')]
        self.assertEqual((), locate(source, actual, trace))
        trace.append(dict(type='pronunciation_lexicon',
                          substitutions=[dict(name='mil', spoken='million')]))
        self.assertEqual((2,), locate(source, actual, trace))
        self.assertEqual((), locate(source, actual.replace('million British', 'million and British', 1), trace))
        trace[-1]['substitutions'] = [dict(name='mil British', spoken='million British')]
        self.assertEqual((), locate(source, actual, trace))
        for partial in (dict(spoken='million'),dict(name='mil'),dict(name='mil',spoken='...')):
            with self.subTest(partial=partial):
                trace[-1]['substitutions'] = [partial]
                self.assertEqual((), locate(source, actual, trace))
                self.assertEqual((2,), locate('A new·phrase mil', 'A new phrase million', trace))

    def test_recorded_phrase_edges_survive_expansions_and_adjacent_changes(self):
        from pronunciation import get_pronunciation_result
        for text, entries, positions in (
                ('A fiver·British pounds.', {'fiver':'five million'}, (3,)),
                ('A five·British pounds.', {'five':'five million'}, (3,)),
                ('A five mil·British pounds.', {'five mil':'five million'}, (3,)),
                ('A five mil·British pounds.', {'five mil':'half a million'}, (4,)),
                ('A five mil·Brit pounds.', {'mil':'million','Brit':'British'}, (3,)),
                ('A five mil·Brit pounds.', {'mil Brit':'million British'}, ()),
                ('A five mil·British pounds.', {'British':'British sterling'}, (3,)),
                ('A five million·Brit pounds.', {'Brit pounds':'British pounds'}, (3,)),
                ('A five mil·British pounds then five mil|British pounds.', {'mil':'million'}, (3,8)),
                ('She paid $5.50 mil|Brit lbs today.', {'mil':'million','Brit':'British','lbs':'pounds'}, (8,)),
                ('She paid $5.50 then five mil·British pounds.', {'mil':'million'}, (10,))):
            with self.subTest(text=text, entries=entries):
                with patch('pronunciation.apply_pronunciation',
                           side_effect=lambda value, entries=entries: get_pronunciation_result(value,entries)):
                    p=get_speech_normalization(text)
                self.assertEqual(positions,comparison_module.get_reading_break_positions(
                    text,p['text'],p['transformations']))
        trace=[dict(type='structural_break'),dict(type='pronunciation_lexicon',
               substitutions=[dict(name='mil',spoken='million',scope='occurrence')])]
        locate=comparison_module.get_reading_break_positions
        self.assertEqual((5,),locate('mil British then five mil·British pounds',
                                     'mil British then five million British pounds',trace))
        # One recorded change cannot certify a second identical replacement.
        self.assertEqual((2,),locate('A mil·British then mil·British',
                                     'A million British then million British',trace))
        self.assertEqual((),locate('five mil·British pounds','five billion British pounds',trace))
        self.assertEqual((),locate('five mil·British pounds','five million plus British pounds',trace))
        self.assertEqual((),locate('five mil·British pounds','five British pounds million',trace))
        self.assertEqual((1,),locate('mil·British','million British',trace))
        self.assertEqual((1,),locate('five·mil','five million',trace))
        self.assertEqual((),locate('five·mil','five million extra',[
            dict(type='structural_break'),dict(type='pronunciation_lexicon',
            substitutions=[dict(name='five mil',spoken='five million extra')])]))

    def test_reading_formats_keep_words_whole_and_leave_real_breaks_visible(self):
        for mark in ('\u061c','\u200e','\u200f','\u00ad','\u2060','\u200c','\u200d','\ufeff',
                     '\u206a','\u206b','\u206c','\u206d','\u206e','\u206f',
                     '\u202a\u202c','\u202b\u202c','\u202d\u202c','\u202e\u202c',
                     '\u2066\u2069','\u2067\u2069','\u2068\u2069','\u2066\u202a\u202c\u2069'):
            with self.subTest(mark=repr(mark)):
                self.assertEqual(['british','500'],comparison_module.get_comparison_tokens(
                    f'Brit{mark}ish 5{mark}00'))
                for token in ('शाम','กี่','كَتَبَ','שׁוֹן'):
                    self.assertEqual([token],comparison_module.get_comparison_tokens(token[0]+mark+token[1:]))
                for written, heard in (
                        (f'£{mark}five million',f'five mil{mark}lion British{mark} pounds'),
                        (f'500{mark}†{mark} (British pounds{mark})','£500'),
                        (f'#{mark}winning',f'hash{mark} tag winning')):
                    for stop in ('','.'):
                        a='The guide announced '+written+' before lunch today.'
                        b='The guide announced '+heard+' before lunch today.'
                        a=a.replace('500', '500'+stop)
                        b=b.replace('British','British'+stop).replace('tag','tag'+stop)
                        p=get_speech_normalization(a)
                        positions=comparison_module.get_reading_break_positions(a,p['text'],p['transformations'])
                        for result in (get_speech_comparison(a,b),
                                       get_speech_comparison(p['text'],b,reading_break_positions=positions)):
                            self.assertEqual(bool(stop),bool(get_corroborated_regions(result,result)),(a,b))
        for chars in ('\u2066','\u202c','\u2066\u202c','\u202b\u2069','\u2063','\u200b–'):
            source=f'The guide paid 500{chars} British pounds before lunch today.'
            result=get_speech_comparison(source,'The guide paid £500 before lunch today.')
            self.assertEqual(['delete'],[r['kind'] for r in get_corroborated_regions(result,result)])

    def test_notes_and_unit_wrappers_do_not_erase_clause_punctuation(self):
        line='The guide paid {} before leaving the shop today.'
        for written,heard,material in (
                ('500\u00a0（\u202fBritish pounds\u00a0）','£500',False),
                ('500 ［British pounds］','£500',False),
                ('500 [British pounds)','£500',True),
                ('500 (British pounds. )','£500',True),
                ('500 (\nBritish pounds)','£500',True),
                ('500 (British pounds\n)','£500',True),
                ('500†, British pounds','£500',False),
                ('500 † British pounds','£500',True),
                ('500†[British pounds]','£500',False),
                ('500‡（British pounds）','£500',False),
                ('500†‡ British pounds','£500',False),
                ('five~ million British pounds','£five million',False),
                ('five million† British pounds','£five million',False),
                ('five million†British pounds','£five million',True),
                ('500 (British† pounds)','£500',False),
                ('500. [British pounds]','£500',True),
                ('500† | British pounds','£500',True),
                ('500 [music] British pounds','£500',False),
                ('500 (sighs) British pounds','£500',False),
                ('500 British *laughs* pounds','£500',False),
                ('500 [pause] British pounds','£500',False),
                ('500 [music] (British pounds)','£500',False),
                ('500 (British pounds [pause])','£500',False),
                ('500 ([applause] British pounds)','£500',False),
                ('500 ([applause] British pounds at noon)','£500 at noon',True),
                ('500 ［laughter］ (British pounds)','£500',False),
                ('500\t[ PAUSE ] (\tBritish pounds\t)','£500',False),
                ('500 [pause]. British pounds','£500',True),
                ('500 [music] British. pounds','£500',True),
                ('500 [secret phrase] British pounds','£500',True),
                ('500 (pause at noon) British pounds','£500',True),
                ('500 music British pounds','£500',True),
                ('500 [music] Canadian dollars','£500',True),
                ('£500','500 [music – softly.] British pounds',False),
                ('£500','500 （sighs） British pounds',False),
                ('£500','500 （stray extra words） British pounds',True),
                ('£500','500 ［music］. British pounds',True),
                ('£500','500 [music – softly.]. British pounds',True),
                ('£500','500 *laughs!* British (pause) pounds',False),
                ('£500','500 *laughs!* British. (pause) pounds',True),
                ('£500','500 [music] stray British pounds',True)):
            with self.subTest(written=written, heard=heard):
                source=line.format(written)
                p=get_speech_normalization(source)
                positions=comparison_module.get_reading_break_positions(source,p['text'],p['transformations'])
                for result in (get_speech_comparison(source,line.format(heard)),
                               get_speech_comparison(p['text'],line.format(heard),reading_break_positions=positions)):
                    self.assertEqual(material,bool(get_corroborated_regions(result,result)))
        # The limit applies to the compared input. Preparation collapses the padding.
        padded=line.format('500 ['+' '*80+'pause] British pounds')
        for source,material in ((padded,True),(get_speech_normalization(padded)['text'],False)):
            result=get_speech_comparison(source,line.format('£500'))
            self.assertEqual(material,bool(get_corroborated_regions(result,result)))

    def test_balanced_amount_unit_annotation_does_not_split_the_reading(self):
        line = 'The guide paid {} before lunch.'
        for written, heard, material in (
                ('500 (British pounds)', '£500', False), ('500 [British pounds]', '£500', False),
                ('500（ British pounds ）', '£500', False), ('500 (British pounds', '£500', True),
                ('500 (British: pounds)', '£500', True), ('500. (British pounds)', '£500', True),
                ('500 (British pounds at the shop)', '£500 at the shop', True)):
            with self.subTest(written=written, heard=heard):
                result = get_speech_comparison(line.format(written), line.format(heard))
                self.assertEqual(material, bool(get_corroborated_regions(result, result)))

    def test_direction_marks_are_transparent_inside_amount_and_tag_readings(self):
        for source, heard in (
                ('The guide paid £five\u200e million before lunch at the shop.',
                 'The guide paid five million British pounds before lunch at the shop.'),
                ('The guide posted #\u200fwinning before lunch at the shop.',
                 'The guide posted hash\u061c tag winning before lunch at the shop.'),
                ('The guide paid \u2066500\u2069 British pounds at the shop.',
                 'The guide paid £500 at the shop.'),
                ('The guide paid £500 at the shop.',
                 'The guide paid \u2066\u202a500\u202c\u2069 British pounds at the shop.')):
            with self.subTest(source=source):
                result = get_speech_comparison(source, heard)
                self.assertTrue(result['differences'])
                self.assertEqual(['insert'] if '£' in source or '#' in source else ['delete'],
                                 [row['kind'] for row in result['differences']])
                self.assertEqual([], get_corroborated_regions(result, result))
        for source in (
                'The guide paid 500\u2069 British pounds at the shop.',
                'The guide paid \u2066500\u2069. British pounds at the shop.'):
            with self.subTest(source=source):
                result = get_speech_comparison(source, 'The guide paid £500 at the shop.')
                self.assertEqual(['delete'], [row['kind'] for row in get_corroborated_regions(result, result)])

    def _assert_currency_reading(self, short, full, *, split):
        line = 'The trader collected {} before leaving the hall.'
        for a, b, kind in ((short, full, 'insert'), (full, short, 'delete')):
            source, transcript = line.format(a), line.format(b)
            with self.subTest(source=source, transcript=transcript):
                p = get_speech_normalization(source)
                positions = comparison_module.get_reading_break_positions(source, p['text'], p['transformations'])
                for result in (get_speech_comparison(source, transcript),
                               get_speech_comparison(p['text'], transcript, reading_break_positions=positions)):
                    if not split:
                        self.assertIn('numeric_normalization', result['differences'][-1]['ambiguity'])
                    self.assertEqual([kind] if split else [], [r['kind'] for r in get_corroborated_regions(result,result)])

    def test_currency_does_not_cross_a_dash_into_another_clause(self):
        for dash in '-‐‑‒–—―−':
            for amount in ('five million', '500'):
                for unit in (f'{dash}British pounds', f' British{dash}pounds',
                             f' {dash} British pounds', f' [applause] British{dash}pounds'):
                    self._assert_currency_reading('£' + amount, amount + unit, split=True)

    def test_a_comma_needs_a_break_on_the_other_side_of_the_aligned_amount(self):
        for comma in ',，،、':
            for note in ('', ' [music.]', ' [pause]'):
                for gap in ('.', '·', '', ' [music.]', ' [pause].', '. [music.]', ' [music.] [pause]',
                            ' [music.] [pause].'):
                    full = f'The auction ended at five{comma}{note} British pounds were all she carried home.'
                    symbol = f'The auction ended at £five{gap} Were all she carried home.'
                    for a, b, kind in ((full, symbol, 'delete'), (symbol, full, 'insert')):
                        with self.subTest(source=a, transcript=b):
                            p = get_speech_normalization(a)
                            positions = comparison_module.get_reading_break_positions(a, p['text'], p['transformations'])
                            for result in (get_speech_comparison(a, b),
                                           get_speech_comparison(p['text'], b, reading_break_positions=positions)):
                                expected = [] if gap in ('', ' [music.]', ' [music.] [pause]') else [kind]
                                self.assertEqual(expected, [r['kind'] for r in get_corroborated_regions(result, result)])
        full = 'The auction ended at five, British pounds were all she carried home.'
        short = 'The auction ended at £five were all she carried home.'
        for a, b, pos, split in ((short, full, 5, True), (short, full, 4, False), (short, full, 6, False),
                                 (full, short, 5, True), (full, short, 6, True), (full, short, 7, False),
                                 (short, full.replace(',', ''), 5, False)):
            result = get_speech_comparison(a, b, reading_break_positions=[pos])
            self.assertEqual(split, bool(get_corroborated_regions(result, result)), (a,b,pos))

    def test_currency_initials_match_the_dollar_code(self):
        from speech_numbers import _SPOKEN_CURRENCIES
        for code, name in _SPOKEN_CURRENCIES.items():
            dotted = ''.join(letter + '.' for letter in code)
            prefixes = [code] if len(code) == 1 else [code, dotted, dotted + ' ']
            units = [name] if len(code) == 1 else [name, code, dotted, dotted.lower()]
            for prefix in prefixes:
                for unit in units:
                    self._assert_currency_reading(prefix + '$5 million', '5 million ' + unit + ' dollars', split=False)
        for symbol, unit in (('U.S.$5', '5 US dollars'), ('U.S. $5', '5 U.S. dollars'),
                             ('US$5', '5 [pause] U.S. dollars'), ('H.K.$5', '5 Hong Kong dollars'),
                             ('US$5', '5 (U.S. dollars)'), ('US$five', 'five [United States dollars]'),
                             ('US$5', '5 U. S. dollars'), ('U.S. $5', '5 U. S. dollars'),
                             ('U. S.$5', '5 U.S. dollars'), ('U. S. $5', '5 US dollars'),
                             ('U.\u00a0S. $5', '5 U.S. dollars'), ('U.\u202fS. $5', '5 US dollars'),
                             ('U.\u2009S. $5', '5 U.S. dollars'),
                             ('H.K.$5', '5 [Hong Kong dollars]'),
                             ('US$5 million', '5 million United States dollars')):
            self._assert_currency_reading(symbol, unit, split=False)
        for symbol, unit in (('US$5', '5. U.S. dollars'), ('US$5', '5. U. S. dollars'),
                             ('US$5', '5 U.S.. dollars'), ('US$5', '5 U.K. dollars'),
                             ('U.S.$5', '5. U.S. dollars'), ('CAD$5', '5 U. S. dollars'),
                             ('U.S.$5', '5 Canadian dollars'), ('U.S. $5', '5. US dollars'),
                             ('U. S. $5', '5 Canadian dollars'), ('U. S. $5', '5. US dollars'),
                             ('U.\u00a0S. $5', '5 Canadian dollars'), ('U.\u00a0ſ. $5', '5 US dollars'),
                             ('US$5', '5 U. S.. dollars'),
                             ('CAD$5', '5 U.S. dollars'), ('£5', '5 U.S. dollars'),
                             ('£5', '5 US dollars'), ('£5', '5 Hong Kong dollars'),
                             ('US$5', '5. (U.S. dollars)'), ('CAD$5', '5 [U.S. dollars]'),
                             ('US$5', '5 C.A.D. dollars'), ('H.K.$5', '5 N.Z. dollars'),
                             ('CAD$5', '5 United States dollars')):
            self._assert_currency_reading(symbol, unit, split=True)

    def test_dotted_unlisted_currency_stays_at_review(self):
        self._assert_currency_agreement('J$5', '5 J.M.D. dollars', '5 J.M.D. dollars', 0)

    def _assert_spoken_insertion(self, first, second, extra):
        regions = get_corroborated_regions(first, second)
        self.assertEqual([('insert', extra.casefold().split())],
                         [(r['kind'], r['observed_tokens']) for r in regions])
        self.assertEqual(regions, get_corroborated_regions(second, first))
        return regions[0]

    def test_wrapped_units_are_spoken_even_when_the_sound_notes_differ(self):
        line = 'The auction ended at {} were all she carried home.'
        for symbol, units in (('$', ('dollar', 'dollars', 'cent', 'cents')),
                              ('£', ('pence', 'pound', 'pounds', 'British pound', 'British pounds')),
                              ('€', ('euro', 'euros'))):
            for unit in units:
                for left, right in ('()', '[]'):
                    for stop in ('.', '·'):
                        with self.subTest(unit=unit, wrapper=left, stop=stop):
                            source = line.format(symbol + 'five' + stop)
                            prepared = get_speech_normalization(source)
                            positions = comparison_module.get_reading_break_positions(
                                source, prepared['text'], prepared['transformations'])
                            first, second = (get_speech_comparison(prepared['text'], line.format(reading),
                                reading_break_positions=positions) for reading in (
                                f'five, [music.] {left} {unit} {right}', f'five, {unit} [pause]'))
                            self._assert_spoken_insertion(first, second, unit)
                            self.assertIn('music', first['differences'][0]['observed_tokens'])
        for symbol, unit in (('$', 'dollars'), ('£', 'British pounds'), ('€', 'euros')):
            self._assert_currency_reading(symbol + '5', f'5 ({unit})', split=False)

    def test_internal_insertions_corroborate_only_the_extra_spoken_words(self):
        line = 'The calm guide quietly noticed the quiet garden gate before leaving today.'

        def compare(insertion):
            return get_speech_comparison(line, line.replace('before', insertion + ' before'))

        for extra, defect in (('banana', 'junk_insertion'), ('US dollars', 'junk_insertion'),
                              ('the quiet garden', 'repeated_phrase')):
            with self.subTest(extra=extra):
                first = compare('[music.] ' + extra)
                second = compare(extra + ' [pause]')
                self.assertEqual(defect, first['differences'][0]['internal_defect'])
                self.assertEqual(['music'] + extra.lower().split(), first['differences'][0]['observed_tokens'])
                self._assert_spoken_insertion(first, second, extra)
                self.assertEqual([], get_corroborated_regions(first, compare('[music.] tulip')))
                self.assertEqual([], get_corroborated_regions(first, compare('[pause]')))

    def test_only_spoken_words_count_toward_the_extra_passage_threshold(self):
        line = 'The calm guide closed the quiet garden gate before leaving'
        for source, extra, material in ((line, '', False), (line, 'broken window', False),
                                        (line, 'broken window outside', True),
                                        (line + ' today', 'broken window outside', False)):
            with self.subTest(source=source, extra=extra):
                first = get_speech_comparison(source, f'{source} [door creaks and soft footsteps echo] {extra}')
                second = get_speech_comparison(source, f'{source} {extra} (music. 7)')
                self.assertIn('footsteps', first['differences'][0]['observed_tokens'])
                for left, right in ((first, second), (second, first)):
                    regions = get_material_regions(left)
                    self.assertEqual([extra.split()] if material else [], [r['observed_tokens'] for r in regions])
                    self.assertEqual(regions, get_corroborated_regions(left, right))

    def test_a_number_in_a_sound_note_does_not_change_numeric_ambiguity(self):
        line = 'The auction ended after lunch {} and the guests left the hall.'
        for number in ('5', 'five'):
            for extra, numeric in (('broken window', False), (f'broken {number} windows', True)):
                with self.subTest(extra=extra, number=number):
                    result = get_speech_comparison(line.format(''), line.format(f'[music. {number}] {extra}'))
                    block, = result['differences']
                    self.assertEqual(['music', number] + extra.split(), block['observed_tokens'])
                    self.assertEqual(numeric, 'numeric_normalization' in block['ambiguity'])
                    self.assertEqual(not numeric, bool(get_material_regions(result)))

    def test_faithful_prepared_readings_with_notes_cues_and_dollar_names_do_not_refuse(self):
        def check(source, transcript):
            with self.subTest(source=source, transcript=transcript):
                prepared = get_speech_normalization(source)
                text = prepared['text']
                breaks = comparison_module.get_reading_break_positions(source, text, prepared['transformations'])
                result = get_speech_comparison(text, transcript, reading_break_positions=breaks)
                self.assertEqual([], get_corroborated_regions(result, result))

        for amount in ('$2.50', 'US$2.50', '$5.50 to $6.50', '$1,200.75'):
            for tail in ('and the fee', 'and the village cheered loudly', 'for the lamp and walked home'):
                source = f'The soldier paid {amount} {tail}.'
                words = source.split()
                for note in ('[Music]', '(sighs)', '*laughs*', '[BLANK_AUDIO]', '(upbeat music)'):
                    for pos in range(3, len(words)):
                        check(source, ' '.join(words[:pos] + [note] + words[pos:]))
        for source, reading in (('(laughs)', 'haha'), ('*sighs*', 'size'), ('[pause]', 'paws'),
                                ('US$500', '500 American dollars'), ('J$500', '500 Jamaican dollars'),
                                ('J$500', 'J 500 dollars'), ('BZ$5 million', '5 million Belize dollars')):
            line = 'The captain said {} and the crowd cheered loudly.'
            check(line.format(source), line.format(reading))

    def test_an_authored_cue_cannot_move_the_spoken_insertion_boundary(self):
        line = 'The auction ended at {} before the meeting began.'

        def compare(source, reading):
            return get_speech_comparison(line.format(source), line.format(reading))

        for source, prefix, extra in (('£five. [pause]', 'five,', 'British pounds'),
                                      ('home [pause]', 'home', 'the auction ended')):
            first = compare(source, f'{prefix} [music.] {extra}')
            for reading in (f'{prefix} {extra} [pause]', f'{prefix} [pause] {extra}', f'{prefix} {extra}'):
                with self.subTest(source=source, reading=reading):
                    region = self._assert_spoken_insertion(first, compare(source, reading), extra)
                    self.assertEqual((5, 5), (region['expected_from'], region['expected_to']))
            self.assertEqual([], get_corroborated_regions(first, compare(source, f'{prefix} [music.]')))
            past = get_speech_comparison(line.format(source), line.format(prefix).replace('the meeting', extra + ' the meeting'))
            self.assertEqual([], get_corroborated_regions(first, past))

    def test_a_performed_or_misheard_authored_cue_stays_at_review(self):
        line = 'The captain closed the door {} and walked slowly home that evening.'
        for cue, readings in (('laughs', ('haha', 'ha ha ha', 'laughter', 'heh heh')),
                              ('sighs', ('sigh', 'size', 'ahh')), ('pause', ('paws', 'pores'))):
            for left, right in ('()', '[]', '**'):
                for reading in (cue, *readings):
                    with self.subTest(cue=left + cue + right, reading=reading):
                        result = get_speech_comparison(line.format(left + cue + right), line.format(reading))
                        self.assertEqual([], get_corroborated_regions(result, result))
        # A whole extra sentence opposite the cue is still extra speech.
        result = get_speech_comparison(line.format('(sighs)'), line.format('the auction ended'))
        self.assertEqual(1, len(get_corroborated_regions(result, result)))

    def test_a_sound_note_beside_a_spelled_amount_is_not_a_dropped_phrase(self):
        for note in ('[Music]', '(sighs)', '*laughs*'):
            for written, heard in (('2 dollars and 50 cents', '$2.50'), ('2 US dollars and 50 cents', '$2.50'),
                                   ('5 dollars and 50 cents to 6 dollars and 50 cents', '$5.50 to $6.50')):
                with self.subTest(note=note, written=written):
                    result = get_speech_comparison(
                        f'The soldier paid {written} and the village cheered loudly.',
                        f'The soldier paid {heard} and {note} the village cheered loudly.')
                    self.assertEqual([], get_corroborated_regions(result, result))

    def test_a_dollar_name_outside_the_table_cannot_confirm_a_changed_currency(self):
        line = 'The broker paid {} at the market that afternoon.'
        for written, heard, count in (
                ('US$500', '500 American dollars', 0), ('US$5 million', '5 million American dollars', 0),
                ('J$500', '500 Jamaican dollars', 0), ('J$500', 'J 500 dollars', 0),
                ('BZ$500', '500 Belize dollars', 0), ('NT$500', '500 Taiwan dollars', 0),
                ('S$500', '500 Singaporean dollars', 0), ('500 Jamaican dollars', 'J$500', 0),
                ('500 American dollars', '$500', 0), ('500 American dollars', 'US$500', 0),
                ('USD 500', '500 US dollars', 0), ('CAD 5 million', '5 million Canadian dollars', 0),
                # Style guides also shorten the country name in front of the amount.
                ('Can$500', '500 Canadian dollars', 0), ('Cdn. $500', '500 Canadian dollars', 0),
                ('Aus$5 million', '5 million Australian dollars', 0), ('USD3,200', '3,200 US dollars', 0),
                ('$A3,200', '3,200 Australian dollars', 0), ('USD4.75', '4.75 US dollars', 0),
                ('$A3 million', '3 million Australian dollars', 0), ('USD3 million', '3 million US dollars', 0),
                ('500 Canadian dollars', 'Can$500', 0), ('U.S. $500/week', '$500 U.S. a week', 0),
                # A currency the table knows is evidence of a change, and so is a lost code.
                ('US$500', '500 Canadian dollars', 1), ('J$500', '500 Canadian dollars', 1),
                ('USD 500', '500 Canadian dollars', 1), ('usher 500', 'usher 500 US dollars', 1),
                ('Can$500', '500 US dollars', 1), ('Aus$500', '500 Canadian dollars', 1),
                ('USD3 million', '3 million Canadian dollars', 1), ('SRD 500', '500 Singapore dollars', 1),
                ('a $500 note', 'a 500 Australian dollars note', 1), ('U. S. $500', '500 Singapore dollars', 1),
                ('J$500', '500 dollars', 1), ('J$500', '500. Jamaican dollars', 1)):
            with self.subTest(written=written, heard=heard):
                result = get_speech_comparison(line.format(written), line.format(heard))
                self.assertEqual(count, len(get_corroborated_regions(result, result)))

    def test_only_the_last_period_in_a_currency_initialism_is_optional(self):
        from speech_numbers import _SPOKEN_CURRENCIES
        for code in _SPOKEN_CURRENCIES:
            if len(code) == 1:
                continue
            dotted = '.'.join(code)
            for prefix in (code, dotted, dotted + '. '):
                self._assert_currency_reading(prefix + '$5 million', f'5 million {dotted} dollars', split=False)
                self._assert_currency_reading(prefix + '$5 million', f'5 million. {dotted} dollars', split=True)
            spaced = dotted.replace('.', '. ')
            self._assert_currency_reading(code + '$5', f'5 {spaced} dollars', split=True)
            self._assert_currency_reading('£5', f'5 {dotted} dollars', split=True)
            wrong = 'CAD' if code == 'US' else 'US'
            self._assert_currency_reading(wrong + '$5', f'5 {dotted} dollars', split=True)

    def test_explicit_currency_conflicts_require_the_same_observed_denomination_and_position(self):
        line = 'The broker earned {} at the market that afternoon.'

        def compare(source, reading):
            return get_speech_comparison(line.format(source), line.format(reading))

        for source, heard, other in (('£5', '$5', '€5'), ('€5', '£5', '$5'),
                                      ('US$5', '£5', '€5'), ('£5', 'US$5', 'CAD$5'),
                                      ('CAD$5', 'US$5', 'AU$5'), ('U.S.$5', 'CA$5', 'SG$5'),
                                      ('-$5', '-£5', '-€5'), ('$-5', '£-5', '€-5')):
            with self.subTest(source=source, heard=heard):
                result = compare(source, heard)
                self.assertEqual(['replace'], [r['kind'] for r in get_corroborated_regions(result, result)])
                self.assertEqual('currency_symbol_mismatch', result['differences'][-1]['internal_defect'])
                self.assertEqual([], get_corroborated_regions(result, compare(source, other)))
                self.assertEqual([], get_corroborated_regions(result, compare(source, source)))
                self.assertEqual('no_transcript_difference', compare(source, source)['status'])
        first = compare('£5 and £5', '$5 and £5')
        second = compare('£5 and £5', '£5 and $5')
        self.assertEqual([], get_corroborated_regions(first, second))
        for a, b in (('CA$5','C$5'), ('A$5','AU$5'), ('SG$5','S$5'), ('CAD$5','$5'),
                     ('£5','€6'), ('£5','5'), ('£5','£5 [music.]')):
            self.assertEqual([], get_material_regions(compare(a, b)))
        first = compare('£5', 'CAD$5')
        second = compare('£5', 'C.A.$5')
        self.assertEqual([['CAD$5']], [r['observed_tokens'] for r in get_corroborated_regions(first, second)])
        for regions, material in (([(3, 4)], False), ([(2, 3)], True)):
            result = get_speech_comparison(line.format('£5'), line.format('€5'), ambiguous_expected_regions=regions)
            self.assertEqual(material, bool(get_material_regions(result)))

    def test_a_currency_unit_cannot_confirm_a_separate_phrase_with_the_same_words(self):
        line = 'I paid {} before the market closed.'

        def compare(reading):
            return get_speech_comparison(line.format('£5'), line.format(reading))

        unit = compare('5 Hong Kong dollars')
        self.assertEqual([], get_corroborated_regions(unit, compare('HK$5')))
        self.assertEqual(1, len(get_material_regions(unit)))
        for phrase in ('5. Hong Kong dollars', '5 bright Hong Kong dollars', 'Hong Kong dollars 5'):
            other = compare(phrase)
            self.assertEqual(1, len(get_corroborated_regions(other, other)))
            self.assertEqual([], get_corroborated_regions(unit, other))
            self.assertEqual([], get_corroborated_regions(other, unit))
        self._assert_currency_agreement('£5', '5 United States dollars', '5 U.S dollars', 1)
        self._assert_currency_agreement('£5', '5 Hong Kong dollars', '5 Canadian dollars', 0)
        self._assert_currency_agreement('£5', '5 euros', '5. euros', 0)
        self._assert_currency_agreement('£5', '5 euros', 'euros 5', 0)
        self._assert_currency_agreement('5', 'US dollars 5', 'US dollars 5', 1)
        first, = get_speech_comparison('£5', '[music] dollars 5')['differences']
        self.assertEqual(['dollars'], first['material_observed_tokens'])
        self.assertNotIn('numeric_normalization', first['ambiguity'])

    def _assert_currency_agreement(self, source, first, second, count):
        line = 'The broker earned {} at the market that afternoon.'
        with self.subTest(source=source, first=first, second=second):
            reports = [get_speech_comparison(line.format(source), line.format(reading))
                       for reading in (first, second)]
            for primary, confirmation in (reports, reports[::-1]):
                self.assertEqual(count, len(get_corroborated_regions(primary, confirmation)))

    def test_currency_agreement_does_not_depend_on_amount_bounds(self):
        for first, second in (
            ('more than €5', 'less than €5'),
            ('not more than €5', 'more than €5'),
            ('fewer than €5', 'above €5'),
            ('€5 or more', '€5 or less'),
            ('up to €5', '€5'),
            ('no less than €5', '€5'),
            ('more than minus €5', 'less than minus €5'),
            ('€5+', '€5'),
            ('€5+', '+€5'),
            ('$5+ CAD', '$5 CAD'),
        ):
            self._assert_currency_agreement('£5', first, second, 1)
        self._assert_currency_agreement('£5', 'more than CAD $5', 'less than $5 AUD', 0)
        self._assert_currency_agreement('£5', 'at least €5', 'at least 5 euros', 0)
        self._assert_currency_agreement('£5.25', '€5.25+', '€5.25', 1)
        self._assert_currency_agreement('£5', '+€5', '€5', 1)
        self._assert_currency_agreement('£5', 'at least CAD $5', 'at least CAD $5', 1)

    def test_apostrophe_grouping_preserves_dollar_codes(self):
        for digits in ("5'000", '5’000', '5’000.25'):
            with self.subTest(digits=digits):
                self._assert_currency_agreement(f'£{digits}', f'${digits} CAD', f'CAD ${digits}', 1)
                self._assert_currency_agreement(f'£{digits}', f'${digits} CAD', f'${digits} AUD', 0)

    def test_adjacent_currency_evidence_stops_at_a_clause_break(self):
        self._assert_currency_agreement(
            '£5; 25 tickets were sold', '€5; 25 tickets were sold', '€5; 35 tickets were sold', 1)
        self._assert_currency_agreement(
            '£5. 25 tickets were sold', '€5. 25 tickets were sold', '€5. 35 tickets were sold', 1)
        self._assert_currency_agreement('£5.25', '€5.25', '€5.35', 1)

    def test_trailing_dollar_code_keeps_complete_localized_amount(self):
        for amount in ('5 000', '5\u202f000', '5٫25', '5٬000', '5/8', '5\u202f000٫25'):
            source = '£' + amount
            cad, aud = '$' + amount + ' CAD', '$' + amount + ' AUD'
            self._assert_currency_agreement(source, cad, aud, 0)
            self._assert_currency_agreement(source, cad, 'CAD $' + amount, 1)
        self._assert_currency_agreement('£5', '$5+ CAD', '$5+ AUD', 0)
        # The first swap is independent of the code on the second amount.
        self._assert_currency_agreement('£5', '$5–$6 CAD', '$5–$6 AUD', 1)
        self._assert_currency_agreement('£5–£6', '£5–$6 CAD', '£5–$6 AUD', 0)

    def test_grouped_amount_keeps_its_written_dollar_code_for_spoken_units(self):
        for amount in ("5'000", '5’000', '5\u202f000', '5\u00a0000', '5 000'):
            with self.subTest(amount=amount):
                same = f'{amount} New Taiwan dollars'
                different = f'{amount} Canadian dollars'
                self._assert_currency_agreement(f'NT${amount}', same, same, 0)
                self._assert_currency_agreement(f'NT${amount}', different, different, 1)

    def test_hyphenated_minor_amount_keeps_explicit_denomination(self):
        spelled = '€5 and twenty-five cents'
        for digits in ('€5 and 25 pence', '€5 and 25 penny'):
            self._assert_currency_agreement('£5', spelled, digits, 0)
            self._assert_currency_agreement('£5', digits, spelled, 0)
        self._assert_currency_agreement('£5', spelled, '€5 and 25 cents', 1)
        self._assert_currency_agreement('£5', '€5. Twenty-five cents', '€5. 25 pence', 1)

    def test_symbol_swaps_keep_recognizers_minor_unit_evidence(self):
        self._assert_currency_agreement('£5 and 25 pence',
                                        '€5 and 25 cents', '€5 and 25 pence', 0)
        self._assert_currency_agreement('£5', '€5 [music] and 25 cents', '€5 plus 30 pence', 0)
        self._assert_currency_agreement('£5', '€5 and 25 cents', '€5', 1)
        self._assert_currency_agreement('£5', '€5; 25 cents remained', '€5; 25 pence remained', 1)
        for code in ('CAD', 'C.A.D.'):
            self._assert_currency_agreement('£5', f'$5 {code} and 25 cents', 'CAD $5 and 25 pence', 0)
            self._assert_currency_agreement('£5', f'$5 {code} and 25 cents', 'CAD $5 and 30 cents', 1)
        self._assert_currency_agreement('£5 and 1 penny',
                                        '€5 and 1 cent', '€5 and 1 cents', 1)
        self._assert_currency_agreement('€5 and 1 cent',
                                        '£5 and 1 penny', '£5 and 1 pence', 1)

    def test_currency_swaps_require_the_same_code_but_allow_different_amounts(self):
        for first, second in (
            ('CAD +$5', 'AUD +$5'),
            ('CLP $5', 'ARS $5'),
            ('$5 CAD', '$5 USD'),
        ):
            self._assert_currency_agreement('£5', first, second, 0)
        for first, second in (
            ('€5 and 25 cents', '€5 and 50 cents'),
            ('€5 plus a quarter', '€5 plus a half'),
            ('±€5', '€5'),
            ('approximately €5', '€5'),
            ('CAD +$5', 'CA$5'),
            ('CAD −$5', 'CAD$-5'),
            ('$5 CAD', 'CAD$5'),
        ):
            self._assert_currency_agreement('£5', first, second, 1)
        self._assert_currency_agreement('£5,000,125', '€5,000,115', '€5,000,120', 1)
        self._assert_currency_agreement('£5,000,125', '€5,000,125', '€5,000,125', 1)
        self._assert_currency_agreement('£5 to £6', '€5 to €-6', '€5 to €+6', 2)
        self._assert_currency_agreement('£5 to £-6', '€5 to €-6', '€5 to €-6', 2)
        self._assert_currency_agreement('£5 and the clerk smiled',
                                        '€5 and the clerk smiled', '€5 and the clerk smiled', 1)

    def test_dollar_codes_keep_their_country_on_either_side_of_the_amount(self):
        for cad, usd in (('cad', 'usd'), ('CaD', 'UsD'), ('C.A.D.', 'U.S.D.'), ('c.a.d', 'u.s.d'),
                         ('CA', 'US'), ('C. A. D.', 'U. S. D.')):
            for gap in (' ', '\u202f', ' [music] '):
                first, other = '$5' + gap + cad, '$5' + gap + usd
                self._assert_currency_agreement('£5', first, other, 0)
                self._assert_currency_agreement('£5', first, 'CA$5', 1)
                self._assert_currency_agreement('£5', other, other, 1)
                self._assert_currency_agreement('£5', other, '5 U.S. dollars', 0)
            self._assert_currency_agreement('£5', cad + ' +$5', usd + ' +$5', 0)
        for amount in ('5.25', '5,000.25', '5 million'):
            self._assert_currency_agreement('£' + amount, '$' + amount + ' cad', '$' + amount + ' UsD', 0)
            self._assert_currency_agreement('£' + amount, '$' + amount + ' cad', 'CA$' + amount, 1)
        self._assert_currency_agreement('£5', '$5 clp', '$5 ars', 0)
        self._assert_currency_agreement('£5', '$5 ARS', '$5 ARS', 0)
        self._assert_currency_agreement('£5', '$5 C.L.P.', '$5 C.L.P.', 0)
        self._assert_currency_agreement('£5', 'clp $5', 'ars $5', 0)
        self._assert_currency_agreement('£5', 'CAD +$5 usd', 'CAD$5', 0)
        self._assert_currency_agreement('£5', 'CAD +$5 usd', 'US$5', 0)
        self._assert_currency_agreement('£5', 'CAD +$5 cad', 'CAD$5', 1)
        self._assert_currency_agreement('£5', 'CLP $5 CAD', 'CAD$5', 0)
        self._assert_currency_agreement('£5', 'at least CAD $-5', 'at least CAD $5', 1)
        self._assert_currency_agreement('£5', '-AUD +$5', 'AUD +$5', 1)
        self._assert_currency_agreement('£5', '-AUD +$5', 'AUD -$5', 1)
        self._assert_currency_agreement('£5', 'minus AUD +$5', 'AUD +$5', 1)
        self._assert_currency_agreement('£5 to £6', '$5 CAD to $6 CAD', 'CA$5 to CA$6', 2)
        self._assert_currency_agreement('pay us £5', 'pay us $5', 'pay us $5', 1)
        self._assert_currency_agreement('NET £5', 'NET $5', '$5', 1)
        self._assert_currency_agreement('£5', '$5 today', '$5', 1)
        source = '£5 was the amount on the bill.'
        dotted = get_speech_comparison(source, '$5 U.S.D. was the amount on the bill.')
        prefix = get_speech_comparison(source, 'US$5 was the amount on the bill.')
        self.assertEqual(1, len(get_corroborated_regions(dotted, prefix)))
        suffix = dotted['differences'][-1]
        self.assertEqual(['u', 's', 'd'], suffix['observed_tokens'])
        self.assertEqual([], suffix['material_observed_tokens'])
        self.assertIn('numeric_normalization', suffix['ambiguity'])
        prose = get_speech_comparison('She offered us £5 at the market.', 'She offered us $5 at the market.')
        self.assertEqual([['$5']], [row['observed_tokens'] for row in get_material_regions(prose)])
        extra = '$5 U.S.D. broken window outside'
        self._assert_currency_agreement('£5', extra, extra, 2)

    def test_confirmed_currency_swaps_are_independent_of_precision_and_signs(self):
        for mark in ('~', '±', '∓', '≈', '≃', '≅', 'about ', 'roughly ', 'approx. ', 'at least ', 'over '):
            self._assert_currency_agreement('£5', mark + '€5', '€5', 1)
            self._assert_currency_agreement('£5 to £6', '€5 to ' + mark + '€6', '€5 to €6', 2)
            self._assert_currency_agreement('£5 to £6', mark + '€5 to €6', '€5 to €6', 2)
        for first, second in (('€5±', '€5'), ('€5-', '€5+'), ('about €-5', 'about €+5'),
                              ('€5 and about 25 cents', '€5 and about 50 cents'),
                              ('€5 and 50 cents', '€5'), ('€5 and fifty cents', '€5 and forty cents')):
            self._assert_currency_agreement('£5', first, second, 1)
        for mark in ('±', '~', '≈'):
            self._assert_currency_agreement('£5 to 6', '€5 to ' + mark + '6', '€5 to 6', 1)
        self._assert_currency_agreement('£5.25', '€5.25', '€5.50', 1)
        self._assert_currency_agreement('£5.25', '€5.25', '€5.25', 1)
        self._assert_currency_agreement('£5,000,125', '€5,000.125', '€5,000.125', 1)
        self._assert_currency_agreement('£5-6', '€5-+6', '€5-+6', 1)
        self._assert_currency_agreement('£5 to £6', '€5-€6', '€5 to €6', 2)
        self._assert_currency_agreement('±£5', '€5', '€5', 1)
        self._assert_currency_agreement('£5', '±€5', '±€5', 1)
        self._assert_currency_agreement('£5', '€±5', '€5', 1)
        self._assert_currency_agreement('£5 and 25 pence', '€5 and 25 cents', '€5 and 25 euros', 1)
        self._assert_currency_agreement('£5 and 25 pence', '€5 and 25 cents', '€5 and 25 cents', 1)
        self._assert_currency_agreement('£5 to £6', '€5 to CAD -$6', '€5 to CAD +$6', 2)
        self._assert_currency_agreement('£5 to £6', '€5 to minus €6', '€5 to plus €6', 2)
        self._assert_currency_agreement('£5 to £6', '€5 to minus €6', '€5 to negative €6', 2)
        self._assert_currency_agreement('£5 to £6', '€5 to €+6', '€5 to €+6', 2)

    def test_currency_swaps_use_the_explicit_symbol_at_each_aligned_endpoint(self):
        for gap in (' to ', ' through ', '–', '-', ' — '):
            source = '£5' + gap + '£6'
            second = '£5' + gap + '€6'
            both = '€5' + gap + '€6'
            self._assert_currency_agreement(source, second, second, 1)
            self._assert_currency_agreement(source, both, both, 2)
            self._assert_currency_agreement(source, second, '£5' + gap + '$6', 0)
            self._assert_currency_agreement(source, both, '€5' + gap + '$6', 1)
            self._assert_currency_agreement(source, second, '£5' + gap + '6 euros', 0)
            self._assert_currency_agreement(source, '£7' + gap + '€6', '£8' + gap + '€6', 1)
            for code in ('US$', 'CAD $', 'U.S.$', 'USD $'):
                right = '£5' + gap + code + '6'
                both = code + '5' + gap + code + '6'
                self._assert_currency_agreement(source, right, right, 1)
                self._assert_currency_agreement(source, both, both, 2)
        self._assert_currency_agreement('£5.50', '€5,50', '€5.50', 1)
        self._assert_currency_agreement('£5', '€5', '€5. 6 joined', 1)
        self._assert_currency_agreement('£5', '€5', '€5 [music. 5]', 1)
        self._assert_currency_agreement('£five', '€five', '€five [music. five]', 1)
        self._assert_currency_agreement('£5--6', '€5 - -6', '€5–−6', 1)
        self._assert_currency_agreement('£5--6', '€5 - -6', '€5–+6', 1)
        self._assert_currency_agreement('£5 to 6', '€5 to 6', '€5–−6', 1)
        self._assert_currency_agreement('£5', '€5 [music] million', '€5 [pause] million', 1)
        self._assert_currency_agreement('£5 million', '€5 [music] million', '€5 million', 1)
        self._assert_currency_agreement('£5', '€-5', '€5', 1)
        self._assert_currency_agreement('£5', '€−5', '€−5', 1)

    def test_currency_symbols_and_spoken_units_never_corroborate_each_other(self):
        for tail in (' through 6', ' to six', ' to €6', '—+6', ' to ±6', '–€6', ' to CAD $6',
                     ' and 50 cents', ' and ½', ' & ½', '·8', '½', ' ½', ' 1/2', '/8', '⁄8', '∕8',
                     ' [music]/8', '٫8', '٬000', ',00,000', ' 00 000', ' 00 00 000', ' 000½',
                     '.5k', ' k', 'M', 'B', 'bn', '+', '＋', '﹢', '±', '-', '%', ' %', ':8', '∶8'):
            self._assert_currency_agreement('£5', '€5' + tail, '5 euros', 0)
        for mark in ('±', '∓', '~', '≈', 'approximately ', 'minus ', 'negative '):
            self._assert_currency_agreement('£5', mark + '€5', '5 euros', 0)
            self._assert_currency_agreement('£5', '€5', mark + '5 euros', 0)
        for code in ('CLP', 'ARS', 'COP', 'MXN', 'CAD', 'CÁD', 'USD', 'NZD', 'HKD', 'SGD', 'U.S.'):
            self._assert_currency_agreement('£5', code + ' $5', '5 dollars', 0)
        for source, symbol, unit in (
            ('£5', 'CAD +$5', '5 dollars'), ('£5', 'CAD ＄5', '5 Canadian dollars'),
            ('£5', '＄5', '5 dollars'), ('£5', '﹩5', '5 dollars'), ('€5', '￡5', '5 pounds'),
            ('£5', '€5', '6 euros'), ('£5', '€5', '5. Euros'), ('£5', '€5', '5 Canadian dollars'),
            ('£5', '(-€5)', 'minus [music] 5 euros'), ('£5', '€ [music] -5', '(minus 5 euros)'),
            ('£5/8', '€5/8', '5/8 euros'), ('£5,000', '€5.000', '5,000 euros'),
            ('£5.50', '€5.40', '5.50 euros'), ('£5 million', '€5 million', '5 euros million'),
            ('£5 million', '€5 million to 6 million', '5 million euros'),
            ('£5 and £5', '€5 and £5', '£5 and 5 euros'),
        ):
            self._assert_currency_agreement(source, symbol, unit, 0)
        self.assertTrue(get_speech_comparison('ID９ paid £5', 'ID9 paid £5')['differences'])

    @given(st.sampled_from((' ', '\t', '\u00a0', '\u1680', *(chr(i) for i in range(0x2000, 0x200b)),
                            '\u202f', '\u205f', '\u3000')))
    @example('\u2007')
    def test_mixed_currency_readings_stay_separate_across_horizontal_spaces(self, space):
        self._assert_currency_agreement('£5', '€5' + space + '000', '5 euros', 0)
        self._assert_currency_agreement('£5', '€5' + space + '00' + space + '000', '5 euros', 0)
        self._assert_currency_agreement('£5', 'U.S.' + space + '$5', '5 US dollars', 0)
        self._assert_currency_agreement('£5', 'U.' + space + 'S$5', '5 Singapore dollars', 0)

    def test_currency_prefixes_keep_combining_marks_through_dotted_initials(self):
        for code in ('U.كِ.', 'U.שָׁ.', 'كِ.U.', 'U.S\u0301.'):
            self._assert_currency_agreement('£5', code + ' $5', '5 dollars', 0)
            self._assert_currency_agreement('£5', code + '$5', '5 dollars', 0)
            self._assert_currency_agreement('£5', code + '$5', '5 US dollars', 0)
            self._assert_currency_agreement('£5 and £6', code + '$5 and U.S.$6', '5 dollars and 6 US dollars', 0)
        for code, name in (('A\u0301', 'Australian'), ('U.S\u0301', 'US'), ('CكِD', 'Canadian')):
            self._assert_currency_agreement('£5', code + '$5', '5 dollars', 0)
            self._assert_currency_agreement('£5', code + '$5', '5 ' + name + ' dollars', 0)
        # Inspect decomposed text too. Normal comparison composes A + acute into Á.
        for code, index in (('A\u0301', 1), ('U.S\u0301.', 2), ('U.S\u0301', 2)):
            text = code + '$5'
            rows = comparison_module.get_word_tokens(text)
            self.assertEqual({index: (0, None)}, comparison_module._get_dollar_prefixes(text, rows))
        self._assert_currency_agreement('£5', 'U.S. $5', '5 US dollars', 0)
        self._assert_currency_agreement('£5', '[music]$5', '5 dollars', 0)
        self._assert_currency_agreement('كَتَبَ £5', 'كَتَبَ U.S.$5', 'كَتَبَ US$5', 1)

    def test_currency_readings_still_respect_breaks_in_the_amount(self):
        for source, reading in (('€5–€6', '5–6 euros'), ('€5 – €6', '5 – €6 euros'),
                                ('€5 — £6', '5 — 6 pounds'), ('€5:8', '5:8 euros'),
                                ('€5∶8', '5∶8 euros'), ('€5：8', '5：8 euros'),
                                ('£5 [pause] million', '5 million pounds')):
            self._assert_currency_agreement(source, reading, reading, 0)
        self._assert_currency_agreement('€5:8', '5:8. euros', '5:8. euros', 1)
        for gap in (' - -', '–+', '–−', ' to -', ' to minus ', ' to plus ', '−+', '－﹣',
                    ' to positive ', ' to negative ', '–positive ', '−minus ', ' to ＋'):
            self._assert_currency_agreement('£5', '€5' + gap + '6', '5 euros', 0)
            self._assert_currency_agreement('€5' + gap + '6', '5' + gap + '6 euros', '5' + gap + '6 euros', 0)
        self._assert_currency_agreement('€5--6-7', '5-6--7 euros', '5-6--7 euros', 1)
        self._assert_currency_agreement('€5--6', '5-+6 euros', '5-+6 euros', 1)
        self._assert_currency_agreement('€5–+6', '5–-6 euros', '5–-6 euros', 1)
        self._assert_currency_agreement('€5 - -6', '5 - -6. euros', '5 - -6. euros', 1)

    def test_dotted_and_plain_dollar_lookalikes_cannot_identify_a_currency(self):
        # Cyrillic Es and A resemble Latin C and A. Long s folds to ASCII s.
        for code in ('U.С.', 'C.А.', 'C.А.D.', 'C.A.D.D.', 'U.ſ.', 'ſ', 'R.S.', 'ك', 'كِ', 'A.₁.'):
            self._assert_currency_agreement('£5', code + '$5', '5 dollars', 0)
            self._assert_currency_agreement('£5', code + '$5', code + '$5', 0)
            self._assert_currency_agreement(code + '$5', '$5', '5 dollars', 0)
        self._assert_currency_agreement('£5', 'US$5', '5 U.ſ. dollars', 0)
        self._assert_currency_agreement('£5', 'US$5', '5 Uſ dollars', 0)
        self._assert_currency_agreement('£5', 'U.ſ.$5', '5 US dollars', 0)
        self._assert_currency_agreement('£5', 'ſ$5', '5 Singapore dollars', 0)
        self._assert_currency_agreement('£5', 'U.S.$5', '5 US dollars', 0)
        self._assert_currency_agreement('£5', 'C.A.$5', '5 Canadian dollars', 0)
        self._assert_currency_agreement('£5', 'ABC.X$5', 'ABC.X$5', 0)
        self._assert_currency_agreement('US$5', '5 U.ſ. dollars', '5 U.ſ. dollars', 1)

    def test_currency_symbols_agree_across_signs_quotes_and_notes(self):
        self._assert_currency_agreement('£5', 'minus €5', '€-5', 1)
        for reading in (' (-€5)', ' (€−5)', ' “€-5”', ' "-€5"', ' -€5', ' € [music] -5',
                        ' -€ [music] 5', ' “−€5”', '; -€5'):
            self._assert_currency_agreement('£5', reading, '€-5', 1)
            self._assert_currency_agreement('£5', reading, '€5', 1)
        for reading in (' "-CAD$5"', ' CAD$ [music] -5', ' (-CAD$5)', ' CAD$−5'):
            self._assert_currency_agreement('£5', reading, '5 Canadian dollars', 0)
            self._assert_currency_agreement('£5', reading, 'CAD$-5', 1)

    def test_unknown_currency_prefixes_never_identify_a_bare_dollar(self):
        line = 'I paid {} before the market closed.'

        def compare(source, reading):
            return get_speech_comparison(line.format(source), line.format(reading))

        dollars = compare('£5', '5 dollars')
        for code in ('R', 'MX', 'Mex', 'Arg', 'ABCD', 'A₁', 'U.С.', 'C.A.Ｄ.'):
            with self.subTest(code=code):
                amount = code + '$5'
                unknown = compare('£5', amount)
                self.assertEqual([], get_corroborated_regions(unknown, dollars))
                self.assertEqual([], get_corroborated_regions(unknown, unknown))
                self.assertEqual([], get_corroborated_regions(compare(amount, '$5'), compare(amount, '5 dollars')))
                self.assertEqual([], get_material_regions(compare(amount, '£5')))
                for result in (compare(amount, '5 dollars'), compare('5 dollars', amount)):
                    self.assertFalse(any('numeric_normalization' in b['ambiguity'] for b in result['differences']))
                cued = code + '$ [music] 5'
                self.assertEqual([], get_corroborated_regions(compare(cued, '$5'), compare(cued, '5 dollars')))
                self.assertEqual([], get_corroborated_regions(compare('£5', cued), dollars))
        for code, name in (('S', 'Singapore'), ('NT', 'New Taiwan'), ('AU', 'Australian'),
                           ('CAD', 'Canadian'), ('HK', 'Hong Kong'), ('US', 'US')):
            specific = compare('£5', code + '$5')
            self.assertEqual([], get_corroborated_regions(specific, dollars))
            self.assertEqual([], get_corroborated_regions(specific, compare('£5', f'5 {name} dollars')))

    def test_saved_currency_comparisons_still_compare_the_reported_regions(self):
        line = 'I paid {} before the market closed.'
        source = line.format('£5')
        legacy = json.loads(json.dumps(get_speech_comparison(source, line.format('€5'))))
        legacy['differences'][0]['currency_conflict'] = {'amount': 2, 'observed_sign': '€'}
        for reading, agree in (('5 euros', False), ('€5', True), ('€−5', True)):
            current = json.loads(json.dumps(get_speech_comparison(source, line.format(reading))))
            self.assertEqual(agree, bool(get_corroborated_regions(legacy, current)), reading)
            self.assertEqual(agree, bool(get_corroborated_regions(current, legacy)), reading)

    def test_currency_conflicts_respect_the_projected_amount_and_signed_spacing(self):
        line = 'I paid {} before the market closed.'
        for reading in ('€5 [music] million', '5 million euros'):
            for span, protected in (((3, 4), True), ((4, 5), False)):
                result = get_speech_comparison(line.format('£5 million'), line.format(reading),
                                               ambiguous_expected_regions=[span])
                self.assertEqual(protected, not get_material_regions(result), (reading, span))
        for sign in ('-', '−'):
            source = line.format(f'£ {sign} 5')
            same = get_speech_comparison(source, line.format('5 pounds'))
            self.assertIn('numeric_normalization', same['differences'][0]['ambiguity'])
            for reading in (f'$ {sign} 5', '5 dollars'):
                for regions, material in (([(2, 3)], False), ([(1, 2)], True)):
                    result = get_speech_comparison(source, line.format(reading), ambiguous_expected_regions=regions)
                    self.assertEqual(material, bool(get_material_regions(result)), (sign, reading, regions))

    def test_article_starts_an_amount_only_before_a_scale_or_fraction(self):
        for amount in ('a hundred', 'a quarter million', 'a half', 'a thousand'):
            line = 'The broker earned {}' + amount + ' at the market that afternoon.'
            result = get_speech_comparison(line.format('£'), line.format('€'))
            self.assertEqual(['replace'], [r['kind'] for r in get_material_regions(result)])
        for word in ('a book', 'guide', 'a'):
            line = 'The guide found this marker today {}' + word
            self.assertEqual([], get_material_regions(get_speech_comparison(line.format('$'), line.format('£'))))

    def test_currency_conflicts_share_the_block_limit_and_short_line_policy(self):
        for count in (1, 5, 6, MAX_BLOCKS):
            with self.subTest(count=count):
                result = get_speech_comparison('£5 ' * count, '$5 ' * count)
                self.assertEqual(count, len(result['differences']))
                self.assertEqual(0, result['matched_words'])
                self.assertEqual(count, result['unmatched_expected'])
                self.assertEqual(count, result['unmatched_observed'])
                self.assertEqual(count if count >= 6 else 0, len(get_material_regions(result)))
                for i, block in enumerate(result['differences']):
                    self.assertEqual((i, i + 1, i, i + 1), (block['expected_from'], block['expected_to'],
                                                             block['observed_from'], block['observed_to']))
                    self.assertEqual(('£5', '$5'), (block['expected'], block['observed']))
        for a, b in (('£5 ', '€5 '), ('first ', 'last ')):
            with self.assertRaisesRegex(SpeechComparisonUnavailable, 'diagnostic_block_limit'):
                get_speech_comparison(a + '£5 ' * MAX_BLOCKS, b + '$5 ' * MAX_BLOCKS)

    def test_signed_amounts_ranges_and_compounds_still_allow_the_unit(self):
        line = 'She collected {} before lunch at the market.'
        for amount in ('-500 million', '−500 million', '−five million', '20-30 million', '20‐30 million',
                       '20‑30 million', '20‒30 million', '20–30 million', '20 – 30 million',
                       '20 to 30 million', '20.5–30.5 million', '20,000–30,000', 'twenty-five', 'five‑million'):
            self._assert_currency_reading('£' + amount, amount + ' British pounds', split=False)
        for symbol, full in (('£5', '5-pound'), ('£five million', 'five-million-pound'),
                             ('£20–30 million', '20 to 30 million British pounds')):
            result = get_speech_comparison(line.format(symbol), line.format(full))
            self.assertEqual([], get_corroborated_regions(result, result))
        for split in ('20–30 million–British pounds', '−500 million-British pounds',
                      '20 to 30 million. British pounds', '20–30 million [music]–British pounds'):
            symbol = '£' + split.split(' million')[0] + ' million'
            result = get_speech_comparison(line.format(symbol), line.format(split))
            self.assertEqual(['insert'], [r['kind'] for r in get_corroborated_regions(result, result)])

    def test_figure_dashes_only_join_digits_and_not_hashtags(self):
        line = 'She posted {} before lunch at the market.'
        for dash in ('‒', '—', '―', '−', ' - ', ' ‑ ', ' – '):
            for tag in ('winning', '7'):
                for full in (f'hash{dash}tag {tag}', f'hashtag{dash}{tag}'):
                    with self.subTest(full=full):
                        result = get_speech_comparison(line.format('#' + tag), line.format(full))
                        self.assertEqual(['insert'], [r['kind'] for r in get_corroborated_regions(result, result)])

    def test_a_nearby_digit_cannot_hide_a_dash_in_the_written_amount(self):
        for dash in ('—', '―', '−', '--', ' - ', '–', '‒'):
            self._assert_currency_reading(f'£5{dash}million', '5 million British pounds', split=True)
            self._assert_currency_reading('500', f'500{dash}British pounds', split=True)
        for dash in ('—', '―', '−', '--'):
            self._assert_currency_reading(f'£20{dash}30', '20 30 British pounds', split=True)

    def test_closing_an_isolate_also_closes_its_nested_embeddings(self):
        for isolate in ('\u2066', '\u2067', '\u2068'):
            for inner in ('\u202a', '\u202b', '\u202d\u202e', '\u202d\u202c',
                          '\u202b\u2067\u202e\u2069\u202c'):
                self.assertEqual(['british'], comparison_module.get_comparison_tokens(f'Brit{isolate}{inner}i\u2069sh'))
                for punctuation in ('', '.'):
                    with self.subTest(isolate=isolate, inner=inner, punctuation=punctuation):
                        text = f'The guide paid {isolate}{inner}500\u2069{punctuation} British pounds at lunch.'
                        heard = 'The guide paid £500 at lunch.'
                        prepared = get_speech_normalization(text)
                        for expected in (text, prepared['text']):
                            result = get_speech_comparison(expected, heard)
                            self.assertEqual(bool(punctuation), bool(get_corroborated_regions(result, result)))
        for controls in ('\u202a500\u2069', '\u2066500\u202c\u2069', '\u202a\u2066500\u202c\u2069\u202c'):
            result = get_speech_comparison(f'The guide paid {controls} British pounds at lunch.',
                                           'The guide paid £500 at lunch.')
            self.assertEqual(['delete'], [r['kind'] for r in get_corroborated_regions(result, result)])

    def test_source_spelling_can_be_projected_but_speech_must_still_be_valid(self):
        locate = comparison_module.get_reading_break_positions
        for name in ('За́ря', 'Za̸ra', 'a⃝', 'میِنا'):
            with self.subTest(name=name):
                trace = [dict(type='structural_break'), dict(type='pronunciation_lexicon',
                         substitutions=[dict(name=name, spoken='five million')])]
                self.assertEqual((2,), locate(name + '·British pounds', 'five million British pounds', trace))
                self.assertEqual((), locate('Other·British pounds', 'five million British pounds', trace))
        for bad in ('За́ря', 'Za̸ra', 'a⃝'):
            with self.assertRaisesRegex(SpeechComparisonUnavailable, 'unsupported_combining_notation'):
                locate(bad + '·British pounds', bad + ' British pounds', [dict(type='structural_break')])
            with self.assertRaisesRegex(SpeechComparisonUnavailable, 'unsupported_combining_notation'):
                get_speech_comparison('Zara', bad)

    def test_preparation_preserves_only_recorded_separator_gaps(self):
        from speech_policy import SCENE_BREAK_CHARS
        locate=comparison_module.get_reading_break_positions
        for sign in (*sorted(SCENE_BREAK_CHARS),'†','‡','☆☆','🦋🦋','❤️❤️','⭐️⭐️','❤⭐️',
                     '★\u00ad☆','🦋\u2060🦋','★~☆'):
            with self.subTest(sign=sign):
                source=f'Five million{sign}British pounds.'
                prepared=get_speech_normalization(source)
                self.assertEqual((2,),locate(source,prepared['text'],prepared['transformations']))
                self.assertEqual((),locate(source,prepared['text'],[]))
        for source,positions in (
                ('Five†million·British‡pounds|today.',(1,2,3,4)),
                ('♪ Five mil~lion†British pounds ♪',(2,)),
                ('Five mil\u00adlion‡British pounds.',(2,)),
                ('Five million~ British pounds.',()),
                ('Five million *British* _pounds_ today.',()),
                ('*Five* million _British_ pounds·today.',(4,)),
                ('Five million *** british pounds.',(2,)),
                ('Five million _ _ _ british pounds.',(2,)),
                ('Five million,*** british pounds.',(2,)),
                ('Five million ❤ British pounds.',()),
                ('Five million ❤️ heart pounds·today.',(5,)),
                ('They sang one more ❤️ heart.',()),
                ('Five million & British pounds.',()),
                ('She paid CAD$5.50 on 12/31/2020.',()),
                ('Copyright © five million British pounds.',())):
            with self.subTest(source=source):
                prepared=get_speech_normalization(source)
                self.assertEqual(positions,locate(source,prepared['text'],prepared['transformations']))
        scene=[dict(type='structural_break')]
        self.assertEqual((),locate(None,'a b',[]))
        self.assertEqual((),locate('a†b','a b',[dict(type='dropped_reference_mark',symbol='‡')]))
        self.assertEqual((),locate('a·b','a b',[dict(type='collapsed_spacing')]))
        self.assertEqual((),locate('a|b','a b',scene))
        self.assertEqual((),locate('a *b* _c_','a b c',scene))
        self.assertEqual((),locate('a·b','c d',scene))
        # An unrelated sign or an unchanged token sequence needs no alignment grid.
        self.assertEqual((),locate('a '*(MAX_TOKENS+1),'a',scene))
        self.assertEqual((),locate('·'+'a '*1024,'b '*1024,scene))
        self.assertEqual((1,),locate('a·'+'a '*1023,'a '*1024,scene))

    def test_internal_checks_keep_the_short_line_and_uncertain_number_limits(self):
        for expected, heard, regions in [
                ('Close the old garden gate.','Close the old banana garden gate.',0),
                ('Close the old wooden garden gate.','Close the old banana wooden garden gate.',1),
                ('Close the old wooden garden gate.','Close the old seven wooden garden gate.',0)]:
            with self.subTest(heard=heard):
                self.assertEqual(regions,len(get_material_regions(get_speech_comparison(expected,heard))))
        block,=get_speech_comparison('The calm guide quietly noticed the quiet garden gate.',
            'The calm guide quietly velvet orbit the noticed the quiet garden gate.')['differences']
        self.assertEqual(['velvet','orbit','the'],block['observed_tokens'])
        self.assertEqual('junk_insertion',block['internal_defect'])
        source='The calm guide quietly noticed the quiet garden gate.'
        block,=get_speech_comparison(source,source.replace(
            'noticed','noticed calm to garden from quiet you he'))['differences']
        self.assertNotIn('internal_defect',block)

    def test_a_written_sound_note_is_not_a_junk_word(self):
        first,second='She stopped at the old door.','Then she turned and walked slowly back again.'
        for note in ('[Music]','(sighs)','*laughs*','(...) (...) [Music]','[the old door creaks]'):
            with self.subTest(note=note):
                result=get_speech_comparison(f'{first} {second}',f'{first} {note} {second}')
                self.assertEqual('review',result['status'])
                self.assertEqual([],get_material_regions(result))
        bg_src='She stood in the quiet room and waited to hear the footsteps outside the door.'
        for bg_heard in (
                'She stood in the quiet room (in the background) and waited to hear the footsteps outside the door.',
                'She stood in the quiet room (in the background) the and waited to hear the footsteps outside the door.'):
            with self.subTest(bg_heard=bg_heard):
                self.assertEqual([],get_material_regions(get_speech_comparison(bg_src,bg_heard)))
        hall_src='She stood in the quiet hall and waited for the music to fade away.'
        self.assertEqual([],get_material_regions(get_speech_comparison(
            hall_src,'She stood in the quiet hall [music in the background] and waited for the music to fade away.')))
        door_src='She opened the door and walked down the dark hall to the garden gate.'
        self.assertEqual([],get_material_regions(get_speech_comparison(
            door_src,'She opened the door and (the door creaks) walked down the dark hall to the garden gate.')))
        repeat_src=('The calm guide quietly noticed the quiet garden gate beside the old stone wall '
                    'before leaving today.')
        repeat_after_note=('The calm guide quietly noticed the quiet garden gate [sighs] '
                           'the quiet garden gate beside the old stone wall before leaving today.')
        self.assertEqual('repeated_phrase',
            get_speech_comparison(repeat_src,repeat_after_note)['differences'][0]['internal_defect'])
        for heard in (f'{first} Music {second}',f'{first} [Music] Music {second}',
                      f'{first} Music [Music] {second}',f'{first} [Music] stopped at the old {second}'):
            with self.subTest(heard=heard):
                self.assertEqual(1,len(get_material_regions(
                    get_speech_comparison(f'{first} {second}',heard))))
        self.assertEqual(1,len(get_material_regions(
            get_speech_comparison(f'{first} {second}',
                                  f'{first} [Music] {second}'.replace('slowly ','slowly music ')))))
        result=get_speech_comparison('She waited by the river for the guide.',
                                     'She waited [soft music] banana by the river for the guide.')
        self.assertEqual('junk_insertion',result['differences'][0].get('internal_defect'))
        accented=f'{first} Cafe\u0301 cafe\u0301 cafe\u0301. {second}'
        self.assertEqual([],get_material_regions(get_speech_comparison(accented,
            accented.replace('She stopped','She [Music] stopped').replace(
                'Then she','(sighs) Then she'))))

    def test_internal_repeated_phrase_below_global_ratio_is_material(self):
        source=('The calm guide quietly noticed the quiet garden gate beside the old stone wall '
                'before leaving today.')
        heard=('The calm guide quietly noticed the quiet garden gate the quiet garden gate beside '
               'the old stone wall before leaving today.')
        result=get_speech_comparison(source,heard)
        self.assertEqual(1,len(result['differences']))
        block=result['differences'][0]
        self.assertEqual('insert',block['kind'])
        self.assertEqual('repeated_phrase',block['internal_defect'])
        self.assertEqual(['the','quiet','garden','gate'],block['observed_tokens'])
        self.assertLess(len(block['observed_tokens'])/result['expected_words'],.3)
        material=get_material_regions(result)
        self.assertEqual([dict(kind='insert',expected_from=block['expected_from'],
            expected_to=block['expected_to'],expected_tokens=[],
            observed_tokens=['the','quiet','garden','gate'])],material)
        self.assertEqual(material,get_corroborated_regions(result,result))
        two_words=get_speech_comparison(source,
            'The calm guide quietly noticed the quiet garden gate quiet garden beside the old '
            'stone wall before leaving today.')
        self.assertEqual([],get_material_regions(two_words))
        half_overlap=get_speech_comparison(source,
            'The calm guide quietly noticed the quiet to from the quiet garden gate beside the '
            'old stone wall before leaving today.')
        half_block=half_overlap['differences'][0]
        self.assertEqual('repeated_phrase',half_block['internal_defect'])
        self.assertEqual(['the','quiet','to','from'],half_block['observed_tokens'])
        self.assertEqual(1,len(get_material_regions(half_overlap)))

    def test_internal_dropped_phrase_below_global_ratio_is_material(self):
        source=('The calm guide quietly noticed the quiet garden gate beside the old stone wall '
                'before leaving today.')
        heard=('The calm guide quietly noticed the quiet beside the old stone wall before '
               'leaving today.')
        result=get_speech_comparison(source,heard)
        self.assertEqual(1,len(result['differences']))
        block=result['differences'][0]
        self.assertEqual('delete',block['kind'])
        self.assertEqual('dropped_phrase',block['internal_defect'])
        self.assertEqual(['garden','gate'],block['expected_tokens'])
        self.assertLess(len(block['expected_tokens'])/result['expected_words'],.3)
        material=get_material_regions(result)
        self.assertEqual(1,len(material))
        self.assertEqual('delete',material[0]['kind'])
        self.assertEqual(['garden','gate'],material[0]['expected_tokens'])
        self.assertEqual(block['expected_from'],material[0]['expected_from'])
        self.assertEqual(material,get_corroborated_regions(result,result))
        exact_words=get_speech_comparison(source,
            'The calm guide quietly noticed the quiet garden gate beside the wall before '
            'leaving today.')
        exact_material=get_material_regions(exact_words)
        self.assertEqual(1,len(exact_material))
        self.assertEqual(['old','stone'],exact_material[0]['expected_tokens'])
        tail=get_speech_comparison(source,
            'The calm guide quietly noticed the quiet garden gate beside the old stone wall '
            'before.')
        self.assertEqual([],get_material_regions(tail))
        head=get_speech_comparison(source,
            'quietly noticed the quiet garden gate beside the old stone wall before leaving '
            'today.')
        self.assertEqual([],get_material_regions(head))
        single=get_speech_comparison(source,
            'The calm guide quietly noticed the quiet gate beside the old stone wall before '
            'leaving today.')
        self.assertEqual([],get_material_regions(single))
        short_source=('The calm guide quietly noticed the quiet old wall beside the garden gate '
                      'before leaving today.')
        short_heard=('The calm guide quietly noticed the quiet beside the garden gate before '
                     'leaving today.')
        self.assertEqual([],get_material_regions(
            get_speech_comparison(short_source,short_heard)))
        long_single_source=('The calm guide quietly noticed the quiet garden elephant gate '
                            'beside the old stone wall before leaving today.')
        long_single_heard=('The calm guide quietly noticed the quiet garden gate beside the old '
                           'stone wall before leaving today.')
        self.assertEqual([],get_material_regions(
            get_speech_comparison(long_single_source,long_single_heard)))
        self.assertEqual([],get_material_regions(get_speech_comparison(
            'The elephant walked along the river bank today.',
            'The walked along the river bank today.')))
        two_changes=get_speech_comparison(
            'The grey guide noticed the old stone wall beside the river.',
            'The gray guide noticed the wall beside the river.')
        first,second=two_changes['differences']
        self.assertNotIn('internal_defect',first)
        self.assertEqual('dropped_phrase',second['internal_defect'])
        self.assertEqual(['old','stone'],get_material_regions(two_changes)[0]['expected_tokens'])
        lead_num=get_speech_comparison(
            'twenty five garden gates stood beside the old stone wall before leaving today.',
            'stood beside the old stone wall before leaving today.')
        self.assertEqual('dropped_phrase',lead_num['differences'][0]['internal_defect'])
        self.assertEqual([dict(kind='delete',expected_from=2,expected_to=4,
            expected_tokens=['garden','gates'],observed_tokens=[])],
            get_material_regions(lead_num))
        trail_num=get_speech_comparison(
            'The calm guide quietly noticed the old stone wall garden gates twenty five.',
            'The calm guide quietly noticed the old stone wall.')
        self.assertEqual('dropped_phrase',trail_num['differences'][0]['internal_defect'])
        self.assertEqual([dict(kind='delete',expected_from=9,expected_to=11,
            expected_tokens=['garden','gates'],observed_tokens=[])],
            get_material_regions(trail_num))
        two_parts=get_speech_comparison(
            'The calm guide quietly noticed garden gates seven old walls before leaving today.',
            'The calm guide quietly noticed walls before leaving today.')
        self.assertEqual([['garden','gates']],
            [region['expected_tokens'] for region in get_material_regions(two_parts)])
        lead_digit=get_speech_comparison(
            '5 garden gates stood beside the old stone wall before leaving today.',
            'stood beside the old stone wall before leaving today.')
        self.assertEqual('dropped_phrase',lead_digit['differences'][0]['internal_defect'])
        self.assertEqual([dict(kind='delete',expected_from=1,expected_to=3,
            expected_tokens=['garden','gates'],observed_tokens=[])],
            get_material_regions(lead_digit))

    def test_internal_junk_word_triggers_material_and_slips_do_not(self):
        source=('The calm guide quietly noticed the quiet garden gate beside the old stone wall '
                'before leaving today.')
        heard=('The calm guide quietly noticed the quiet garden banana gate beside the old '
               'stone wall before leaving today.')
        result=get_speech_comparison(source,heard)
        self.assertEqual(1,len(result['differences']))
        block=result['differences'][0]
        self.assertEqual('insert',block['kind'])
        self.assertEqual('junk_insertion',block['internal_defect'])
        self.assertEqual(['banana'],block['observed_tokens'])
        self.assertLess(len(block['observed_tokens'])/result['expected_words'],.3)
        material=get_material_regions(result)
        self.assertEqual([dict(kind='insert',expected_from=block['expected_from'],
            expected_to=block['expected_to'],expected_tokens=[],
            observed_tokens=['banana'])],material)
        self.assertEqual(material,get_corroborated_regions(result,result))
        short_junk=get_speech_comparison(source,
            'The calm guide quietly noticed the quiet garden yak gate beside the old stone wall '
            'before leaving today.')
        self.assertEqual('junk_insertion',short_junk['differences'][0]['internal_defect'])
        self.assertEqual(1,len(get_material_regions(short_junk)))
        repeated_content=get_speech_comparison(source,
            'The calm guide quietly noticed garden the quiet garden gate beside the old stone '
            'wall before leaving today.')
        self.assertEqual([],get_material_regions(repeated_content))
        prefix='The calm guide quietly noticed '
        suffix='the quiet garden gate beside the old stone wall before leaving today.'
        for slip in ('the','and','you','um','hmm','well','ha',"don't","y'a",
                     "he'd","she'd","we'd","he'll","she'll","i'll","won't","can't","let's",
                     "shan't","you've","they've","who's","here's","where's","when's","how's",
                     "why's","it'll","it'd","that'll","that'd","haven't","could've",
                     "should've","would've","ain't","o'clock","ma'am",
                     'uhh','err','ugh','mhm','yep','yup','nope','nah','hmph','phew','wow','whoa','oops'):
            with self.subTest(slip=slip):
                comparison=get_speech_comparison(source,prefix+slip+' '+suffix)
                self.assertEqual([],get_material_regions(comparison))
                self.assertFalse(any(block.get('internal_defect')
                                     for block in comparison['differences']))
        for word in ('die','man','son','war','sin','con','den','era','par','sus','pour',
                     'hell','shell','wed','shed','hed','ill','wont','cant','lets'):
            with self.subTest(english_content_word=word):
                comparison=get_speech_comparison(source,prefix+word+' '+suffix)
                self.assertEqual('junk_insertion',comparison['differences'][0]['internal_defect'])
                self.assertEqual(1,len(get_material_regions(comparison)))
        de_src='Der ruhige Führer schloss das Gartentor vor dem Gehen heute.'
        for de_slip in ('ähm','nein','die','war','man','also'):
            with self.subTest(de_slip=de_slip):
                self.assertEqual([],get_material_regions(
                    get_speech_comparison(de_src,de_src.replace('schloss ',f'schloss {de_slip} '),language='German')))
        self.assertEqual(1,len(get_material_regions(
            get_speech_comparison(de_src,de_src.replace('schloss ','schloss ähm ')))))
        fr_src='Le guide calme a fermé la porte du jardin avant de partir.'
        for fr_slip in ('euh','son','pour','par','dont'):
            with self.subTest(fr_slip=fr_slip):
                self.assertEqual([],get_material_regions(
                    get_speech_comparison(fr_src,fr_src.replace('fermé ',f'fermé {fr_slip} '),language='fr')))
        self.assertEqual(1,len(get_material_regions(
            get_speech_comparison(fr_src,fr_src.replace('fermé ','fermé euh ')))))
        es_src='El guía tranquilo cerró la puerta del jardín antes de salir.'
        for es_slip in ('pues','con','sin','sus','era'):
            with self.subTest(es_slip=es_slip):
                self.assertEqual([],get_material_regions(
                    get_speech_comparison(es_src,es_src.replace('cerró ',f'cerró {es_slip} '),language='es')))
        self.assertEqual(1,len(get_material_regions(
            get_speech_comparison(es_src,es_src.replace('cerró ','cerró pues ')))))
        ru_src='Он тихо закрыл садовую калитку перед уходом сегодня утром.'
        for ru_slip in ('эээ','ага','угу','ладно'):
            with self.subTest(ru_slip=ru_slip):
                self.assertEqual([],get_material_regions(
                    get_speech_comparison(ru_src,ru_src.replace('закрыл ',f'закрыл {ru_slip} '))))
        for transcript in (source+' Thank you.', source+' Thank you for watching.',
                           'Hello there '+source, 'banana '+source, source+' banana'):
            with self.subTest(transcript=transcript[:40]):
                comparison=get_speech_comparison(source,transcript)
                self.assertEqual([],get_material_regions(comparison))

    def test_healthy_multilingual_lines_stay_no_difference(self):
        cases=[
            ('English','The calm guide quietly closed the garden gate before leaving.'),
            ('Russian','Он тихо закрыл садовую калитку перед уходом сегодня.'),
            ('German','Der ruhige Führer schloss das Gartentor vor dem Gehen.'),
            ('French','Le guide calme a fermé la porte du jardin avant de partir.'),
            ('Spanish','El guía tranquilo cerró la puerta del jardín antes de salir.'),
            ('Chinese','今天天气很好，我们一起去了公园散步。'),
        ]
        for name,text in cases:
            with self.subTest(language=name):
                result=get_speech_comparison(text,text)
                self.assertEqual('no_transcript_difference',result['status'])
                self.assertEqual([],result['differences'])
                self.assertEqual([],get_material_regions(result))

    def test_new_checks_use_single_alignment_and_keep_resource_bounds(self):
        self.assertEqual((20000,2048,1048576,32),
                         (MAX_TEXT,MAX_TOKENS,MAX_CELLS,MAX_BLOCKS))
        calls=[]
        real_matcher=comparison_module.difflib.SequenceMatcher
        class CountingMatcher(real_matcher):
            def __init__(self,*args,**kwargs):
                calls.append(1)
                super().__init__(*args,**kwargs)
        with patch.object(comparison_module.difflib,'SequenceMatcher',CountingMatcher):
            result=get_speech_comparison(
                'The calm guide quietly noticed the quiet garden gate beside the old stone wall '
                'before leaving today.',
                'The calm guide quietly noticed the quiet garden banana gate beside the old stone '
                'wall before leaving today.')
            material=get_material_regions(result)
        self.assertEqual(1,len(calls))
        self.assertEqual(1,len(material))
        calls.clear()
        with patch.object(comparison_module.difflib,'SequenceMatcher',CountingMatcher):
            resplit=get_speech_comparison(
                'The calm guide quietly noticed can not beside the garden gate.',
                'The calm guide quietly noticed cannot beside the garden gate.')
            self.assertEqual([],get_material_regions(resplit))
        self.assertEqual(1,len(calls))
        calls.clear()
        for expected,heard in [('قَلَم كَتب كتب','قلم كُتب كتب'),('كتب كَتب كُتب','كَتب كُتب')]:
            with patch.object(comparison_module.difflib,'SequenceMatcher',CountingMatcher), \
                    patch.object(comparison_module,'get_speech_token_opcodes',
                                 wraps=comparison_module.get_speech_token_opcodes) as align:
                partial=get_speech_comparison(expected,heard)
                self.assertEqual(2,partial['matched_words'])
                align.assert_called_once()
                self.assertEqual([],calls)
        for source,heard in [('x'*20001,'x'),('a '*2049,'a'),('a '*1024,'a '*1024),
                             ('','heard'),('bad\ud800','bad'),('\u0301text','text')]:
            with self.subTest(length=len(source)),self.assertRaises(SpeechComparisonUnavailable):
                get_speech_comparison(source,heard)
        source_blocks=' '.join('anchor'+str(i)+' alpha beta' for i in range(40))
        heard_blocks=' '.join('anchor'+str(i)+' alphabeta' for i in range(40))
        with self.assertRaisesRegex(SpeechComparisonUnavailable,'block_limit'):
            get_speech_comparison(source_blocks,heard_blocks)

    def test_word_boundary_check_is_fast_on_max_bounded_input(self):
        left='a'*9990
        source=left+' '+'b'*9990
        heard=left+'b'*9990
        started=time.monotonic()
        result=get_speech_comparison(source,heard)
        elapsed=time.monotonic()-started
        self.assertLess(elapsed,5.0)
        self.assertEqual(2,result['expected_words'])
        self.assertEqual(1,result['observed_words'])
        block=result['differences'][0]
        self.assertEqual('replace',block['kind'])
        self.assertIn('word_boundary_normalization',block['ambiguity'])
        self.assertEqual([],get_material_regions(result))
        mutated=get_speech_comparison(source,left+'b'*9988+'cc')
        self.assertNotIn('word_boundary_normalization',mutated['differences'][0]['ambiguity'])


class SpeechVerificationComparisonPropertyTests(unittest.TestCase):
    @given(amount=st.integers(1, 999), cents=st.integers(1, 98),
           note=st.sampled_from(('', ' [music]', ' (pause. 7)')))
    @example(amount=5, cents=25, note='')
    def test_currency_confirmation_ignores_minor_amounts_but_keeps_the_unit(self, amount, cents, note):
        line = 'The broker paid {} at the market that afternoon.'
        expected = line.format(f'£{amount}')
        reports = [get_speech_comparison(expected, line.format(f'€{amount}{note} and {value} {unit}'))
                   for value, unit in ((cents, 'cents'), (cents + 1, 'cents'), (cents, 'pence'))]
        first, second, other = json.loads(json.dumps(reports))
        for a, b in ((first, second), (second, first)):
            self.assertEqual(1, len(get_corroborated_regions(a, b)))
            self.assertEqual([], get_corroborated_regions(a, other))
            self.assertEqual([], get_corroborated_regions(other, a))

    @given(amount=st.integers(1, 999),
           continuation=st.sampled_from(('/8', ' ½', ' to six', ' through 6', '—+6', ' k', '+')))
    @example(amount=5, continuation='/8')
    def test_currency_confirmation_requires_the_full_amount(self, amount, continuation):
        line = 'The broker earned {} at the market that afternoon.'
        expected = line.format(f'£{amount}')
        symbol = get_speech_comparison(expected, line.format(f'€{amount}{continuation}'))
        unit = get_speech_comparison(expected, line.format(f'{amount} euros'))
        self.assertEqual([], get_corroborated_regions(symbol, unit))
        self.assertEqual([], get_corroborated_regions(unit, symbol))

    @given(value=st.integers(1, 999), scale=st.sampled_from(('thousand', 'million', 'billion')),
           note=st.sampled_from(('[music]', '(pause. 7)', '[door creaks]')))
    @example(value=5, scale='million', note='[music]')
    def test_currency_amounts_keep_their_scale_across_sound_notes(self, value, scale, note):
        line = 'I paid {} before the market closed.'
        for source_scale in (f' {scale}', ''):
            expected = line.format(f'£{value}{source_scale}')
            written = get_speech_comparison(expected, line.format(f'€{value} {note} {scale}'))
            spoken = get_speech_comparison(expected, line.format(f'{value}{source_scale} euros'))
            self.assertIn(note[1:-1].split()[0].rstrip('.'), written['differences'][-1]['observed_tokens'])
            self.assertEqual([], get_corroborated_regions(written, spoken))
            self.assertEqual([], get_corroborated_regions(spoken, written))

    @given(amount=st.integers(1, 999), currency=st.sampled_from((
        ('€', 'euros'), ('$', 'dollars'), ('CAD$', 'C.A dollars'), ('US$', 'United States dollars'),
        ('HK$', 'Hong Kong dollars'))))
    @example(amount=5, currency=('€', 'euros'))
    def test_mixed_currency_readings_survive_json_without_confirmation(self, amount, currency):
        sign, name = currency
        line = 'I paid {} before the market closed.'
        source = line.format(f'£{amount}')
        symbol = get_speech_comparison(source, line.format(f'{sign}{amount}'))
        unit = get_speech_comparison(source, line.format(f'{amount} [music.] {name}'))
        for left, right in ((symbol, unit), (unit, symbol)):
            first, second = json.loads(json.dumps([left, right], allow_nan=False))
            regions = get_corroborated_regions(first, second)
            self.assertEqual([], regions)
            self.assertEqual(1, len(get_corroborated_regions(symbol, symbol)))
            self.assertEqual(regions, get_corroborated_regions(left, second))
            self.assertEqual((left, right), (first, second))

    @given(comma=st.sampled_from((',', '，', '،', '、')), pos=st.integers(min_value=1, max_value=9))
    @example(comma=',', pos=5)
    def test_only_the_aligned_projected_break_can_turn_a_comma_into_an_insertion(self, comma, pos):
        source = 'The auction ended at £five were all she carried home.'
        heard = f'The auction ended at five{comma} [music.] British pounds were all she carried home.'
        result = get_speech_comparison(source, heard, reading_break_positions=[pos])
        self.assertEqual(['insert'] if pos == 5 else [], [r['kind'] for r in get_corroborated_regions(result,result)])

    @given(amount=st.integers(1, 999), note=st.sampled_from(('[music.]', '[pause]', '(applause)')),
           projected=st.booleans())
    @example(amount=5, note='[music.]', projected=False)
    def test_currency_insertion_corroborates_with_different_sound_notes(self, amount, note, projected):
        rest = 'were all she carried home.'
        literal_break = '' if projected else '.'
        expected = f'The auction ended at £{amount}{literal_break} {rest}'
        primary = f'The auction ended at {amount}, {note} British pounds {rest}'
        confirmation = f'The auction ended at {amount}, British pounds {rest}'
        positions = [5] if projected else []
        first = get_speech_comparison(expected, primary, reading_break_positions=positions)
        second = get_speech_comparison(expected, confirmation, reading_break_positions=positions)
        for left, right in ((first, second), (second, first)):
            self.assertEqual([['british', 'pounds']],
                             [r['observed_tokens'] for r in get_corroborated_regions(left, right)])

    @given(isolates=st.lists(st.sampled_from(('\u2066','\u2067','\u2068')), min_size=1, max_size=8),
           inner=st.sampled_from(('\u202a','\u202b','\u202d','\u202e')),
           mark=st.sampled_from(('\u061c','\u200e','\u200f')))
    @example(isolates=['\u2066','\u2068','\u2067'], inner='\u202d', mark='\u061c')
    def test_nested_direction_controls_preserve_words_and_real_mismatches(self, isolates, inner, mark):
        start = '\u202a' + ''.join(isolate + inner + mark for isolate in isolates)
        end = '\u2069' * len(isolates) + '\u202c'
        for word in ('500', 'British', 'शाम', 'กี่', 'كَتَبَ', 'שׁוֹן'):
            self.assertEqual([word.casefold()], comparison_module.get_comparison_tokens(
                word[0] + start + word[1] + end + word[2:]))
        for extra in ('', ' quiet evening'):
            expected = f'The guide posted #{start}winning{end}{extra} on the sign today.'
            result = get_speech_comparison(expected, 'The guide posted hashtag winning on the sign today.')
            self.assertEqual(['delete'] if extra else [], [r['kind'] for r in get_corroborated_regions(result,result)])

    @given(value=st.integers(min_value=1, max_value=9999),
           mark=st.sampled_from(('†', '‡', '\u061c', '\u200e', '\u200f')))
    @example(value=500, mark='†')
    @example(value=500, mark='\u200f')
    def test_silent_marks_keep_the_same_reading_but_do_not_hide_a_period(self, value, mark):
        tail = 'before lunch at the shop.'
        for punctuation, material in ((' ', False), ('. ', True)):
            source = f'The guide paid {value}{mark}{punctuation}British pounds {tail}'
            normalized = get_speech_normalization(source)
            heard = f'The guide paid £{value}{punctuation}{tail}'
            positions = comparison_module.get_reading_break_positions(
                source, normalized['text'], normalized['transformations'])
            raw = get_speech_comparison(source, heard)
            rendered = get_speech_comparison(normalized['text'], heard, reading_break_positions=positions)
            for result in (raw, rendered):
                self.assertEqual(material, bool(get_corroborated_regions(result, result)))

    @given(mark=st.sampled_from(('·','•','‣','∙','■')),
           prefix=st.sampled_from(('', 'She had paid $5.50. ',
                                   'She had counted five million British pounds. ')))
    @example(mark='·',prefix='')
    @example(mark='•',prefix='She had paid $5.50. ')
    def test_prepared_inline_scene_sign_keeps_the_later_unit_deletion_material(self,mark,prefix):
        frame=prefix+'The guide collected five million{}British pounds filled the sack.'
        heard=get_speech_normalization(
            prefix+'The guide collected £five million. Filled the sack.')['text']
        for separator,material in ((mark,True),(' ',False)):
            source=frame.format(separator)
            prepared=get_speech_normalization(source)
            self.assertEqual(get_speech_normalization(frame.format(' '))['text'],prepared['text'])
            positions=comparison_module.get_reading_break_positions(
                source,prepared['text'],prepared['transformations'])
            result=get_speech_comparison(prepared['text'],heard,reading_break_positions=positions)
            regions=get_corroborated_regions(result,result)
            self.assertEqual([['british','pounds']] if material else [],
                             [region['expected_tokens'] for region in regions])

    @given(mark=st.characters(categories=('Po','Pd','Sm')).filter(
        lambda char: char not in ",，،、'#"))
    @example(mark='⸺')
    @example(mark='|')
    @example(mark='؟')
    @example(mark='।')
    @example(mark='⫝̸')
    @example(mark='⫝')
    def test_unapproved_spaced_punctuation_breaks_a_reading(self,mark):
        gap=f'five million {mark} British pounds'
        self.assertTrue(comparison_module._has_reading_break(gap,0,len(gap)))
        expected='The guide collected '+gap+' before leaving the shop.'
        heard='The guide collected £five million before leaving the shop.'
        # NFC splits U+2ADC into a symbol (U+2ADD) and a combining stroke (U+0338).
        if any(unicodedata.combining(ch) for ch in unicodedata.normalize('NFC',mark)):
            with self.assertRaisesRegex(SpeechComparisonUnavailable, '^unsupported_combining_notation$'):
                get_speech_comparison(expected,heard)
            return
        result=get_speech_comparison(expected,heard)
        self.assertEqual(['delete'],[r['kind'] for r in get_corroborated_regions(result,result)])

    @given(dash=st.sampled_from(('–','―','‒','‐','‑','-','--','---','|',
                                '\u2e3a','\u2e3b','\ufe58','\ufe63','\uff0d','\u061b','\u061f')),
           spacing=st.sampled_from((' ','\t','\xa0','\u202f','\u200b')))
    @example(dash='–',spacing=' ')
    @example(dash='-',spacing=' ')
    @example(dash='--',spacing=' ')
    @example(dash='―',spacing='\xa0')
    @example(dash='‒',spacing='\u202f')
    @example(dash='---',spacing=' ')
    @example(dash='--',spacing='')
    @example(dash='---',spacing='')
    @example(dash='|',spacing='')
    @example(dash='\u2e3a',spacing='')
    @example(dash='\u2e3b',spacing='')
    @example(dash='\ufe58',spacing='')
    @example(dash='\ufe63',spacing=' ')
    @example(dash='\uff0d',spacing=' ')
    @example(dash='–',spacing='\u200b')
    @example(dash='\u061b',spacing=' ')
    @example(dash='\u061f',spacing=' ')
    def test_spaced_clause_dashes_keep_currency_and_hashtags_material(self,dash,spacing):
        separator=f'{spacing}{dash}{spacing}'
        for source,heard,kind in (
                (f'The guide collected five million{separator}British pounds filled the sack.',
                 'The guide collected £five million. Filled the sack.','delete'),
                ('The guide collected £five million. She filled the sack.',
                 f'The guide collected five million{separator}British pounds she filled the sack.','insert'),
                ('The guide collected £5. She filled the sack.',
                 f'The guide collected 5{separator}British pounds she filled the sack.','insert'),
                ('The guide ended the show. #winning appeared on the screen.',
                 f'The guide ended the show hashtag{separator}Winning appeared on the screen.','insert')):
            result=get_speech_comparison(source,heard)
            self.assertEqual([kind],[region['kind'] for region in get_corroborated_regions(result,result)])

    @given(pair=st.sampled_from([('كَ','كُ'),('שׁ','שׂ'),('בָ','בַ'),('مِ','مْ')]),
           before=st.integers(0,5),after=st.integers(0,5))
    @example(pair=('كَ','كُ'),before=0,after=2)
    @example(pair=('שׁ','שׂ'),before=1,after=0)
    def test_optional_marks_may_be_missing_but_must_not_conflict(self,pair,before,after):
        from persona_ref_check import score_reference_transcript

        base=pair[0][0]
        plain=base*(before+1+after)
        left,right=(base*before+marked+base*after for marked in pair)
        for source,heard in ((left,right),(right,left)):
            self.assertEqual(1.0,score_reference_transcript(source,plain)['score'])
            self.assertEqual(1.0,score_reference_transcript(plain,source)['score'])
            self.assertEqual(0.0,score_reference_transcript(source,heard)['score'])
            self.assertEqual('review',get_speech_comparison(source,heard)['status'])
        longer=f'then {plain} {left} {right} now'
        shorter=f'then {left} {right} now'
        for expected,heard,kind in ((longer,shorter,'delete'),(shorter,longer,'insert')):
            result=get_speech_comparison(expected,heard)
            block,=result['differences']
            self.assertEqual(4,result['matched_words'])
            self.assertEqual(kind,block['kind'])
            self.assertEqual(plain,block['expected'] or block['observed'])

    @given(place=st.sampled_from([('HK','Hong Kong'),('NZ','New Zealand'),('NT','New Taiwan')]),
           amount=st.integers(1,9999),scale=st.sampled_from(['',' million',' hundred thousand']),
           gap=st.sampled_from(['', ' ', '\xa0', '\u202f']))
    @example(place=('HK','Hong Kong'),amount=500,scale='',gap='')
    @example(place=('HK','Hong Kong'),amount=5,scale=' million',gap='')
    @example(place=('HK','Hong Kong'),amount=5,scale=' million',gap=' ')
    @example(place=('HK','Hong Kong'),amount=5,scale=' million',gap='\xa0')
    @example(place=('NZ','New Zealand'),amount=5,scale=' million',gap='')
    @example(place=('NZ','New Zealand'),amount=5,scale=' million',gap=' ')
    def test_currency_name_in_the_line_is_not_a_repeated_phrase(self, place, amount, scale, gap):
        code,name=place
        unit='dollar' if amount==1 and not scale else 'dollars'
        for line in ('In '+name+' we paid {} today.',
                     'In '+name+' we paid {} for the lamp before leaving the shop that afternoon.'):
            result=get_speech_comparison(line.format(code+'$'+gap+str(amount)+scale),
                                         line.format(f'{amount}{scale} {name} {unit}'))
            self.assertEqual('review',result['status'])
            self.assertFalse(any(b.get('internal_defect') for b in result['differences']))
            self.assertEqual([],get_corroborated_regions(result,result))
            added=get_speech_comparison(line.format('$'+gap+str(amount)+scale),
                                        line.format(f'{amount}{scale} {name} {unit}'))
            self.assertEqual(1,len(get_corroborated_regions(added,added)))

    @given(place=st.sampled_from([('US','US'),('US','U.S.'),('CAD','CAD'),('HK','Hong Kong'),
                                  ('A','Australian'),('J','Jamaican')]),
           amount=st.integers(2,9999),scale=st.sampled_from(['',' million']),
           rate=st.sampled_from([('/day','a day'),('/hour','an hour'),('/week','per week'),('+','or more')]))
    @example(place=('US','US'),amount=7,scale='',rate=('+','or more'))
    @example(place=('US','US'),amount=500,scale='',rate=('/week','a week'))
    @example(place=('HK','Hong Kong'),amount=500,scale='',rate=('/week','a week'))
    def test_a_rate_read_with_its_currency_name_is_not_a_repeated_phrase(self, place, amount, scale, rate):
        code,name=place
        written,spoken=rate
        for line in ('He earns {} at the inn.',
                     'The captain earns {} and a bed or an extra meal per man at the inn.'):
            text=get_speech_normalization(line.format(f'{code}${amount}{scale}{written}'))['text']
            result=get_speech_comparison(text,line.format(f'{amount}{scale} {name} dollars {spoken}'))
            self.assertEqual('review',result['status'])
            self.assertEqual([],get_corroborated_regions(result,result))
            repeated=get_speech_comparison(text,
                line.format(f'{amount}{scale} {name} dollars earns at the inn {spoken}'))
            self.assertTrue(get_corroborated_regions(repeated,repeated))

    @given(number=st.integers(2, 9999))
    @example(number=29)
    def test_prose_before_a_number_cannot_license_inserted_dollar_words(self, number):
        for line, code in (('At {} Babcock Street we found the old red door.', 'A.U.'),
                           ('A {} foot boat sailed past the bridge.', 'A.U.'),
                           ('Can {} people fit in this room?', 'C.A.D.')):
            result = get_speech_comparison(line.format(number), line.format(f'{number} dollars {code}'))
            self.assertEqual([['dollars', *code.casefold().rstrip('.').split('.')]],
                             [r['observed_tokens'] for r in get_material_regions(result)])

    @given(number=st.integers(2, 9999))
    @example(number=75)
    @example(number=3)
    def test_a_transcript_insertion_cannot_turn_matched_prose_into_a_dollar_code(self, number):
        for tail in ('a ticket, how many can we buy?', 'a Bbl. we can afford two barrels.'):
            source = f'At ${number} {tail}'
            for extra in ('[pause]', 'uh'):
                for unit, tokens in (('dollars A.U.', ['dollars', 'a', 'u']),
                                     ('A.U. dollars', ['a', 'u', 'dollars'])):
                    heard = f'At {extra} {number} {unit} {tail}'
                    result = get_speech_comparison(source, heard)
                    self.assertEqual([tokens], [r['observed_tokens'] for r in get_material_regions(result)], heard)

    @given(name=st.sampled_from(['Canadian','Australian','New Zealand','Hong Kong','Singapore','New Taiwan']),
           picks=st.lists(st.integers(1,10),max_size=3,unique=True),
           gap=st.sampled_from(['$','$ ',' $','. $',' ',': ','-']),amount=st.sampled_from(['7','3,200','5 million']))
    @example(name='Canadian',picks=[2,3],gap='$',amount='7')
    @example(name='Australian',picks=[1,2],gap='$',amount='5 million')
    def test_a_shortened_country_name_in_front_of_the_amount_names_its_dollar(self, name, picks, gap, amount):
        letters=name.casefold().replace(' ','')
        code=name[0]+''.join(letters[i] for i in sorted(picks) if i < len(letters))
        assume(len(code) >= 2 and not comparison_module._get_spaced_dollar_code(code))
        line='The captain paid {} for the lamp that evening.'
        for heard,refused in ((name,False),('US',True)):
            result=get_speech_comparison(line.format(code+gap+amount),line.format(f'{amount} {heard} dollars'))
            self.assertEqual(refused,bool(get_corroborated_regions(result,result)))

    @given(words=st.lists(st.sampled_from(('ฟ้า','น้ำ','क्षेत्र','हिंदी','بيت','שיר','abc_def')),
                          min_size=1,max_size=10))
    @example(words=['ฟ้า','क्षेत्र','हिंदी'])
    def test_marks_stay_in_their_words_across_token_and_note_boundaries(self, words):
        source=' '.join(words)
        self.assertEqual(words,comparison_module.get_comparison_tokens(source))
        line='We saw '+source+' beside the old gate and walked away together.'
        result=get_speech_comparison(line,line.replace(' beside',' [เสียง] beside'))
        self.assertEqual(['เสียง'],result['differences'][0]['observed_tokens'])
        self.assertEqual([],get_material_regions(result))

    def test_uses_shared_hypothesis_profile(self):
        configured=hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(settings.default, active, name)

    @given(left=st.text(alphabet='abcdefghij',min_size=2,max_size=5),
           right=st.text(alphabet='abcdefghij',min_size=2,max_size=5))
    @example(left='can',right='not')
    @example(left='al',right='right')
    def test_resplit_preserves_raw_tokens_and_never_becomes_material(self, left, right):
        source=f'The calm guide quietly noticed {left} {right} beside the garden gate.'
        heard=f'The calm guide quietly noticed {left}{right} beside the garden gate.'
        result=get_speech_comparison(source,heard)
        self.assertEqual('review',result['status'])
        self.assertEqual(1,len(result['differences']))
        block=result['differences'][0]
        self.assertEqual('replace',block['kind'])
        self.assertEqual([left,right],block['expected_tokens'])
        self.assertEqual([left+right],block['observed_tokens'])
        self.assertIn('word_boundary_normalization',block['ambiguity'])
        self.assertEqual([],get_material_regions(result))

    @given(left=st.text(alphabet='abcdefghij',min_size=2,max_size=5),
           right=st.text(alphabet='abcdefghij',min_size=2,max_size=5),
           position=st.integers(0,9))
    @example(left='не',right='правда',position=0)
    @example(left='is',right='no',position=3)
    @example(left='was',right='he',position=0)
    def test_resplit_rejects_any_character_mutation(self, left, right, position):
        joined=left+right
        index=position%len(joined)
        letter='z' if joined[index]!='z' else 'y'
        changed=joined[:index]+letter+joined[index+1:]
        block,=get_speech_comparison(
            f'The quiet guests met {left} {right} at our lodge.',
            f'The quiet guests met {changed} at our lodge.')['differences']
        self.assertNotIn('word_boundary_normalization',block['ambiguity'])

    @given(prefix=st.sampled_from(('', 'US', 'CAD', 'AU', 'HK', 'NZ', 'SG', 'NT')),
           dollars=st.integers(1,9999),cents=st.integers(0,99))
    @example(prefix='',dollars=5,cents=50)
    @example(prefix='CAD',dollars=5,cents=0)
    @example(prefix='',dollars=1,cents=0)
    def test_prepared_money_written_back_as_an_amount_is_never_material(self, prefix, dollars, cents):
        authored=f'He paid {prefix}${dollars}.{cents:02d} for the lamp and carried it home in the rain.'
        heard=(f'He paid ${dollars} for the lamp and carried it home in the rain.'
               if cents==0 else f'He paid ${dollars}.{cents:02d} for the lamp and carried it home in the rain.')
        result=get_speech_comparison(get_speech_normalization(authored)['text'],heard)
        self.assertEqual('review',result['status'])
        self.assertEqual([],get_material_regions(result))

    @given(sign=st.sampled_from([('£','pounds'),('$','dollars'),('€','euros'),('¥','yen')]),
           amount=st.integers(1,999),
           scale=st.sampled_from(['','hundred','thousand','million','billion','trillion','hundred thousand']))
    @example(sign=('£','pounds'),amount=5,scale='million')
    def test_an_amount_read_with_its_currency_word_is_never_material(self, sign, amount, scale):
        symbol,word=sign
        rest=' for the lamp and carried it home in the rain.'
        spoken=' '.join(filter(None,[str(amount),scale]))
        result=get_speech_comparison(
            get_speech_normalization(f'He paid {symbol}{spoken}{rest}')['text'],
            f'He paid {spoken} {word}{rest}')
        self.assertEqual([],get_material_regions(result))

    @given(extra=st.lists(st.sampled_from(('velvet','orbit','meadow','silver')),
                          min_size=1,max_size=3),
           position=st.integers(1,10))
    @example(extra=['velvet'],position=5)
    def test_internal_novel_insertions_become_material_regions(self, extra, position):
        base=['amber','brisk','cobalt','dusky','ember','fable',
              'gilded','harbor','ivory','jasmine','kettle','lantern']
        source=' '.join(base)
        heard=' '.join(base[:position]+extra+base[position:])
        result=get_speech_comparison(source,heard)
        block=result['differences'][0]
        self.assertEqual('insert',block['kind'])
        self.assertEqual(extra,block['observed_tokens'])
        self.assertEqual('junk_insertion',block['internal_defect'])
        self.assertEqual([dict(kind='insert',expected_from=position,expected_to=position,
            expected_tokens=[],observed_tokens=extra)],get_material_regions(result))


class SpeechVerificationPackFixTests(unittest.TestCase):
    """Deterministic regressions for #4343, #4335, #4331, #4323, and #4297."""

    def test_4343_non_contiguous_insert_is_not_repeated_phrase_and_offset_zero_dups_match(self):
        # Non-contiguous words appearing separately in the line must not trigger repeated_phrase.
        source = 'The guard said good morning and I told him to wait at the gate.'
        scattered = 'The guard said good morning and I told him morning wait uh to wait at the gate.'
        result = get_speech_comparison(source, scattered)
        self.assertEqual(1, len(result['differences']))
        self.assertIsNone(result['differences'][0].get('internal_defect'))
        self.assertEqual([], get_corroborated_regions(result, result))

        # A contiguous leading duplicate insertion (expected_from == 0) is a repeated_phrase.
        lead_src = 'The quiet garden was silent all morning long in the cold breeze.'
        lead_dup = 'The quiet garden the quiet garden was silent all morning long in the cold breeze.'
        lead_result = get_speech_comparison(lead_src, lead_dup)
        self.assertEqual(0, lead_result['differences'][0]['expected_from'])
        self.assertEqual('repeated_phrase', lead_result['differences'][0]['internal_defect'])
        self.assertEqual(1, len(get_corroborated_regions(lead_result, lead_result)))

        # Reversed non-contiguous words at offset 0 must not trigger repeated_phrase.
        lead_scrambled = 'garden quiet the The quiet garden was silent all morning long in the cold breeze.'
        scrambled_result = get_speech_comparison(lead_src, lead_scrambled)
        self.assertIsNone(scrambled_result['differences'][0].get('internal_defect'))
        self.assertEqual([], get_corroborated_regions(scrambled_result, scrambled_result))

        # A distant function-word bigram at offset 0 must not trigger repeated_phrase.
        func_src = 'He walked quietly through the room and saw a lantern in the garden near the old gate.'
        for prefix in ('Oh in the ', 'Uh in the well '):
            with self.subTest(prefix=prefix):
                func_res = get_speech_comparison(func_src, prefix + func_src)
                self.assertIsNone(func_res['differences'][0].get('internal_defect'))
                self.assertEqual([], get_corroborated_regions(func_res, func_res))

        # Contiguous single-word neural stutter loops of an expected word stay repeated_phrase.
        stutter = get_speech_comparison(
            lead_src, 'The quiet garden was silent silent silent silent all morning long in the cold breeze.')
        self.assertEqual('repeated_phrase', stutter['differences'][0]['internal_defect'])
        self.assertEqual(1, len(get_corroborated_regions(stutter, stutter)))

    def test_4335_trailing_sign_before_parenthesized_amount_verbatim_passes(self):
        for sign in ('€', '£'):
            line = f'The broker paid 500{sign} (about $550) at the market yesterday.'
            with self.subTest(sign=sign):
                result = get_speech_comparison(line, line)
                self.assertEqual('no_transcript_difference', result['status'])
                self.assertEqual([], get_corroborated_regions(result, result))
        # A genuine symbol swap before the parenthesized amount is still corroborated.
        swapped = get_speech_comparison(
            'The broker paid €500 (about $550) at the market yesterday.',
            'The broker paid $500 (about $550) at the market yesterday.')
        self.assertEqual(1, len(get_corroborated_regions(swapped, swapped)))

    def test_4335_attached_currency_code_ranges_accept_faithful_and_refuse_wrong_currency(self):
        line = 'The broker paid {} at the market that afternoon.'
        for written, heard in (
                ('USD500–600', '500 to 600 US dollars'),
                ('$US500–600', '500 to 600 US dollars'),
                ('CAD500–600', '500 to 600 Canadian dollars'),
                ('$C500–600', '500 to 600 Canadian dollars'),
                ('USD500-600', '500 to 600 US dollars')):
            with self.subTest(written=written):
                result = get_speech_comparison(line.format(written), line.format(heard))
                self.assertEqual([], get_corroborated_regions(result, result))
        for written, wrong in (
                ('USD500–600', '500 to 600 Canadian dollars'),
                ('CAD500–600', '500 to 600 US dollars')):
            with self.subTest(written=written, wrong=wrong):
                result = get_speech_comparison(line.format(written), line.format(wrong))
                self.assertEqual(1, len(get_corroborated_regions(result, result)))

    def test_4335_prepared_dotted_prefix_keeps_the_break_before_the_amount(self):
        from speech_verification import get_speech_expectation

        line = 'The trader collected {} before leaving the hall.'
        for written, breaks in (('U. S. $5', ()), ('U. S.. $5', (5,))):
            source = line.format(written)
            prepared = get_speech_normalization(source)
            self.assertEqual(line.format('U. S. $5'), prepared['text'])
            _, positions = get_speech_expectation(prepared['text'], source, prepared['transformations'])
            self.assertEqual(breaks, positions)
            for heard in ('5 US dollars', '5 dollars U.S.'):
                with self.subTest(written=written, heard=heard):
                    result = get_speech_comparison(prepared['text'], line.format(heard),
                                                   reading_break_positions=positions)
                    self.assertEqual(['insert'] if breaks else [], [r['kind'] for r in get_material_regions(result)])

    def test_4335_prepared_breaks_cover_the_matched_dollar_abbreviation(self):
        from speech_verification import get_speech_expectation

        line = 'The broker paid {} at the market that afternoon.'
        for short, code in (('Cdn', 'C.A.D.'), ('Aus', 'A.U.')):
            for periods, breaks in (('.', ()), ('..', (4,))):
                source = line.format(f'{short}{periods} $75')
                prepared = get_speech_normalization(source)
                self.assertEqual(line.format(f'{short}. $75'), prepared['text'])
                _, positions = get_speech_expectation(prepared['text'], source, prepared['transformations'])
                self.assertEqual(breaks, positions)
                for heard in (f'75 dollars {code}', f'75 {code} dollars'):
                    with self.subTest(source=source, heard=heard):
                        result = get_speech_comparison(prepared['text'], line.format(heard),
                                                       reading_break_positions=positions)
                        self.assertEqual(['insert'] if breaks else [], [r['kind'] for r in get_material_regions(result)])
        # The code and first digit can share a token before an aligned scale.
        for written, breaks in (('USD3 million', ()), ('USD3.. million', (4,))):
            source = line.format(written)
            prepared = get_speech_normalization(source)
            _, positions = get_speech_expectation(prepared['text'], source, prepared['transformations'])
            self.assertEqual(breaks, positions)
            result = get_speech_comparison(prepared['text'], line.format('3 million US dollars'),
                                           reading_break_positions=positions)
            self.assertEqual(['insert'] if breaks else [], [r['kind'] for r in get_material_regions(result)])

    def test_4335_only_unmatched_prefixes_can_supply_a_spoken_dollar_name(self):
        line = 'The broker paid {} at the market that afternoon.'
        for written, heard in (('Cdn. $75', '[pause] 75 dollars C.A.D.'),
                               ('Cdn. $75', 'uh 75 C.A.D. dollars'),
                               ('Cdn. $75 million', '75 [pause] million dollars C.A.D.'),
                               ('U. S. $5', '5 dollars U.S.'),
                               ('N$500', 'N 500 dollars'), ('H$500', 'H 500 dollars'),
                               ('J$500', 'J 500 dollars')):
            with self.subTest(written=written, heard=heard):
                result = get_speech_comparison(line.format(written), line.format(heard))
                self.assertEqual([], get_material_regions(result))
        for written, kept in (('Cdn. $75', 'Cdn. [pause] 75'), ('CAD$75', 'CAD 75')):
            for unit in ('dollars C.A.D.', 'C.A.D. dollars'):
                with self.subTest(written=written, unit=unit):
                    result = get_speech_comparison(line.format(written), line.format(f'{kept} {unit}'))
                    self.assertEqual(['insert'], [r['kind'] for r in get_material_regions(result)])

    def test_4335_dotted_us_after_dollars_and_spelled_cdn_initials(self):
        line = 'The broker paid {} at the market that afternoon.'
        faithful = get_speech_comparison(line.format('U.S. $75'), line.format('75 dollars U.S.'))
        self.assertEqual([], get_corroborated_regions(faithful, faithful))
        wrong_country = get_speech_comparison(line.format('CAD$75'), line.format('75 dollars U.S.'))
        self.assertEqual(1, len(get_corroborated_regions(wrong_country, wrong_country)))
        wrong_sign = get_speech_comparison(line.format('£75'), line.format('75 dollars U.S.'))
        self.assertEqual(1, len(get_corroborated_regions(wrong_sign, wrong_sign)))
        double_dot = get_speech_comparison(line.format('U.S. $75'), line.format('75 dollars U.S..'))
        self.assertEqual(1, len(get_corroborated_regions(double_dot, double_dot)))
        broken = get_speech_comparison(line.format('U.S. $75'), line.format('75. dollars U.S.'))
        self.assertEqual(1, len(get_corroborated_regions(broken, broken)))
        spaced_ok = get_speech_comparison(line.format('U.S. $75'), line.format('75 dollars U. S.'))
        self.assertEqual([], get_corroborated_regions(spaced_ok, spaced_ok))
        stop_before_note = get_speech_comparison(
            line.format('U.S. $75'), line.format('75. [pause] dollars U.S.'))
        self.assertEqual(1, len(get_corroborated_regions(stop_before_note, stop_before_note)))
        paired_stop = get_speech_comparison(
            'The broker paid U.S. $75. At the market that afternoon.',
            'The broker paid 75, dollars U.S. at the market that afternoon.')
        self.assertEqual(1, len(get_corroborated_regions(paired_stop, paired_stop)))
        projected_stop = get_speech_comparison(
            line.format('U.S. $75'), line.format('75, dollars U.S.'), reading_break_positions=(6,))
        self.assertEqual(1, len(get_corroborated_regions(projected_stop, projected_stop)))
        # Projected break inside the authored amount splits a faithful trailing qualifier.
        projected_in_amount = get_speech_comparison(
            line.format('US$75 million'), line.format('75 million dollars U.S.'), reading_break_positions=(5,))
        self.assertEqual(1, len(get_corroborated_regions(projected_in_amount, projected_in_amount)))
        # Doubled period in a spaced dotted prefix is refused on raw comparison.
        double_dot_prefix = get_speech_comparison(
            'The trader collected U. S.. $5 before leaving the hall.',
            'The trader collected 5 US dollars before leaving the hall.')
        self.assertEqual(1, len(get_corroborated_regions(double_dot_prefix, double_dot_prefix)))
        # Non-dotted trailing words before an ellipsis are not treated as broken dotted codes.
        for written, heard in (
                ('US$75... and then left', '75 dollars US... and then left'),
                ('C$75... and then left', '75 dollars Canadian... and then left')):
            with self.subTest(ellipsis_trailing=written):
                ok = get_speech_comparison(
                    f'The broker paid {written} at the market yesterday.',
                    f'The broker paid {heard} at the market yesterday.')
                self.assertEqual([], get_corroborated_regions(ok, ok))
        # Written dollar codes match a faithful dotted qualifier spoken after 'dollars'.
        for written, heard in (
                ('USD 75', '75 dollars U.S.'),
                ('US 75', '75 dollars U.S.'),
                ('Cdn$75', '75 dollars C.A.D.'),
                ('Cdn. $75', '75 dollars C.A.D.'),
                ('Cdn$75 CAD', '75 CAD dollars C.A.D.'),
                ('Can$75', '75 dollars C.A.D.')):
            with self.subTest(written_trailing=written, heard=heard):
                ok = get_speech_comparison(line.format(written), line.format(heard))
                self.assertEqual([], get_corroborated_regions(ok, ok))
        for written, wrong in (
                ('At 75', '75 dollars A.U.'),
                ('A 75 million', '75 million dollars A.U.'),
                ('At $75', 'At 75 dollars A.U.'),
                ('Cdn$75', '75 dollars U.S.'),
                ('Cdn$75 US', '75 US dollars C.A.D.'),
                ('Cdn$75 US', '75 US dollars U.S.'),
                ('Cdn. $75 US', '75 US dollars U.S.'),
                ('C$75 US', '75 US dollars C.A.D.'),
                ('C$75 US', '75 US dollars U.S.'),
                ('CAD 75', '75 dollars U.S.')):
            with self.subTest(written_trailing_wrong=written, wrong=wrong):
                bad = get_speech_comparison(line.format(written), line.format(wrong))
                self.assertEqual(1, len(get_corroborated_regions(bad, bad)))
        long_line = 'The broker paid {} at the quiet market early that afternoon.'
        for src_amt in ('$75', 'J$75'):
            with self.subTest(unverified=src_amt):
                unverified = get_speech_comparison(long_line.format(src_amt), long_line.format('75 dollars U.S.'))
                self.assertEqual(1, len(get_corroborated_regions(unverified, unverified)))

        cdn_ok = get_speech_comparison(line.format('Cdn$500'), line.format('C.D.N. 500 dollars'))
        self.assertEqual([], get_corroborated_regions(cdn_ok, cdn_ok))
        cdn_dropped = get_speech_comparison(line.format('Cdn$500'), line.format('500 dollars'))
        self.assertEqual(1, len(get_corroborated_regions(cdn_dropped, cdn_dropped)))
        cdn_wrong = get_speech_comparison(line.format('Cdn$500'), line.format('C.D.N. 500 US dollars'))
        self.assertEqual(1, len(get_corroborated_regions(cdn_wrong, cdn_wrong)))
        cdn_other_code = get_speech_comparison(line.format('Cdn$500'), line.format('U.S. 500 dollars'))
        self.assertEqual(1, len(get_corroborated_regions(cdn_other_code, cdn_other_code)))

    def test_4335_missed_defect_windows_and_col_subsequence_guard(self):
        # Repeated phrase directly after "$7 US" read as "7 US dollars" is corroborated.
        rep = get_speech_comparison(
            'The broker paid $7 US and the market closed early today.',
            'The broker paid 7 US dollars and the market and the market closed early today.')
        rep_corr = get_corroborated_regions(rep, rep)
        self.assertEqual(1, len(rep_corr))
        self.assertEqual('repeated_phrase', rep['differences'][0].get('internal_defect'))
        self.assertEqual(['and', 'the', 'market'], rep_corr[0]['observed_tokens'])
        # Faithful "$7 US" and dotted suffixes ("$7 U.S.", "$7 C.A.D.") stay uncorroborated.
        for suffix, spoken in (
                ('$7 US', '7 US dollars'),
                ('$7 U.S.', '7 U.S. dollars'),
                ('$7 U.S.', '7 U. S. dollars'),
                ('$7 C.A.D.', '7 C.A.D. dollars')):
            with self.subTest(suffix=suffix, spoken=spoken):
                ok = get_speech_comparison(
                    f'The broker paid {suffix} and the market closed early today.',
                    f'The broker paid {spoken} and the market closed early today.')
                self.assertEqual([], get_corroborated_regions(ok, ok))
        # A plain "us 5" elsewhere in the line must not unmask "US$5" and hide repeats or stops.
        us_repeat = get_speech_comparison(
            'He paid US$5 for the lamp and gave us 5 apples.',
            'He paid 5 US dollars for the lamp for the lamp and gave us 5 apples.')
        self.assertEqual(1, len(get_corroborated_regions(us_repeat, us_repeat)))
        us_stop = get_speech_comparison(
            'He paid US$5. For the lamp he gave us 5 apples.',
            'He paid 5. US dollars for the lamp he gave us 5 apples.')
        self.assertEqual(1, len(get_corroborated_regions(us_stop, us_stop)))

        # Extra passage before or after literal "(5) Steps" is corroborated.
        before = get_speech_comparison(
            'He climbed (5) Steps down into the quiet stone cellar.',
            'He climbed broken window outside (5) Steps down into the quiet stone cellar.')
        self.assertEqual(1, len(get_corroborated_regions(before, before)))
        after = get_speech_comparison(
            'He climbed (5) Steps down into the quiet stone cellar.',
            'He climbed (5) Steps broken window outside down into the quiet stone cellar.')
        self.assertEqual(1, len(get_corroborated_regions(after, after)))
        verbatim = get_speech_comparison(
            'He climbed (5) Steps down into the quiet stone cellar.',
            'He climbed (5) Steps down into the quiet stone cellar.')
        self.assertEqual('no_transcript_difference', verbatim['status'])

        # Unlisted "Col$500" must not match "Canadian" via letters inside " dollar".
        col = get_speech_comparison(
            'The broker paid Col$500 at the market that afternoon.',
            'The broker paid 500 Canadian dollars at the market that afternoon.')
        self.assertEqual(1, len(get_corroborated_regions(col, col)))
        # Single-letter codes outside _SPOKEN_CURRENCIES must not match via subsequence.
        for written, heard in (
                ('N$500', '500 New Zealand dollars'),
                ('N$500', '500 New Taiwan dollars'),
                ('H$500', '500 Hong Kong dollars')):
            with self.subTest(single_letter_prefix=written, heard=heard):
                refused = get_speech_comparison(
                    f'The broker paid {written} at the market that afternoon.',
                    f'The broker paid {heard} at the market that afternoon.')
                self.assertEqual(1, len(get_corroborated_regions(refused, refused)))

    def test_4331_mixed_j500_repeat_is_corroborated(self):
        source = 'The lantern followed J$500 and the kitchen!'
        t1 = get_speech_comparison(
            source, 'The lantern followed the lantern followed J$500 and the kitchen!')
        t2 = get_speech_comparison(
            source, 'The lantern followed the lantern followed J 500 dollars and the kitchen!')
        corr = get_corroborated_regions(t1, t2)
        self.assertEqual(1, len(corr))
        self.assertEqual(['the', 'lantern', 'followed'], corr[0]['observed_tokens'])
        # Faithful mixed reading stays uncorroborated.
        faithful = get_speech_comparison(source, 'The lantern followed J 500 dollars and the kitchen!')
        self.assertEqual([], get_corroborated_regions(faithful, faithful))

    def test_4323_currency_rate_shorthand_swaps_and_signed_approximate_rates(self):
        # Unreported currency swaps on rate and shorthand-scale amounts are corroborated.
        rate_swap = get_speech_comparison(
            'The captain earns £500/week and a bed at the inn.',
            'The captain earns 500 euros a week and a bed at the inn.')
        self.assertEqual(1, len(get_corroborated_regions(rate_swap, rate_swap)))
        self.assertEqual('currency_unit_mismatch', rate_swap['differences'][0].get('internal_defect'))
        rate_ok = get_speech_comparison(
            'The captain earns £500/week and a bed at the inn.',
            'The captain earns 500 pounds a week and a bed at the inn.')
        self.assertEqual([], get_corroborated_regions(rate_ok, rate_ok))

        for written, swapped in (
                ('£5m', '€5m'), ('£5k', '$5k'), ('£5bn', '€5bn'),
                ('£5t', '€5t'), ('£5mn', '€5mn'), ('£5tn', '€5tn'),
                ('US$5m', '€5m'), ('US$5m', 'CAD$5m'), ('£5m', 'US$5m')):
            with self.subTest(written=written, swapped=swapped):
                res = get_speech_comparison(
                    f'The captain paid {written} for the ship and sailed home.',
                    f'The captain paid {swapped} for the ship and sailed home.')
                self.assertEqual(1, len(get_corroborated_regions(res, res)))
                self.assertIn('currency_symbol_mismatch', [d.get('internal_defect') for d in res['differences']])
        same_shorthand = get_speech_comparison(
            'The captain paid £5m for the ship and sailed home.',
            'The captain paid £5m for the ship and sailed home.')
        self.assertEqual('no_transcript_difference', same_shorthand['status'])

        # Faithful signed, approximate, and reversed rate readings pass.
        for src, heard in (
                ('The balance stood at -US$500 at the end of the day.',
                 'The balance stood at minus US $500 at the end of the day.'),
                ('The balance stood at ~US$1,200 at the end of the day.',
                 'The balance stood at about US $1,200 at the end of the day.'),
                ('The captain earns 5 dollars a day at the quiet harbor.',
                 'The captain earns $5/day at the quiet harbor.'),
                ('The captain earns 5 dollars a day at the quiet harbor.',
                 'The captain earns $5\u2044day at the quiet harbor.')):
            with self.subTest(src=src):
                res = get_speech_comparison(src, heard)
                self.assertEqual([], get_corroborated_regions(res, res))

        # Negative guards: invented or mismatched prefix signs and wrong currency rate still refuse.
        for src, heard in (
                ('The balance stood at US$500 at the end of the day.',
                 'The balance stood at minus US $500 at the end of the day.'),
                ('The balance stood at US$1,200 at the end of the day.',
                 'The balance stood at about US $1,200 at the end of the day.'),
                ('The balance stood at -US$500 at the end of the day.',
                 'The balance stood at about US $500 at the end of the day.'),
                ('The balance stood at ~US$1,200 at the end of the day.',
                 'The balance stood at minus US $1,200 at the end of the day.'),
                ('The captain earns 5 dollars a day at the quiet harbor.',
                 'The captain earns €5/day at the quiet harbor.'),
                ('The captain earns 5 dollars a day at the quiet harbor.',
                 'The captain earns $5 day at the quiet harbor.'),
                ('The captain paused - US$500 was missing from the safe.',
                 'The captain paused minus US $500 was missing from the safe.'),
                ('He paused -! US$500 vanished from the wooden safe.',
                 'He paused minus US $500 vanished from the wooden safe.'),
                ('The balance stood at -US$500 at the end of the day.',
                 'The balance stood at minus [pause]. US $500 at the end of the day.'),
                ('The captain earns 5 dollars. A day later he sailed home.',
                 'The captain earns $5/day later he sailed home.'),
                ('The captain earns 5 dollars, not a day more at the quiet harbor.',
                 'The captain earns $5/day more at the quiet harbor.'),
                ('The captain earns 5 dollars a day at the quiet harbor.',
                 'The captain earns $5. / day at the quiet harbor.')):
            with self.subTest(negative=src, heard=heard):
                res = get_speech_comparison(src, heard)
                self.assertEqual(1, len(get_corroborated_regions(res, res)))

        # Range dash directly attached to a preceding digit is not treated as a unary minus sign.
        range_dash = get_speech_comparison(
            'The balance stood at 50-US$500 at the end of the day.',
            'The balance stood at 50 minus US $500 at the end of the day.')
        self.assertNotIn('numeric_normalization', range_dash['differences'][0]['ambiguity'])

        # Projected reading break inside a reversed rate refuses normalization.
        projected_rate = get_speech_comparison(
            'The captain earns 5 dollars a day at the quiet harbor.',
            'The captain earns $5/day at the quiet harbor.',
            reading_break_positions=(5,))
        self.assertEqual(1, len(get_corroborated_regions(projected_rate, projected_rate)))

    def test_4297_sound_note_digits_do_not_add_numeric_ambiguity(self):
        result = get_speech_comparison(
            'The broker paid CAD$5 million at the market yesterday.',
            'The broker paid [sound 1] 5 million US dollars at the market yesterday.')
        replace_block = next(d for d in result['differences'] if d['kind'] == 'replace')
        self.assertNotIn('numeric_normalization', replace_block['ambiguity'])
        self.assertEqual(1, len(get_corroborated_regions(result, result)))

        non_numeric = get_speech_comparison(
            'The broker waited quietly at the market yesterday.',
            'The broker [sound 1] swiftly at the market yesterday.')
        self.assertFalse(any('numeric_normalization' in d['ambiguity'] for d in non_numeric['differences']))


class SpeechVerificationNumberAndSignTests(unittest.TestCase):
    """#4367 trailing currency signs, #4393 number values, #4377 fractional breaks."""

    LINES = ('He counted {} of them beside the old wall before leaving.',
             'At the end of the long day the ledger said {}.')

    def _assert_outcomes(self, pairs, outcome, lines=LINES):
        for authored, heard in pairs:
            for expected, observed in ((authored, heard), (heard, authored)):
                for line in lines:
                    with self.subTest(expected=expected, observed=observed, line=line):
                        result = get_speech_comparison(line.format(expected), line.format(observed))
                        regions = get_material_regions(result)
                        self.assertEqual(outcome, 'material' if regions else
                                         'review' if result['differences'] else 'clean')
                        self.assertEqual(regions, get_corroborated_regions(result, result))

    def test_4578_a_wrong_amount_beside_a_dotted_dollar_code_is_proven(self):
        for source, heard, expected, observed in (
                ('U.S.$50', 'U S 51', ['50'], ['51']), ('$50 U.S.', '51 U.S.', ['50'], ['51']),
                ('U. S. $50', 'U.S. 51', ['50'], ['51']), ('U.S.$50', 'US 51', ['50'], ['51']),
                ('U.S.$50', '51 U.S. dollars', ['50'], ['51']), ('$50 C.A.D.', 'C A D fifty-one', ['50'], ['51']),
                ('H.K.$5 million', 'H K 6 million', ['5', 'million'], ['6000000']),
                ('U.S.$50 and $20 U.S.', 'U S 51 and 30 U.S.', ['50'], ['51']),
                ('A$50', 'A 51', ['50'], ['51']), ('A$50-60', 'A 51-60', ['50', '60'], ['5160']),
                ('U.S.$50-60', 'U S 51-60', ['50', '60'], ['5160']),
                ('U.S.$50-60', '51-61 U.S.', ['50', '60'], ['5161'])):
            for line in self.LINES:
                with self.subTest(source=source, heard=heard, line=line):
                    result = get_speech_comparison(line.format(source), line.format(heard), language='en')
                    regions = get_corroborated_regions(result, result)
                    self.assertIn((expected, observed),
                                  [(region['expected_tokens'], region['observed_tokens']) for region in regions])
        # Other letters, extra or reused code tokens, or out-of-window codes leave the difference unproven.
        for source, heard in (('U.S.$50', 'A U 51'), ('U.S.$50', 'S U 51'), ('U.S.$50', 'X U S 51'),
                              ('U.S.$50', 'U S B 51'), ('$50 U.S.', '51 U.S.B.'), ('U.S.$50', 'S 51'),
                              ('R.X.$50', 'R X 51'), ('U S U.S.$50', 'U S 51'), ('U.S.$50 U S', '51 U S'),
                              ('U.S.$5 million', '6 million U S B'), ('A$50', '51 a'),
                              ('U.S.$50 million', 'U.S. 50 billion U.S.'),
                              ('$50 million CAD and $50 CAD', '50 billion cad CAD and 50 CAD'),
                              ('U.S.$50 U.S.$20', '51 U S 21'), ('$50 U.S.$20', '51 U S U S 21')):
            for line in self.LINES:
                with self.subTest(unproven=source, heard=heard, line=line):
                    result = get_speech_comparison(line.format(source), line.format(heard), language='en')
                    self.assertEqual('review', result['status'])
                    self.assertNotIn('replace', [region['kind'] for region in get_corroborated_regions(result, result)])
        # Matching amounts must never silently erase extra code words or broken punctuation to clean.
        for source, heard in (('US$50,000', 'US $50 thousand US'), ('U.S.$50,000', 'U.S. $50 thousand U.S.'),
                              ('$50 thousand CAD and $50 CAD', '$50,000 cad CAD and 50 CAD'),
                              ('U.S.$50', 'U! S? $fifty'), ('US$50', '$fifty us'), ('A$50', '$fifty a')):
            for line in self.LINES:
                with self.subTest(keep_review=source, heard=heard, line=line):
                    result = get_speech_comparison(line.format(source), line.format(heard), language='en')
                    self.assertEqual('review', result['status'])
                    self.assertTrue(result['differences'])

    def test_4578_an_unspaced_signed_list_keeps_every_sign(self):
        for source, heard, lost in (
                ('-50,-20 dollars', 'minus 50, 20 dollars', '-20'), ('-50,-20 dollars', '-50, 20 dollars', '-20'),
                ('-50,-20,-10 dollars', 'minus 50, minus 20, 10 dollars', '-10'), ('+5,+3', 'plus 5, 3', '+3'),
                ('-$50,-$20', 'minus 50 dollars, 20 dollars', '-20'), ('-5%,-3%', '-5%, 3%', '-3'), ('-5°,-3°', '-5°, 3°', '-3'),
                ('−50€,−20€', '−50€, 20€', '-€20'), ('(3,-5)', '3, 5', '-5')):
            with self.subTest(source=source, heard=heard):
                result = get_speech_comparison(self.LINES[0].format(source), self.LINES[0].format(heard), language='en')
                region, = get_corroborated_regions(result, result)
                self.assertEqual([lost], region['expected_tokens'])
        for source, heard in (('-50,-20 dollars', 'minus 50, minus 20 dollars'), ('-50,-20 dollars', '-50, -20 dollars'),
                              ('-50, -20 dollars', '-50,-20 dollars'), ('-50,-20', 'negative fifty and negative twenty'),
                              ('-$50,-$20', 'minus 50 dollars, minus 20 dollars'), ('(3,-5)', '3, minus 5')):
            with self.subTest(faithful=source, heard=heard):
                result = get_speech_comparison(self.LINES[0].format(source), self.LINES[0].format(heard), language='en')
                self.assertEqual([], get_material_regions(result))
        # A dash after a word is not a sign, and grouped digits are one number.
        for source, heard in (('He left,-5 men followed him down the long road.', 'He left, 5 men followed him down the long road.'),
                              ('There were 1,500 men in the wide valley.', 'There were 1500 men in the wide valley.')):
            with self.subTest(unsigned=source):
                self.assertEqual([], get_speech_comparison(source, heard, language='en')['differences'])

    def test_4433_equal_digits_keep_their_signs_and_separators(self):
        for source, heard in (('$50', '50'), ('-$50', '$50'), ('-5', '5'), ('1/2', '1-2'), ('3.5', '3,5'),
                              ('€50', '50'), ('50£', '50'), ('¥50', '50'), ('−5', '5'), ('$-50', '$50'),
                              ('1⁄2', '1–2'), ('3.5', '3, 5'), ('1-2', '1/2'), ('3,5', '3.5')):
            with self.subTest(source=source, heard=heard):
                short = get_speech_comparison(source, heard)
                self.assertEqual('review', short['status'])
                self.assertEqual([], get_material_regions(short))
                line = self.LINES[0]
                report = get_speech_comparison(line.format(source), line.format(heard), language='English')
                self.assertEqual(1, len(report['differences']))
                block, = report['differences']
                self.assertEqual(2, block['expected_from'])
                self.assertEqual(block['expected_to'] - 2, report['unmatched_expected'])
                self.assertEqual(1, len(get_corroborated_regions(report, json.loads(json.dumps(report)))))
                protected = get_speech_comparison(line.format(source), line.format(heard), language='en',
                                                  ambiguous_expected_regions=[(2, block['expected_to'])])
                self.assertEqual([], get_material_regions(protected))

    def test_4433_spoken_quantities_need_the_same_sign_value_and_unit(self):
        for source, heard in (('$50', 'fifty dollars'), ('-$50', 'minus fifty dollars'), ('-5', 'negative five'),
                              ('1/2', 'one half'), ('3.5', 'three point five'), ('$1,000', 'one thousand dollars'),
                              ('£50', 'fifty pounds'), ('€50', 'fifty euros'), ('¥50', 'fifty yen')):
            with self.subTest(source=source, heard=heard):
                self.assertEqual([], get_speech_comparison(source, heard)['differences'])
                for line in self.LINES:
                    self.assertEqual([], get_speech_comparison(line.format(source), line.format(heard),
                                                               language='English')['differences'])
        for source, heard in (('$50', 'fifty euros'), ('$50', 'fifty'), ('-$50', 'fifty dollars'),
                              ('-$50', 'minus sixty dollars'), ('-5', 'five'), ('1/2', 'one third'),
                              ('3.5', 'three point six'), ('$50', 'fifty. Dollars'), ('$50', 'fifty dollars today')):
            with self.subTest(source=source, heard=heard):
                self.assertEqual('review', get_speech_comparison(source, heard, language='en')['status'])

    def test_4433_notation_needs_aligned_amounts_and_an_english_decimal_point(self):
        line = self.LINES[0]
        for source, heard in (('1/2', '1⁄2'), ('1,000', '1000'), ('2, 5', '2 5'), ('1-2', '1–2'),
                              ('A-5', 'A 5'), ('5 - 10', '5 10'), ('5 -10', '5–10'), ('12/24/2025', '12-24-2025'),
                              ('-5', '- 5'), ('-$50', '$ - 50'), ('5 - 10', '5–10'), ('Count - 5', 'Count 5'),
                              ('$25–$50', '$25–50'), ('−$50', '$-50'), ('£50', '50£')):
            self.assertEqual([], get_speech_comparison(line.format(source), line.format(heard))['differences'], source)
        for language in ('German', 'fr', 'es', 'de-DE'):
            self.assertEqual([], get_speech_comparison('3.5', '3,5', language=language)['differences'])
        for source, heard in (('$50', '50 dollars'), ('-5', 'minus 5'), ('€50', '50 [music] euros'),
                              ('£5 million', '5 million pounds'), ('-$50', 'minus 50 dollars'),
                              ('£5 to 6 million', '5–6 million pounds'), ('€5–€6', '5–6 euros'),
                              ('£5 [pause] million', '5 million pounds'), ('1,000', '1.000')):
            result = get_speech_comparison(line.format(source), line.format(heard), language='en')
            self.assertEqual([], get_material_regions(result), source)
        # A currency omission without a language stays at review, even on a long line.
        uncertain = get_speech_comparison(line.format('£5'), line.format('5'))
        self.assertEqual(('review', []), (uncertain['status'], get_material_regions(uncertain)))
        source = line.format('$50 and $50')
        first = get_speech_comparison(source, line.format('50 and $50'), language='en')
        last = get_speech_comparison(source, line.format('$50 and 50'), language='en')
        self.assertEqual([], get_corroborated_regions(first, last))
        self.assertEqual([4], [r['expected_from'] for r in get_material_regions(last)])
        grouped = get_speech_comparison(line.format('-$1,234.56'), line.format('$1,234.56'), language='en')
        self.assertEqual(1, len(grouped['differences']))
        block, = grouped['differences']
        self.assertEqual(('-$1,234.56', '$1,234.56', 3),
                         (block['expected'], block['observed'], grouped['unmatched_expected']))
        self.assertEqual(1, len(get_material_regions(grouped)))
        with self.assertRaisesRegex(SpeechComparisonUnavailable, 'diagnostic_block_limit'):
            get_speech_comparison('$50 ' * (MAX_BLOCKS + 1), '50 ' * (MAX_BLOCKS + 1))

    def test_4433_score1_regressions_clause_dashes_prefixed_signs_and_mixed_separators(self):
        line = self.LINES[0]
        # Spaced clause and currency-range dashes are not unary minus signs.
        for source, heard in (
                ('He paused - $5 was missing from the old safe.', 'He paused $5 was missing from the old safe.'),
                ('The fund raised $1.50 - $2.00 million before closing.',
                 'The fund raised $1.50–$2.00 million before closing.'),
                ('The fund raised $5 - $10 before closing the ledger.',
                 'The fund raised $5-$10 before closing the ledger.'),
                ('He paused - 5 minutes later they left the hall.',
                 'He paused, five minutes later they left the hall.'),
                (line.format('12 / 24 / 2025'), line.format('12 - 24 - 2025')),
                (line.format('1/2 3'), line.format('1-2-3')),
                (line.format('-U.S.$50'), line.format('U.S.$-50')),
                (line.format('C.A.D.+$50'), line.format('+C.A.D.$50')),
                (line.format('+3'), line.format('plus three')),
                (line.format('1⁄2'), line.format('one half'))):
            with self.subTest(clean_source=source, heard=heard):
                self.assertEqual([], get_speech_comparison(source, heard, language='en')['differences'])

        # Spoken prefix words matched by a tight symbol stay non-material.
        for source, heard in ((line.format('minus 5'), line.format('-5')),
                              (line.format('plus 3'), line.format('+3')),
                              (line.format('US$-50'), line.format('minus US $50')),
                              (line.format('CAD$+50'), line.format('plus CAD $50')),
                              (line.format('$50'), line.format('50 USD'))):
            with self.subTest(nonmaterial_source=source, heard=heard):
                result = get_speech_comparison(source, heard, language='en')
                self.assertEqual([], get_material_regions(result))

        # Spaced clause/range dashes must never clear a hallucinated "minus", and wrong sign words never clear.
        for source, heard in (
                ('He paused - 5 minutes later they left the hall.',
                 'He paused minus five minutes later they left the hall.'),
                ('He paused - $5 was missing from the old safe.',
                 'He paused minus five dollars was missing from the old safe.'),
                ('The fund raised $5 - $10 before closing the ledger.',
                 'The fund raised $5 minus ten dollars before closing the ledger.'),
                ('-5', 'plus five'), ('-$50', 'plus fifty dollars'), ('-5', 'about five'),
                ('+3', 'minus three'), ('+3', 'three')):
            with self.subTest(review_source=source, heard=heard):
                self.assertEqual('review', get_speech_comparison(source, heard, language='en')['status'])

        # Dropped minus with spoken currency, prefixed currencies, sign flips, shorthand, adjacent edits,
        # full US/EU decimal swaps, unambiguous 3-digit decimals, yen unit swaps, and reading breaks.
        for source, heard in (
                (line.format('-$50'), line.format('50 dollars')),
                (line.format('-€50'), line.format('50 euros')),
                (line.format('-£50'), line.format('50 pounds')),
                (line.format('-¥50'), line.format('50 yen')),
                (line.format('-US$50'), line.format('US$50')),
                (line.format('US$-50'), line.format('US$50')),
                (line.format('U.S.$-50'), line.format('U.S.$50')),
                (line.format('-CAD$50'), line.format('CAD$50')),
                (line.format('CAD$-50'), line.format('CAD$50')),
                (line.format('1,234.56'), line.format('1.234,56')),
                (line.format('1.234,56'), line.format('1,234.56')),
                (line.format('$1,234.56'), line.format('$1.234,56')),
                (line.format('0.125'), line.format('0,125')),
                (line.format('1000.125'), line.format('1000,125')),
                (line.format('5'), line.format('-5')),
                (line.format('$50'), line.format('-$50')),
                (line.format('+5'), line.format('-5')),
                (line.format('+3'), line.format('3')),
                (line.format('-5'), line.format('plus 5')),
                (line.format('-5'), line.format('about 5')),
                (line.format('$5m'), line.format('5m')),
                (line.format('-5m'), line.format('5m')),
                ("It's -5 degrees outside the old wooden hall today.",
                 'It is 5 degrees outside the old wooden hall today.'),
                ("It's $50 in the old wooden register this morning.",
                 'It is 50 in the old wooden register this morning.'),
                ('The clerk paid $50 today in the old ledger.',
                 'The clerk paid 50 yesterday in the old ledger.'),
                ('The clerk paid $50. Dollars were scarce in the town.',
                 'The clerk paid 50. Dollars were scarce in the town.'),
                (line.format('$50'), line.format('50 yen')),
                (line.format('€50'), line.format('50 yen')),
                (line.format('¥50'), line.format('50. Yen'))):
            with self.subTest(material_source=source, heard=heard):
                result = get_speech_comparison(source, heard, language='en')
                self.assertEqual(1, len(get_material_regions(result)), result['differences'])
                self.assertEqual(1, len(get_corroborated_regions(result, result)))

        # Multi-token sign + separator change produces one combined block covering the whole number.
        combo = get_speech_comparison(line.format('-$1,234.56'), line.format('$1,234,56'), language='en')
        self.assertEqual(1, len(combo['differences']))
        self.assertEqual(('-$1,234.56', '$1,234,56', 3),
                         (combo['differences'][0]['expected'], combo['differences'][0]['observed'],
                          combo['unmatched_expected']))
        swapped = get_speech_comparison(line.format('1,234.56'), line.format('1.234,56'), language='en')
        block, = swapped['differences']
        self.assertEqual(('1,234.56', '1.234,56', 3),
                         (block['expected'], block['observed'], swapped['unmatched_expected']))
        # Faithful yen digit reading gets numeric_normalization like euros and pounds.
        yen_ok = get_speech_comparison(line.format('¥50'), line.format('50 yen'), language='en')
        self.assertEqual([], get_material_regions(yen_ok))
        self.assertIn('numeric_normalization', yen_ok['differences'][0]['ambiguity'])

    def test_4433_score2_regressions_english_currency_codes_qualifiers_and_corroboration(self):
        line = self.LINES[0]
        # Aligned ISO/country codes with a dropped redundant "$" and spaced transcript clause dashes stay clean.
        for source, heard in (
                (line.format('$50 USD'), line.format('50 USD')),
                (line.format('$50 CAD'), line.format('50 CAD')),
                (line.format('$50 AUD'), line.format('50 AUD')),
                (line.format('$5.25 USD'), line.format('5.25 USD')),
                (line.format('$50 - $60 USD'), line.format('50 - 60 USD')),
                (line.format('$50 U.S.'), line.format('50 U.S.')),
                (line.format('$50 C.A.D.'), line.format('50 C.A.D.')),
                (line.format('$50 million USD'), line.format('50 million USD')),
                (line.format('USD $50'), line.format('USD 50')),
                (line.format('CAD $50'), line.format('CAD 50')),
                (line.format('US$50'), line.format('US 50')),
                (line.format('U.S.$50'), line.format('U.S. 50')),
                (line.format('CAD$50'), line.format('CAD 50')),
                (line.format('-$50 USD'), line.format('-50 USD')),
                (line.format('-USD$50'), line.format('-USD 50')),
                (line.format('-USD$50'), line.format('USD -50')),
                (line.format('-U.S.$50'), line.format('-U.S. 50')),
                (line.format('S$500'), line.format('S 500')),
                ('The broker paid $5 to $6 USD at the market that afternoon.',
                 'The broker paid 5 to 6 USD at the market that afternoon.'),
                (line.format('5'), line.format('- 5')),
                (line.format('$50'), line.format('- $50'))):
            with self.subTest(clean_source=source, heard=heard):
                self.assertEqual([], get_speech_comparison(source, heard, language='en')['differences'])

        # Faithful English currency modifiers, spoken signs before kept codes, and unrecognized lookalikes stay non-material.
        for source, heard in (
                ('The trader collected US$5 million before leaving the hall.',
                 'The trader collected 5 million United States dollars before leaving the hall.'),
                (line.format('US$50'), line.format('50 United States dollars')),
                (line.format('S$500'), line.format('500 Singaporean dollars')),
                (line.format('NT$500'), line.format('500 Taiwanese dollars')),
                (line.format('-USD$50'), line.format('minus USD 50')),
                (line.format('-$50'), line.format('minus USD 50')),
                (line.format('$50'), line.format('U.S.D. 50')),
                (line.format('$50'), line.format('50 U.S.D.')),
                (line.format('US$50'), line.format('50 United [music] States dollars')),
                (line.format('£5'), line.format('ABC.X$5')),
                (line.format('$5'), line.format('ABC.X$5'))):
            with self.subTest(nonmaterial_source=source, heard=heard):
                result = get_speech_comparison(source, heard, language='en')
                self.assertEqual([], get_material_regions(result), result['differences'])

        # Three initials are long enough to count as extra speech in this shorter sentence.
        short = 'The clerk recorded {} in the ledger this morning.'
        for heard in ('50 U.S.D.', 'U.S.D. 50'):
            result = get_speech_comparison(short.format('$50'), short.format(heard), language='en')
            self.assertEqual([], get_material_regions(result))
            self.assertIn('numeric_normalization', result['differences'][0]['ambiguity'])

        # Disagreeing currency readings must not falsely corroborate via a shared bare-amount replace block.
        for source, first, second in (
                ('HK$5', '5 H. K dollars', '5 N. Z dollars'),
                ('£5', '5 USD', '5 CAD'),
                ('CAD$5', 'USD 5', '5 AUD'),
                ('£5', '5 bright Hong Kong dollars', '5 United States dollars'),
                ('CAD$5', '5 United States dollars', '5 Singaporean dollars')):
            with self.subTest(disagree_source=source, first=first, second=second):
                p1 = get_speech_comparison(line.format(source), line.format(first), language='en')
                p2 = get_speech_comparison(line.format(source), line.format(second), language='en')
                self.assertEqual([], get_corroborated_regions(p1, p2))

        # Dropped signs beside kept codes, incompatible/broken/word/single-letter codes, broken sign words,
        # and mixed 3-digit US/EU decimal swaps remain material.
        for source, heard in (
                (line.format('-USD$50'), line.format('USD 50')),
                (line.format('-$50 USD'), line.format('50 USD')),
                ('The clerk paid $50. USD rose in value that morning.',
                 'The clerk paid 50. USD rose in value that morning.'),
                (line.format('$50 USD'), line.format('50. USD')),
                (line.format('£50'), line.format('50 USD')),
                (line.format('€50'), line.format('50 USD')),
                (line.format('¥50'), line.format('50 USD')),
                (line.format('CAD$50'), line.format('50 USD')),
                (line.format('US$50'), line.format('50 CAD')),
                (line.format('£50'), line.format('USD 50')),
                (line.format('£50'), line.format('U.S.D. 50')),
                (line.format('€50'), line.format('50 U.S.D.')),
                (line.format('USD $50'), line.format('USD. 50')),
                (line.format('-5'), line.format('minus [pause]. 5')),
                (line.format('$50'), line.format('50. USD')),
                (line.format('$50'), line.format('USD. 50')),
                (line.format('$50'), line.format('50 cup')),
                (line.format('$50'), line.format('50 cop')),
                (line.format('$50'), line.format('cup 50')),
                (line.format('$50'), line.format('50 A')),
                (line.format('$50'), line.format('A 50')),
                (line.format('$50'), line.format('50 S')),
                (line.format('-5'), line.format('minus. 5')),
                (line.format('-$50'), line.format('minus. $50')),
                (line.format('1,234.567'), line.format('1.234,567')),
                (line.format('1.234,567'), line.format('1,234.567')),
                ('The clerk paid $50 today and $10 tomorrow.',
                 'The clerk paid 50 yesterday and 10 dollars tomorrow.')):
            with self.subTest(material_source=source, heard=heard):
                result = get_speech_comparison(source, heard, language='en')
                self.assertEqual(1, len(get_material_regions(result)), result['differences'])
                self.assertEqual(1, len(get_corroborated_regions(result, result)))

        # Dropped sign beside kept code reports just the sign without a spurious currency symbol mismatch.
        dropped_sign_code = get_speech_comparison(line.format('-USD$50'), line.format('USD 50'), language='en')
        self.assertEqual([['-50']], [r['expected_tokens'] for r in get_material_regions(dropped_sign_code)])
        self.assertEqual([['50']], [r['observed_tokens'] for r in get_material_regions(dropped_sign_code)])

    def test_4433_score3_regressions_periodless_codes_initialisms_breaks_and_millions_swaps(self):
        line = self.LINES[0]
        long_line = 'The clerk carefully recorded {} in the heavy leather ledger this Tuesday morning.'
        # Periodless retained initials, shorthand suffix codes, signed currency ranges, and sentence-start codes stay clean.
        for source, heard in (
                (line.format('$50 U.S.'), line.format('50 U S')),
                (line.format('U.S.$50'), line.format('U S 50')),
                (line.format('$50 C.A.D.'), line.format('50 C A D')),
                (line.format('C.A.D.$50'), line.format('C A D 50')),
                (line.format('-U.S.$50'), line.format('-U S 50')),
                (line.format('$5m USD'), line.format('5m USD')),
                (line.format('$5k USD'), line.format('5k USD')),
                (line.format('$5bn USD'), line.format('5bn USD')),
                (line.format('$5.5m USD'), line.format('5.5m USD')),
                ('The broker paid -$50 to -$10 USD at the market that afternoon.',
                 'The broker paid -50 to -10 USD at the market that afternoon.'),
                ('The broker paid -$50 - -$10 USD at the market that afternoon.',
                 'The broker paid -50 - -10 USD at the market that afternoon.'),
                ('USD $50 was recorded in the ledger this morning.',
                 'USD 50 was recorded in the ledger this morning.'),
                ('U.S.$50 was recorded in the ledger this morning.',
                 'U.S. 50 was recorded in the ledger this morning.')):
            with self.subTest(clean_source=source, heard=heard):
                self.assertEqual([], get_speech_comparison(source, heard, language='en')['differences'])

        # Spoken minus between a retained code and digits, and inserted 2-letter/dotted codes, stay non-material.
        for source, heard in (
                (line.format('USD$-50'), line.format('USD minus 50')),
                (line.format('U.S.$-50'), line.format('U.S. minus 50')),
                (line.format('-USD$50'), line.format('USD minus 50')),
                (line.format('$50'), line.format('50 US')),
                (line.format('$50'), line.format('US 50')),
                (line.format('$50'), line.format('50 U.S.')),
                (line.format('$50'), line.format('U.S. 50'))):
            with self.subTest(nonmaterial_source=source, heard=heard):
                result = get_speech_comparison(source, heard, language='en')
                self.assertEqual([], get_material_regions(result), result['differences'])

        # Longer dotted initialisms cannot satisfy or fabricate currency codes; cross-sentence denominations,
        # broken retained initials, unaligned spaced initials, and millions-scale 3-digit swaps are material.
        for source, heard, lang in (
                (long_line.format('$50'), long_line.format('50 U.S.B.'), 'en'),
                (long_line.format('$50'), long_line.format('X.U.S. 50'), 'en'),
                (long_line.format('$50'), long_line.format('50 U. S. B.'), 'en'),
                (long_line.format('$50'), long_line.format('X. U.S. 50'), 'en'),
                (line.format('U.S.$50'), line.format('U S. 50'), 'en'),
                (line.format('$50 U.S.'), line.format('50 U, S'), 'en'),
                (line.format('$50'), line.format('50 U S'), 'en'),
                (line.format('$50'), line.format('50 U..S'), 'en'),
                (line.format('USD$50'), line.format('USD minus 50'), 'en'),
                (line.format('USD$-50'), line.format('USD minus. 50'), 'en'),
                (line.format('USD$-50'), line.format('USD. minus 50'), 'en'),
                ('The clerk paid £50. 60 was the fee in the hall.',
                 'The clerk paid 50. 60 dollars was the fee in the hall.', 'en'),
                ('The clerk paid $50. 60 was the fee in the hall.',
                 'The clerk paid 50. 60 dollars was the fee in the hall.', 'en'),
                (line.format('£50'), line.format('50 U.S.D.'), None),
                (line.format('£50'), line.format('U.S.D. 50'), None),
                (line.format('£50'), line.format('50 USD'), None),
                (line.format('CAD$50'), line.format('50 USD'), None),
                (line.format('£50'), line.format('50 U.S.D.'), 'de'),
                (line.format('1,234,567.890'), line.format('1.234.567,890'), 'en'),
                (line.format('1.234.567,890'), line.format('1,234,567.890'), 'en')):
            with self.subTest(material_source=source, heard=heard, lang=lang):
                result = get_speech_comparison(source, heard, language=lang)
                self.assertEqual(1, len(get_material_regions(result)), result['differences'])
                self.assertEqual(1, len(get_corroborated_regions(result, result)))

        # U.S.B. and X.U.S. must not fabricate a bogus US$ currency mismatch on £50 or CAD$50.
        gbp_usb = get_speech_comparison(long_line.format('£50'), long_line.format('50 U.S.B.'), language='en')
        self.assertEqual([['£50']], [r['expected_tokens'] for r in get_material_regions(gbp_usb)])
        self.assertEqual([['50']], [r['observed_tokens'] for r in get_material_regions(gbp_usb)])

        # Bare dropped dollar sign keeps the written currency symbol in material evidence.
        bare_dollar = get_speech_comparison(line.format('$50'), line.format('50'), language='en')
        self.assertEqual([['$50']], [r['expected_tokens'] for r in get_material_regions(bare_dollar)])
        self.assertEqual([['50']], [r['observed_tokens'] for r in get_material_regions(bare_dollar)])

        # Pure European thousands grouping stays clean.
        self.assertEqual([], get_speech_comparison(
            line.format('1,000,000'), line.format('1.000.000'), language='en')['differences'])

    def test_4433_score4_kept_codes_signed_lists_and_spoken_signs_keep_the_currency(self):
        line = 'The clerk carefully recorded {} in the heavy leather ledger this Tuesday morning.'
        for source, heard in (
                # An initial of the next or previous sentence is not part of the kept code.
                ('The clerk paid $50 U.S. A. Smith signed the ledger.',
                 'The clerk paid 50 U.S. A. Smith signed the ledger.'),
                ('See Section C. C.A.D.$50 was paid to the clerk today.',
                 'See Section C. C.A.D. 50 was paid to the clerk today.'),
                # Every item of a list with one trailing code can carry its own sign.
                (line.format('$50 and -$10 USD'), line.format('50 and -10 USD')),
                (line.format('-$50, -$20 and +$10 USD'), line.format('-50, -20 and +10 USD'))):
            with self.subTest(clean_source=source, heard=heard):
                self.assertEqual([], get_speech_comparison(source, heard, language='en')['differences'])

        for source, heard in (
                ('-$50 and -$10', '-50 and -10 dollars'), ('+$50 and -$10', '+50 and -10 dollars'),
                ('-$50 or -$10', '-50 or -10 dollars'), ('-$50, -$10', '-50, -10 dollars'),
                ('-$50, -$20, and -$10', '-50, -20, and -10 dollars'),
                ('-$5 million and -$10 million', '-5 million and -10 million dollars'),
                # A signed range can share a spoken unit too.
                ('-$50 to -$10', '-50 to -10 dollars'), ('-$50 - -$10', '-50 - -10 dollars'),
                # The sign word separates periodless initials from the digits.
                ('U.S.$-50', 'U S minus 50'), ('-U.S.$50', 'U S minus 50'), ('C.A.D.$-50', 'C A D minus 50'),
                ('U.S.$+50', 'U S plus 50'),
                # Another change in the sentence must not hide a kept code.
                ('U.S.$50 today', 'U S 50 yesterday'), ('U.S.$-50 today', 'U S minus 50 yesterday')):
            with self.subTest(nonmaterial_source=source, heard=heard):
                result = get_speech_comparison(line.format(source), line.format(heard), language='en')
                self.assertEqual([], get_material_regions(result), result['differences'])
                self.assertTrue(result['differences'])

        for source, heard, expected, observed in (
                # A dropped sign stays visible beside a kept code and inside a list.
                ('-$50 U.S.', '50 U.S.', '-50', '50'),
                ('-$50 and -$10', '50 and -10 dollars', '-50', '50'),
                ('-$50 and -$10', '-50 and 10 dollars', '-10', '10'),
                # A clause dash, a semicolon or a full stop still ends the reading.
                ('$50 and - $10', '50 and - 10 dollars', '$50', '50'),
                ('-$50; -$10', '-50; -10 dollars', '-$50', '-50'),
                ('$50. And -$10', '50. And -10 dollars', '$50', '50'),
                # Another sign word, no written sign, another code or a stop does not keep the code.
                ('U.S.$-50', 'U S plus 50', '-US$50', '50'), ('U.S.$50', 'U S minus 50', 'US$50', '50'),
                ('U.S.$-50', 'C A D minus 50', '-US$50', '50'), ('U.S.$-50', 'U S. minus 50', '-US$50', '50'),
                # A code attached to more letters is not that code, kept or not.
                ('$50 U.S.', '50 U.S.B.', 'US$50', '50'), ('U.S.$50', 'X.U.S. 50', 'US$50', '50'),
                ('$50', '50 U.S.B', '$50', '50'), ('$50', '50 USD.com', '$50', '50'), ('$50', 'foo.USD 50', '$50', '50'),
                # A stop after the sign word drops the sign and the currency together.
                ('USD$-50', 'USD minus. 50', '-US$50', '50'), ('£-50', 'USD minus. 50', '-£50', '50')):
            with self.subTest(material_source=source, heard=heard):
                result = get_speech_comparison(line.format(source), line.format(heard), language='en')
                self.assertEqual([([expected], [observed])],
                                 [(r['expected_tokens'], r['observed_tokens']) for r in get_material_regions(result)])
                self.assertEqual(1, len(get_corroborated_regions(result, result)))

    def test_4433_a_shared_unit_does_not_rescan_every_prefix_of_each_amount_list(self):
        amounts = [f'${n}' for n in range(1, 33)]
        source = ' '.join(amounts) + ' USD'
        heard = source.replace('$', '')
        with patch.object(comparison_module, '_has_reading_break',
                          wraps=comparison_module._has_reading_break) as check:
            self.assertEqual([], get_speech_comparison(source, heard, language='en')['differences'])
        scanned = sum(call.args[2] - call.args[1] for call in check.call_args_list)
        self.assertLessEqual(scanned, len(amounts) * len(heard))

    def test_4393_the_same_number_in_figures_and_words_is_no_difference(self):
        self._assert_outcomes((
            ('42', 'forty-two'), ('0', 'zero'), ('7', 'seven'), ('12', 'twelve'), ('80', 'eighty'),
            ('200', 'two hundred'), ('250', 'two hundred and fifty'), ('100', 'a hundred'),
            ('1,500', 'fifteen hundred'), ('1,500', 'one thousand five hundred'), ('1500', '1,500'),
            ('1,500', 'one thousand, five hundred'), ('1005', 'one thousand and five'),
            ('12,345', 'twelve thousand three hundred and forty-five'), ('5 hundred', '500'),
            ('5 million', 'five million'), ('5,000,000', 'five million'), ('1.5 million', 'one point five million'),
            ('1.5 million', '1,500,000'), ('2,003,004', 'two million three thousand and four'),
            ('3.5', 'three point five'), ('1.05', 'one point oh five'), ('0.5', 'zero point five'), ('3.50', '3.5'),
            ('21st', 'twenty-first'), ('3rd', 'third'), ('100th', 'one hundredth'), ('100th', 'hundredth'),
            ('1,000th', 'thousandth'), ('30th', 'thirtieth'),
            ('1984', 'nineteen eighty-four'), ('1905', 'nineteen oh five'), ('1900', 'nineteen hundred'),
            ('2005', 'two thousand and five'), ('2024', 'twenty twenty-four'),
            ('5:30', 'five thirty'), ('5:05', 'five oh five'), ('911', 'nine one one'), ('747', 'seven forty-seven'),
            ('May 5', 'May fifth'), ('July 4, 1776', 'July fourth, seventeen seventy-six'),
            ('one hundred and twenty', 'one hundred twenty'), ('20-second', 'twenty second'),
            ('2-3', 'two-three'), ('5 dollars and 50 cents', 'five dollars and fifty cents'),
            ('50%', 'fifty%'), ('500€', 'five hundred€'), ('21ST', 'twenty-first'),
            ('$1.25 million', '$1,250,000'), ('2005 million', 'two thousand five million'), ('500 thousandth', '500,000th'),
            ('1.5 million and six', '1,500,006'), ('5 thousand, two hundred and six', '5,206'),
            ('one thousand two thousand', '1,000 2,000'), ('one thousand one thousand', '1,000 1,000'),
            ('one thousand zero', '1,000 0'), ('twenty one-way', '20 one-way'), ('two hundred five-pound', '200 five-pound'),
            ('one point zero', '1'), ('1.0', '1'), ('a thousand', '1,000'), ('a million', '1,000,000'),
            ('twenty zero', '20 0'), ('twentieth one', '20th one'), ('3.1416', 'three point one four one six'),
            ('FIVE THOUSAND AND SIX', '5,006')), 'clean')

    def test_4393_a_changed_number_is_material_in_figures_and_words(self):
        self._assert_outcomes((
            ('42', '43'), ('42', 'forty-three'), ('15', 'fifty'), ('1984', '1948'), ('1984', 'nineteen forty-eight'),
            ('1984', 'nineteen eighty'), ('3rd', 'fourth'), ('21st', 'twenty-second'), ('200', 'two thousand'),
            ('five', 'five hundred'), ('1,500', '1,600'), ('1,500', 'sixteen hundred'), ('3.5', 'three point six'),
            ('5 million', 'six million'), ('5 million', 'five billion'), ('5:30', 'six thirty'), ('5:00', '6:00'),
            ('911', 'nine one two'), ('1001', 'one hundred one'), ('205', 'twenty-five'),
            ('twenty-one', 'twenty-two'), ('one hundred and twenty', 'one hundred thirty'),
            ('one hundred and twenty-one', 'one hundred twenty-two'),
            ('May 5', 'May sixth'), ('May 5, 1984', 'May fifth, nineteen eighty-five'), ('$15', 'fifty dollars'),
            ('42 dollars and 50 cents', '$52.50'), ('42 dollars and 50 cents', '$42.60'), ('5%', 'six percent'),
            ('1/2', '1/3'), ('$1.25 million', '$1.35 million'), ('42.50€', '52 euros and 50 cents'),
            ('twentieth one', '30th one')), 'material')

    def test_4393_an_unproven_number_stays_at_review(self):
        self._assert_outcomes((
            ('007', 'seven'), ('5:00', 'five'), ("5:00", "five o'clock"), ('.45', 'forty-five'), ('0.5', '.5'),
            ('1.000', 'one thousand'), ('1/2', 'one two'), ('1/2', 'one half'), ('3.5', 'three and a half'),
            ('5th', 'five'), ('5%', 'five'), ('$5', 'five'), ('-5', 'five'), ('£five', '€5'),
            ('10 5', '105'), ('24/7', 'twenty-four seven'), ('42', 'forty to'), ('#7', 'seven'),
            ('£2.50', 'two fifty'), ('2.50', 'two fifty'), ('5 6 7', 'five six'), ('42', 'forty-two dollars'),
            ('$5', 'five euros'), ('1,500', 'one thousand five hundred 500'), ('1,500', 'one 500'), ("1990's", '1990'),
            ('5, and 6', '5, 6'), ('5.5', '5 0.5'), ('1005', 'ten five'), ('42', 'four two'),
            ('1984', 'nineteen eighty-fourth'), ('100', 'first hundred'), ('100th', 'first hundred'), ('24/7', 'twenty-four, seven'),
            ('105', 'one hundred, five'), ('5 6', 'five apples 6'), ('0', 'oh'), ('forty two', '42 two'),
            ('a hundred', 'hundred'), ('one hundred and seven', 'hundred and seven'), ('100', 'hundred')), 'review')
        self.assertEqual('review', get_speech_comparison('.45 was the reading on the old gauge.',
                                                         'Forty-five was the reading on the old gauge.')['status'])
        # Whisper writes a sound it did not take for speech in brackets.
        for heard in ('[15]', '[16]'):
            result = get_speech_comparison(self.LINES[0].format('fifteen'), self.LINES[0].format(heard))
            self.assertEqual(('review', []), (result['status'], get_material_regions(result)))
        # Only a date is read as an ordinal, and the month has to stand before the day.
        self.assertEqual('review', get_speech_comparison('5 boats came back to the old harbour in May',
                                                         'Fifth boats came back to the old harbour in May')['status'])

    def test_4393_two_recognizers_agree_on_the_value_and_not_on_its_spelling(self):
        for source, first, second, other in (
                ('nineteen eighty-four', 'nineteen eighty-five', '1985', '1986'),
                ('twenty-one', '22', 'twenty-two', 'twenty-three'),
                ('1,500', '1,600', 'sixteen hundred', '1,700'),
                ('5 million', '6 million', 'six million', '7 million'),
                ('42 dollars and 50 cents', '$52.50', '52 dollars and 50 cents', '$62.50')):
            with self.subTest(source=source):
                results = [get_speech_comparison(self.LINES[0].format(source), self.LINES[0].format(heard))
                           for heard in (first, second, other)]
                agreed = get_corroborated_regions(results[0], results[1])
                self.assertEqual(['replace'], [region['kind'] for region in agreed])
                self.assertEqual(agreed, get_corroborated_regions(results[1], results[0]))
                self.assertEqual([], get_corroborated_regions(results[0], results[2]))
        result = get_speech_comparison(self.LINES[0].format('twenty-one'), self.LINES[0].format('twenty-two'))
        self.assertEqual([dict(kind='replace', expected_from=2, expected_to=4, expected_tokens=['twenty', 'one'],
                               observed_tokens=['22'])], get_material_regions(result))
        self.assertEqual('number_mismatch', result['differences'][0]['internal_defect'])

    def test_4393_only_the_last_number_of_a_cut_off_transcript_stays_at_review(self):
        line = 'We carefully read the old value '
        for heard, regions in (('25', 0), ('twenty six', 0), ('26', 0), ('26 ', 0), ('26.', 1), ('26”', 1)):
            with self.subTest(heard=heard):
                self.assertEqual(regions, len(get_material_regions(get_speech_comparison(line + '25', line + heard))))
        self.assertEqual(1, len(get_material_regions(get_speech_comparison(
            'We read the 25 old values again', 'We read the 26 old values again'))))
        self.assertEqual([], get_speech_comparison('Chapter Five', 'Chapter 5.')['differences'])
        self.assertEqual('review', get_speech_comparison('Chapter Five', 'Chapter 6.')['status'])

    def test_4393_a_moved_number_does_not_shift_the_words_around_it(self):
        source = 'Someone paid 5 dollars and the captain moved a crate inside.'
        result = get_speech_comparison(source, 'Someone paid dollars and the captain moved a crate inside 5.')
        self.assertEqual([('delete', ['5'], []), ('insert', [], ['5'])],
                         [(b['kind'], b['expected_tokens'], b['observed_tokens']) for b in result['differences']])
        self.assertEqual([], get_material_regions(result))
        swapped = get_speech_comparison('He took 5 apples and then 9 pears to the old mill.',
                                        'He took nine apples and then five pears to the old mill.')
        self.assertEqual([['9'], ['5']], [r['observed_tokens'] for r in get_material_regions(swapped)])

    def test_4393_number_blocks_keep_raw_counts_and_pronunciation_limits(self):
        line = self.LINES[0]
        result = get_speech_comparison(line.format('42'), line.format('forty-two'))
        self.assertEqual((11, 12, 11, 0, 1), tuple(result[key] for key in (
            'expected_words', 'observed_words', 'matched_words', 'unmatched_expected', 'unmatched_observed')))
        result = get_speech_comparison(line.format('one hundred and twenty'), line.format('one hundred thirty'))
        self.assertEqual((4, 3), (result['unmatched_expected'], result['unmatched_observed']))
        result = get_speech_comparison(line.format('one hundred and twenty'), line.format('120'))
        self.assertEqual((3, 0), (result['unmatched_expected'], result['unmatched_observed']))
        for regions, material in (([(2, 3)], 0), ([(3, 4)], 1)):
            result = get_speech_comparison(line.format('42'), line.format('43'), ambiguous_expected_regions=regions)
            self.assertEqual(material, len(get_material_regions(result)))
        # Words that already match are not compared again as numbers.
        with patch('speech_verification_compare._get_number_mismatches') as compared:
            get_speech_comparison(line.format('42'), line.format('42'))
        compared.assert_not_called()
        # Matching numbers do not use up the limit on reported differences.
        many = ' '.join(f'line {i} ends.' for i in range(10, 60))
        spoken = ' '.join(f'line {_get_spelled_number(i)} ends.' for i in range(10, 60))
        self.assertEqual([], get_speech_comparison(many, spoken)['differences'])

    def test_4393_chinese_numbers_match_by_value_inside_the_same_text(self):
        inline = '现在有{}个人，他们在这里等你，今天，明天，后天，大家都来。'
        spaced = '现在 有 {} 个 人 在 这里 等 你 回来。'
        for lines, pairs, outcome in (
                ((inline, spaced), (('二十', '20'), ('二十五', '25'), ('十五', '15'), ('一百零五', '105'), ('一百五', '150'),
                                    ('两千', '2000'), ('一万二', '12000'), ('一亿二千万', '120000000'), ('3万', '30000'),
                                    ('二〇二五', '2025'), ('二〇二五', '二千零二十五'), ('一万亿', '1000000000000'),
                                    ('两萬', '2万'), ('一万零三十', '10030'), ('一千零十五', '1015'),
                                    ('二千零十五', '2015'), ('一万零十五', '10015'), ('一万零十', '10010'),
                                    ('一百十', '110'), ('〇〇七', '007')), 'clean'),
                ((inline, spaced), (('二十', '二十一'), ('二十', '30'), ('一百零五', '150'), ('三万', '3000'),
                                    ('一千零十五', '1005'), ('一百十', '200'), ('〇〇七', '8')), 'material'),
                ((inline, spaced), (('二十', '很多'), ('〇〇七', '7'), ('05', '五')), 'review'),
                ((spaced,), (('二十', '20%'),), 'review')):
            self._assert_outcomes(pairs, outcome, lines)
        cut = '现在 有 人 在 这里 等 {}'
        self.assertEqual([], get_material_regions(get_speech_comparison(cut.format('二十'), cut.format('二十一'))))
        for heard in ('[20]', '[30]'):
            result = get_speech_comparison(spaced.format('二十'), spaced.format(heard))
            self.assertEqual(('review', []), (result['status'], get_material_regions(result)))
        cut = '现在 有 {} 个人 在 这里 等 你'
        self.assertEqual(1, len(get_material_regions(get_speech_comparison(cut.format('二十'), cut.format('二十一')))))
        cut = '现在，他们，在这里，等你，今天，明天，有{}个人在这里等你'
        self.assertEqual(1, len(get_material_regions(get_speech_comparison(cut.format('二十'), cut.format('二十一')))))

    CHINESE_LINE = '他们说{}，今天，明天，后天，这里，大家都会记得。'

    def test_4393_chinese_estimates_are_not_numbers(self):
        self._assert_outcomes((
            ('等了一两天', '等了十二天'), ('等了一两天', '等了12天'), ('等一两个小时', '等十二个小时'),
            ('等了两三天', '等了二十三天'), ('来了两三个', '来了23个'), ('他三四十岁', '他三百四十岁'),
            ('他三四十岁', '他340岁'), ('有二三十个', '有二百三十个'), ('有七八十个', '有780个'),
            ('他十五六岁', '他六十六岁'), ('他十七八岁', '他八十八岁'), ('他十二三岁', '他33岁'),
            ('他二十三四岁', '他二十七岁'), ('有一两千人', '有一万二千人'), ('有一两千人', '有12000人'),
            ('有一两百人', '有一千二百人'), ('有两三百人', '有两千三百人'), ('有三五百人', '有3500人'),
            ('有百十个', '有二百个'), ('有一两万人', '有十二万人'), ('有二三十万人', '有二百三十万人'),
            ('有一两百万人', '有一千二百万人'), ('三七分', '三十七分'), ('二八分', '28分'),
            ('不管三七二十一', '不管3721'), ('来了三五个', '来了35个'), ('来了三四五个', '来了345个'),
            ('来了一两个', '来了一二个'), ('两两结伴', '二两结伴'), ('有一两百人', '有两三百人'),
            ('有一两千人', '有三两千人'), ('他三四十岁', '他三五十岁'), ('来了一二三个', '来了123个'),
            ('来了七八九个', '来了789个'),
        ), 'review', (self.CHINESE_LINE,))
        # An estimate does not hide a changed number beside it.
        self._assert_outcomes((('一两天花了二十块', '一两天花了三十块'), ('三四十人等了二十天', '三四十人等了12天')),
                              'material', (self.CHINESE_LINE,))

    def test_4393_the_chinese_tael_is_a_unit_and_not_a_two(self):
        for outcome, pairs in (
                ('clean', (('给了十两银子', '给了10两银子'), ('给了五十两银子', '给了50两银子'),
                           ('给了三百两', '给了300两'), ('给了一百两', '给了100两'), ('给了一千两', '给了1000两'),
                           ('给了五十兩', '给了50兩'), ('来了兩个人', '来了2个人'), ('给了一万两', '给了1万两'), ('给了二两酒', '给了2两酒'), ('给了三千两百两', '给了3200两'),
                           ('来了两个人', '来了2个人'), ('来了两百人', '来了200人'), ('来了两亿人', '来了2亿人'),
                           ('来了一亿零两万人', '来了100020000人'), ('买了十五千克', '买了15千克'))),
                ('material', (('给了十两银子', '给了一两银子'), ('给了五十两银子', '给了六十两银子'),
                              ('给了三百两', '给了200两'), ('给了一千两', '给了一百两'), ('来了两个人', '来了三个人'),
                              ('来了两千人', '来了三千人'))),
                ('review', (('给了十两', '给了12'), ('给了三百两', '给了320'), ('给了一百两', '给了120'),
                            ('给了一千两', '给了1200'), ('给了五十两', '给了52')))):
            self._assert_outcomes(pairs, outcome, (self.CHINESE_LINE,))

    def test_4393_numerals_inside_chinese_words_are_not_quantities(self):
        self._assert_outcomes((
            ('千万不可以', '万万不可以'), ('十分感谢', '万分感谢'), ('万般无奈', '百般无奈'), ('万般无奈', '千般无奈'),
            ('一般刁难', '百般刁难'), ('万一下雨', '一万一下雨'), ('万一下雨', '11000下雨'), ('万岁', '千岁'),
            ('十万火急', '万分火急'), ('千万', '一千万'), ('万万', '一亿'), ('百分', '一百分'),
            ('买了几千克', '买了几十千克'), ('四万万同胞', '4万万同胞'),
            # These runs break the order of the units.
            ('三千百人', '3100人'), ('三万千人', '31000人'), ('一亿万人', '100010000人'), ('一亿零万人', '100010000人'),
            ('零五百人', '500人'), ('十二百人', '12百人'), ('一百两千人', '2100人'),
        ), 'review', (self.CHINESE_LINE,))
        self._assert_outcomes((('第九章', '第9章'), ('等了十分钟', '等了10分钟'), ('花了一千万', '花了10000000'), ('十万火急', '10万火急')),
                              'clean', (self.CHINESE_LINE,))
        self._assert_outcomes((('千万别忘了二十块', '千万别忘了三十块'), ('百分之五十', '百分之六十')),
                              'material', (self.CHINESE_LINE,))

    def test_4393_chinese_numerals_keep_their_place_values(self):
        self._assert_outcomes([(f'来了{spelled}人', f'来了{value}人') for spelled, value in (
            ('一千零十', 1010), ('两千零十', 2010), ('一万零十一', 10011), ('一千零十五', 1015), ('一万零一十', 10010),
            ('一百一', 110), ('两百五', 250), ('一千零五十', 1050), ('一万零五百', 10500), ('一亿零五十万', 100500000),
            ('一千零一', 1001), ('三千两百', 3200), ('十二万三千四百五十六', 123456), ('一万二千亿', 1200000000000),
            ('3万5千', 35000), ('3千5百', 3500), ('5百万', 5000000), ('1亿2000万', 120000000), ('十', 10),
            ('两万', '2万'), ('兩百', 200), ('兩萬', 20000), ('兩億', 200000000), ('三億', 300000000), ('五千萬億', '5000万亿'), ('一百〇五', 105),
            ('一亿零三千', 100003000), ('1亿零500万', 105000000), ('一亿零两万', 100020000),
            ('二零二六', 2026), ('一零零五', 1005), ('九一一', 911), ('九零', 90), ('零五', '05'), ('一二三零', 1230))],
            'clean', (self.CHINESE_LINE,))
        self._assert_outcomes([(f'来了{spelled}人', f'来了{value}人') for spelled, value in (
            ('一千零十', 1000), ('一千零十', 1001), ('一万零十一', 10001), ('一千零十五', 1005), ('一千零一', 1100),
            ('二零二六', 2025), ('九一一', 912), ('九零', 80), ('3万5千', 30005), ('9' * 24 + '万', '8' * 24 + '万'))],
            'material', (self.CHINESE_LINE,))
        # A longer run is text. Python also refuses to convert very long numbers.
        self._assert_outcomes([(f'来了{"9" * size}万人', f'来了{"8" * size}万人') for size in (25, 5000)],
                              'review', (self.CHINESE_LINE,))
        # The name of the unit can be the last word that the transcript kept.
        cut = '他们说，今天，明天，后天，这里，来了{}'
        self.assertEqual([], get_material_regions(get_speech_comparison(cut.format('二十万'), cut.format('三十万'))))
        first, second, other = (get_speech_comparison(self.CHINESE_LINE.format('来了二十人'), self.CHINESE_LINE.format(heard))
                                for heard in ('来了三十人', '来了30人', '来了四十人'))
        self.assertEqual(['他们说来了30人'], first['differences'][0]['changed_numbers'][0]['observed_tokens'])
        self.assertEqual([1, 0], [len(get_corroborated_regions(first, result)) for result in (second, other)])

    def test_4393_chinese_decimals_keep_their_point(self):
        for outcome, pairs in (
                ('clean', (('3.50', '3.5'), ('3.500', '3.5'), ('3.50万', '3.5万'), ('3.0', '3.00'),
                           ('1.05万', '1.050万'), ('3.5万', '35000'))),
                ('material', (('3.5', '3.6'), ('3.5万', '3.6万'), ('3.05', '3.5'), ('3.0', '3.5'),
                              ('1.05万', '1.5万'), ('0.0万', '0.1万'), ('1,500', '1,50'), ('一样.50', '一样.5'))),
                ('review', (('3.5万零一', '3.50001'), ('3.5千零一', '3.5001'), ('3.5百零一', '3.501')))):
            self._assert_outcomes([(f'有{a}人', f'有{b}人') for a, b in pairs], outcome, (self.CHINESE_LINE,))

    def test_4367_a_trailing_currency_sign_is_read_like_a_leading_one(self):
        line = 'The clerk confirmed {} for the parcel before closing the shop.'

        def compare(source, heard):
            return get_speech_comparison(line.format(source), line.format(heard))

        for amount in ('500', '1,500', '1,500.50', '5 million', '500k', '10 000'):
            for gap in ('', ' ', '\u202f'):
                euros = amount + gap + '€'
                for heard in (euros, '€' + amount):
                    self.assertEqual([], compare(euros, heard)['differences'], heard)
                    self.assertEqual([], compare(heard, euros)['differences'], heard)
                for heard in (amount + gap + '£', '£' + amount, amount + gap + '$'):
                    with self.subTest(source=euros, heard=heard):
                        result = compare(euros, heard)
                        self.assertEqual(['currency_symbol_mismatch'], [b['internal_defect'] for b in result['differences']])
                        self.assertEqual(1, len(get_corroborated_regions(result, compare(euros, heard))))
                        self.assertEqual([], get_corroborated_regions(result, compare(euros, euros)))
        for amount, heard, regions in (('500€', '500 euros', 0), ('5 million €', '5 million euros', 0),
                                       ('500 euros', '500€', 0), ('500$', '500 dollars', 0), ('500$', 'US$500', 0),
                                       ('500€', '500 dollars', 1), ('500€', '500 pounds', 1),
                                       ('5 million €', '5 million dollars', 1), ('500$', '500 euros', 1)):
            with self.subTest(source=amount, heard=heard):
                result = compare(amount, heard)
                leading = compare('€$'['$' in amount] + amount.strip(' €$') if amount[-1] in '€$' else amount, heard)
                self.assertEqual(regions, len(get_material_regions(result)))
                self.assertEqual(get_material_regions(leading), get_material_regions(result))
                self.assertEqual(not regions, 'numeric_normalization' in result['differences'][0]['ambiguity'])
        # The sign can be the last character of the text, or stand after the first word.
        for source, heard in (('The clerk at the shop wrote down 500€', 'The clerk at the shop wrote down 500£'),
                              ('Thousand€ bids arrived at the old mill before 5.',
                               'Thousand£ bids arrived at the old mill before 5.')):
            self.assertEqual(1, len(get_material_regions(get_speech_comparison(source, heard))))

    def test_4367_a_currency_sign_belongs_to_one_amount(self):
        line = 'The clerk confirmed {} before closing the shop.'
        for source, heard, tokens in (
                ('500€ 3 times', '500£ 3 times', [['£500']]),
                ('500€ and 600€', '500£ and 600£', [['£500'], ['£600']]),
                ('500€-600€', '500£-600£', [['£500'], ['£600']]),
                ('500 €600', '500 £600', [['£600']]),
                ('500 € 600', '500 £ 600', [['£600']]),
                ('500 €-600', '500 £-600', [['£600']]),
                ('5 10€', '5 10£', [['£10']]),
                ('the million€', 'the million£', [['£million']]),
                ('500€, million by million', '500£, million by million', [['£500']]),
                ('500€600', '500£600', [['£600']]),
                ('500 €, 600 men', '500 £, 600 men', [['£500']]),
                ('5€ and 25 cents', '5£ and 25 cents', [['£5']])):
            with self.subTest(source=source):
                result = get_speech_comparison(line.format(source), line.format(heard))
                self.assertEqual(tokens, [r['observed_tokens'] for r in get_material_regions(result)])
        # Two recognizers that name different coins do not agree, whichever side the sign is on.
        for amount in ('5', '5,000'):
            source = line.format(amount + '£ and 25 pence')
            cents, pence = (get_speech_comparison(source, line.format(f'{amount}€ and 25 {coin}')) for coin in ('cents', 'pence'))
            self.assertEqual([], get_corroborated_regions(cents, pence))
            self.assertEqual(1, len(get_corroborated_regions(cents, cents)))

    def test_4377_prepared_breaks_cover_fractional_amounts(self):
        from speech_verification import get_speech_expectation

        line = 'The broker paid {} at the market that afternoon.'
        for short, *names, other in (('Cdn', 'C.A.D.', 'C. A. D.', 'Canadian', 'US'), ('Aus', 'A.U.', 'Australian', 'Canadian')):
            for amount, readings in (
                    ('$75.50', ('75 dollars and 50 cents {}', '75 {} dollars and 50 cents')),
                    ('$1,075.50', ('1,075 dollars and 50 cents {}', '1,075 {} dollars and 50 cents')),
                    ('$75.00', ('75 dollars {}', '75 {} dollars'))):
                for periods, breaks in (('.', ()), ('..', (4,))):
                    source = line.format(f'{short}{periods} {amount}')
                    prepared = get_speech_normalization(source)
                    self.assertNotIn('$', prepared['text'])
                    _, positions = get_speech_expectation(prepared['text'], source, prepared['transformations'])
                    self.assertEqual(breaks, positions)
                    for heard in readings:
                        for spoken in names:
                            with self.subTest(source=source, heard=heard, spoken=spoken):
                                result = get_speech_comparison(prepared['text'], line.format(heard.format(spoken)),
                                                               reading_break_positions=positions)
                                self.assertEqual(['insert'] if breaks else [],
                                                 [r['kind'] for r in get_corroborated_regions(result, result)])
                        # Another country is not the name of this abbreviation.
                        result = get_speech_comparison(prepared['text'], line.format(heard.format(other)))
                        self.assertNotIn('numeric_normalization', result['differences'][1]['ambiguity'])
        # A break after the amount, or far before it, is not inside the reading.
        for positions in ((3,), (9,)):
            result = get_speech_comparison(line.format('Cdn. 75 dollars and 50 cents'),
                                           line.format('75 C.A.D. dollars and 50 cents'), reading_break_positions=positions)
            self.assertEqual([], get_material_regions(result))
        # A dollar name that is said somewhere else is not the name of this amount.
        for source, heard, positions in (
                (line.format('Cdn. 75 dollars'), 'The C.A.D. broker paid 75 dollars at the market that afternoon.', ()),
                (line.format('Cdn. 75 dollars'), 'The broker paid 75 dollars at the C.A.D. market that afternoon.', (4,))):
            with self.subTest(heard=heard):
                result = get_speech_comparison(source, heard, reading_break_positions=positions)
                self.assertEqual([], get_material_regions(result))
                inserted, = (b for b in result['differences'] if b['kind'] == 'insert')
                self.assertEqual([], inserted['ambiguity'])
        # Cents alone record no break. The name is still part of the reading.
        for heard in ('50 cents Canadian', '50 Canadian cents'):
            result = get_speech_comparison(line.format('Cdn. 50 cents'), line.format(heard))
            self.assertEqual([[], ['numeric_normalization']], [b['ambiguity'] for b in result['differences']])

    def test_4367_4393_4377_score1_edge_case_regressions(self):
        from speech_verification import get_speech_expectation

        # Clock times stay distinct from plain hundreds/thousands and catch :00 changes.
        self._assert_outcomes((
            ('5:30', '530'), ('5:30', 'five hundred and thirty'),
            ('12:30', '1,230'), ('12:30', 'one thousand two hundred and thirty'),
            ('12:05', '1,205'), ('99:99', '9,999'),
            ('5:30 million', '530,000,000'), ('5:30th', 'five hundred thirtieth'),
            ('05:30', '5:30'), ('05:30', 'five thirty'),
        ), 'review')
        self._assert_outcomes((('5:30', '5:00'), ('5:05', 'five oh six')), 'material')
        # Recognizers corroborate clock time mismatches across digit and word forms.
        t1 = get_speech_comparison(self.LINES[0].format('5:30'), self.LINES[0].format('six thirty'))
        t2 = get_speech_comparison(self.LINES[0].format('5:30'), self.LINES[0].format('6:30'))
        self.assertEqual(1, len(get_corroborated_regions(t1, t2)))

        # Grammar guards: repeated hundreds, "hundred and a <scale>", "oh" with scale/ordinal,
        # non-decreasing scales, asymmetric ordinals, single-decimal currency, and large scaled precision.
        self._assert_outcomes((
            ('five hundred five hundred', '50,500'), ('two hundred three hundred', '20,300'),
            ('one hundred hundred', '10,000'), ('500', 'five hundred five hundred'),
            ('five hundred and a thousand', '501,000'), ('one hundred and a million', '101,000,000'),
            ('oh one thousand', '1,000'), ('oh first', '01st'),
            ('0.5 million 0.5 million', '1,000,000'), ('0.5 hundred 0.5 hundred', '100'),
            ('1 thousand 0.0001 million 500 thousand', '501,100'),
            ('1984th', 'nineteen eighty-four'), ('100th', 'one zero zero'), ('911th', 'nine one one'),
            ('May 100', 'May hundredth'), ('May 2024', 'May two thousand twenty-fourth'),
            ('May 32', 'May thirty-second'), ('May 0', 'May zeroth'),
            ('$42.50', '$42.5'), ('42.50€', '42.5€'), ('$42.5', '42 dollars and 50 cents'),
        ), 'review')
        self._assert_outcomes((('200 300', 'two hundred three hundred'),), 'clean')
        self._assert_outcomes((
            ('10000000000000000000000000001 thousand', '10000000000000000000000000002 thousand'),
        ), 'material')

        # Lowercase verbs "may"/"march" and punctuated months never license ordinal/cardinal equivalence.
        for authored, heard in (
                ('She may second the motion at the next council meeting.',
                 'She may 2 the motion at the next council meeting.'),
                ('He may first check the lock before opening the old gate.',
                 'He may 1 check the lock before opening the old gate.'),
                ('The soldiers will march 2 miles before sunset.',
                 'The soldiers will march second miles before sunset.'),
                ('He arrived in May. 5 men waited outside the gate.',
                 'He arrived in May. Fifth men waited outside the gate.'),
                ('In May 500 soldiers crossed the bridge before dawn.',
                 'In May five hundredth soldiers crossed the bridge before dawn.')):
            with self.subTest(authored=authored):
                self.assertEqual('review', get_speech_comparison(authored, heard)['status'])

        # Parenthesized trailing currency signs catch symbol swaps like leading signs.
        for authored, heard in (('(500€)', '(500£)'), ('(-500€)', '(-500£)')):
            with self.subTest(authored=authored):
                res = get_speech_comparison(
                    f'The broker paid {authored} at the market yesterday.',
                    f'The broker paid {heard} at the market yesterday.')
                self.assertEqual(['currency_symbol_mismatch'], [b['internal_defect'] for b in res['differences']])
                self.assertEqual(1, len(get_corroborated_regions(res, res)))

        # Fractional prepared money: same-spelling prefixes (U.S., US, CAD), transcript breaks, and wrong country.
        line = 'The broker paid {} at the market that afternoon.'
        for src_amt, heard_amt, material in (
                ('U.S.. $75.50', '75 U.S. dollars and 50 cents', True),
                ('U.S. $75.50', '75 U.S. dollars and 50 cents', False),
                ('US.. $75.50', '75 US dollars and 50 cents', True),
                ('US. $75.50', '75 US dollars and 50 cents', False),
                ('CAD.. $75.50', '75 CAD dollars and 50 cents', True),
                ('CAD. $75.50', '75 CAD dollars and 50 cents', False),
                ('Cdn. $75.50', '75 dollars and 50 cents. Canadian', True),
                ('Cdn. $75.50', '75 dollars and 50 cents! C.A.D.', True),
                ('Cdn. $75.50', '75. Canadian dollars and 50 cents', True),
                ('Cdn. $75.50', '75 Canadian. dollars and 50 cents', True),
                ('Cdn. $75.50', '75 dollars and 50 cents C.A.D..', True),
                ('Cdn. $75.50', '75 dollars and 50 cents C.\u00a0A.\u00a0D.', False),
                ('Cdn. $75.50', '75 U.S. dollars and 50 cents', True),
                ('Cdn. $75.50', '75 dollars and 50 cents U.S.', True)):
            with self.subTest(src_amt=src_amt, heard_amt=heard_amt):
                src = line.format(src_amt)
                prep = get_speech_normalization(src)
                _, pos = get_speech_expectation(prep['text'], src, prep['transformations'])
                res = get_speech_comparison(prep['text'], line.format(heard_amt), reading_break_positions=pos)
                self.assertEqual(material, bool(get_corroborated_regions(res, res)))


    def test_4393_times_dates_and_long_numbers_keep_their_limits(self):
        self._assert_outcomes((
            ('09', 'oh nine'), ('5:09', 'five oh nine'), ('100.5', 'one hundred point five'),
            ('25:30', 'twenty-five thirty'), ('five thousand 5:30', 'five thousand five thirty'),
            ('May 1', 'May first'), ('May 31', 'May thirty-first'), ('MAY 5', 'MAY fifth'),
            ('May 5 1984', 'May fifth 1984'), ('May\u00a05', 'May fifth'), ('5 million five', '5,000,005'),
            ('123456789012345 trillion and five', '123456789012345 trillion 5'),
        ), 'clean')
        self._assert_outcomes((
            ('oh first', 'oh one'), ('oh ten', '010'), ('oh zero', '00'), ('2005', 'two thousand oh five'),
            ('5 thousand 2000', '7000'), ('5 thousand 1000', '6000'), ('5:30', 'five thirtieth'),
            ('5:30', 'five point five thirty'), ('5:30', 'five six'), ('5:30', 'five thirty twelve'),
            ('5:30-6:30', '5:30'), ('5:30 45', '5:30 46'), ('Room 5', 'Room fifth'), ('May 5 6', 'May 5 sixth'),
            ('May 5.5', 'May 5.5th'), ('May 5, 6', 'May 5, sixth'), ('1:100', '1100'), ('3:2', '3:02'),
        ), 'review')
        self._assert_outcomes((
            ('25:30', '6:30'), ('5:30', '6 30'), ('5:30-6:30', '5:30-7:30'), ('10:500', '11:500'),
            ('1:100', '2:200'),
            # Rounding must not hide the last figure of a long number.
            ('12345678901234567 trillion and five', '12345678901234567 trillion 6'),
            ('123456789012345 trillion 0.2511', '123456789012345 trillion 0.2512'),
        ), 'material')
        for authored, heard in (('5 men arrived in the old town in May', '5th men arrived in the old town in May'),
                                ('They all came back in May\n5 men stayed behind.',
                                 'They all came back in May\n5th men stayed behind.')):
            self.assertEqual('review', get_speech_comparison(authored, heard)['status'], authored)

    def test_4367_a_wrapped_trailing_sign_can_follow_a_group_or_a_space(self):
        line = 'The broker paid {} at the market yesterday.'
        for authored, heard in (('(1,500€)', '(1,500£)'), ('(500 €)', '(500 £)'), ('(12.50€)', '(12.50£)')):
            result = get_speech_comparison(line.format(authored), line.format(heard))
            self.assertEqual(1, len(get_corroborated_regions(result, result)), authored)
            self.assertEqual([], get_speech_comparison(line.format(authored), line.format(authored))['differences'])

    def test_4377_a_dollar_name_inside_a_fractional_amount_needs_its_code_and_no_break(self):
        from speech_verification import get_speech_expectation

        def is_material(source, heard):
            prepared = get_speech_normalization(source)
            _, positions = get_speech_expectation(prepared['text'], source, prepared['transformations'])
            result = get_speech_comparison(prepared['text'], heard, reading_break_positions=positions)
            return bool(get_corroborated_regions(result, result))

        line = 'The broker paid {} the market that afternoon.'
        for source, heard, material in (
                # Another country is a change. A lowercase "us" can be the pronoun, and "A" is an article.
                ('Cdn. $75.50 at', '75 US dollars and 50 cents at', True),
                ('Cdn. $75.50 at', '75 u.s. dollars and 50 cents at', True),
                ('Cdn. $75.50 at', '75 United States dollars and 50 cents at', True),
                ('Cdn. $75.50 at', '75 us dollars and 50 cents at', False),
                ('Cdn. $75.50 at', '75 old dollars and 50 cents at', False),
                ('A $75.50 fee at', '75 Australian dollars and 50 cents fee at', True),
                ('A. $75.50 at', '75 Australian dollars and 50 cents at', False),
                ('Cdn. $75.50 at', '75 C.  A.\u00a0D. dollars and 50 cents at', False),
                ('A.U.D. $75.50 at', '75 C.  A. D. dollars and 50 cents at', True),
                ('A.U.D. $75.50 at', '75 C.\u00a0A.\u00a0D. dollars and 50 cents at', True),
                # A code or a letter in front of the amount is still a word that can be repeated.
                ('CAD $75.50 at', 'CAD 75 dollars and 50 cents at', False),
                ('CAD $75.50 at', 'CAD 75 CAD dollars and 50 cents at', True),
                ('C $75.50 at', 'C.A.D. C.A.D. 75 dollars and 50 cents at', True),
                # A sound note is no break, but a stop beside it is.
                ('Cdn. $75.50 at', '75 [laughs] Canadian dollars and 50 cents at', False),
                ('Cdn. $75.50 at', '75 Canadian [laughs] dollars and 50 cents at', False),
                ('Cdn. $75.50 at', '75 [laughs]. Canadian dollars and 50 cents at', True),
                ('Cdn. $75.50 at', '75. [laughs] Canadian dollars and 50 cents at', True),
                ('Cdn. $75.50 at', '75 Canadian [laughs]. dollars and 50 cents at', True),
                ('Cdn. $75.50 at', '75 Canadian.. dollars and 50 cents at', True),
                # After the whole amount, the next clause can start with its own punctuation.
                ('Cdn. $75.50, at', '75 dollars and 50 cents Canadian, at', False),
                ('Cdn. $75.50. At', '75 dollars and 50 cents Canadian. At', False),
                # A comma where the author wrote a break puts the name in the next clause.
                ('Cdn. $75.50 at', '75 dollars and 50 cents, Canadian at', False),
                ('Cdn. $75.50. At', '75 dollars and 50 cents, Canadian at', True),
                ('Cdn. $75.50 [pause]. At', '75 dollars and 50 cents, Canadian [pause] at', True)):
            with self.subTest(source=source, heard=heard):
                self.assertEqual(material, is_material(line.format(source), line.format(heard)))
        for source, heard in (
                ('At the busy market the broker paid Cdn. $75.50.', 'At the busy market the broker paid 75 Canadian'),
                ('At the busy market the broker paid Cdn. $75.50.',
                 'At the busy market the broker paid 75 Canadian (dollars and 50 cents)'),
                ('At the busy market the broker paid Cdn. $75.50.',
                 'At the busy market the broker paid 75 dollars and 50 cents, Canadian.'),
                ('Bring everyone in the market hall $75.50.',
                 'Canadian bring everyone in the market hall 75 dollars and 50 cents.')):
            with self.subTest(source=source, heard=heard):
                self.assertFalse(is_material(source, heard))
        # A code that is only the end of a longer word is no code.
        text = line.format("l'AUD 75 dollars and 50 cents at")
        self.assertEqual([], get_speech_comparison(text, text)['differences'])
        # A recorded break counts between the code and the name, and not after the name.
        text, heard = (line.format(text) for text in ('Cdn. 75 dollars and 50 cents at', '75 dollars and 50 cents{} Canadian at'))
        for comma, positions, material in (('', (5,), True), ('', (9,), False), (',', (9,), True), (',', (10,), False)):
            result = get_speech_comparison(text, heard.format(comma), reading_break_positions=positions)
            self.assertEqual(material, bool(get_material_regions(result)), (comma, positions))

    def test_4367_4393_4377_score2_regressions(self):
        # Chinese metric kilo-prefix units (千克, 千米, 千瓦) stay consistent across single- and multi-digit values.
        for outcome, pairs in (
                ('clean', (('十五千克', '15千克'), ('十五千克', '15000克'), ('十千克', '10000克'),
                           ('二十千瓦', '20000瓦'), ('一千克', '1千克'), ('一千克', '1000克'),
                           ('三千米', '3千米'), ('三千米', '3000米'), ('一百千克', '100000克'),
                           ('一千千克', '1000000克'), ('1.5千克', '1.50千克'), ('1.5千克', '1500克'),
                           ('三千五百米', '3.5千米'), ('一万千克', '10000千克'), ('0千克', '零千克'))),
                ('material', (('十千克', '一千克'), ('二十千克', '2千克'), ('十五千克', '15克'),
                              ('三千米', '3000千米'), ('二十千瓦', '2千瓦'), ('二千克', '20千克'),
                              ('10千克', '1千克'), ('20千克', '2千克'), ('30千米', '3千米'),
                              ('1.5千克', '1.6千克'))),
                ('review', (('一亿0万人', '100010000人'), ('一亿0万人', '100000000人'),
                            ('1亿0000万人', '100010000人'), ('一亿零0万人', '100010000人'),
                            ('一两千克', '12千克'), ('十五千人', '15千人')))):
            self._assert_outcomes(pairs, outcome, (self.CHINESE_LINE,))

        # Chinese decimals preceded by CJK text normalize trailing zeros before punctuation and spaces.
        for authored, heard in (
                ('他们说3.50，今天，明天，后天，这里，大家都会记得。', '他们说3.5，今天，明天，后天，这里，大家都会记得。'),
                ('今天花了3.50，明天，后天，这里，大家都会记得。', '今天花了3.5，明天，后天，这里，大家都会记得。'),
                ('他说3.50。', '他说3.5。'),
                ('他说3.50.', '他说3.5.'),
                ('他们说3.50 万，今天，明天，后天，这里，大家都会记得。', '他们说3.5 万，今天，明天，后天，这里，大家都会记得。'),
                ('他们说3.50 小时，今天，明天，后天，这里，大家都会记得。', '他们说3.5 小时，今天，明天，后天，这里，大家都会记得。'),
                ('他们说3.0，今天，明天，后天，这里，大家都会记得。', '他们说3.00，今天，明天，后天，这里，大家都会记得。')):
            with self.subTest(authored=authored):
                self.assertEqual([], get_speech_comparison(authored, heard)['differences'])
        for authored, heard in (
                ('他们说3.05，今天，明天，后天，这里，大家都会记得。', '他们说3.5，今天，明天，后天，这里，大家都会记得。'),
                ('他们说3.50，今天，明天，后天，这里，大家都会记得。', '他们说3，今天，明天，后天，这里，大家都会记得。')):
            with self.subTest(authored=authored):
                self.assertEqual(1, len(get_material_regions(get_speech_comparison(authored, heard))))

        # Prepared-money prefix masking never hides repeated phrases ending in cop/cup/cad/MXN on transcripts.
        for authored, heard in (
                ('The tall cop handed him 75 dollars and 50 cents yesterday.',
                 'The tall cop handed him the tall cop 75 dollars and 50 cents yesterday.'),
                ('The old cup cost him 75 dollars and 50 cents yesterday.',
                 'The old cup cost him the old cup 75 dollars and 50 cents yesterday.'),
                ('The new cad paid him 75 dollars and 50 cents yesterday.',
                 'The new cad paid him the new cad 75 dollars and 50 cents yesterday.'),
                ('The clerk wrote CAD before 75 dollars and 50 cents yesterday.',
                 'The clerk wrote CAD before the clerk CAD 75 dollars and 50 cents yesterday.'),
                ('The clerk wrote MXN before 75 dollars and 50 cents yesterday.',
                 'The clerk wrote MXN before the clerk MXN 75 dollars and 50 cents yesterday.')):
            with self.subTest(authored=authored):
                res = get_speech_comparison(authored, heard)
                self.assertEqual(['repeated_phrase'], [b.get('internal_defect') for b in res['differences']])
                self.assertEqual(1, len(get_corroborated_regions(res, res)))

        # Distinct multi-time range mismatches must not corroborate across stripped colons,
        # and extra leading zeros in spoken clock pairs stay at review like "05:30" vs "5:30".
        r1 = get_speech_comparison(
            'The train runs 11:20-5:30 beside the old wall yesterday.',
            'The train runs 11:20-5:31 beside the old wall yesterday.')
        r2 = get_speech_comparison(
            'The train runs 11:20-5:30 beside the old wall yesterday.',
            'The train runs 1:12-05:31 beside the old wall yesterday.')
        self.assertEqual(0, len(get_corroborated_regions(r1, r2)))
        self._assert_outcomes((('5:30', '005 30'),), 'review')

    def test_4393_chinese_decimals_are_whole_numbers_beside_any_text(self):
        for before in ('价格 ', '他说，', '', '他给了$', '有-', '有1,'):
            lines = (before + '{}，今天，明天，后天，这里，大家都会记得。',)
            self._assert_outcomes((('300.50元', '300.5元'), ('300.50万元', '300.5万元'), ('100.50千克', '100.5千克')),
                                  'clean', lines)
            self._assert_outcomes((('300.50元', '300.6元'), ('300.05元', '300.5元')), 'material', lines)
        self._assert_outcomes((('3.50和4.50米', '3.5和4.5米'), ('3.50-4.50米', '3.5-4.5米')),
                              'clean', (self.CHINESE_LINE,))

    def test_4393_chinese_decimals_take_every_large_unit(self):
        self._assert_outcomes((
            ('3.5百万人', '3500000人'), ('3.50百人', '350人'), ('3.5千人', '3500人'), ('2.5千万人', '25000000人'),
            ('3.5万亿元', '3500000000000元'), ('3.5萬億元', '3.50萬億元'), ('3.5億元', '350000000元'),
            ('1.5万千瓦', '15000千瓦'), ('1.5亿千米', '150000000千米'),
            ('150千字', '一百五十千字'), ('十五千字节', '15千字节'), ('十千牛', '10千牛'), ('38千元', '38000元'),
            ('03.5万人', '03.50万人'), ('007千克', '〇〇七千克'), ('0千克', '0克'),
        ), 'clean', (self.CHINESE_LINE,))
        self._assert_outcomes((
            ('3.5百万人', '3.6百万人'), ('3.5万亿元', '3.6万亿元'), ('3.5万亿元', '3.5亿元'), ('1.5万千瓦', '1.6万千瓦'),
            ('3.5千人', '3.6千人'), ('3.5百人', '3.5千人'), ('38千元', '380千元'),
        ), 'material', (self.CHINESE_LINE,))
        self._assert_outcomes((
            ('03.5万人', '3.5万人'), ('007千克', '7千克'), ('00千克', '0千克'), ('3.5万五人', '3.50005人'), ('3.5亿万人', '3.5万亿人'),
            ('3.5千零一人', '4.5千零一人'), ('3.5千零一人', '3.6千零一人'),
        ), 'review', (self.CHINESE_LINE,))
        for unit in '克米瓦伏安赫焦卡升帕欧吨牛字元':
            self._assert_outcomes(((f'十五千{unit}', f'15000{unit}'),), 'clean', (self.CHINESE_LINE,))
            self._assert_outcomes(((f'十五千{unit}', f'15{unit}'),), 'material', (self.CHINESE_LINE,))

    def test_4393_dotted_dates_and_versions_are_not_decimals(self):
        self._assert_outcomes((
            ('12.10.1999', '12.1.1999'), ('3.10.2', '3.1.2'), ('192.168.10.7', '192.168.1.7'), ('3.1.10', '3.1.1'),
            ('12.10.1999', '13.11.1998'), ('2.10.5 million', '2.1.5 million'), ('3.10.2nd', '3.1.2nd'),
        ), 'material')
        self._assert_outcomes((('3.50', '3.5'), ('3.5.', '3.50.')), 'clean')
        for authored, heard in (('第3天是2025.10.12', '第三天是2025.1.12'), ('在2025.1.10号', '在2025.1.1号'),
                                ('是2025.1.10', '是2025.1.1')):
            self._assert_outcomes(((authored, heard),), 'material', (self.CHINESE_LINE,))
        self._assert_outcomes((('第3天是2025.10.12', '第三天是2025.10.12'),), 'clean', (self.CHINESE_LINE,))

    def test_4393_very_long_figures_never_stop_the_comparison(self):
        # Python refuses to turn more than 4,300 digits into an integer.
        for authored, heard, outcome in (
                ('5:30', '1' * 5000 + ' 30', 'material'), ('5:30', '0' * 5000 + '5 30', 'review')):
            self._assert_outcomes(((authored, heard),), outcome, self.LINES[:1])
        self._assert_outcomes((
            ('九' * 5000 + '千克', '8千克'), ('1' * 25 + '人', '1' * 24 + '2人'),
            ('0' + '1' * 23 + '千克', '0' + '1' * 22 + '2千克'),
        ), 'material', (self.CHINESE_LINE,))
        # A decimal has at most 24 figures, and so has a number before 千克.
        self._assert_outcomes((
            ('1' * 22 + '.50人', '1' * 22 + '.5人'), ('1' * 23 + '.5万人', '1' * 23 + '5000人'),
            ('1.' + '1' * 22 + '0人', '1.' + '1' * 22 + '人'),
        ), 'clean', (self.CHINESE_LINE,))
        self._assert_outcomes((
            ('1' * 23 + '.50人', '1' * 23 + '.5人'), ('1' * 25 + '千克', '1' * 24 + '2千克'),
        ), 'review', (self.CHINESE_LINE,))

    def test_4393_a_tilde_between_figures_is_a_range(self):
        self._assert_outcomes((
            ('3.50～4.50', '3.5～4.5'), ('3.50~4.50', '3.5~4.5'), ('3.50～4.50元', '3.5～4.5元'), ('3.5～4', '3.50～4'),
            ('3.50～4.50', '3.500～4.500'), ('3.50～4.50', '3.5~4.5'), ('3.50～4.50', '3.5-4.5'),
            ('10～20人', '10-20人'), ('10～～20人', '10~20人'), ('３～５天', '３-５天'),
        ), 'clean', (self.CHINESE_LINE,))
        self._assert_outcomes((('3.50～4.50', '3.50～5.50'), ('10～20人', '10～30人')), 'material', (self.CHINESE_LINE,))
        self._assert_outcomes((('10～20', '1020'), ('3～5天', '35天')), 'review', (self.CHINESE_LINE,))
        self._assert_outcomes((('10~20', '10-20'), ('$10~20', '$10-20'), ('5:30~6:30', '5:30-6:30')), 'clean')
        self._assert_outcomes((('10~20', '10~30'), ('5:30~6:30', '5:30~7:30')), 'material')
        self._assert_outcomes((('10~20', '1020'), ('$10~20', '$1020')), 'review')

    def test_4393_a_tilde_beside_a_word_still_draws_it_out(self):
        for drawn, plain in (('Oh~', 'Oh'), ('No～～ wait~', 'No wait'), ('嗯～好', '嗯好'), ('嗯～', '嗯'), ('さあ～～行こう', 'さあ行こう'),
                             ('room 5~', 'room 5'), ('5～ men', '5 men'), ('3～个', '3个'), ('a~5', 'a5'), ('~5', '5')):
            self.assertEqual(comparison_module.get_comparison_tokens(plain), comparison_module.get_comparison_tokens(drawn))
        self._assert_outcomes((('oh~ five', 'oh five'), ('five~', 'five')), 'clean')

    def test_4393_two_changed_times_keep_their_colons(self):
        for heard in ('11:20 5:31', '10:20 6:31'):
            regions = get_material_regions(get_speech_comparison(
                self.LINES[0].format('11:20 5:30'), self.LINES[0].format(heard)))
            self.assertEqual([[heard]], [region['observed_tokens'] for region in regions])

    def test_4393_number_helpers_refuse_what_the_caller_never_sends(self):
        number = comparison_module._Number
        self.assertEqual(['5:30'], comparison_module._get_clock_times(
            [number(0, 1, '5', False, True), number(1, 2, '30', False, True)]))
        for hour, minute in (('5', '.5'), ('.5', '30')):
            self.assertEqual([], comparison_module._get_clock_times(
                [number(0, 1, hour, False, True), number(1, 2, minute, False, True)]))
        for text, value in (('1亿0万', 10**8), ('0万', 0), ('0十5', 15), ('十', 10), ('百', 100), ('1千0十', 1010)):
            self.assertEqual(value, comparison_module._get_chinese_value(text), text)
        side = self._get_side('他们说3.50，今天')
        with patch.object(comparison_module, '_get_chinese_text', side_effect=AssertionError):
            for bounds in ((1, 1, 0, 1), (0, 1, 1, 1), (3, 3, 3, 3)):
                self.assertIsNone(comparison_module._get_chinese_mismatches(side, side, *bounds), bounds)

    def _get_side(self, text, **options):
        return comparison_module._get_reading_side(
            *comparison_module._get_validated_tokens_with_offsets(text), comparison_module._SOUND_NOTE, **options)

    def test_4377_only_a_written_dollar_code_belongs_to_prepared_money(self):
        for text, found in (
                ('CAD 75 dollars', {1: 0}), ('CAD 75 cents', {1: 0}), ('c.a.d. 75 dollars', {3: 0}),
                ('C.A.D. 75 dollars and 50 cents', {3: 0}), ('cad 75 dollars', {}), ('MXN 75 dollars', {}),
                ('NET 75 dollars', {}), ('A 75 dollars', {}), ('75 dollars', {}), ('CAD 75', {})):
            with self.subTest(text=text):
                side = self._get_side(text, prepared=True)
                self.assertEqual(found, side.prepared_prefixes)
                self.assertEqual({}, self._get_side(text).prepared_prefixes)
        # Rows that miss the amount or the code, or that are out of order, prove nothing.
        code, amount = ('cad', 0, 3), ('75', 4, 6)
        for rows in ([code], [amount], [amount, code]):
            self.assertEqual({}, comparison_module._get_prepared_money_prefixes('CAD 75 dollars', rows), rows)
        with patch.object(comparison_module, '_PREPARED_MONEY', None):
            self.assertEqual({}, comparison_module._get_prepared_money_prefixes('CAD 75', [code, amount]))

    def test_4377_a_dollar_name_needs_the_same_amount_before_it(self):
        authored = self._get_side('He paid Cdn. 75 dollars and 50 cents for 75', prepared=True)
        for heard, outcome in (
                ('He paid 75 Canadian dollars and 50 cents for 75', 'numeric_normalization'),
                ('He paid 75. Canadian dollars and 50 cents for 75', 'reading_break'),
                ('He paid 76 Canadian dollars and 50 cents for 75', None),
                ('He paid 76. Canadian dollars and 50 cents for 75', None),
                ('Canadian dollars and 50 cents for 75', None)):
            with self.subTest(heard=heard):
                side = self._get_side(heard)
                name = [row[0] for row in side.rows].index('canadian')
                self.assertEqual(outcome, comparison_module._get_prepared_money_reading(
                    authored, 4, side, [name], unmatched={2}, reading_break_positions=()))


def _get_spelled_number(value):
    """Spell a number independently of the reader under test."""
    ones = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen '
            'fifteen sixteen seventeen eighteen nineteen').split()
    tens = '- - twenty thirty forty fifty sixty seventy eighty ninety'.split()
    if value < 20:
        return ones[value]
    if value < 100:
        return tens[value // 10] + ('-' + ones[value % 10] if value % 10 else '')
    for size, word in ((10**9, 'billion'), (10**6, 'million'), (1000, 'thousand'), (100, 'hundred')):
        if value >= size:
            rest = value % size
            return (f'{_get_spelled_number(value // size)} {word}'
                    + (('' if rest >= 100 else ' and') + ' ' + _get_spelled_number(rest) if rest else ''))
    raise AssertionError(value)


def _get_chinese_spelling(value):
    """Spell a number in Chinese independently of the reader under test."""
    if value < 10:
        return '零一二三四五六七八九'[value]
    for size, unit in ((10**8, '亿'), (10**4, '万'), (1000, '千'), (100, '百'), (10, '十')):
        if value >= size:
            rest = value % size
            gap = '零' if rest and rest * 10 < size else ''
            return _get_chinese_spelling(value // size) + unit + gap + (_get_chinese_spelling(rest) if rest else '')
    raise AssertionError(value)


class SpeechVerificationNumberPropertyTests(unittest.TestCase):
    LINE = 'He counted {} of them beside the old wall before leaving.'
    VALUES = st.one_of(st.integers(0, 130), st.integers(0, 10**4), st.integers(0, 10**12 - 1))

    @given(value=st.integers(1, 999999), code=st.sampled_from(('USD', 'CAD', 'AUD', 'U.S.', 'C.A.D.')),
           sign=st.sampled_from('+-'))
    @example(value=50, code='USD', sign='-')
    def test_4433_retained_codes_cover_the_dollar_sign_only(self, value, code, sign):
        for written, heard in ((f'{code}${value:,}', f'{code} {value:,}'),
                               (f'${value:,} {code}', f'{value:,} {code}')):
            source = self.LINE.format(sign + written)
            faithful = get_speech_comparison(source, self.LINE.format(sign + heard), language='en')
            dropped = get_speech_comparison(source, self.LINE.format(heard), language='en')
            self.assertEqual([], faithful['differences'])
            self.assertEqual([], get_corroborated_regions(dropped, faithful))
            regions = get_corroborated_regions(dropped, dropped)
            self.assertEqual(1, len(regions))
            region, = regions
            self.assertEqual([f'{sign}{value:,}'], region['expected_tokens'])
            self.assertEqual([f'{value:,}'], region['observed_tokens'])

    @given(value=st.integers(1, 999999), heard=st.integers(1, 999999),
           code=st.sampled_from(('U.S.', 'U. S.', 'H.K.', 'C.A.D.')), suffix=st.booleans(), dots=st.booleans())
    @example(value=50, heard=51, code='U.S.', suffix=False, dots=False)
    @example(value=50, heard=51, code='U.S.', suffix=True, dots=True)
    @example(value=50, heard=50, code='U.S.', suffix=False, dots=False)
    def test_4578_a_dotted_code_never_hides_a_changed_amount(self, value, heard, code, suffix, dots):
        spoken_code = code if dots else ' '.join(code.replace('.', ' ').split())
        source = f'${value} {code}' if suffix else f'{code}${value}'
        spoken = f'{heard} {spoken_code}' if suffix else f'{spoken_code} {heard}'
        result = get_speech_comparison(self.LINE.format(source), self.LINE.format(spoken), language='en')
        self.assertEqual([([str(value)], [str(heard)])] if value != heard else [],
                         [(region['expected_tokens'], region['observed_tokens'])
                          for region in get_corroborated_regions(result, result)])

    @given(thousands=st.integers(1, 999), code=st.sampled_from(('U.S.', 'US', 'H.K.', 'C.A.D.', 'CAD')),
           suffix=st.booleans(), dots=st.booleans(), sign=st.sampled_from(('', '$')), figures=st.booleans())
    @example(thousands=50, code='US', suffix=False, dots=True, sign='$', figures=False)
    @example(thousands=50, code='U.S.', suffix=True, dots=False, sign='', figures=False)
    def test_4578_a_repeated_code_beside_the_same_amount_is_reported(
            self, thousands, code, suffix, dots, sign, figures):
        spoken_code = code if dots else ' '.join(code.replace('.', ' ').split())
        source = f'${thousands},000 {code}' if suffix else f'{code}${thousands},000'
        amount = f'{sign}{thousands},000' if figures else f'{sign}{thousands} thousand'
        result = get_speech_comparison(self.LINE.format(source),
                                       self.LINE.format(f'{spoken_code} {amount} {spoken_code}'), language='en')
        self.assertEqual('review', result['status'])
        self.assertTrue(result['differences'])

    @given(values=st.lists(st.tuples(st.sampled_from('+-−'), st.integers(1, 9999)), min_size=2, max_size=4),
           kept=st.lists(st.booleans(), min_size=4, max_size=4), unit=st.sampled_from(('', ' dollars', '%', '€')),
           spoken=st.booleans())
    @example(values=[('-', 50), ('-', 20)], kept=[True, False, True, True], unit=' dollars', spoken=True)
    @example(values=[('-', 50), ('-', 20)], kept=[True] * 4, unit=' dollars', spoken=True)
    def test_4578_the_space_in_a_signed_list_changes_no_verdict(self, values, kept, unit, spoken):
        words = {'+': 'plus ', '-': 'minus ', '−': 'minus '}
        item = '' if unit == ' dollars' else unit
        heard = ', '.join((words[sign] if spoken else sign) * keep + str(value) + item
                          for (sign, value), keep in zip(values, kept, strict=False)) + unit * (not item)
        verdicts = []
        for separator in (',', ', '):
            source = separator.join(sign + str(value) + item for sign, value in values) + unit * (not item)
            result = get_speech_comparison(self.LINE.format(source), self.LINE.format(heard), language='en')
            verdicts.append((result['differences'], get_material_regions(result)))
        self.assertEqual(verdicts[1], verdicts[0])
        self.assertEqual(not all(kept[:len(values)]), bool(verdicts[0][1]))

    @given(value=st.integers(2, 999999), symbol=st.sampled_from('$£€¥'), sign=st.sampled_from('+-'))
    @example(value=50, symbol='$', sign='-')
    def test_4433_a_spoken_unit_does_not_replace_the_sign(self, value, symbol, sign):
        unit = {'$': 'dollars', '£': 'pounds', '€': 'euros', '¥': 'yen'}[symbol]
        word = 'minus' if sign == '-' else 'plus'
        written = self.LINE.format(f'{sign}{symbol}{value:,}')
        spoken = f'{value:,} {unit}'
        faithful = get_speech_comparison(written, self.LINE.format(f'{word} {spoken}'), language='en')
        dropped = get_speech_comparison(written, self.LINE.format(spoken), language='en')
        self.assertEqual([], get_material_regions(faithful))
        self.assertEqual([], get_corroborated_regions(dropped, faithful))
        regions = get_corroborated_regions(dropped, dropped)
        self.assertEqual(1, len(regions))
        region, = regions
        self.assertEqual([f'{sign}{value:,}'], region['expected_tokens'])
        self.assertEqual([f'{value:,}'], region['observed_tokens'])

    @given(value=st.integers(1, 999999), tail=st.integers(1, 99), symbol=st.sampled_from('$£€¥'))
    @example(value=50, tail=5, symbol='$')
    @example(value=1, tail=2, symbol='£')
    @example(value=3, tail=5, symbol='€')
    def test_4433_matching_digits_do_not_hide_changed_notation(self, value, tail, symbol):
        amount = f'{value:,}'
        for source, heard in ((symbol + amount, amount), ('-' + symbol + amount, symbol + amount),
                              (f'{value}/{tail}', f'{value}-{tail}'), (f'{value}.{tail}', f'{value},{tail}')):
            expected = self.LINE.format(source)
            faithful = get_speech_comparison(expected, expected)
            self.assertEqual([], faithful['differences'])
            changed = get_speech_comparison(expected, self.LINE.format(heard), language='en')
            self.assertEqual(1, len(get_material_regions(changed)), (source, heard))
            self.assertEqual([], get_corroborated_regions(changed, faithful))

    @given(written=VALUES, spoken=VALUES, grouped=st.booleans(), swap=st.booleans())
    @example(written=1500, spoken=1500, grouped=True, swap=False)
    @example(written=1001, spoken=101, grouped=False, swap=False)
    @example(written=25, spoken=26, grouped=False, swap=True)
    def test_4393_figures_and_words_agree_exactly_when_the_value_does(self, written, spoken, grouped, swap):
        for value in {written, spoken}:
            sides = self.LINE.format(f'{written:,}' if grouped else written), self.LINE.format(_get_spelled_number(value))
            result = get_speech_comparison(*(sides[::-1] if swap else sides))
            self.assertEqual(value != written, bool(result['differences']))
            self.assertEqual(value != written, len(get_material_regions(result)) == 1)

    @given(amount=st.integers(1, 10**7), sign=st.sampled_from('$£€'), other=st.sampled_from('$£€'),
           gap=st.sampled_from(('', ' ', '\u00a0')), grouped=st.booleans())
    @example(amount=500, sign='€', other='£', gap='', grouped=False)
    def test_4367_the_side_of_the_sign_never_changes_the_result(self, amount, sign, other, gap, grouped):
        text = f'{amount:,}' if grouped else str(amount)
        reference = get_speech_comparison(self.LINE.format(sign + text), self.LINE.format(other + text))
        for source in (sign + text, text + gap + sign):
            for heard in (other + text, text + gap + other):
                result = get_speech_comparison(self.LINE.format(source), self.LINE.format(heard))
                self.assertEqual(sign != other, bool(get_material_regions(result)))
                self.assertEqual(reference['differences'], result['differences'])

    @given(written=VALUES, spoken=VALUES, unit=st.sampled_from(('人', '两银子', '千克')), swap=st.booleans())
    @example(written=50, spoken=50, unit='两银子', swap=False)
    @example(written=10, spoken=1, unit='两银子', swap=False)
    @example(written=10010, spoken=10000, unit='人', swap=False)
    def test_4393_chinese_numerals_agree_exactly_when_the_value_does(self, written, spoken, unit, swap):
        line = '现在有{}' + unit + '，他们在这里等你，今天，明天，后天，大家都来。'
        for value in {written, spoken}:
            sides = line.format(written), line.format(_get_chinese_spelling(value))
            result = get_speech_comparison(*(sides[::-1] if swap else sides))
            self.assertEqual(value != written, bool(result['differences']))
            self.assertEqual(value != written, len(get_material_regions(result)) == 1)

    DECIMAL_UNITS = {'': 0, '百': 2, '千': 3, '万': 4, '百万': 6, '千万': 7, '亿': 8, '万亿': 12}

    @given(figures=st.integers(1, 99999), change=st.integers(0, 999), places=st.integers(1, 3), zeros=st.integers(0, 2),
           unit=st.sampled_from(sorted(DECIMAL_UNITS)), before=st.sampled_from(('有', '有 ', '他说，', '')),
           after=st.sampled_from(('人', '千克', '千瓦')), swap=st.booleans())
    @example(figures=35, change=0, places=1, zeros=1, unit='', before='他说，', after='人', swap=False)
    @example(figures=35, change=1, places=1, zeros=0, unit='百万', before='有', after='人', swap=False)
    @example(figures=15, change=0, places=1, zeros=1, unit='万', before='有', after='千瓦', swap=False)
    def test_4393_chinese_decimals_agree_exactly_when_the_value_does(
            self, figures, change, places, zeros, unit, before, after, swap):
        line = before + '{}' + after + '，他们在这里等你，今天，明天，后天，大家都来。'
        written = Decimal(figures).scaleb(-places)
        spoken = Decimal(figures + change).scaleb(-places)
        for heard in (f'{spoken:f}' + '0' * zeros + unit, f'{spoken.scaleb(self.DECIMAL_UNITS[unit]):f}'):
            sides = line.format(f'{written:f}{unit}'), line.format(heard)
            result = get_speech_comparison(*(sides[::-1] if swap else sides))
            self.assertEqual(change > 0, bool(result['differences']))
            self.assertEqual(change > 0, len(get_material_regions(result)) == 1)

    @given(low=st.integers(0, 9999), high=st.integers(0, 9999), change=st.integers(0, 99), zeros=st.integers(0, 2),
           tilde=st.sampled_from(('~', '～')), heard_mark=st.sampled_from(('~', '～', '-')), unit=st.sampled_from(('', '元', '千克')))
    @example(low=35, high=45, change=0, zeros=1, tilde='～', heard_mark='～', unit='')
    @example(low=35, high=45, change=10, zeros=0, tilde='~', heard_mark='-', unit='元')
    def test_4393_tilde_ranges_agree_exactly_when_both_values_do(self, low, high, change, zeros, tilde, heard_mark, unit):
        line = '他们说{}' + unit + '，今天，明天，后天，这里，大家都会记得。'
        written = f'{low / 10:.1f}{tilde}{high / 10:.1f}'
        heard = f'{low / 10:.1f}{"0" * zeros}{heard_mark}{(high + change) / 10:.1f}{"0" * zeros}'
        result = get_speech_comparison(line.format(written), line.format(heard))
        self.assertEqual(change > 0, bool(result['differences']))
        self.assertEqual(change > 0, len(get_material_regions(result)) == 1)

    @given(parts=st.lists(st.integers(0, 2100), min_size=3, max_size=4), index=st.integers(0, 2), value=st.integers(0, 2100))
    @example(parts=[3, 10, 2], index=1, value=1)
    @example(parts=[12, 10, 1999], index=1, value=1)
    def test_4393_a_changed_part_of_a_dotted_number_is_a_change(self, parts, index, value):
        heard = [*parts[:index], value, *parts[index + 1:]]
        result = get_speech_comparison(*(self.LINE.format('.'.join(map(str, side))) for side in (parts, heard)))
        self.assertEqual(heard != parts, len(get_material_regions(result)) == 1)
        self.assertEqual(heard != parts, bool(result['differences']))

    @given(low=st.integers(1, 8), ten=st.booleans(), unit=st.sampled_from(('', '十', '百', '千', '万', '十万', '百万')),
           value=VALUES)
    @example(low=1, ten=False, unit='', value=12)
    @example(low=3, ten=False, unit='十', value=340)
    @example(low=5, ten=True, unit='', value=66)
    def test_4393_a_chinese_estimate_never_matches_a_number(self, low, ten, unit, value):
        estimate = ('十' if ten else '') + '一二三四五六七八九'[low - 1:low + 1] + unit
        line = '现在有{}个人，他们在这里等你，今天，明天，后天，大家都来。'
        for heard in (str(value), _get_chinese_spelling(value)):
            result = get_speech_comparison(line.format(estimate), line.format(heard))
            self.assertEqual(('review', []), (result['status'], get_material_regions(result)))
