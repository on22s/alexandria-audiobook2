"""Finished-byte binding, distinct confirmation and explicit unavailable/cancel paths."""
from contextlib import ExitStack
import errno
from itertools import chain, repeat
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np
from hypothesis import example, given, strategies as st

from cpu_asr_scratch import CPUASRScratch, is_close_owned_cpu_asr_supported
from file_access import FILE_MESSAGES
from speech_verification import verify_finished_speech, SpeechVerificationCancelled
from tests import hypothesis_profile  # noqa: F401
from tests.test_support import get_isolated_git_environment
from windows_subprocess_owner import WindowsOwnerCleanupError

TEXT = 'The calm guide closed the quiet garden gate before leaving.'


class SpeechVerificationFixtureTests(unittest.TestCase):
    def test_mutation_copy_keeps_only_the_required_benchmark_results(self):
        root = Path(__file__).resolve().parents[2]
        fixture = Path('docs/benchmarks/raw/speech-verification-1434-20261024/results.jsonl')
        data = (root / fixture).read_bytes()
        self.assertEqual(334, len(data.splitlines()))
        if os.name == 'nt':
            return  # The mutation wrappers run on POSIX.
        with tempfile.TemporaryDirectory() as tmp:
            source, copy = Path(tmp, 'source'), Path(tmp, 'copy')
            (source / fixture).parent.mkdir(parents=True)
            (source / fixture).write_bytes(data)
            (source / fixture).with_name('other.jsonl').write_bytes(b'other')
            other_run = fixture.parents[1] / 'other' / fixture.name
            (source / other_run).parent.mkdir()
            (source / other_run).write_bytes(b'other')
            env = get_isolated_git_environment()
            subprocess.run(['git', 'init', '-q'], cwd=source, env=env, check=True)
            subprocess.run(['git', 'add', '-f', 'docs'], cwd=source, env=env, check=True)
            subprocess.run(['bash', '-euc', """
                source "$1"
                fail_copy() { echo "$*" >&2; exit 1; }
                copy_tracked_repo_files "$PWD" "$2" tracked "$3" fail_copy
            """, 'copy', root / 'tools/mutation_copy_common.sh', copy, sys.executable],
                cwd=source, env=env, check=True)
            self.assertEqual(data, (copy / fixture).read_bytes())
            self.assertFalse((copy / fixture).with_name('other.jsonl').exists())
            self.assertFalse((copy / other_run).exists())


class FinishedSpeechVerificationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(); self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.audio = self.root / 'finished.wav'
        t = np.arange(32000) / 16000
        self.write_audio(.1 * np.sin(t * 2 * np.pi * 300))
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch('cpu_asr_scratch.get_cpu_asr_scratch_parent', return_value=self.root))
        self.identity = self.stack.enter_context(patch('speech_verification.get_verifier_identity', side_effect=
            lambda runtime, role, cancel: {'role': role, 'model': {'sha256': role},
                'decoder': {'resolved_path': shutil.which('ffmpeg')}}))
        self.transcribe = self.stack.enter_context(patch('speech_verification.transcribe_asr_audio'))

    def write_audio(self, values):
        with wave.open(str(self.audio), 'wb') as stream:
            stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(16000)
            stream.writeframes((values * 32767).astype('<i2').tobytes())

    def run_case(self, primary=TEXT, confirmation=None, text=TEXT):
        self.transcribe.side_effect = [{'transcription': [{'text': value}]} for value in
                                       [primary, confirmation if confirmation is not None else primary]]
        return verify_finished_speech(self.audio, text, 'English', {}, {})

    def _prepare_render_verification(self):
        import hashlib
        from project import ProjectManager
        from tests.test_speech_verification_receipt import get_identity

        def identity(runtime, role, cancel):
            result = get_identity(role)
            result['decoder']['resolved_path'] = shutil.which('ffmpeg')
            return result
        self.identity.side_effect = identity
        self.manager = ProjectManager(self.root)
        data = self.audio.read_bytes()
        self.audio_identity = dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data))

    def _assert_render_verdict(self, source, preparation, transcript, status):
        from speech_verification_receipt import SpeechContentMismatchError
        text = preparation['text']
        chunk = dict(uid='line', text=source, _speech_verification_admission=dict(policy={}, book_token='a'*64),
            _speech_input=dict(version=1,text=text,language='English',provenance='fixture',audio=self.audio_identity))
        self.transcribe.reset_mock()
        self.transcribe.return_value = {'transcription': [{'text': transcript}]}
        if status == 'corroborated_content_difference':
            with self.assertRaises(SpeechContentMismatchError) as rejected:
                self.manager._verify_generated_chunk_speech(chunk, self.audio, self.audio, preparation, 'take')
            receipt = rejected.exception.receipt
            self.assertEqual(1, receipt['corroborated_region_count'])
            self.assertEqual(2, self.transcribe.call_count)
        else:
            receipt, _ = self.manager._verify_generated_chunk_speech(chunk, self.audio, self.audio, preparation, 'take')
            self.assertEqual(1, self.transcribe.call_count)
        self.assertEqual(status, receipt['status'])
        self.assertEqual(text, receipt['expected_text'])
        self.assertEqual(self.audio_identity, receipt['audio'])

    def test_render_currency_qualifier_and_comma_readings(self):
        if not is_close_owned_cpu_asr_supported(): return
        from speech_text import get_speech_normalization

        self._prepare_render_verification()
        amount = 'The broker earned {} at the market that afternoon.'
        comma = 'The auction ended at five, British pounds were all she carried home.'
        stopped = 'The auction ended at £five. Were all she carried home.'
        mismatch = 'corroborated_content_difference'
        for source, heard, status in (
                (amount.format('US$5 million'), amount.format('5 million U.S. dollars'), 'review'),
                (amount.format('US$5 million'), amount.format('5 million u.s. dollars'), 'review'),
                (amount.format('5 million U.S. dollars'), amount.format('US$5 million'), 'review'),
                (amount.format('CAD$5 million'), amount.format('5 million U.S. dollars'), mismatch),
                (amount.format('£5 million'), amount.format('5 million U.S. dollars'), mismatch),
                (amount.format('5 million U.S. dollars'), amount.format('CAD$5 million'), mismatch),
                (amount.format('US$5 million'), amount.format('5 million. U.S. dollars'), mismatch),
                (amount.format('US$5 million'), amount.format('5 million U. S. dollars'), 'review'),
                (amount.format('5 million, British pounds'), amount.format('£5 million'), 'review'),
                (amount.format('£5 million'), amount.format('5 million, British pounds'), 'review'),
                (comma, stopped, mismatch), (stopped, comma, mismatch),
                (comma.replace(', British', ', [music.] British'), stopped, mismatch),
                (stopped, comma.replace(', British', ', [music.] British'), mismatch)):
            for prepared in (False, True):
                with self.subTest(source=source, heard=heard, prepared=prepared):
                    preparation = (get_speech_normalization(source) if prepared else
                                   {'text': source, 'transformations': []})
                    self._assert_render_verdict(source, preparation, heard, status)

    def test_currency_confirmation_compares_spoken_words_across_sound_notes(self):
        if not is_close_owned_cpu_asr_supported():
            return
        from speech_text import get_speech_normalization

        expected = 'The auction ended at £five. Were all she carried home.'
        first = 'The auction ended at five, [music.] British pounds were all she carried home.'
        second = 'The auction ended at five, British pounds [pause] were all she carried home.'
        wrapped = 'The auction ended at five, (British pounds) were all she carried home.'
        for source in (expected, expected.replace('five.', 'five·')):
            preparation = get_speech_normalization(source)
            for primary, confirmation in ((first, second), (wrapped, first)):
                with self.subTest(source=source, primary=primary, confirmation=confirmation):
                    self.transcribe.side_effect = [{'transcription': [{'text': line}]}
                                                   for line in (primary, confirmation)]
                    report = verify_finished_speech(self.audio, preparation['text'], 'English', {}, {},
                        source_text=source, transformations=preparation['transformations'])
                    self.assertEqual('corroborated_content_difference', report['status'])
                    self.assertEqual(['british', 'pounds'], report['corroborated_regions'][0]['observed_tokens'])

    def test_render_handles_partial_initialism_and_distinct_currency_symbols(self):
        if not is_close_owned_cpu_asr_supported():
            return
        self._prepare_render_verification()
        line = 'The broker earned {} at the market that afternoon.'
        for source, heard, status in (
                ('US$5 million', '5 million U.S dollars', 'review'),
                ('5 million U.S dollars', 'US$5 million', 'review'),
                ('US$5 million', '5 million. U.S dollars', 'corroborated_content_difference'),
                ('£5 million', '$5 million', 'corroborated_content_difference'),
                ('€5 million', '£5 million', 'corroborated_content_difference'),
                ('CAD$5', 'US$5', 'corroborated_content_difference'),
                ('US$5', '£5', 'corroborated_content_difference'),
                ('-$5', '-£5', 'corroborated_content_difference'),
                ('£5 million', '£5 million', 'no_content_candidate')):
            with self.subTest(source=source, heard=heard):
                text = line.format(source)
                self._assert_render_verdict(text, {'text': text, 'transformations': []}, line.format(heard), status)

    def test_confirmation_must_agree_on_the_new_currency(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The broker earned {} at the market that afternoon.'
        for first, second, agreed in (('$5', '€5', False), ('$5', '$5', True),
                                      ('US$5', 'CAD$5', False), ('CAD$5', 'CA$5', True)):
            with self.subTest(first=first, second=second):
                self.transcribe.reset_mock()
                self.transcribe.side_effect = [{'transcription': [{'text': line.format(value)}]}
                                               for value in (first, second)]
                report = verify_finished_speech(self.audio, line.format('£5'), 'English', {}, {})
                self.assertEqual(2, self.transcribe.call_count)
                self.assertEqual('corroborated_content_difference' if agreed else 'review', report['status'])
                self.assertEqual(int(agreed), len(report['corroborated_regions']))

    def test_sound_notes_are_diagnostic_only_when_judging_inserted_speech(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The auction ended after lunch {} and the guests left the hall.'
        text = line.format('')
        for first, second, note, calls, regions in (
                ('[door creaks and soft footsteps echo]', '(door creaks and soft footsteps echo)', 'door', 1, 0),
                ('[music. 5] broken window', 'broken window [pause. 7]', 'music', 2, 1),
                ('[music. 5] broken window', 'shattered vase [pause. 7]', 'music', 2, 0)):
            with self.subTest(first=first, second=second):
                self.transcribe.reset_mock()
                report = self.run_case(line.format(first), line.format(second), text=text)
                self.assertEqual(calls, self.transcribe.call_count)
                self.assertEqual(regions, len(report.get('corroborated_regions', [])))
                self.assertEqual('corroborated_content_difference' if regions else 'review', report['status'])
                self.assertIn(note,
                              report['primary']['comparison']['differences'][0]['observed_tokens'])

    def test_mixed_currency_formats_stay_at_review_in_both_orders(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The broker earned {} at the market that afternoon.'
        for symbol, unit in (
            ('€5', '5 euros'), ('€5', '5 (euros)'), ('CAD$5', '5 C.A dollars'), ('$5', '5 [dollars]'),
            ('CLP $5', '5 dollars'), ('CAD +$5', '5 dollars'), ('€5 and 50 cents', '5 euros'),
            ('€5·8', '5 euros'), ('approximately €5', '5 euros'), ('±€5', '5 euros'),
            ('€5/8', '5 euros'), ('€5 [music] million', '5 euros'), ('€5 [music]/8', '5 euros'),
            ('€5 ½', '5 euros'), ('€5٫8', '5 euros'), ('€5\u200800\u2008000', '5 euros'),
            ('€5 through 6', '5 euros'), ('€5 to €6', '5 euros'), ('CÁD $5', '5 dollars'),
        ):
            for first, second in ((symbol, unit), (unit, symbol)):
                with self.subTest(first=first, second=second):
                    report = self.run_case(line.format(first), line.format(second), text=line.format('£5'))
                    self.assertEqual('review', report['status'])
                    self.assertFalse(report.get('corroborated_regions'))

    def test_confirmation_uses_currency_and_position_independently_of_amount_bounds(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The broker earned {} at the market that afternoon.'
        for amount, first, second, count in (
            ('£5', 'CAD +$5', 'AUD +$5', 0),
            ('£5', 'CLP $5', 'ARS $5', 0),
            ('£5', '$5 CAD', '$5 USD', 0),
            ('£5', '€5 and 25 cents', '€5 and 50 cents', 1),
            ('£5', '±€5', '€5', 1),
            ('£5', 'approximately €5', '€5', 1),
            ('£5', 'not more than €5', 'more than €5', 1),
            ('£5 to £6', '€5 to €-6', '€5 to €+6', 2),
            ('£5 to £6', '€5 to CAD $6', '€5 to AUD $6', 1),
        ):
            for primary, confirmation in ((first, second), (second, first)):
                with self.subTest(amount=amount, primary=primary, confirmation=confirmation):
                    report = self.run_case(line.format(primary), line.format(confirmation), text=line.format(amount))
                    self.assertEqual('corroborated_content_difference' if count else 'review', report['status'])
                    self.assertEqual(count, len(report.get('corroborated_regions', ())))

    def test_confirmation_checks_both_explicit_currency_range_endpoints(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The broker earned {} at the market that afternoon.'
        for first, second, count in (('£5 to €6', '£5 to €6', 1), ('€5 to €6', '€5 to €6', 2),
                                     ('£5 to €6', '£5 to $6', 0), ('£5 to €6', '£5 to 6 euros', 0)):
            with self.subTest(first=first, second=second):
                report = self.run_case(line.format(first), line.format(second), text=line.format('£5 to £6'))
                self.assertEqual('corroborated_content_difference' if count else 'review', report['status'])
                self.assertEqual(count, len(report.get('corroborated_regions', ())))

    def test_symbol_swap_round_trips_through_report_and_receipt(self):
        if not is_close_owned_cpu_asr_supported():
            return
        from editor_poll_snapshot import get_snapshot_digest
        from speech_verification_compare import get_corroborated_regions
        from speech_verification_receipt import (get_current_speech_verification_receipt,
                                                  get_speech_verification_receipt)

        self._prepare_render_verification()
        line = 'The broker earned {} at the market that afternoon.'
        source = line.format('£5')
        report = self.run_case(line.format('€5'), line.format('€5'), text=source)
        self.assertEqual('corroborated_content_difference', report['status'])
        replay = json.loads(json.dumps(report, allow_nan=False))
        regions = get_corroborated_regions(replay['primary']['comparison'], replay['confirmation']['comparison'])
        self.assertEqual([dict(kind='replace', expected_from=3, expected_to=4,
                               expected_tokens=['£5'], observed_tokens=['€5'])], regions)
        self.assertEqual(report['corroborated_regions'], regions)
        chunk = dict(uid='line', text=source, audio_revision='take')
        speech_input = dict(text=source, language='English', provenance='fixture')
        receipt = get_speech_verification_receipt(report, chunk, 'a'*64, 'take', speech_input)
        self.assertEqual(get_snapshot_digest(replay), receipt['report_sha256'])
        self.assertEqual(1, receipt['corroborated_region_count'])
        saved = json.dumps(receipt, allow_nan=False)
        self.assertNotIn('currency_conflict', saved)
        decoded = json.loads(saved)
        self.assertEqual(decoded, get_current_speech_verification_receipt(dict(chunk, speech_verification=decoded)))

    def test_numbers_signs_and_fractional_breaks_reach_the_finished_take_verdict(self):
        if not is_close_owned_cpu_asr_supported():
            return
        from speech_text import get_speech_normalization

        self._prepare_render_verification()
        sign = 'The clerk confirmed {} for the parcel before closing the shop.'
        money = 'The broker paid {} at the market that afternoon.'
        clean, mismatch = 'no_content_candidate', 'corroborated_content_difference'
        for source, heard, status in (
                (sign.format('500€'), sign.format('500£'), mismatch),
                (sign.format('500€'), sign.format('500 dollars'), mismatch),
                (sign.format('500€'), sign.format('500€'), clean),
                (sign.format('500€'), sign.format('500 euros'), 'review'),
                (sign.format('1984'), sign.format('nineteen eighty-four'), clean),
                (sign.format('forty-two'), sign.format('42'), clean),
                (sign.format('1984'), sign.format('nineteen eighty-five'), mismatch),
                (sign.format('forty-two'), sign.format('52'), mismatch),
                (money.format('Cdn.. $75.50'), money.format('75 dollars and 50 cents C.A.D.'), mismatch),
                (money.format('Cdn.. $75.50'), money.format('75 C.A.D. dollars and 50 cents'), mismatch),
                (money.format('Cdn. $75.50'), money.format('75 dollars and 50 cents C.A.D.'), 'review'),
                (money.format('Cdn. $75.50'), money.format('75 C.A.D. dollars and 50 cents'), 'review')):
            with self.subTest(source=source, heard=heard):
                self._assert_render_verdict(source, get_speech_normalization(source), heard, status)

    def test_4433_confirm_only_the_same_missing_sign_or_changed_separator(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The clerk wrote {} in the old ledger before closing the shop.'
        for source, changed, spoken in (('$50', '50', 'fifty dollars'), ('-$50', '$50', 'minus fifty dollars'),
                                        ('-5', '5', 'negative five'), ('1/2', '1-2', 'one half'),
                                        ('3.5', '3,5', 'three point five')):
            with self.subTest(source=source):
                text = line.format(source)
                wrong, right = line.format(changed), line.format(spoken)
                self.assertEqual('corroborated_content_difference', self.run_case(wrong, wrong, text)['status'])
                disagreed = self.run_case(wrong, right, text)
                self.assertEqual('review', disagreed['status'])
                self.assertEqual([], disagreed['confirmation']['comparison']['differences'])
                self.assertEqual('no_content_candidate', self.run_case(right, text=text)['status'])
        # Dropped minus with spoken currency and US/EU decimal swap both corroborate; clause dash stays clean.
        for source, changed, spoken in (('-$50', '50 dollars', 'minus fifty dollars'),
                                        ('1,234.56', '1.234,56', '1,234.56')):
            with self.subTest(extra_source=source):
                text = line.format(source)
                wrong, right = line.format(changed), line.format(spoken)
                self.assertEqual('corroborated_content_difference', self.run_case(wrong, wrong, text)['status'])
                self.assertEqual('review', self.run_case(wrong, right, text)['status'])
        clause = 'He paused - $5 was missing from the old wooden safe.'
        self.assertEqual('no_content_candidate',
                         self.run_case('He paused $5 was missing from the old wooden safe.', text=clause)['status'])
        # Faithful United States dollars and kept ISO currency codes must not corroborate; disagreeing qualifiers stay at review.
        us_spoken = self.run_case(line.format('5 million United States dollars'),
                                  line.format('5 million United States dollars'),
                                  text=line.format('US$5 million'))
        self.assertEqual(('review', None), (us_spoken['status'], us_spoken.get('confirmation')))
        self.assertEqual('no_content_candidate',
                         self.run_case(line.format('50 USD'), line.format('50 USD'),
                                       text=line.format('$50 USD'))['status'])
        self.assertEqual('review',
                         self.run_case(line.format('5 H. K dollars'), line.format('5 N. Z dollars'),
                                       text=line.format('HK$5'))['status'])
        # Periodless ASR initials, shorthand codes, and signed ranges stay clean; longer initialisms and cross-sentence units do not mask drops.
        for source, heard in (('$50 U.S.', '50 U S'), ('U.S.$50', 'U S 50'), ('$5m USD', '5m USD')):
            self.assertEqual('no_content_candidate',
                             self.run_case(line.format(heard), line.format(heard), text=line.format(source))['status'])
        self.assertEqual('corroborated_content_difference',
                         self.run_case('The clerk paid 50. 60 dollars was the fee in the hall.',
                                       'The clerk paid 50. 60 dollars was the fee in the hall.',
                                       text='The clerk paid £50. 60 was the fee in the hall.')['status'])
        self.assertEqual('corroborated_content_difference',
                         self.run_case(line.format('1.234.567,890'), line.format('1.234.567,890'),
                                       text=line.format('1,234,567.890'))['status'])

    def test_a_changed_number_needs_the_same_value_from_both_recognizers(self):
        if not is_close_owned_cpu_asr_supported():
            return
        line = 'The clerk wrote {} in the old ledger before closing the shop.'
        for first, second, status in (('nineteen eighty-five', '1985', 'corroborated_content_difference'),
                                      ('1985', '1986', 'review'), ('1985', '1984', 'review')):
            with self.subTest(first=first, second=second):
                report = self.run_case(line.format(first), line.format(second), text=line.format('1984'))
                self.assertEqual(status, report['status'])
        heading = self.run_case('Chapter 5.', text='Chapter Five')
        self.assertEqual([], heading['primary']['comparison']['differences'])

    def test_render_keeps_dropped_clause_breaks_through_both_verifier_passes(self):
        if not is_close_owned_cpu_asr_supported(): return
        from pronunciation import get_pronunciation_result
        from speech_text import get_speech_normalization

        self._prepare_render_verification()
        transcript = 'The guide collected £five million. Filled the sack.'
        plain = 'The guide collected five million British pounds filled the sack.'
        for source, prepared, missing in (
                (plain, True, False),
                (plain.replace('guide collected','guide|collected'), True, False),
                (plain.replace('guide collected','guide·collected'), True, False),
                (plain.replace('million British','million | British'), False, True),
                (plain.replace('million British','million|British'), False, True),
                (plain.replace('million British','million | British'), True, True),
                (plain.replace('million British','million|British'), True, True),
                (plain.replace('British pounds','British|pounds'), True, True),
                (plain.replace('million British','million·British'), True, True),
                (plain.replace('million British','million•British'), True, True),
                (plain.replace('British pounds','British‣pounds'), True, True),
                (plain.replace('million British','million†British'), True, True),
                (plain.replace('British pounds','British ‡ pounds'), True, True),
                (plain.replace('million British','million⭐️⭐️British'), True, True),
                (plain.replace('British pounds','British *** pounds'), True, True),
                (plain.replace('British pounds','British ___ pounds'), True, True),
                (plain.replace('million British','mil·British'), True, True),
                (plain.replace('million British','mil|British'), True, True),
                (plain.replace('million British','mil British'), True, False),
                (plain.replace('million British','million† British'), True, False),
                (plain.replace('million British','million‡ British'), False, False),
                (plain.replace('five million British','fiveM·British'), True, True),
                (plain.replace('guide collected','guide†collected'), True, False)):
            with self.subTest(source=source, prepared=prepared):
                with patch('pronunciation.apply_pronunciation',
                           side_effect=lambda text: get_pronunciation_result(
                               text, {'mil':'million','fiveM':'five million'})):
                    preparation = get_speech_normalization(source) if prepared else {'text':source}
                if prepared:
                    self.assertEqual(plain, preparation['text'])
                self._assert_render_verdict(source, preparation, transcript,
                                            'corroborated_content_difference' if missing else 'review')

    def test_render_projects_a_divider_next_to_a_respelled_marked_word(self):
        if not is_close_owned_cpu_asr_supported():
            return
        from pronunciation import get_pronunciation_result
        from speech_text import get_speech_normalization

        self._prepare_render_verification()
        source = 'The guide collected five ми́л·British pounds filled the sack.'
        exact = 'The guide collected five million British pounds filled the sack.'
        missing = 'The guide collected £five million. Filled the sack.'
        with patch('pronunciation.apply_pronunciation', side_effect=lambda text:
                   get_pronunciation_result(text, {'ми́л': 'million'})):
            prepared = get_speech_normalization(source)
        self.assertEqual(exact, prepared['text'])
        self._assert_render_verdict(source, prepared, exact, 'no_content_candidate')
        self._assert_render_verdict(source, prepared, missing, 'corroborated_content_difference')

    def test_unavailable_render_keeps_the_break_for_a_later_recheck(self):
        from pronunciation import get_pronunciation_result
        from speech_text import get_speech_normalization
        from speech_verification_receipt import get_current_speech_verification_receipt

        self._prepare_render_verification()
        source = 'The guide collected five mil·British pounds filled the sack.'
        with patch('pronunciation.apply_pronunciation', side_effect=lambda text:
                   get_pronunciation_result(text, {'mil': 'million'})):
            prepared = get_speech_normalization(source)
        chunk = dict(uid='line', text=source, audio_revision='take',
            _speech_verification_admission=dict(policy={}, book_token='a'*64, reason='Settings changed.'),
            _speech_input=dict(version=1,text=prepared['text'],language='English',provenance='fixture',
                               audio=self.audio_identity))
        receipt, _ = self.manager._verify_generated_chunk_speech(chunk, self.audio, self.audio, prepared, 'take')
        self.assertEqual('unavailable', receipt['status'])
        self.assertEqual('Settings changed.', receipt['reason'])
        self.assertNotIn('primary', receipt)
        self.assertEqual([5], receipt.get('reading_break_positions'))
        self.assertEqual(receipt, get_current_speech_verification_receipt(dict(chunk, speech_verification=receipt)))
        self.transcribe.assert_not_called()

    def test_good_long_take_needs_no_confirmation_and_binds_finished_bytes(self):
        if not is_close_owned_cpu_asr_supported(): return
        import hashlib
        original = self.audio.read_bytes()
        result = self.run_case()
        self.assertEqual('no_content_candidate', result['status'])
        self.assertEqual(hashlib.sha256(original).hexdigest(), result['audio']['sha256'])
        self.assertEqual(1, self.transcribe.call_count)
        self.assertEqual(2, self.identity.call_count)
        self.assertEqual(original, self.audio.read_bytes())
        self.assertNotIn('confirmation', result)

    def test_omission_requires_distinct_confirmation_of_the_same_region(self):
        if not is_close_owned_cpu_asr_supported(): return
        result = self.run_case('The calm guide closed.', 'The calm guide closed.')
        self.assertEqual('corroborated_content_difference', result['status'])
        self.assertEqual(2, self.transcribe.call_count)
        self.assertEqual(4, self.identity.call_count)
        self.assertEqual(['the','quiet','garden','gate','before','leaving'],
                         result['corroborated_regions'][0]['expected_tokens'])
        self.assertNotEqual(result['primary']['identity']['model'], result['confirmation']['identity']['model'])

    def test_disagreeing_confirmation_does_not_promote_a_primary_suspicion(self):
        if not is_close_owned_cpu_asr_supported(): return
        result = self.run_case('The calm guide closed.', TEXT)
        self.assertEqual('review', result['status'])
        self.assertEqual([], result['corroborated_regions'])
        # Recorded transcripts from rights-clean native fault controls. A stronger
        # future corroborator may reject them, but disagreement must not clear them.
        cases = [('truncated_half',
          'Before sunrise, Anna packed the map and waited beside the quiet door.',
          ' Before sunrise, Anna packed the map.',
          ' Before sunrise, Anna packed the mat'),
         ('unexpected_repetition',
          'Before sunrise, Anna packed the map and waited beside the quiet door.',
          ' Before sunrise, Anna packed the map and waited beside the quiet door. Before '
          'sunrise, Anna packed the map and waited beside the quiet door.',
          ' Before sunrise, Anna packed the map and waited beside the quiet door.')]
        for name, text, primary, confirmation in cases:
            with self.subTest(recorded_fault=name):
                self.transcribe.reset_mock()
                recorded = self.run_case(primary, confirmation, text=text)
                self.assertIn(recorded['status'], ('review', 'corroborated_content_difference'))
                self.assertTrue(recorded['primary']['comparison']['differences'])
                self.assertIn('confirmation', recorded)

    def test_duplicate_phrase_corroborates_but_authored_repeat_does_not(self):
        if not is_close_owned_cpu_asr_supported(): return
        result = self.run_case(TEXT + ' ' + TEXT)
        self.assertEqual('corroborated_content_difference', result['status'])
        self.transcribe.reset_mock()
        control = self.run_case(TEXT + ' ' + TEXT, text=TEXT + ' ' + TEXT)
        self.assertEqual('no_content_candidate', control['status'])
        self.assertEqual(1, self.transcribe.call_count)

    def test_unavailable_confirmation_retains_primary_evidence_and_never_claims_pass(self):
        if not is_close_owned_cpu_asr_supported(): return
        original = self.identity.side_effect
        def identity(runtime, role, cancel):
            if role == 'confirmation': raise ValueError('confirmation missing')
            return original(runtime, role, cancel)
        self.identity.side_effect = identity
        result = self.run_case('The calm guide closed.')
        self.assertEqual('review_confirmation_unavailable', result['status'])
        self.assertEqual('confirmation missing', result['reason'])
        self.assertIn('primary', result)
        self.assertNotIn('corroborated_regions', result)

    def test_changed_audio_is_unavailable_even_after_both_transcripts_agree(self):
        if not is_close_owned_cpu_asr_supported(): return
        def transcript(*args, **kwargs):
            self.write_audio(np.zeros(32000))
            return {'transcription': [{'text': 'The calm guide closed.'}]}
        self.transcribe.side_effect = transcript
        result = verify_finished_speech(self.audio, TEXT, 'en', {}, {})
        self.assertEqual('unavailable', result['status'])
        self.assertEqual('audio_readmission', result['stage'])
        self.assertIn('audio changed', result['reason'])

    def test_short_acoustic_suspicion_triggers_stronger_check_even_if_asr_collapses_repeat(self):
        if not is_close_owned_cpu_asr_supported(): return
        t = np.arange(16000) / 16000
        frequency = np.repeat([200,600,1500,350,1000],3200)
        clip = np.sin(2 * np.pi * np.cumsum(frequency) / 16000) * (.25 * np.sin(np.pi*t)**2 + .05)
        self.write_audio(np.concatenate([clip, np.zeros(4000), clip]))
        result = self.run_case('Go now.', 'Go now.', text='Go now.')
        self.assertEqual(2, self.transcribe.call_count)
        self.assertEqual('review', result['status'])
        self.assertTrue(result['short_acoustic']['repetition_candidates'])
        self.assertEqual([], result['corroborated_regions'])

    def test_cancel_is_not_downgraded_to_unavailable(self):
        with self.assertRaises(SpeechVerificationCancelled):
            verify_finished_speech(self.audio, TEXT, 'en', {}, {}, lambda: True)
        if not is_close_owned_cpu_asr_supported(): return
        self.transcribe.side_effect = SpeechVerificationCancelled('cancelled during provider')
        with self.assertRaises(SpeechVerificationCancelled):
            verify_finished_speech(self.audio, TEXT, 'en', {}, {})

    def test_4455_a_worker_that_did_not_stop_is_never_an_unavailable_result(self):
        from types import SimpleNamespace
        owner = SimpleNamespace(job=SimpleNamespace(get_process_ids=lambda **_: [7]), process=SimpleNamespace(pid=7))
        failure = WindowsOwnerCleanupError(owner, OSError(5, 'denied'))
        for cancelled in (False, True):
            # The user cancels after the worker starts. That must not replace the error that names the worker.
            cancel_check = Mock(side_effect=chain([False], repeat(cancelled)))
            with self.subTest(cancelled=cancelled), patch('speech_verification.CPUASRScratch', side_effect=failure):
                with self.assertRaises(WindowsOwnerCleanupError) as raised:
                    verify_finished_speech(self.audio, TEXT, 'en', {}, {}, cancel_check)
                self.assertIs(owner, raised.exception.owner)

    def get_failed_receipt(self, error):
        """The receipt that the app saves with the take and returns to the Editor."""
        from speech_verification_receipt import get_speech_verification_receipt
        with patch('speech_verification.CPUASRScratch', side_effect=error):
            report = verify_finished_speech(self.audio, TEXT, 'en', {}, {})
        self.assertEqual(('unavailable', 'provider_admission'), (report['status'], report['stage']))
        speech_input = dict(text=TEXT, language='en', provenance='fixture')
        receipt = get_speech_verification_receipt(report, dict(uid='line', text=TEXT), 'a' * 64, 'take', speech_input)
        self.assertEqual(report['reason'], receipt['reason'])
        self.assertLessEqual(len(receipt['reason']), 240)
        return json.dumps(receipt, ensure_ascii=False)

    def test_saved_reason_masks_before_path_shortening_and_the_240_character_limit(self):
        prefix = "x" * 225 + " "
        for reason, expected in (
                ("Cannot load /srv/models/voice.bin with api_key=DummyFirst/DummyLast",
                 "Cannot load voice.bin with api_key=[REDACTED]"),
                (prefix + "sk-Synthetic0123456789", prefix + "[REDACTED]"),
                ("retry " * 60, "retry " * 40)):
            with self.subTest(reason=reason):
                receipt = json.loads(self.get_failed_receipt(ValueError(reason)))
                self.assertEqual(expected, receipt["reason"])

    def test_4455_a_saved_receipt_names_no_folder(self):
        folder = '/srv/Private Person/audiobooks'
        for error, shown in (
                (FileNotFoundError(2, 'No such file or directory', folder + '/model.bin'), 'No such file or directory'),
                (PermissionError(13, 'Permission denied', folder), 'Permission denied'),
                (OSError(18, 'Invalid cross-device link', folder + '/a', None, folder + '/b'), 'Invalid cross-device link'),
                (ValueError(f"Cannot read '{folder}/model.bin'."), 'model.bin'),
                (KeyError(folder + '/model.bin'), 'model.bin'),
                (ValueError('A very long reason. ' * 40), 'A very long reason.'),
                (FileNotFoundError(2, 'No such file or directory', 'C:\\Users\\Private Person\\model.bin'), 'No such file')):
            with self.subTest(error=repr(error)):
                receipt = self.get_failed_receipt(error)
                self.assertIn(shown, receipt)
                self.assertNotIn('Private', receipt)
                self.assertNotIn('audiobooks', receipt)

    def test_4455_the_fixed_reasons_stay_word_for_word(self):
        for reason in ('CPU ASR is busy; retry after the current check finishes.',
                       'Insufficient available system RAM for the cached word-timing model.',
                       'This speech-verification provider bundle is qualified only for little-endian Linux.',
                       'The word-timing provider failed with exit code 1.'):
            with self.subTest(reason=reason):
                self.assertIn(json.dumps(reason), self.get_failed_receipt(ValueError(reason)))

    @given(folder=st.lists(st.text(st.characters(categories=('L', 'N'), include_characters=" -_.'"), min_size=1, max_size=20)
                           .filter(lambda name: name.strip(" .'")), min_size=1, max_size=5),
           windows=st.booleans(), code=st.sampled_from(sorted({2, 13, 28, 36, errno.ENAMETOOLONG})))
    @example(folder=['Private Person', 'x' * 20], windows=False, code=2)
    @example(folder=['界' * 20] * 4 + ['界' * 3], windows=True, code=errno.ENAMETOOLONG)
    @example(folder=['界' * 20] * 4 + ['界' * 3], windows=True, code=13)
    @example(folder=['界' * 20] * 4 + ['界' * 2 + 'ab'], windows=True, code=errno.ENAMETOOLONG)
    def test_4455_a_file_error_gives_the_same_reason_for_every_folder(self, folder, windows, code):
        path = 'C:\\' + '\\'.join(folder) if windows else '/' + '/'.join(folder)
        reasons = []
        for name in (path, None):
            with patch('speech_verification.CPUASRScratch', side_effect=OSError(code, 'It failed', name)):
                reasons.append(verify_finished_speech(self.audio, TEXT, 'en', {}, {})['reason'])
        # On POSIX a Windows path is a single name. Only its byte count and limit may appear.
        length = len(os.fsencode(os.path.basename(path)))
        if os.name != 'nt' and code == errno.ENAMETOOLONG and length > 255:
            self.assertEqual(FILE_MESSAGES['error.file.path_too_long_unnamed'], reasons[1])
            self.assertEqual(FILE_MESSAGES['error.file.path_too_long'].format(length=length, limit=255), reasons[0])
        else:
            self.assertEqual(reasons[1], reasons[0])

    def test_unavailable_short_acoustic_check_never_becomes_no_candidate(self):
        if not is_close_owned_cpu_asr_supported(): return
        for reason in ['unavailable_island_limit', 'unavailable_duration_limit']:
            with self.subTest(reason=reason):
                self.transcribe.reset_mock()
                with patch('speech_verification.get_short_acoustic_evidence', return_value={'status': reason}):
                    result = self.run_case('Go now.', text='Go now.')
                self.assertEqual('review_short_acoustic_unavailable', result['status'])
                self.assertEqual(reason, result['short_acoustic']['status'])

    def test_long_audio_for_a_short_input_is_explicitly_incomplete_acoustic_evidence(self):
        if not is_close_owned_cpu_asr_supported(): return
        self.write_audio(np.zeros(20 * 16000))
        result = self.run_case('Go now.', text='Go now.')
        self.assertEqual('unavailable_duration_limit', result['short_acoustic']['status'])
        self.assertEqual('review_short_acoustic_unavailable', result['status'])

    def test_busy_and_unsupported_language_are_explicit_without_provider_work(self):
        result = verify_finished_speech(self.audio, TEXT, 'fr', {}, {})
        self.assertEqual('unavailable', result['status'])
        self.transcribe.assert_not_called()
        if not is_close_owned_cpu_asr_supported(): return
        with CPUASRScratch(self.root):
            result = verify_finished_speech(self.audio, TEXT, 'en', {}, {})
        self.assertEqual('unavailable', result['status'])
        self.assertIn('busy', result['reason'])
        self.transcribe.assert_not_called()

    def test_malformed_audio_metadata_is_unavailable_without_asr(self):
        if not is_close_owned_cpu_asr_supported(): return
        self.audio.write_bytes(b'not generated audio')
        result = verify_finished_speech(self.audio, TEXT, 'en', {}, {})
        self.assertEqual('unavailable', result['status'])
        self.assertIn('metadata is unavailable', result['reason'])
        self.transcribe.assert_not_called()

    def test_oversized_diagnostics_are_discarded_with_explicit_unavailable_status(self):
        if not is_close_owned_cpu_asr_supported(): return
        with patch('speech_verification.MAX_RESULT_BYTES',1024):
            result=self.run_case()
        self.assertEqual('unavailable',result['status'])
        self.assertEqual('evidence_limit',result['stage'])
        self.assertNotIn('primary',result)
        self.assertIn('audio',result)
        import json
        self.assertLessEqual(len(json.dumps(result).encode('utf-8')),1024)

    def test_replay_rejects_invalid_breaks_before_asr_and_keeps_them_on_diagnostic_overflow(self):
        if not is_close_owned_cpu_asr_supported(): return
        for positions in ([2, 1], [2, 2], [True], [0], [10]):
            result = verify_finished_speech(self.audio, TEXT, 'en', {}, {}, reading_break_positions=positions)
            self.assertEqual('expectation', result['stage'])
            self.assertEqual('invalid_reading_break_positions', result['reason'])
            self.assertNotIn('reading_break_positions', result)
        self.transcribe.assert_not_called()
        self.transcribe.return_value = {'transcription': [{'text': TEXT}]}
        with patch('speech_verification.MAX_RESULT_BYTES', 1024):
            result = verify_finished_speech(self.audio, TEXT, 'en', {}, {}, reading_break_positions=[2, 4])
        self.assertEqual('evidence_limit', result['stage'])
        self.assertEqual([2, 4], result['reading_break_positions'])
        self.assertNotIn('primary', result)


if __name__ == '__main__':
    unittest.main()
