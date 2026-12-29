"""Review receipts bind the exact bytes of each alias and voice file."""
import hashlib
import json
import os
from contextlib import contextmanager
from unittest.mock import patch

import badigadi_llm
import cliff_review_checkpoint
import cliff_speaker_dedupe
import review_script as review
from tests import hypothesis_profile as _hypothesis_profile
from hypothesis import example, given, strategies as st
from tests.refactor_patch_helpers import patch_family
from tests.test_review_receipt_identity_boundary import Harness


@contextmanager
def native_writes(ending):
    # Changing os.linesep alone does not change the platform default in TextIOWrapper.
    def write(*args, **kwargs):
        if kwargs.get('newline') is None:
            kwargs['newline'] = ending
        return review.atomic_json_write(*args, **kwargs)

    with patch.object(os, 'linesep', ending), patch_family(
            (cliff_speaker_dedupe, cliff_review_checkpoint), 'atomic_json_write', new=write):
        yield


class ReviewSidecarNewlineTests(Harness):
    def test_merged_review_reuses_only_unchanged_companions(self):
        for ending in ('\n', '\r\n'):
            for edited in ('aliases', 'voice'):
                with self.subTest(ending=ending, edited=edited), native_writes(ending):
                    self._check_merge(ending, edited)

    def _check_merge(self, ending, edited):
        book = self.root / f'book-{len(ending)}-{edited}.json'
        rows = [self.rows[0], {**self.rows[1], 'speaker': 'BOB'}]
        book.write_text(json.dumps(rows), encoding='utf-8')
        alias, voice = self.root / 'aliases.json', self.root / 'voice.json'
        alias.write_bytes(b'{}')
        card = {'voice': 'Zoë', 'note': 'one\r\ntwo\nthree'}
        voice.write_bytes(json.dumps({'JANE': card}).encode())
        extra = ('--dedupe-speakers', '--alias-registry', str(alias),
                 '--remap-voice-config', str(voice))
        with (
            patch.object(badigadi_llm, 'get_response_log_path', return_value=str(self.root / 'review.log')),
            patch.object(cliff_speaker_dedupe, 'call_llm_for_object', return_value={'JANE': 'BOB'}) as merge,
        ):
            self.calls.clear()
            self.cli(path=book, extra=extra, use_real_dedupe=True)
            self.assertTrue(self.calls)
            self.assertEqual({'JANE': 'BOB'}, json.loads(alias.read_bytes()))
            self.assertEqual({'BOB': card}, json.loads(voice.read_bytes()))
            companions = self.fact('forward', book)['companions']
            files = {'aliases': alias, 'voice': voice}
            for key, path in files.items():
                raw = path.read_bytes()
                self.assertTrue(raw.startswith(b'{' + ending.encode()))
                with self.subTest(companion=key):
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), companions[key]['sha256'])
            self.calls.clear()
            self.cli(path=book, extra=extra, use_real_dedupe=True)
            self.assertEqual([], self.calls)
            merge.assert_called_once()
            changed = files[edited]
            changed.write_bytes(changed.read_bytes().replace(b'BOB', b'EVE'))
            self.cli(path=book, extra=extra, use_real_dedupe=True)
            self.assertTrue(self.calls)

    @given(ending=st.sampled_from(('\n', '\r\n')), suffix=st.text(alphabet='ABéø', max_size=8))
    @example(ending='\r\n', suffix='')
    def test_direct_alias_save_and_unchanged_foreign_newlines(self, ending, suffix):
        alias = self.root / 'aliases.json'
        alias.write_bytes(b'{}')
        name = 'BOB' + suffix
        rows = [self.rows[0], {**self.rows[1], 'speaker': name}]
        with native_writes(ending), patch.object(cliff_speaker_dedupe, 'call_llm_for_object',
                                                return_value={'JANE': name}):
            result = review.dedupe_speakers(None, 'fixture', rows, str(alias))
            raw = alias.read_bytes()
            self.assertEqual({'JANE': name}, json.loads(raw))
            self.assertEqual(hashlib.sha256(raw).hexdigest(), result.alias_identity['sha256'])
            other = raw.replace(ending.encode(), b'\r\n' if ending == '\n' else b'\n')
            self.assertNotEqual(raw, other)
            alias.write_bytes(other)
            same = review.dedupe_speakers(None, 'fixture', rows, str(alias), stage_aliases=True)
            self.assertIsNone(same.alias_bytes)
            self.assertEqual(hashlib.sha256(other).hexdigest(), same.alias_identity['sha256'])

    def test_unchanged_voice_uses_original_bytes_and_invalid_remap_is_refused(self):
        voice = self.root / 'voice.json'
        raw = b'{\r\n  "JANE": {"voice": "one", "speed": 1.0}\r\n}'
        voice.write_bytes(raw)
        moved, identity, staged = review._remap_voice_config(
            str(voice), {'ANN': 'BOB'}, strict=True, stage_only=True)
        self.assertEqual(0, moved)
        self.assertIsNone(staged)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), identity['sha256'])
        invalid = raw.replace(b'1.0', b'NaN')
        voice.write_bytes(invalid)
        with self.assertRaises(ValueError):
            review._remap_voice_config(str(voice), {'JANE': 'BOB'}, strict=True, stage_only=True)
        self.assertEqual(invalid, voice.read_bytes())
