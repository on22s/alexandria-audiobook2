"""External clone delivery (#3029): what the real engine sends to the server.

A fake Gradio SDK runs inside the engine's owned worker process and records
every prediction. A server that declares the optional clone fields receives
the line's speaker, instruct and character_style on the single-line and batch
paths; a v1 server receives main's positional request unchanged.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import tts

FAKE_SDK = """
import json, os, wave
from pathlib import Path
ROOT = Path(__file__).parent
LEGACY_CLONE = ('ref_audio', 'ref_text', 'text', 'language', 'use_xvector_only',
                'model_size', 'max_chunk_chars', 'chunk_gap', 'seed')
def plain(value):
    if isinstance(value, dict) and 'path' in value:
        return {'file_tail': Path(value['path']).read_bytes()[-4:].hex()}
    return value
class Client:
    def __init__(self, url):
        self.url = url
    def view_api(self, return_format=None, print_info=False):
        from external_tts_capabilities import CUSTOM_PARAMETERS, EXPECTED_KINDS
        def entry(name):
            return {'parameter_name': name, 'python_type': {'type': EXPECTED_KINDS[name]}}
        clone = [entry(name) for name in LEGACY_CLONE]
        if self.url.endswith('/delivery'):
            clone += [{'parameter_name': name, 'python_type': {'type': 'str'}, 'type': {'type': 'string'},
                       'parameter_has_default': True, 'parameter_default': ''}
                      for name in ('speaker', 'instruct', 'character_style')]
        return {'named_endpoints': {
            '/generate_custom_voice': {'parameters': [entry(name) for name in CUSTOM_PARAMETERS]},
            '/generate_voice_clone': {'parameters': clone}}}
    def predict(self, *args, **kwargs):
        with (ROOT / 'calls.jsonl').open('a') as stream:
            stream.write(json.dumps({'args': [plain(value) for value in args],
                                     'kwargs': {key: plain(value) for key, value in kwargs.items()}}) + '\\n')
        output = ROOT / 'provider.wav'
        with wave.open(str(output), 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\\x01\\x00' * 2400)
        return (str(output),)
"""

REFERENCE = {'file_tail': '02000200'}  # the last bytes of the reference written in setUp
LEGACY_TAIL = ["Reference line.", "Synthetic clone line.", "English", False, "1.7B", 200, 0, 7]


class ExternalCloneDeliveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'gradio_client.py').write_text(FAKE_SDK)
        environment = patch.dict(os.environ, PYTHONPATH=str(self.root),
                                 TMPDIR=str(self.root), TEMP=str(self.root), TMP=str(self.root))
        environment.start()
        self.addCleanup(environment.stop)
        reference = self.root / 'reference.wav'
        with wave.open(str(reference), 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\x02\x00' * 2400)
        self.config = {'Riley': {'type': 'clone', 'ref_audio': str(reference), 'ref_text': 'Reference line.',
                                 'seed': 7, 'character_style': '  Dry and low. '}}

    def engine(self, server):
        engine = tts.TTSEngine({'tts': {'mode': 'external', 'url': 'http://fixture/' + server,
                                        'parallel_workers': 1, 'external_timeout_seconds': 5}})
        self.addCleanup(engine.close_external)
        return engine

    def calls(self):
        path = self.root / 'calls.jsonl'
        rows = [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []
        path.unlink(missing_ok=True)
        return rows

    def render(self, engine, path, instruct):
        if path == 'single':
            return engine.generate_voice('Synthetic clone line.', instruct, 'Riley', self.config,
                                         str(self.root / 'single.wav'))
        result = engine._external_batch([{'index': 0, 'speaker': 'Riley', 'text': 'Synthetic clone line.',
                                          'instruct': instruct}], self.config, str(self.root), 'clone')
        return result['completed'] == [0]

    def test_declaring_server_receives_line_delivery_on_single_and_batch_paths(self):
        engine = self.engine('delivery')
        for path in ('single', 'batch'):
            for instruct, sent in (('Whispering.', 'Whispering.'), ('', '')):
                with self.subTest(path=path, instruct=instruct):
                    self.assertTrue(self.render(engine, path, instruct))
                    calls = self.calls()
                    self.assertEqual(1, len(calls))
                    self.assertEqual([], calls[0]['args'])
                    self.assertEqual({'api_name': '/generate_voice_clone', 'ref_audio': REFERENCE,
                                      'ref_text': 'Reference line.', 'text': 'Synthetic clone line.',
                                      'language': 'English', 'use_xvector_only': False, 'model_size': '1.7B',
                                      'max_chunk_chars': 200, 'chunk_gap': 0, 'seed': 7,
                                      'speaker': 'Riley', 'instruct': sent,
                                      'character_style': 'Dry and low.'}, calls[0]['kwargs'])

    def test_every_synthesis_window_of_a_line_carries_its_delivery(self):
        from synthesis_settings import get_synthesis_window_settings
        engine = self.engine('delivery')
        engine._synthesis_windows = get_synthesis_window_settings(
            {'enabled': True, 'budgets': {'external.clone': {'max_chars': 20}}})
        self.assertTrue(engine.generate_voice('First synthetic part. Second synthetic part.', 'Whispering.',
                                              'Riley', self.config, str(self.root / 'windowed.wav')))
        calls = self.calls()
        texts = [call['kwargs']['text'] for call in calls]
        self.assertGreater(len(texts), 1)
        self.assertEqual('First synthetic part. Second synthetic part.', ''.join(texts))
        for call in calls:
            self.assertEqual(('Riley', 'Whispering.', 'Dry and low.'), (
                call['kwargs']['speaker'], call['kwargs']['instruct'], call['kwargs']['character_style']))

    def test_v1_server_receives_mains_positional_request(self):
        engine = self.engine('v1')
        for path in ('single', 'batch'):
            with self.subTest(path=path):
                self.assertTrue(self.render(engine, path, 'Whispering.'))
                calls = self.calls()
                self.assertEqual(1, len(calls))
                self.assertEqual({'api_name': '/generate_voice_clone'}, calls[0]['kwargs'])
                self.assertEqual([REFERENCE] + LEGACY_TAIL, calls[0]['args'])


if __name__ == '__main__':
    unittest.main()
