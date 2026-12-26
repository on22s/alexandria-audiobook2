"""External clone delivery (#3029): what the real engine sends to the server.

A fake Gradio SDK runs inside the engine's owned worker process and records
every prediction. A server that declares the optional clone fields receives
the line's speaker, instruct and character_style on the single-line and batch
paths, each only when non-empty; a v1 server receives main's positional
request unchanged. Every clone request also records what its live schema check
accepted, which is what the editor's delivery box reads.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import external_tts_client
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
        override = ROOT / 'schema.txt'
        served = override.read_text() if override.exists() else self.url.rsplit('/', 1)[-1]
        delivery = {'delivery': ('speaker', 'instruct', 'character_style'),
                    'alias': ('speaker', 'instruct_text')}.get(served, ())
        clone += [{'parameter_name': name, 'python_type': {'type': 'str'}, 'type': {'type': 'string'},
                   'parameter_has_default': True, 'parameter_default': ''}
                  for name in delivery]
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
        external_tts_client._clone_delivery_observations.clear()
        self.addCleanup(external_tts_client._clone_delivery_observations.clear)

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

    def render(self, engine, path, instruct, index=0):
        if path == 'single':
            return engine.generate_voice('Synthetic clone line.', instruct, 'Riley', self.config,
                                         str(self.root / 'single.wav'))
        result = engine._external_batch([{'index': index, 'speaker': 'Riley', 'text': 'Synthetic clone line.',
                                          'instruct': instruct}], self.config, str(self.root), 'clone')
        return result['completed'] == [index]

    def state(self, server):
        return external_tts_client.get_clone_delivery_state(['http://fixture/' + server])

    def test_declaring_server_receives_line_delivery_on_single_and_batch_paths(self):
        engine = self.engine('delivery')
        self.assertEqual('unchecked', self.state('delivery'))
        for path in ('single', 'batch'):
            # An empty field is omitted, so the server's own default applies.
            for instruct, sent in (('Whispering.', {'instruct': 'Whispering.'}), ('', {}), ('   ', {})):
                with self.subTest(path=path, instruct=instruct):
                    self.assertTrue(self.render(engine, path, instruct))
                    calls = self.calls()
                    self.assertEqual(1, len(calls))
                    self.assertEqual([], calls[0]['args'])
                    self.assertEqual({'api_name': '/generate_voice_clone', 'ref_audio': REFERENCE,
                                      'ref_text': 'Reference line.', 'text': 'Synthetic clone line.',
                                      'language': 'English', 'use_xvector_only': False, 'model_size': '1.7B',
                                      'max_chunk_chars': 200, 'chunk_gap': 0, 'seed': 7,
                                      'speaker': 'Riley', **sent,
                                      'character_style': 'Dry and low.'}, calls[0]['kwargs'])
                    # The request's own live check is what the editor box reads.
                    self.assertEqual('supported', self.state('delivery'))

    def test_an_oversized_recording_named_like_weights_never_reaches_the_server(self):
        recording = self.root / 'reference.bin'
        Path(self.config['Riley']['ref_audio']).rename(recording)
        self.config['Riley']['ref_audio'] = str(recording)
        size = recording.stat().st_size
        engine = self.engine('delivery')
        for path in ('single', 'batch'):
            with self.subTest(path=path):
                with patch('voice_manifest.MAX_VOICE_ASSET_BYTES', size - 1):
                    self.assertFalse(self.render(engine, path, 'Whisper.'))
                self.assertEqual([], self.calls())
                with patch('voice_manifest.MAX_VOICE_ASSET_BYTES', size):
                    self.assertTrue(self.render(engine, path, 'Whisper.'))
                self.assertEqual(1, len(self.calls()))

    def test_instruct_text_server_receives_delivery_under_its_own_name(self):
        engine = self.engine('alias')
        for path in ('single', 'batch'):
            with self.subTest(path=path):
                self.assertTrue(self.render(engine, path, ' Whispering. '))
                calls = self.calls()
                self.assertEqual(1, len(calls))
                self.assertEqual([], calls[0]['args'])
                self.assertEqual({'api_name': '/generate_voice_clone', 'ref_audio': REFERENCE,
                                  'ref_text': 'Reference line.', 'text': 'Synthetic clone line.',
                                  'language': 'English', 'use_xvector_only': False, 'model_size': '1.7B',
                                  'max_chunk_chars': 200, 'chunk_gap': 0, 'seed': 7,
                                  'speaker': 'Riley', 'instruct_text': 'Whispering.'}, calls[0]['kwargs'])
                self.assertEqual('supported', self.state('alias'))

    def test_clone_style_is_the_voices_active_character_style(self):
        engine = self.engine('delivery')
        base = {key: value for key, value in self.config['Riley'].items() if key != 'character_style'}
        timeline = [{'from_index': 5, 'character_style': 'Older now.'}]
        # (voice entry, path, line index, character_style sent; None: omitted)
        cases = (
            ({**base, 'default_style': ' Gravelly old sailor. '}, 'single', 0, 'Gravelly old sailor.'),
            ({**base, 'default_style': ' Gravelly old sailor. '}, 'batch', 0, 'Gravelly old sailor.'),
            ({**base, 'default_style': ' Gravelly old sailor. ', 'style_timeline': timeline},
             'batch', 0, 'Gravelly old sailor.'),
            ({**base, 'default_style': ' Gravelly old sailor. ', 'style_timeline': timeline},
             'batch', 9, 'Older now.'),
            ({**base, 'character_style': 'Dry and low.', 'default_style': 'Gravelly old sailor.'},
             'single', 0, 'Dry and low.'),
            (base, 'single', 0, None),
            ({**base, 'character_style': '   '}, 'batch', 0, None),
        )
        for entry, path, index, sent in cases:
            with self.subTest(entry=sorted(entry), path=path, index=index):
                self.config = {'Riley': entry}
                self.assertTrue(self.render(engine, path, 'Whispering.', index=index))
                calls = self.calls()
                self.assertEqual(1, len(calls))
                self.assertEqual(sent, calls[0]['kwargs'].get('character_style'))
                self.assertEqual(sent is not None, 'character_style' in calls[0]['kwargs'])

    def test_non_text_style_renders_without_it(self):
        for server in ('v1', 'delivery'):
            engine = self.engine(server)
            for style in (42, ['Dry.'], {'tone': 'dry'}):
                self.config['Riley']['character_style'] = style
                for path in ('single', 'batch'):
                    with self.subTest(server=server, style=style, path=path):
                        output = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            self.assertTrue(self.render(engine, path, 'Whispering.'))
                        self.assertIn('Warning: clone voice style is not text; rendering without it.',
                                      output.getvalue())
                        calls = self.calls()
                        self.assertEqual(1, len(calls))
                        if server == 'v1':
                            self.assertEqual({'api_name': '/generate_voice_clone'}, calls[0]['kwargs'])
                            self.assertEqual([REFERENCE] + LEGACY_TAIL, calls[0]['args'])
                        else:
                            self.assertNotIn('character_style', calls[0]['kwargs'])
                            self.assertEqual(('Riley', 'Whispering.'), (
                                calls[0]['kwargs']['speaker'], calls[0]['kwargs']['instruct']))

    def test_non_text_line_instruct_renders_without_it(self):
        for server in ('v1', 'delivery'):
            engine = self.engine(server)
            for path in ('single', 'batch'):
                with self.subTest(server=server, path=path):
                    self.assertTrue(self.render(engine, path, 5))
                    calls = self.calls()
                    self.assertEqual(1, len(calls))
                    self.assertNotIn('instruct', calls[0]['kwargs'])

    def test_a_clone_request_corrects_a_stale_record(self):
        engine = self.engine('delivery')
        self.assertTrue(self.render(engine, 'single', 'Whispering.'))
        self.calls()
        self.assertEqual('supported', self.state('delivery'))
        # The server drops its delivery fields after the last check.
        (self.root / 'schema.txt').write_text('v1')
        self.assertTrue(self.render(engine, 'batch', 'Whispering.'))
        self.assertEqual({'api_name': '/generate_voice_clone'}, self.calls()[0]['kwargs'])
        self.assertEqual('unsupported', self.state('delivery'))
        (self.root / 'schema.txt').write_text('delivery')
        self.assertTrue(self.render(engine, 'single', 'Whispering.'))
        self.assertEqual('Whispering.', self.calls()[0]['kwargs']['instruct'])
        self.assertEqual('supported', self.state('delivery'))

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
                self.assertEqual('unsupported', self.state('v1'))


class CloneDeliveryRecordTests(unittest.TestCase):
    def setUp(self):
        external_tts_client._clone_delivery_observations.clear()
        self.addCleanup(external_tts_client._clone_delivery_observations.clear)

    def test_a_worker_answer_is_recorded_only_when_well_formed(self):
        read = external_tts_client._get_clone_delivery_observation
        self.assertEqual(('speaker', 'instruct'), read({'clone_delivery': ['speaker', 'instruct']}))
        self.assertEqual((), read({'clone_delivery': []}))
        for broken in ({}, {'clone_delivery': None}, {'clone_delivery': 'instruct'},
                       {'clone_delivery': ['instruct', 'instruct']}, {'clone_delivery': ['tone']},
                       {'clone_delivery': [['instruct']]}):
            with self.subTest(broken=broken):
                self.assertIsNone(read(broken))

    def test_a_failed_setup_check_forgets_the_servers_record(self):
        url = 'http://fixture/delivery'
        class FailingClient(external_tts_client.ExternalTTSClient):
            def _dispatch(self, operation, args, kwargs, retire_worker):
                raise TimeoutError('synthetic outage')
        external_tts_client._save_clone_delivery_observation(url, ('instruct',))
        self.assertEqual('supported', external_tts_client.get_clone_delivery_state([url]))
        client = FailingClient(url, timeout=1)
        self.addCleanup(client.close)
        with self.assertRaises(TimeoutError):
            client.get_capabilities()
        self.assertEqual('unchecked', external_tts_client.get_clone_delivery_state([url]))
        self.assertEqual('unchecked', external_tts_client.get_clone_delivery_state([]))

    def test_a_custom_render_never_overwrites_the_saved_clone_delivery_check(self):
        from tests.test_external_design_preview import RealWorkerClient, WorkerSdk
        from tests.test_external_tts_capabilities import clone_parameters, schema
        url = 'http://fixture.invalid'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / 'provider.wav'
            audio.write_bytes(b'synthetic audio')
            cases = (
                ('delivery-over-unsupported', schema(clone_entries=clone_parameters(optional_clone=True)),
                 (), 'unsupported'),
                ('v1-over-supported', schema(), ('speaker', 'instruct'), 'supported'),
            )
            for name, metadata, prior, expected in cases:
                with self.subTest(name=name):
                    external_tts_client._save_clone_delivery_observation(url, prior)
                    self.assertEqual(expected, external_tts_client.get_clone_delivery_state([url]))
                    sdk = WorkerSdk(metadata=metadata, audio_path=audio)
                    client = RealWorkerClient(sdk, root / name)
                    self.addCleanup(client.close)
                    with client.predict_compatible(
                        text='Synthetic custom line.', language='English', speaker='Ryan',
                        instruct='Quiet.', model_size='1.7B', seed=0,
                        api_name='/generate_custom_voice',
                    ) as prediction:
                        self.assertIsNotNone(prediction[0])
                    self.assertEqual(expected, external_tts_client.get_clone_delivery_state([url]))
                    self.assertEqual(1, len(sdk.calls))

    def test_capabilities_response_size_guard_drops_clone_delivery_before_the_report(self):
        import external_tts_capabilities
        from tests.test_external_design_preview import RealWorkerClient, WorkerSdk
        from tests.test_external_tts_capabilities import clone_parameters, schema
        url = 'http://fixture.invalid'
        metadata = schema(clone_entries=clone_parameters(optional_clone=True))
        report = external_tts_capabilities.build_capability_report(url, metadata)
        fields = external_tts_capabilities.get_clone_delivery_fields(url, metadata)
        envelope = {'version': external_tts_client.PROTOCOL_VERSION, 'id': '0' * 32, 'capabilities': report}
        size_without = external_tts_capabilities.get_protocol_document_bytes(envelope)
        size_with = external_tts_capabilities.get_protocol_document_bytes({**envelope, 'clone_delivery': fields})
        self.assertGreater(size_with, size_without)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = (
                ('fits-with-delivery', size_with, 'supported', 'supported'),
                ('drops-delivery-keeps-report', size_without, 'supported', 'unchecked'),
                ('over-without-delivery-is-unknown', size_without - 1, 'unknown', 'unchecked'),
            )
            for name, limit, expected_status, expected_state in cases:
                with self.subTest(name=name):
                    external_tts_client._clone_delivery_observations.clear()
                    client = RealWorkerClient(WorkerSdk(metadata=metadata), root / name)
                    self.addCleanup(client.close)
                    with patch.object(external_tts_client, 'MAX_RESPONSE_BYTES', limit):
                        actual = client.get_capabilities()
                    self.assertEqual(expected_status, actual['operations']['clone']['status'])
                    self.assertEqual(expected_state, external_tts_client.get_clone_delivery_state([url]))
                    if expected_status == 'unknown':
                        self.assertEqual(external_tts_capabilities.MALFORMED_ERROR,
                                         actual['operations']['clone']['error'])

    def test_capabilities_size_guard_measures_written_indented_bytes(self):
        import external_tts_capabilities
        from tests.test_external_design_preview import _transport_schema
        from utils import atomic_json_write
        url = 'http://fixture.invalid'
        # 15,923 compact report bytes expand past 16,384 when atomic_json_write indents them.
        metadata = _transport_schema(610)
        report = external_tts_capabilities.build_capability_report(url, metadata)
        envelope = {'version': external_tts_client.PROTOCOL_VERSION, 'id': '0' * 32, 'capabilities': report}
        compact_bytes = len(json.dumps(envelope).encode('utf-8'))
        indented_bytes = external_tts_capabilities.get_protocol_document_bytes(envelope)
        self.assertLess(compact_bytes, external_tts_client.MAX_RESPONSE_BYTES)
        self.assertGreater(indented_bytes, external_tts_client.MAX_RESPONSE_BYTES)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            written_path = root / 'envelope.json'
            atomic_json_write(envelope, str(written_path), allow_nonatomic_fallback=False)
            self.assertEqual(indented_bytes, written_path.stat().st_size)
            # Through the real worker subprocess and get_bounded_json reader, the worker
            # catches the oversized indented response and returns MALFORMED_ERROR instead of
            # overflowing response.json and failing as UNAVAILABLE_ERROR.
            fixture = root / 'worker-sdk'
            fixture.mkdir()
            (fixture / 'gradio_client.py').write_text(
                "import json\nfrom pathlib import Path\n"
                "class Client:\n"
                "    def __init__(self, url): pass\n"
                "    def view_api(self, **kwargs):\n"
                "        return json.loads((Path(__file__).parent / 'metadata.json').read_text(encoding='utf-8'))\n",
                encoding='utf-8')
            (fixture / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            environment = dict(os.environ, PYTHONPATH=str(fixture), TMPDIR=str(fixture), TEMP=str(fixture), TMP=str(fixture))
            client = external_tts_client.ExternalTTSClient(url, timeout=10, environment=environment)
            self.addCleanup(client.close)
            actual = client.get_capabilities()
            for operation in ('custom', 'clone'):
                self.assertEqual('unknown', actual['operations'][operation]['status'])
                self.assertEqual(external_tts_capabilities.MALFORMED_ERROR,
                                 actual['operations'][operation]['error'])
            # Drop clone_delivery when compact-with-delivery fits but indented-with-delivery overflows.
            from tests.test_external_tts_capabilities import clone_parameters, schema
            small_meta = schema(clone_entries=clone_parameters(optional_clone=True))
            small_report = external_tts_capabilities.build_capability_report(url, small_meta)
            small_fields = external_tts_capabilities.get_clone_delivery_fields(url, small_meta)
            small_env = {'version': external_tts_client.PROTOCOL_VERSION, 'id': '0' * 32, 'capabilities': small_report}
            without_written = external_tts_capabilities.get_protocol_document_bytes(small_env)
            with_written = external_tts_capabilities.get_protocol_document_bytes({**small_env, 'clone_delivery': small_fields})
            with_compact = len(json.dumps({**small_env, 'clone_delivery': small_fields}).encode('utf-8'))
            self.assertLess(with_compact, without_written)
            self.assertLess(without_written, with_written)
            external_tts_client._clone_delivery_observations.clear()
            with patch.object(external_tts_client, 'MAX_RESPONSE_BYTES', without_written):
                # Drive run_client_worker in-process while keeping the real atomic_json_write
                # and get_bounded_json checks so any compact/indented mismatch fails the read.
                import sys
                from types import SimpleNamespace
                from unittest.mock import patch as mp
                class _Stop(BaseException): pass
                req_id = 'a' * 32
                wroot = root / 'drop-worker'
                ws = wroot / ('request-' + req_id)
                ws.mkdir(parents=True)
                (wroot / 'request.json').write_text(json.dumps(
                    {'version': external_tts_client.PROTOCOL_VERSION, 'id': req_id,
                     'url': url, 'operation': 'capabilities', 'args': [], 'kwargs': {}}))
                real_write = atomic_json_write
                def stop_after_write(doc, path, **kw):
                    real_write(doc, path, **kw)
                    raise _Stop()
                fake_sdk = SimpleNamespace(Client=lambda _u: SimpleNamespace(view_api=lambda **kw: small_meta))
                with mp.dict(sys.modules, {'gradio_client': fake_sdk}), \
                        mp.object(external_tts_client, 'atomic_json_write', stop_after_write):
                    try:
                        external_tts_client.run_client_worker(wroot)
                    except _Stop:
                        pass
                loaded = external_tts_client.get_bounded_json(ws / 'response.json', without_written)
            self.assertEqual('supported', loaded['capabilities']['operations']['clone']['status'])
            self.assertNotIn('clone_delivery', loaded)

    def test_worker_response_guards_handle_absent_delivery_fitting_and_other_operations(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch as mp
        import external_tts_capabilities
        from tests.test_external_tts_capabilities import clone_parameters, schema
        from utils import atomic_json_write

        class _Stop(BaseException):
            pass

        def run_once(root, operation, metadata, limit, *, delivery_error=False):
            req_id = 'b' * 32
            wroot = root / operation
            ws = wroot / ('request-' + req_id)
            ws.mkdir(parents=True)
            (wroot / 'request.json').write_text(json.dumps(
                {'version': external_tts_client.PROTOCOL_VERSION, 'id': req_id,
                 'url': 'http://fixture.invalid', 'operation': operation, 'args': [], 'kwargs': {}}))
            real_write = atomic_json_write

            def stop_after_write(doc, path, **kw):
                real_write(doc, path, **kw)
                raise _Stop()

            fake_sdk = SimpleNamespace(Client=lambda _u: SimpleNamespace(view_api=lambda **kw: metadata))
            error_ctx = (mp.object(external_tts_capabilities, 'get_clone_delivery_fields', side_effect=ValueError('bad'))
                         if delivery_error else contextlib.nullcontext())
            with mp.dict(sys.modules, {'gradio_client': fake_sdk}), \
                    mp.object(external_tts_client, 'MAX_RESPONSE_BYTES', limit), \
                    mp.object(external_tts_client, 'atomic_json_write', stop_after_write), \
                    error_ctx:
                try:
                    external_tts_client.run_client_worker(wroot)
                except _Stop:
                    pass
            return json.loads((ws / 'response.json').read_text(encoding='utf-8'))

        url = 'http://fixture.invalid'
        meta = schema(clone_entries=clone_parameters(optional_clone=True))
        report = external_tts_capabilities.build_capability_report(url, meta)
        fields = external_tts_capabilities.get_clone_delivery_fields(url, meta)
        with_written = external_tts_capabilities.get_protocol_document_bytes(
            {'version': external_tts_client.PROTOCOL_VERSION, 'id': 'b' * 32,
             'capabilities': report, 'clone_delivery': fields})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Strictly under the limit keeps clone_delivery.
            kept = run_once(root / 'kept', 'capabilities', meta, with_written + 1)
            self.assertEqual(fields, kept.get('clone_delivery'))
            # Absent clone_delivery over the limit returns MALFORMED_ERROR instead of KeyError.
            absent = run_once(root / 'absent', 'capabilities', meta, 10, delivery_error=True)
            self.assertNotIn('clone_delivery', absent)
            self.assertEqual(external_tts_capabilities.MALFORMED_ERROR,
                             absent['capabilities']['operations']['clone']['error'])
            # Oversized non-capabilities operations never gain a fabricated capabilities report.
            for operation in ('design_capability', 'aaa'):
                with self.subTest(operation=operation):
                    other = run_once(root / operation, operation, meta, 10)
                    self.assertNotIn('capabilities', other)


if __name__ == '__main__':
    unittest.main()
