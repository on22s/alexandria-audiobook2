"""UI-only status caching; CPU providers, actual CLI parsing and HTTP routing."""
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import inspect
import json
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests.lmstudio_settings_family import LMSTUDIO_SETTINGS_FAMILY
from tests.refactor_patch_helpers import patch_family
import lmstudio_settings as settings

if os.environ.get('SETTINGS_SOURCE'):
    spec = importlib.util.spec_from_file_location('settings_before', os.environ['SETTINGS_SOURCE'])
    settings = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(settings)
# SETTINGS_SOURCE can name an older single-file module, so keep `settings` first.
SETTINGS_FAMILY = (settings, *LMSTUDIO_SETTINGS_FAMILY)

BASE = 'http://127.0.0.1:8111/v1'


def poll(base=BASE, model='model', key=None):
    kwargs = {'use_cache': True, 'api_key': key}
    if 'cache_local' in inspect.signature(settings.get_current_status).parameters:
        kwargs['cache_local'] = True
    return settings.get_current_status('local', base, model, **kwargs)


class LocalPollCacheTests(unittest.TestCase):
    def setUp(self):
        settings.invalidate_remote_status_cache()
        self.addCleanup(settings.invalidate_remote_status_cache)

    def test_actual_status_http_coalesces_props_cli_parse_and_live_vram(self):
        model = next(iter(settings._VERIFIED_LOCAL_PROFILES))
        payload = [{'identifier': model, 'contextLength': 8192, 'parallel': 1}]
        config = {'llm_mode': 'local', 'llm_local': {'model_name': model, 'base_url': BASE}}
        app = FastAPI();app.include_router(system.router)

        def dispatch(*args, **kwargs):
            if 'cache_local' not in inspect.signature(settings.get_current_status).parameters:
                kwargs.pop('cache_local', None)
            return settings.get_current_status(*args, **kwargs)

        with patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'load_app_config', return_value=config), \
             patch.object(system, 'get_current_status', side_effect=dispatch), \
             patch.object(settings, 'get_llama_cpp_status', return_value=None) as props, \
             patch.object(settings, 'get_lmstudio_endpoint_status', return_value={'available': True}), \
             patch.object(settings, 'get_lmstudio_management_binding', return_value=(True, 8111, 'fixture')), \
             patch_family(SETTINGS_FAMILY, 'find_lms_binary', return_value='fixture-lms'), \
             patch.object(settings.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(payload))) as cli, \
             patch_family(SETTINGS_FAMILY, 'get_local_vram_bytes', return_value=(64 * 1024**3, 9 * 1024**3)) as vram, \
             patch_family(SETTINGS_FAMILY, '_parse_lms_ps_output', wraps=settings._parse_lms_ps_output) as parse, \
             TestClient(app) as client:
            first = client.get('/api/lmstudio/status');second = client.get('/api/lmstudio/status')
        self.assertEqual(200, first.status_code)
        self.assertEqual(first.json(), second.json())
        self.assertTrue(first.json()['loaded'])
        self.assertEqual(model, first.json()['model'])
        print(f'Measured two local HTTP polls: props={props.call_count}, CLI={cli.call_count}, parse={parse.call_count}, VRAM={vram.call_count}')
        self.assertEqual((1, 1, 1, 1), (props.call_count, cli.call_count, parse.call_count, vram.call_count))

    def test_worker_reads_are_live_even_with_historical_use_cache_flag(self):
        with patch.object(settings, 'get_llama_cpp_status', return_value={'runtime': 'llama.cpp', 'nested': {'rows': [1]}}) as live:
            first = poll();first['nested']['rows'].append(99)
            self.assertEqual([1], poll()['nested']['rows'])
            self.assertEqual(1, live.call_count)
            settings.get_current_status('local', BASE, 'model', use_cache=True)
            settings.get_current_status('local', BASE, 'model')
            self.assertEqual(3, live.call_count)

    def test_local_ttl_uses_monotonic_time_despite_wall_clock_reversal(self):
        with patch.object(settings.time, 'monotonic', return_value=100) as mono, \
             patch.object(settings.time, 'time', return_value=1000) as wall, \
             patch.object(settings, 'get_llama_cpp_status', return_value={'loaded': True}) as live:
            poll();mono.return_value=109.9;wall.return_value=-99999;poll()
            self.assertEqual(1, live.call_count)
            mono.return_value=110;poll()
            self.assertEqual(2, live.call_count)

    def test_concurrent_same_key_shares_fetch_and_returns_independent_snapshots(self):
        entered, release = threading.Event(), threading.Event()
        def provider(*args, **kwargs):
            entered.set()
            if not release.wait(3):raise AssertionError('fixture not released')
            return {'runtime': 'llama.cpp', 'nested': {'rows': [1]}}
        with patch.object(settings, 'get_llama_cpp_status', side_effect=provider) as live, ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(poll) for _ in range(8)]
            try:
                self.assertTrue(entered.wait(2))
            finally:
                release.set()
            rows = [future.result(timeout=3) for future in futures]
            self.assertEqual(1, live.call_count)
        rows[0]['nested']['rows'].append(2)
        self.assertTrue(all(row['nested']['rows'] == [1] for row in rows[1:]))

    def test_endpoint_model_credentials_and_remote_scope_have_distinct_cache_keys(self):
        with patch.object(settings, 'get_llama_cpp_status', return_value={'loaded': True}) as live:
            for args in ((BASE, 'model', 'first-secret'), (BASE, 'model', 'second-secret'),
                         (BASE, 'other', 'first-secret'), ('http://127.0.0.1:8112/v1', 'model', 'first-secret')):
                poll(*args);poll(*args)
            settings.get_current_status('remote', BASE, 'model', use_cache=True, api_key='first-secret')
            self.assertEqual(5, live.call_count)
            self.assertNotIn('first-secret', repr(settings._remote_status_cache))
            self.assertNotIn('second-secret', repr(settings._remote_status_cache))

    def test_explicit_non_bearer_authorization_reaches_cached_and_live_probes(self):
        from llm_provider import get_effective_authorization
        profile = {'api_key': 'sk-unused-fixture',
                   'provider_headers': {'AUTHORIZATION': 'Token configured-fixture'}}
        authorization = get_effective_authorization(profile)
        self.assertEqual('Token configured-fixture', authorization)
        with patch.object(settings, 'get_llama_cpp_status', return_value=None), \
                patch.object(settings, 'get_lmstudio_endpoint_status',
                             return_value={'available': True}) as endpoint, \
                patch.object(settings, 'get_lmstudio_management_binding',
                             return_value=(False, None, 'fixture')):
            cached = [settings.get_current_status('local', BASE, 'm', use_cache=True,
                    cache_local=True, api_key='sk-unused-fixture',
                    authorization=authorization) for _ in range(2)]
            cached_probes = endpoint.call_count
            live = settings.get_current_status('local', BASE, 'm',
                    api_key='sk-unused-fixture', authorization=authorization)
            live_probes = endpoint.call_count - cached_probes
        self.assertEqual(1, cached_probes, 'both cached polls must share one probe')
        self.assertEqual(1, live_probes, 'the uncached poll must probe live')
        for call in endpoint.call_args_list:
            self.assertEqual('sk-unused-fixture', call.args[2])
            self.assertEqual(authorization, call.kwargs['authorization'])
        self.assertEqual(cached[0], cached[1])
        self.assertTrue(live['available'])
        self.assertNotIn('configured-fixture', repr(settings._remote_status_cache))
        self.assertNotIn('sk-unused-fixture', repr(settings._remote_status_cache))

    def test_resolved_opaque_env_header_reaches_cached_and_live_probes_verbatim(self):
        from llm_provider import get_effective_authorization, resolve_probe_api_key
        profile = {"base_url": "https://hosted.invalid/v1",
                   "provider_headers": {"Authorization": "env:AA2_OPAQUE_FIXTURE"}}
        with patch.dict(os.environ,
                        {"AA2_OPAQUE_FIXTURE": "env:opaque-secret-fixture"}, clear=True):
            effective = get_effective_authorization(profile)
            with patch.object(settings, 'get_llama_cpp_status', return_value=None) as props, \
                    patch.object(settings, 'get_lmstudio_endpoint_status',
                                 return_value={'available': True}) as native:
                settings.get_current_status('remote', BASE, 'm', use_cache=True,
                    api_key=None, authorization=effective)
                settings.get_current_status('remote', BASE, 'm',
                    api_key=resolve_probe_api_key({'api_key': 'env:AA2_OPAQUE_FIXTURE',
                                                   'base_url': 'https://hosted.invalid/v1'}),
                    authorization=effective)
        for call in list(props.call_args_list) + list(native.call_args_list):
            self.assertEqual('env:opaque-secret-fixture', call.kwargs['authorization'])
        self.assertNotIn('opaque-secret-fixture', repr(settings._remote_status_cache))

    def test_unset_env_reference_sends_no_native_or_props_credential(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(settings, 'get_llama_cpp_status', return_value=None) as props, \
                patch.object(settings, 'get_lmstudio_endpoint_status',
                             return_value={'available': True}) as native:
            settings.get_current_status('remote', BASE, 'm', use_cache=True,
                api_key='env:AA2_UNSET_FIXTURE')
            settings.get_current_status('remote', BASE, 'm',
                api_key='env:AA2_UNSET_FIXTURE')
        calls = list(props.call_args_list) + list(native.call_args_list)
        self.assertTrue(calls)
        for call in calls:
            self.assertIsNone(call.kwargs.get('authorization'))
            sent_key = (call.args[2] if len(call.args) > 2
                        else call.kwargs.get('api_key'))
            self.assertIsNone(sent_key,
                              'a raw env: reference must not become a bearer header')

    def test_llama_props_probe_receives_effective_authorization_cached_and_live(self):
        native = {'runtime': 'llama.cpp', 'loaded': True, 'context_length': 8192}
        with patch.object(settings, 'get_llama_cpp_status', return_value=native) as props:
            settings.get_current_status('local', BASE, 'm', use_cache=True,
                cache_local=True, api_key='sk-unused-fixture',
                authorization='Token configured-fixture')
            settings.get_current_status('local', BASE, 'm', use_cache=True,
                cache_local=True, api_key='sk-unused-fixture',
                authorization='Token configured-fixture')
            cached_probes = props.call_count
            settings.get_current_status('local', BASE, 'm',
                api_key='sk-unused-fixture', authorization='Token configured-fixture')
        self.assertEqual(1, cached_probes)
        self.assertEqual(2, props.call_count)
        for call in props.call_args_list:
            self.assertEqual('sk-unused-fixture', call.kwargs['api_key'])
            self.assertEqual('Token configured-fixture', call.kwargs['authorization'])

    def test_cache_identity_separates_credentials_and_remote_cached_api_forwards(self):
        with patch.object(settings, 'get_llama_cpp_status', return_value=None), \
                patch.object(settings, 'get_lmstudio_endpoint_status',
                             return_value={'available': True}) as endpoint, \
                patch.object(settings, 'get_lmstudio_management_binding',
                             return_value=(False, None, 'fixture')):
            for authorization in ('Token first-fixture', 'Token second-fixture', None):
                settings.get_current_status('local', BASE, 'm', use_cache=True,
                    cache_local=True, api_key='sk-unused-fixture',
                    authorization=authorization)
            settings.get_remote_runtime_status_cached(
                BASE, 'fixture-alias', 'm', api_key='sk-unused-fixture',
                authorization='Token third-fixture')
        self.assertEqual(4, endpoint.call_count,
                         'a changed credential must not reuse another probe')
        self.assertEqual('Token third-fixture', endpoint.call_args.kwargs['authorization'])
        for secret in ('first-fixture', 'second-fixture', 'third-fixture', 'sk-unused-fixture'):
            self.assertNotIn(secret, repr(settings._remote_status_cache))

    def test_invalidated_inflight_result_is_returned_but_cannot_repopulate_cache(self):
        entered, release = threading.Event(), threading.Event()
        def provider(*args, **kwargs):
            entered.set()
            if not release.wait(3):raise AssertionError('fixture not released')
            return {'context_length': 8192}
        with patch.object(settings, 'get_llama_cpp_status', side_effect=provider), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(poll)
            try:
                self.assertTrue(entered.wait(2))
                settings.invalidate_local_status_cache()
            finally:
                release.set()
            self.assertEqual(8192, future.result(timeout=3)['context_length'])
        self.assertEqual({}, settings._remote_status_cache)
        with patch.object(settings, 'get_llama_cpp_status', return_value={'context_length': 32768}) as live:
            self.assertEqual(32768, poll()['context_length'])
            live.assert_called_once()

    def test_local_reload_success_failure_and_unexpected_error_invalidate_ui_only(self):
        for outcome in (SimpleNamespace(returncode=0, stdout='', stderr=''),
                        SimpleNamespace(returncode=1, stdout='', stderr='load refused'),
                        OSError('load error'), ValueError('unexpected decode error')):
            with self.subTest(outcome=repr(outcome)):
                settings.invalidate_remote_status_cache()
                settings.save_remote_status_cache(('remote-host', 'model'), {'remote': True})
                with patch.object(settings, 'get_llama_cpp_status', return_value={'loaded': True}):poll()
                with patch_family(SETTINGS_FAMILY, 'find_lms_binary', return_value='fixture-lms'), \
                     patch.object(settings.subprocess, 'run', side_effect=[SimpleNamespace(returncode=0), outcome]):
                    if isinstance(outcome, ValueError):
                        with self.assertRaises(ValueError):settings.apply_lmstudio_settings('model', ideal=False)
                    else:
                        success, _ = settings.apply_lmstudio_settings('model', ideal=False)
                        self.assertEqual(not isinstance(outcome, OSError) and outcome.returncode == 0, success)
                self.assertEqual({('remote-host', 'model')}, set(settings._remote_status_cache))
