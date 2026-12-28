"""Backend eligibility agrees across resolution, HTTP status and its warning."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import device_utils
from routers import system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests import hypothesis_profile  # noqa: F401 - bounded CI profile
from tests.refactor_patch_helpers import patch_family


def get_torch_fixture(cuda=False, mps=False):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=Mock(return_value=cuda)),
                           backends=SimpleNamespace(mps=SimpleNamespace(is_available=Mock(return_value=mps))))


class SystemGpuAvailabilityTests(unittest.TestCase):
    def get_status(self, torch, *, physical=True, memory=None, http=False):
        with ExitStack() as stack:
            stack.enter_context(patch_family((system, julie_gpu_stats), '_get_torch', return_value=torch))
            stack.enter_context(patch.object(system, 'get_gpu_stats', return_value=memory))
            stack.enter_context(patch.object(system, 'check_disk_space', return_value=(True, 100.0)))
            stack.enter_context(patch.object(system, 'get_runtime_info', return_value={}))
            hardware = stack.enter_context(patch.object(system, 'system_has_gpu',
                return_value=(physical, 'Synthetic GPU' if physical else None)))
            stack.enter_context(patch_family((system, julie_gpu_stats), 'run_rocm_smi_json',
                side_effect=AssertionError('No extra memory/name probe expected')))
            if http:
                app = FastAPI()
                app.include_router(system.router)
                with TestClient(app) as client:
                    response = client.get('/api/system/stats')
                self.assertEqual(200, response.status_code)
                result = response.json()
            else:
                result = system.get_system_stats()
            return result, hardware.call_count

    def test_ram_uses_physical_bytes_on_windows_macos_and_linux(self):
        for platform in ('win32', 'darwin', 'linux'):
            psutil = Mock()
            psutil.virtual_memory.return_value = SimpleNamespace(total=16_000_000_000)
            with self.subTest(platform=platform), patch.object(sys, 'platform', platform), \
                 patch.dict(sys.modules, {'psutil': psutil}), \
                 patch.object(system, 'open', create=True, side_effect=FileNotFoundError):
                report, _ = self.get_status(None)
                self.assertEqual(14.9, report['ram_gb'])

    def test_linux_meminfo_fallback_and_unavailable_ram(self):
        broken = Mock()
        broken.virtual_memory.side_effect = OSError
        for psutil in (None, broken):
            for contents, expected in [('MemTotal: 15625000 kB\n', 14.9), ('MemTotal:\n', None),
                                       ('MemTotal: unknown kB\n', None), ('', None)]:
                with self.subTest(contents=contents, psutil=psutil), patch.object(sys, 'platform', 'linux'), \
                     patch.dict(sys.modules, {'psutil': psutil}), \
                     patch.object(system, 'open', mock_open(read_data=contents), create=True):
                    report, _ = self.get_status(None)
                    self.assertEqual(expected, report['ram_gb'])

    def test_app_import_and_http_stats_without_psutil_or_torch(self):
        script = """import sys
from unittest.mock import patch
sys.modules['psutil'] = sys.modules['torch'] = None
import app
from fastapi.testclient import TestClient
from routers import system
with patch.object(system, 'open', create=True, side_effect=FileNotFoundError), \\
     patch.object(system, 'system_has_gpu', return_value=(False, None)), \\
     patch('julie_gpu_stats.run_rocm_smi_json', return_value=None):
    response = TestClient(app.app).get('/api/system/stats')
    assert response.status_code == 200, response.text
    assert response.json()['ram_gb'] is None and response.json()['gpu'] is None
"""
        with tempfile.TemporaryDirectory() as data:
            result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parent.parent,
                                    env={**os.environ, 'ALEXANDRIA_DATA_DIR': data},
                                    capture_output=True, text=True, timeout=60)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_available_mps_matches_auto_resolution_and_actual_http_status(self):
        torch = get_torch_fixture(mps=True)
        with patch.dict(sys.modules, {'torch': torch}):
            self.assertEqual('mps', device_utils.resolve_device('auto'))
        report, physical_queries = self.get_status(torch, http=True)
        self.assertFalse(report['gpu_mismatch'])
        self.assertIsNone(report['gpu_mismatch_vendor'])
        self.assertIsNone(report['gpu'])
        self.assertEqual(0, physical_queries)

    def test_cuda_and_rocm_keep_priority_and_original_memory_statistics(self):
        memory = {'name': 'Synthetic CUDA device', 'total_gb': 16, 'reserved_gb': 2,
                  'allocated_percent': 10}
        for hip in (None, 'synthetic-HIP'):
            with self.subTest(hip=hip):
                torch = get_torch_fixture(cuda=True, mps=True)
                torch.version = SimpleNamespace(hip=hip)
                torch.backends.mps.is_available.side_effect = AssertionError('CUDA must win')
                with patch.dict(sys.modules, {'torch': torch}):
                    self.assertEqual('cuda', device_utils.resolve_device('auto'))
                report, physical_queries = self.get_status(torch, memory=memory)
                self.assertFalse(report['gpu_mismatch'])
                self.assertEqual(memory, report['gpu'])
                self.assertEqual(0, physical_queries)

    def test_missing_torch_unavailable_backends_and_no_gpu_controls(self):
        absent_mps = get_torch_fixture()
        absent_mps.backends = SimpleNamespace()
        for torch in (None, get_torch_fixture(), absent_mps):
            for physical in (False, True):
                with self.subTest(torch=torch, physical=physical):
                    report, queries = self.get_status(torch, physical=physical)
                    self.assertEqual(physical, report['gpu_mismatch'])
                    self.assertEqual('Synthetic GPU' if physical else None, report['gpu_mismatch_vendor'])
                    self.assertEqual(1, queries)

    def test_status_probe_errors_preserve_the_real_unavailable_gpu_warning(self):
        for failure in (RuntimeError, OSError, AttributeError):
            with self.subTest(failure=failure):
                torch = get_torch_fixture()
                torch.cuda.is_available.side_effect = failure('synthetic probe failure')
                report, queries = self.get_status(torch)
                self.assertTrue(report['gpu_mismatch'])
                self.assertEqual(1, queries)

    def test_mps_and_explicit_cpu_memory_remain_unknown_without_a_probe(self):
        for device in ('mps', 'cpu'):
            with self.subTest(device=device), \
                 patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'load_app_config', return_value={'tts': {'device': device}}), \
                 patch_family((system, julie_gpu_stats), '_get_torch', side_effect=AssertionError('No CUDA memory on MPS/CPU')):
                self.assertIsNone(system.get_gpu_stats())

    def test_explicit_device_selection_still_needs_no_torch_import(self):
        with patch.dict(sys.modules, {'torch': None}):
            for requested, expected in [('cpu', 'cpu'), ('mps', 'mps'), ('cuda:2', 'cuda:2'),
                                        ('hip', 'cuda'), ('rocm', 'cuda')]:
                with self.subTest(requested=requested):
                    self.assertEqual(expected, device_utils.resolve_device(requested))

    def test_auto_resolution_preserves_probe_errors_and_missing_torch_warning(self):
        torch = get_torch_fixture()
        torch.cuda.is_available.side_effect = RuntimeError('synthetic probe failure')
        with patch.dict(sys.modules, {'torch': torch}):
            with self.assertRaisesRegex(RuntimeError, 'synthetic probe failure'):
                device_utils.resolve_device('auto')
        with patch.dict(sys.modules, {'torch': None}), \
             patch.object(device_utils, 'system_has_gpu', return_value=(True, 'Synthetic GPU')), \
             patch('builtins.print') as warning:
            self.assertEqual('cpu', device_utils.resolve_device('auto'))
        self.assertIn('falling back to CPU', warning.call_args.args[0])

    def test_workbench_uses_actual_status_to_clear_false_mps_warning(self):
        unavailable, _ = self.get_status(get_torch_fixture())
        mps, _ = self.get_status(get_torch_fixture(mps=True))
        source = Path(__file__).resolve().parent.parent / 'static/js/app-kishirika-system-stats.js'
        script = r'''const assert=require('assert'),fs=require('fs'),vm=require('vm');
const source=fs.readFileSync(process.argv[1],'utf8'),reports=JSON.parse(process.argv[2]);
const elements={};const el=id=>elements[id]||(elements[id]={style:{},textContent:'',title:'',classList:{values:new Set(),add(v){this.values.add(v);},remove(v){this.values.delete(v);},contains(v){return this.values.has(v);}}});
let report;const c={document:{getElementById:el},checkStaleBuild(){},getIntlUiLocale:()=>"en",console,API:{get:async()=>report}};
(vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]])),c);const start=source.indexOf('function applySystemStatusText(');
vm.runInContext(source.slice(start,source.indexOf('// Format a duration',start)),c);
let finished=false;process.on('beforeExit',()=>assert(finished));
(async()=>{report=reports[0];await c.updateSystemStats();assert.strictEqual(el('sys-gpu-val').textContent,'CPU fallback!');assert(el('sys-gpu').title.includes('re-run install.js'));assert(el('sys-gpu-warning').textContent.includes('using CPU'));assert(el('sys-gpu').classList.contains('text-danger'));
report=reports[1];await c.updateSystemStats();assert.strictEqual(el('sys-gpu-val').textContent,'Unavailable');assert.strictEqual(el('sys-gpu').title,'');assert.strictEqual(el('sys-gpu-warning').textContent,'');assert(!el('sys-gpu').classList.contains('text-danger'));finished=true;
})().catch(error=>{console.error(error);process.exitCode=1;});'''
        result = subprocess.run(['node', '-e', script, str(source), json.dumps([unavailable, mps])],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_device_helper_import_remains_independent_of_optional_torch(self):
        script = """import importlib.abc,sys
class RefuseTorch(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name=='torch' or name.startswith('torch.'):
   raise AssertionError('Device helper imported Torch')
sys.meta_path.insert(0,RefuseTorch())
import device_utils
assert 'torch' not in sys.modules
assert device_utils.get_available_gpu_device(None) is None
"""
        result = subprocess.run([sys.executable, '-c', script],
            cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=20)
        self.assertEqual(0, result.returncode, result.stderr)


class SystemGpuTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.torch = get_torch_fixture(cuda=True)
        self.torch.version = SimpleNamespace(hip=None)
        self.properties = SimpleNamespace(total_memory=16_000_000_000)
        cuda = self.torch.cuda
        cuda.current_device = Mock(return_value=0)
        cuda.memory_allocated = Mock(return_value=4_000_000_000)
        cuda.memory_reserved = Mock(return_value=6_000_000_000)
        cuda.get_device_properties = Mock(return_value=self.properties)
        cuda.get_device_name = Mock(return_value='Synthetic GPU')
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch_family((system, julie_gpu_stats), '_get_torch', return_value=self.torch))
        stack.enter_context(patch.object(julie_gpu_stats, '_gpu_stats_cache', {}))
        self.load = stack.enter_context(patch.object(julie_gpu_stats, 'load_app_config', return_value={}))
        self.rocm = stack.enter_context(patch.object(julie_gpu_stats, 'run_rocm_smi_json', return_value=None))
        self.run = stack.enter_context(patch.object(subprocess, 'run'))

    def test_http_stats_use_selected_uuid_once_even_when_cuda_renumbers_devices(self):
        self.load.return_value = {'tts': {'device': 'cuda:1'}}
        self.properties.uuid = 'fedcba98-7654-3210-aaaa-000000000001'
        self.run.return_value = subprocess.CompletedProcess([], 0, ' 73\r\n')
        app = FastAPI()
        app.include_router(system.router)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='1,0'), \
             patch.object(subprocess, 'CREATE_NO_WINDOW', 0x08000000, create=True), \
             patch.object(system, 'get_runtime_info', return_value={}), TestClient(app) as client:
            first = client.get('/api/system/stats').json()['gpu']
            self.assertEqual(first, client.get('/api/system/stats').json()['gpu'])
        self.assertEqual({'name': 'Synthetic GPU', 'device_index': 1, 'allocated_gb': 4,
                          'reserved_gb': 6, 'total_gb': 16, 'allocated_percent': 25,
                          'utilization_percent': 73}, first)
        self.torch.cuda.get_device_properties.assert_called_once_with(1)
        self.rocm.assert_not_called()
        self.run.assert_called_once()
        args, options = self.run.call_args
        self.assertEqual(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits',
                          '--id=GPU-' + self.properties.uuid], args[0])
        self.assertFalse(options.get('shell', False))
        self.assertEqual(0x08000000, options['creationflags'])
        self.assertEqual(2, options['timeout'])

    @given(value=st.integers(min_value=-200, max_value=300))
    @example(value=0)
    @example(value=100)
    @example(value=101)
    def test_only_valid_single_gpu_percentages_reach_stats(self, value):
        self.run.return_value = subprocess.CompletedProcess([], 0, f'{value}\n')
        with patch.object(julie_gpu_stats, '_gpu_stats_cache', {}):
            gpu = system.get_gpu_stats()
        self.assertEqual(value if 0 <= value <= 100 else None, gpu['utilization_percent'])

    def test_ambiguous_or_failed_nvidia_probe_keeps_memory(self):
        failures = [FileNotFoundError(), subprocess.TimeoutExpired('nvidia-smi', 2),
                    subprocess.CompletedProcess([], 1, '73', 'failed')]
        failures.extend(subprocess.CompletedProcess([], 0, output) for output in
                        ('', '[N/A]', 'N/A', 'busy', '90\n10\n', 'nan', 'inf', '1_0'))
        for failure in failures:
            with self.subTest(failure=failure), patch.object(julie_gpu_stats, '_gpu_stats_cache', {}):
                self.run.side_effect = [failure]
                gpu = system.get_gpu_stats()
                self.assertIsNone(gpu['utilization_percent'])
                self.assertEqual(16, gpu['total_gb'])
                self.assertEqual(4, gpu['allocated_gb'])

    def test_rocm_and_cpu_never_sample_nvidia(self):
        self.torch.version.hip = '6.3'
        self.rocm.return_value = {'card0': {'GPU use (%)': '43'}}
        self.assertEqual(43, system.get_gpu_stats()['utilization_percent'])
        self.rocm.return_value = None
        with patch.object(julie_gpu_stats, '_gpu_stats_cache', {}):
            self.assertIsNone(system.get_gpu_stats()['utilization_percent'])
        self.torch.cuda.is_available.return_value = False
        self.assertIsNone(system.get_gpu_stats())
        self.run.assert_not_called()
