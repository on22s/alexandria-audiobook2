"""Actual driver admission and first generation under native CPU queue ownership."""
try:
    import fcntl
except ImportError:
    fcntl = None
HAVE_FCNTL = globals().get('fcntl') is not None
import os
from pathlib import Path
import shlex
import subprocess
import time
import unittest
from unittest import mock

from tests import test_stage_gpu_reclamation as reclamation
from tests.test_support import requires_linux_queue_tools

REPO=Path(__file__).resolve().parents[2]
SOURCE=Path(os.environ.get('REFERENCE_SPREAD_SOURCE',str(REPO/'run_chains/reference_spread_20260821.sh')))


@requires_linux_queue_tools
@unittest.skipIf(not HAVE_FCNTL, "POSIX kernel locks (fcntl) are unavailable on this host")
class ReferenceSpreadReclamationTests(unittest.TestCase):
    setUp=reclamation.StageGpuReclamationTests.setUp
    wait_marker=reclamation.StageGpuReclamationTests.wait_marker

    def launch_generation(self,**environment):
        experiments=self.root/'app/experiments';experiments.mkdir(exist_ok=True)
        for name in ('reference_spread.py','reference_spread_compare.py'):(experiments/name).write_text('# CPU fixture prerequisite\n')
        (experiments/'ljspeech_generate.py').write_text('import os,pathlib\npathlib.Path(os.environ["FIXTURE_ROOT"],"dispatched").touch()\n')
        python=self.root/'app/env/bin/python';python.parent.mkdir(parents=True,exist_ok=True)
        if not python.exists():
            import sys
            python.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' "$@"\n');python.chmod(0o755)
        base=self.root/'ab_test_runtime/ljspeech_eval';base.mkdir(parents=True,exist_ok=True);(base/'build.json').write_text('{}');(base/'adapter').mkdir(exist_ok=True)
        source=SOURCE.read_text();prefix=source[:source.index('ARMS=4')]
        prefix=prefix.replace('REPO="$(cd "$(dirname "$0")/.." && pwd)"','REPO='+shlex.quote(str(self.root)))
        a=source.index('    REQUIRE_VRAM_GB=4 run_stage') if '    REQUIRE_VRAM_GB=4 run_stage' in source else source.index('    run_stage "spread_gen_')
        b=source.index('\n    run_stage "spread_score_',a) if '    REQUIRE_VRAM_GB=4 run_stage' not in source else source.index('\n    stage_commit_artifacts',a)
        generation=source[a:b]
        body='''set -uo pipefail
# Original failure probe never signals a host process or sleeps twenty seconds.
fixture_root="$1"
pkill() { touch "$fixture_root/reclaimed"; }
sleep() { :; }
'''+prefix+'''\ni=0
build="$work/build_spread0.json"
STAGE_RESULT[spread_build]=ok
'''+generation+'''\nstage_summary reference_fixture
'''
        return subprocess.Popen(['bash','-c',body,'fixture',str(self.root)],env=dict(self.env,**environment),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)

    def test_held_lease_blocks_cleanup_then_allows_generation(self):
        with open(self.env['GPU_LOCK'],'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);process=self.launch_generation()
            try:
                deadline=time.monotonic()+.3
                while time.monotonic()<deadline:
                    self.assertFalse((self.root/'reclaimed').exists(),'cleanup ran while another job owns GPU lease')
                    self.assertFalse((self.root/'dispatched').exists());time.sleep(.01)
            finally:
                fcntl.flock(lock,fcntl.LOCK_UN);stdout,stderr=process.communicate(timeout=10)
        self.assertEqual(0,process.returncode,stdout+stderr);self.assertTrue((self.root/'reclaimed').exists());self.assertTrue((self.root/'dispatched').exists())

    def test_cleanup_holds_lease_until_shutdown_finishes(self):
        process=self.launch_generation(FIXTURE_BLOCK='1')
        try:
            self.wait_marker('reclaimed', process)
            with open(self.env['GPU_LOCK'],'a') as lock:
                with self.assertRaises(BlockingIOError):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        finally:
            (self.root/'release').touch();stdout,stderr=process.communicate(timeout=10)
        self.assertEqual(0,process.returncode,stdout+stderr)

    def test_original_four_gb_limit_still_rejects_generation_after_cleanup(self):
        process=self.launch_generation(FIXTURE_USED='7516192768',STAGE_VRAM_WAIT='0');stdout,stderr=process.communicate(timeout=10)
        self.assertEqual(1,process.returncode,stdout+stderr);self.assertTrue((self.root/'reclaimed').exists());self.assertFalse((self.root/'dispatched').exists())
        self.assertIn('spread_gen_0 = failed:7',stdout)
        # Refused for memory, not because a selector could not be mapped (#2570).
        self.assertIn('NO_VRAM  spread_gen_0 (1024MiB free, needs 4096MiB)',Path(self.env['GPU_QLOG']).read_text())

    def test_inherited_device_selectors_do_not_reach_the_fake_card(self):
        # #2570: a CPU-only runner's -1 masks made every admission rc=7. Masked,
        # unset and suitable runner selectors must all leave the fixture's one
        # fake card admissible, with its low-memory refusal intact.
        masked=dict.fromkeys(('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'),'-1')
        for name,inherited in (('masked',masked),('unset',{}),('suitable',{'HIP_VISIBLE_DEVICES':'0','ROCR_VISIBLE_DEVICES':'0'})):
            with self.subTest(name),mock.patch.dict(os.environ,inherited):
                for key in set(reclamation.DEVICE_SELECTORS)-set(inherited):os.environ.pop(key,None)
                self.setUp();self.assertFalse(set(reclamation.DEVICE_SELECTORS)&set(self.env))
                process=self.launch_generation(FIXTURE_USED='7516192768',STAGE_VRAM_WAIT='0');stdout,stderr=process.communicate(timeout=10)
                self.assertEqual(1,process.returncode,stdout+stderr);self.assertFalse((self.root/'dispatched').exists())
                self.assertIn('(1024MiB free, needs 4096MiB)',Path(self.env['GPU_QLOG']).read_text())
                process=self.launch_generation();stdout,stderr=process.communicate(timeout=10)
                self.assertEqual(0,process.returncode,stdout+stderr);self.assertTrue((self.root/'dispatched').exists())

    def test_gate_still_refuses_a_selector_the_fake_card_cannot_map(self):
        # Only the fixture's inheritance changed: a selector handed to the real
        # gate on a CPU-only host (no GPU agent to map it to) is still refused.
        rocminfo=self.root/'bin/rocminfo';rocminfo.write_text('#!/bin/sh\nprintf "Agent 1\\n  Uuid: CPU-XX\\n  Device Type: CPU\\n"\n');rocminfo.chmod(0o755)
        process=self.launch_generation(HIP_VISIBLE_DEVICES='-1');stdout,stderr=process.communicate(timeout=10)
        self.assertEqual(1,process.returncode,stdout+stderr);self.assertIn('spread_gen_0 = failed:7',stdout);self.assertFalse((self.root/'dispatched').exists())
        self.assertIn('NO_VRAM  spread_gen_0 (cannot verify selected ROCm card memory)',Path(self.env['GPU_QLOG']).read_text())
