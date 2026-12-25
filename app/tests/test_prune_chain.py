"""Private checkout, real package/Git operations, CPU workers; no inference."""
from archive_utils import validate_zip_members
from tests.test_support import copy_bash_fixture, get_bash_path, run_bash_fixture, write_bash_fixture
from tests.test_support import get_isolated_git_environment
from tests.test_support import requires_linux_queue_tools
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO=Path(__file__).resolve().parents[2]


class PruneChainTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix='prune chain ');self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        for folder in ('run_chains/lib','app/env/bin','app/experiments','tools/voice_lab','lora_models','ab_test_runtime/experiments'):(self.root/folder).mkdir(parents=True)
        for name in ('stage.sh','server_cleanup.sh','queue.sh'):copy_bash_fixture(REPO/'run_chains/lib'/name,self.root/'run_chains/lib'/name)
        source=Path(os.environ.get('PRUNE_CHAIN_SOURCE',str(REPO/'run_chains/prune_retrain_20260913.sh'))).read_text()
        if os.environ.get('PRUNE_ISOLATE_BASELINE'):
            literal=re.search(r'(?m)^MAIN=(["\x27]?)([^$\n]+)\1$',source)
            self.assertIsNotNone(literal, 'baseline must expose its actual MAIN directory')
            source=source.replace(literal.group(2),str(self.root))
            source=source.replace('MAIN='+str(self.root), 'MAIN='+shlex.quote(get_bash_path(self.root)))
        (self.root/'run_chains/prune_retrain_20260913.sh').write_text(source)
        archive=self.root/'source.zip';archive.write_bytes(b'CPU fixture control archive')
        (self.root/'lora_models/manifest.json').write_text(json.dumps([{'id':'voice','zip_source':str(archive)}]))
        self.write('gpu_job.sh','#!/bin/bash\necho "$1" >> "$FIXTURE_ROOT/jobs"\nshift\nexec "$@"\n')
        self.write('app/env/bin/python','#!/bin/sh\nif [ "$1" = - ]; then shift; exec '+shlex.quote(get_bash_path(sys.executable))+' "$FIXTURE_ROOT/read_manifest.py" "$@"; fi\nexec '+shlex.quote(get_bash_path(sys.executable))+' "$@"\n')
        self.write('read_manifest.py', '''import os,pathlib,sys
root=pathlib.Path(os.environ['FIXTURE_ROOT'])
def inspect(event,args):
 if event=='open' and isinstance(args[0],str) and args[0].endswith('lora_models/manifest.json'):
  with (root/'manifest_read').open('a') as f:f.write(args[0]+'\\n')
  if pathlib.Path(args[0]).resolve()!=root/'lora_models/manifest.json':raise PermissionError('refusing another checkout manifest')
sys.addaudithook(inspect)
sys.argv=['-',*sys.argv[1:]]
exec(compile(sys.stdin.read(),'<native chain manifest reader>','exec'))
''')
        self.write('app/experiments/prune_prosodic_clips.py', '''import json,os,pathlib,sys
r=pathlib.Path(os.environ['FIXTURE_ROOT']);args=sys.argv
(r/'prune_args.json').write_text(json.dumps(args))
if os.environ.get('FIXTURE_FAIL')=='prune':raise SystemExit(7)
p=pathlib.Path(args[args.index('--out')+1]);p.mkdir(parents=True,exist_ok=True)
for split in ('train','val'):
 (p/split).mkdir(exist_ok=True);(p/split/'metadata.jsonl').write_text('{}\\n');(p/split/'clip.wav').write_bytes(b'CPU fixture')
(p/'metadata.jsonl').write_text('{}\\n');(p/'prune_report.json').write_text('{}')
''')
        self.write('tools/voice_lab/batch_train_lora.py', '''import os,pathlib,sys
r=pathlib.Path(os.environ['FIXTURE_ROOT']);(r/'trained').touch();a=sys.argv;p=pathlib.Path(a[a.index('--manifest')+1]);p.write_text('[]')
raise SystemExit(8 if os.environ.get('FIXTURE_FAIL')=='train' else 0)
''')
        self.write('app/experiments/library_voice_fidelity.py', '''import os,pathlib,sys
r=pathlib.Path(os.environ['FIXTURE_ROOT']);(r/'scored').touch();a=sys.argv;pathlib.Path(a[a.index('--out')+1]).write_text('{"CPU_fixture":true}')
''')
        for args in (('init','-q','-b','main'),('config','user.name','Fixture'),('config','user.email','fixture@example.com'),('config','core.hooksPath',str(self.root/'no-hooks')),('add','-A'),('commit','-q','-m','base')):subprocess.run(['git','-C',str(self.root),*args],check=True,capture_output=True, env=get_isolated_git_environment())
        self.work=self.root/'ab_test_runtime/prune_retrain_20260913/voice'
        self.env=dict(get_isolated_git_environment(),FIXTURE_ROOT=str(self.root),ADAPTER='voice')
        self.env.pop('PYTHON',None)

    def write(self,name,source):
        p=self.root/name;write_bash_fixture(p, source);p.chmod(0o755)

    def run_chain(self,**env):
        return run_bash_fixture([str(self.root/'run_chains/prune_retrain_20260913.sh')],cwd=self.root.parent,env=dict(self.env,**env),capture_output=True,text=True,timeout=15)

    def make_path_without_zip(self):
        temp = tempfile.TemporaryDirectory(prefix='prune nozip ')
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        for name in ('sh', 'bash', 'env', 'cat', 'cp', 'rm', 'mv', 'mkdir', 'dirname',
                     'basename', 'readlink', 'realpath', 'mktemp', 'date', 'timeout',
                     'git', 'awk', 'grep', 'sed', 'flock', 'sleep', 'ps'):
            target = shutil.which(name)
            link = folder / name
            if target and not link.exists():
                link.symlink_to(target)
        self.assertIsNone(shutil.which('zip', path=str(folder)))
        return str(folder)

    @requires_linux_queue_tools
    def test_selected_checkout_manifest_and_whisper_paths_are_used(self):
        result=self.run_chain();self.assertEqual(0,result.returncode,result.stdout+result.stderr)
        self.assertEqual(str(self.root/'lora_models/manifest.json'),(self.root/'manifest_read').read_text().strip())
        args=json.loads((self.root/'prune_args.json').read_text())
        for key,relative in (('--whisper-cpp-bin','whisper.cpp/build/bin/whisper-cli'),('--whisper-cpp-model','whisper.cpp/models/ggml-base.en.bin')):self.assertEqual(str(self.root/relative),args[args.index(key)+1])
        self.assertTrue((self.root/'trained').exists());self.assertTrue((self.root/'scored').exists())

    @requires_linux_queue_tools
    def test_failed_prune_blocks_packaging_training_and_fidelity(self):
        result=self.run_chain(FIXTURE_FAIL='prune');self.assertEqual(1,result.returncode,result.stdout+result.stderr)
        self.assertFalse((self.work/'zips/source_pruned.zip').exists());self.assertFalse((self.root/'trained').exists());self.assertFalse((self.root/'scored').exists())
        self.assertIn('package_pruned = skipped',result.stdout)

    @requires_linux_queue_tools
    def test_failed_training_does_not_score_even_with_new_partial_manifest(self):
        result=self.run_chain(FIXTURE_FAIL='train');self.assertEqual(1,result.returncode,result.stdout+result.stderr)
        self.assertTrue((self.work/'models/manifest.json').exists());self.assertFalse((self.root/'scored').exists());self.assertIn('fidelity = skipped',result.stdout)

    @requires_linux_queue_tools
    def test_cached_report_without_metadata_fails_package_and_blocks_training(self):
        p=self.work/'pruned';p.mkdir(parents=True);(p/'prune_report.json').write_text('{}')
        result=self.run_chain();self.assertEqual(1,result.returncode,result.stdout+result.stderr)
        self.assertFalse((self.root/'trained').exists());self.assertFalse((self.root/'scored').exists());self.assertIn('package_pruned = failed:',result.stdout)

    def test_invalid_explicit_interpreter_refuses_instead_of_using_live_checkout(self):
        result=self.run_chain(PYTHON=str(self.root/'missing-python'));self.assertEqual(1,result.returncode,result.stdout+result.stderr)
        self.assertIn('configured PYTHON is not executable',result.stderr);self.assertFalse((self.root/'manifest_read').exists())

    @requires_linux_queue_tools
    def test_repeat_preserves_existing_prune_and_package_caches(self):
        first=self.run_chain();self.assertEqual(0,first.returncode,first.stdout+first.stderr)
        paths=[self.root/'prune_args.json',self.work/'zips/source_control.zip',self.work/'zips/source_pruned.zip']
        before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in paths}
        second=self.run_chain();self.assertEqual(0,second.returncode,second.stdout+second.stderr)
        self.assertIn('SKIP prune (cached report)',second.stdout)
        self.assertEqual(before,{p:(p.read_bytes(),p.stat().st_mtime_ns) for p in paths})

    @requires_linux_queue_tools
    def test_control_copy_failure_blocks_training_even_when_pruned_package_succeeds(self):
        folder=self.root/'bin';folder.mkdir()
        self.write('bin/cp','#!/bin/sh\nexit 9\n')
        result=self.run_chain(PATH=str(folder)+os.pathsep+os.environ['PATH'])
        self.assertEqual(1,result.returncode,result.stdout+result.stderr)
        self.assertIn('package_control = failed:9',result.stdout)
        self.assertTrue((self.work/'zips/source_pruned.zip').exists())
        self.assertFalse((self.root/'trained').exists());self.assertFalse((self.root/'scored').exists())

    @requires_linux_queue_tools
    def test_package_pruned_succeeds_without_zip_binary_and_preserves_layout(self):
        nozip_path = self.make_path_without_zip()
        odd_base = "voice 'odd' \"q\" $(touch pwned);echo"
        odd_source = self.root / f'{odd_base}.zip'
        odd_source.write_bytes(b'CPU fixture control archive')
        (self.root / 'lora_models/manifest.json').write_text(
            json.dumps([{'id': 'voice', 'zip_source': str(odd_source)}]))
        external = self.root / 'external_audio'
        (external / 'sub').mkdir(parents=True)
        (external / 'linked.wav').write_bytes(b'linked-audio-bytes')
        (external / 'sub/deep.wav').write_bytes(b'deep-linked-audio-bytes')
        pruned = self.work / 'pruned'
        (pruned / 'train/sub').mkdir(parents=True)
        (pruned / 'train/empty_dir').mkdir(parents=True)
        (pruned / 'val').mkdir(parents=True)
        expected_files = {
            'metadata.jsonl': b'{"root": true}\n',
            'train/z.wav': b'z' * 64,
            'train/a.wav': b'a' * 64,
            'train/metadata.jsonl': b'{"split": "train"}\n',
            'train/sub/nested.wav': b'nested-audio-bytes',
            'val/clip.wav': b'val-audio-bytes',
            'val/metadata.jsonl': b'{"split": "val"}\n',
        }
        for rel, data in expected_files.items():
            (pruned / rel).write_bytes(data)
        os.utime(pruned / 'train/a.wav', (0, 0))
        (pruned / 'train/linked.wav').symlink_to(external / 'linked.wav')
        (pruned / 'train/linked_sub').symlink_to(external / 'sub')
        expected_files['train/linked.wav'] = b'linked-audio-bytes'
        expected_files['train/linked_sub/deep.wav'] = b'deep-linked-audio-bytes'
        (pruned / 'prune_report.json').write_text('{}')
        (pruned / 'extra.txt').write_text('not packaged')
        zips_dir = self.work / 'zips'
        zips_dir.mkdir(parents=True, exist_ok=True)
        pruned_zip = zips_dir / f'{odd_base}_pruned.zip'
        pruned_zip.write_bytes(b'')

        result = self.run_chain(PATH=nozip_path)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertTrue((self.root / 'trained').exists())
        self.assertTrue((self.root / 'scored').exists())
        self.assertFalse((self.root / 'pwned').exists())
        self.assertFalse((self.root.parent / 'pwned').exists())
        self.assertTrue(pruned_zip.is_file() and pruned_zip.stat().st_size > 0)
        self.assertEqual([], [p.name for p in zips_dir.iterdir() if p.name.endswith('.tmp')])

        expected_names = [
            'metadata.jsonl',
            'train/',
            'train/a.wav',
            'train/linked.wav',
            'train/metadata.jsonl',
            'train/z.wav',
            'train/empty_dir/',
            'train/linked_sub/',
            'train/linked_sub/deep.wav',
            'train/sub/',
            'train/sub/nested.wav',
            'val/',
            'val/clip.wav',
            'val/metadata.jsonl',
        ]
        with zipfile.ZipFile(pruned_zip, 'r') as zf:
            self.assertIsNone(zf.testzip())
            self.assertEqual(expected_names, zf.namelist())
            self.assertEqual((1980, 1, 1, 0, 0, 0), zf.getinfo('train/a.wav').date_time)
            for info in zf.infolist():
                self.assertFalse(info.filename.startswith('/'))
                self.assertNotIn('..', info.filename.split('/'))
                if info.is_dir():
                    self.assertEqual(0, info.file_size)
                else:
                    self.assertEqual(zipfile.ZIP_DEFLATED, info.compress_type)
                    self.assertEqual(expected_files[info.filename], zf.read(info.filename))
            with tempfile.TemporaryDirectory(prefix='prune extract ') as out_dir:
                validate_zip_members(zf, out_dir)
                zf.extractall(out_dir)
                extracted = Path(out_dir)
                self.assertTrue((extracted / 'train/empty_dir').is_dir())
                for rel, data in expected_files.items():
                    self.assertEqual(data, (extracted / rel).read_bytes())

        with self.subTest(case='long_destination_filename_succeeds'):
            shutil.rmtree(self.work)
            long_base = 'a' * 239
            long_source = self.root / f'{long_base}.zip'
            long_source.write_bytes(b'CPU fixture control archive')
            (self.root / 'lora_models/manifest.json').write_text(
                json.dumps([{'id': 'voice', 'zip_source': str(long_source)}]))
            pruned = self.work / 'pruned'
            (pruned / 'train').mkdir(parents=True)
            (pruned / 'val').mkdir(parents=True)
            (pruned / 'prune_report.json').write_text('{}')
            (pruned / 'metadata.jsonl').write_text('{}\n')
            (pruned / 'train/clip.wav').write_bytes(b'train')
            (pruned / 'val/clip.wav').write_bytes(b'val')

            result = self.run_chain(PATH=nozip_path)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            long_dst = self.work / f'zips/{long_base}_pruned.zip'
            self.assertTrue(long_dst.is_file() and zipfile.is_zipfile(long_dst))
            self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])

    @requires_linux_queue_tools
    def test_package_pruned_fails_on_missing_inputs_without_zip_or_partial_archive(self):
        nozip_path = self.make_path_without_zip()
        log_path = self.root / 'ab_test_runtime/logs/prune_retrain_20260913/package_pruned.log'
        for missing_input in ('metadata.jsonl', 'train', 'val'):
            with self.subTest(missing_input=missing_input):
                if self.work.exists():
                    shutil.rmtree(self.work)
                for marker in (self.root / 'trained', self.root / 'scored'):
                    if marker.exists():
                        marker.unlink()
                pruned = self.work / 'pruned'
                pruned.mkdir(parents=True)
                (pruned / 'prune_report.json').write_text('{}')
                if missing_input != 'metadata.jsonl':
                    (pruned / 'metadata.jsonl').write_text('{}\n')
                if missing_input != 'train':
                    (pruned / 'train').mkdir()
                    (pruned / 'train/clip.wav').write_bytes(b'train')
                if missing_input != 'val':
                    (pruned / 'val').mkdir()
                    (pruned / 'val/clip.wav').write_bytes(b'val')

                result = self.run_chain(PATH=nozip_path)
                self.assertEqual(1, result.returncode, result.stdout + result.stderr)
                self.assertIn('package_pruned = failed:1', result.stdout)
                self.assertFalse((self.work / 'zips/source_pruned.zip').exists())
                self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])
                self.assertFalse((self.root / 'trained').exists())
                self.assertFalse((self.root / 'scored').exists())
                stage_log = log_path.read_text()
                self.assertIn('missing archive inputs:', stage_log)
                self.assertIn(missing_input, stage_log)

        with self.subTest(case='broken_symlink_cleans_temp_file'):
            shutil.rmtree(self.work)
            pruned = self.work / 'pruned'
            (pruned / 'train').mkdir(parents=True)
            (pruned / 'val').mkdir(parents=True)
            (pruned / 'prune_report.json').write_text('{}')
            (pruned / 'metadata.jsonl').write_text('{}\n')
            (pruned / 'train/broken.wav').symlink_to(pruned / 'does_not_exist.wav')
            (pruned / 'val/clip.wav').write_bytes(b'val')

            result = self.run_chain(PATH=nozip_path)
            self.assertEqual(1, result.returncode, result.stdout + result.stderr)
            self.assertIn('package_pruned = failed:1', result.stdout)
            self.assertFalse((self.work / 'zips/source_pruned.zip').exists())
            self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])
            self.assertIn('unsupported archive input:', log_path.read_text())

        with self.subTest(case='symlink_loop_cleans_temp_file'):
            shutil.rmtree(self.work)
            pruned = self.work / 'pruned'
            (pruned / 'train').mkdir(parents=True)
            (pruned / 'val').mkdir(parents=True)
            (pruned / 'prune_report.json').write_text('{}')
            (pruned / 'metadata.jsonl').write_text('{}\n')
            (pruned / 'train/loop').symlink_to(pruned / 'train')
            (pruned / 'val/clip.wav').write_bytes(b'val')

            result = self.run_chain(PATH=nozip_path)
            self.assertEqual(1, result.returncode, result.stdout + result.stderr)
            self.assertIn('package_pruned = failed:1', result.stdout)
            self.assertFalse((self.work / 'zips/source_pruned.zip').exists())
            self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])
            self.assertIn('symlink loop in archive input:', log_path.read_text())

        with self.subTest(case='directory_destination_refused_without_temp_file'):
            shutil.rmtree(self.work)
            pruned = self.work / 'pruned'
            (pruned / 'train').mkdir(parents=True)
            (pruned / 'val').mkdir(parents=True)
            (pruned / 'prune_report.json').write_text('{}')
            (pruned / 'metadata.jsonl').write_text('{}\n')
            (pruned / 'train/clip.wav').write_bytes(b'train')
            (pruned / 'val/clip.wav').write_bytes(b'val')
            dst_dir = self.work / 'zips/source_pruned.zip'
            dst_dir.mkdir(parents=True)
            sentinel = dst_dir / 'keep.txt'
            sentinel.write_text('keep')

            result = self.run_chain(PATH=nozip_path)
            self.assertEqual(1, result.returncode, result.stdout + result.stderr)
            self.assertIn('package_pruned = failed:1', result.stdout)
            self.assertEqual('keep', sentinel.read_text())
            self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])
            self.assertIn('destination archive path is a directory:', log_path.read_text())

        with self.subTest(case='top_level_fifo_refused'):
            shutil.rmtree(self.work)
            pruned = self.work / 'pruned'
            (pruned / 'train').mkdir(parents=True)
            (pruned / 'val').mkdir(parents=True)
            (pruned / 'prune_report.json').write_text('{}')
            os.mkfifo(pruned / 'metadata.jsonl')
            (pruned / 'train/clip.wav').write_bytes(b'train')
            (pruned / 'val/clip.wav').write_bytes(b'val')

            result = self.run_chain(PATH=nozip_path)
            self.assertEqual(1, result.returncode, result.stdout + result.stderr)
            self.assertIn('package_pruned = failed:1', result.stdout)
            self.assertFalse((self.work / 'zips/source_pruned.zip').exists())
            self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])
            self.assertIn('unsupported archive input:', log_path.read_text())

        with self.subTest(case='unreadable_subdir_fails_and_cleans_temp_file'):
            shutil.rmtree(self.work)
            pruned = self.work / 'pruned'
            locked = pruned / 'train/locked_sub'
            locked.mkdir(parents=True)
            (locked / 'secret.wav').write_bytes(b'secret')
            (pruned / 'val').mkdir(parents=True)
            (pruned / 'prune_report.json').write_text('{}')
            (pruned / 'metadata.jsonl').write_text('{}\n')
            (pruned / 'val/clip.wav').write_bytes(b'val')
            locked.chmod(0o000)
            unreadable = False
            try:
                try:
                    os.listdir(locked)
                except PermissionError:
                    unreadable = True
                if unreadable:
                    result = self.run_chain(PATH=nozip_path)
            finally:
                locked.chmod(0o755)
            if unreadable:
                self.assertEqual(1, result.returncode, result.stdout + result.stderr)
                self.assertIn('package_pruned = failed:1', result.stdout)
                self.assertFalse((self.work / 'zips/source_pruned.zip').exists())
                self.assertEqual([], [p.name for p in (self.work / 'zips').iterdir() if p.name.endswith('.tmp')])
                self.assertIn('PermissionError', log_path.read_text())
