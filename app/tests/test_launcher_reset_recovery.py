"""Real interrupted transactions must be settled before launcher Reset deletes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import book_state_transaction as books


ROOT = Path(__file__).resolve().parents[2]
PYTHON = os.environ.get('AA2_TEST_PYTHON', sys.executable)
ACTIVE = ('annotated_script.json', 'voice_config.json', 'state.json', 'chunks.json')
INTERRUPT = '''import os,sys
from pathlib import Path
import ghislaine_book_exchange
import ghislaine_book_journal
import book_state_transaction as books
import ghislaine_book_transaction_recovery
import ghislaine_book_workspace_cleanup
from tests.test_support import intercept_book_publications
root=Path(sys.argv[1]);boundary=sys.argv[2];point=int(sys.argv[3]);count=0
def stop(*args,**kwargs):
 global count
 result=native(*args,**kwargs);count+=1
 if count==point:os._exit(77)
 return result
def published(target):
 global count
 count+=1
 if count==point:os._exit(77)
def run():
 with books.ensure_book_state(root):
  books.apply_book_state_locked(root,{name:b'new complete artifact' for name in ('annotated_script.json','voice_config.json','state.json','chunks.json')},[])
if boundary=='journal':
 native=ghislaine_book_journal._save_journal;ghislaine_book_workspace_cleanup._save_journal=ghislaine_book_transaction_recovery._save_journal=books._save_journal=stop;run()
elif boundary=='move':
 native=ghislaine_book_exchange._move;ghislaine_book_exchange._move=ghislaine_book_transaction_recovery._move=books._move=stop;run()
else:
 with intercept_book_publications(books,after=published):run()
'''
RESET = r'''const fs=require('node:fs'),path=require('node:path');
const root=process.argv[1],source=process.argv[2],python=process.argv[3];
const steps=require(path.join(source,'reset.js')).run;
const Lifecycle=require(path.join(root,'launcher_lifecycle.js')),helper=new Lifecycle();
const req={parent:{path:path.join(root,'reset.js')}};
const events=[],kernel={which:()=>python,api:{stop:async r=>{events.push('stop:'+path.basename(r.params.uri))}}};
(async()=>{
 let removed=0;
 for(const step of steps){
  if(step.uri!=='launcher_lifecycle.js'){throw new Error('unexpected Reset mutation')}
  const outcome=await helper[step.method](req,()=>{},kernel);events.push(step.method);
  if(step.method==='clear_active_book'){removed=outcome.removed.length}
 }
 if(process.argv[4]==='interrupt'){process.exit(77)}
 console.log(JSON.stringify({removed,events}));
})().catch(error=>{console.error(error);process.exitCode=1});
'''


class LauncherResetRecoveryTests(unittest.TestCase):
    def prepare(self, root):
        (root / 'app').mkdir()
        for source in (ROOT / 'app').glob('*.py'):
            shutil.copyfile(source, root / 'app' / source.name)
        shutil.copyfile(ROOT / 'gpu_stats.py', root / 'gpu_stats.py')
        shutil.copyfile(ROOT / 'launcher_lifecycle.js', root / 'launcher_lifecycle.js')
        for name in ACTIVE:
            (root / name).write_bytes(('old ' + name).encode())
        (root / 'scripts').mkdir()
        (root / 'scripts/saved.json').write_bytes(b'exact reusable saved book')
        (root / 'voice_library.json').write_bytes(b'exact reusable cast')

    def artifacts(self, root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*')
                if p.is_file() and not p.name.endswith('.lock')}

    def uses_exchange(self, root):
        """Whether the book transaction here will publish with v4 exchanges.

        The interrupted boundaries are the ones the protocol actually uses: a
        v4 row is one exchange, a v3 row is a backup move plus a publish move.
        Asking production's own probe keeps v4 covered wherever it is active
        instead of pinning these tests to v3.
        """
        if os.name == 'nt':
            return False
        from source_upload_publication import probe_exchange_support
        descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            return probe_exchange_support(descriptor)
        finally:
            os.close(descriptor)

    def boundaries(self, root):
        if self.uses_exchange(root):
            return [('publish', n) for n in range(1, 5)] + [('journal', 2)]
        return [('move', n) for n in range(1, 9)] + [('journal', 2)]

    def child_environment(self, override=None):
        """Keep the caller's ALEXANDRIA_DATA_DIR out of every fixture child."""
        environment = {key: value for key, value in os.environ.items()
                       if key != 'ALEXANDRIA_DATA_DIR'}
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        if override is not None:
            environment['ALEXANDRIA_DATA_DIR'] = str(override)
        return environment

    def interrupt(self, root, boundary=None, point=None):
        if boundary is None:
            # The fully published, not yet committed row boundary, whichever
            # primitive publishes it.
            boundary, point = self.boundaries(root)[-2]
        result = subprocess.run([PYTHON, '-c', INTERRUPT, str(root), boundary, str(point)],
                                capture_output=True, text=True, timeout=10,
                                env=self.child_environment())
        self.assertEqual(77, result.returncode, result.stdout + result.stderr)
        self.assertTrue((root / books.JOURNAL).is_file())

    def reset(self, root, interrupt=False, override=None):
        return subprocess.run(['node', '-e', RESET, str(root), str(ROOT), PYTHON,
                               'interrupt' if interrupt else 'complete'], capture_output=True,
                              text=True, timeout=20,
                              env=self.child_environment(override))

    def test_every_interrupted_switch_boundary_stays_reset_after_restart(self):
        # The probe only asks which protocol this filesystem publishes with;
        # every subtest then gets its own fresh root on that same filesystem.
        cases = self.boundaries(Path(tempfile.gettempdir()))
        for boundary, point in cases:
            with self.subTest(boundary=boundary, point=point), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.prepare(root)
                self.interrupt(root, boundary, point)
                result = self.reset(root)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(len(ACTIVE), json.loads(result.stdout)['removed'])
                with books.ensure_book_state(root):
                    pass
                self.assertTrue(all(not (root / name).exists() for name in ACTIVE))
                self.assertFalse((root / books.JOURNAL).exists())
                self.assertEqual([], list(root.glob('.book-switch-*')))
                self.assertEqual(b'exact reusable saved book', (root / 'scripts/saved.json').read_bytes())
                self.assertEqual(b'exact reusable cast', (root / 'voice_library.json').read_bytes())

    def test_configured_root_leaves_external_canary_and_install_bytes_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            install, active, external = base / 'install', base / 'active', base / 'external'
            install.mkdir()
            active.mkdir()
            external.mkdir()
            self.prepare(install)
            for name in ACTIVE:
                shutil.copyfile(install / name, active / name)
                (install / name).write_bytes(b'inactive install ' + name.encode())
            (install / 'audiobook.m4b').write_bytes(b'INACTIVE INSTALL M4B')
            canary = external / 'audiobook.m4b'
            canary.write_bytes(b'EXTERNAL CANARY')
            result = self.reset(install, override=active)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(len(ACTIVE), json.loads(result.stdout)['removed'])
            for name in ACTIVE:
                self.assertFalse((active / name).exists())
            self.assertEqual(b'inactive install chunks.json', (install / 'chunks.json').read_bytes())
            self.assertEqual(b'INACTIVE INSTALL M4B', (install / 'audiobook.m4b').read_bytes())
            self.assertEqual(b'EXTERNAL CANARY', canary.read_bytes())
            self.assertEqual(b'exact reusable saved book', (install / 'scripts/saved.json').read_bytes())
            self.assertEqual(b'exact reusable cast', (install / 'voice_library.json').read_bytes())

    def test_invalid_recovery_evidence_refuses_before_any_reset_deletion(self):
        for kind in ('changed replacement', 'missing original', 'malformed journal',
                     'replaced workspace'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.prepare(root)
                self.interrupt(root)
                journal = root / books.JOURNAL
                version = json.loads(journal.read_text())['version']
                if kind == 'changed replacement':
                    # A human edit is the live book under every protocol: the
                    # reset must refuse and delete nothing (#1660).
                    (root / 'annotated_script.json').write_bytes(b'human edit after interruption')
                elif kind == 'missing original':
                    if version == 4:
                        # v4's R9: with the original slot gone and every target
                        # proving the published replacement, recovery finishes
                        # the switch (nothing further can be lost); only v3
                        # refuses this state.
                        continue
                    data = json.loads(journal.read_text())
                    (root / data['workspace'] / 'old-0').unlink()
                elif kind == 'malformed journal':
                    journal.write_text('not valid JSON')
                else:
                    data = json.loads(journal.read_text())
                    workspace = root / data['workspace']
                    # Build the impostor before deleting ours: creating a
                    # directory after the rmtree could reuse the old inode and
                    # this evidence would stop proving "a different object".
                    impostor = root / 'replacement-workspace'
                    impostor.mkdir()
                    (impostor / 'foreign.txt').write_bytes(b'not ours')
                    shutil.rmtree(workspace)
                    os.replace(impostor, workspace)
                before = self.artifacts(root)
                result = self.reset(root)
                self.assertNotEqual(0, result.returncode, result.stdout)
                self.assertEqual(before, self.artifacts(root))

    def test_reset_without_journal_and_reset_interruption_do_not_resurrect_deleted_files(self):
        for interrupt in (False, True):
            with self.subTest(interrupt=interrupt), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.prepare(root)
                if interrupt:
                    self.interrupt(root)
                result = self.reset(root, interrupt=interrupt)
                self.assertEqual(77 if interrupt else 0, result.returncode, result.stderr)
                self.assertFalse((root / 'annotated_script.json').exists())
                with books.ensure_book_state(root):
                    pass
                self.assertFalse((root / 'annotated_script.json').exists())
                self.assertFalse((root / books.JOURNAL).exists())
                self.assertEqual(b'exact reusable saved book', (root / 'scripts/saved.json').read_bytes())
