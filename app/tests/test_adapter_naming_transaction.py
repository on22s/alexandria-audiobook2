"""Native naming transactions: complete artifacts, hard exits and failure admission."""
import contextlib
import errno
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import adapter_naming_transaction as naming_tx
from adapter_publication import (NAMING_PUBLICATION_JOURNAL, CLI_PUBLICATION_JOURNAL,
                                 get_adapter_checkpoint_generation_journal)
from validation_reporting import get_text_fingerprint
from adapter_naming_transaction import _apply_adapter_changes_locked, apply_adapter_naming_locked, lock_adapter_naming, recover_adapter_naming_locked
from tests.test_support import (use_private_cpu_fixture_lock, write_test_adapter,
                                can_symlink, get_fixture_process_context,
                                start_adapter_fixture_process)
from tests.test_support import HANG_SECONDS
import pursena_lora_catalog
import pursena_lora_review
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family

_SYMLINK_SKIP_REASON = 'symlink creation not permitted (WinError 1314 / host refusal)'

SCRIPT = Path(__file__).resolve().parents[2] / 'tools/voice_lab/name_voices.py'
subject_path = os.environ.get('NAMING_BASELINE_FILE') or str(SCRIPT)
spec = importlib.util.spec_from_file_location('naming_subject', subject_path)
subject = importlib.util.module_from_spec(spec); spec.loader.exec_module(subject)


def _files(root):
    files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    # A released Windows byte-range lease leaves one NUL byte in the lock sidecar;
    # POSIX leaves it empty. Neither is user-data mutation.
    lock = 'manifest.json.lock'
    if files.get(lock) == b'\x00':
        files[lock] = b''
    return files


def _invoke(models, *args):
    with patch.object(sys, 'argv', ['name_voices.py', '--models-dir', str(models),
                                     '--manifest', str(models/'manifest.json'), *args]):
        return subject.main()


def _crash_apply(models, point):
    rename, replace = os.rename, os.replace
    def moved(source, target):
        result = rename(source, target)
        target = Path(target)
        if ((point == 'collect' and target.parent.name == 'adapters' and target.name == '0')
                or (point == 'first' and target.name.startswith('warm_'))
                or (point == 'second' and target.name.startswith('silky_'))):
            os._exit(71)
        return result
    def replaced(source, target):
        result = replace(source, target)
        target = Path(target)
        reached = (point == 'manifest' and target == models/'manifest.json') or (point == 'aliases' and target == models/'adapter_id_aliases.json')
        if target.name == NAMING_PUBLICATION_JOURNAL:
            reached = reached or (point in ('publish', 'committed') and json.loads(target.read_text())['phase'] == point)
        if reached:
            os._exit(71)
        return result
    with patch('os.rename', side_effect=moved), patch('os.replace', side_effect=replaced):
        os._exit(_invoke(models, '--apply'))


def _crash_cycle(models):
    """Spawn-safe worker: interrupt a cyclic publication at the raw_b rename."""
    models = Path(models)
    rename = os.rename
    def crash(source, target):
        result = rename(source, target)
        if Path(target) == models / 'raw_b':
            os._exit(72)
        return result
    rows = json.loads((models / 'manifest.json').read_text())
    changes = [{'old': 'raw_a', 'new': 'raw_b'}, {'old': 'raw_b', 'new': 'raw_a'}]
    with lock_adapter_naming(str(models), str(models / 'manifest.json')), patch('os.rename', side_effect=crash):
        _apply_adapter_changes_locked(str(models), str(models / 'manifest.json'), rows, changes)


def _crash_recovery(models, point):
    """Spawn-safe worker: interrupt recovery in gather/restore/manifest/terminal/cleanup."""
    models = Path(models)
    rename, replace, rmtree = os.rename, os.replace, shutil.rmtree
    def moved(source, target):
        result = rename(source, target); dst = Path(target)
        if ((point == 'gather' and dst.parent.name == 'adapters' and dst.name == '0')
                or (point == 'restore' and dst == models / 'raw_a')):
            os._exit(73)
        return result
    def replaced(source, target):
        result = replace(source, target); dst = Path(target)
        if point == 'manifest' and dst == models / 'manifest.json':
            os._exit(73)
        if (point == 'terminal' and dst.name == NAMING_PUBLICATION_JOURNAL
                and json.loads(dst.read_text())['phase'] == 'recovered'):
            os._exit(73)
        return result
    def cleaned(target, *args, **kwargs):
        result = rmtree(target, *args, **kwargs)
        if point == 'cleanup' and Path(target).name.startswith('.naming-'):
            os._exit(73)
        return result
    with patch('os.rename', side_effect=moved), patch('os.replace', side_effect=replaced), patch('shutil.rmtree', side_effect=cleaned):
        _invoke(models, '--recover')


class NamingTransactionTests(unittest.TestCase):
    def test_verify_fingerprints_full_profile_and_keeps_mismatch_count(self):
        profile = 'Secretword Zq7Private ' + 'synthetic prose ' * 8
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, 'Zq7Private')
            models.mkdir()
            manifest = models / 'manifest.json'
            manifest.write_text(json.dumps([{'id': 'stable', 'voice_profile': profile}]))
            before = manifest.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(1, _invoke(models, '--verify'))
            self.assertEqual(before, manifest.read_bytes())
            self.assertIn('1 mismatch', out.getvalue())
            self.assertIn(get_text_fingerprint(profile), out.getvalue())
            self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())
            self.assertNotIn('secretword', (out.getvalue() + err.getvalue()).lower())

    def test_naming_refusal_and_missing_manifest_hide_private_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, 'Zq7Private')
            models.mkdir()
            manifest = models / 'manifest.json'
            for missing in (True, False):
                with self.subTest(missing=missing), contextlib.redirect_stdout(io.StringIO()) as out, \
                     contextlib.redirect_stderr(io.StringIO()) as err:
                    if not missing:
                        manifest.write_text(json.dumps([{'id': 'Zq7Private/invalid'}]))
                    self.assertEqual(1, _invoke(models, '--apply'))
                    if missing:
                        self.assertIn('manifest not found: manifest.json', out.getvalue())
                    else:
                        self.assertIn("unsafe adapter name: 'invalid'", err.getvalue())
                    self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())
            manifest.write_text('[]')
            checkpoint = get_adapter_checkpoint_generation_journal(models / 'zq7voice')
            for journal, command in [
                    (CLI_PUBLICATION_JOURNAL, 'promote_adapters.py --recover'),
                    (checkpoint.name, 'adapter_checkpoint_transaction.py --recover-output'),
                    (NAMING_PUBLICATION_JOURNAL, 'name_voices.py --recover with the same --manifest and --models-dir')]:
                with self.subTest(journal=journal), contextlib.redirect_stdout(io.StringIO()) as out, \
                     contextlib.redirect_stderr(io.StringIO()) as err:
                    (models / journal).write_text(json.dumps({'adapter': 'zq7voice'}))
                    self.assertEqual(1, _invoke(models))
                    (models / journal).unlink()
                    self.assertIn('publication recovery is required: run ' + command, err.getvalue())
                    if journal == checkpoint.name:
                        self.assertIn("--recover-output 'zq7voice'", err.getvalue())
                    self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())

    def fixture(self, root):
        models = root/'models'; models.mkdir()
        rows = [{'id':'raw_a', 'dataset_id':'raw_a', 'name':'raw_a', 'voice_profile':'Warm baritone in his 30s; best for fantasy.', 'extra':{'keep':[1]}},
                {'id':'raw_b', 'dataset_id':'raw_b', 'name':'raw_b', 'voice_profile':'Silky soprano in her 20s; best for anime.', 'extra':{'keep':[2]}},
                {'id':'stable', 'name':'Stable', 'keep':9}]
        for index, row in enumerate(rows):
            write_test_adapter(models/row['id'], value=index+1)
            (models/row['id']/'ref_sample.wav').write_bytes(b'reference:'+row['id'].encode())
            (models/row['id']/'keep').mkdir()
            (models/row['id']/'keep'/'probe.txt').write_text('owned:'+row['id'])
        manifest = models/'manifest.json'; manifest.write_bytes(json.dumps(rows, ensure_ascii=False).encode()+b'\n')
        (models/'manifest.json.bak').write_bytes(b'previous rollback evidence\n')
        return models, rows

    def assert_clean(self, models):
        self.assertFalse((models/NAMING_PUBLICATION_JOURNAL).exists())
        self.assertEqual([], list(models.glob('.naming-*')))
        with lock_adapter_naming(str(models), str(models/'manifest.json')):
            pass

    def child_crash(self, models, point):
        child = start_adapter_fixture_process(_crash_apply, models, point)
        child.join(HANG_SECONDS)
        if child.is_alive():
            child.kill(); child.join(5); self.fail('Naming crash fixture hung')
        self.assertEqual(71, child.exitcode)

    def test_alias_registry_publication_crash_recovers_original_identity_and_all_bytes(self):
        from voice_manifest import get_resolved_adapter_path
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp))
            (models/'adapter_id_aliases.json').write_text(json.dumps({'version':1,'aliases':{'ancient':'raw_a'}}))
            before=_files(models)
            self.child_crash(models,'aliases')
            self.assertEqual(0,_invoke(models,'--recover'))
            self.assertEqual({**before,'manifest.json.lock':b''},_files(models))
            self.assertEqual(str(models/'raw_a'),get_resolved_adapter_path(str(models/'ancient')))
            self.assertEqual(0,_invoke(models,'--apply'))
            self.assertNotEqual(str(models/'raw_a'),get_resolved_adapter_path(str(models/'ancient')))
            self.assert_clean(models)

    def test_late_rename_failure_restores_all_directories_manifest_and_old_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, _rows = self.fixture(Path(tmp)); before = _files(models)
            rename = os.rename
            def fail_second(source, target):
                if Path(target).name.startswith('silky_'):
                    raise OSError('later rename failed')
                return rename(source, target)
            with patch('os.rename', side_effect=fail_second):
                self.assertEqual(1, _invoke(models, '--apply'))
            self.assertEqual({**before, 'manifest.json.lock':b''}, _files(models))
            self.assert_clean(models)

    def test_crash_each_apply_phase_then_fresh_cli_recover(self):
        for point in ('collect', 'publish', 'first', 'second', 'manifest', 'committed'):
            with self.subTest(point=point), tempfile.TemporaryDirectory() as tmp:
                models, rows = self.fixture(Path(tmp)); before = _files(models)
                bundles = {r['id']:_files(models/r['id']) for r in rows}
                self.child_crash(models, point)
                self.assertTrue((models/NAMING_PUBLICATION_JOURNAL).is_file())
                for _ in range(2):
                    result = subprocess.run([sys.executable, str(SCRIPT), '--manifest',str(models/'manifest.json'),
                                             '--models-dir',str(models),'--recover'], capture_output=True, text=True,
                                             encoding='utf-8', errors='replace', timeout=10)
                    self.assertEqual(0, result.returncode, result.stderr)
                if point == 'committed':
                    named = json.loads((models/'manifest.json').read_text())
                    for old, new in zip(rows, named):
                        self.assertEqual(bundles[old['id']], _files(models/new['id']))
                        if old['id'] != 'stable':
                            self.assertEqual(new['id'], new['name'])
                            self.assertEqual(old['dataset_id'], new['dataset_id'])
                    self.assertEqual(before['manifest.json'], (models/'manifest.json.bak').read_bytes())
                    archives=list(models.glob('manifest.json.bak.*'))
                    self.assertEqual(1, len(archives)); self.assertEqual(before['manifest.json.bak'], archives[0].read_bytes())
                else:
                    self.assertEqual({**before,'manifest.json.lock':b''}, _files(models))
                self.assert_clean(models)

    def test_missing_source_and_occupied_target_refuse_before_any_rename(self):
        for kind in ('missing', 'occupied'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                models, rows = self.fixture(Path(tmp))
                if kind == 'missing':
                    shutil.rmtree(models/'raw_b')
                else:
                    slug=subject.derive_base_slug(rows[1]['voice_profile'])
                    (models/slug).mkdir();(models/slug/'unrelated').write_text('keep')
                before=_files(models)
                self.assertEqual(1, _invoke(models,'--apply'))
                self.assertEqual({**before,'manifest.json.lock':b''},_files(models))
                self.assert_clean(models)

    def test_unsafe_and_symlinked_source_ids_never_move_external_data(self):
        for kind in ('parent','absolute','symlink'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                if kind == 'symlink' and not can_symlink():
                    self.skipTest(_SYMLINK_SKIP_REASON)
                root=Path(tmp);models,_rows=self.fixture(root)
                outside=root/'outside';outside.mkdir();(outside/'keep').write_text('external')
                source_id='../outside' if kind=='parent' else str(outside) if kind=='absolute' else 'alias'
                if kind=='symlink':os.symlink(outside,models/'alias',target_is_directory=True)
                (models/'manifest.json').write_text(json.dumps([{'id':source_id,'dataset_id':source_id,'voice_profile':'Warm baritone in his 30s.'}]))
                before=_files(models);external=_files(outside)
                self.assertEqual(1,_invoke(models,'--apply'))
                self.assertEqual(external,_files(outside));self.assertEqual({**before,'manifest.json.lock':b''},_files(models))
                if kind=='symlink':self.assertTrue((models/'alias').is_symlink())
                self.assert_clean(models)

    def test_dry_run_and_verify_refuse_pending_transaction_without_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));self.child_crash(models,'first')
            before=_files(models)
            self.assertEqual(1,_invoke(models));self.assertEqual(before,_files(models))
            self.assertEqual(1,_invoke(models,'--verify'));self.assertEqual(before,_files(models))
            self.assertEqual(0,_invoke(models,'--recover'));self.assert_clean(models)

    def test_cyclic_name_exchange_commits_complete_original_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));before={n:_files(models/n) for n in ('raw_a','raw_b')}
            manifest_path=models/'manifest.json';rows=json.loads(manifest_path.read_text())
            for row in rows:
                if row['id']=='raw_a':row['id']='raw_b';row['name']='raw_b'
                elif row['id']=='raw_b':row['id']='raw_a';row['name']='raw_a'
            with lock_adapter_naming(str(models),str(manifest_path)):
                _apply_adapter_changes_locked(str(models),str(manifest_path),rows,[{'old':'raw_a','new':'raw_b'},{'old':'raw_b','new':'raw_a'}])
            self.assertEqual(before['raw_a'],_files(models/'raw_b'))
            self.assertEqual(before['raw_b'],_files(models/'raw_a'))
            self.assert_clean(models)

    def test_interrupted_cyclic_publication_restores_without_confusing_bundle_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));before=_files(models)
            child=start_adapter_fixture_process(_crash_cycle,models);child.join(10)
            if child.is_alive():child.kill();child.join(5);self.fail('Cycle fixture hung')
            self.assertEqual(72,child.exitcode)
            self.assertEqual(0,_invoke(models,'--recover'))
            self.assertEqual({**before,'manifest.json.lock':b''},_files(models));self.assert_clean(models)

    def test_naming_benchmark_executes_actual_stage_and_preserves_existing_contract(self):
        from naming_benchmark import execute_payload
        with tempfile.TemporaryDirectory() as tmp:
            _models,rows=self.fixture(Path(tmp))
            result=execute_payload({'python':sys.executable,'script':str(SCRIPT),'fixture':{'entries':rows[:2]}})
            self.assertEqual('passed',result['status']);self.assertEqual(sorted(result['named_ids']),result['adapter_dirs'])
            self.assertTrue(result['backup_created'])

    def test_manifest_write_failure_rolls_back_all_renames_and_previous_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));before=_files(models)
            replace=os.replace;failed=False
            def fail_once(source,target):
                nonlocal failed
                if Path(target)==models/'manifest.json' and not failed:
                    failed=True;raise OSError('manifest publication failed')
                return replace(source,target)
            with patch('os.replace',side_effect=fail_once):
                self.assertEqual(1,_invoke(models,'--apply'))
            self.assertTrue(failed)
            self.assertEqual({**before,'manifest.json.lock':b''},_files(models));self.assert_clean(models)

    def test_recovery_survives_more_hard_exits_in_gather_restore_metadata_and_cleanup(self):
        for point in ('gather','restore','manifest','terminal','cleanup'):
            with self.subTest(point=point),tempfile.TemporaryDirectory() as tmp:
                models,_rows=self.fixture(Path(tmp));before=_files(models)
                self.child_crash(models,'second')
                child=start_adapter_fixture_process(_crash_recovery,models,point);child.join(10)
                if child.is_alive():child.kill();child.join(5);self.fail('Recovery interruption fixture hung')
                self.assertEqual(73,child.exitcode)
                self.assertEqual(0,_invoke(models,'--recover'));self.assertEqual(0,_invoke(models,'--recover'))
                self.assertEqual({**before,'manifest.json.lock':b''},_files(models));self.assert_clean(models)

    def test_corrupt_snapshot_refuses_before_any_recovery_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));self.child_crash(models,'first')
            journal=json.loads((models/NAMING_PUBLICATION_JOURNAL).read_text())
            snapshot=models/journal['workspace']/'manifest.before'
            original=snapshot.read_bytes();snapshot.write_bytes(b'corrupt');before=_files(models)
            self.assertEqual(1,_invoke(models,'--recover'));self.assertEqual(before,_files(models))
            snapshot.write_bytes(original);self.assertEqual(0,_invoke(models,'--recover'));self.assert_clean(models)

    def test_pending_naming_blocks_promotion_and_actual_http_writer(self):
        import copy
        import core
        import promote_adapters
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import lora
        with use_private_cpu_fixture_lock(), tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));self.child_crash(models,'first');before=_files(models)
            with patch.object(promote_adapters,'MODELS',str(models)):
                for action in (lambda:promote_adapters.promote(['raw_a'],'stamp',False),lambda:promote_adapters.rollback('stamp'),promote_adapters.recover_publication):
                    with self.assertRaisesRegex(ValueError,'naming recovery'):
                        action()
            state=copy.deepcopy(core.process_state)
            for entry in state.values():entry['running']=False
            app=FastAPI();app.include_router(lora.router)
            with patch.object(core,'DATA_DIR',tmp),patch.object(core,'process_state',state),patch.object(lora,'process_state',state),patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving),'LORA_MODELS_DIR',str(models)),patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving),'LORA_MODELS_MANIFEST',str(models/'manifest.json')),TestClient(app) as client:
                response=client.post('/api/lora/models/raw_b/promote')
                self.assertEqual(409,response.status_code,response.text)
                self.assertIn('name_voices.py --recover',response.json()['detail'])
                self.assertFalse(state['lora_training']['running'])
            self.assertEqual(before,_files(models));self.assertEqual(0,_invoke(models,'--recover'));self.assert_clean(models)

    def test_root_manifest_lock_admits_no_plan_reads_until_other_writer_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp))
            # This case measures the parent's lock blocking a child that already
            # inherited the synchronization Event, so it is genuinely fork-bound.
            context=get_fixture_process_context(require_fork=True)
            entered=context.Event()
            def run():
                read=subject.get_voice_manifest
                def observed(path):entered.set();return read(path)
                with patch.object(subject,'get_voice_manifest',side_effect=observed):
                    os._exit(_invoke(models,'--apply'))
            child=None
            try:
                with lock_adapter_naming(str(models),str(models/'manifest.json')):
                    child=context.Process(target=run);child.start()
                    self.assertFalse(entered.wait(0.15));self.assertTrue(child.is_alive())
                child.join(10);self.assertEqual(0,child.exitcode);self.assertTrue(entered.is_set())
            finally:
                if child is not None:
                    if child.is_alive():child.kill()
                    child.join(5)
            self.assert_clean(models)

    def test_apply_recovers_interruption_before_computing_fresh_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,rows=self.fixture(Path(tmp));bundles={r['id']:_files(models/r['id']) for r in rows}
            self.child_crash(models,'manifest')
            self.assertEqual(0,_invoke(models,'--apply'))
            named=json.loads((models/'manifest.json').read_text())
            for original,current in zip(rows,named):
                self.assertEqual(bundles[original['id']],_files(models/current['id']))
            self.assert_clean(models)

    def test_naming_refuses_pending_promotion_without_modifying_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp));(models/CLI_PUBLICATION_JOURNAL).write_text('{broken')
            with lock_adapter_naming(str(models),str(models/'manifest.json')):pass
            before=_files(models)
            self.assertEqual(1,_invoke(models,'--apply'));self.assertEqual(1,_invoke(models,'--recover'))
            self.assertEqual(before,_files(models));self.assertFalse((models/NAMING_PUBLICATION_JOURNAL).exists())

    def test_stage_runs_without_site_packages_or_ml_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            models,_rows=self.fixture(Path(tmp))
            result=subprocess.run([sys.executable,'-S',str(SCRIPT),'--manifest',str(models/'manifest.json'),
                                   '--models-dir',str(models),'--apply'],capture_output=True,text=True,
                                   encoding='utf-8',errors='replace',timeout=10)
            self.assertEqual(0,result.returncode,result.stderr)
            self.assertTrue((models/'manifest.json.bak').is_file())
            self.assertEqual(3,len(json.loads((models/'manifest.json').read_text())))
            self.assert_clean(models)


def _run_without_fifo_hang(action, fifo_path, timeout=2.0):
    outcome = {}

    def worker():
        try:
            outcome["value"] = action()
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            outcome["exc"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        try:
            unblock_fd = os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK)
            os.close(unblock_fd)
        except OSError:
            pass
        thread.join(timeout=1.0)
        return True, outcome
    return False, outcome


def _make_deep_nested_list(depth, leaf=0):
    current = leaf
    for _ in range(depth):
        current = [current]
    return current


def _make_deep_json_text(depth):
    return ("[" * depth) + "0" + ("]" * depth)


class NamingTransactionSafetyTests(unittest.TestCase):
    """Regression tests for #4181: bounded no-follow reads, depth safety, and allow_nan=False."""

    def _setup_models(self, root, *, with_backup=True, with_aliases=False):
        models = root / "models"
        models.mkdir()
        write_test_adapter(models / "a1", value=1)
        write_test_adapter(models / "other", value=2)
        manifest = models / "manifest.json"
        rows = [{"id": "a1", "loss": 0.5}, {"id": "other", "loss": 0.2}]
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        if with_backup:
            (models / "manifest.json.bak").write_bytes(b"original-backup\n")
        if with_aliases:
            (models / naming_tx.ADAPTER_ID_ALIASES_FILE).write_text(
                json.dumps({"version": 1, "aliases": {"legacy_a1": "a1"}}),
                encoding="utf-8",
            )
        return models, manifest

    def _write_pending_recovery(self, models, manifest, *, phase="collect", with_history=False):
        workspace = models / ".naming-abc"
        (workspace / "adapters").mkdir(parents=True)
        manifest_bytes = manifest.read_bytes()
        backup_path = models / "manifest.json.bak"
        backup_bytes = backup_path.read_bytes() if backup_path.exists() else b""
        (workspace / "manifest.before").write_bytes(manifest_bytes)
        (workspace / "backup.before").write_bytes(backup_bytes)
        if with_history:
            (models / "manifest.json.bak.naming-abc").write_bytes(backup_bytes)
        journal = {
            "version": 1,
            "phase": phase,
            "workspace": ".naming-abc",
            "manifest_path": os.path.abspath(str(manifest)),
            "pairs": [{
                "old": "a1",
                "new": "a2",
                "sha256": naming_tx.get_adapter_bundle_sha256(str(models / "a1")),
            }],
            "manifest": {
                "present": True,
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "mode": stat.S_IMODE(manifest.stat().st_mode),
            },
            "backup": {
                "present": backup_path.exists(),
                "sha256": hashlib.sha256(backup_bytes).hexdigest(),
                "mode": stat.S_IMODE(backup_path.stat().st_mode) if backup_path.exists() else None,
            },
        }
        journal_path = models / NAMING_PUBLICATION_JOURNAL
        journal_path.write_text(json.dumps(journal), encoding="utf-8")
        return workspace, journal_path, journal

    def test_journal_symlink_dangling_symlink_directory_and_fifo_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, manifest = self._setup_models(root)
            journal_path = models / NAMING_PUBLICATION_JOURNAL

            # Directory at journal path.
            journal_path.mkdir()
            with self.assertRaises(ValueError):
                recover_adapter_naming_locked(str(models), str(manifest))
            journal_path.rmdir()

            # Symlink to external valid journal AND symlink to external deep JSON AND dangling symlink.
            if can_symlink():
                ws, _, valid_journal = self._write_pending_recovery(models, manifest)
                external_valid = root / "outside_valid_journal.json"
                external_valid.write_text(json.dumps(valid_journal), encoding="utf-8")
                journal_path.unlink()
                journal_path.symlink_to(external_valid)
                with self.assertRaises(ValueError):
                    recover_adapter_naming_locked(str(models), str(manifest))
                journal_path.unlink()

                external_deep = root / "outside_deep_journal.json"
                external_deep.write_text(_make_deep_json_text(1500), encoding="utf-8")
                journal_path.symlink_to(external_deep)
                with self.assertRaises(ValueError):
                    recover_adapter_naming_locked(str(models), str(manifest))
                journal_path.unlink()

                journal_path.symlink_to(root / "missing_journal.json")
                with self.assertRaises(ValueError):
                    recover_adapter_naming_locked(str(models), str(manifest))
                journal_path.unlink()
                shutil.rmtree(ws)

            # Real POSIX FIFO at journal path must never hang.
            if hasattr(os, "mkfifo"):
                os.mkfifo(journal_path)
                hung, outcome = _run_without_fifo_hang(
                    lambda: recover_adapter_naming_locked(str(models), str(manifest)),
                    journal_path,
                )
                self.assertFalse(hung, "recover_adapter_naming_locked hung on FIFO journal")
                self.assertIsInstance(outcome.get("exc"), ValueError)
                journal_path.unlink()

            # Simulated FIFO mode at lstat covers non-POSIX platforms too.
            journal_path.write_text("{}", encoding="utf-8")
            real_lstat = naming_tx.os.lstat
            fifo_info = os.stat_result((stat.S_IFIFO | 0o600,) + tuple(journal_path.lstat())[1:])
            with patch.object(
                naming_tx.os, "lstat",
                side_effect=lambda p, *a, **kw: fifo_info if Path(p) == journal_path else real_lstat(p, *a, **kw),
            ):
                with self.assertRaises(ValueError):
                    recover_adapter_naming_locked(str(models), str(manifest))

    def test_snapshot_and_history_symlinks_directories_and_fifos_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, manifest = self._setup_models(root)
            workspace, _journal_path, journal = self._write_pending_recovery(models, manifest, with_history=True)
            manifest_before = workspace / "manifest.before"
            history_path = models / "manifest.json.bak.naming-abc"

            # Snapshot directory and history directory.
            saved_snap = manifest_before.read_bytes()
            manifest_before.unlink()
            manifest_before.mkdir()
            with self.assertRaises(ValueError):
                naming_tx._get_snapshot(str(workspace), journal, "manifest")
            manifest_before.rmdir()
            manifest_before.write_bytes(saved_snap)

            saved_hist = history_path.read_bytes()
            history_path.unlink()
            history_path.mkdir()
            with self.assertRaises(ValueError):
                recover_adapter_naming_locked(str(models), str(manifest))
            history_path.rmdir()
            history_path.write_bytes(saved_hist)

            if can_symlink():
                outside = root / "outside_snapshot.bin"
                outside.write_bytes(saved_snap)
                manifest_before.unlink()
                manifest_before.symlink_to(outside)
                with self.assertRaises(ValueError):
                    naming_tx._get_snapshot(str(workspace), journal, "manifest")
                manifest_before.unlink()
                manifest_before.write_bytes(saved_snap)

                outside_hist = root / "outside_history.bin"
                outside_hist.write_bytes(saved_hist)
                history_path.unlink()
                history_path.symlink_to(outside_hist)
                with self.assertRaises(ValueError):
                    recover_adapter_naming_locked(str(models), str(manifest))
                history_path.unlink()
                history_path.write_bytes(saved_hist)

            if hasattr(os, "mkfifo"):
                manifest_before.unlink()
                os.mkfifo(manifest_before)
                hung, outcome = _run_without_fifo_hang(
                    lambda: naming_tx._get_snapshot(str(workspace), journal, "manifest"),
                    manifest_before,
                )
                self.assertFalse(hung, "_get_snapshot hung on FIFO snapshot")
                self.assertIsInstance(outcome.get("exc"), ValueError)
                manifest_before.unlink()
                manifest_before.write_bytes(saved_snap)

                history_path.unlink()
                os.mkfifo(history_path)
                hung, outcome = _run_without_fifo_hang(
                    lambda: recover_adapter_naming_locked(str(models), str(manifest)),
                    history_path,
                )
                self.assertFalse(hung, "recover_adapter_naming_locked hung on FIFO history")
                self.assertIsInstance(outcome.get("exc"), ValueError)
                history_path.unlink()
                history_path.write_bytes(saved_hist)

    def test_apply_metadata_targets_refuse_symlinks_and_fifos_before_creating_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for target_name in ("manifest.json", "manifest.json.bak", naming_tx.ADAPTER_ID_ALIASES_FILE):
                with self.subTest(kind="fifo", target_name=target_name):
                    sub = root / f"fifo_{target_name}"
                    sub.mkdir()
                    models, manifest = self._setup_models(sub, with_backup=True, with_aliases=True)
                    target = models / target_name
                    if hasattr(os, "mkfifo"):
                        target.unlink()
                        os.mkfifo(target)
                        hung, outcome = _run_without_fifo_hang(
                            lambda m=models, mf=manifest: _apply_adapter_changes_locked(
                                str(m), str(mf),
                                [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                                [{"old": "a1", "new": "a2"}],
                                alias_registry={"version": 1, "aliases": {"a1": "a2"}},
                            ),
                            target,
                        )
                        self.assertFalse(hung, f"_apply_adapter_changes_locked hung on FIFO {target_name}")
                        self.assertIsInstance(outcome.get("exc"), ValueError)
                        self.assertEqual([], list(models.glob(".naming-*")))
                        self.assertTrue((models / "a1").is_dir())
                        self.assertFalse((models / "a2").exists())

                if can_symlink():
                    with self.subTest(kind="symlink", target_name=target_name):
                        sub = root / f"sym_{target_name}"
                        sub.mkdir()
                        models, manifest = self._setup_models(sub, with_backup=True, with_aliases=True)
                        target = models / target_name
                        outside = sub / "outside_secret"
                        outside.write_bytes(target.read_bytes())
                        target.unlink()
                        target.symlink_to(outside)
                        with self.assertRaises(ValueError):
                            _apply_adapter_changes_locked(
                                str(models), str(manifest),
                                [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                                [{"old": "a1", "new": "a2"}],
                                alias_registry={"version": 1, "aliases": {"a1": "a2"}},
                            )
                        self.assertEqual([], list(models.glob(".naming-*")))
                        self.assertTrue((models / "a1").is_dir())

            # apply_adapter_naming_locked also refuses FIFO/symlinked manifest.json and aliases.
            if hasattr(os, "mkfifo"):
                sub = root / "public_fifo"
                sub.mkdir()
                models, manifest = self._setup_models(sub, with_aliases=True)
                manifest.unlink()
                os.mkfifo(manifest)
                hung, outcome = _run_without_fifo_hang(
                    lambda: apply_adapter_naming_locked(
                        str(models), str(manifest),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    ),
                    manifest,
                )
                self.assertFalse(hung, "apply_adapter_naming_locked hung on FIFO manifest")
                self.assertIsInstance(outcome.get("exc"), ValueError)

                sub_alias = root / "public_alias_fifo"
                sub_alias.mkdir()
                models_a, manifest_a = self._setup_models(sub_alias, with_aliases=True)
                alias_file = models_a / naming_tx.ADAPTER_ID_ALIASES_FILE
                alias_file.unlink()
                os.mkfifo(alias_file)
                hung, outcome = _run_without_fifo_hang(
                    lambda: apply_adapter_naming_locked(
                        str(models_a), str(manifest_a),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    ),
                    alias_file,
                )
                self.assertFalse(hung, "apply_adapter_naming_locked hung on FIFO alias registry")
                self.assertIsInstance(outcome.get("exc"), ValueError)

            # Oversized or non-finite adapter_id_aliases.json (with small valid manifest) and
            # FIFO root manifest when using a separate manifest path must be refused.
            sub_deep_alias = root / "public_alias_deep"
            sub_deep_alias.mkdir()
            models_d, manifest_d = self._setup_models(sub_deep_alias, with_aliases=True)
            alias_deep = models_d / naming_tx.ADAPTER_ID_ALIASES_FILE
            alias_deep.write_text('{"version": 1, "aliases": {}, "pad": "' + ("x" * 200) + '"}', encoding="utf-8")
            cap = manifest_d.stat().st_size + 20
            with patch.object(naming_tx, "MAX_NAMING_METADATA_BYTES", cap):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    apply_adapter_naming_locked(
                        str(models_d), str(manifest_d),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    )
            alias_deep.write_text('{"version": 1, "aliases": {}, "extra": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                apply_adapter_naming_locked(
                    str(models_d), str(manifest_d),
                    [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                    [("a1", "a2")],
                )

            sub_sep = root / "public_sep_root_manifest"
            sub_sep.mkdir()
            models_sep, root_mf_sep = self._setup_models(sub_sep, with_aliases=False)
            sep_mf = sub_sep / "separate_manifest.json"
            sep_mf.write_bytes(root_mf_sep.read_bytes())
            if hasattr(os, "mkfifo"):
                root_mf_sep.unlink()
                os.mkfifo(root_mf_sep)
                hung, outcome = _run_without_fifo_hang(
                    lambda: apply_adapter_naming_locked(
                        str(models_sep), str(sep_mf),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    ),
                    root_mf_sep,
                )
                self.assertFalse(hung, "apply_adapter_naming_locked hung on FIFO root manifest")
                self.assertIsInstance(outcome.get("exc"), ValueError)
                root_mf_sep.unlink()
            if can_symlink():
                ext_root = sub_sep / "external_root_manifest.json"
                ext_root.write_bytes(sep_mf.read_bytes())
                root_mf_sep.symlink_to(ext_root)
                with self.assertRaises(ValueError):
                    apply_adapter_naming_locked(
                        str(models_sep), str(sep_mf),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    )
                root_mf_sep.unlink()
            root_mf_sep.write_text(_make_deep_json_text(1500), encoding="utf-8")
            with self.assertRaises(ValueError):
                apply_adapter_naming_locked(
                    str(models_sep), str(sep_mf),
                    [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                    [("a1", "a2")],
                )
            self.assertEqual([], list(models_sep.glob(".naming-*")))

    def test_windows_reparse_points_open_flags_errnos_and_fd_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "journal.json"
            target.write_bytes(b'{"ok": true}')
            real_stat = target.lstat()
            real_open = naming_tx.os.open
            real_close = naming_tx.os.close
            real_fstat = naming_tx.os.fstat

            # Verify O_RDONLY + O_BINARY/O_NOFOLLOW/O_NONBLOCK (including simulated Windows O_BINARY)
            # are passed to os.open.
            seen_flags = []
            def capture_open(path, flags, *args, **kwargs):
                if Path(path) == target:
                    seen_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)
            with patch.object(naming_tx.os, "open", side_effect=capture_open):
                data, _info = naming_tx._read_regular_file_bytes(
                    str(target), max_bytes=1024, label="journal"
                )
            self.assertEqual(b'{"ok": true}', data)
            self.assertEqual(1, len(seen_flags))
            expected_mask = (
                os.O_RDONLY
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
            )
            self.assertEqual(expected_mask, seen_flags[0] & expected_mask)

            # Simulated Windows O_BINARY flag must be forwarded to os.open.
            win_flags = []
            def capture_win_open(path, flags, *args, **kwargs):
                win_flags.append(flags)
                return real_open(path, flags & ~0x8000, *args, **kwargs)
            with patch.object(naming_tx.os, "O_BINARY", 0x8000, create=True), \
                 patch.object(naming_tx.os, "open", side_effect=capture_win_open):
                naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")
            self.assertEqual(1, len(win_flags))
            self.assertTrue(win_flags[0] & 0x8000)

            # Direct _is_reparse_or_link check for S_ISLNK and pre-open refusal on non-regular/oversized lstat.
            self.assertTrue(naming_tx._is_reparse_or_link(SimpleNamespace(st_mode=stat.S_IFLNK | 0o777)))
            self.assertFalse(naming_tx._is_reparse_or_link(SimpleNamespace(st_mode=stat.S_IFREG | 0o644)))
            fifo_lstat = os.stat_result((stat.S_IFIFO | 0o600,) + tuple(real_stat)[1:])
            with patch.object(naming_tx.os, "lstat", return_value=fifo_lstat), \
                 patch.object(naming_tx.os, "open", side_effect=AssertionError("must not open non-regular lstat")):
                with self.assertRaises(ValueError):
                    naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")
            with patch.object(naming_tx.os, "open", side_effect=AssertionError("must not open oversized lstat")):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    naming_tx._read_regular_file_bytes(str(target), max_bytes=len(b'{"ok": true}') - 1, label="journal")

            # Short read vs opened.st_size (e.g. pseudo-file or concurrent truncation with unchanged stat) is refused.
            short_stat = SimpleNamespace(
                st_mode=real_stat.st_mode, st_dev=real_stat.st_dev, st_ino=real_stat.st_ino,
                st_size=real_stat.st_size + 5, st_mtime_ns=real_stat.st_mtime_ns,
                st_ctime_ns=real_stat.st_ctime_ns, st_file_attributes=0x20, st_reparse_tag=0,
            )
            with patch.object(naming_tx.os, "lstat", return_value=short_stat), \
                 patch.object(naming_tx.os, "fstat", return_value=short_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

            # Windows FILE_ATTRIBUTE_REPARSE_POINT (0x400) and name-surrogate reparse tag (0xA000000C)
            # are refused at lstat, pre-read fstat, and post-read fstat.
            reparse_attr_stat = SimpleNamespace(
                st_mode=real_stat.st_mode, st_dev=real_stat.st_dev, st_ino=real_stat.st_ino,
                st_size=real_stat.st_size, st_mtime_ns=real_stat.st_mtime_ns,
                st_ctime_ns=real_stat.st_ctime_ns, st_file_attributes=0x400, st_reparse_tag=0,
            )
            reparse_tag_stat = SimpleNamespace(
                st_mode=real_stat.st_mode, st_dev=real_stat.st_dev, st_ino=real_stat.st_ino,
                st_size=real_stat.st_size, st_mtime_ns=real_stat.st_mtime_ns,
                st_ctime_ns=real_stat.st_ctime_ns, st_file_attributes=0x20, st_reparse_tag=0xA000000C,
            )
            for label, bad_stat in (("file_attr_reparse", reparse_attr_stat), ("surrogate_tag", reparse_tag_stat)):
                with self.subTest(phase="lstat", label=label), \
                     patch.object(naming_tx.os, "lstat", return_value=bad_stat):
                    with self.assertRaises(ValueError):
                        naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")
                    with self.assertRaises(ValueError):
                        naming_tx._ensure_absent_or_regular_file(str(target), "unsafe target")

                with self.subTest(phase="fstat_open", label=label), \
                     patch.object(naming_tx.os, "fstat", return_value=bad_stat):
                    with self.assertRaises(ValueError):
                        naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

                calls = {"n": 0}
                def second_fstat_reparse(fd, bad=bad_stat, counter=calls):
                    counter["n"] += 1
                    return bad if counter["n"] >= 2 else real_fstat(fd)
                with self.subTest(phase="fstat_after", label=label), \
                     patch.object(naming_tx.os, "fstat", side_effect=second_fstat_reparse):
                    with self.assertRaises(ValueError):
                        naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

            # os.open non-regular errnos and ENOENT race become ValueError.
            for err_no in (
                errno.ELOOP,
                errno.EISDIR,
                getattr(errno, "EMLINK", errno.ELOOP),
                getattr(errno, "ENXIO", errno.ELOOP),
                errno.ENOENT,
            ):
                with self.subTest(open_errno=err_no), \
                     patch.object(naming_tx.os, "open", side_effect=OSError(err_no, os.strerror(err_no))):
                    with self.assertRaises(ValueError):
                        naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

            # Descriptor is closed cleanly if fstat/S_ISREG/fdopen fails.
            fifo_fstat = os.stat_result((stat.S_IFIFO | 0o600,) + tuple(real_stat)[1:])
            for mode in ("fstat_fifo", "fdopen_error"):
                opened_fds, closed_fds = [], []
                def track_open(path, *args, opened=opened_fds, **kwargs):
                    fd = real_open(path, *args, **kwargs)
                    opened.append(fd)
                    return fd
                def track_close(fd, closed=closed_fds):
                    closed.append(fd)
                    return real_close(fd)
                with self.subTest(cleanup_mode=mode), \
                     patch.object(naming_tx.os, "open", side_effect=track_open), \
                     patch.object(naming_tx.os, "close", side_effect=track_close):
                    if mode == "fstat_fifo":
                        with patch.object(naming_tx.os, "fstat", return_value=fifo_fstat):
                            with self.assertRaises(ValueError):
                                naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")
                    else:
                        with patch.object(naming_tx.os, "fdopen", side_effect=RuntimeError("fdopen failed")):
                            with self.assertRaises(RuntimeError):
                                naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")
                self.assertEqual(1, len(opened_fds))
                self.assertEqual(opened_fds, closed_fds)

    def test_file_identity_allows_equal_zero_inode_and_rejects_device_or_inode_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "cloud_file.json"
            payload = b'{"cloud": true}'
            target.write_bytes(payload)
            base_stat = target.lstat()

            def make_stat(*, st_dev, st_ino, st_size=None, st_mtime_ns=None, st_ctime_ns=None):
                return SimpleNamespace(
                    st_mode=base_stat.st_mode,
                    st_dev=st_dev,
                    st_ino=st_ino,
                    st_size=base_stat.st_size if st_size is None else st_size,
                    st_mtime_ns=base_stat.st_mtime_ns if st_mtime_ns is None else st_mtime_ns,
                    st_ctime_ns=base_stat.st_ctime_ns if st_ctime_ns is None else st_ctime_ns,
                    st_file_attributes=0x20,
                    st_reparse_tag=0,
                )

            # Equal st_ino == 0 on matching st_dev (Windows cloud/WebDAV/Sync Center drives) MUST SUCCEED!
            for dev in (7, 0):
                same_zero = make_stat(st_dev=dev, st_ino=0)
                with self.subTest(allowed_zero_ino_dev=dev), \
                     patch.object(naming_tx.os, "lstat", return_value=same_zero), \
                     patch.object(naming_tx.os, "fstat", return_value=same_zero):
                    data, opened = naming_tx._read_regular_file_bytes(
                        str(target), max_bytes=1024, label="journal"
                    )
                self.assertEqual(payload, data)
                self.assertEqual((dev, 0), (opened.st_dev, opened.st_ino))

            # Mismatched st_dev (even when both st_ino == 0), mixed zero/non-zero st_ino,
            # mismatched non-zero st_ino, and metadata drift on st_ino == 0 MUST FAIL!
            mismatch_cases = [
                ("mismatched_dev_both_zero_ino", make_stat(st_dev=7, st_ino=0), make_stat(st_dev=8, st_ino=0)),
                ("mixed_zero_to_nonzero_ino", make_stat(st_dev=7, st_ino=0), make_stat(st_dev=7, st_ino=42)),
                ("mixed_nonzero_to_zero_ino", make_stat(st_dev=7, st_ino=42), make_stat(st_dev=7, st_ino=0)),
                ("mismatched_nonzero_ino", make_stat(st_dev=7, st_ino=42), make_stat(st_dev=7, st_ino=43)),
                ("zero_ino_mtime_changed", make_stat(st_dev=7, st_ino=0), make_stat(st_dev=7, st_ino=0, st_mtime_ns=base_stat.st_mtime_ns + 1)),
                ("zero_ino_ctime_changed", make_stat(st_dev=7, st_ino=0), make_stat(st_dev=7, st_ino=0, st_ctime_ns=base_stat.st_ctime_ns + 1)),
                ("zero_ino_size_changed", make_stat(st_dev=7, st_ino=0), make_stat(st_dev=7, st_ino=0, st_size=base_stat.st_size + 1)),
            ]
            for name, before_st, opened_st in mismatch_cases:
                with self.subTest(stage="open", case=name), \
                     patch.object(naming_tx.os, "lstat", return_value=before_st), \
                     patch.object(naming_tx.os, "fstat", return_value=opened_st):
                    with self.assertRaisesRegex(ValueError, "changed while opening"):
                        naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

                # Also reject identity change between pre-read fstat and post-read fstat.
                with self.subTest(stage="after_read", case=name), \
                     patch.object(naming_tx.os, "lstat", return_value=before_st), \
                     patch.object(naming_tx.os, "fstat", side_effect=[before_st, opened_st]):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

            # Simulated Windows fallback (no os.O_NOFOLLOW): post-read lstat swap is refused.
            reparse_after = SimpleNamespace(
                st_mode=base_stat.st_mode, st_dev=base_stat.st_dev, st_ino=base_stat.st_ino,
                st_size=base_stat.st_size, st_mtime_ns=base_stat.st_mtime_ns,
                st_ctime_ns=base_stat.st_ctime_ns, st_file_attributes=0x400, st_reparse_tag=0,
            )
            lstat_seq = iter([base_stat, reparse_after])
            fake_os = SimpleNamespace(
                O_RDONLY=os.O_RDONLY,
                O_BINARY=getattr(os, "O_BINARY", 0),
                O_NONBLOCK=getattr(os, "O_NONBLOCK", 0),
                O_CLOEXEC=getattr(os, "O_CLOEXEC", 0),
                lstat=lambda _p: next(lstat_seq),
                open=os.open,
                fstat=os.fstat,
                fdopen=os.fdopen,
                close=os.close,
            )
            with patch.object(naming_tx, "os", fake_os):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    naming_tx._read_regular_file_bytes(str(target), max_bytes=1024, label="journal")

    def test_bounded_byte_cap_enforced_at_lstat_fstat_and_stream_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "bounded.bin"
            target.write_bytes(b"x" * 100)

            # Exact limit passes; limit + 1 fails at lstat.
            data, _ = naming_tx._read_regular_file_bytes(str(target), max_bytes=100, label="journal")
            self.assertEqual(100, len(data))
            with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                naming_tx._read_regular_file_bytes(str(target), max_bytes=99, label="journal")

            # File growing between lstat and fstat fails at fstat.
            real_stat = target.lstat()
            small_before = SimpleNamespace(
                st_mode=real_stat.st_mode, st_dev=real_stat.st_dev, st_ino=real_stat.st_ino,
                st_size=50, st_mtime_ns=real_stat.st_mtime_ns, st_ctime_ns=real_stat.st_ctime_ns,
            )
            with patch.object(naming_tx.os, "lstat", return_value=small_before):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    naming_tx._read_regular_file_bytes(str(target), max_bytes=99, label="journal")

            # File whose stat lies about st_size (claims 50, streams 100) fails during bounded read.
            with patch.object(naming_tx.os, "lstat", return_value=small_before), \
                 patch.object(naming_tx.os, "fstat", return_value=small_before):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    naming_tx._read_regular_file_bytes(str(target), max_bytes=99, label="journal")

            # Journal and snapshot recovery honor configured byte caps too.
            models, manifest = self._setup_models(root)
            workspace, journal_path, journal = self._write_pending_recovery(models, manifest)
            with patch.object(naming_tx, "MAX_NAMING_JOURNAL_BYTES", journal_path.stat().st_size - 1):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    recover_adapter_naming_locked(str(models), str(manifest))
            snap_size = (workspace / "manifest.before").stat().st_size
            with patch.object(naming_tx, "MAX_NAMING_METADATA_BYTES", snap_size - 1):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    naming_tx._get_snapshot(str(workspace), journal, "manifest")

            # Compact on-disk publish journal that expands past MAX_NAMING_JOURNAL_BYTES under indent=2
            # must be refused before moving any bundle or mutating history.
            sub_cmp = root / "compact_cap"
            sub_cmp.mkdir()
            models_c, manifest_c = self._setup_models(sub_cmp, with_backup=True)
            ws_c, jp_c, j_c = self._write_pending_recovery(models_c, manifest_c, phase="publish", with_history=True)
            shutil.move(str(models_c / "a1"), str(models_c / "a2"))
            compact_raw = json.dumps(j_c, separators=(",", ":")).encode("utf-8")
            indented_raw = json.dumps(j_c, indent=2).encode("utf-8")
            jp_c.write_bytes(compact_raw)
            self.assertLess(len(compact_raw), len(indented_raw))
            with patch.object(naming_tx, "MAX_NAMING_JOURNAL_BYTES", len(compact_raw) + 4):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    recover_adapter_naming_locked(str(models_c), str(manifest_c))
            self.assertTrue((models_c / "a2").is_dir())
            self.assertFalse((ws_c / "adapters" / "0").exists())
            self.assertTrue((models_c / "manifest.json.bak.naming-abc").is_file())

            # Apply must validate the longest journal phase ("committed"/"recovered") before mkdtemp
            # so a journal that fits "collect" cannot overflow mid-commit or wedge rollback.
            sub_gr = root / "phase_growth_cap"
            sub_gr.mkdir()
            models_g, manifest_g = self._setup_models(sub_gr, with_backup=True)
            collect_sample = {
                "version": 1,
                "phase": "collect",
                "workspace": ".naming-00000000",
                "manifest_path": os.path.abspath(str(manifest_g)),
                "pairs": [{
                    "old": "a1",
                    "new": "a2",
                    "sha256": naming_tx.get_adapter_bundle_sha256(str(models_g / "a1")),
                }],
                "manifest": {
                    "present": True,
                    "sha256": "0" * 64,
                    "mode": stat.S_IMODE(manifest_g.stat().st_mode),
                },
                "backup": {
                    "present": True,
                    "sha256": "0" * 64,
                    "mode": stat.S_IMODE((models_g / "manifest.json.bak").stat().st_mode),
                },
            }
            collect_len = len(json.dumps(collect_sample, indent=2, ensure_ascii=False).encode("utf-8"))
            with patch.object(naming_tx, "MAX_NAMING_JOURNAL_BYTES", collect_len), \
                 patch.object(naming_tx.tempfile, "mkdtemp", side_effect=AssertionError("must reject before mkdtemp")):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    _apply_adapter_changes_locked(
                        str(models_g), str(manifest_g),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [{"old": "a1", "new": "a2"}],
                    )
            self.assertTrue((models_g / "a1").is_dir())
            self.assertFalse((models_g / NAMING_PUBLICATION_JOURNAL).exists())
            self.assertEqual([], list(models_g.glob(".naming-*")))

            # _write_naming_journal must pin LF newlines (newline="\n") so Windows default CRLF
            # expansion cannot push a validated journal past MAX_NAMING_JOURNAL_BYTES during cleanup or rollback.
            committed_sample = {**collect_sample, "phase": "committed"}
            committed_len = len(json.dumps(committed_sample, indent=2, ensure_ascii=False).encode("utf-8"))
            real_atomic_write = naming_tx.atomic_json_write
            def windows_default_crlf_write(data, target_path, *args, **kwargs):
                if kwargs.get("newline") is None:
                    kwargs["newline"] = "\r\n"
                return real_atomic_write(data, target_path, *args, **kwargs)
            with patch.object(naming_tx, "MAX_NAMING_JOURNAL_BYTES", committed_len), \
                 patch.object(naming_tx, "atomic_json_write", side_effect=windows_default_crlf_write):
                _apply_adapter_changes_locked(
                    str(models_g), str(manifest_g),
                    [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                    [{"old": "a1", "new": "a2"}],
                )
            self.assertTrue((models_g / "a2").is_dir())
            self.assertFalse((models_g / NAMING_PUBLICATION_JOURNAL).exists())
            self.assertEqual([], list(models_g.glob(".naming-*")))

    def test_depth_bounds_recursion_safety_escaped_strings_and_constant_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, manifest = self._setup_models(root)
            journal_path = models / NAMING_PUBLICATION_JOURNAL

            # Depth-1500 journal raises ValueError (never RecursionError) on both Py 3.10 and Py 3.14.
            journal_path.write_text(_make_deep_json_text(1500), encoding="utf-8")
            with self.assertRaises(ValueError):
                recover_adapter_naming_locked(str(models), str(manifest))

            # Exact boundary: depth 64 succeeds, depth 65 fails identically across Pythons.
            ok_raw = _make_deep_json_text(naming_tx.MAX_NAMING_JSON_DEPTH).encode("utf-8")
            too_deep_raw = _make_deep_json_text(naming_tx.MAX_NAMING_JSON_DEPTH + 1).encode("utf-8")
            parsed_64 = naming_tx._load_strict_json_bytes(
                ok_raw, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
            )
            self.assertIsInstance(parsed_64, list)
            with self.assertRaisesRegex(ValueError, "maximum nesting depth"):
                naming_tx._load_strict_json_bytes(
                    too_deep_raw, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
                )

            # Strings containing many brackets and escaped quotes/backslashes parse accurately.
            tricky = json.dumps({
                "brackets_in_str": "[" * 400 + "{" * 400,
                "escaped_quotes": '\\"' * 50,
                "even_slashes_before_quote": "\\\\",
                "odd_slashes_quote": '\\"' + ("[" * 70),
            }).encode("utf-8")
            decoded = naming_tx._load_strict_json_bytes(
                tricky, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
            )
            self.assertEqual(800, len(decoded["brackets_in_str"]))

            # Escaped backslash right before closing quote MUST close string and catch deep array after.
            escaped_close_deep = ('{"a": "\\\\"' + ("[" * 70) + "0" + ("]" * 70) + "}").encode("utf-8")
            with self.assertRaisesRegex(ValueError, "maximum nesting depth"):
                naming_tx._load_strict_json_bytes(
                    escaped_close_deep, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
                )

            # O(1)-memory guarantee on multi-MB escaped string (no regex RAM spike).
            large_escaped = '{"s":"' + '\\"' * 250_000 + '"}'
            tracemalloc.start()
            try:
                naming_tx._check_json_text_depth(large_escaped, naming_tx.MAX_NAMING_JSON_DEPTH, "journal")
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 256 * 1024, f"depth scan spiked memory: {peak} bytes")

            # Defense-in-depth RecursionError catches around json.loads, json.dumps, and copy.deepcopy.
            with patch.object(naming_tx.json, "loads", side_effect=RecursionError("stack")):
                with self.assertRaises(ValueError):
                    naming_tx._load_strict_json_bytes(b"{}", max_depth=64, label="journal")
            with patch.object(naming_tx.json, "dumps", side_effect=RecursionError("stack")):
                with self.assertRaises(ValueError):
                    naming_tx._encode_strict_json_bytes({"a": 1}, max_depth=64, max_bytes=1024, label="manifest")
            with patch.object(naming_tx.copy, "deepcopy", side_effect=RecursionError("stack")):
                with self.assertRaises(ValueError):
                    apply_adapter_naming_locked(
                        str(models), str(manifest),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    )

            # Exact object depth 64 succeeds; depth 65 and cyclic self-reference are refused cleanly.
            ok_manifest = [{"id": "a2", "nested": _make_deep_nested_list(naming_tx.MAX_NAMING_JSON_DEPTH - 2)}]
            naming_tx._check_json_object_depth(ok_manifest, naming_tx.MAX_NAMING_JSON_DEPTH, "manifest")
            deep_manifest = [{"id": "a2", "nested": _make_deep_nested_list(naming_tx.MAX_NAMING_JSON_DEPTH - 1)}]
            cyclic = {"id": "a2"}
            cyclic["self"] = cyclic
            journal_path.unlink()
            for bad_manifest in (deep_manifest, [cyclic]):
                with self.assertRaises(ValueError):
                    _apply_adapter_changes_locked(
                        str(models), str(manifest), bad_manifest, [{"old": "a1", "new": "a2"}]
                    )
                with self.assertRaises(ValueError):
                    apply_adapter_naming_locked(str(models), str(manifest), bad_manifest, [("a1", "a2")])
            self.assertEqual([], list(models.glob(".naming-*")))
            self.assertTrue((models / "a1").is_dir())

            # Non-finite JSON constants, overflowing floats, bad UTF-8, and bool/float journal versions fail.
            for bad_raw in (
                b'{"v": NaN}',
                b'{"v": Infinity}',
                b'{"v": -Infinity}',
                b'{"v": 1e309}',
                b'{"v": -1e309}',
                b"\xff\xfe",
                b"]",
            ):
                with self.subTest(bad_raw=bad_raw):
                    with self.assertRaises(ValueError):
                        naming_tx._load_strict_json_bytes(
                            bad_raw, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
                        )
                    journal_path.write_bytes(bad_raw)
                    with self.assertRaises(ValueError):
                        recover_adapter_naming_locked(str(models), str(manifest))
            # Even inside an otherwise valid committed journal, NaN/Infinity/1e309 must be refused.
            for literal in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
                with self.subTest(committed_journal_literal=literal):
                    valid_journal_text = (
                        '{"version": 1, "phase": "committed", "workspace": ".naming-missing", '
                        f'"manifest_path": {json.dumps(os.path.abspath(str(manifest)))}, '
                        '"pairs": [{"old": "a1", "new": "a2", "sha256": "' + ("0" * 64) + '"}], '
                        f'"extra": {literal}' + "}"
                    )
                    journal_path.write_text(valid_journal_text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        recover_adapter_naming_locked(str(models), str(manifest))
            for bad_version in (True, 1.0, 2.0):
                with self.subTest(bad_version=bad_version):
                    journal_path.write_text(json.dumps({
                        "version": bad_version,
                        "phase": "committed",
                        "workspace": ".naming-abc",
                        "manifest_path": os.path.abspath(str(manifest)),
                        "pairs": [{"old": "a1", "new": "a2", "sha256": "0" * 64}],
                    }), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "invalid naming transaction journal"):
                        recover_adapter_naming_locked(str(models), str(manifest))

            # Escaped lone surrogates in values or dict keys fail before mutating bundles/history,
            # while valid surrogate pairs still decode cleanly.
            self.assertEqual(
                {"emoji": "\U0001f600"},
                naming_tx._load_strict_json_bytes(
                    b'{"emoji": "\\ud83d\\ude00"}',
                    max_depth=naming_tx.MAX_NAMING_JSON_DEPTH,
                    label="journal",
                ),
            )
            for bad_surr in (b'{"v": "\\ud800"}', b'{"\\ud800": 1}', b'{"v": "\\udc00"}'):
                with self.subTest(bad_surrogate=bad_surr), self.assertRaises(ValueError):
                    naming_tx._load_strict_json_bytes(
                        bad_surr, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
                    )
            for phase in ("collect", "publish", "committed"):
                sub_s = root / f"surr_{phase}"
                sub_s.mkdir()
                models_s, manifest_s = self._setup_models(sub_s, with_backup=True)
                ws_s, jp_s, j_s = self._write_pending_recovery(
                    models_s, manifest_s, phase=phase, with_history=True
                )
                if phase == "publish":
                    shutil.move(str(models_s / "a1"), str(models_s / "a2"))
                j_s["extra"] = "SURR_TOKEN"
                jp_s.write_text(
                    json.dumps(j_s).replace('"SURR_TOKEN"', '"\\ud800"'),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    recover_adapter_naming_locked(str(models_s), str(manifest_s))
                self.assertTrue(jp_s.is_file())
                self.assertTrue((models_s / "manifest.json.bak.naming-abc").is_file())
                self.assertFalse((ws_s / "adapters" / "0").exists())
                if phase == "publish":
                    self.assertTrue((models_s / "a2").is_dir())
                else:
                    self.assertTrue((models_s / "a1").is_dir())

            # Disk manifest with escaped lone surrogate and in-memory lone surrogate both fail before mkdtemp.
            sub_dm = root / "surr_disk_manifest"
            sub_dm.mkdir()
            models_dm, manifest_dm = self._setup_models(sub_dm)
            manifest_dm.write_text('[{"id": "a1", "note": "\\ud800"}, {"id": "other"}]', encoding="utf-8")
            with patch.object(naming_tx.tempfile, "mkdtemp", side_effect=AssertionError("must not create workspace")):
                with self.assertRaises(ValueError):
                    apply_adapter_naming_locked(
                        str(models_dm), str(manifest_dm),
                        [{"id": "a2"}, {"id": "other"}], [("a1", "a2")],
                    )
                manifest_dm.write_text('[{"id": "a1"}, {"id": "other"}]', encoding="utf-8")
                with self.assertRaises(ValueError):
                    _apply_adapter_changes_locked(
                        str(models_dm), str(manifest_dm),
                        [{"id": "a2", "note": "\ud800"}, {"id": "other"}],
                        [{"old": "a1", "new": "a2"}],
                    )
            self.assertTrue((models_dm / "a1").is_dir())
            self.assertEqual([], list(models_dm.glob(".naming-*")))

    def test_nonfinite_floats_are_rejected_across_all_naming_writes_without_mutation(self):
        for bad_float in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_float=repr(bad_float)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                models, manifest = self._setup_models(root, with_backup=True, with_aliases=True)
                alias_path = models / naming_tx.ADAPTER_ID_ALIASES_FILE
                before_manifest = manifest.read_bytes()
                before_aliases = alias_path.read_bytes()
                before_files = _files(models)

                # Direct _apply_adapter_changes_locked with non-finite manifest.
                with self.assertRaises(ValueError):
                    _apply_adapter_changes_locked(
                        str(models), str(manifest),
                        [{"id": "a2", "loss": bad_float}, {"id": "other", "loss": 0.2}],
                        [{"old": "a1", "new": "a2"}],
                    )

                # Direct _apply_adapter_changes_locked with non-finite alias_registry.
                with self.assertRaises(ValueError):
                    _apply_adapter_changes_locked(
                        str(models), str(manifest),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [{"old": "a1", "new": "a2"}],
                        alias_registry={"version": 1, "aliases": {"a1": "a2"}, "note": bad_float},
                    )

                # Direct _apply_adapter_changes_locked with non-finite field inside changes/pairs
                # must fail before creating any .naming-* workspace.
                with patch.object(
                    naming_tx.tempfile, "mkdtemp",
                    side_effect=AssertionError("must reject bad pairs before mkdtemp"),
                ), self.assertRaises(ValueError):
                    _apply_adapter_changes_locked(
                        str(models), str(manifest),
                        [{"id": "a2", "loss": 0.5}, {"id": "other", "loss": 0.2}],
                        [{"old": "a1", "new": "a2", "extra": bad_float}],
                    )

                # Public apply_adapter_naming_locked with non-finite manifest.
                with self.assertRaises(ValueError):
                    apply_adapter_naming_locked(
                        str(models), str(manifest),
                        [{"id": "a2", "loss": bad_float}, {"id": "other", "loss": 0.2}],
                        [("a1", "a2")],
                    )

                # Public apply_adapter_deletion_locked with non-finite manifest.
                with self.assertRaises(ValueError):
                    naming_tx.apply_adapter_deletion_locked(
                        str(models), str(manifest),
                        [{"id": "other", "loss": bad_float}],
                        "a1",
                    )

                # Public apply_rollback_backup_deletion_locked with non-finite manifest.
                write_test_adapter(models / "a1" / "promotion_backups" / "bk1", value=3)
                with self.assertRaises(ValueError):
                    naming_tx.apply_rollback_backup_deletion_locked(
                        str(models), str(manifest),
                        [{"id": "a1", "promotion": {"backup_id": None}, "loss": bad_float}, {"id": "other"}],
                        "a1", "bk1",
                    )
                shutil.rmtree(models / "a1" / "promotion_backups")

                # Nothing mutated on disk, and neither NaN nor Infinity was written anywhere.
                self.assertEqual(before_manifest, manifest.read_bytes())
                self.assertEqual(before_aliases, alias_path.read_bytes())
                self.assertEqual(before_files, _files(models))
                self.assertFalse((models / NAMING_PUBLICATION_JOURNAL).exists())
                self.assertEqual([], list(models.glob(".naming-*")))

                # _StrictJSONEncoder itself refuses non-finite floats even if called directly.
                with self.assertRaises(ValueError):
                    json.dumps({"bad": bad_float}, cls=naming_tx._StrictJSONEncoder)

    def test_terminal_recovery_refuses_non_directory_workspace_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, manifest = self._setup_models(root)
            ws_file = models / ".naming-stray"
            ws_file.write_bytes(b"not-a-directory")
            journal_path = models / NAMING_PUBLICATION_JOURNAL
            journal_path.write_text(json.dumps({
                "version": 1,
                "phase": "committed",
                "workspace": ".naming-stray",
                "manifest_path": os.path.abspath(str(manifest)),
                "pairs": [{"old": "a1", "new": "a2", "sha256": "0" * 64}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe naming workspace"):
                recover_adapter_naming_locked(str(models), str(manifest))
            self.assertEqual(b"not-a-directory", ws_file.read_bytes())
