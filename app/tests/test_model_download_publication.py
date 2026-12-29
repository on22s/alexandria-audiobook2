import contextlib
import errno
import io
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from tests import hypothesis_profile
from tests.test_support import create_test_symlink_or_skip
from hypothesis import example, given, strategies as st

ROOT = Path(__file__).resolve().parents[2]


@contextlib.contextmanager
def _posix_publish_context(module, parent):
    """Run POSIX publish/dir-sync branches identically on Windows runners."""
    if os.name != 'nt':
        yield
        return
    sentinel_fd = 987654
    real_open = module.os.open
    real_close = module.os.close
    real_fsync = module.os.fsync
    real_rename = module.os.rename
    parent_str = os.fspath(parent)

    def fake_open(path, *args, **kwargs):
        if os.fspath(path) == parent_str:
            return sentinel_fd
        return real_open(path, *args, **kwargs)

    def fake_close(fd):
        if fd == sentinel_fd:
            return
        return real_close(fd)

    def fake_fsync(fd):
        if fd == sentinel_fd:
            return
        return real_fsync(fd)

    def fake_rename_noreplace(src, dst):
        if os.path.lexists(dst):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), dst)
        return real_rename(src, dst)

    with patch.object(module.os, 'name', 'posix'), \
            patch.object(module.os, 'open', side_effect=fake_open), \
            patch.object(module.os, 'close', side_effect=fake_close), \
            patch.object(module.os, 'fsync', side_effect=fake_fsync), \
            patch.object(module, '_rename_noreplace', side_effect=fake_rename_noreplace):
        yield


class ModelDownloadPublicationTests(unittest.TestCase):
    def prepare_recovery(self, root):
        target = root / 'models/whisper-base'
        target.mkdir(parents=True)
        (target / 'old').write_bytes(b'prior bundle')
        module = self.load(root)
        backup = target.parent / '.whisper-base.previous'
        receipt = target.parent / '.whisper-base-replacement.json'
        receipt.write_text(json.dumps(module.get_recovery_identity(target)))
        os.replace(target, backup)
        return module, target, backup, receipt

    def test_recovery_allows_canonical_script_root_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            module, target, backup, receipt = self.prepare_recovery(root)
            alias = root / 'root-alias'
            module.__file__ = str(alias / 'download_model.py')
            realpath = os.path.realpath
            def canonical(path, *args, **kwargs):
                source = Path(path)
                if source == alias or alias in source.parents:
                    source = root / source.relative_to(alias)
                return realpath(source, *args, **kwargs)
            with patch.object(module.os.path, 'realpath', side_effect=canonical), \
                    patch.object(module, 'snapshot_download', side_effect=OSError('offline')) as download, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            download.assert_called_once()
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
            self.assertFalse(backup.exists())
            self.assertFalse(receipt.exists())

    def test_recovery_failure_preserves_bytes_and_receipt_without_downloading(self):
        with tempfile.TemporaryDirectory() as tmp:
            module, target, backup, receipt = self.prepare_recovery(Path(tmp))
            output = io.StringIO()
            with patch.object(module.os, 'replace', side_effect=PermissionError('restore blocked')), \
                    patch.object(module, 'snapshot_download') as download, \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            download.assert_not_called()
            self.assertFalse(target.exists())
            self.assertTrue(receipt.exists())
            self.assertEqual(b'prior bundle', (backup / 'old').read_bytes())
            self.assertIn(str(backup), output.getvalue())
            self.assertIn('keep all remnants', output.getvalue())

    def test_pending_recovery_never_overwrites_an_installed_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            module, target, backup, receipt = self.prepare_recovery(Path(tmp))
            target.mkdir()
            (target / 'current').write_bytes(b'current bundle')
            with patch.object(module, 'snapshot_download') as download, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            download.assert_not_called()
            self.assertEqual(b'current bundle', (target / 'current').read_bytes())
            self.assertEqual(b'prior bundle', (backup / 'old').read_bytes())
            self.assertTrue(receipt.exists())

    def test_receipt_before_first_rename_or_after_restore_is_consumed_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            module, target, backup, receipt = self.prepare_recovery(Path(tmp))
            os.replace(backup, target)
            with patch.object(module, 'snapshot_download', side_effect=OSError('offline')) as download, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            download.assert_called_once()
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
            self.assertFalse(receipt.exists())
            self.assertFalse(backup.exists())

    def test_consumed_recovery_cannot_resurrect_an_intentionally_removed_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            module, target, backup, receipt = self.prepare_recovery(Path(tmp))
            with patch.object(module, 'snapshot_download', side_effect=OSError('offline')), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
                self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
                module.shutil.rmtree(target)
                self.assertEqual(1, module.download_model())
            self.assertFalse(target.exists())
            self.assertFalse(backup.exists())
            self.assertFalse(receipt.exists())

    def test_unidentified_ambiguous_or_mismatched_remnants_are_preserved(self):
        for kind in ('unmarked', 'legacy', 'multiple', 'mismatch', 'malformed'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                module, target, backup, receipt = self.prepare_recovery(Path(tmp))
                if kind in ('unmarked', 'legacy', 'multiple'):
                    receipt.unlink()
                if kind in ('legacy', 'multiple'):
                    backup.rename(target.parent / '.whisper-base-download-unrelated.previous')
                if kind == 'multiple':
                    (target.parent / '.whisper-base-download-other.previous').mkdir()
                if kind == 'mismatch':
                    receipt.write_text('[0, 1]')
                if kind == 'malformed':
                    receipt.write_text('{')
                before = {str(p.relative_to(target.parent)): p.read_bytes()
                          for p in target.parent.rglob('*') if p.is_file()}
                with patch.object(module, 'snapshot_download') as download, \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(1, module.download_model())
                download.assert_not_called()
                self.assertFalse(target.exists())
                self.assertEqual(before, {str(p.relative_to(target.parent)): p.read_bytes()
                                         for p in target.parent.rglob('*') if p.is_file()})

    def test_partial_stage_without_receipt_is_never_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / 'models/.whisper-base-download-partial'
            stage.mkdir(parents=True)
            (stage / 'config.json').write_text('partial')
            module = self.load(root)
            with patch.object(module, 'snapshot_download', side_effect=OSError('offline')), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            self.assertFalse((root / 'models/whisper-base').exists())
            self.assertEqual('partial', (stage / 'config.json').read_text())

    def test_recovery_rejects_reparse_entries_without_renaming(self):
        for linked_entry in ('backup', 'receipt'):
            with self.subTest(linked_entry=linked_entry), tempfile.TemporaryDirectory() as tmp:
                module, target, backup, receipt = self.prepare_recovery(Path(tmp))
                linked_path = backup if linked_entry == 'backup' else receipt
                original = os.lstat
                def lstat(path, *args, **kwargs):
                    info = original(path, *args, **kwargs)
                    if Path(path) == linked_path:
                        return types.SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
                    return info
                with patch.object(module.os, 'lstat', side_effect=lstat), \
                        patch.object(module.os, 'replace') as rename, \
                        patch.object(module, 'snapshot_download') as download, \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(1, module.download_model())
                rename.assert_not_called()
                download.assert_not_called()
                self.assertEqual(b'prior bundle', (backup / 'old').read_bytes())
                self.assertTrue(receipt.exists())

    def test_process_death_then_offline_retry_restores_previous_before_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            child = '''import os, sys
from pathlib import Path
from tests.test_model_download_publication import ModelDownloadPublicationTests
module = ModelDownloadPublicationTests().load(Path(sys.argv[1]))
replace = os.replace
def crash(source, destination):
    replace(source, destination)
    if str(destination).endswith('.previous'):
        os._exit(77)
module.os.replace = crash
module.download_model()
'''
            result = subprocess.run([sys.executable, '-B', '-c', child, str(root)],
                                    cwd=ROOT / 'app', capture_output=True, text=True, timeout=20)
            self.assertEqual(77, result.returncode, result.stderr)
            self.assertFalse(target.exists())
            backups = list((root / 'models').glob('*.previous'))
            self.assertEqual(1, len(backups))
            self.assertEqual(b'prior bundle', (backups[0] / 'old').read_bytes())
            module = self.load(root)
            def offline(**kwargs):
                self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
                raise OSError('synthetic offline')
            with patch.object(module, 'snapshot_download', side_effect=offline) as download, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            download.assert_called_once()
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())

    def test_post_publish_backup_cleanup_failure_warns_without_false_download_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            module = self.load(root)
            original = module.shutil.rmtree
            def remove(path, *args, **kwargs):
                if str(path).endswith('.previous'):
                    raise PermissionError('backup cleanup refused')
                return original(path, *args, **kwargs)
            output = io.StringIO()
            with patch.object(module.shutil, 'rmtree', side_effect=remove), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(0, module.download_model())
            self.assertEqual(b'fixture weights', (target / 'model.safetensors').read_bytes())
            backups = list((root / 'models').glob('*.previous'))
            self.assertEqual(1, len(backups))
            self.assertEqual(b'prior bundle', (backups[0] / 'old').read_bytes())
            self.assertIn('WARNING', output.getvalue())
            self.assertIn(str(backups[0]), output.getvalue())
            self.assertIn('SUCCESS', output.getvalue())
            self.assertNotIn('✗ ERROR', output.getvalue())

    def load(self, root, failure=None, source=None):
        target = root / 'models/whisper-base'
        published_before = {p.name:p.read_bytes() for p in target.glob('*') if p.is_file()}
        def assert_unpublished():
            assert published_before == {p.name:p.read_bytes() for p in target.glob('*') if p.is_file()}
        class Model:
            def save_pretrained(self, path):
                assert_unpublished()
                Path(path,'config.json').write_text('fixture config')
                if failure == 'weights': raise OSError('weights interrupted')
                Path(path,'model.safetensors').write_bytes(b'fixture weights')
            def parameters(self): return [object()]
        class Processor:
            def save_pretrained(self, path):
                assert_unpublished()
                Path(path,'tokenizer_config.json').write_text('fixture tokenizer')
                if failure == 'processor': raise OSError('processor interrupted')
        transformers = types.ModuleType('transformers')
        transformers.AutoModelForSpeechSeq2Seq = types.SimpleNamespace(from_pretrained=lambda *_args,**_kwargs:Model())
        transformers.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_args,**_kwargs:Processor())
        hub = types.ModuleType('huggingface_hub')
        def snapshot_download(repo_id, local_dir, allow_patterns, revision=None):
            assert repo_id == 'openai/whisper-base'
            assert set(allow_patterns) == {'*.json', '*.txt', 'model.safetensors'}
            assert isinstance(revision, str) and len(revision) == 40
            Model().save_pretrained(local_dir)
            return local_dir
        hub.snapshot_download = snapshot_download
        module=types.ModuleType('download_fixture');module.__file__=str(root/'download_model.py')
        with patch.dict(sys.modules,{'transformers':transformers,'huggingface_hub':hub}):
            exec(compile(source or (ROOT/'download_model.py').read_text(),module.__file__,'exec'),module.__dict__)
        return module

    def test_failed_model_or_processor_save_never_publishes_or_damages_prior_bundle(self):
        for previous in (False, True):
            for failure in ('weights','processor'):
                with self.subTest(previous=previous,failure=failure), tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp);target=root/'models/whisper-base'
                    if previous:
                        target.mkdir(parents=True);(target/'old').write_bytes(b'prior bundle')
                    module=self.load(root,failure)
                    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(1,module.download_model())
                    if previous: self.assertEqual([('old',b'prior bundle')],[(p.name,p.read_bytes()) for p in target.iterdir()])
                    else: self.assertFalse(target.exists())
                    self.assertEqual([],list((root/'models').glob('.whisper-base-download-*')))

    def test_success_publishes_both_files_and_failed_replace_restores_previous(self):
        for fail_replace in (False,True):
            with self.subTest(fail_replace=fail_replace),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);target=root/'models/whisper-base';target.mkdir(parents=True)
                (target/'old').write_bytes(b'prior bundle')
                module=self.load(root)
                real_replace=os.replace
                def replace(source,destination):
                    if fail_replace and Path(destination)==target and not str(source).endswith('.previous'):
                        raise PermissionError('publication blocked')
                    return real_replace(source,destination)
                with patch.object(module.os,'replace',side_effect=replace), \
                     contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(1 if fail_replace else 0,module.download_model())
                if fail_replace: self.assertEqual(b'prior bundle',(target/'old').read_bytes())
                else: self.assertEqual({'config.json','model.safetensors','tokenizer_config.json'},{p.name for p in target.iterdir()})
                self.assertEqual([],list((root/'models').glob('.whisper-base-download-*')))

    def test_failed_rollback_preserves_previous_bundle_with_visible_recovery_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=root/'models/whisper-base';target.mkdir(parents=True)
            (target/'old').write_bytes(b'prior bundle')
            module=self.load(root); real_replace=os.replace
            def replace(source,destination):
                if Path(destination)==target: raise PermissionError('destination blocked')
                return real_replace(source,destination)
            output=io.StringIO()
            with patch.object(module.os,'replace',side_effect=replace), \
                 contextlib.redirect_stdout(output),contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1,module.download_model())
            backups=list((root/'models').glob('*.previous'))
            self.assertEqual(1,len(backups));self.assertEqual(b'prior bundle',(backups[0]/'old').read_bytes())
            self.assertIn(str(backups[0]),output.getvalue())

    def test_native_cli_processor_failure_leaves_no_final_directory(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'download_model.py').write_text((ROOT/'download_model.py').read_text())
            (root/'app').mkdir()
            (root/'app/windows_file_identity.py').write_text((ROOT/'app/windows_file_identity.py').read_text())
            (root/'app/model_revisions.json').write_text((ROOT/'app/model_revisions.json').read_text())
            (root/'transformers.py').write_text('''from pathlib import Path
class Model:
    def save_pretrained(self,path):
        Path(path,'config.json').write_text('fixture')
        Path(path,'model.safetensors').write_bytes(b'fixture')
    def parameters(self):return [1]
class Processor:
    def save_pretrained(self,path):
        Path(path,'tokenizer_config.json').write_text('partial')
        raise OSError('processor interrupted')
class AutoModelForSpeechSeq2Seq:
    @staticmethod
    def from_pretrained(*args,**kwargs):return Model()
class AutoProcessor:
    @staticmethod
    def from_pretrained(*args,**kwargs):return Processor()
''')
            (root/'huggingface_hub.py').write_text('''from pathlib import Path
def snapshot_download(repo_id,local_dir,allow_patterns,revision=None):
    assert isinstance(revision, str) and len(revision) == 40
    Path(local_dir,'config.json').write_text('fixture')
    Path(local_dir,'model.safetensors').write_bytes(b'fixture')
    return local_dir
''')
            # The copied CLI uses the checkout's shared output helper and its imports.
            env = dict(os.environ, PYTHONPATH=str(ROOT / 'app'), PYTHONIOENCODING='cp1252', PYTHONUTF8='0')
            result=subprocess.run([sys.executable,'download_model.py'],cwd=root,capture_output=True,
                                  encoding='cp1252',env=env,timeout=20)
            self.assertEqual(1,result.returncode,result.stderr)
            self.assertIn(r'\u2713 Model weights downloaded', result.stdout)
            self.assertIn(r'\u2717 ERROR: processor interrupted', result.stdout)
            self.assertIn('OSError: processor interrupted', result.stderr)
            self.assertIn('processor interrupted',result.stdout)
            self.assertFalse((root/'models/whisper-base').exists())
            self.assertEqual([],list((root/'models').iterdir()))

    def _assert_failed_receipt_write_case(self, failure):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            receipt = target.parent / '.whisper-base-replacement.json'
            backup = target.parent / '.whisper-base.previous'
            module = self.load(root)

            real_dump = module.json.dump
            real_fdopen = module.os.fdopen
            real_fsync = module.os.fsync
            real_mkstemp = module.tempfile.mkstemp
            fsync_calls = []
            opened_fds = []

            def failing_dump(obj, stream, *args, **kwargs):
                if failure == 'dump_before_write':
                    raise OSError(errno.ENOSPC, 'No space left on device')
                if failure == 'dump_partial_write':
                    stream.write('[1, ')
                    stream.flush()
                    raise OSError(errno.ENOSPC, 'disk full mid-write')
                return real_dump(obj, stream, *args, **kwargs)

            def tracked_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                opened_fds.append(fd)
                return fd, path

            class _FailingFlushStream:
                def __init__(self, inner):
                    self._inner = inner

                def write(self, data):
                    return self._inner.write(data)

                def flush(self):
                    raise OSError(errno.ENOSPC, 'flush failed')

                def fileno(self):
                    return self._inner.fileno()

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

            def failing_fdopen(fd, *args, **kwargs):
                if failure == 'fdopen':
                    raise OSError('fdopen failed')
                stream = real_fdopen(fd, *args, **kwargs)
                if failure == 'flush':
                    return _FailingFlushStream(stream)
                return stream

            def failing_fsync(fd):
                fsync_calls.append(fd)
                if failure == 'fsync_file' and len(fsync_calls) == 1:
                    raise OSError(errno.EIO, 'file fsync failed')
                if failure == 'fsync_dir' and len(fsync_calls) == 2:
                    raise OSError(errno.EIO, 'dir fsync failed')
                return real_fsync(fd)

            ctx = (_posix_publish_context(module, target.parent)
                   if failure == 'fsync_dir' else contextlib.nullcontext())
            with ctx, \
                    patch.object(module.json, 'dump', side_effect=failing_dump), \
                    patch.object(module.tempfile, 'mkstemp', side_effect=tracked_mkstemp), \
                    patch.object(module.os, 'fdopen', side_effect=failing_fdopen), \
                    patch.object(module.os, 'fsync', side_effect=failing_fsync), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())

            self.assertFalse(os.path.lexists(receipt))
            self.assertFalse(os.path.lexists(backup))
            self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))
            self.assertEqual([], list(target.parent.glob('.whisper-base-download-*')))
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
            if failure == 'fdopen':
                self.assertEqual(1, len(opened_fds))
                with self.assertRaises(OSError):
                    os.fstat(opened_fds[0])

            # A subsequent run succeeds cleanly instead of failing in recovery.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(0, module.download_model())
            self.assertEqual(
                {'config.json', 'model.safetensors', 'tokenizer_config.json'},
                {p.name for p in target.iterdir()},
            )
            self.assertFalse(os.path.lexists(receipt))
            self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))

    def test_failed_receipt_write_leaves_no_receipt_or_temp_and_allows_retry(self):
        for failure in ('dump_before_write', 'dump_partial_write', 'flush',
                        'fsync_file', 'fsync_dir', 'fdopen'):
            with self.subTest(failure=failure):
                self._assert_failed_receipt_write_case(failure)

    def test_existing_receipt_collision_is_never_overwritten_and_cleans_temp(self):
        for kind in ('valid_json', 'corrupt_json', 'empty', 'dangling_symlink', 'live_symlink', 'directory'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                parent = root / 'models'
                parent.mkdir(parents=True)
                receipt = parent / '.whisper-base-replacement.json'
                live_target = parent / 'live-target'
                if kind == 'valid_json':
                    receipt.write_text('[1, 2]', encoding='utf-8')
                elif kind == 'corrupt_json':
                    receipt.write_text('{', encoding='utf-8')
                elif kind == 'empty':
                    receipt.write_bytes(b'')
                elif kind == 'dangling_symlink':
                    create_test_symlink_or_skip(receipt, parent / 'missing-target')
                elif kind == 'live_symlink':
                    live_target.write_text('keep-target', encoding='utf-8')
                    create_test_symlink_or_skip(receipt, live_target)
                elif kind == 'directory':
                    receipt.mkdir()
                    (receipt / 'marker').write_bytes(b'keep')

                before_stat = os.lstat(receipt)
                module = self.load(root)
                with self.assertRaises(FileExistsError):
                    module.write_recovery_receipt(receipt, [9, 99])

                after_stat = os.lstat(receipt)
                self.assertEqual((before_stat.st_dev, before_stat.st_ino),
                                 (after_stat.st_dev, after_stat.st_ino))
                if kind == 'valid_json':
                    self.assertEqual('[1, 2]', receipt.read_text(encoding='utf-8'))
                elif kind == 'corrupt_json':
                    self.assertEqual('{', receipt.read_text(encoding='utf-8'))
                elif kind == 'empty':
                    self.assertEqual(b'', receipt.read_bytes())
                elif kind == 'dangling_symlink':
                    self.assertTrue(os.path.islink(receipt))
                    self.assertEqual(str(parent / 'missing-target'), os.readlink(receipt))
                elif kind == 'live_symlink':
                    self.assertTrue(os.path.islink(receipt))
                    self.assertEqual('keep-target', live_target.read_text(encoding='utf-8'))
                elif kind == 'directory':
                    self.assertTrue(receipt.is_dir())
                    self.assertEqual(b'keep', (receipt / 'marker').read_bytes())
                self.assertEqual([], list(parent.glob('.whisper-base-replacement-*.tmp')))

        # End-to-end race: another receipt appears after recovery check and before publication.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            receipt = target.parent / '.whisper-base-replacement.json'
            module = self.load(root)
            real_snapshot = module.snapshot_download

            def raced_snapshot(*args, **kwargs):
                result = real_snapshot(*args, **kwargs)
                receipt.write_text('{"concurrent": true}', encoding='utf-8')
                return result

            with patch.object(module, 'snapshot_download', side_effect=raced_snapshot), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            self.assertEqual('{"concurrent": true}', receipt.read_text(encoding='utf-8'))
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
            self.assertFalse((target.parent / '.whisper-base.previous').exists())
            self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))

            # Next run still fails closed in recover_previous_model on the existing corrupt receipt.
            output = io.StringIO()
            with patch.object(module, 'snapshot_download') as download, \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            download.assert_not_called()
            self.assertIn('Recovery blocked', output.getvalue())
            self.assertEqual('{"concurrent": true}', receipt.read_text(encoding='utf-8'))

    def test_hardlink_unsupported_fallback_preserves_collision_safety_and_cleanup(self):
        for link_exc in (
            OSError(errno.EPERM, 'Operation not permitted'),
            OSError(errno.ENOTSUP, 'Operation not supported'),
            OSError(errno.EXDEV, 'Invalid cross-device link'),
            NotImplementedError('hard links unsupported'),
        ):
            with self.subTest(exc=f'{type(link_exc).__name__}:{getattr(link_exc, "errno", None)}'), \
                    tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = root / 'models/whisper-base'
                target.mkdir(parents=True)
                (target / 'old').write_bytes(b'prior bundle')
                receipt = target.parent / '.whisper-base-replacement.json'
                module = self.load(root)

                # Happy path publishes atomically via _rename_noreplace with no empty reservation.
                with _posix_publish_context(module, target.parent), \
                        patch.object(module.os, 'link', side_effect=link_exc), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(0, module.download_model())
                self.assertEqual(b'fixture weights', (target / 'model.safetensors').read_bytes())
                self.assertFalse(os.path.lexists(receipt))
                self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))

                # Existing receipt collisions (file, dangling symlink, directory) never overwrite.
                for kind in ('file', 'dangling_symlink', 'directory'):
                    with self.subTest(collision=kind):
                        if kind == 'file':
                            receipt.write_text('keep-me', encoding='utf-8')
                        elif kind == 'dangling_symlink':
                            create_test_symlink_or_skip(receipt, target.parent / 'missing-target')
                        else:
                            receipt.mkdir()
                            (receipt / 'marker').write_bytes(b'keep')
                        before_stat = os.lstat(receipt)
                        with _posix_publish_context(module, target.parent), \
                                patch.object(module.os, 'link', side_effect=link_exc), \
                                self.assertRaises(FileExistsError):
                            module.write_recovery_receipt(receipt, [7, 8])
                        after_stat = os.lstat(receipt)
                        self.assertEqual((before_stat.st_dev, before_stat.st_ino),
                                         (after_stat.st_dev, after_stat.st_ino))
                        if kind == 'file':
                            self.assertEqual('keep-me', receipt.read_text(encoding='utf-8'))
                            receipt.unlink()
                        elif kind == 'dangling_symlink':
                            self.assertTrue(os.path.islink(receipt))
                            receipt.unlink()
                        else:
                            self.assertEqual(b'keep', (receipt / 'marker').read_bytes())
                            (receipt / 'marker').unlink()
                            receipt.rmdir()
                        self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))

                # Failure or unavailability of _rename_noreplace fails closed with no empty receipt.
                with _posix_publish_context(module, target.parent), \
                        patch.object(module.os, 'link', side_effect=link_exc), \
                        patch.object(module, '_rename_noreplace',
                                     side_effect=OSError(errno.ENOTSUP, 'noreplace unsupported')), \
                        self.assertRaises(OSError):
                    module.write_recovery_receipt(receipt, [7, 8])
                self.assertFalse(os.path.lexists(receipt))
                self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))

        # Non-unsupported os.link errors must not silently fall back.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / 'models'
            parent.mkdir(parents=True)
            receipt = parent / '.whisper-base-replacement.json'
            module = self.load(root)
            with _posix_publish_context(module, parent), \
                    patch.object(module.os, 'link', side_effect=OSError(errno.EIO, 'link io error')), \
                    patch.object(module, '_rename_noreplace') as rename_mock, \
                    self.assertRaises(OSError):
                module.write_recovery_receipt(receipt, [7, 8])
            rename_mock.assert_not_called()
            self.assertFalse(os.path.lexists(receipt))
            self.assertEqual([], list(parent.glob('.whisper-base-replacement-*.tmp')))

        # Process death right after fallback publish leaves a complete receipt (never 0 bytes).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            receipt = target.parent / '.whisper-base-replacement.json'
            child = '''import errno, os, sys
from pathlib import Path
from unittest.mock import patch
from tests.test_model_download_publication import ModelDownloadPublicationTests, _posix_publish_context
root = Path(sys.argv[1])
module = ModelDownloadPublicationTests().load(root)
with _posix_publish_context(module, root / 'models'):
    real_rename_noreplace = module._rename_noreplace
    def crash_after_publish(src, dst):
        real_rename_noreplace(src, dst)
        os._exit(77)
    with patch.object(module.os, 'link', side_effect=OSError(errno.EPERM, 'no hardlinks')), \\
            patch.object(module, '_rename_noreplace', side_effect=crash_after_publish):
        module.download_model()
'''
            result = subprocess.run([sys.executable, '-B', '-c', child, str(root)],
                                    cwd=ROOT / 'app', capture_output=True, text=True, timeout=20)
            self.assertEqual(77, result.returncode, result.stderr)
            self.assertTrue(os.path.lexists(receipt))
            self.assertGreater(receipt.stat().st_size, 0)
            self.assertEqual([], list(target.parent.glob('.whisper-base-replacement-*.tmp')))
            module = self.load(root)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(0, module.download_model())
            self.assertFalse(os.path.lexists(receipt))

    def test_windows_receipt_publish_uses_exclusive_rename_and_skips_dir_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / 'models'
            parent.mkdir(parents=True)
            receipt = parent / '.whisper-base-replacement.json'
            module = self.load(root)
            real_rename = os.rename
            real_open = os.open
            opened_paths = []

            def windows_rename(src, dst):
                if os.path.lexists(dst):
                    raise FileExistsError(errno.EEXIST, 'File exists', dst)
                return real_rename(src, dst)

            def tracked_open(path, *args, **kwargs):
                opened_paths.append(os.fspath(path))
                return real_open(path, *args, **kwargs)

            with patch.object(module.os, 'name', 'nt'), \
                    patch.object(module.os, 'rename', side_effect=windows_rename), \
                    patch.object(module.os, 'link', side_effect=AssertionError('os.link unused on nt')), \
                    patch.object(module.os, 'open', side_effect=tracked_open):
                module.write_recovery_receipt(receipt, [55, 66])
                self.assertEqual([55, 66], json.loads(receipt.read_text(encoding='utf-8')))
                self.assertNotIn(str(parent), opened_paths)
                self.assertEqual([], list(parent.glob('.whisper-base-replacement-*.tmp')))

                # Second write fails closed with FileExistsError and preserves first receipt.
                with self.assertRaises(FileExistsError):
                    module.write_recovery_receipt(receipt, [77, 88])
                self.assertEqual([55, 66], json.loads(receipt.read_text(encoding='utf-8')))
                self.assertEqual([], list(parent.glob('.whisper-base-replacement-*.tmp')))

    def test_unsupported_dir_sync_errno_is_ignored_while_io_error_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / 'models'
            parent.mkdir(parents=True)
            receipt = parent / '.whisper-base-replacement.json'
            module = self.load(root)
            real_fsync = module.os.fsync
            calls = []

            def einval_dir_fsync(fd):
                calls.append(fd)
                if len(calls) == 2:
                    raise OSError(errno.EINVAL, 'directory fsync unsupported')
                return real_fsync(fd)

            with _posix_publish_context(module, parent), \
                    patch.object(module.os, 'fsync', side_effect=einval_dir_fsync):
                module.write_recovery_receipt(receipt, [3, 4])
            self.assertEqual([3, 4], json.loads(receipt.read_text(encoding='utf-8')))
            self.assertEqual(2, len(calls))

            receipt.unlink()
            calls.clear()

            def eio_dir_fsync(fd):
                calls.append(fd)
                if len(calls) == 2:
                    raise OSError(errno.EIO, 'directory fsync io error')
                return real_fsync(fd)

            with _posix_publish_context(module, parent), \
                    patch.object(module.os, 'fsync', side_effect=eio_dir_fsync), \
                    self.assertRaises(OSError):
                module.write_recovery_receipt(receipt, [3, 4])
            self.assertFalse(os.path.lexists(receipt))
            self.assertEqual([], list(parent.glob('.whisper-base-replacement-*.tmp')))

            # EBADF from directory fsync indicates a descriptor bug, not an unsupported filesystem.
            calls.clear()

            def ebadf_dir_fsync(fd):
                calls.append(fd)
                if len(calls) == 2:
                    raise OSError(errno.EBADF, 'bad descriptor')
                return real_fsync(fd)

            with _posix_publish_context(module, parent), \
                    patch.object(module.os, 'fsync', side_effect=ebadf_dir_fsync), \
                    self.assertRaises(OSError):
                module.write_recovery_receipt(receipt, [3, 4])
            self.assertFalse(os.path.lexists(receipt))

            # EIO opening the parent directory must raise and clean up the published receipt.
            real_open = module.os.open

            def eio_dir_open(path, *args, **kwargs):
                if os.fspath(path) == os.fspath(parent):
                    raise OSError(errno.EIO, 'dir open io error')
                return real_open(path, *args, **kwargs)

            with _posix_publish_context(module, parent), \
                    patch.object(module.os, 'open', side_effect=eio_dir_open), \
                    self.assertRaises(OSError):
                module.write_recovery_receipt(receipt, [3, 4])
            self.assertFalse(os.path.lexists(receipt))
            self.assertEqual([], list(parent.glob('.whisper-base-replacement-*.tmp')))

    def test_rename_noreplace_platform_dispatch_and_unlink_rollback_sync(self):
        import ctypes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / 'models'
            parent.mkdir(parents=True)
            receipt = parent / '.whisper-base-replacement.json'
            module = self.load(root)

            # Embedded NUL bytes are refused before calling libc.
            with patch.object(ctypes, 'CDLL', side_effect=AssertionError('CDLL should not run')), \
                    self.assertRaises(ValueError):
                module._rename_noreplace(str(parent / 'a\0b'), str(receipt))
            with patch.object(ctypes, 'CDLL', side_effect=AssertionError('CDLL should not run')), \
                    self.assertRaises(ValueError):
                module._rename_noreplace(str(parent / 'a'), str(parent / 'bad\0name'))

            # Unsupported platforms fail closed with ENOTSUP without calling CDLL(None).
            for platform_name in ('win32', 'freebsd14'):
                with self.subTest(platform=platform_name), \
                        patch.object(module.sys, 'platform', platform_name), \
                        patch.object(ctypes, 'CDLL', side_effect=AssertionError('CDLL should not run')), \
                        self.assertRaises(OSError) as cm:
                    module._rename_noreplace(str(parent / 'src'), str(receipt))
                self.assertEqual(errno.ENOTSUP, cm.exception.errno)

            # Missing libc symbol fails closed with ENOTSUP.
            with patch.object(module.sys, 'platform', 'linux'), \
                    patch.object(ctypes, 'CDLL', return_value=types.SimpleNamespace()), \
                    self.assertRaises(OSError) as cm:
                module._rename_noreplace(str(parent / 'src'), str(receipt))
            self.assertEqual(errno.ENOTSUP, cm.exception.errno)

            # Simulated macOS uses renamex_np(src, dst, RENAME_EXCL=4) and maps EEXIST / ENOTSUP.
            calls = []

            class _FakeDarwinFn:
                def __init__(self, rc, err):
                    self.rc = rc
                    self.err = err
                    self.argtypes = None
                    self.restype = None

                def __call__(self, *args):
                    calls.append((args, self.argtypes, self.restype))
                    ctypes.set_errno(self.err)
                    return self.rc

            ok_fn = _FakeDarwinFn(0, 0)
            with patch.object(module.sys, 'platform', 'darwin'), \
                    patch.object(ctypes, 'CDLL', return_value=types.SimpleNamespace(renamex_np=ok_fn)):
                module._rename_noreplace(str(parent / 'src'), str(receipt))
            self.assertEqual(1, len(calls))
            self.assertEqual((os.fsencode(str(parent / 'src')), os.fsencode(str(receipt)), 4), calls[0][0])
            self.assertEqual((ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint), calls[0][1])
            self.assertIs(ctypes.c_int, calls[0][2])

            eexist_fn = _FakeDarwinFn(-1, errno.EEXIST)
            with patch.object(module.sys, 'platform', 'darwin'), \
                    patch.object(ctypes, 'CDLL', return_value=types.SimpleNamespace(renamex_np=eexist_fn)), \
                    self.assertRaises(FileExistsError):
                module._rename_noreplace(str(parent / 'src'), str(receipt))

            enotsup_fn = _FakeDarwinFn(-1, errno.ENOTSUP)
            with patch.object(module.sys, 'platform', 'darwin'), \
                    patch.object(ctypes, 'CDLL', return_value=types.SimpleNamespace(renamex_np=enotsup_fn)), \
                    self.assertRaises(OSError) as cm:
                module._rename_noreplace(str(parent / 'src'), str(receipt))
            self.assertEqual(errno.ENOTSUP, cm.exception.errno)

            # Failing os.unlink(temp_path) after os.link rolls back destination AND syncs parent dir.
            real_unlink = module.os.unlink
            sync_calls = []
            real_sync = module._sync_directory

            def fail_tmp_unlink(path):
                if str(path).endswith('.tmp'):
                    raise OSError(errno.EIO, 'unlink temp failed')
                return real_unlink(path)

            def track_sync(path):
                sync_calls.append(os.fspath(path))
                return real_sync(path)

            with _posix_publish_context(module, parent), \
                    patch.object(module.os, 'unlink', side_effect=fail_tmp_unlink), \
                    patch.object(module, '_sync_directory', side_effect=track_sync), \
                    self.assertRaises(OSError):
                module.write_recovery_receipt(receipt, [3, 4])
            self.assertFalse(os.path.lexists(receipt))
            self.assertEqual([os.fspath(parent)], sync_calls)

    def test_backup_rename_failure_cleans_receipt_before_move_and_preserves_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            receipt = target.parent / '.whisper-base-replacement.json'
            module = self.load(root)
            output = io.StringIO()
            dir_sync_calls = []
            real_sync = module._sync_directory

            def tracked_sync(path):
                dir_sync_calls.append(os.fspath(path))
                return real_sync(path)

            with patch.object(module.os, 'replace', side_effect=PermissionError('model locked')), \
                    patch.object(module, '_sync_directory', side_effect=tracked_sync), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())

            self.assertFalse(os.path.lexists(receipt))
            self.assertFalse((target.parent / '.whisper-base.previous').exists())
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
            self.assertEqual(2, len(dir_sync_calls))
            self.assertNotIn('Previous download retained for recovery', output.getvalue())

            # Retry succeeds cleanly once the lock clears.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(0, module.download_model())
            self.assertEqual(b'fixture weights', (target / 'model.safetensors').read_bytes())

        # If backup already materialized before an exception, keep the receipt so recovery still works.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            receipt = target.parent / '.whisper-base-replacement.json'
            backup = target.parent / '.whisper-base.previous'
            module = self.load(root)
            real_replace = module.os.replace

            def move_then_raise(src, dst):
                real_replace(src, dst)
                if str(dst).endswith('.previous'):
                    raise OSError('interrupted after backup move')

            with patch.object(module.os, 'replace', side_effect=move_then_raise), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())

            self.assertTrue(os.path.lexists(receipt))
            self.assertTrue(backup.is_dir())
            self.assertFalse(target.exists())

            with patch.object(module, 'snapshot_download', side_effect=OSError('offline')), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(1, module.download_model())
            self.assertEqual(b'prior bundle', (target / 'old').read_bytes())
            self.assertFalse(os.path.lexists(receipt))
            self.assertFalse(os.path.lexists(backup))

    def test_receipt_publish_fsync_order_and_empty_receipt_still_rejected_by_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'models/whisper-base'
            target.mkdir(parents=True)
            (target / 'old').write_bytes(b'prior bundle')
            receipt = target.parent / '.whisper-base-replacement.json'
            module = self.load(root)
            events = []
            real_fsync = module.os.fsync
            real_link = module.os.link
            real_rename = module.os.rename
            real_replace = module.os.replace

            def tracked_fsync(fd):
                published = 'link' in events or 'rename' in events
                events.append('dir_fsync' if published else 'file_fsync')
                return real_fsync(fd)

            def tracked_link(src, dst):
                # Temp file must already hold complete valid JSON before becoming receipt_path.
                payload = json.loads(Path(src).read_text(encoding='utf-8'))
                self.assertEqual(module.get_recovery_identity(target), payload)
                events.append('link')
                return real_link(src, dst)

            def tracked_rename(src, dst):
                payload = json.loads(Path(src).read_text(encoding='utf-8'))
                self.assertEqual(module.get_recovery_identity(target), payload)
                events.append('rename')
                return real_rename(src, dst)

            def tracked_replace(src, dst):
                if str(dst).endswith('.previous'):
                    events.append('move_to_backup')
                return real_replace(src, dst)

            with patch.object(module.os, 'fsync', side_effect=tracked_fsync), \
                    patch.object(module.os, 'link', side_effect=tracked_link), \
                    patch.object(module.os, 'rename', side_effect=tracked_rename), \
                    patch.object(module.os, 'replace', side_effect=tracked_replace), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(0, module.download_model())

            expected = (['file_fsync', 'rename', 'move_to_backup']
                        if os.name == 'nt'
                        else ['file_fsync', 'link', 'dir_fsync', 'move_to_backup'])
            self.assertEqual(expected, events)

            # Genuinely empty receipt on disk is still rejected fail-closed by recover_previous_model.
            receipt.write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'Recovery blocked'):
                module.recover_previous_model(
                    str(target), str(target.parent / '.whisper-base.previous'), str(receipt))
            self.assertTrue(receipt.exists())


class ModelDownloadReceiptPropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._root = Path(cls._tmpdir.name)
        cls._module = ModelDownloadPublicationTests().load(cls._root)
        cls._counter = 0

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def _fresh_dir(self):
        type(self)._counter += 1
        case_dir = self._root / f'prop_{type(self)._counter}'
        case_dir.mkdir(parents=True)
        return case_dir

    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @example(dev=0, ino=1, fail_stage='dump_partial')
    @given(
        dev=st.integers(min_value=0, max_value=(1 << 63) - 1),
        ino=st.integers(min_value=1, max_value=(1 << 63) - 1),
        fail_stage=st.sampled_from((
            'none', 'dump_empty', 'dump_partial', 'flush',
            'fsync_file', 'link_io', 'unlink_temp', 'fsync_dir',
            'dir_open_io', 'fallback_rename_error',
        )),
    )
    def test_property_receipt_write_is_atomic_across_identities_and_failures(
        self, dev, ino, fail_stage
    ):
        case_dir = self._fresh_dir()
        receipt = case_dir / '.whisper-base-replacement.json'
        identity = [dev, ino]
        module = self._module

        real_dump = module.json.dump
        real_fdopen = module.os.fdopen
        real_fsync = module.os.fsync
        real_link = module.os.link
        real_unlink = module.os.unlink
        real_open = module.os.open
        real_rename_noreplace = module._rename_noreplace
        fsync_count = 0

        def wrapped_dump(obj, stream, *args, **kwargs):
            if fail_stage == 'dump_empty':
                raise OSError(errno.ENOSPC, 'full')
            if fail_stage == 'dump_partial':
                stream.write('[')
                stream.flush()
                raise OSError(errno.ENOSPC, 'partial')
            return real_dump(obj, stream, *args, **kwargs)

        class _FailFlush:
            def __init__(self, inner):
                self._inner = inner

            def write(self, data):
                return self._inner.write(data)

            def flush(self):
                raise OSError(errno.ENOSPC, 'flush')

            def fileno(self):
                return self._inner.fileno()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        def wrapped_fdopen(fd, *args, **kwargs):
            stream = real_fdopen(fd, *args, **kwargs)
            return _FailFlush(stream) if fail_stage == 'flush' else stream

        def wrapped_fsync(fd):
            nonlocal fsync_count
            fsync_count += 1
            if fail_stage == 'fsync_file' and fsync_count == 1:
                raise OSError(errno.EIO, 'file fsync')
            if fail_stage == 'fsync_dir' and fsync_count == 2:
                raise OSError(errno.EIO, 'dir fsync')
            return real_fsync(fd)

        def wrapped_link(src, dst):
            if fail_stage == 'link_io':
                raise OSError(errno.EIO, 'link io')
            if fail_stage == 'fallback_rename_error':
                raise OSError(errno.EPERM, 'no hardlinks')
            return real_link(src, dst)

        def wrapped_unlink(path):
            if fail_stage == 'unlink_temp' and str(path).endswith('.tmp'):
                raise OSError(errno.EIO, 'unlink temp failed')
            return real_unlink(path)

        def wrapped_open(path, *args, **kwargs):
            if fail_stage == 'dir_open_io' and os.fspath(path) == os.fspath(case_dir):
                raise OSError(errno.EIO, 'dir open failed')
            return real_open(path, *args, **kwargs)

        def wrapped_rename_noreplace(src, dst):
            if fail_stage == 'fallback_rename_error':
                raise OSError(errno.EIO, 'noreplace failed')
            return real_rename_noreplace(src, dst)

        ctx = (_posix_publish_context(module, case_dir)
               if fail_stage in ('link_io', 'unlink_temp', 'fsync_dir', 'dir_open_io', 'fallback_rename_error')
               else contextlib.nullcontext())
        with ctx, \
                patch.object(module.json, 'dump', side_effect=wrapped_dump), \
                patch.object(module.os, 'fdopen', side_effect=wrapped_fdopen), \
                patch.object(module.os, 'fsync', side_effect=wrapped_fsync), \
                patch.object(module.os, 'link', side_effect=wrapped_link), \
                patch.object(module.os, 'unlink', side_effect=wrapped_unlink), \
                patch.object(module.os, 'open', side_effect=wrapped_open), \
                patch.object(module, '_rename_noreplace', side_effect=wrapped_rename_noreplace):
            if fail_stage == 'none':
                module.write_recovery_receipt(receipt, identity)
                self.assertTrue(receipt.is_file())
                self.assertEqual(identity, json.loads(receipt.read_text(encoding='utf-8')))
            else:
                with self.assertRaises(OSError):
                    module.write_recovery_receipt(receipt, identity)
                self.assertFalse(os.path.lexists(receipt))
        if fail_stage != 'unlink_temp':
            self.assertEqual([], list(case_dir.glob('.whisper-base-replacement-*.tmp')))

    @given(
        existing=st.binary(min_size=0, max_size=256),
        dev=st.integers(min_value=0, max_value=(1 << 63) - 1),
        ino=st.integers(min_value=1, max_value=(1 << 63) - 1),
        use_fallback=st.booleans(),
    )
    def test_property_existing_receipt_never_overwritten_or_removed(
        self, existing, dev, ino, use_fallback
    ):
        case_dir = self._fresh_dir()
        receipt = case_dir / '.whisper-base-replacement.json'
        receipt.write_bytes(existing)
        before_stat = os.lstat(receipt)
        module = self._module

        ctx = _posix_publish_context(module, case_dir) if use_fallback else contextlib.nullcontext()
        link_patch = (
            patch.object(module.os, 'link', side_effect=OSError(errno.EPERM, 'no hardlinks'))
            if use_fallback else contextlib.nullcontext()
        )
        with ctx, link_patch, self.assertRaises(FileExistsError):
            module.write_recovery_receipt(receipt, [dev, ino])

        after_stat = os.lstat(receipt)
        self.assertEqual((before_stat.st_dev, before_stat.st_ino),
                         (after_stat.st_dev, after_stat.st_ino))
        self.assertEqual(existing, receipt.read_bytes())
        self.assertEqual([], list(case_dir.glob('.whisper-base-replacement-*.tmp')))
