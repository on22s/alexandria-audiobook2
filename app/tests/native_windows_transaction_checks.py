"""Native Windows transaction, archive and cancellation checks.

Run explicitly by the windows-owner CI job; unit discovery skips this module so
Linux shards never report these as skipped. See NATIVE_CHECKS.md.
"""
import contextlib
import ctypes
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _wrong_host_status():
    if sys.platform != 'win32':
        print('Native Windows transaction checks require Windows; nothing was verified.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__' and _wrong_host_status():
    raise SystemExit(2)


import numpy as np
import soundfile as sf

from sound_design_assets import SoundDesignAssetStore
import sound_design_uploads as uploads
from source_upload_stage import (OwnedSourceUploadStage, get_upload_stage_accounting,
                                 get_upload_stage_inventory)

from fastapi import FastAPI, HTTPException
import httpx
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests import test_saved_book_exports as saved_fixture
from tests import test_source_upload_publication as upload_fixture
import source_upload_publication as publication
from source_upload_stage import UploadPublicationHeldError
import book_recovery_archive as archive
import book_state_transaction as books
import ghislaine_book_path_identity
import ghislaine_book_journal
import ghislaine_book_exchange
import ghislaine_book_workspace_cleanup
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
import core
from routers import script, scripts_library
import windows_export_staging_directory as windows
from tests.test_script_publication_cancellation import PublicationCancellationTests


class NativeWindowsRecoveryQuotaTests(unittest.TestCase):
    def test_listing_retains_junction_and_hardlink_without_following_targets(self):
        for kind in ('junction', 'hardlink'):
            for candidate in (False, True):
                with self.subTest(kind=kind, candidate=candidate), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    storage = root / archive.ARCHIVE_DIR
                    storage.mkdir()
                    outside = root / 'foreign'
                    outside.mkdir()
                    sentinel = outside / 'sentinel'
                    sentinel.write_bytes(b'foreign evidence')
                    name = ('.pending-' + 'a' * 32 + '-' + 'b' * 32
                            if candidate else 'unknown')
                    unsafe = storage / name
                    if kind == 'junction':
                        subprocess.run(['cmd', '/c', 'mklink', '/J', str(unsafe), str(outside)],
                                       check=True, capture_output=True)
                    else:
                        os.link(sentinel, unsafe)
                    before = unsafe.lstat()
                    try:
                        listing = archive.list_recovery_records(root, quota_bytes=100000)
                        self.assertEqual(1, listing['unsafe_entries'])
                        self.assertFalse(listing['storage_complete'])
                        self.assertIsNone(listing['over_quota'])
                        self.assertEqual(0 if candidate else 1, listing['unrecognized_entries'])
                        if candidate:
                            self.assertEqual('needs_inspection', listing['records'][0]['status'])
                        else:
                            self.assertEqual([], listing['records'])
                        self.assertEqual(b'foreign evidence', sentinel.read_bytes())
                        self.assertEqual((before.st_dev, before.st_ino),
                                         (unsafe.lstat().st_dev, unsafe.lstat().st_ino))
                        refusal = ('does not accept file or directory aliases' if kind == 'junction'
                                   else 'unsafe artifact')
                        with self.assertRaisesRegex(ValueError, refusal):
                            archive._used_bytes(storage)
                        self.assertEqual(b'foreign evidence', sentinel.read_bytes())
                        self.assertEqual((before.st_dev, before.st_ino),
                                         (unsafe.lstat().st_dev, unsafe.lstat().st_ino))
                    finally:
                        if kind == 'junction':
                            os.rmdir(unsafe)

    def test_listing_marks_nested_junction_candidate_as_needing_inspection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            storage = root / archive.ARCHIVE_DIR
            identity = 'a' * 32
            stage_name = '.pending-' + identity + '-' + 'b' * 32
            payload = storage / stage_name / 'payload'
            payload.mkdir(parents=True)
            record = archive._marker_bytes(identity, stage_name, 'c' * 64)
            (storage / identity).write_bytes(record)
            (storage / ('prepared-' + identity)).write_bytes(record)
            before = archive.list_recovery_records(root, quota_bytes=10000)
            self.assertEqual('committed_unverified', before['records'][0]['status'])
            outside = root / 'outside'
            outside.mkdir()
            (outside / 'sentinel').write_bytes(b'foreign evidence')
            junction = payload / 'unknown'
            subprocess.run(['cmd', '/c', 'mklink', '/J', str(junction), str(outside)],
                           check=True, capture_output=True)
            try:
                listing = archive.list_recovery_records(root, quota_bytes=10000)
                self.assertEqual('needs_inspection', listing['records'][0]['status'])
                self.assertEqual(1, listing['unsafe_entries'])
                self.assertFalse(listing['storage_complete'])
                self.assertEqual(b'foreign evidence', (outside / 'sentinel').read_bytes())
            finally:
                os.rmdir(junction)

    def test_listing_blocks_nested_parent_replacement_during_proof_recheck(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'project'
            nested = root / archive.ARCHIVE_DIR / 'nested'
            nested.mkdir(parents=True)
            target = nested / 'file'
            target.write_bytes(b'local')
            parked = nested.parent / 'parked'
            original = archive._ensure_plain_path
            checks, blocked = [], []

            def replace_during_recheck(path, admitted):
                result = original(path, admitted)
                if Path(path) == target:
                    checks.append(True)
                    if len(checks) == 2:
                        try:
                            os.rename(nested, parked)
                        except PermissionError:
                            blocked.append(True)
                        else:
                            raise AssertionError('Listing allowed nested parent replacement')
                return result

            with patch.object(archive, '_ensure_plain_path', side_effect=replace_during_recheck):
                result = archive.list_recovery_records(root, quota_bytes=1024)

            self.assertEqual([True], blocked)
            self.assertEqual(5, result['storage_bytes'])
            self.assertTrue(nested.is_dir())

    def test_windows_verifier_accepts_valid_archive_with_nested_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'project'
            storage = root / archive.ARCHIVE_DIR
            identity = 'a' * 32
            stage_name = '.pending-' + identity + '-' + 'b' * 32
            payload = storage / stage_name / 'payload'
            payload.mkdir(parents=True)
            content = b'payload'
            (payload / '0').write_bytes(content)
            manifest = {'version': 1, 'id': identity, 'book_token': 'c' * 64,
                        'created_ns': 1, 'files': [{
                            'path': 'state.json', 'size': len(content),
                            'sha256': hashlib.sha256(content).hexdigest(),
                            'source_version': [1, 1, len(content), 1, 1], 'mode': 0o600}],
                        'bytes': len(content)}
            raw = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
            (storage / stage_name / 'manifest.json').write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            record = json.dumps({'version': 1, 'id': identity, 'stage': stage_name,
                                 'manifest_sha256': digest}, separators=(',', ':'))
            (storage / identity).write_text(record)
            (storage / ('prepared-' + identity)).write_text(record)

            result = archive.verify_recovery_archive(root, identity,
                expected_manifest_sha256=digest, quota_bytes=1024 * 1024)

            self.assertEqual(identity, result['id'])
            self.assertEqual(1, result['files'])
            self.assertEqual(len(content), result['bytes'])

    def test_verification_blocks_nested_payload_parent_replacement(self):
        import audio_take_history as audio
        import project_scope_files as scope
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'project'
            root.mkdir()
            storage = root / archive.ARCHIVE_DIR
            stage_name = '.pending-' + 'a' * 32 + '-' + 'b' * 32
            payload = storage / stage_name / 'payload'
            payload.mkdir(parents=True)
            (payload / '0').write_bytes(b'local payload')
            parked = storage / 'parked-payload'
            outside = Path(temporary) / 'outside'
            outside.mkdir()
            (outside / '0').write_bytes(b'external payload')
            original = audio._ensure_plain_path
            swapped, blocked = [], []

            def replace_after_path_check(path, admitted):
                result = original(path, admitted)
                if Path(path) == payload / '0' and not swapped:
                    try:
                        os.rename(payload, parked)
                    except PermissionError:
                        blocked.append(True)
                    else:
                        subprocess.run(['cmd', '/c', 'mklink', '/J', str(payload), str(outside)],
                                       check=True, capture_output=True)
                        swapped.append(True)
                return result
            try:
                from windows_export_staging_directory import (WindowsBookRoot,
                    guard_windows_book_move_parents)
                storage_info = storage.lstat()
                root_guard = WindowsBookRoot(storage, (storage_info.st_dev, storage_info.st_ino))
                placeholder = payload / '.recovery-verify-scan'
                with root_guard, \
                     guard_windows_book_move_parents(storage, placeholder, placeholder,
                                                     root_guard=root_guard), \
                     patch.object(audio, '_ensure_plain_path', side_effect=replace_after_path_check), \
                     patch.object(scope, '_ensure_plain_path', side_effect=replace_after_path_check):
                    scope.capture_scope_file(storage, stage_name + '/payload/0')
                self.assertTrue(blocked)
                self.assertEqual([], swapped)
            finally:
                if swapped and payload.exists():
                    os.rmdir(payload)

    def test_path_quota_scan_bounds_directory_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'a' / 'b' / 'c').mkdir(parents=True)
            with patch.object(archive, 'MAX_QUOTA_DEPTH', 2):
                with self.assertRaisesRegex(ValueError, 'directory depth limit'):
                    archive._used_bytes(root)

    def test_verification_guards_storage_during_receipt_read(self):
        import audio_take_history as audio
        import project_scope_files as scope
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'project'
            root.mkdir()
            storage, parked = root / archive.ARCHIVE_DIR, root / 'parked'
            storage.mkdir()
            identity = 'a' * 32
            (storage / ('prepared-' + identity)).write_bytes(b'local receipt')
            outside = Path(temporary) / 'outside'
            outside.mkdir()
            sentinel = outside / ('prepared-' + identity)
            sentinel.write_bytes(b'external')
            original = audio._ensure_plain_path
            checks, blocked = [], []
            def try_replace(path, admitted):
                result = original(path, admitted)
                if Path(path).name == 'prepared-' + identity:
                    checks.append(True)
                    if len(checks) == 2:
                        try:
                            os.rename(storage, parked)
                        except PermissionError:
                            blocked.append(True)
                        else:
                            raise AssertionError('Verification allowed archive replacement')
                return result
            with patch.object(audio, '_ensure_plain_path', side_effect=try_replace), \
                 patch.object(scope, '_ensure_plain_path', side_effect=try_replace):
                with self.assertRaises(ValueError):
                    archive.verify_recovery_archive(root, identity,
                        expected_manifest_sha256='b' * 64, quota_bytes=1024)
            self.assertEqual([True], blocked)
            self.assertEqual(b'external', sentinel.read_bytes())
            self.assertFalse(parked.exists())

    def test_quota_scan_rejects_junction_inserted_after_path_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            storage, outside = root / 'storage', root / 'outside'
            storage.mkdir()
            outside.mkdir()
            (outside / 'sentinel').write_bytes(b'external')
            child, parked = storage / 'child', storage / 'parked'
            child.mkdir()
            ensure_plain = archive._ensure_plain_path
            swapped = []

            def replace_after_path_check(path, admitted):
                result = ensure_plain(path, admitted)
                if path == child and not swapped:
                    os.rename(child, parked)
                    subprocess.run(['cmd', '/c', 'mklink', '/J', str(child), str(outside)],
                                   check=True, capture_output=True)
                    swapped.append(True)
                return result
            try:
                with patch.object(archive, '_ensure_plain_path', side_effect=replace_after_path_check):
                    with self.assertRaisesRegex(ValueError, 'unsafe artifact'):
                        archive._used_bytes(storage)
                self.assertEqual([True], swapped)
                self.assertEqual(b'external', (outside / 'sentinel').read_bytes())
            finally:
                if swapped:
                    os.rmdir(child)

    def test_listing_guards_storage_after_quota_scan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            storage, parked = root / archive.ARCHIVE_DIR, root / 'parked'
            storage.mkdir()
            original = Path.iterdir
            calls, blocked = [], []
            def replace_before_listing(path):
                if path == storage:
                    calls.append(True)
                    if len(calls) == 2:
                        try:
                            os.rename(storage, parked)
                        except PermissionError:
                            blocked.append(True)
                        else:
                            raise AssertionError('Listing allowed archive replacement')
                return original(path)
            with patch.object(Path, 'iterdir', replace_before_listing):
                result = archive.list_recovery_records(root, quota_bytes=1024)
            self.assertEqual([True], blocked)
            self.assertEqual([], result['records'])
            self.assertTrue(storage.is_dir())
            self.assertFalse(parked.exists())

    def test_quota_scan_refuses_replaced_queued_directory(self):
        from windows_export_staging_directory import guard_windows_book_move_parents
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child, parked = root / 'child', root / 'parked'
            child.mkdir()
            (child / 'original').write_bytes(b'original')
            swapped = []

            @contextlib.contextmanager
            def replace_before_guard(guard_root, source, destination):
                if Path(source).parent == child:
                    os.rename(child, parked)
                    child.mkdir()
                    swapped.append(True)
                with guard_windows_book_move_parents(guard_root, source, destination):
                    yield

            with patch('windows_export_staging_directory.guard_windows_book_move_parents',
                       side_effect=replace_before_guard):
                with self.assertRaisesRegex(ValueError, 'changed during quota scan'):
                    archive._used_bytes(root)
            self.assertEqual([True], swapped)
            self.assertEqual(b'original', (parked / 'original').read_bytes())

    def test_quota_scan_guards_parent_during_enumeration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child, parked = root / 'child', root / 'parked'
            child.mkdir()
            (child / '.recovery-quota-scan').write_bytes(b'x')
            original = Path.iterdir
            attempts = []

            def replace_during_scan(path):
                if path == child:
                    try:
                        os.rename(child, parked)
                    except PermissionError:
                        attempts.append('blocked')
                    else:
                        raise AssertionError('Quota scan allowed a parent replacement')
                return original(path)

            with patch.object(Path, 'iterdir', replace_during_scan):
                self.assertEqual(1, archive._used_bytes(root))
            self.assertEqual(['blocked'], attempts)
            self.assertTrue(child.is_dir())
            self.assertFalse(parked.exists())


class NativeWindowsBookStateTests(unittest.TestCase):
    def test_byte_staging_failure_cleans_native_owned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'first').write_bytes(b'old first')
            (root / 'second').write_bytes(b'old second')
            publish = books.save_adapter_publication_bytes
            calls = []
            def fail_second(path, value, mode):
                calls.append(Path(path).name)
                if len(calls) == 2:
                    raise OSError('injected byte staging failure')
                return publish(path, value, mode)
            with patch.object(books, 'save_adapter_publication_bytes',
                              side_effect=fail_second):
                with books.ensure_book_state(root), \
                        self.assertRaisesRegex(OSError, 'injected byte staging failure'):
                    books.apply_book_state_locked(
                        root, {'first':b'new first', 'second':b'new second'}, [])
            self.assertEqual(b'old first', (root / 'first').read_bytes())
            self.assertEqual(b'old second', (root / 'second').read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertFalse(list(root.glob('.book-switch-*')))

    def test_byte_staging_failure_preserves_changed_stage_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish = books.save_adapter_publication_bytes
            calls = []
            def change_first_then_fail(path, value, mode):
                calls.append(Path(path))
                if len(calls) == 2:
                    calls[0].write_bytes(b'foreign change')
                    raise OSError('fixture staging error')
                return publish(path, value, mode)
            with patch.object(books, 'save_adapter_publication_bytes', side_effect=change_first_then_fail):
                with books.ensure_book_state(root), self.assertRaises(ValueError) as raised:
                    books.apply_book_state_locked(root, {'one': b'first', 'two': b'second'}, [])
            self.assertIsInstance(raised.exception.__cause__, OSError)
            self.assertIn('version_changed=True', str(raised.exception))
            self.assertEqual(b'foreign change', calls[0].read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    def test_windows_stage_handle_failure_preserves_workspace(self):
        import windows_export_staging_directory as native
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_handle = native._Handle
            calls = []
            def fail_final_open(api, path, **kwargs):
                if Path(path).name == 'new-0':
                    calls.append(1)
                    if len(calls) == 3:
                        raise OSError('fixture stage handle failure')
                return real_handle(api, path, **kwargs)
            source = books.BookStateStream(io.BytesIO(b'first'), 5, hashlib.sha256(b'first').hexdigest())
            with patch.object(native, '_Handle', side_effect=fail_final_open):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        ValueError, 'version unavailable') as raised:
                    books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            self.assertEqual(3, len(calls))
            self.assertIsInstance(raised.exception.__cause__, OSError)
            staged = list(root.glob('.book-switch-*/new-0'))
            self.assertEqual(1, len(staged))
            self.assertEqual(b'first', staged[0].read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    def test_windows_handle_failure_chains_short_read_and_preserves_stage(self):
        import windows_export_staging_directory as native
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_handle = native._Handle
            calls = []
            def fail_final_open(api, path, **kwargs):
                if Path(path).name == 'new-0':
                    calls.append(1)
                    if len(calls) == 3:
                        raise OSError('fixture stage handle failure')
                return real_handle(api, path, **kwargs)
            source = books.BookStateStream(io.BytesIO(b'a'), 3, hashlib.sha256(b'abc').hexdigest())
            with patch.object(native, '_Handle', side_effect=fail_final_open):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        ValueError, 'version unavailable') as raised:
                    books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            handle_error = raised.exception.__cause__
            self.assertIsInstance(handle_error, OSError)
            self.assertIsInstance(handle_error.__context__, ValueError)
            self.assertIn('ended early', str(handle_error.__context__))
            self.assertEqual(b'a', next(root.glob('.book-switch-*/new-0')).read_bytes())

    def test_windows_replaced_stage_after_writer_close_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_close = os.close
            swapped = []
            def replace_after_close(descriptor):
                try:
                    info = os.fstat(descriptor)
                    matches = [path for path in root.glob('.book-switch-*/new-0')
                               if (path.stat().st_dev, path.stat().st_ino) == (info.st_dev, info.st_ino)]
                except OSError:
                    matches = []
                real_close(descriptor)
                if matches and not swapped:
                    path = matches[0]
                    path.rename(path.with_name('retained'))
                    path.write_bytes(b'foreign change')
                    swapped.append(True)
            source = books.BookStateStream(io.BytesIO(b'first'), 5, hashlib.sha256(b'first').hexdigest())
            with patch.object(books.os, 'close', side_effect=replace_after_close):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            self.assertTrue(swapped)
            workspace = next(root.glob('.book-switch-*'))
            self.assertEqual(b'first', (workspace / 'retained').read_bytes())
            self.assertEqual(b'foreign change', (workspace / 'new-0').read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())


class NativeWindowsBookMoveTests(unittest.TestCase):
    def test_native_file_identity_survives_creation_handle_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'staged'
            with path.open('xb') as output:
                created = windows.windows_named_file_identity(path)
                output.write(b'owned')
                output.flush()
                os.fsync(output.fileno())
                written = windows.windows_named_file_identity(path)
                opened_stat = os.fstat(output.fileno())
            closed = windows.windows_named_file_identity(path)
            named_stat = path.lstat()
            self.assertEqual(
                (created, created),
                (written, closed),
                {'created':created, 'written':written, 'closed':closed,
                 'opened_stat':(opened_stat.st_dev, opened_stat.st_ino, opened_stat.st_nlink),
                 'named_stat':(named_stat.st_dev, named_stat.st_ino, named_stat.st_nlink)})

    def test_recovery_guard_blocks_metadata_unlink_and_directory_removal(self):
        from export_staging_directory import OWNER_FILE
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)/'stage'; stage.mkdir()
            (stage/OWNER_FILE).write_bytes(b'owner')
            (stage/'.export-staging.json').write_bytes(b'{}')
            info = stage.lstat()
            with windows.WindowsStageDirectory(stage, (info.st_dev, info.st_ino)) as guarded:
                guarded.create_recovery_guard('.export-staging-recovery')
                for name in ('.export-staging-recovery', OWNER_FILE, '.export-staging.json'):
                    with self.subTest(name=name), self.assertRaises(windows.StageDirectoryChanged):
                        guarded.unlink(name)
                    self.assertTrue((stage/name).exists())
                with self.assertRaises(windows.StageDirectoryChanged):
                    guarded.remove_empty_directory()

    def test_native_byte_and_stream_transactions_finish_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'artifact.bin'
            target.write_bytes(b'old')
            with books.ensure_book_state(root):
                books.apply_book_state_locked(root, {'artifact.bin': b'byte replacement'}, [])
            self.assertEqual(b'byte replacement', target.read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertFalse(list(root.glob('.book-switch-*')))

            raw = b'stream replacement'
            source = books.BookStateStream(io.BytesIO(raw), len(raw),
                                           hashlib.sha256(raw).hexdigest())
            with books.ensure_book_state(root):
                books.apply_book_state_locked(root, {'artifact.bin': source}, [],
                                              stream_byte_limit=1024)
            self.assertEqual(raw, target.read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertFalse(list(root.glob('.book-switch-*')))

    def test_native_handles_deny_parent_rename_until_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'book'
            root.mkdir()
            parent = root / 'parent'
            parent.mkdir()
            with windows.guard_windows_book_move_parents(root, parent / 'source', parent / 'destination'):
                with self.assertRaises(OSError):
                    parent.rename(root / 'moved')
            parent.rename(root / 'moved')
            self.assertTrue((root / 'moved').is_dir())

    def test_generation_oserror_is_normalized_before_move(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / 'artifact'
            owned = b'owned original'
            source.write_bytes(owned)
            version = ghislaine_book_path_identity._book_target_version(source)
            identity = [version[index] for index in (0, 1, 2, 3, 5, 6)]
            failure = OSError('fixture generation failure')
            with patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation',
                              side_effect=failure) as generation:
                with self.assertRaises(ValueError) as raised:
                    ghislaine_book_exchange._move(source, root / 'old-0', exclusive=True, anchor=root,
                                expected_source_identity=identity, expected_source_generation=1)
            generation.assert_called_once_with(source)
            self.assertIs(raised.exception.__cause__, failure)
            self.assertEqual(owned, source.read_bytes())
            self.assertEqual(version, ghislaine_book_path_identity._book_target_version(source))
            self.assertFalse(os.path.lexists(root / 'old-0'))


class NativeWindowsPublicationCancellationTests(unittest.TestCase):
    fixture = PublicationCancellationTests.fixture

    def test_published_cleanup_accepts_job_already_closed_after_confirmed_stop(self):
        from windows_subprocess_job import WindowsJobClosedError
        with self.fixture() as (root, states, old, publish):
            publish()
            process = SimpleNamespace(pid=123, _alexandria_windows_owner=object())
            states['script'].update(process=process, pid=process.pid)
            with patch_family(SCRIPT_ROUTER_FAMILY, '_cancel_task', side_effect=HTTPException(400, 'Script generation process already exited.')), \
                 patch.object(core, 'terminate_windows_process_tree', side_effect=WindowsJobClosedError('closed')):
                self.assertEqual({'status': 'published_cleanup_stop', 'worker': 'already stopped'},
                                 script._cancel_script_generation_sync())
            self.assertNotEqual(old, (root / 'annotated_script.json').read_bytes())

    def test_published_cleanup_force_stop_failure_remains_unconfirmed(self):
        for force_fails in (False, True):
            with self.subTest(force_fails=force_fails), self.fixture() as (root, states, old, publish):
                publish()
                process = SimpleNamespace(pid=123, _alexandria_windows_owner=object())
                states['script'].update(process=process, pid=process.pid)
                with patch_family(SCRIPT_ROUTER_FAMILY, '_cancel_task', side_effect=HTTPException(400, 'Script generation process already exited.')), \
                     patch.object(core, 'terminate_windows_process_tree',
                                  side_effect=OSError('force failed') if force_fails else None) as force:
                    if force_fails:
                        with self.assertRaises(HTTPException) as raised:
                            script._cancel_script_generation_sync()
                        self.assertEqual(409, raised.exception.status_code)
                    else:
                        self.assertEqual({'status': 'published_cleanup_stop_requested', 'worker': 'force stop requested'},
                                         script._cancel_script_generation_sync())
                    force.assert_called_once_with(process, force=True)
                self.assertNotEqual(old, (root / 'annotated_script.json').read_bytes())

    def test_unrelated_cancel_refusal_does_not_force_stop(self):
        with self.fixture() as (root, states, old, publish):
            publish()
            process = SimpleNamespace(pid=123, _alexandria_windows_owner=object())
            states['script'].update(process=process, pid=process.pid)
            for refusal in (HTTPException(409, 'ownership changed'), HTTPException(400, 'different reason')):
                with self.subTest(detail=refusal.detail), \
                     patch_family(SCRIPT_ROUTER_FAMILY, '_cancel_task', side_effect=refusal), \
                     patch.object(core, 'terminate_windows_process_tree') as force:
                    with self.assertRaises(HTTPException) as raised:
                        script._cancel_script_generation_sync()
                    self.assertEqual(409, raised.exception.status_code)
                    force.assert_not_called()
            self.assertNotEqual(old, (root / 'annotated_script.json').read_bytes())


class NativeWindowsPathAdmissionTests(unittest.TestCase):
    def test_unreadable_ancestor_is_refused_by_shared_admission(self):
        from direct_path_admission import is_plain_path
        from project_scope_files import capture_scope_file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = Path.lstat
            def denied(path, *args, **kwargs):
                if path == root.parent:
                    raise PermissionError('synthetic ancestor denial')
                return original(path, *args, **kwargs)
            with patch.object(Path, 'lstat', denied):
                self.assertFalse(is_plain_path(root))
                with self.assertRaisesRegex(ValueError, 'aliases'):
                    capture_scope_file(root, 'state.json')

    def test_short_names_agree_across_book_scope_take_and_recovery_admission(self):
        import ctypes
        from project_scope_files import capture_scope_file
        from audio_take_history import _open_regular
        from book_recovery_archive import _direct_root
        from direct_path_admission import is_plain_path
        with tempfile.TemporaryDirectory(prefix='aa2-long-short-name-regression-') as tmp:
            root = Path(tmp)
            (root / 'state.json').write_bytes(b'{}')
            api = ctypes.WinDLL('kernel32', use_last_error=True).GetShortPathNameW
            api.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
            api.restype = ctypes.c_uint32
            needed = api(str(root), None, 0)
            if not needed:
                raise ctypes.WinError(ctypes.get_last_error())
            buffer = ctypes.create_unicode_buffer(needed)
            if not api(str(root), buffer, needed):
                raise ctypes.WinError(ctypes.get_last_error())
            short = Path(buffer.value)
            if os.path.normcase(str(short)) == os.path.normcase(str(root)):
                self.fail('Native qualification requires a volume with distinct DOS short names')
            self.assertTrue(os.path.samefile(root, short))
            self.assertTrue(is_plain_path(short))
            self.assertEqual(short, books._direct_book_root(short)[0])
            self.assertEqual(short, _direct_root(short))
            self.assertEqual(b'{}', capture_scope_file(short, 'state.json', include_bytes=True)[1])
            stream, _ = _open_regular(short / 'state.json', short, 1024)
            with stream:
                self.assertEqual(b'{}', stream.read())


class NativeWindowsUploadStageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.frames = 24001
        source = io.BytesIO()
        samples = np.sin(np.linspace(0, 8 * np.pi, self.frames)) * .25
        sf.write(source, samples, 24000, format='WAV', subtype='PCM_16')
        self.raw = source.getvalue()
        self.staging = self.root / uploads.STAGING_DIRECTORY
        self.staging.mkdir()

    def stage(self, limit=64):
        result = OwnedSourceUploadStage(self.staging, byte_limit=limit)
        self.addCleanup(result.close)
        return result

    def test_windows_block_iteration_rejects_an_alias_added_after_sealing(self):
        for after_last_block in (False, True):
            with self.subTest(after_last_block=after_last_block):
                stage = self.stage(256)
                stage.write(b'a' * 128)
                stage.seal()
                private = next(self.staging.glob('.source-upload-*.part'))
                alias = self.staging / 'external'
                blocks = stage.iter_blocks(64)
                if after_last_block:
                    self.assertEqual(b'a' * 64, next(blocks))
                    self.assertEqual(b'a' * 64, next(blocks))
                os.link(private, alias)
                try:
                    with self.assertRaisesRegex(ValueError, 'changed while reading'):
                        next(blocks)
                finally:
                    stage.close()
                self.assertFalse(private.exists())
                self.assertEqual(b'a' * 128, alias.read_bytes())
                self.assertEqual(1, alias.stat().st_nlink)
                alias.unlink()

    def test_windows_live_stage_contention_is_a_governed_refusal(self):
        stage = OwnedSourceUploadStage(self.staging, byte_limit=64)
        try:
            stage.write(b'preserve')
            inventory = get_upload_stage_inventory(self.staging)
            stream = io.BytesIO(self.raw)
            with patch.object(uploads, 'OwnedSourceUploadStage',
                              side_effect=AssertionError('A second live stage was opened')):
                with self.assertRaisesRegex(ValueError, 'active owner'):
                    uploads.import_sound_asset_upload(self.root, stream)
            self.assertEqual(0, stream.tell())
            self.assertEqual(b'preserve', stage.read_bytes())
            self.assertEqual(inventory, get_upload_stage_inventory(self.staging))
        finally:
            stage.close()

    def test_windows_delete_failure_closes_handle_and_retains_charged_stage(self):
        with patch.object(OwnedSourceUploadStage, '_delete_windows_link',
                          side_effect=OSError('Synthetic native delete failure')):
            with self.assertRaisesRegex(OSError, 'Synthetic native delete failure'):
                uploads.import_sound_asset_upload(self.root, io.BytesIO(self.raw))
        retained = list(self.staging.glob('.source-upload-*.part'))
        self.assertEqual(1, len(retained))
        self.assertEqual(self.raw, retained[0].read_bytes())
        self.assertEqual((set(), 0), get_upload_stage_accounting(self.staging))
        store = SoundDesignAssetStore(self.root)
        row = store.list_assets()['assets'][0]
        self.assertEqual('ready', row['state'])
        with store.open_canonical(row['asset_id']) as (stream, _):
            self.assertEqual(self.frames * 4, len(stream.read()))
        source = io.BytesIO(self.raw)
        with patch.object(uploads, 'MAX_STAGING_BYTES', len(self.raw)):
            with self.assertRaisesRegex(ValueError, 'staging is full'):
                uploads.import_sound_asset_upload(self.root, source)
        self.assertEqual(0, source.tell())
        self.assertEqual(self.raw, retained[0].read_bytes())


@contextlib.contextmanager
def process_in_directory(root):
    child = subprocess.Popen(
        [sys.executable, '-B', '-c',
         'import sys; print("ready", flush=True); sys.stdin.read()'],
        cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    try:
        if child.stdout.readline().strip() != 'ready':
            raise AssertionError('Directory-holder process did not start')
        yield
    finally:
        child.communicate('close', timeout=10)


class NativeWindowsBookRootSharingTests(unittest.TestCase):
    def test_nested_guards_allow_child_publication_and_release_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / 'book'
            root.mkdir()
            info = root.stat()
            with windows.WindowsBookRoot(root, (info.st_dev, info.st_ino)) as outer:
                with windows.WindowsBookRoot(root, (info.st_dev, info.st_ino)):
                    stage = OwnedSourceUploadStage(root, byte_limit=64)
                    try:
                        stage.write(b'synthetic source')
                        stage.publish('book.txt')
                    finally:
                        stage.close()
                outer.check()
                for guarded in (root, parent):
                    with self.subTest(guarded=guarded), self.assertRaises(PermissionError):
                        guarded.rename(guarded.with_name(guarded.name + '-moved'))
                (root / 'child.txt').write_bytes(b'child writes remain allowed')
            moved = root.with_name('released')
            root.rename(moved)
            self.assertEqual(b'synthetic source', (moved / 'book.txt').read_bytes())
            self.assertEqual(0, get_upload_stage_inventory(moved)['count'])

    def test_upload_http_accepts_files_with_a_process_in_upload_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / 'uploads'
            uploads.mkdir()
            app = FastAPI()
            app.include_router(script.router)
            async def run():
                async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url='http://fixture') as client:
                    for name, payload in [('first.txt', b'First synthetic source.'),
                                          ('second.txt', b'Second synthetic source.')]:
                        response = await client.post('/api/upload?select_active=false',
                            files={'file': (name, payload)})
                        self.assertEqual(200, response.status_code, response.text)
                        self.assertEqual(payload, (uploads / name).read_bytes())
            with patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    process_in_directory(uploads):
                asyncio.run(run())
            self.assertEqual(0, get_upload_stage_inventory(uploads)['count'])
            self.assertFalse(any(p.name.startswith('.source-upload-') for p in uploads.iterdir()))

    def test_saved_script_http_commits_with_a_process_in_data_directory(self):
        fixture = saved_fixture.SavedBookExportTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        app = FastAPI()
        app.include_router(scripts_library.router)
        async def run():
            async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url='http://fixture') as client:
                response = await client.post('/api/scripts/load', json={'name': 'book_b'})
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual('loaded', response.json()['status'])
        with process_in_directory(fixture.root):
            asyncio.run(run())
        self.assertEqual(b'[]', fixture.active.read_bytes())
        self.assertFalse(any(path.exists() for path in fixture.exports))
        # A second load after the held-CWD transaction proves guards were released.
        self.assertEqual('loaded', fixture.load()['status'])


class NativeWindowsUploadRenameRetryTests(unittest.TestCase):
    def setUp(self):
        upload_fixture.UploadRenameRetryTests.setUp(self)

    def test_windows_publish_retries_sharing_violation_and_publishes_once(self):
        original = self.stage._rename_windows
        calls = []
        delays = []
        def flaky(destination):
            calls.append(destination)
            if len(calls) == 1:
                raise upload_fixture._sharing_violation()
            return original(destination)
        with patch.object(self.stage, '_rename_windows', side_effect=flaky), \
                patch('source_upload_stage.time.sleep', side_effect=delays.append):
            observed = []
            result = publication.publish_completed_upload(
                self.stage, 'book.txt', observed.append, limit=len(self.payload))
        self.assertEqual(2, len(calls))
        self.assertEqual([0.05], delays)
        self.assertEqual(str(self.root / 'book.txt'), result)
        self.assertEqual([result], observed)
        self.assertEqual(self.payload, Path(result).read_bytes())
        self.assertEqual(1, Path(result).stat().st_nlink)
        self.assertTrue(self.stage.publication_started)
        self.assertEqual(result, self.stage.published_path)

    def test_windows_publish_held_cleans_companion_and_retry_keeps_name(self):
        """32-forever through the real publish() branch, then a same-name retry.

        Fakes only the native call, so the real _rename_windows conversion,
        companion reservation/cleanup and numbered-name selection all run.
        """
        companion = upload_fixture._companion_bytes(self.payload)
        rename_calls = []
        native = self.stage._api.SetFileInformationByHandle

        def held_rename(handle, information_class, buffer, length):
            if information_class == 3:  # FileRenameInfo
                rename_calls.append(information_class)
                ctypes.set_last_error(32)
                return 0
            return native(handle, information_class, buffer, length)

        with patch.object(self.stage._api, 'SetFileInformationByHandle', held_rename), \
                patch('source_upload_stage.time.sleep', return_value=None):
            with self.assertRaises(UploadPublicationHeldError) as caught:
                publication.publish_completed_upload(
                    self.stage, 'book.txt', lambda path: self.fail('no visibility callback'),
                    limit=len(self.payload), companion_bytes=companion)
        self.assertEqual(5, len(rename_calls))
        self.assertEqual(32, caught.exception.winerror)
        self.assertEqual(32, getattr(caught.exception.__cause__, 'winerror', None))
        self.assertFalse(self.stage.publication_started)
        self.assertIsNone(self.stage.published_path)
        self.assertFalse((self.root / 'book.txt').exists())
        self.assertFalse((self.root / 'book.txt.publication.json').exists())
        self.stage.close()
        self.assertEqual([], list(self.root.iterdir()))

        # A genuine retry must not step to book_2.txt: the failed attempt
        # leaves no companion and no destination behind.
        retry = publication.create_source_upload_stage(self.root, limit=len(self.payload))
        self.addCleanup(retry.close)
        retry.write(self.payload)
        result = publication.publish_completed_upload(
            retry, 'book.txt', lambda path: None, limit=len(self.payload),
            companion_bytes=companion)
        self.assertEqual(str(self.root / 'book.txt'), result)
        self.assertEqual(self.payload, (self.root / 'book.txt').read_bytes())
        self.assertEqual(companion, (self.root / 'book.txt.publication.json').read_bytes())
        self.assertFalse((self.root / 'book_2.txt').exists())



class NativeWindowsHandleRenameTests(unittest.TestCase):
    """#1660: a book move renames exactly the object it verified (FileRenameInfo
    on the verified handle), never whatever the source name holds by then."""

    def test_the_posix_exchange_never_runs_on_windows(self):
        import errno
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'a').write_bytes(b'a')
            (root / 'b').write_bytes(b'b')
            with self.assertRaises(OSError) as raised:
                ghislaine_book_exchange._exchange(root / 'a', root / 'b', anchor=root,
                                expect_source=lambda *a: True, expect_destination=lambda *a: True)
            self.assertEqual(errno.ENOTSUP, raised.exception.errno)
            self.assertEqual((b'a', b'b'), ((root / 'a').read_bytes(), (root / 'b').read_bytes()))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / 'state.json'
        self.source.write_bytes(b'verified')
        (self.root / 'stage').mkdir()
        self.destination = self.root / 'stage' / 'old-0'
        info = self.source.lstat()
        self.identity = [info.st_dev, info.st_ino]

    def move(self):
        ghislaine_book_exchange._move(self.source, self.destination, exclusive=True, anchor=self.root,
                    expected_source_identity=self.identity)

    def test_name_substituted_after_the_path_check_is_never_moved(self):
        import pathlib
        lstat, swapped = pathlib.Path.lstat, []
        def lstat_then_substitute(path, *args, **kwargs):
            result = lstat(path, *args, **kwargs)
            if path == self.source and not swapped:
                swapped.append(True)
                os.rename(self.source, self.root / 'moved-away')
                self.source.write_bytes(b'foreign')
            return result
        with patch.object(pathlib.Path, 'lstat', lstat_then_substitute),                 self.assertRaisesRegex(ValueError, 'changed during its move'):
            self.move()
        self.assertEqual([True], swapped)
        self.assertEqual(b'foreign', self.source.read_bytes())   # never moved
        self.assertFalse(self.destination.exists())
        self.assertEqual(b'verified', (self.root / 'moved-away').read_bytes())

    def test_verified_object_cannot_be_substituted_before_its_rename(self):
        information, attempts = windows._Handle.information, []
        def information_then_try_substitution(handle):
            result = information(handle)
            if not result.attributes & 0x10 and not attempts:   # the source file, not a parent guard
                try:
                    os.rename(self.source, self.root / 'moved-away')
                    attempts.append('renamed')
                except PermissionError:
                    attempts.append('denied')
            return result
        with patch.object(windows._Handle, 'information', information_then_try_substitution):
            self.move()
        self.assertEqual(['denied'], attempts)
        self.assertEqual(b'verified', self.destination.read_bytes())
        self.assertFalse(self.source.exists())

    def test_existing_destination_is_never_replaced(self):
        self.destination.write_bytes(b'occupied')
        with self.assertRaises(FileExistsError):
            self.move()
        self.assertEqual(b'verified', self.source.read_bytes())
        self.assertEqual(b'occupied', self.destination.read_bytes())

    def test_names_outside_the_bmp_are_created_exactly(self):
        # FILE_RENAME_INFO is sized in UTF-16 units: an emoji is two. Sizing by
        # code points dropped the terminator, so the kernel read past the name.
        # Uses the full six-field version, so that comparison is exercised too.
        # An unpaired surrogate is a valid NTFS name a path rename also moved.
        for book, leaf in (('Book\U0001F600\U0001F4DA', 'old-0'), ('Book\U0001F600', 'old-0'),
                           ('plain', 'abc\U0001F600xyz.bin'), ('Book\ud800part', 'old-0')):
            for pad in range(4):   # every path length mod 4
                with self.subTest(book=book, leaf=leaf, pad=pad), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / (book + 'p' * pad)
                    (root / 'stage').mkdir(parents=True)
                    source = root / 'state.json'
                    source.write_bytes(b'verified')
                    info = source.lstat()
                    ghislaine_book_exchange._move(source, root / 'stage' / leaf, exclusive=True, anchor=root,
                                expected_source_identity=[info.st_dev, info.st_ino, info.st_size,
                                                          info.st_mtime_ns, info.st_mode, info.st_nlink])
                    self.assertEqual([leaf], [path.name for path in (root / 'stage').iterdir()])
                    self.assertEqual(b'verified', (root / 'stage' / leaf).read_bytes())


class NativeWindowsParentChainTests(unittest.TestCase):
    """#1660: Windows journals record each target's parent chain by path, so a
    parent folder swapped before recovery is refused instead of trusted."""

    class _Crash(BaseException):
        pass

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / 'sub').mkdir()
        (self.root / 'sub' / 'file.json').write_bytes(b'original')

    def interrupt_after_journal(self):
        save, documents = ghislaine_book_journal._save_journal, []
        def recording(directory, document, **kwargs):
            documents.append(json.loads(json.dumps(document)))
            return save(directory, document, **kwargs)
        def crash(*args, **kwargs):
            raise self._Crash()
        # Process death: the failure handler's own cleanup must not run either.
        with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=recording), \
                patch.object(books, '_validate_staged_replacement', side_effect=crash), \
                patch.object(books, '_retire_unpublished_journal', side_effect=crash), \
                self.assertRaises(self._Crash):
            with books.ensure_book_state(self.root):
                books.apply_book_state_locked(self.root, {'sub/file.json': b'replacement'}, [])
        return documents[0]

    def test_journal_records_the_path_scheme_and_parent_chain(self):
        journal = self.interrupt_after_journal()
        self.assertTrue((self.root / books.JOURNAL).exists())
        self.assertEqual(books.WINDOWS_PARENT_SCHEME, journal['target_parent_identity_scheme'])
        root, sub = self.root.lstat(), (self.root / 'sub').lstat()
        self.assertEqual([[[root.st_dev, root.st_ino], [sub.st_dev, sub.st_ino]]],
                         journal['target_parent_identities'])
        with books.ensure_book_state(self.root):   # untouched parent: recovery completes
            pass
        self.assertFalse((self.root / books.JOURNAL).exists())

    def test_parent_swapped_before_recovery_is_refused(self):
        # The original file itself is moved into a substitute folder: its own
        # identity is unchanged, so only the parent chain can tell. Without a
        # recorded chain, recovery trusted it and retired the journal.
        self.interrupt_after_journal()
        os.rename(self.root / 'sub', self.root / 'sub-away')
        (self.root / 'sub').mkdir()
        os.rename(self.root / 'sub-away' / 'file.json', self.root / 'sub' / 'file.json')
        with self.assertRaisesRegex(ValueError, 'parent changed'):
            with books.ensure_book_state(self.root):
                pass
        self.assertTrue((self.root / books.JOURNAL).exists())
        self.assertEqual(b'original', (self.root / 'sub' / 'file.json').read_bytes())

    def test_intermediate_ancestor_swapped_before_recovery_is_refused(self):
        # Only the grandparent changes: the leaf parent folder (and the file in
        # it) keep their identities, so only a full-chain recheck can tell.
        (self.root / 'a' / 'b').mkdir(parents=True)
        (self.root / 'a' / 'b' / 'file.json').write_bytes(b'original')
        save, crash = ghislaine_book_journal._save_journal, lambda *a, **k: (_ for _ in ()).throw(self._Crash())
        with patch.object(books, '_validate_staged_replacement', side_effect=crash),                 patch.object(books, '_retire_unpublished_journal', side_effect=crash),                 self.assertRaises(self._Crash):
            with books.ensure_book_state(self.root):
                books.apply_book_state_locked(self.root, {'a/b/file.json': b'replacement'}, [])
        os.rename(self.root / 'a', self.root / 'a-away')
        (self.root / 'a').mkdir()
        os.rename(self.root / 'a-away' / 'b', self.root / 'a' / 'b')
        with self.assertRaisesRegex(ValueError, 'parent changed'):
            with books.ensure_book_state(self.root):
                pass
        self.assertTrue((self.root / books.JOURNAL).exists())

    def test_a_junction_parent_is_refused_when_the_chain_is_recorded(self):
        # A junction that stays inside the book root passes path admission;
        # recording its chain must still refuse it rather than trust it.
        real = self.root / 'real'
        real.mkdir()
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(self.root / 'j'), str(real)],
                       check=True, capture_output=True)
        self.addCleanup(lambda: os.rmdir(self.root / 'j') if (self.root / 'j').exists() else None)
        with self.assertRaisesRegex(ValueError, 'not a plain directory'):
            with books.ensure_book_state(self.root):
                books.apply_book_state_locked(self.root, {}, ['j/absent.json'])
        self.assertFalse((self.root / books.JOURNAL).exists())
        self.assertEqual([], list(real.iterdir()))


class NativeWindowsBookQuarantineTests(unittest.TestCase):
    """#1660: a stuck switch's workspace is quarantined by renaming the same
    directory through its verified handle, never by copying or deleting."""

    class _Crash(BaseException):
        pass

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / 'state.json').write_bytes(b'old')
        def crash(*args, **kwargs):
            raise self._Crash()
        with patch.object(books, '_validate_staged_replacement', side_effect=crash),                 patch.object(books, '_retire_unpublished_journal', side_effect=crash),                 self.assertRaises(self._Crash):
            with books.ensure_book_state(self.root):
                books.apply_book_state_locked(self.root, {'state.json': b'new'}, [])
        self.workspace = self.root / json.loads((self.root / books.JOURNAL).read_text())['workspace']
        (self.workspace / 'new-0').write_bytes(b'foreign')
        (self.workspace / 'nested').mkdir()
        (self.workspace / 'nested' / 'note').write_bytes(b'user data')

    def quarantines(self):
        return [entry for entry in self.root.iterdir()
                if entry.name.startswith(books.QUARANTINE_PREFIX)]

    def test_the_workspace_directory_itself_is_renamed_into_the_quarantine(self):
        before = os.lstat(self.workspace)
        with books.ensure_book_state(self.root):
            pass
        [quarantine] = self.quarantines()
        moved = quarantine / books.QUARANTINE_WORKSPACE
        after = os.lstat(moved)
        self.assertEqual((before.st_dev, before.st_ino), (after.st_dev, after.st_ino))
        self.assertEqual(b'user data', (moved / 'nested' / 'note').read_bytes())
        self.assertEqual(b'foreign', (moved / 'new-0').read_bytes())
        self.assertEqual('recovered', json.loads(
            (quarantine / books.QUARANTINE_JOURNAL).read_text())['phase'])
        self.assertFalse(self.workspace.exists())
        self.assertEqual(b'old', (self.root / 'state.json').read_bytes())

    def test_a_file_held_open_inside_blocks_the_move_until_it_is_closed(self):
        held = open(self.workspace / 'nested' / 'note', 'rb')
        try:
            # Windows refuses to rename a directory with an open file inside.
            with self.assertRaises(PermissionError):
                with books.ensure_book_state(self.root):
                    pass
            [pending] = self.quarantines()
            self.assertEqual('prepared', json.loads(
                (pending / books.QUARANTINE_RECEIPT).read_text())['state'])
            self.assertTrue((self.workspace / 'nested' / 'note').exists())
            self.assertTrue((self.root / books.JOURNAL).exists())
        finally:
            held.close()
        with books.ensure_book_state(self.root):
            pass
        [quarantine] = self.quarantines()
        self.assertEqual(b'user data', (quarantine / books.QUARANTINE_WORKSPACE
                                        / 'nested' / 'note').read_bytes())

    def test_a_junction_in_place_of_the_workspace_is_never_quarantined(self):
        real = self.root / 'elsewhere'
        os.rename(self.workspace, real)
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(self.workspace), str(real)],
                       check=True, capture_output=True)
        self.addCleanup(lambda: os.rmdir(self.workspace) if os.path.lexists(self.workspace) else None)
        with self.assertRaises(ValueError):
            with books.ensure_book_state(self.root):
                pass
        self.assertEqual([], self.quarantines())
        self.assertTrue((self.root / books.JOURNAL).exists())
        self.assertEqual(b'user data', (real / 'nested' / 'note').read_bytes())


NATIVE_TEST_COUNT = 46


def main():
    if _wrong_host_status():
        return 2
    # Hosted runners set TEMP through a DOS 8.3 short name (RUNNER~1).
    # General fixtures use the long form. The dedicated path-admission test
    # obtains a distinct short spelling and checks it explicitly.
    tempfile.tempdir = os.path.realpath(tempfile.gettempdir())
    suite = unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromTestCase(case) for case in (
            NativeWindowsRecoveryQuotaTests, NativeWindowsBookStateTests, NativeWindowsBookMoveTests, NativeWindowsPublicationCancellationTests,
            NativeWindowsPathAdmissionTests, NativeWindowsUploadStageTests,
            NativeWindowsBookRootSharingTests, NativeWindowsUploadRenameRetryTests,
            NativeWindowsHandleRenameTests, NativeWindowsParentChainTests,
            NativeWindowsBookQuarantineTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if (result.wasSuccessful() and result.testsRun == NATIVE_TEST_COUNT
                 and not result.skipped) else 1


if __name__ == '__main__':
    raise SystemExit(main())
