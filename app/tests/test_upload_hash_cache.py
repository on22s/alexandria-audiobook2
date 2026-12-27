"""Native upload versions must not accumulate unbounded cached digests."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import inspect
import io
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI
import httpx

from routers import script
import ruijerd_upload_store
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


class UploadHashCacheTests(unittest.TestCase):
    def setUp(self):
        with ruijerd_upload_store._upload_hash_lock:
            self.saved = ruijerd_upload_store._upload_hash_cache.copy()
            ruijerd_upload_store._upload_hash_cache.clear()
        self.addCleanup(self.restore_cache)

    def restore_cache(self):
        with ruijerd_upload_store._upload_hash_lock:
            ruijerd_upload_store._upload_hash_cache.clear()
            ruijerd_upload_store._upload_hash_cache.update(self.saved)

    def test_native_versions_replace_historical_digest_for_the_same_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.txt'
            for index in range(24):
                data = b'source' * (index + 1)
                path.write_bytes(data)
                self.assertEqual(hashlib.sha256(data).hexdigest(), ruijerd_upload_store._get_upload_hash(str(path)))
                self.assertEqual(1, len(ruijerd_upload_store._upload_hash_cache))

    def test_capacity_and_access_recency_evict_oldest_without_changing_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ruijerd_upload_store, 'MAX_UPLOAD_HASH_CACHE_ENTRIES', 3, create=True):
            paths = [Path(tmp) / f'{index}.txt' for index in range(4)]
            for index, path in enumerate(paths):
                path.write_bytes(bytes([index]) * (index + 1))
            for path in paths[:3]:
                ruijerd_upload_store._get_upload_hash(str(path))
            # A hit refreshes recency without reopening the native file.
            with patch('builtins.open', side_effect=AssertionError('cache hit reopened file')):
                ruijerd_upload_store._get_upload_hash(str(paths[0]))
            ruijerd_upload_store._get_upload_hash(str(paths[3]))
            self.assertEqual(3, len(ruijerd_upload_store._upload_hash_cache))
            self.assertEqual([str(paths[2]), str(paths[0]), str(paths[3])], list(ruijerd_upload_store._upload_hash_cache))
            real_open = open
            opened = []
            def observe(path, *args, **kwargs):
                opened.append(str(path))
                return real_open(path, *args, **kwargs)
            with patch('builtins.open', side_effect=observe):
                digest = ruijerd_upload_store._get_upload_hash(str(paths[1]))
            self.assertEqual([str(paths[1])], opened)
            self.assertEqual(hashlib.sha256(b'\x01\x01').hexdigest(), digest)
            self.assertEqual(3, len(ruijerd_upload_store._upload_hash_cache))
            for index, path in enumerate(paths):
                self.assertEqual(bytes([index]) * (index + 1), path.read_bytes())


def _rewrite_inplace(path, data, before):
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    if after.st_size != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
        raise AssertionError(
            f'_rewrite_inplace fixture invariant violated: size expected '
            f'{before.st_size!r}, got {after.st_size!r}; mtime_ns expected '
            f'{before.st_mtime_ns!r}, got {after.st_mtime_ns!r}')


def _rewrite_replacement(path, data, before):
    staging = path.with_name(path.name + '.staging')
    staging.write_bytes(data)
    os.replace(staging, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    if after.st_size != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
        raise AssertionError(
            f'_rewrite_replacement fixture invariant violated: size expected '
            f'{before.st_size!r}, got {after.st_size!r}; mtime_ns expected '
            f'{before.st_mtime_ns!r}, got {after.st_mtime_ns!r}')


def _synthetic_epub(text):
    container = ('<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                 '<rootfile full-path="book.opf"/></container>')
    package = ('<package xmlns="http://www.idpf.org/2007/opf" '
               'xmlns:dc="http://purl.org/dc/elements/1.1/">'
               '<metadata><dc:title>Fixture title</dc:title>'
               '<dc:creator>Fixture Author</dc:creator></metadata>'
               '<manifest><item id="body" href="body.xhtml" '
               'media-type="application/xhtml+xml"/></manifest>'
               '<spine><itemref idref="body"/></spine></package>')
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        for name, data in [('META-INF/container.xml', container),
                           ('book.opf', package),
                           ('body.xhtml', '<html><body><p>' + text.decode() + '</p></body></html>')]:
            archive.writestr(zipfile.ZipInfo(name), data)
    return raw.getvalue()


class UploadHashDedupeFreshTests(unittest.TestCase):
    """Dedupe must freshly verify current bytes before discarding an upload.

    The primed size/mtime cache is advisory only: a same-size,
    restored-mtime rewrite (in place or by replacement) must not make a
    changed canonical look like the incoming bytes, and a changed
    incoming file must not be discarded against a stale cached digest.
    """

    ORIGINAL = b'AAAA' * 10
    CHANGED = b'BBBB' * 10

    def setUp(self):
        with ruijerd_upload_store._upload_hash_lock:
            self.saved = ruijerd_upload_store._upload_hash_cache.copy()
            ruijerd_upload_store._upload_hash_cache.clear()
        self.addCleanup(self.restore_cache)

    def restore_cache(self):
        with ruijerd_upload_store._upload_hash_lock:
            ruijerd_upload_store._upload_hash_cache.clear()
            ruijerd_upload_store._upload_hash_cache.update(self.saved)

    def _setup_uploads(self, tmp, canonical_name='canonical.txt'):
        uploads = Path(tmp)
        canonical = uploads / canonical_name
        canonical.write_bytes(self.ORIGINAL)
        before = canonical.stat()
        primed = ruijerd_upload_store._get_upload_hash(str(canonical))
        self.assertEqual(hashlib.sha256(self.ORIGINAL).hexdigest(), primed)
        return uploads, canonical, before

    def test_same_size_restored_mtime_inplace_canonical_not_reused(self):
        for suffix in ('.txt', '.md'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                with ruijerd_upload_store._upload_hash_lock:
                    ruijerd_upload_store._upload_hash_cache.clear()
                uploads, canonical, before = self._setup_uploads(
                    tmp, f'canonical{suffix}')
                _rewrite_inplace(canonical, self.CHANGED, before)
                incoming = uploads / f'incoming{suffix}'
                incoming.write_bytes(self.ORIGINAL)
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                    selected, reused = script._reuse_duplicate_upload(str(incoming))
                self.assertFalse(reused, 'changed canonical must not be selected')
                self.assertEqual(str(incoming), selected)
                self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                                 'incoming upload must be retained, not discarded')
                self.assertEqual(self.CHANGED, canonical.read_bytes())

    def test_same_size_restored_mtime_replacement_canonical_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, before = self._setup_uploads(tmp)
            _rewrite_replacement(canonical, self.CHANGED, before)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused)
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes())
            self.assertEqual(self.CHANGED, canonical.read_bytes())

    def test_true_duplicate_is_reused_and_incoming_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, _before = self._setup_uploads(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertTrue(reused)
            self.assertEqual(str(canonical), selected)
            self.assertFalse(incoming.exists())
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_stale_incoming_str_digest_is_not_discarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            canonical = uploads / 'canonical.txt'
            canonical.write_bytes(self.ORIGINAL)
            ruijerd_upload_store._get_upload_hash(str(canonical))
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            before = incoming.stat()
            ruijerd_upload_store._get_upload_hash(str(incoming))
            _rewrite_inplace(incoming, self.CHANGED, before)
            # Cached incoming digest still says ORIGINAL; current bytes are
            # CHANGED, so discarding it against the ORIGINAL canonical
            # would lose the new bytes.
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused)
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.CHANGED, incoming.read_bytes())
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_legacy_str_dot_spelling_sole_file_is_not_self_deleted(self):
        # A literal "/./" spelling (built as a string, not via Path, which
        # normalizes it away) names the same native file as the scanned
        # entry. The raw entry.path == path check cannot see that, so
        # identity must be checked on the filesystem, not the spelling.
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            dotted = os.path.join(str(uploads), '.', 'incoming.txt')
            self.assertNotEqual(str(incoming), dotted)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                selected, reused = script._reuse_duplicate_upload(dotted)
            self.assertFalse(reused, 'a sole file must not be reused as itself')
            self.assertEqual(dotted, selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                             'incoming upload must survive, not delete its own bytes')

    def test_legacy_str_relative_spelling_sole_file_is_not_self_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            relative = os.path.join('.', 'incoming.txt')
            original_cwd = os.getcwd()
            try:
                os.chdir(uploads)
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                    selected, reused = script._reuse_duplicate_upload(relative)
            finally:
                os.chdir(original_cwd)
            self.assertFalse(reused, 'a sole file must not be reused as itself')
            self.assertEqual(relative, selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                             'incoming upload must survive, not delete its own bytes')

    def test_legacy_str_native_case_spelling_preserves_input(self):
        # Branch on the filesystem's actual case behaviour, not the OS:
        # a case-insensitive filesystem (Windows, or a case-insensitive
        # macOS volume) resolves the alternate spelling to the same native
        # file, while a case-sensitive filesystem has no such file.
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            alternate = os.path.join(str(uploads), 'INCOMING.TXT')
            self.assertNotEqual(str(incoming), alternate)
            if os.path.exists(alternate):
                self.assertTrue(os.path.samefile(str(incoming), alternate))
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                    selected, reused = script._reuse_duplicate_upload(alternate)
                self.assertFalse(reused, 'a sole file must not be reused as itself')
                self.assertEqual(alternate, selected)
            else:
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                        self.assertRaises(FileNotFoundError):
                    script._reuse_duplicate_upload(alternate)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                             'real input must survive, not delete its own bytes')

    def test_legacy_str_dot_spelling_distinct_duplicate_still_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            canonical = uploads / 'a-canonical.txt'
            canonical.write_bytes(self.ORIGINAL)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            dotted = os.path.join(str(uploads), '.', 'incoming.txt')
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                selected, reused = script._reuse_duplicate_upload(dotted)
            self.assertTrue(reused)
            self.assertEqual(str(canonical), selected)
            self.assertFalse(incoming.exists())
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_legacy_unique_input_does_not_fresh_hash(self):
        for variant in ('sole', 'different_size'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                uploads = Path(tmp)
                incoming = uploads / 'incoming.txt'
                incoming.write_bytes(self.ORIGINAL)
                if variant == 'different_size':
                    (uploads / 'other.txt').write_bytes(b'x' * (len(self.ORIGINAL) + 5))
                real_fresh = ruijerd_upload_store._get_fresh_upload_hash
                fresh_calls = []

                def recording_fresh(path):
                    fresh_calls.append(path)
                    return real_fresh(path)

                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                        patch.object(ruijerd_upload_store, '_get_fresh_upload_hash',
                                     side_effect=recording_fresh):
                    selected, reused = script._reuse_duplicate_upload(str(incoming))
                self.assertFalse(reused)
                self.assertEqual(str(incoming), selected)
                self.assertEqual([], fresh_calls,
                                 'no viable same-size candidate: legacy input must not be read')
                self.assertEqual(self.ORIGINAL, incoming.read_bytes())

    def test_legacy_viable_candidate_fresh_hashes_incoming_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            canonical = uploads / 'canonical.txt'
            canonical.write_bytes(self.ORIGINAL)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            real_fresh = ruijerd_upload_store._get_fresh_upload_hash
            fresh_calls = []

            def recording_fresh(path):
                fresh_calls.append(path)
                return real_fresh(path)

            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch.object(ruijerd_upload_store, '_get_fresh_upload_hash',
                                 side_effect=recording_fresh):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertTrue(reused)
            self.assertEqual(str(canonical), selected)
            self.assertFalse(incoming.exists())
            # One fresh read of the incoming bytes (lazily, before the
            # first viable candidate) plus the candidate's own fresh
            # confirmation inside the shared candidate policy.
            self.assertEqual([str(incoming), str(canonical)], fresh_calls)

    def test_candidate_disappearing_before_fresh_verify_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, _before = self._setup_uploads(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            real_capture = script.capture_scope_file

            def deleting_capture(root, relative, **kwargs):
                if relative == canonical.name:
                    canonical.unlink()
                return real_capture(root, relative, **kwargs)

            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file',
                                 side_effect=deleting_capture):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused)
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes())

    def test_candidate_changed_during_fresh_verify_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, _before = self._setup_uploads(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            real_capture = script.capture_scope_file

            def changed_capture(root, relative, **kwargs):
                if relative == canonical.name:
                    raise ValueError('Scope file changed while reading.')
                return real_capture(root, relative, **kwargs)

            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file',
                                 side_effect=changed_capture):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused)
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes())
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_candidate_fresh_oserror_does_not_discard_incoming(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, _before = self._setup_uploads(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            real_capture = script.capture_scope_file

            def oserror_capture(root, relative, **kwargs):
                if relative == canonical.name:
                    raise OSError('simulated fresh candidate read failure')
                return real_capture(root, relative, **kwargs)

            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file',
                                 side_effect=oserror_capture):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused)
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                             'an unverifiable candidate must not discard incoming')
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_incoming_fresh_oserror_retains_without_candidate_advisory_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, _before = self._setup_uploads(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            real_capture = script.capture_scope_file
            real_hash = ruijerd_upload_store._get_upload_hash
            hash_calls = []

            def oserror_capture(root, relative, **kwargs):
                if relative == incoming.name:
                    raise OSError('simulated fresh incoming read failure')
                return real_capture(root, relative, **kwargs)

            def recording_hash(path):
                hash_calls.append(path)
                return real_hash(path)

            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file',
                                 side_effect=oserror_capture), \
                    patch.object(ruijerd_upload_store, '_get_upload_hash',
                                 side_effect=recording_hash):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused)
            self.assertEqual(str(incoming), selected)
            self.assertEqual([], hash_calls,
                             'unverifiable incoming must return before any candidate advisory read')
            self.assertEqual(self.ORIGINAL, incoming.read_bytes())
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_candidate_hash_helper_maps_advisory_failure_to_non_match(self):
        # Shared candidate policy (Rule 15): advisory OSError maps to
        # non-match without invoking fresh capture; fresh OSError also
        # maps to non-match; control-flow CancelledError propagates exact.
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp)
            candidate = uploads / 'canonical.txt'
            candidate.write_bytes(self.ORIGINAL)
            digest = hashlib.sha256(self.ORIGINAL).hexdigest()
            real_fresh = ruijerd_upload_store._get_fresh_upload_hash
            fresh_calls = []

            def recording_fresh(path):
                fresh_calls.append(path)
                return real_fresh(path)

            def advisory_oserror(path):
                raise PermissionError('simulated advisory candidate read failure')

            with patch.object(ruijerd_upload_store, '_get_upload_hash', side_effect=advisory_oserror), \
                    patch.object(ruijerd_upload_store, '_get_fresh_upload_hash', side_effect=recording_fresh):
                self.assertFalse(script._is_candidate_upload_hash_match(str(candidate), digest))
            self.assertEqual([], fresh_calls,
                             'advisory failure must short-circuit before fresh capture')

            def fresh_oserror(path):
                raise OSError('simulated fresh candidate read failure')

            with patch.object(ruijerd_upload_store, '_get_fresh_upload_hash', side_effect=fresh_oserror):
                self.assertFalse(script._is_candidate_upload_hash_match(str(candidate), digest))

            sentinel = asyncio.CancelledError('advisory cancelled')

            def advisory_cancelling(path):
                raise sentinel

            with patch.object(ruijerd_upload_store, '_get_upload_hash', side_effect=advisory_cancelling):
                with self.assertRaises(asyncio.CancelledError) as caught:
                    script._is_candidate_upload_hash_match(str(candidate), digest)
            self.assertIs(sentinel, caught.exception)

            # Positive/negative controls through the real helper.
            self.assertTrue(script._is_candidate_upload_hash_match(str(candidate), digest))
            self.assertFalse(script._is_candidate_upload_hash_match(
                str(candidate), hashlib.sha256(self.CHANGED).hexdigest()))

    def test_candidate_advisory_permission_error_skips_candidate_and_retains_incoming(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, _before = self._setup_uploads(tmp)
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            real_hash = ruijerd_upload_store._get_upload_hash
            real_capture = script.capture_scope_file
            capture_calls = []

            def advisory_permission_error(path):
                if Path(path) == canonical:
                    raise PermissionError('simulated advisory candidate read failure')
                return real_hash(path)

            def recording_capture(root, relative, **kwargs):
                capture_calls.append(relative)
                return real_capture(root, relative, **kwargs)

            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch.object(ruijerd_upload_store, '_get_upload_hash', side_effect=advisory_permission_error), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file', side_effect=recording_capture):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused, 'unreadable candidate must be skipped, not reused')
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                             'incoming upload must be retained, not discarded')
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())
            self.assertNotIn(canonical.name, capture_calls,
                             'advisory failure must skip before fresh candidate capture')

    def test_fresh_capture_cancelled_error_propagates_exact_instance(self):
        # CancelledError is a BaseException, not ValueError/OSError: the
        # (ValueError, OSError) fail-closed catches must not convert it
        # into a false successful "no duplicate" (path, False) result.
        for target in ('candidate', 'incoming'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                with ruijerd_upload_store._upload_hash_lock:
                    ruijerd_upload_store._upload_hash_cache.clear()
                uploads, canonical, _before = self._setup_uploads(tmp)
                incoming = uploads / 'incoming.txt'
                incoming.write_bytes(self.ORIGINAL)
                real_capture = script.capture_scope_file
                sentinel = asyncio.CancelledError('fresh capture cancelled')
                blocked = canonical.name if target == 'candidate' else incoming.name

                def cancelling_capture(root, relative, **kwargs):
                    if relative == blocked:
                        raise sentinel
                    return real_capture(root, relative, **kwargs)

                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file',
                                     side_effect=cancelling_capture):
                    with self.assertRaises(asyncio.CancelledError) as caught:
                        script._reuse_duplicate_upload(str(incoming))
                self.assertIs(sentinel, caught.exception)
                self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                                 'propagated cancellation must not discard incoming')
                self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    def test_stale_hint_mismatch_evicts_and_rewarms_without_repeated_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, before = self._setup_uploads(tmp)
            _rewrite_inplace(canonical, self.CHANGED, before)
            # Advisory digest is the stale ORIGINAL hint; current bytes are
            # CHANGED after the timestamp-preserving rewrite.
            original_digest = hashlib.sha256(self.ORIGINAL).hexdigest()
            changed_digest = hashlib.sha256(self.CHANGED).hexdigest()
            incoming = uploads / 'incoming.txt'
            incoming.write_bytes(self.ORIGINAL)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                selected, reused = script._reuse_duplicate_upload(str(incoming))
            self.assertFalse(reused, 'stale canonical must not be selected')
            self.assertEqual(str(incoming), selected)
            self.assertEqual(self.ORIGINAL, incoming.read_bytes(),
                             'incoming upload must be retained, not discarded')
            self.assertEqual(self.CHANGED, canonical.read_bytes())
            with ruijerd_upload_store._upload_hash_lock:
                self.assertNotIn(str(canonical), ruijerd_upload_store._upload_hash_cache,
                                 'disproven stale hint must be evicted')
            # A later advisory lookup warms current bytes without fresh I/O,
            # and a repeat check for the old digest then short-circuits.
            real_fresh = ruijerd_upload_store._get_fresh_upload_hash
            fresh_calls = []

            def recording_fresh(path):
                fresh_calls.append(path)
                return real_fresh(path)

            with patch.object(ruijerd_upload_store, '_get_fresh_upload_hash',
                             side_effect=recording_fresh):
                warmed = ruijerd_upload_store._get_upload_hash(str(canonical))
                self.assertEqual(changed_digest, warmed)
                self.assertEqual([], fresh_calls,
                                 'advisory rewarming must not call fresh capture')
                self.assertFalse(script._is_candidate_upload_hash_match(
                    str(canonical), original_digest))
                self.assertEqual([], fresh_calls,
                                 'warmed current digest must stop repeated fresh scans')
                self.assertTrue(script._is_candidate_upload_hash_match(
                    str(canonical), changed_digest))
                self.assertEqual([str(canonical)], fresh_calls,
                                 'advisory match must still run the fresh authority')
            with ruijerd_upload_store._upload_hash_lock:
                self.assertLessEqual(
                    len(ruijerd_upload_store._upload_hash_cache),
                    ruijerd_upload_store.MAX_UPLOAD_HASH_CACHE_ENTRIES)
                self.assertIn(str(canonical), ruijerd_upload_store._upload_hash_cache)
            self.assertEqual(self.CHANGED, canonical.read_bytes())

    def test_interleaved_new_cache_entry_preserved_on_stale_eviction(self):
        for variant in ('same_valued_aba', 'different_value', 'absent'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                with ruijerd_upload_store._upload_hash_lock:
                    ruijerd_upload_store._upload_hash_cache.clear()
                uploads, canonical, before = self._setup_uploads(tmp)
                _rewrite_inplace(canonical, self.CHANGED, before)
                original_digest = hashlib.sha256(self.ORIGINAL).hexdigest()
                changed_digest = hashlib.sha256(self.CHANGED).hexdigest()
                with ruijerd_upload_store._upload_hash_lock:
                    original_entry = ruijerd_upload_store._upload_hash_cache[str(canonical)]
                installed = []
                real_fresh = ruijerd_upload_store._get_fresh_upload_hash

                def interleaving_fresh(path):
                    if Path(path) == canonical:
                        with ruijerd_upload_store._upload_hash_lock:
                            if variant == 'same_valued_aba':
                                # New tuple object, equal values: ABA must
                                # still be preserved (identity, not equality).
                                new_entry = (original_entry[0], original_entry[1])
                                ruijerd_upload_store._upload_hash_cache[str(canonical)] = new_entry
                                installed.append(new_entry)
                            elif variant == 'different_value':
                                new_entry = (original_entry[0], changed_digest)
                                ruijerd_upload_store._upload_hash_cache[str(canonical)] = new_entry
                                installed.append(new_entry)
                            else:
                                ruijerd_upload_store._upload_hash_cache.pop(str(canonical), None)
                                installed.append(None)
                        return real_fresh(path)
                    return real_fresh(path)

                with patch.object(ruijerd_upload_store, '_get_fresh_upload_hash',
                                 side_effect=interleaving_fresh):
                    self.assertFalse(script._is_candidate_upload_hash_match(
                        str(canonical), original_digest))
                with ruijerd_upload_store._upload_hash_lock:
                    if variant == 'absent':
                        self.assertNotIn(str(canonical), ruijerd_upload_store._upload_hash_cache,
                                         'absent hint must stay absent')
                    else:
                        self.assertIs(installed[0],
                                      ruijerd_upload_store._upload_hash_cache[str(canonical)],
                                      'interleaved/newer entry must be preserved')
                        self.assertIsNot(original_entry,
                                         ruijerd_upload_store._upload_hash_cache[str(canonical)])

    def test_failed_or_cancelled_fresh_read_preserves_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, canonical, before = self._setup_uploads(tmp)
            _rewrite_inplace(canonical, self.CHANGED, before)
            original_digest = hashlib.sha256(self.ORIGINAL).hexdigest()
            with ruijerd_upload_store._upload_hash_lock:
                original_entry = ruijerd_upload_store._upload_hash_cache[str(canonical)]
            failures = [
                OSError('simulated fresh candidate read failure'),
                ValueError('Scope file changed while reading.'),
            ]
            for failure in failures:
                with self.subTest(failure=type(failure).__name__), \
                        patch.object(ruijerd_upload_store, '_get_fresh_upload_hash',
                                     side_effect=failure):
                    self.assertFalse(script._is_candidate_upload_hash_match(
                        str(canonical), original_digest),
                        'unverifiable candidate is a conservative non-match')
                with ruijerd_upload_store._upload_hash_lock:
                    self.assertIs(original_entry,
                                  ruijerd_upload_store._upload_hash_cache[str(canonical)],
                                  'failed fresh read must not evict the hint')
            sentinel = asyncio.CancelledError('fresh candidate cancelled')
            with patch.object(ruijerd_upload_store, '_get_fresh_upload_hash',
                             side_effect=sentinel):
                with self.assertRaises(asyncio.CancelledError) as caught:
                    script._is_candidate_upload_hash_match(
                        str(canonical), original_digest)
            self.assertIs(sentinel, caught.exception)
            with ruijerd_upload_store._upload_hash_lock:
                self.assertIs(original_entry,
                              ruijerd_upload_store._upload_hash_cache[str(canonical)],
                              'cancelled fresh read must not evict the hint')

    def test_fixture_invariant_guard_active_under_optimize(self):
        old_sources = {
            '_rewrite_inplace': (
                "def _rewrite_inplace(path, data, before):\n"
                "    path.write_bytes(data)\n"
                "    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))\n"
                "    after = path.stat()\n"
                "    assert after.st_size == before.st_size and after.st_mtime_ns == before.st_mtime_ns\n"
            ),
            '_rewrite_replacement': (
                "def _rewrite_replacement(path, data, before):\n"
                "    staging = path.with_name(path.name + '.staging')\n"
                "    staging.write_bytes(data)\n"
                "    os.replace(staging, path)\n"
                "    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))\n"
                "    after = path.stat()\n"
                "    assert after.st_size == before.st_size and after.st_mtime_ns == before.st_mtime_ns\n"
            ),
        }
        old_ns = 946684800_000_000_000

        def scratch(uploads):
            path = uploads / 'scratch.txt'
            path.write_bytes(self.ORIGINAL)
            os.utime(path, ns=(old_ns, old_ns))
            return path, path.stat()

        def compile_helper(source, name, optimize):
            namespace = {'os': os}
            exec(compile(source, f'<{name}>', 'exec', optimize=optimize), namespace)
            return namespace[name]

        for name, old_source in old_sources.items():
            fixed_source = inspect.getsource(globals()[name])
            for optimize in (0, 1, 2):
                with self.subTest(helper=name, optimize=optimize,
                                  kind='fixed'):
                    compiled = compile_helper(fixed_source, name, optimize)
                    with tempfile.TemporaryDirectory() as tmp:
                        path, before = scratch(Path(tmp))
                        with patch('os.utime', side_effect=lambda *a, **k: None):
                            with self.assertRaises(
                                    AssertionError,
                                    msg='fixed fixture helper must reject a bad restore'):
                                compiled(path, self.CHANGED, before)
            for optimize in (1, 2):
                with self.subTest(helper=name, optimize=optimize,
                                  kind='old'):
                    compiled_old = compile_helper(old_source, name, optimize)
                    with tempfile.TemporaryDirectory() as tmp:
                        path, before = scratch(Path(tmp))
                        with patch('os.utime', side_effect=lambda *a, **k: None):
                            # Bare assert is stripped: must NOT raise,
                            # so the old oracle cannot fail this test.
                            compiled_old(path, self.CHANGED, before)
                        self.assertNotEqual(
                            before.st_mtime_ns, path.stat().st_mtime_ns,
                            'old helper under optimize must leave a bad fixture undetected')
            with self.subTest(helper=name, optimize=1,
                              kind='fixed-happy'):
                compiled = compile_helper(fixed_source, name, 1)
                with tempfile.TemporaryDirectory() as tmp:
                    path, before = scratch(Path(tmp))
                    compiled(path, self.CHANGED, before)
                    after = path.stat()
                    self.assertEqual(before.st_size, after.st_size)
                    self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
                    self.assertEqual(self.CHANGED, path.read_bytes())


class UploadHandlerFreshDedupeTests(unittest.IsolatedAsyncioTestCase):
    """Real upload handlers must persist the incoming bytes, not a stale
    canonical whose current bytes differ from the cached digest."""

    ORIGINAL = b'AAAA' * 10
    CHANGED = b'BBBB' * 10

    @asynccontextmanager
    async def environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / 'uploads'
            uploads.mkdir()
            app = FastAPI()
            app.include_router(script.router)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)):
                async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app, raise_app_exceptions=False),
                        base_url='http://fixture') as client:
                    yield root, uploads, client

    async def _upload_txt(self, client, raw, name='book.txt'):
        return await client.post(
            '/api/upload', params={'select_active': 'false'},
            files={'file': (name, raw, 'text/plain')})

    async def test_listing_hash_is_fresh_after_completed_timestamp_preserving_rewrite(self):
        for rewrite in (_rewrite_inplace, _rewrite_replacement):
            for suffix in ('.txt', '.md'):
                with self.subTest(rewrite=rewrite.__name__, suffix=suffix):
                    async with self.environment() as (_root, uploads, client):
                        canonical = uploads / ('book' + suffix)
                        canonical.write_bytes(self.ORIGINAL)
                        before = canonical.stat()
                        original_digest = hashlib.sha256(self.ORIGINAL).hexdigest()
                        self.assertEqual(original_digest, ruijerd_upload_store._get_upload_hash(str(canonical)))
                        first = await client.get('/api/uploads')
                        self.assertEqual(200, first.status_code, first.text)
                        self.assertEqual(original_digest, first.json()[0]['sha256'])
                        rewrite(canonical, self.CHANGED, before)
                        second = await client.get('/api/uploads')
                        self.assertEqual(200, second.status_code, second.text)
                        row = second.json()[0]
                        self.assertEqual(canonical.name, row['filename'])
                        self.assertEqual(len(self.CHANGED), row['size'])
                        self.assertEqual(hashlib.sha256(self.CHANGED).hexdigest(), row['sha256'])
                        self.assertEqual(self.CHANGED, canonical.read_bytes())

    async def test_listing_does_not_fabricate_identity_when_fresh_capture_is_unavailable(self):
        for failure in (PermissionError('unreadable'), OSError('read failed'),
                        ValueError('changed while reading'), FileNotFoundError('gone')):
            with self.subTest(failure=type(failure).__name__):
                async with self.environment() as (_root, uploads, client):
                    canonical = uploads / 'book.txt'
                    canonical.write_bytes(self.ORIGINAL)
                    ruijerd_upload_store._get_upload_hash(str(canonical))
                    with patch.object(ruijerd_upload_store, '_get_fresh_upload_hash', side_effect=failure):
                        response = await client.get('/api/uploads')
                    self.assertEqual(200, response.status_code, response.text)
                    rows = response.json()
                    if isinstance(failure, FileNotFoundError):
                        self.assertEqual([], rows)
                    else:
                        self.assertEqual('book.txt', rows[0]['filename'])
                        self.assertIsNone(rows[0]['sha256'])
                    self.assertEqual(self.ORIGINAL, canonical.read_bytes())

    async def test_listing_keeps_unhashable_upload_visible_and_other_digests_fresh(self):
        async with self.environment() as (_root, uploads, client):
            (uploads / 'large.txt').write_bytes(self.ORIGINAL)
            (uploads / 'small.md').write_bytes(b'OK')
            with patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_SCRIPT_UPLOAD_BYTES', 8):
                response = await client.get('/api/uploads')
            self.assertEqual(200, response.status_code, response.text)
            rows = response.json()
            self.assertEqual(['large.txt', 'small.md'], [row['filename'] for row in rows])
            self.assertIsNone(rows[0]['sha256'])
            self.assertEqual(hashlib.sha256(b'OK').hexdigest(), rows[1]['sha256'])

    async def _upload_epub(self, client, raw, name='book.epub'):
        return await client.post(
            '/api/upload', params={'select_active': 'false'},
            files={'file': (name, raw, 'application/epub+zip')})

    async def test_txt_handler_same_size_restored_mtime_canonical_not_reused(self):
        for suffix in ('.txt', '.md'):
            with self.subTest(suffix=suffix):
                async with self.environment() as (_root, uploads, client):
                    first = await self._upload_txt(
                        client, self.ORIGINAL, f'book{suffix}')
                    self.assertEqual(200, first.status_code, first.text)
                    self.assertFalse(first.json()['reused'])
                    canonical = uploads / f'book{suffix}'
                    self.assertEqual(self.ORIGINAL, canonical.read_bytes())
                    before = canonical.stat()
                    ruijerd_upload_store._get_upload_hash(str(canonical))
                    _rewrite_inplace(canonical, self.CHANGED, before)
                    second = await self._upload_txt(
                        client, self.ORIGINAL, f'again{suffix}')
                    self.assertEqual(200, second.status_code, second.text)
                    self.assertFalse(second.json()['reused'])
                    persisted = Path(second.json()['path'])
                    self.assertEqual(self.ORIGINAL, persisted.read_bytes(),
                                     'persisted selected file must hold incoming bytes')
                    self.assertEqual(self.CHANGED, canonical.read_bytes())

    async def test_txt_handler_true_duplicate_reused(self):
        async with self.environment() as (_root, uploads, client):
            first = await self._upload_txt(client, self.ORIGINAL)
            self.assertEqual(200, first.status_code, first.text)
            second = await self._upload_txt(client, self.ORIGINAL, 'again.txt')
            self.assertEqual(200, second.status_code, second.text)
            self.assertTrue(second.json()['reused'])
            self.assertEqual(self.ORIGINAL, Path(second.json()['path']).read_bytes())
            self.assertEqual(['book.txt'], sorted(p.name for p in uploads.iterdir()))

    async def test_epub_handler_same_size_restored_mtime_canonical_txt_not_reused(self):
        async with self.environment() as (_root, uploads, client):
            raw = _synthetic_epub(self.ORIGINAL)
            first = await self._upload_epub(client, raw)
            self.assertEqual(200, first.status_code, first.text)
            canonical = uploads / 'book.txt'
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())
            before = canonical.stat()
            ruijerd_upload_store._get_upload_hash(str(canonical))
            _rewrite_inplace(canonical, self.CHANGED, before)
            second = await self._upload_epub(client, raw, 'again.epub')
            self.assertEqual(200, second.status_code, second.text)
            self.assertFalse(second.json()['reused'])
            persisted = Path(second.json()['path'])
            self.assertEqual(self.ORIGINAL, persisted.read_bytes(),
                             'persisted EPUB canonical TXT must hold extracted bytes')
            self.assertEqual(self.CHANGED, canonical.read_bytes(),
                             'changed canonical must be left untouched')
            retained = Path(second.json()['retained_epub'])
            retained_path = retained if retained.is_absolute() else uploads / retained.name
            self.assertEqual(raw, retained_path.read_bytes())

    async def test_epub_handler_replacement_canonical_txt_not_reused(self):
        async with self.environment() as (_root, uploads, client):
            raw = _synthetic_epub(self.ORIGINAL)
            first = await self._upload_epub(client, raw)
            self.assertEqual(200, first.status_code, first.text)
            canonical = uploads / 'book.txt'
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())
            before = canonical.stat()
            ruijerd_upload_store._get_upload_hash(str(canonical))
            _rewrite_replacement(canonical, self.CHANGED, before)
            second = await self._upload_epub(client, raw, 'again.epub')
            self.assertEqual(200, second.status_code, second.text)
            self.assertFalse(second.json()['reused'])
            self.assertEqual(self.ORIGINAL, Path(second.json()['path']).read_bytes())
            self.assertEqual(self.CHANGED, canonical.read_bytes())

    async def test_txt_handler_advisory_permission_error_publishes_new_group(self):
        for suffix in ('.txt', '.md'):
            with self.subTest(suffix=suffix):
                async with self.environment() as (_root, uploads, client):
                    first = await self._upload_txt(client, self.ORIGINAL, f'book{suffix}')
                    self.assertEqual(200, first.status_code, first.text)
                    canonical = uploads / f'book{suffix}'
                    self.assertEqual(self.ORIGINAL, canonical.read_bytes())
                    before = {path.name: path.read_bytes() for path in uploads.iterdir()}
                    real_hash = ruijerd_upload_store._get_upload_hash

                    def advisory_permission_error(path):
                        if Path(path) == canonical:
                            raise PermissionError('simulated advisory candidate read failure')
                        return real_hash(path)

                    with patch.object(ruijerd_upload_store, '_get_upload_hash', side_effect=advisory_permission_error):
                        second = await self._upload_txt(client, self.ORIGINAL, f'again{suffix}')
                    self.assertEqual(200, second.status_code, second.text)
                    self.assertFalse(second.json()['reused'])
                    persisted = Path(second.json()['path'])
                    self.assertEqual(self.ORIGINAL, persisted.read_bytes(),
                                     'persisted new file must hold incoming bytes')
                    self.assertEqual(self.ORIGINAL, canonical.read_bytes())
                    after = {path.name: path.read_bytes() for path in uploads.iterdir()}
                    for name, data in before.items():
                        self.assertEqual(data, after[name],
                                         f'pre-existing file {name} must be unchanged')
                    self.assertIn(persisted.name, set(after) - set(before))

    async def test_epub_handler_advisory_permission_error_publishes_new_group(self):
        async with self.environment() as (_root, uploads, client):
            raw = _synthetic_epub(self.ORIGINAL)
            first = await self._upload_epub(client, raw)
            self.assertEqual(200, first.status_code, first.text)
            canonical = uploads / 'book.txt'
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())
            before = {path.name: path.read_bytes() for path in uploads.iterdir()}
            real_hash = ruijerd_upload_store._get_upload_hash

            def advisory_permission_error(path):
                if Path(path) == canonical:
                    raise PermissionError('simulated advisory candidate read failure')
                return real_hash(path)

            with patch.object(ruijerd_upload_store, '_get_upload_hash', side_effect=advisory_permission_error):
                second = await self._upload_epub(client, raw, 'again.epub')
            self.assertEqual(200, second.status_code, second.text)
            self.assertFalse(second.json()['reused'])
            persisted = Path(second.json()['path'])
            self.assertEqual(self.ORIGINAL, persisted.read_bytes(),
                             'persisted EPUB canonical TXT must hold extracted bytes')
            self.assertEqual(self.ORIGINAL, canonical.read_bytes(),
                             'failed canonical must be left untouched')
            after = {path.name: path.read_bytes() for path in uploads.iterdir()}
            for name, data in before.items():
                self.assertEqual(data, after[name],
                                 f'pre-existing file {name} (canonical/provenance) must be unchanged')
            retained = Path(second.json()['retained_epub'])
            retained_path = retained if retained.is_absolute() else uploads / retained.name
            self.assertEqual(raw, retained_path.read_bytes())
            self.assertIn(persisted.name, set(after) - set(before))
            self.assertIn(retained_path.name, set(after) - set(before))
            # Coherent new group: companion bound to the new TXT + origin.
            import json as _json
            companion_name = persisted.name + '.publication.json'
            self.assertIn(companion_name, after)
            record = _json.loads(after[companion_name])
            self.assertEqual(hashlib.sha256(self.ORIGINAL).hexdigest(), record['binding']['sha256'])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record['candidates'][0]['origin']['sha256'])

    async def test_upload_cancellation_waits_for_paused_fresh_canonical_read(self):
        """Cancelling a real upload while the new fresh canonical read is
        paused in its worker: await_upload_operation must wait for the
        admitted I/O, then cancellation propagates; no publication,
        selection (the cancelled request is admitted with
        select_active=True and would otherwise select) or wrong-bytes
        mutation may happen, and stage cleanup must leave only the
        pre-existing canonical."""
        from fastapi import UploadFile

        async with self.environment() as (root, uploads, client):
            first = await self._upload_txt(client, self.ORIGINAL)
            self.assertEqual(200, first.status_code, first.text)
            canonical = uploads / 'book.txt'
            ruijerd_upload_store._get_upload_hash(str(canonical))
            uploads_before = {path.name: path.read_bytes()
                              for path in uploads.iterdir()}
            root_before = {path.name: path.read_bytes()
                           for path in root.iterdir() if path.is_file()}
            storage_before = script.get_upload_storage_bytes()
            real_capture = script.capture_scope_file
            entered, release = threading.Event(), threading.Event()

            def paused_capture(capture_root, relative, **kwargs):
                if relative == canonical.name:
                    entered.set()
                    # Finite wait: never hang the worker/cleanup forever.
                    release.wait(5)
                return real_capture(capture_root, relative, **kwargs)

            upload = UploadFile(filename='again.txt',
                                file=io.BytesIO(self.ORIGINAL))
            with patch_family(SCRIPT_ROUTER_FAMILY, 'capture_scope_file',
                              side_effect=paused_capture):
                task = asyncio.create_task(
                    script.upload_file(upload, select_active=True))
                try:
                    self.assertTrue(
                        await asyncio.to_thread(entered.wait, 3),
                        'fresh canonical read was not entered')
                    task.cancel()
                    await asyncio.sleep(0.05)
                    self.assertFalse(
                        task.done(),
                        'cancellation must wait for admitted fresh-read I/O')
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 3)
            await upload.close()
            self.assertEqual(uploads_before,
                             {path.name: path.read_bytes()
                              for path in uploads.iterdir()},
                             'no new/wrong file may be published on cancellation')
            self.assertEqual(root_before,
                             {path.name: path.read_bytes()
                              for path in root.iterdir() if path.is_file()},
                             'no book-state/provenance mutation on cancellation')
            self.assertEqual(self.ORIGINAL, canonical.read_bytes())
            self.assertEqual(storage_before, script.get_upload_storage_bytes(),
                             'cancelled stage must not remain quota-accounted')
