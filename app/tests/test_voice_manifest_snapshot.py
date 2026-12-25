"""An adapter alias and a plain voice path must admit the same kinds of files."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from delivery_clips import get_voice_asset_sha256
from tests import hypothesis_profile  # noqa: F401 - use the shared CI profile
from tests.test_support import skip_unless_symlink
import voice_manifest as manifest


class VoiceAssetSnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.models = self.root / 'models'
        self.current = self.models / 'current'
        self.current.mkdir(parents=True)
        (self.models / manifest.ADAPTER_ID_ALIASES_FILE).write_text(
            '{"version":1,"aliases":{"old":"current"}}', encoding='utf-8')
        self.saved = self.models / 'old'
        self.plain = self.root / 'unregistered'
        self.plain.mkdir()

    def test_snapshot_and_delivery_digest_use_all_bytes_of_the_resolved_file(self):
        content = bytes(range(256)) * 8192 + b'\x00tail'
        (self.current / 'nested').mkdir()
        for name in ('nested/ref_sample.wav', 'adapter_model.bin', 'adapter_model.safetensors', 'training_meta.json'):
            with self.subTest(name=name):
                asset = self.current / name
                asset.write_bytes(content)
                saved = str(self.saved / name)
                resolved, snapshot = manifest.get_adapter_asset_snapshot(saved)
                self.assertEqual(str(asset), resolved)
                self.assertIs(type(snapshot), bytes)
                self.assertEqual(content, snapshot)
                with patch.object(os, 'read', wraps=os.read) as read:
                    self.assertEqual(hashlib.sha256(content).hexdigest(), get_voice_asset_sha256(saved))
                self.assertEqual([1024**2, 1024**2, 6, 1], [call.args[1] for call in read.call_args_list])
        plain = self.plain / 'empty.wav'
        plain.touch()
        self.assertEqual((plain, b''), manifest.get_adapter_asset_snapshot(plain))
        with self.assertRaises(FileNotFoundError):
            manifest.get_adapter_asset_snapshot(self.plain / 'missing.wav')

    @skip_unless_symlink
    def test_links_to_regular_files_are_refused_before_open(self):
        target = self.root / 'outside.wav'
        target.write_bytes(b'outside')
        for folder, request in ((self.plain, self.plain), (self.current, self.saved)):
            (folder / 'ref.wav').symlink_to(target)
            with self.subTest(folder=folder), patch.object(os, 'open', side_effect=AssertionError('opened link')):
                with self.assertRaises(ValueError):
                    manifest.get_adapter_asset_snapshot(request / 'ref.wav')
        (self.current / 'nested').symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            manifest.get_adapter_asset_snapshot(self.saved / 'nested' / target.name)

    def test_non_regular_files_and_pipes_without_a_writer_do_not_block(self):
        with self.assertRaises(ValueError):
            manifest.get_adapter_asset_snapshot(self.plain)
        if hasattr(os, 'mkfifo'):
            for folder, request in ((self.plain, self.plain), (self.current, self.saved)):
                os.mkfifo(folder / 'ref.wav')
                with self.subTest(folder=folder):
                    # Keep a regression from hanging the test worker.
                    result = subprocess.run(
                        [sys.executable, '-c', """
import sys
sys.path.insert(0, sys.argv[1])
from voice_manifest import get_adapter_asset_snapshot
try:
    get_adapter_asset_snapshot(sys.argv[2])
except ValueError:
    sys.exit(0)
sys.exit('accepted a FIFO')
""", str(Path(__file__).resolve().parents[1]), str(request / 'ref.wav')],
                        capture_output=True, timeout=5)
                    self.assertEqual(0, result.returncode, result.stderr)

    def test_regular_file_swapped_before_open_is_not_read(self):
        asset = self.current / 'ref.wav'
        asset.write_bytes(b'first')
        other = self.root / 'replacement.wav'
        other.write_bytes(b'other')
        real_open = os.open

        def replace(path, flags):
            other.replace(path)
            return real_open(path, flags)

        with patch.object(os, 'open', replace), patch.object(os, 'read', side_effect=AssertionError('read replacement')):
            with self.assertRaises(ValueError):
                manifest.get_adapter_asset_snapshot(self.saved / 'ref.wav')

    def test_file_that_grows_before_open_is_refused_before_reading(self):
        asset = self.plain / 'ref.wav'
        asset.write_bytes(b'four')
        real_open = os.open

        def grow(path, flags):
            asset.write_bytes(b'longer')
            return real_open(path, flags)

        with patch.object(manifest, 'MAX_VOICE_ASSET_BYTES', 4), patch.object(os, 'open', grow), \
                patch.object(os, 'read', side_effect=AssertionError('read oversized file')):
            with self.assertRaisesRegex(ValueError, 'size limit'):
                manifest.get_adapter_asset_snapshot(asset)

    def test_open_flags_descriptor_type_and_cleanup(self):
        asset = self.plain / 'ref.wav'
        asset.write_bytes(b'voice')
        real_open = os.open
        opened = []

        def substitute_device(path, flags):
            self.assertEqual(asset, Path(path))
            for flag in ('O_BINARY', 'O_NOFOLLOW', 'O_NONBLOCK'):
                if hasattr(os, flag):
                    self.assertTrue(flags & getattr(os, flag), flag)
            fd = real_open(os.devnull, os.O_RDONLY)
            opened.append(fd)
            return fd

        with patch.object(os, 'open', substitute_device), patch.object(os, 'read', side_effect=AssertionError('read device')):
            with self.assertRaisesRegex(ValueError, 'regular file'):
                manifest.get_adapter_asset_snapshot(asset)
        self.assertEqual(1, len(opened))
        with self.assertRaises(OSError):
            os.fstat(opened[0])

    @given(data=st.binary(max_size=128), limit=st.integers(min_value=1, max_value=96))
    @example(data=b'1234', limit=4)
    @example(data=b'12345', limit=4)
    def test_only_complete_files_within_the_limit_are_returned(self, data, limit):
        with patch.object(manifest, 'MAX_VOICE_ASSET_BYTES', limit, create=True):
            for folder, request in ((self.plain, self.plain), (self.current, self.saved)):
                asset = folder / 'ref.wav'
                asset.write_bytes(data)
                if len(data) <= limit:
                    self.assertEqual((str(asset), data), manifest.get_adapter_asset_snapshot(str(request / asset.name)))
                else:
                    with self.assertRaisesRegex(ValueError, 'size limit'):
                        manifest.get_adapter_asset_snapshot(request / asset.name)

    def test_each_asset_limit_applies_before_reading(self):
        self.assertEqual(4 << 30, manifest.MAX_ADAPTER_WEIGHT_BYTES)
        self.assertEqual(32 << 20, manifest.MAX_ADAPTER_JSON_BYTES)
        self.assertEqual(512 << 20, manifest.MAX_VOICE_ASSET_BYTES)
        with patch.multiple(manifest, MAX_ADAPTER_JSON_BYTES=4, MAX_VOICE_ASSET_BYTES=8, MAX_ADAPTER_WEIGHT_BYTES=16):
            for suffix, ceiling in (('json', 4), ('wav', 8), ('safetensors', 16), ('BIN', 16)):
                asset = self.current / ('sample.' + suffix)
                with self.subTest(suffix=suffix):
                    asset.write_bytes(b'x' * ceiling)
                    self.assertEqual(b'x' * ceiling, manifest.get_adapter_asset_snapshot(self.saved / asset.name)[1])
                    asset.write_bytes(b'x' * (ceiling + 1))
                    with patch.object(os, 'open', side_effect=AssertionError('opened oversized file')):
                        with self.assertRaisesRegex(ValueError, 'size limit'):
                            manifest.get_adapter_asset_snapshot(self.saved / asset.name)

    def test_short_read_cannot_return_a_partial_recording_or_digest(self):
        asset = self.plain / 'ref.wav'
        asset.write_bytes(b'whole')
        for reader in (manifest.get_adapter_asset_snapshot, get_voice_asset_sha256):
            with self.subTest(reader=reader), patch.object(os, 'read', side_effect=[b'wh', b'']):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    reader(str(asset))

    def test_growth_past_the_limit_stops_after_one_extra_byte(self):
        asset = self.plain / 'ref.wav'
        asset.write_bytes(b'four')
        real_read = os.read
        requests = []

        def grow(fd, size):
            if not requests:
                with asset.open('ab') as handle:
                    handle.write(b'more data')
            requests.append(size)
            return real_read(fd, size)

        with patch.object(manifest, 'MAX_VOICE_ASSET_BYTES', 4), patch.object(os, 'read', grow):
            with self.assertRaisesRegex(ValueError, 'size limit'):
                manifest.get_adapter_asset_snapshot(asset)
        self.assertEqual([5], requests)
