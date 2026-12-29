"""Fail-first unit tests for #4124 (bounded metadata.jsonl check) and #4126 (bounded atomic names + allow_nan=False).

Zero top-level hypothesis imports so this module stays bare-Python CI safe.
"""

import ast
import json
import lzma
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import alexandria_batch_processor as batch
import alexandria_run_manifest as run_manifest
import alexandria_zip_publication as publication
from tests.test_take_code_identity import get_loaded_modules


def _make_wav_bytes() -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with wave.open(str(tmp_path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(24000)
            stream.writeframes(b"\x00\x00" * 16)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


_WAV_BYTES = _make_wav_bytes()


def _write_dataset_zip(path: Path, metadata_bytes: bytes, *, compress: int = zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(path, "w", compression=compress) as archive:
        archive.writestr("train/sample_0000.wav", _WAV_BYTES)
        archive.writestr("metadata.jsonl", metadata_bytes)


class DatasetZipMetadataStreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_complete_dataset_zip_streams_metadata_without_calling_read(self):
        """#4124: checking metadata.jsonl must stream small chunks, never archive.read()."""
        zip_path = self.root / "huge_valid.zip"
        payload = b'{"audio_filepath":"train/sample_0000.wav","text":"ok"}\n' + (b" " * (4 * 1024 * 1024))
        _write_dataset_zip(zip_path, payload)
        self.assertLess(zip_path.stat().st_size, 32 * 1024)

        read_calls = []
        chunk_sizes = []
        orig_read = zipfile.ZipFile.read
        orig_open = zipfile.ZipFile.open

        def spy_read(archive, name, *args, **kwargs):
            read_calls.append(name)
            return orig_read(archive, name, *args, **kwargs)

        def spy_open(archive, name, *args, **kwargs):
            handle = orig_open(archive, name, *args, **kwargs)
            if name == "metadata.jsonl":
                orig_handle_read = handle.read

                def bounded_spy(n=-1):
                    data = orig_handle_read(n)
                    chunk_sizes.append(len(data))
                    return data

                handle.read = bounded_spy
            return handle

        with patch.object(zipfile.ZipFile, "read", spy_read), \
                patch.object(zipfile.ZipFile, "open", spy_open):
            self.assertTrue(batch._is_complete_dataset_zip_locked(str(zip_path)))

        self.assertNotIn("metadata.jsonl", read_calls)
        self.assertTrue(chunk_sizes, "metadata.jsonl was never streamed via open()")
        # First chunk from _has_non_empty_metadata must be small (<= 4096 bytes);
        # testzip() later streams the archive for CRC verification.
        self.assertLessEqual(chunk_sizes[0], batch.METADATA_CHECK_CHUNK_BYTES)

    def test_complete_dataset_zip_rejects_huge_leading_whitespace_within_cap(self):
        """#4124: a crafted 4 MiB whitespace metadata.jsonl must fail within the byte cap."""
        zip_path = self.root / "crafted_spaces.zip"
        payload = (b" " * (4 * 1024 * 1024)) + b'{"text":"late"}\n'
        _write_dataset_zip(zip_path, payload)
        self.assertLess(zip_path.stat().st_size, 32 * 1024)

        bytes_read = 0
        read_calls = []
        orig_read = zipfile.ZipFile.read
        orig_open = zipfile.ZipFile.open

        def spy_read(archive, name, *args, **kwargs):
            read_calls.append(name)
            return orig_read(archive, name, *args, **kwargs)

        def spy_open(archive, name, *args, **kwargs):
            handle = orig_open(archive, name, *args, **kwargs)
            if name == "metadata.jsonl":
                orig_handle_read = handle.read

                def counting_read(n=-1):
                    nonlocal bytes_read
                    data = orig_handle_read(n)
                    bytes_read += len(data)
                    return data

                handle.read = counting_read
            return handle

        with patch.object(zipfile.ZipFile, "read", spy_read), \
                patch.object(zipfile.ZipFile, "open", spy_open):
            self.assertFalse(batch._is_complete_dataset_zip_locked(str(zip_path)))

        self.assertNotIn("metadata.jsonl", read_calls)
        self.assertGreater(bytes_read, 0)
        self.assertLessEqual(bytes_read, batch.METADATA_CHECK_MAX_BYTES)

    def test_complete_dataset_zip_whitespace_boundaries_and_corrupt_crc_or_deflate(self):
        cap = batch.METADATA_CHECK_MAX_BYTES

        empty_zip = self.root / "empty.zip"
        _write_dataset_zip(empty_zip, b"")
        self.assertFalse(batch._is_complete_dataset_zip_locked(str(empty_zip)))

        ws_only_zip = self.root / "ws_only.zip"
        _write_dataset_zip(ws_only_zip, b" \t\r\n  ")
        self.assertFalse(batch._is_complete_dataset_zip_locked(str(ws_only_zip)))

        at_cap_ok = self.root / "at_cap_ok.zip"
        _write_dataset_zip(at_cap_ok, (b" " * (cap - 1)) + b"{")
        self.assertTrue(batch._is_complete_dataset_zip_locked(str(at_cap_ok)))

        past_cap_bad = self.root / "past_cap_bad.zip"
        _write_dataset_zip(past_cap_bad, (b" " * cap) + b"{")
        self.assertFalse(batch._is_complete_dataset_zip_locked(str(past_cap_bad)))

        # Corrupt CRC in metadata.jsonl past the initial 4 KiB must still be rejected by testzip().
        bad_crc = self.root / "bad_crc.zip"
        _write_dataset_zip(
            bad_crc,
            b'{"text":"ok"}\n' + (b"x" * 16384),
            compress=zipfile.ZIP_STORED,
        )
        raw = bytearray(bad_crc.read_bytes())
        marker = raw.rfind(b"x" * 64)
        self.assertGreater(marker, 0)
        raw[marker] ^= 0xFF
        bad_crc.write_bytes(bytes(raw))
        self.assertFalse(batch._is_complete_dataset_zip_locked(str(bad_crc)))

        # Corrupt deflate stream must return False cleanly instead of leaking zlib.error.
        bad_deflate = self.root / "bad_deflate.zip"
        _write_dataset_zip(bad_deflate, b'{"text":"ok"}\n' * 200, compress=zipfile.ZIP_DEFLATED)
        with patch.object(zipfile.ZipFile, "open", side_effect=zlib.error("corrupt deflate")):
            self.assertFalse(batch._is_complete_dataset_zip_locked(str(bad_deflate)))

        # Truncated member raising EOFError must return False cleanly (kills I05).
        with patch.object(zipfile.ZipFile, "open", side_effect=EOFError("truncated stream")):
            self.assertFalse(batch._is_complete_dataset_zip_locked(str(bad_deflate)))

    def test_zip_errors_include_available_zstd_without_importing_compression(self):
        tree = ast.parse(Path(publication.__file__).read_bytes())
        imports = {module.partition(".")[0] for _, module, _ in get_loaded_modules(tree)}
        self.assertNotIn("compression", imports)

        expected = [OSError, zipfile.BadZipFile, RuntimeError, zlib.error, lzma.LZMAError, EOFError]
        zstd = getattr(zipfile, "zstd", None)
        if zstd is not None:
            self.assertIn(zstd.ZstdError, publication._CORRUPT_ZIP_ERRORS)
            expected.append(zstd.ZstdError)
        # A wider tuple would report a programming error as a damaged dataset.
        self.assertEqual(tuple(expected), publication._CORRUPT_ZIP_ERRORS)

    def test_complete_dataset_zip_rejects_corrupt_lzma_and_zstd_members_cleanly(self):
        """Corrupt ZIP_LZMA (and ZIP_ZSTANDARD on Py 3.14+) must return False, never leak codec errors."""
        methods = [zipfile.ZIP_LZMA]
        if hasattr(zipfile, "ZIP_ZSTANDARD"):
            methods.append(zipfile.ZIP_ZSTANDARD)
        for method in methods:
            with self.subTest(compression=method):
                corrupt_zip = self.root / f"corrupt_{method}.zip"
                _write_dataset_zip(
                    corrupt_zip,
                    b'{"audio_filepath":"train/sample_0000.wav","text":"ok"}\n' * 200,
                    compress=method,
                )
                with zipfile.ZipFile(corrupt_zip) as archive:
                    info = archive.getinfo("metadata.jsonl")
                    header_offset = info.header_offset
                    compress_size = info.compress_size
                raw = bytearray(corrupt_zip.read_bytes())
                # Local file header is 30 bytes + filename + extra field length.
                name_len = int.from_bytes(raw[header_offset + 26:header_offset + 28], "little")
                extra_len = int.from_bytes(raw[header_offset + 28:header_offset + 30], "little")
                data_start = header_offset + 30 + name_len + extra_len
                self.assertGreater(compress_size, 24)
                # ZIP_LZMA has a 9-byte prefix before the LZMA stream; ZIP_ZSTANDARD
                # starts the zstd frame at data_start. Flip codec bytes directly so
                # the codec raises LZMAError / ZstdError rather than header BadZipFile.
                body_offset = data_start + (max(12, compress_size // 2) if method == zipfile.ZIP_LZMA else 0)
                for offset in range(body_offset, min(body_offset + 12, data_start + compress_size)):
                    raw[offset] ^= 0xFF
                corrupt_zip.write_bytes(bytes(raw))
                self.assertFalse(batch._is_complete_dataset_zip_locked(str(corrupt_zip)))


class AtomicJsonAndStageNameTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_write_json_atomic_succeeds_for_242_to_255_byte_targets(self):
        """#4126: write_json_atomic must not hit ENAMETOOLONG on valid 242-255 byte target names."""
        targets = [
            "a" * 237 + ".json",          # 242 bytes (previously 256 -> ENAMETOOLONG)
            "b" * 240 + ".json",          # 245 bytes
            "c" * 250 + ".json",          # 255 bytes (POSIX NAME_MAX)
            ("語" * 83) + ".json",        # 254 UTF-8 bytes
        ]
        for name in targets:
            with self.subTest(name_len=len(os.fsencode(name))):
                path = self.root / name
                run_manifest.write_json_atomic({"step": 1}, path)
                self.assertEqual({"step": 1}, json.loads(path.read_text(encoding="utf-8")))
                # Overwriting an existing 255-byte target also succeeds cleanly.
                run_manifest.write_json_atomic({"step": 2}, path)
                self.assertEqual({"step": 2}, json.loads(path.read_text(encoding="utf-8")))
                self.assertEqual([], list(self.root.glob(".*.tmp")))

    def test_write_json_atomic_rejects_nan_and_infinity_and_preserves_existing_file(self):
        """#4126: write_json_atomic must reject NaN/Infinity with ValueError and keep prior content."""
        target = self.root / "manifest.json"
        run_manifest.write_json_atomic({"ok": True}, target)
        before = target.read_bytes()

        for payload in (
            {"x": math.nan},
            {"y": math.inf},
            {"z": -math.inf},
            {"nested": [1.0, {"bad": float("nan")}]},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    run_manifest.write_json_atomic(payload, target)
                self.assertEqual(before, target.read_bytes())
                self.assertEqual([], list(self.root.glob(".*.tmp")))

        fresh = self.root / "never_created.json"
        with self.assertRaises(ValueError):
            run_manifest.write_json_atomic({"x": float("nan")}, fresh)
        self.assertFalse(fresh.exists())
        self.assertEqual([], list(self.root.glob(".*.tmp")))

    def test_apply_zip_volume_set_uses_bounded_stage_name_for_long_targets(self):
        """#4126: apply_zip_volume_set must not hit ENAMETOOLONG on 232-234 byte outputs."""
        for name in (
            "c" * 228 + ".zip",      # 232 bytes (legacy stage name would be 256 bytes)
            "d" * 230 + ".zip",      # 234 bytes (journal is 255 bytes; legacy stage would be 258)
            ("語" * 76) + ".zip",    # 232 UTF-8 bytes
        ):
            with self.subTest(name_len=len(os.fsencode(name))):
                folder = Path(tempfile.mkdtemp(dir=self.root))
                output = folder / name
                seen_stage_dir = None
                with publication.apply_zip_volume_set(output, [output.name]) as stage:
                    seen_stage_dir = stage.parent
                    self.assertLessEqual(len(os.fsencode(seen_stage_dir.name)), 255)
                    self.assertTrue(publication._is_stage_workspace_name(output, seen_stage_dir.name))
                    (stage / output.name).write_bytes(b"zip-payload")
                self.assertEqual(b"zip-payload", output.read_bytes())
                self.assertFalse(seen_stage_dir.exists())
                self.assertEqual([], list(folder.glob(".*.volumes-stage-*")))
                self.assertEqual([], list(folder.glob(".*.tmp")))

    def test_long_target_recovery_orphan_cleanup_and_move_advice_recognize_bounded_stage_name(self):
        """#4126: recovery, orphan cleanup, and move advice must recognize the bounded stage dir."""
        output = self.root / ("e" * 230 + ".zip")
        with publication.apply_zip_volume_set(output, [output.name]) as stage:
            (stage / output.name).write_bytes(b"v1")

        # 1. Interrupted publication during cleanup recovers cleanly.
        with patch.object(publication, "_retire_publication", side_effect=OSError("stopped")):
            with self.assertRaises(publication.ZipPublicationError):
                with publication.apply_zip_volume_set(output, [output.name]) as stage:
                    (stage / output.name).write_bytes(b"v2")
        self.assertTrue(Path(str(output) + publication.JOURNAL_SUFFIX).exists())
        publication.ensure_recovered_zip_family(output)
        self.assertEqual(b"v2", output.read_bytes())
        self.assertEqual([], list(self.root.glob(".*.volumes-stage-*")))

        # 2. Empty-previous bounded orphan stage dir is removed by recovery.
        prefix = publication._get_stage_workspace_prefix(output)
        self.assertLessEqual(len(os.fsencode(prefix)) + 8, 255)
        orphan = self.root / f"{prefix}deadbeef"
        (orphan / "previous").mkdir(parents=True)
        (orphan / "next").mkdir()
        (orphan / "next" / output.name).write_bytes(b"partial")
        publication.ensure_recovered_zip_family(output)
        self.assertFalse(orphan.exists())

        # 3. Move advice lists a bounded stage folder when the journal is damaged.
        held_stage = self.root / f"{prefix}keep1234"
        (held_stage / "previous").mkdir(parents=True)
        (held_stage / "previous" / output.name).write_bytes(b"old-backup")
        Path(str(output) + publication.JOURNAL_SUFFIX).write_text("", encoding="utf-8")
        with self.assertRaises(publication.ZipPublicationError) as refused:
            publication.ensure_zip_output_ready(output)
        self.assertIn(held_stage.name, str(refused.exception))
        self.assertIn(f"Do not delete {held_stage.name}", str(refused.exception))

    def test_stage_workspace_prefix_stays_bounded_even_at_255_byte_filename(self):
        """#4126: prefix calculation stays <= 255 bytes even for a full 255-byte output basename."""
        output = self.root / ("z" * 251 + ".zip")
        self.assertEqual(255, len(os.fsencode(output.name)))
        prefix = publication._get_stage_workspace_prefix(output)
        self.assertLessEqual(len(os.fsencode(prefix)) + 8, 255)
        self.assertTrue(publication._is_stage_workspace_name(output, prefix + "abcd1234"))
        # A different 255-byte output name must not match this stage dir.
        other = self.root / ("y" * 251 + ".zip")
        self.assertFalse(publication._is_stage_workspace_name(other, prefix + "abcd1234"))


if __name__ == "__main__":
    unittest.main()
