import errno
import io
import json
import hashlib
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from unittest.mock import Mock, patch
from export_file_io import open_export_reader, replace_export_output
import tempfile
import unittest
import zipfile
import zlib

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

from tests import hypothesis_profile
import voice_dataset_merge
from voice_dataset_merge import get_pcm_hash, get_source_records, is_reusable_merge, merge_voice_datasets


class VoiceDatasetMergeTests(unittest.TestCase):
    def test_source_fingerprint_covers_middle_bytes_even_when_size_and_mtime_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "source.zip")
            for size in (1536 * 1024, 4 * 1024 * 1024):
                with self.subTest(size=size):
                    source.write_bytes(b"a" * size)
                    original = get_source_records([source])
                    stat = source.stat()
                    with source.open("r+b") as handle:
                        handle.seek(1200 * 1024)
                        handle.write(b"changed middle")
                    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    changed = get_source_records([source])
                    self.assertNotEqual(original, changed)
                    self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                                     changed[0]["fingerprint"]["sha256"])

    def test_changed_middle_bytes_rebuild_the_actual_merge_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, "source.zip"), Path(tmp, "merged.zip")
            self.make_zip(source, [self.make_wav(180)])
            # ZIP supports a prepended stub; keep the payload and ZIP directory
            # outside the modified middle region so edge hashes miss the change.
            source.write_bytes(b"a" * (4 * 1024 * 1024) + source.read_bytes())
            self.assertEqual("merged", merge_voice_datasets([source], output)["status"])
            self.assertEqual("reused", merge_voice_datasets([source], output)["status"])
            stat = source.stat()
            with source.open("r+b") as handle:
                handle.seek(2 * 1024 * 1024)
                handle.write(b"changed middle")
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertEqual("merged", merge_voice_datasets([source], output)["status"])
            with zipfile.ZipFile(output) as archive:
                manifest = json.loads(archive.read("merge_manifest.json"))
            self.assertEqual(get_source_records([source]), manifest["sources"])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                             manifest["sources"][0]["fingerprint"]["sha256"])

    def make_same_pcm_at_rate(self, rate):
        output = io.BytesIO()
        sf.write(output, np.arange(16, dtype=np.float32) / 128, rate,
                 format="WAV", subtype="FLOAT")
        return output.getvalue()

    def test_identical_samples_at_different_rates_remain_distinct_clips(self):
        low = self.make_same_pcm_at_rate(16000)
        high = self.make_same_pcm_at_rate(24000)
        low_pcm, low_rate = sf.read(io.BytesIO(low))
        high_pcm, high_rate = sf.read(io.BytesIO(high))
        np.testing.assert_array_equal(low_pcm, high_pcm)
        self.assertNotEqual(low_rate, high_rate)
        self.assertNotEqual(get_pcm_hash(low), get_pcm_hash(high))
        self.assertEqual(get_pcm_hash(low), get_pcm_hash(self.make_same_pcm_at_rate(16000)))
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, "source.zip"), Path(tmp, "merged.zip")
            self.make_zip(source, [low, high, low])
            merge_voice_datasets([source], output)
            with zipfile.ZipFile(output) as archive:
                rows = [json.loads(line) for line in archive.read("metadata.jsonl").splitlines()]
                rates = [sf.read(io.BytesIO(archive.read(row["audio_filepath"])))[1]
                         for row in rows]
                manifest = json.loads(archive.read("merge_manifest.json"))
            self.assertEqual([16000, 24000], rates)
            self.assertEqual(1, manifest["duplicate_clip_count"])

    def test_old_merge_cache_is_rebuilt_with_distinct_sample_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, "source.zip"), Path(tmp, "merged.zip")
            self.make_zip(source, [self.make_same_pcm_at_rate(16000),
                                   self.make_same_pcm_at_rate(24000)])
            with zipfile.ZipFile(output, "w") as archive:
                archive.writestr("merge_manifest.json", json.dumps({
                    "version": 1, "sources": get_source_records([source])}))
                archive.writestr("metadata.jsonl", "old incomplete merge")
            result = merge_voice_datasets([source], output)
            self.assertEqual("merged", result["status"])
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(2, len(archive.read("metadata.jsonl").splitlines()))
            self.assertEqual("reused", merge_voice_datasets([source], output)["status"])

    def test_channel_shape_retains_distinct_timelines_and_rebuilds_v5_cache(self):
        clips = []
        samples = np.arange(2400, dtype=np.float32) / 4096
        for shape in ((2400, 1), (1200, 2)):
            output = io.BytesIO()
            sf.write(output, samples.reshape(shape), 24000, format="WAV", subtype="FLOAT")
            clips.append(output.getvalue())
        self.assertNotEqual(get_pcm_hash(clips[0]), get_pcm_hash(clips[1]))
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, "source.zip"), Path(tmp, "merged.zip")
            self.make_zip(source, [*clips, clips[0]])
            with zipfile.ZipFile(output, "w") as archive:
                archive.writestr("merge_manifest.json", json.dumps({
                    "version": 5, "sources": get_source_records([source])}))
            result = merge_voice_datasets([source], output)
            self.assertEqual("merged", result["status"])
            with zipfile.ZipFile(output) as archive:
                rows = [json.loads(line) for line in archive.read("metadata.jsonl").splitlines()]
                shapes = [sf.read(io.BytesIO(archive.read(row["audio_filepath"])),
                                  always_2d=True)[0].shape for row in rows]
                manifest = json.loads(archive.read("merge_manifest.json"))
            self.assertEqual([(2400, 1), (1200, 2)], shapes)
            self.assertEqual(1, manifest["duplicate_clip_count"])
            self.assertEqual("reused", merge_voice_datasets([source], output)["status"])

    def make_wav(self, frequency):
        output = io.BytesIO()
        times = np.arange(8000, dtype=np.float32) / 16000
        sf.write(output, 0.1 * np.sin(2 * np.pi * frequency * times), 16000,
                 format="WAV", subtype="FLOAT")
        return output.getvalue()

    def make_zip(self, path, clips):
        with zipfile.ZipFile(path, "w") as archive:
            metadata = []
            transcripts = {}
            for index, wav in enumerate(clips):
                name = f"train/sample_{index}.wav"
                archive.writestr(name, wav)
                metadata.append({"audio_filepath": name, "text": transcripts.setdefault(get_pcm_hash(wav), f"line {index}")})
            archive.writestr("metadata.jsonl", "".join(json.dumps(item) + "\n" for item in metadata))
            archive.writestr("ref.wav", clips[0])

    def test_merge_preserves_unique_clips_provenance_and_removes_pcm_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, output = Path(tmp, "one.zip"), Path(tmp, "two.zip"), Path(tmp, "merged.zip")
            shared = self.make_wav(180)
            self.make_zip(first, [shared, self.make_wav(220)])
            self.make_zip(second, [shared, self.make_wav(260)])

            result = merge_voice_datasets([second, first], output)
            with zipfile.ZipFile(output) as archive:
                metadata = [json.loads(line) for line in archive.read("metadata.jsonl").splitlines()]
                manifest = json.loads(archive.read("merge_manifest.json"))

            self.assertEqual("merged", result["status"])
            self.assertEqual(3, len(metadata))
            self.assertEqual(1, manifest["duplicate_clip_count"])
            self.assertEqual(4, len(manifest["provenance"]))
            self.assertTrue(is_reusable_merge(output, get_source_records([first, second])))
            self.assertEqual("reused", merge_voice_datasets([first, second], output)["status"])

    def test_failed_merge_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, output = Path(tmp, "bad.zip"), Path(tmp, "merged.zip")
            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("unrelated.txt", "data")
            output.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "metadata.jsonl"):
                merge_voice_datasets([bad], output)
            self.assertEqual(b"previous", output.read_bytes())

    def test_invalid_metadata_is_reported_as_validation_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, output = Path(tmp, "bad.zip"), Path(tmp, "merged.zip")
            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("metadata.jsonl", "{not-json}\n")
            with self.assertRaisesRegex(ValueError, "metadata.jsonl is invalid"):
                merge_voice_datasets([bad], output)




class MergeArtifactRecoveryTests(unittest.TestCase):
    def test_invalid_utf8_manifest_is_rebuilt_as_real_audio_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, 'source.zip'), Path(tmp, 'merged.zip')
            clip = VoiceDatasetMergeTests.make_wav(self, 180)
            VoiceDatasetMergeTests.make_zip(self, source, [clip])
            with zipfile.ZipFile(output, 'w') as archive:
                archive.writestr('merge_manifest.json', b'{"broken": "\xff"}')
            sources = get_source_records([source])
            self.assertFalse(is_reusable_merge(output, sources))
            self.assertEqual('merged', merge_voice_datasets([source], output)['status'])
            with zipfile.ZipFile(output) as archive:
                manifest = json.loads(archive.read('merge_manifest.json'))
                rows = [json.loads(line) for line in archive.read('metadata.jsonl').splitlines()]
                audio, rate = sf.read(io.BytesIO(archive.read(rows[0]['audio_filepath'])))
            self.assertEqual(sources, manifest['sources'])
            self.assertEqual(8000, len(audio))
            self.assertEqual(16000, rate)
            self.assertEqual('reused', merge_voice_datasets([source], output)['status'])

    def test_fingerprint_metadata_and_hash_describe_same_opened_inode(self):
        from unittest.mock import patch
        from voice_dataset_merge import get_file_fingerprint
        for replace_before_open in (True, False):
            with self.subTest(replace_before_open=replace_before_open), tempfile.TemporaryDirectory() as tmp:
                source, replacement = Path(tmp, 'source.zip'), Path(tmp, 'replacement.zip')
                source.write_bytes(b'old bytes')
                replacement.write_bytes(b'replacement archive bytes')
                os.utime(source, ns=(1000000000, 1000000000))
                os.utime(replacement, ns=(2000000000, 2000000000))
                expected_path = replacement if replace_before_open else source
                expected_stat = expected_path.stat()
                expected_bytes = expected_path.read_bytes()
                real_open = Path.open
                def open_replaced(path, *args, **kwargs):
                    if path == source and args == ('rb',):
                        if replace_before_open:
                            replace_export_output(replacement, source)
                            return real_open(path, *args, **kwargs)
                        handle = open_export_reader(path)
                        replace_export_output(replacement, source)
                        return handle
                    return real_open(path, *args, **kwargs)
                with patch.object(Path, 'open', open_replaced):
                    fingerprint = get_file_fingerprint(source)
                self.assertEqual({'size': expected_stat.st_size, 'mtime_ns': expected_stat.st_mtime_ns,
                    'sha256': hashlib.sha256(expected_bytes).hexdigest()}, fingerprint)


def _make_sample_wav(frequency: float = 180.0) -> bytes:
    output = io.BytesIO()
    times = np.arange(2400, dtype=np.float32) / 16000
    sf.write(output, 0.1 * np.sin(2 * np.pi * frequency * times), 16000,
             format="WAV", subtype="FLOAT")
    return output.getvalue()


def _write_symlink_zip_member(archive: zipfile.ZipFile, name: str, target: str) -> None:
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive.writestr(info, target.encode("utf-8"))


def _max_safe_filename_bytes(parent: Path) -> int:
    if os.name == "nt":
        return max(24, 254 - len(str(parent)))
    return 255


_WIN_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def _fit_utf8_zip_name(stem_chars: str, max_bytes: int) -> str:
    suffix = ".zip"
    budget = max_bytes - len(suffix)
    kept = []
    used = 0
    for ch in stem_chars:
        size = len(ch.encode("utf-8"))
        if used + size > budget:
            break
        kept.append(ch)
        used += size
    stem = "".join(kept).strip(" .") or "clip"
    if stem.lower() in _WIN_RESERVED:
        stem = f"v_{stem}"
    return stem + suffix


_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=20),
)
_NON_DICT_JSON = st.one_of(
    _JSON_SCALARS,
    st.lists(_JSON_SCALARS, max_size=5),
)
_BAD_PATH_VALUES = st.one_of(
    st.integers(),
    st.booleans(),
    st.lists(st.text(max_size=8), max_size=3),
    st.dictionaries(st.text(max_size=4), st.integers(), max_size=2),
    st.sampled_from(["", "   ", "../evil.wav", "/abs.wav", "train/../evil.wav",
                     "C:/abs.wav", "train\\a.wav", "a\x00b.wav"]),
)
_SAFE_NAME_CHARS = st.sampled_from(
    list("abcdefghijklmnopqrstuvwxyz0123456789-_") + ["é", "語", "д"]
)


class VoiceDatasetMergeSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wav_a = _make_sample_wav(180.0)
        cls.wav_b = _make_sample_wav(240.0)

    def _write_valid_source(self, path: Path, wav: bytes | None = None, *,
                            text: str = "Synthetic line.", extra_files: dict | None = None) -> Path:
        clip = self.wav_a if wav is None else wav
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("train/a.wav", clip)
            archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": text}) + "\n")
            archive.writestr("ref.wav", clip)
            if extra_files:
                for member_name, payload in extra_files.items():
                    archive.writestr(member_name, payload)
        return path

    def test_is_reusable_merge_rejects_malformed_deep_and_nonfinite_manifests(self):
        deep_arr = "[" * 1500 + "0" + "]" * 1500
        deep_obj = '{"a":' * 1500 + "1" + "}" * 1500
        deep_wrapped = '{"version": 7, "sources": [], "extra": ' + deep_obj + "}"
        bad_payloads = [
            ("list", b"[]"),
            ("string", b'"x"'),
            ("int", b"123"),
            ("null", b"null"),
            ("bool", b"true"),
            ("invalid_utf8", b"\xff\xfe\x80"),
            ("deep_arr_1500", deep_arr.encode("utf-8")),
            ("deep_obj_1500", deep_obj.encode("utf-8")),
            ("deep_wrapped_1500", deep_wrapped.encode("utf-8")),
            ("nan", b'{"version": 7, "sources": [], "extra": NaN}'),
            ("infinity", b'{"version": 7, "sources": [], "extra": Infinity}'),
            ("overflow_1e309", b'{"version": 7, "sources": [], "extra": 1e309}'),
            ("overflow_neg_1e309", b'{"version": 7, "sources": [], "extra": -1e309}'),
            ("top_1e309", b"1e309"),
            ("depth_65", b'{"version": 7, "sources": [], "extra": ' + b'{"a":' * 65 + b"1" + b"}" * 65 + b"}"),
            ("bool_version", b'{"version": true, "sources": []}'),
            ("float_version", b'{"version": 7.0, "sources": []}'),
            ("str_sources", b'{"version": 7, "sources": "bad"}'),
            ("int_source_item", b'{"version": 7, "sources": [123]}'),
            ("non_str_path", b'{"version": 7, "sources": [{"path": ["x"], "fingerprint": {"size": 1, "mtime_ns": 1, "sha256": "a"}}]}'),
            ("bool_size", b'{"version": 7, "sources": [{"path": "x", "fingerprint": {"size": true, "mtime_ns": 1, "sha256": "a"}}]}'),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, payload in bad_payloads:
                with self.subTest(case=label):
                    archive_path = root / f"{label}.zip"
                    with zipfile.ZipFile(archive_path, "w") as archive:
                        archive.writestr("merge_manifest.json", payload)
                    self.assertFalse(is_reusable_merge(archive_path, []))

            symlink_zip = root / "manifest_symlink.zip"
            with zipfile.ZipFile(symlink_zip, "w") as archive:
                _write_symlink_zip_member(archive, "merge_manifest.json", "other.json")
            self.assertFalse(is_reusable_merge(symlink_zip, []))

            bom_zip = root / "bom_valid.zip"
            with zipfile.ZipFile(bom_zip, "w") as archive:
                archive.writestr(
                    "merge_manifest.json",
                    b"\xef\xbb\xbf" + json.dumps({"version": voice_dataset_merge.MERGE_VERSION, "sources": []}).encode("utf-8"),
                )
            self.assertTrue(is_reusable_merge(bom_zip, []))

            depth_64_zip = root / "depth_64_valid.zip"
            depth_64_extra = '{"v":' * 63 + "1" + "}" * 63
            with zipfile.ZipFile(depth_64_zip, "w") as archive:
                archive.writestr(
                    "merge_manifest.json",
                    f'{{"version": {voice_dataset_merge.MERGE_VERSION}, "sources": [], "extra": {depth_64_extra}}}',
                )
            self.assertTrue(is_reusable_merge(depth_64_zip, []))

            for label, exc in (
                ("eof", EOFError("truncated")),
                ("encrypted", RuntimeError("File is encrypted")),
                ("zlib", zlib.error("bad deflate")),
                ("badzip", zipfile.BadZipFile("Bad CRC-32")),
            ):
                with self.subTest(read_error=label), \
                     patch.object(zipfile.ZipExtFile, "read", side_effect=exc):
                    self.assertFalse(is_reusable_merge(bom_zip, []))

            if os.name != "nt":
                dest_link = root / "symlink_dest.zip"
                dest_link.symlink_to(bom_zip)
                self.assertFalse(is_reusable_merge(dest_link, []))

    def test_is_reusable_merge_rejects_2mib_bomb_and_stream_overrun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, payload in (
                ("one_over", " " * (voice_dataset_merge.MAX_MERGE_MANIFEST_BYTES - 28) + '{"version": 7, "sources": []}'),
                ("double", " " * (2 * voice_dataset_merge.MAX_MERGE_MANIFEST_BYTES) + '{"version": 7, "sources": []}'),
            ):
                with self.subTest(case=label):
                    bomb = root / f"{label}.zip"
                    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr("merge_manifest.json", payload)
                    self.assertLess(bomb.stat().st_size, 64 * 1024)
                    with patch.object(zipfile.ZipFile, "open",
                                      side_effect=AssertionError("must reject oversize manifest before decompression")):
                        self.assertFalse(is_reusable_merge(bomb, []))

            # Spoofed declared file_size=1 whose decompressed stream exceeds the cap.
            valid_zip = root / "spoofed.zip"
            with zipfile.ZipFile(valid_zip, "w") as archive:
                archive.writestr("merge_manifest.json", '{"version": 7, "sources": []}')
            limit = voice_dataset_merge.MAX_MERGE_MANIFEST_BYTES
            overrun = io.BytesIO(b" " * (limit + 64))
            read_spy = Mock(wraps=overrun.read)
            overrun.read = read_spy
            real_open = zipfile.ZipFile.open
            real_getinfo = zipfile.ZipFile.getinfo

            def fake_getinfo(zf, name):
                info = real_getinfo(zf, name)
                if name == "merge_manifest.json":
                    return SimpleNamespace(filename=name, file_size=1, external_attr=0, is_dir=lambda: False)
                return info

            def fake_open(zf, member, *args, **kwargs):
                if getattr(member, "filename", member) == "merge_manifest.json":
                    return overrun
                return real_open(zf, member, *args, **kwargs)

            with patch.object(zipfile.ZipFile, "getinfo", fake_getinfo), \
                 patch.object(zipfile.ZipFile, "open", fake_open):
                self.assertFalse(is_reusable_merge(valid_zip, []))
            read_spy.assert_called_once_with(limit + 1)

    def test_merge_rejects_malformed_jsonl_ref_audio_ref_text_and_depth(self):
        deep_arr = "[" * 1500 + "0" + "]" * 1500
        deep_obj = '{"a":' * 1500 + "1" + "}" * 1500
        deep_wrapped = json.dumps({"audio_filepath": "train/a.wav", "text": "hi"})[:-1] + f', "extra": {deep_obj}}}'
        cases = [
            ("list_row", {"metadata.jsonl": "[1, 2, 3]\n", "train/a.wav": self.wav_a}),
            ("scalar_row", {"metadata.jsonl": '"hello"\n', "train/a.wav": self.wav_a}),
            ("null_row", {"metadata.jsonl": "null\n", "train/a.wav": self.wav_a}),
            ("invalid_utf8_jsonl", {"metadata.jsonl": b"\xff\xfe\n", "train/a.wav": self.wav_a}),
            ("nan_jsonl", {"metadata.jsonl": '{"audio_filepath": "train/a.wav", "text": "hi", "duration": NaN}\n', "train/a.wav": self.wav_a}),
            ("inf_jsonl", {"metadata.jsonl": '{"audio_filepath": "train/a.wav", "text": "hi", "duration": Infinity}\n', "train/a.wav": self.wav_a}),
            ("top_1e309_jsonl", {"metadata.jsonl": "1e309\n", "train/a.wav": self.wav_a}),
            ("dup_1e309_jsonl", {
                "metadata.jsonl": (
                    json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n"
                    + '{"audio_filepath": "train/b.wav", "text": "hi", "duration": 1e309}\n'
                ),
                "train/a.wav": self.wav_a,
                "train/b.wav": self.wav_a,
            }),
            ("dup_neg_1e309_jsonl", {
                "metadata.jsonl": (
                    json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n"
                    + '{"audio_filepath": "train/b.wav", "text": "hi", "duration": -1e309}\n'
                ),
                "train/a.wav": self.wav_a,
                "train/b.wav": self.wav_a,
            }),
            ("train_meta_1e309", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/metadata.jsonl": '{"audio_filepath": "train/a.wav", "text": "hi", "duration": 1e309}\n',
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
            }),
            ("train_meta_bad_audio_with_ref", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/metadata.jsonl": json.dumps({"audio_filepath": ["x"], "text": "hi"}) + "\n",
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
            }),
            ("train_meta_missing_audio_with_ref", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/metadata.jsonl": json.dumps({"text": "hi"}) + "\n",
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
            }),
            ("train_meta_traversal_audio_with_ref", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/metadata.jsonl": json.dumps({"audio": "../escape.wav", "text": "hi"}) + "\n",
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
            }),
            ("depth_65_jsonl", {"metadata.jsonl": '{"a":' * 65 + "1" + "}" * 65 + "\n", "train/a.wav": self.wav_a}),
            ("deep_arr_jsonl", {"metadata.jsonl": deep_arr + "\n", "train/a.wav": self.wav_a}),
            ("deep_obj_jsonl", {"metadata.jsonl": deep_obj + "\n", "train/a.wav": self.wav_a}),
            ("deep_wrapped_jsonl", {"metadata.jsonl": deep_wrapped + "\n", "train/a.wav": self.wav_a}),
            ("audio_filepath_int", {"metadata.jsonl": json.dumps({"audio_filepath": 123, "text": "hi"}) + "\n", "train/a.wav": self.wav_a}),
            ("audio_filepath_list", {"metadata.jsonl": json.dumps({"audio_filepath": ["x"], "text": "hi"}) + "\n", "train/a.wav": self.wav_a}),
            ("audio_filepath_blank", {"metadata.jsonl": json.dumps({"audio_filepath": "   ", "text": "hi"}) + "\n", "train/a.wav": self.wav_a}),
            ("ref_audio_list", {"metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": ["x"]}) + "\n", "train/a.wav": self.wav_a}),
            ("ref_audio_dict", {"metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": {"a": 1}}) + "\n", "train/a.wav": self.wav_a}),
            ("ref_audio_int", {"metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": 123}) + "\n", "train/a.wav": self.wav_a}),
            ("ref_audio_bool_false", {"metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": False}) + "\n", "train/a.wav": self.wav_a}),
            ("ref_audio_blank", {"metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": "   "}) + "\n", "train/a.wav": self.wav_a}),
            ("dup_clip_bad_ref_audio", {
                "metadata.jsonl": (
                    json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n"
                    + json.dumps({"audio_filepath": "train/b.wav", "text": "hi", "ref_audio": ["x"]}) + "\n"
                ),
                "train/a.wav": self.wav_a,
                "train/b.wav": self.wav_a,
            }),
            ("bad_utf8_ref_text", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
                "ref_text.txt": b"\xff\xfe\x80",
            }),
            ("train_meta_list_row", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/metadata.jsonl": "[1, 2, 3]\n",
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
            }),
            ("train_meta_bad_ref_audio", {
                "metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n",
                "train/metadata.jsonl": json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": ["x"]}) + "\n",
                "train/a.wav": self.wav_a,
                "ref.wav": self.wav_a,
            }),
            ("train_meta_row1_bad_ref_audio", {
                "metadata.jsonl": (
                    json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n"
                    + json.dumps({"audio_filepath": "train/b.wav", "text": "hi2"}) + "\n"
                ),
                "train/metadata.jsonl": (
                    json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n"
                    + json.dumps({"audio_filepath": "train/b.wav", "text": "hi2", "ref_audio": ["x"]}) + "\n"
                ),
                "train/a.wav": self.wav_a,
                "train/b.wav": self.wav_b,
                "ref.wav": self.wav_a,
            }),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, members in cases:
                with self.subTest(case=label):
                    source = root / f"{label}.zip"
                    destination = root / f"out_{label}.zip"
                    destination.write_bytes(b"prior destination")
                    with zipfile.ZipFile(source, "w") as archive:
                        for name, data in members.items():
                            archive.writestr(name, data)
                    with self.assertRaises(ValueError) as caught:
                        merge_voice_datasets([source], destination)
                    self.assertIs(type(caught.exception), ValueError)
                    if label in (
                        "nan_jsonl", "inf_jsonl", "top_1e309_jsonl",
                        "dup_1e309_jsonl", "dup_neg_1e309_jsonl", "train_meta_1e309",
                        "depth_65_jsonl", "deep_arr_jsonl", "deep_obj_jsonl", "deep_wrapped_jsonl",
                    ):
                        self.assertIn("invalid JSON", str(caught.exception))
                    if label in (
                        "nan_jsonl", "inf_jsonl", "top_1e309_jsonl",
                        "dup_1e309_jsonl", "dup_neg_1e309_jsonl", "train_meta_1e309",
                    ):
                        self.assertIn("non-finite", str(caught.exception))
                    self.assertEqual(b"prior destination", destination.read_bytes())
                    self.assertEqual([], list(root.glob("*.tmp")))
                    self.assertEqual([], list(root.glob(".*.tmp")))

            not_a_zip = root / "not_a_zip.zip"
            not_a_zip.write_bytes(b"plain bytes not a zip archive")
            dest_not_zip = root / "out_not_a_zip.zip"
            dest_not_zip.write_bytes(b"prior destination")
            with self.assertRaises(ValueError) as caught:
                merge_voice_datasets([not_a_zip], dest_not_zip)
            self.assertIs(type(caught.exception), ValueError)
            self.assertEqual(b"prior destination", dest_not_zip.read_bytes())
            self.assertEqual([], list(root.glob(".*.tmp")))

            for label, exc in (
                ("eof", EOFError("truncated")),
                ("encrypted", RuntimeError("File is encrypted")),
                ("zlib", zlib.error("bad deflate")),
                ("badzip", zipfile.BadZipFile("Bad CRC-32")),
            ):
                with self.subTest(merge_read_error=label):
                    source = self._write_valid_source(root / f"err_{label}.zip")
                    destination = root / f"out_err_{label}.zip"
                    destination.write_bytes(b"prior destination")
                    with patch.object(zipfile.ZipExtFile, "read", side_effect=exc):
                        with self.assertRaises(ValueError) as caught:
                            merge_voice_datasets([source], destination)
                    self.assertIs(type(caught.exception), ValueError)
                    self.assertEqual(b"prior destination", destination.read_bytes())
                    self.assertEqual([], list(root.glob(".*.tmp")))

            with patch.object(voice_dataset_merge, "_get_reference_pair", side_effect=EOFError("ref truncated")):
                destination = root / "out_ref_eof.zip"
                destination.write_bytes(b"prior destination")
                with self.assertRaisesRegex(ValueError, "source archive changed"):
                    merge_voice_datasets([self._write_valid_source(root / "ref_eof.zip")], destination)
                self.assertEqual(b"prior destination", destination.read_bytes())
                self.assertEqual([], list(root.glob(".*.tmp")))

            # Defense-in-depth: allow_nan=False rejects non-finite floats even if injected past _load_metadata.
            nan_source = self._write_valid_source(root / "nan_inject.zip")
            with patch.object(
                voice_dataset_merge, "_load_metadata",
                return_value=[{"audio_filepath": "train/a.wav", "text": "hi", "duration": float("nan")}],
            ):
                with self.assertRaises(ValueError):
                    merge_voice_datasets([nan_source], root / "out_nan_inject.zip")
            self.assertEqual([], list(root.glob(".*.tmp")))

            legacy_audio_source = root / "legacy_audio.zip"
            with zipfile.ZipFile(legacy_audio_source, "w") as archive:
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("ref.wav", self.wav_a)
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                archive.writestr("train/metadata.jsonl", json.dumps({"audio": "train/a.wav", "text": "hi"}) + "\n")
            self.assertEqual("merged", merge_voice_datasets([legacy_audio_source], root / "legacy_audio_out.zip")["status"])

    def test_a_merge_of_a_whole_narrator_is_reused(self):
        """The reader's limit must hold what the merge itself writes (one manifest row per clip)."""
        def small_wav(number):
            output = io.BytesIO()
            sf.write(output, np.array([number, 7] * 8, dtype=np.int16), 24000, format="WAV", subtype="PCM_16")
            return output.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "narrator_voice_datasets"
            root.mkdir()
            sources = []
            for volume in range(3):
                sources.append(root / f"synthetic_narrator_volume_{volume:02d}.zip")
                names = [f"train/sample_{index:05d}.wav" for index in range(2000)]
                with zipfile.ZipFile(sources[-1], "w") as archive:
                    for index, name in enumerate(names):
                        archive.writestr(name, small_wav(volume * 2000 + index))
                    archive.writestr("metadata.jsonl", "".join(
                        json.dumps({"audio_filepath": name, "text": f"Line {volume} {name}."}) + "\n" for name in names))
            destination = root / "merged.zip"
            self.assertEqual("merged", merge_voice_datasets(sources, destination)["status"])
            with zipfile.ZipFile(destination) as archive:
                self.assertGreater(archive.getinfo("merge_manifest.json").file_size, 1024 * 1024)
                self.assertGreater(archive.getinfo("metadata.jsonl").file_size, 256 * 1024)
            published = destination.read_bytes()
            self.assertEqual("reused", merge_voice_datasets(sources, destination)["status"])
            self.assertEqual(published, destination.read_bytes())

    def test_realistic_audio_clip_merges_within_audio_cap(self):
        """A realistic >1.5 MiB voice training clip merges and reuses without hitting the audio cap."""
        buf = io.BytesIO()
        samples = np.full(400_000, 0.05, dtype=np.float32)
        sf.write(buf, samples, 24000, format="WAV", subtype="FLOAT")
        large_wav = buf.getvalue()
        self.assertGreater(len(large_wav), 1500 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / "large_clip.zip", root / "merged.zip"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("train/long_clip.wav", large_wav)
                archive.writestr(
                    "metadata.jsonl",
                    json.dumps({"audio_filepath": "train/long_clip.wav", "text": "Long realistic clip."}) + "\n",
                )
            self.assertEqual("merged", merge_voice_datasets([source], destination)["status"])
            self.assertEqual("reused", merge_voice_datasets([source], destination)["status"])

    def test_an_empty_ref_audio_means_no_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "empty_ref_audio.zip"
            destination = root / "out.zip"
            row = json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": ""}) + "\n"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("metadata.jsonl", row)
                archive.writestr("train/metadata.jsonl", row)
            self.assertEqual("merged", merge_voice_datasets([source], destination)["status"])
            self.assertEqual("reused", merge_voice_datasets([source], destination)["status"])

    def test_damaged_members_of_every_compression_are_refused_cleanly(self):
        methods = [zipfile.ZIP_DEFLATED, zipfile.ZIP_LZMA]
        if getattr(zipfile, "zstd", None):
            methods.append(zipfile.ZIP_ZSTANDARD)
        row = json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "pad": [n * 0.37 for n in range(400)]})
        with tempfile.TemporaryDirectory() as tmp:
            for method in methods:
                for name in ("merge_manifest.json", "metadata.jsonl"):
                    with self.subTest(method=method, name=name):
                        path = Path(tmp) / f"{method}_{name}.zip"
                        with zipfile.ZipFile(path, "w", method) as archive:
                            archive.writestr(name, row)
                        damaged = bytearray(path.read_bytes())
                        start = damaged.find(name.encode()) + len(name)
                        damaged[start + 20:start + 60] = b"\xff" * 40
                        path.write_bytes(damaged)
                        if name == "merge_manifest.json":
                            self.assertFalse(is_reusable_merge(path, []))
                        else:
                            with self.assertRaises(ValueError):
                                merge_voice_datasets([path], Path(tmp) / "out.zip")

    def test_merge_accepts_utf8_bom_metadata_and_ref_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "bom.zip"
            destination = root / "merged.zip"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr(
                    "metadata.jsonl",
                    b"\xef\xbb\xbf" + (json.dumps({"audio_filepath": "train/a.wav", "text": "Entry line."}) + "\n").encode("utf-8"),
                )
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("ref.wav", self.wav_a)
                archive.writestr("ref_text.txt", b"\xef\xbb\xbfReference line.")
            result = merge_voice_datasets([source], destination)
            self.assertEqual("merged", result["status"])
            with zipfile.ZipFile(destination) as archive:
                self.assertEqual("Reference line.", archive.read("ref_text.txt").decode("utf-8"))

            bom_only_source = root / "bom_only.zip"
            bom_only_dest = root / "bom_only_merged.zip"
            with zipfile.ZipFile(bom_only_source, "w") as archive:
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "Fallback line."}) + "\n")
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("ref.wav", self.wav_a)
                archive.writestr("ref_text.txt", b"\xef\xbb\xbf")
            self.assertEqual("merged", merge_voice_datasets([bom_only_source], bom_only_dest)["status"])
            with zipfile.ZipFile(bom_only_dest) as archive:
                self.assertEqual("Fallback line.", archive.read("ref_text.txt").decode("utf-8"))

    def test_merge_rejects_path_traversal_and_zip_symlinks(self):
        traversal_paths = [
            "../escape.wav",
            "train/../escape.wav",
            "./train/a.wav",
            "/etc/passwd",
            "C:/escape.wav",
            "train\\a.wav",
            "train/a.wav\x00.txt",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, bad_path in enumerate(traversal_paths):
                for field in ("audio_filepath", "ref_audio"):
                    with self.subTest(field=field, bad_path=bad_path):
                        source = root / f"trav_{field}_{idx}.zip"
                        dest = root / f"dest_trav_{field}_{idx}.zip"
                        row = {"audio_filepath": "train/a.wav", "text": "hi"}
                        row[field] = bad_path
                        with zipfile.ZipFile(source, "w") as archive:
                            archive.writestr("metadata.jsonl", json.dumps(row) + "\n")
                            archive.writestr("train/a.wav", self.wav_a)
                            if "\x00" not in bad_path:
                                archive.writestr(bad_path, self.wav_a)
                        with self.assertRaises(ValueError) as caught:
                            merge_voice_datasets([source], dest)
                        message = str(caught.exception)
                        self.assertTrue(
                            "safe relative" in message or "escape" in message,
                            message,
                        )
                        self.assertFalse(dest.exists())

            for kind in ("metadata", "audio", "ref_wav", "ref_text"):
                with self.subTest(symlink_kind=kind):
                    source = root / f"symlink_{kind}.zip"
                    dest = root / f"dest_symlink_{kind}.zip"
                    with zipfile.ZipFile(source, "w") as archive:
                        if kind == "metadata":
                            _write_symlink_zip_member(archive, "metadata.jsonl", "other.jsonl")
                        else:
                            archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                        if kind == "audio":
                            _write_symlink_zip_member(archive, "train/a.wav", "other.wav")
                        else:
                            archive.writestr("train/a.wav", self.wav_a)
                        if kind == "ref_wav":
                            _write_symlink_zip_member(archive, "ref.wav", "other.wav")
                        else:
                            archive.writestr("ref.wav", self.wav_a)
                        if kind == "ref_text":
                            _write_symlink_zip_member(archive, "ref_text.txt", "other.txt")
                    with self.assertRaises(ValueError):
                        merge_voice_datasets([source], dest)
                    self.assertFalse(dest.exists())

            for mode_label, mode_bits in (("fifo", stat.S_IFIFO | 0o644), ("dir_mode", stat.S_IFDIR | 0o755)):
                with self.subTest(special_mode=mode_label):
                    special_source = root / f"{mode_label}_member.zip"
                    with zipfile.ZipFile(special_source, "w") as archive:
                        archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                        info = zipfile.ZipInfo("train/a.wav")
                        info.external_attr = mode_bits << 16
                        archive.writestr(info, self.wav_a)
                    with self.assertRaisesRegex(ValueError, "not a regular file"):
                        merge_voice_datasets([special_source], root / f"dest_{mode_label}.zip")

            if os.name != "nt":
                dest_link = root / "direct_symlink_dest.zip"
                dest_link.symlink_to(root / "fifo_member.zip")
                with self.assertRaisesRegex(ValueError, "symlink"):
                    voice_dataset_merge._merge_voice_datasets_locked([root / "fifo_member.zip"], dest_link)
                with self.assertRaises(OSError):
                    voice_dataset_merge._fsync_file(dest_link)

    def test_merge_bounds_metadata_ref_text_and_audio_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Declared oversize metadata.jsonl rejected before decompression.
            meta_bomb = root / "meta_bomb.zip"
            with zipfile.ZipFile(meta_bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("metadata.jsonl", " " * (256 + 1))
                archive.writestr("train/a.wav", self.wav_a)
            with patch.object(voice_dataset_merge, "MAX_METADATA_BYTES", 256), \
                 patch.object(zipfile.ZipFile, "open", side_effect=AssertionError("must not open oversize metadata")):
                with self.assertRaisesRegex(ValueError, "256-byte limit"):
                    merge_voice_datasets([meta_bomb], root / "out_meta_bomb.zip")

            # Declared oversize ref_text.txt rejected before decompression.
            ref_text_bomb = root / "ref_text_bomb.zip"
            with zipfile.ZipFile(ref_text_bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("ref.wav", self.wav_a)
                archive.writestr("ref_text.txt", "x" * 129)
            with patch.object(voice_dataset_merge, "MAX_REF_TEXT_BYTES", 128):
                with self.assertRaisesRegex(ValueError, "128-byte limit"):
                    merge_voice_datasets([ref_text_bomb], root / "out_ref_text_bomb.zip")

            # Declared oversize audio clip rejected before decompression.
            audio_bomb = root / "audio_bomb.zip"
            with zipfile.ZipFile(audio_bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                archive.writestr("train/a.wav", self.wav_a)
            with patch.object(voice_dataset_merge, "MAX_AUDIO_MEMBER_BYTES", 64):
                with self.assertRaisesRegex(ValueError, "64-byte limit"):
                    merge_voice_datasets([audio_bomb], root / "out_audio_bomb.zip")

            # Declared oversize separate ref_audio on a non-selected clip rejected while clips and ref.wav fit.
            clip_limit = max(len(self.wav_a), len(self.wav_b))
            ref_audio_bomb = root / "ref_audio_bomb.zip"
            with zipfile.ZipFile(ref_audio_bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(
                    "metadata.jsonl",
                    json.dumps({"audio_filepath": "train/a.wav", "text": "first"}) + "\n"
                    + json.dumps({"audio_filepath": "train/b.wav", "text": "second", "ref_audio": "reference.wav"}) + "\n",
                )
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("train/b.wav", self.wav_b)
                archive.writestr("ref.wav", self.wav_a)
                archive.writestr("reference.wav", self.wav_a + b"\x00" * 64)
            with patch.object(voice_dataset_merge, "MAX_AUDIO_MEMBER_BYTES", clip_limit):
                with self.assertRaisesRegex(ValueError, f"{clip_limit}-byte limit"):
                    merge_voice_datasets([ref_audio_bomb], root / "out_ref_audio_bomb.zip")

            # Declared oversize ref.wav rejected in _get_reference_pair while primary clip fits.
            ref_wav_bomb = root / "ref_wav_bomb.zip"
            with zipfile.ZipFile(ref_wav_bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("ref.wav", self.wav_a + b"\x00" * 64)
            with patch.object(voice_dataset_merge, "MAX_AUDIO_MEMBER_BYTES", clip_limit):
                with self.assertRaisesRegex(ValueError, f"{clip_limit}-byte limit"):
                    merge_voice_datasets([ref_wav_bomb], root / "out_ref_wav_bomb.zip")

            # Declared oversize effective reference in train/metadata.jsonl rejected while clip and ref.wav fit.
            effective_bomb = root / "effective_bomb.zip"
            with zipfile.ZipFile(effective_bomb, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "hi"}) + "\n")
                archive.writestr(
                    "train/metadata.jsonl",
                    json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": "big_eff.wav"}) + "\n",
                )
                archive.writestr("train/a.wav", self.wav_a)
                archive.writestr("ref.wav", self.wav_a)
                archive.writestr("big_eff.wav", self.wav_a + b"\x00" * 64)
            with patch.object(voice_dataset_merge, "MAX_AUDIO_MEMBER_BYTES", clip_limit):
                with self.assertRaisesRegex(ValueError, f"{clip_limit}-byte limit"):
                    merge_voice_datasets([effective_bomb], root / "out_effective_bomb.zip")

            self.assertEqual([], list(root.glob(".*.tmp")))

    def test_merge_supports_long_destination_names_and_uses_short_temp_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._write_valid_source(root / "source.zip")
            max_bytes = _max_safe_filename_bytes(root)
            candidates = (
                ["a" * 245 + ".zip", "b" * 251 + ".zip"]
                if os.name != "nt"
                else ["a" * (max_bytes - 4) + ".zip"]
            )
            created_temps = []
            real_ntf = tempfile.NamedTemporaryFile

            def track_ntf(*args, **kwargs):
                handle = real_ntf(*args, **kwargs)
                created_temps.append(Path(handle.name).name)
                return handle

            with patch.object(tempfile, "NamedTemporaryFile", side_effect=track_ntf):
                for name in candidates:
                    with self.subTest(name_bytes=len(name.encode("utf-8"))):
                        destination = root / name
                        result = merge_voice_datasets([source], destination)
                        self.assertEqual("merged", result["status"])
                        self.assertTrue(destination.is_file())
                        self.assertEqual("reused", merge_voice_datasets([source], destination)["status"])
            self.assertEqual(len(candidates), len(created_temps))
            for temp_name in created_temps:
                self.assertTrue(temp_name.startswith(".merge-"), temp_name)
                self.assertTrue(temp_name.endswith(".tmp"), temp_name)
                self.assertLessEqual(len(temp_name.encode("utf-8")), 32)
            self.assertEqual([], list(root.glob(".*.tmp")))

    def test_merge_fsyncs_temp_archive_and_parent_dir_and_cleans_up_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._write_valid_source(root / "source.zip")
            destination = root / "merged.zip"

            events = []
            real_fsync = os.fsync
            real_replace = os.replace

            def spy_fsync(fd):
                mode = os.fstat(fd).st_mode
                events.append(("fsync_dir" if stat.S_ISDIR(mode) else "fsync_file"))
                return real_fsync(fd)

            def spy_replace(src, dst):
                events.append("replace")
                return real_replace(src, dst)

            with patch.object(os, "fsync", side_effect=spy_fsync), \
                 patch.object(os, "replace", side_effect=spy_replace):
                result = merge_voice_datasets([source], destination)
            self.assertEqual("merged", result["status"])
            self.assertIn("fsync_file", events)
            self.assertIn("replace", events)
            self.assertLess(events.index("fsync_file"), events.index("replace"))
            if os.name != "nt":
                self.assertIn("fsync_dir", events)
                self.assertGreater(events.index("fsync_dir"), events.index("replace"))
            self.assertEqual([], list(root.glob(".*.tmp")))

            # Failure during file fsync must propagate, keep prior destination, and remove temp file.
            dest_fail_file = root / "fail_file_fsync.zip"
            dest_fail_file.write_bytes(b"prior bytes")
            replace_mock = Mock(side_effect=AssertionError("os.replace must not run when file fsync fails"))

            def fail_file_fsync(fd):
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EIO, "simulated disk flush error")
                return real_fsync(fd)

            with patch.object(os, "fsync", side_effect=fail_file_fsync), \
                 patch.object(os, "replace", replace_mock):
                with self.assertRaises(OSError):
                    merge_voice_datasets([source], dest_fail_file)
            self.assertEqual(b"prior bytes", dest_fail_file.read_bytes())
            replace_mock.assert_not_called()
            self.assertEqual([], list(root.glob(".*.tmp")))

            # Failure during best-effort parent directory fsync after os.replace must not fail the merge.
            dest_dir_fsync = root / "dir_fsync_unsupported.zip"

            def fail_dir_fsync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EINVAL, "directory fsync unsupported")
                return real_fsync(fd)

            with patch.object(os, "fsync", side_effect=fail_dir_fsync):
                result = merge_voice_datasets([source], dest_dir_fsync)
            self.assertEqual("merged", result["status"])
            self.assertTrue(is_reusable_merge(dest_dir_fsync, get_source_records([source])))
            self.assertEqual([], list(root.glob(".*.tmp")))

            # Failure during os.replace must clean up temp file and preserve destination.
            dest_replace_fail = root / "replace_fail.zip"
            dest_replace_fail.write_bytes(b"keep me")
            with patch.object(os, "replace", side_effect=OSError(errno.EACCES, "denied")):
                with self.assertRaises(OSError):
                    merge_voice_datasets([source], dest_replace_fail)
            self.assertEqual(b"keep me", dest_replace_fail.read_bytes())
            self.assertEqual([], list(root.glob(".*.tmp")))

            # _fsync_file must reject non-regular fstat modes without calling fsync and close its fd.
            regular_probe = root / "fsync_probe.bin"
            regular_probe.write_bytes(b"probe")
            real_open = os.open
            real_close = os.close
            opened_fds = []
            closed_fds = []

            def track_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                opened_fds.append((fd, flags))
                return fd

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            fsync_guard = Mock(side_effect=AssertionError("fsync must not run for non-regular fd"))
            with patch.object(os, "open", side_effect=track_open), \
                 patch.object(os, "close", side_effect=track_close), \
                 patch.object(os, "fstat", return_value=SimpleNamespace(st_mode=stat.S_IFIFO | 0o600)), \
                 patch.object(os, "fsync", fsync_guard):
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    voice_dataset_merge._fsync_file(regular_probe)
            fsync_guard.assert_not_called()
            self.assertEqual([fd for fd, _ in opened_fds], closed_fds)

            # _fsync_file and _sync_directory_best_effort must close descriptors and pass O_DIRECTORY.
            opened_fds.clear()
            closed_fds.clear()
            with patch.object(os, "open", side_effect=track_open), \
                 patch.object(os, "close", side_effect=track_close):
                voice_dataset_merge._fsync_file(regular_probe)
            self.assertEqual(1, len(opened_fds))
            self.assertEqual([fd for fd, _ in opened_fds], closed_fds)

            if os.name != "nt":
                opened_fds.clear()
                closed_fds.clear()
                with patch.object(os, "open", side_effect=track_open), \
                     patch.object(os, "close", side_effect=track_close):
                    voice_dataset_merge._sync_directory_best_effort(root)
                self.assertEqual(1, len(opened_fds))
                if hasattr(os, "O_DIRECTORY"):
                    self.assertTrue(opened_fds[0][1] & os.O_DIRECTORY)
                self.assertEqual([fd for fd, _ in opened_fds], closed_fds)

            # Failure inside ExitStack.close() must still remove the staged temp file.
            orig_exit_stack = voice_dataset_merge.contextlib.ExitStack

            class FailingExitStack(orig_exit_stack):
                def close(self):
                    super().close()
                    raise RuntimeError("simulated close failure")

            with patch.object(voice_dataset_merge.contextlib, "ExitStack", FailingExitStack):
                with self.assertRaises(RuntimeError):
                    merge_voice_datasets([source], root / "close_fail.zip")
            self.assertEqual([], list(root.glob(".*.tmp")))

            # KeyboardInterrupt while closing NamedTemporaryFile must still remove the temp file.
            real_ntf = tempfile.NamedTemporaryFile

            class InterruptingTempWrapper:
                def __init__(self, inner):
                    self._inner = inner
                    self.name = inner.name

                def __enter__(self):
                    return self

                def __exit__(self, *exc_info):
                    self._inner.__exit__(*exc_info)
                    raise KeyboardInterrupt("simulated interrupt")

            def interrupt_on_close(*args, **kwargs):
                return InterruptingTempWrapper(real_ntf(*args, **kwargs))

            with patch.object(tempfile, "NamedTemporaryFile", side_effect=interrupt_on_close):
                with self.assertRaises(KeyboardInterrupt):
                    merge_voice_datasets([source], root / "ki_close_fail.zip")
            self.assertEqual([], list(root.glob(".*.tmp")))


class VoiceDatasetMergePropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wav = _make_sample_wav(200.0)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.shared_root = Path(cls._tmp.name)
        cls.source = cls.shared_root / "prop_source.zip"
        with zipfile.ZipFile(cls.source, "w") as archive:
            archive.writestr("train/a.wav", cls.wav)
            archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "Property line."}) + "\n")
            archive.writestr("ref.wav", cls.wav)
        cls.sources = get_source_records([cls.source])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_property_tests_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(
            __import__(__name__, fromlist=["VoiceDatasetMergePropertyTests"])
        )
        self.assertTrue(configured)
        for name, item_settings in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, item_settings, name)

    @given(st.text(alphabet=_SAFE_NAME_CHARS, min_size=1, max_size=260))
    @example("a" * 245)
    @example("b" * 251)
    def test_property_valid_destination_names_up_to_os_limit_merge_and_reuse(self, raw_stem):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = _fit_utf8_zip_name(raw_stem, _max_safe_filename_bytes(root))
            destination = root / name
            result = merge_voice_datasets([self.source], destination)
            self.assertEqual("merged", result["status"])
            self.assertEqual([], list(root.glob(".*.tmp")))
            self.assertEqual("reused", merge_voice_datasets([self.source], destination)["status"])

    @given(st.one_of(
        _NON_DICT_JSON.map(json.dumps),
        _BAD_PATH_VALUES.map(lambda v: json.dumps({"audio_filepath": v, "text": "hi"})),
        _BAD_PATH_VALUES.filter(lambda v: v != "").map(
            lambda v: json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": v})),
    ))
    @example("[1, 2, 3]")
    @example(json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": ["x"]}))
    def test_property_malformed_jsonl_rows_always_raise_value_error(self, row_line):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_source = root / "bad.zip"
            destination = root / "merged.zip"
            destination.write_bytes(b"prior")
            with zipfile.ZipFile(bad_source, "w") as archive:
                archive.writestr("metadata.jsonl", row_line + "\n")
                archive.writestr("train/a.wav", self.wav)
            with self.assertRaises(ValueError) as caught:
                merge_voice_datasets([bad_source], destination)
            self.assertIs(type(caught.exception), ValueError)
            self.assertEqual(b"prior", destination.read_bytes())
            self.assertEqual([], list(root.glob(".*.tmp")))

    @given(st.one_of(
        _NON_DICT_JSON.map(lambda v: json.dumps(v).encode("utf-8")),
        st.binary(max_size=64),
        st.dictionaries(st.text(max_size=10), _NON_DICT_JSON, max_size=5).map(lambda d: json.dumps(d).encode("utf-8")),
    ))
    @example(b"[]")
    @example(b'{"broken": "\xff"}')
    def test_property_malformed_manifests_never_crash_is_reusable_merge(self, manifest_bytes):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "manifest.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("merge_manifest.json", manifest_bytes)
            self.assertFalse(is_reusable_merge(archive_path, self.sources))


if __name__ == "__main__":
    unittest.main()
