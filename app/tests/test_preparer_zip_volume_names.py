"""Bounded UTF-8 ZIP volume and sidecar filename contracts (#4045)."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import wave
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_batch_processor as batch
import alexandria_zip_publication as publication
from tests import hypothesis_profile
from tests.test_preparer_run_state import preparer

_UTF8_TOKEN_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- "
    "éèêëñüöäß"
    "語話役調本李王物語声"
    "🎭🎧📖✨"
)
_OUTPUT_STEM_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
    "éñü"
    "語本声"
    "🎭📖"
)
_TOKEN_STRATEGY = st.text(alphabet=_UTF8_TOKEN_CHARS, min_size=0, max_size=120)
_STEM_STRATEGY = st.text(alphabet=_OUTPUT_STEM_CHARS, min_size=1, max_size=140).filter(
    lambda s: s not in (".", "..") and not s.endswith(".")
)


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(24000)
        stream.writeframes(b"\x00\x00" * 16)


def _utf8_len(name: str) -> int:
    return len(name.encode("utf-8"))


def _legacy_volume_basename(
    output_basename: str,
    meta_parts: list[str],
    vol_tag: str = "",
) -> str:
    ref = Path(output_basename)
    parts = [ref.stem, *meta_parts]
    if vol_tag:
        parts.append(vol_tag)
    return "_".join(parts) + ref.suffix if len(parts) > 1 else output_basename


class ZipVolumeNameLimitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.work = self.root / "dataset_temp"
        self.work.mkdir()
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)

    def _make_rows(self, specs):
        rows = []
        for idx, (speaker, character, style) in enumerate(specs):
            wav_name = f"sample_{idx:04d}.wav"
            _write_wav(self.work / wav_name)
            rows.append({
                "audio_filepath": wav_name,
                "duration": 1.0,
                "speaker": speaker,
                "speaker_labels": [speaker],
                "character": character,
                "narrator_style": style,
                "text": f"Synthetic line {idx}",
            })
        return rows

    def _assert_all_siblings_within_255(self, output_basename: str, volume_basenames: list[str]) -> None:
        # Output-level publication sidecars from alexandria_zip_publication.py and write_json_atomic().
        output_siblings = [
            output_basename,
            f"{output_basename}.volumes.json",
            f".{output_basename}.volumes.lock",
            f"{output_basename}.volumes.pending.json",
            f".{output_basename}.volumes-stage-12345678",
            f".{output_basename}.volumes.pending.json.12345678.tmp",
        ]
        for sibling in output_siblings:
            self.assertLessEqual(_utf8_len(sibling), 255, sibling)
        for vol in volume_basenames:
            self.assertEqual(vol, vol.encode("utf-8").decode("utf-8"))
            for sibling in (vol, f".{vol}.volumes.lock", f".{vol}.tmp"):
                self.assertLessEqual(_utf8_len(sibling), 255, sibling)
        publication._get_names(Path(output_basename), volume_basenames)

    def test_short_ascii_and_unicode_names_remain_byte_for_byte_identical(self):
        cases = [
            ("dataset.zip", [], "", "dataset.zip"),
            ("dataset.zip", [], "vol01", "dataset_vol01.zip"),
            ("dataset.zip", ["SPEAKER_00", "Alice", "calm"], "vol02",
             "dataset_SPEAKER_00_Alice_calm_vol02.zip"),
            ("語" * 20 + ".zip", ["Alice"], "vol01", "語" * 20 + "_Alice_vol01.zip"),
            ("café_story.zip", ["SPEAKER_01", "Bob"], "", "café_story_SPEAKER_01_Bob.zip"),
            ("dataset.zip", [""], "", "dataset_.zip"),
        ]
        for output_basename, meta_parts, vol_tag, expected in cases:
            with self.subTest(output=output_basename, meta=meta_parts, vol=vol_tag):
                self.assertEqual(output_basename, preparer._bound_zip_output_path(output_basename))
                actual = preparer._build_zip_volume_basename(output_basename, meta_parts, vol_tag)
                self.assertEqual(expected, actual)

        # Short sanitized collision matches the exact legacy SHA-256[:10] format.
        disambig = repr(("UNKNOWN", "王", "default"))
        expected_suffix = hashlib.sha256(disambig.encode("utf-8")).hexdigest()[:10]
        self.assertEqual(
            f"dataset__{expected_suffix}.zip",
            preparer._build_zip_volume_basename("dataset.zip", [""], "", disambiguator=disambig),
        )

    def test_truncate_utf8_bytes_preserves_multibyte_codepoint_boundaries(self):
        self.assertEqual("", preparer._truncate_utf8_bytes("abc", 0))
        self.assertEqual("", preparer._truncate_utf8_bytes("abcdef", -1))
        self.assertEqual("", preparer._truncate_utf8_bytes("abcdef", -2))
        self.assertEqual("", preparer._truncate_utf8_bytes("abc", -5))
        self.assertEqual("abc", preparer._truncate_utf8_bytes("abc", 3))
        # 3-byte CJK: 7 bytes fits 2 chars (6 bytes), never splits the 3rd.
        self.assertEqual("語語", preparer._truncate_utf8_bytes("語語語", 7))
        self.assertEqual("", preparer._truncate_utf8_bytes("語語語", 2))
        # 4-byte emoji: 5 bytes fits "a🎭" (5 bytes), 4 bytes drops the emoji cleanly.
        self.assertEqual("a", preparer._truncate_utf8_bytes("a🎭b", 4))
        self.assertEqual("a🎭", preparer._truncate_utf8_bytes("a🎭b", 5))
        # 2-byte accented Latin: 3 bytes fits 1 char (2 bytes).
        self.assertEqual("é", preparer._truncate_utf8_bytes("ééé", 3))
        # Exact bare_len == 220 boundary (meta_budget == -1) must drop metadata cleanly, not slice backwards.
        exact_209_out = "a" * 205 + ".zip"
        bounded_vol = preparer._build_zip_volume_basename(exact_209_out, ["METADATA_TOKEN"], "")
        self.assertEqual(220, _utf8_len(bounded_vol))
        self.assertTrue(bounded_vol.startswith("a" * 205 + "_"))
        self.assertNotIn("METADATA", bounded_vol)

    def test_distinct_long_names_with_shared_prefix_produce_distinct_names(self):
        # Distinct long metadata tokens sharing the first 258 bytes.
        name_a = preparer._build_zip_volume_basename(
            "alexandria_dataset.zip", ["S" * 80, "C" * 80, "T" * 79 + "A"], "vol01"
        )
        name_b = preparer._build_zip_volume_basename(
            "alexandria_dataset.zip", ["S" * 80, "C" * 80, "T" * 79 + "B"], "vol01"
        )
        self.assertNotEqual(name_a, name_b)
        self.assertTrue(name_a.endswith("_vol01.zip"))
        self.assertTrue(name_b.endswith("_vol01.zip"))
        self._assert_all_siblings_within_255("alexandria_dataset.zip", [name_a, name_b])
        # Deterministic across repeated calls.
        self.assertEqual(
            name_a,
            preparer._build_zip_volume_basename(
                "alexandria_dataset.zip", ["S" * 80, "C" * 80, "T" * 79 + "A"], "vol01"
            ),
        )

        # Distinct overlong multi-byte output paths sharing a 240-byte CJK prefix.
        out_a = preparer._bound_zip_output_path(str(self.root / ("語" * 80 + "A.zip")))
        out_b = preparer._bound_zip_output_path(str(self.root / ("語" * 80 + "B.zip")))
        self.assertNotEqual(out_a, out_b)
        self.assertEqual(out_a, preparer._bound_zip_output_path(out_a))  # idempotent
        self._assert_all_siblings_within_255(os.path.basename(out_a), [os.path.basename(out_a)])
        self._assert_all_siblings_within_255(os.path.basename(out_b), [os.path.basename(out_b)])

    def test_overlong_extension_raises_run_state_error(self):
        # 227-byte name whose 226-byte extension leaves no room for the 10-char hash.
        with self.assertRaises(preparer.RunStateError):
            preparer._bound_zip_output_path("a." + "z" * 225)
        # 232-byte name whose 212-byte extension leaves < 10 bytes inside 220.
        with self.assertRaises(preparer.RunStateError):
            preparer._bound_zip_output_path("x" * 20 + "." + "z" * 211)
        # Calling _build_zip_volume_basename directly on an unbounded 240-byte output raises cleanly.
        with self.assertRaises(preparer.RunStateError):
            preparer._build_zip_volume_basename("x" * 236 + ".zip", ["C" * 80], "vol01")

    def test_create_zip_dataset_end_to_end_on_disk_for_80_char_ascii_tokens(self):
        speaker = "S" * 80
        other = "OtherSpeaker"
        character = "C" * 80
        style = "T" * 80
        rows = self._make_rows([
            (speaker, character, style),
            (speaker, character, style),
            (other, "narrator", "default"),
        ])
        output = self.root / "alexandria_dataset.zip"
        preparer._create_zip_dataset(
            rows,
            str(output),
            zip_max_files=1,
            unique_speakers={speaker, other},
        )
        manifest = Path(str(output) + ".volumes.json")
        self.assertTrue(manifest.is_file())
        volumes = json.loads(manifest.read_text(encoding="utf-8"))["volumes"]
        self.assertEqual(3, len(volumes))
        self.assertEqual(3, len(set(volumes)))
        self._assert_all_siblings_within_255(output.name, volumes)
        self.assertEqual(sorted(str(self.root / name) for name in volumes),
                         batch.get_output_volumes(str(output)))
        # Multi-volume group keeps _vol01/_vol02 at the end and shares the group hash.
        long_vols = sorted(name for name in volumes if "_vol" in name)
        self.assertEqual(2, len(long_vols))
        self.assertTrue(long_vols[0].endswith("_vol01.zip"))
        self.assertTrue(long_vols[1].endswith("_vol02.zip"))
        self.assertEqual(long_vols[0][:-len("_vol01.zip")], long_vols[1][:-len("_vol02.zip")])
        for name in volumes:
            with zipfile.ZipFile(self.root / name) as archive:
                self.assertIn("metadata.jsonl", archive.namelist())
        for entry in self.root.iterdir():
            self.assertLessEqual(_utf8_len(entry.name), 255, entry.name)

    def test_create_zip_dataset_end_to_end_on_disk_for_80_char_cjk_and_multibyte_tokens(self):
        # 1) 80-char CJK output stem (244 UTF-8 bytes) + 80-char CJK tokens (two colliding groups).
        rows = self._make_rows([
            ("話" * 80, "役" * 80, "調" * 80),
            ("別" * 80, "役" * 80, "調" * 80),
        ])
        cjk_output = self.root / ("語" * 80 + ".zip")
        preparer._create_zip_dataset(
            rows,
            str(cjk_output),
            zip_max_files=10,
            unique_speakers={"話" * 80, "別" * 80},
        )
        manifests = list(self.root.glob("*.volumes.json"))
        self.assertEqual(1, len(manifests))
        eff_output_name = manifests[0].name[:-len(".volumes.json")]
        volumes = json.loads(manifests[0].read_text(encoding="utf-8"))["volumes"]
        self.assertEqual(2, len(set(volumes)))
        self._assert_all_siblings_within_255(eff_output_name, volumes)
        for name in volumes:
            self.assertTrue((self.root / name).is_file())
        for entry in self.root.iterdir():
            self.assertLessEqual(_utf8_len(entry.name), 255, entry.name)

    def test_create_zip_dataset_end_to_end_for_cjk_base_emoji_accented_and_boundary_lengths(self):
        scenarios = [
            # 60-char CJK output (184 bytes, kept intact) + 80-char ASCII character + 2 vols.
            ("語" * 60 + ".zip", [("S" * 80, "C" * 80, "default"), ("S" * 80, "C" * 80, "default")], {"S" * 80}, True),
            # 60-char 4-byte emoji output (244 UTF-8 bytes).
            ("🎭" * 60 + ".zip", [("UNKNOWN", "narrator", "default")], {"UNKNOWN"}, False),
            # 120-char 2-byte accented Latin output (244 UTF-8 bytes).
            ("é" * 120 + ".zip", [("UNKNOWN", "narrator", "default")], {"UNKNOWN"}, False),
            # 230-byte ASCII output (exceeds journal temp overhead 255 - 35 = 220).
            ("X" * 226 + ".zip", [("UNKNOWN", "narrator", "default")], {"UNKNOWN"}, False),
            # Exact 220-byte ASCII output boundary (kept intact, journal temp = 255 bytes).
            ("B" * 216 + ".zip", [("UNKNOWN", "narrator", "default")], {"UNKNOWN"}, True),
            # 215-byte output (kept intact) + 80-char tokens + multi-volume (.volumes.lock <= 255).
            ("P" * 211 + ".zip", [("S" * 80, "C" * 80, "T" * 80), ("S" * 80, "C" * 80, "T" * 80)], {"S" * 80, "O"}, True),
            # Autonamed 165-byte output + 80-char character + colliding long UTF-8 suffixes.
            (
                preparer.generate_zip_filename(None, "A" * 80, "B" * 80),
                [("S1", "C" * 80 + "李", "T" * 80), ("S1", "C" * 80 + "王", "T" * 80)],
                {"S1"},
                True,
            ),
        ]
        for idx, (out_name, specs, speakers, expect_output_unchanged) in enumerate(scenarios):
            with self.subTest(case=idx, out_bytes=_utf8_len(out_name)):
                subdir = self.root / f"case_{idx}"
                subdir.mkdir()
                work = subdir / "dataset_temp"
                work.mkdir()
                rows = []
                for row_idx, (sp, ch, st_name) in enumerate(specs):
                    wav_name = f"sample_{row_idx:04d}.wav"
                    _write_wav(work / wav_name)
                    rows.append({
                        "audio_filepath": wav_name,
                        "duration": 1.0,
                        "speaker": sp,
                        "speaker_labels": [sp],
                        "character": ch,
                        "narrator_style": st_name,
                        "text": f"Line {row_idx}",
                    })
                prev = Path.cwd()
                os.chdir(subdir)
                try:
                    preparer._create_zip_dataset(
                        rows, str(subdir / out_name), zip_max_files=1, unique_speakers=speakers
                    )
                finally:
                    os.chdir(prev)
                manifests = list(subdir.glob("*.volumes.json"))
                self.assertEqual(1, len(manifests))
                eff_name = manifests[0].name[:-len(".volumes.json")]
                if expect_output_unchanged:
                    self.assertEqual(out_name, eff_name)
                volumes = json.loads(manifests[0].read_text(encoding="utf-8"))["volumes"]
                self.assertEqual(len(specs), len(set(volumes)))
                self._assert_all_siblings_within_255(eff_name, volumes)
                if expect_output_unchanged:
                    self.assertEqual(
                        sorted(str(subdir / name) for name in volumes),
                        batch.get_output_volumes(str(subdir / out_name)),
                    )
                for entry in subdir.iterdir():
                    self.assertLessEqual(_utf8_len(entry.name), 255, entry.name)

    def test_sanitized_collision_near_budget_boundary_stays_within_limit(self):
        # Un-truncated name is 215 bytes (<= 220), so naive +11-byte collision suffix would be 226 (> 220).
        rows = self._make_rows([
            ("A" * 80, "B" * 80, "C" * 41 + "李"),
            ("A" * 80, "B" * 80, "C" * 41 + "王"),
        ])
        output = self.root / "dataset.zip"
        preparer._create_zip_dataset(rows, str(output), zip_max_files=10, unique_speakers={"A" * 80, "Other"})
        volumes = json.loads(Path(str(output) + ".volumes.json").read_text(encoding="utf-8"))["volumes"]
        self.assertEqual(2, len(set(volumes)))
        self._assert_all_siblings_within_255(output.name, volumes)
        for name in volumes:
            self.assertLessEqual(_utf8_len(name), preparer._ZIP_MAX_BASENAME_BYTES)


class ZipVolumeNamePropertyTests(unittest.TestCase):
    @example(
        output_stem="alexandria_dataset",
        speaker="S" * 80,
        character="C" * 80,
        style="T" * 80,
        num_vols=2,
        multi_speaker=True,
    )
    @example(
        output_stem="語" * 80,
        speaker="話" * 80,
        character="役" * 80,
        style="調" * 80,
        num_vols=1000,
        multi_speaker=True,
    )
    @example(
        output_stem="🎭" * 65,
        speaker="é" * 80 + "S" * 80,
        character="語" * 40 + "C" * 80,
        style="T" * 80,
        num_vols=999,
        multi_speaker=True,
    )
    @example(
        output_stem="X" * 216,
        speaker="SPEAKER_00",
        character="narrator",
        style="default",
        num_vols=1,
        multi_speaker=False,
    )
    @given(
        output_stem=_STEM_STRATEGY,
        speaker=_TOKEN_STRATEGY,
        character=_TOKEN_STRATEGY,
        style=_TOKEN_STRATEGY,
        num_vols=st.sampled_from((1, 2, 10, 99, 100, 999, 1000)),
        multi_speaker=st.booleans(),
    )
    def test_property_volume_and_sidecar_names_never_exceed_255_utf8_bytes(
        self, output_stem, speaker, character, style, num_vols, multi_speaker
    ):
        raw_output = f"{output_stem}.zip"
        safe_speaker = preparer._sanitize_name_part(speaker)
        safe_char = preparer._sanitize_name_part(character)
        safe_style = preparer._sanitize_name_part(style)
        meta_parts = []
        if multi_speaker:
            meta_parts.append(safe_speaker)
        if safe_char != "narrator":
            meta_parts.append(safe_char)
        if safe_style != "default":
            meta_parts.append(safe_style)

        vol_tag = f"vol{num_vols:02d}" if num_vols > 1 else ""
        vol_suffix_bytes = len(f"_{vol_tag}") if vol_tag else 0
        has_suffix = bool(meta_parts) or num_vols > 1
        max_out = preparer._ZIP_MAX_BASENAME_BYTES
        target_out = None
        if has_suffix:
            lock_limit = preparer._ZIP_MAX_LOCKED_BASENAME_BYTES - (
                1 + preparer._ZIP_TRUNCATION_HASH_LEN + vol_suffix_bytes
            )
            max_out = min(max_out, lock_limit)
            target_out = min(
                max_out,
                preparer._ZIP_MAX_BASENAME_BYTES - (
                    1 + preparer._ZIP_TRUNCATION_HASH_LEN + max(vol_suffix_bytes, len("_vol999"))
                ),
            )
        bounded_output = preparer._bound_zip_output_path(
            raw_output, max_basename_bytes=max_out, truncated_target_bytes=target_out
        )
        # Valid UTF-8 and idempotent.
        self.assertEqual(bounded_output, bounded_output.encode("utf-8").decode("utf-8"))
        self.assertEqual(
            bounded_output,
            preparer._bound_zip_output_path(
                bounded_output, max_basename_bytes=max_out, truncated_target_bytes=target_out
            ),
        )
        # All output-level sidecars fit within 255 UTF-8 bytes.
        for sibling in (
            bounded_output,
            f"{bounded_output}.volumes.json",
            f".{bounded_output}.volumes.lock",
            f"{bounded_output}.volumes.pending.json",
            f".{bounded_output}.volumes-stage-12345678",
            f".{bounded_output}.volumes.pending.json.12345678.tmp",
        ):
            self.assertLessEqual(_utf8_len(sibling), 255, sibling)

        vol_name = preparer._build_zip_volume_basename(
            bounded_output, meta_parts, vol_tag, reserve_vol_suffix_bytes=vol_suffix_bytes
        )
        self.assertEqual(vol_name, vol_name.encode("utf-8").decode("utf-8"))
        for sibling in (vol_name, f".{vol_name}.volumes.lock", f".{vol_name}.tmp"):
            self.assertLessEqual(_utf8_len(sibling), 255, sibling)
        # Must satisfy alexandria_zip_publication's manifest contract.
        publication._get_names(Path(bounded_output), [vol_name])
        if vol_tag:
            self.assertTrue(vol_name.endswith(f"_{vol_tag}.zip"), vol_name)
        # Short inputs that already fit stay byte-for-byte identical to the legacy name.
        legacy = _legacy_volume_basename(raw_output, meta_parts, vol_tag)
        if _utf8_len(raw_output) <= max_out and _utf8_len(legacy) <= preparer._ZIP_MAX_BASENAME_BYTES:
            self.assertEqual(legacy, vol_name)

    @example(
        common_prefix="S" * 80 + "_" + "C" * 80 + "_" + "T" * 70,
        tail_a="Alpha",
        tail_b="Bravo",
    )
    @example(
        common_prefix="語" * 75,
        tail_a="甲",
        tail_b="乙",
    )
    @given(
        common_prefix=st.text(alphabet=_UTF8_TOKEN_CHARS, min_size=180, max_size=260),
        tail_a=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789語🎭", min_size=1, max_size=16),
        tail_b=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789語🎭", min_size=1, max_size=16),
    )
    def test_property_distinct_long_names_with_shared_prefix_stay_distinct(
        self, common_prefix, tail_a, tail_b
    ):
        if tail_a == tail_b:
            return
        name_a = preparer._build_zip_volume_basename("dataset.zip", [common_prefix + tail_a], "vol01")
        name_b = preparer._build_zip_volume_basename("dataset.zip", [common_prefix + tail_b], "vol01")
        self.assertNotEqual(name_a, name_b)
        for name in (name_a, name_b):
            self.assertLessEqual(_utf8_len(f".{name}.volumes.lock"), 255)
            self.assertLessEqual(_utf8_len(f".{name}.volumes-stage-12345678"), 255)
            self.assertLessEqual(_utf8_len(f".{name}.volumes.pending.json.12345678.tmp"), 255)
            self.assertTrue(name.endswith("_vol01.zip"))

    def test_property_tests_use_the_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(2, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
