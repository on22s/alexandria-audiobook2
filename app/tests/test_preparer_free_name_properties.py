"""Hypothesis properties for Preparer batch free-name detection (#3982).

Deterministic and bounded for CI via ``tests.hypothesis_profile`` (fixed seed,
derandomized, no database, no deadline). Run locally with a larger budget via::

    HYPOTHESIS_PROFILE=thorough python -m unittest tests.test_preparer_free_name_properties

Kept separate from ``test_preparer_batch_settings.py`` so bare-Python runners
without Hypothesis can keep exercising the unit suite directly.
"""
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import alexandria_zip_publication as publication
from routers import preparer

_STEM_CHARS = "abcdefghijklmnopqrstuvwxyz"
_TOKEN_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"
_SAFE_STEM = st.text(alphabet=_STEM_CHARS, min_size=1, max_size=12)
_SIBLING_TAG = st.text(alphabet=_TOKEN_CHARS, min_size=1, max_size=8).filter(
    lambda value: re.fullmatch(r"vol\d+", value) is None
)
_VOLUME_SUFFIX = st.one_of(
    st.integers(min_value=1, max_value=20).map(lambda n: f"vol{n:02d}"),
    st.integers(min_value=0, max_value=9).map(lambda n: f"SPEAKER_{n:02d}"),
    st.text(alphabet=_STEM_CHARS, min_size=1, max_size=6),
)
_CORRUPT_PAYLOAD = st.sampled_from(
    (
        b"",
        b"{}",
        b"{bad",
        b'["x.zip"]',
        b'{"volumes": []}',
        b'{"volumes": [{}]}',
        b'{"volumes": ["unrelated_vol01.zip"]}',
        b'{"volumes": ["../escape.zip"]}',
        b"\xff\xfe",
    )
)


class PreparerFreeNamePropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 4)
        for name, item_settings in configured.items():
            with self.subTest(property_test=name):
                self.assertIs(item_settings, hypothesis_profile.ACTIVE_SETTINGS)

    @example(base="voice_dataset_book", sibling_tag="2", parts=["vol01", "vol02"])
    @example(base="book", sibling_tag="2", parts=["SPEAKER_00", "SPEAKER_01"])
    @given(
        base=_SAFE_STEM,
        sibling_tag=_SIBLING_TAG,
        parts=st.lists(_VOLUME_SUFFIX, min_size=1, max_size=3, unique=True),
    )
    def test_valid_sibling_manifest_never_blocks_free_prefix_and_publishes_cleanly(
        self, base: str, sibling_tag: str, parts: list[str]
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            sibling_name = f"{base}_{sibling_tag}.zip"
            sibling_volumes = [f"{base}_{sibling_tag}_{part}.zip" for part in parts]
            with publication.apply_zip_volume_set(root / sibling_name, sibling_volumes) as stage:
                for volume in sibling_volumes:
                    (stage / volume).write_bytes(volume.encode("utf-8"))

            files, owners = preparer._get_preparer_output_inventory(str(root))
            for volume in sibling_volumes:
                self.assertEqual(
                    preparer._get_preparer_name_key(sibling_name),
                    owners.get(preparer._get_preparer_name_key(volume)),
                )
            self.assertFalse(preparer._is_output_name_used(f"{base}.zip", files, owners))
            self.assertTrue(preparer._is_output_name_used(sibling_name, files, owners))

            # Parity check: real publication succeeds for single and multi-volume base.zip
            # without altering any sibling ZIP bytes.
            for new_names in ([f"{base}.zip"], [f"{base}_vol01.zip", f"{base}_vol02.zip"]):
                with publication.apply_zip_volume_set(root / f"{base}.zip", new_names) as stage:
                    for name in new_names:
                        (stage / name).write_bytes(b"new-book")
                for volume in sibling_volumes:
                    self.assertEqual(volume.encode("utf-8"), (root / volume).read_bytes())

    @example(base="voice_dataset_book", sibling_tag="2", part="vol01", corrupt=None)
    @example(base="voice_dataset_book", sibling_tag="2", part="vol01", corrupt=b"{bad")
    @example(base="book", sibling_tag="2", part="SPEAKER_00", corrupt=b"{}")
    @given(
        base=_SAFE_STEM,
        sibling_tag=_SIBLING_TAG,
        part=_VOLUME_SUFFIX,
        corrupt=st.one_of(st.none(), _CORRUPT_PAYLOAD),
    )
    def test_unmanifested_or_corrupt_sibling_always_fails_closed(
        self, base: str, sibling_tag: str, part: str, corrupt: bytes | None
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            volume = f"{base}_{sibling_tag}_{part}.zip"
            (root / volume).write_bytes(b"existing")
            if corrupt is not None:
                (root / f"{base}_{sibling_tag}.zip.volumes.json").write_bytes(corrupt)

            files, owners = preparer._get_preparer_output_inventory(str(root))
            self.assertNotIn(preparer._get_preparer_name_key(volume), owners)
            self.assertTrue(preparer._is_output_name_used(f"{base}.zip", files, owners))

    @example(base="book", volume_number=1)
    @given(base=_SAFE_STEM, volume_number=st.integers(min_value=1, max_value=99))
    def test_direct_vol_number_dataset_and_own_manifest_always_block(
        self, base: str, volume_number: int
    ):
        vol_name = f"{base}_vol{volume_number:02d}.zip"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with publication.apply_zip_volume_set(root / vol_name, [vol_name]) as stage:
                (stage / vol_name).write_bytes(b"separate-dataset")
            files, owners = preparer._get_preparer_output_inventory(str(root))
            self.assertTrue(preparer._is_output_name_used(f"{base}.zip", files, owners))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with publication.apply_zip_volume_set(root / f"{base}.zip", [vol_name]) as stage:
                (stage / vol_name).write_bytes(b"own-volume")
            files, owners = preparer._get_preparer_output_inventory(str(root))
            self.assertTrue(preparer._is_output_name_used(f"{base}.zip", files, owners))

    @example(base="book", sibling_tag="2")
    @given(base=_SAFE_STEM, sibling_tag=_SIBLING_TAG)
    def test_conflicting_manifests_claiming_same_volume_fail_closed_for_both_owners(
        self, base: str, sibling_tag: str
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            contested = f"{base}_{sibling_tag}_vol01.zip"
            (root / contested).write_bytes(b"zip")
            (root / f"{base}.zip.volumes.json").write_text(
                json.dumps({"volumes": [contested]}), encoding="utf-8"
            )
            (root / f"{base}_{sibling_tag}.zip.volumes.json").write_text(
                json.dumps({"volumes": [contested]}), encoding="utf-8"
            )
            files, owners = preparer._get_preparer_output_inventory(str(root))
            self.assertNotIn(preparer._get_preparer_name_key(contested), owners)
            self.assertTrue(preparer._is_output_name_used(f"{base}.zip", files, owners))
            self.assertTrue(
                preparer._is_output_name_used(f"{base}_{sibling_tag}.zip", files, owners)
            )


if __name__ == "__main__":
    unittest.main()
