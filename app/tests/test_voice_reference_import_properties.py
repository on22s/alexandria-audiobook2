"""Property tests for voice_reference_import path, stat identity, and cleanup invariants (#4183).

Kept in a dedicated module so Windows CI test modules never gain a top-level
Hypothesis import. Deterministic and bounded via ``tests/hypothesis_profile.py``.
"""
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from tests import hypothesis_profile
from hypothesis import example, given, strategies as st
import voice_reference_import as vri


class _CustomBaseFailure(BaseException):
    """Non-Exception BaseException subclass to verify BaseException cleanup."""


_SAFE_SEGMENTS = st.text(
    alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
    min_size=3,
    max_size=12,
)
_UINT64 = st.integers(min_value=0, max_value=2**64 - 1)
_UINT32 = st.integers(min_value=0, max_value=2**32 - 1)


class VoiceReferenceImportPropertyTests(unittest.TestCase):
    @given(
        prefix=st.text(max_size=12),
        suffix=st.text(max_size=12),
        kind=st.sampled_from(("nul", "trailing_sep", "dot", "dotdot", "empty", "bytes", "int", "none")),
    )
    def test_normalize_file_path_rejects_malformed_inputs(self, prefix, suffix, kind):
        if kind == "nul":
            bad = f"{prefix}\x00{suffix}"
        elif kind == "trailing_sep":
            bad = f"{prefix.replace(chr(0), '') or 'dir'}{os.sep}"
        elif kind == "dot":
            clean = prefix.replace("\x00", "").strip("/\\")
            bad = f"{clean}{os.sep}." if clean else "."
        elif kind == "dotdot":
            clean = prefix.replace("\x00", "").strip("/\\")
            bad = f"{clean}{os.sep}.." if clean else ".."
        elif kind == "empty":
            bad = ""
        elif kind == "bytes":
            bad = b"clip.wav"
        elif kind == "int":
            bad = 42
        else:
            bad = None
        with self.assertRaises(ValueError):
            vri._normalize_file_path(bad, label="destination")

    @given(
        dev1=_UINT64,
        same_dev=st.booleans(),
        other_dev=_UINT64,
        ino1=st.one_of(st.just(0), _UINT64),
        same_ino=st.booleans(),
        other_ino=st.one_of(st.just(0), _UINT64),
        size1=_UINT64,
        same_size=st.booleans(),
        other_size=_UINT64,
        mtime1=_UINT64,
        same_mtime=st.booleans(),
        other_mtime=_UINT64,
        ctime1=_UINT64,
        same_ctime=st.booleans(),
        other_ctime=_UINT64,
        is_dir=st.booleans(),
    )
    def test_same_stat_identity_windows_cloud_drive_contract(
        self,
        dev1,
        same_dev,
        other_dev,
        ino1,
        same_ino,
        other_ino,
        size1,
        same_size,
        other_size,
        mtime1,
        same_mtime,
        other_mtime,
        ctime1,
        same_ctime,
        other_ctime,
        is_dir,
    ):
        dev2 = dev1 if same_dev else other_dev
        ino2 = ino1 if same_ino else other_ino
        size2 = size1 if same_size else other_size
        mtime2 = mtime1 if same_mtime else other_mtime
        ctime2 = ctime1 if same_ctime else other_ctime
        before = SimpleNamespace(
            st_dev=dev1, st_ino=ino1, st_size=size1, st_mtime_ns=mtime1, st_ctime_ns=ctime1
        )
        after = SimpleNamespace(
            st_dev=dev2, st_ino=ino2, st_size=size2, st_mtime_ns=mtime2, st_ctime_ns=ctime2
        )
        result = vri._same_stat_identity(before, after, is_dir=is_dir)
        if dev1 != dev2 or ino1 != ino2:
            self.assertFalse(result)
        elif ino1 == 0 and not is_dir:
            self.assertEqual((size1, mtime1, ctime1) == (size2, mtime2, ctime2), result)
        else:
            self.assertTrue(result)

    @example(attrs=0x410, tag=0x9000001A)  # OneDrive cloud folder
    @example(attrs=0x420, tag=0x80000017)  # Windows WOF-compressed file
    @example(attrs=0x410, tag=0x0)         # Cloud folder without reparse tag
    @example(attrs=0x410, tag=0xA0000003)  # Windows junction / mount point
    @example(attrs=0x400, tag=0xA000000C)  # Windows symlink
    @given(attrs=_UINT32, tag=_UINT32)
    def test_is_reparse_point_matches_name_surrogate_bit(self, attrs, tag):
        info = SimpleNamespace(st_file_attributes=attrs, st_reparse_tag=tag)
        expected = bool(tag & 0x20000000)
        self.assertEqual(expected, vri._is_reparse_point(info))

    @given(
        seg1=_SAFE_SEGMENTS,
        seg2=_SAFE_SEGMENTS,
        filename=_SAFE_SEGMENTS,
        returncode=st.integers(min_value=1, max_value=255),
    )
    def test_formatted_errors_never_leak_host_paths(self, seg1, seg2, filename, returncode):
        marker = f"hostmarker_{seg1}_{seg2}"
        fake_path = f"/{marker}/{filename}.wav"
        cmd = ["ffmpeg", "-nostdin", "-i", fake_path, "pipe:1"]

        decode_cpe = vri._format_decode_error(subprocess.CalledProcessError(returncode, cmd))
        self.assertIn("could not decode audio", decode_cpe)
        self.assertIn(str(returncode), decode_cpe)
        self.assertNotIn(marker, decode_cpe)
        self.assertNotIn(fake_path, decode_cpe)

        decode_to = vri._format_decode_error(subprocess.TimeoutExpired(cmd, 60))
        self.assertIn("could not decode audio", decode_to)
        self.assertNotIn(marker, decode_to)
        self.assertNotIn(fake_path, decode_to)

        decode_os = vri._format_decode_error(OSError(2, "No such file or directory", fake_path))
        self.assertIn("could not decode audio", decode_os)
        self.assertNotIn(marker, decode_os)
        self.assertNotIn(fake_path, decode_os)

        norm_os = vri._format_normalise_error(OSError(13, "Permission denied", fake_path, None, fake_path + ".tmp"))
        self.assertIn("could not normalise audio", norm_os)
        self.assertNotIn(marker, norm_os)
        self.assertNotIn(fake_path, norm_os)

    @given(
        exc_kind=st.sampled_from(("value", "runtime", "oserror", "base")),
        stage=st.sampled_from(("normalize", "measure", "check")),
        payload=st.binary(min_size=1, max_size=64),
    )
    def test_import_reference_audio_leaves_no_orphan_on_any_exception(self, exc_kind, stage, payload):
        exc_map = {
            "value": ValueError("synthetic value failure"),
            "runtime": RuntimeError("synthetic runtime failure"),
            "oserror": OSError("synthetic io failure"),
            "base": _CustomBaseFailure("synthetic base failure"),
        }
        exc = exc_map[exc_kind]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.wav"
            src.write_bytes(payload)
            dst = root / "out.wav"

            def fake_normalize(_src, target, *_args):
                Path(target).write_bytes(payload)
                if stage == "normalize":
                    raise exc
                return target

            def fake_measure(_target):
                if stage == "measure":
                    raise exc
                return {
                    "duration_s": 5.0,
                    "sample_rate": 24000,
                    "peak": 0.5,
                    "silence_ratio": 0.0,
                    "clipping_ratio": 0.0,
                    "sha256": "0" * 64,
                }

            def fake_check(_measures):
                if stage == "check":
                    raise exc
                return []

            with patch.object(vri, "normalize_reference_audio", side_effect=fake_normalize), \
                 patch.object(vri, "measure_reference_audio", side_effect=fake_measure), \
                 patch.object(vri, "check_reference_audio", side_effect=fake_check):
                if exc_kind == "value":
                    measures, problems = vri.import_reference_audio(str(src), str(dst))
                    self.assertEqual({}, measures)
                    self.assertEqual(["synthetic value failure"], problems)
                else:
                    with self.assertRaises(type(exc)) as ctx:
                        vri.import_reference_audio(str(src), str(dst))
                    self.assertIs(exc, ctx.exception)

            self.assertFalse(dst.exists())


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(5, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
