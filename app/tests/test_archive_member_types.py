import io
import ntpath
import os
import stat
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import archive_utils
from routers import lora
import pursena_lora_catalog
from tests import hypothesis_profile
from tests.test_training_extraction_symlinks import training


_SAFE_SEGMENTS = st.text(
    alphabet=st.sampled_from(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
        "éàü日本語한국어Ελ"
    ),
    min_size=1,
    max_size=12,
).filter(lambda s: s not in (".", "..") and not ntpath.splitdrive(s)[0])


@st.composite
def _unsafe_member_names(draw):
    kind = draw(
        st.sampled_from(
            (
                "backslash_parent",
                "nested_backslash_parent",
                "mixed_parent",
                "drive_backslash",
                "drive_forward",
                "drive_relative",
                "dot_prefixed_drive",
                "unc_backslash",
                "unc_forward",
                "backslash_rooted",
                "posix_absolute",
                "nul_byte",
            )
        )
    )
    prefix = draw(st.lists(_SAFE_SEGMENTS, min_size=1, max_size=2))
    tail = draw(_SAFE_SEGMENTS)
    drive = draw(st.sampled_from("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
    match kind:
        case "backslash_parent":
            return f"..\\{tail}"
        case "nested_backslash_parent":
            return "\\".join(prefix) + f"\\..\\..\\{tail}"
        case "mixed_parent":
            return "/".join(prefix) + f"/..\\..\\{tail}"
        case "drive_backslash":
            return f"{drive}:\\{prefix[0]}\\{tail}"
        case "drive_forward":
            return f"{drive}:/{prefix[0]}/{tail}"
        case "drive_relative":
            return f"{drive}:{tail}"
        case "dot_prefixed_drive":
            sep = draw(st.sampled_from(("/", "\\")))
            return f".{sep}{drive}:{tail}"
        case "unc_backslash":
            return f"\\\\{prefix[0]}\\{tail}"
        case "unc_forward":
            return f"//{prefix[0]}/{tail}"
        case "backslash_rooted":
            return f"\\{prefix[0]}\\{tail}"
        case "posix_absolute":
            return f"/{prefix[0]}/{tail}"
        case _:
            return f"{prefix[0]}/\x00{tail}"


@st.composite
def _legitimate_posix_names(draw):
    segments = draw(st.lists(_SAFE_SEGMENTS, min_size=1, max_size=4))
    is_dir = draw(st.booleans())
    name = "/".join(segments)
    return f"{name}/" if is_dir else name


_MIXED_MEMBER_SPECS = st.tuples(
    st.one_of(
        _legitimate_posix_names(),
        _unsafe_member_names(),
        st.sampled_from(
            (
                "..\\evil.txt",
                "sub\\..\\..\\evil.txt",
                "C:\\Windows\\win.ini",
                "C:evil.txt",
                "\\\\server\\share\\file.txt",
                "sub/a\x00b.wav",
                "a..b.wav",
                "..hidden.wav",
                "sub/dir/file.wav",
                "日本語/音声_01.wav",
            )
        ),
    ),
    st.sampled_from((0, stat.S_IFREG, stat.S_IFDIR, stat.S_IFLNK, stat.S_IFIFO)),
    st.sampled_from((-100, -1, 0, 16, 1024, True)),
)


class ArchiveMemberTypeTests(unittest.TestCase):
    def make_archive(self, root, mode):
        path = root / 'fixture.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('metadata.jsonl', '{"text":"hello"}\n')
            member = zipfile.ZipInfo('train/clip.wav')
            member.create_system = 3
            member.external_attr = (mode | 0o600) << 16
            archive.writestr(member, b'known member bytes')
        return path

    def test_validator_rejects_every_special_member_type(self):
        for mode in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFCHR, stat.S_IFBLK, 0o150000):
            with self.subTest(mode=oct(mode)), tempfile.TemporaryDirectory() as root:
                root = Path(root); dest = root / 'dest'; dest.mkdir()
                path = self.make_archive(root, mode)
                with zipfile.ZipFile(path) as archive, self.assertRaisesRegex(ValueError, 'special file'):
                    archive_utils.validate_zip_members(archive, str(dest))
                self.assertEqual([], list(dest.iterdir()))

    def test_both_extractors_refuse_before_writing_even_earlier_regular_members(self):
        for kind in ('http', 'cli'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
                root = Path(root); dest = root / 'dest'; dest.mkdir()
                (dest / 'keep.txt').write_bytes(b'keep')
                path = self.make_archive(root, stat.S_IFLNK)
                if kind == 'http':
                    with zipfile.ZipFile(path) as archive, self.assertRaises(HTTPException) as error:
                        pursena_lora_catalog._safe_extractall(archive, str(dest))
                    self.assertEqual(400, error.exception.status_code)
                else:
                    with self.assertRaisesRegex(ValueError, 'special file'):
                        training.extract_zip(str(path), str(dest))
                self.assertEqual(['keep.txt'], [p.name for p in dest.iterdir()])
                self.assertEqual(b'keep', (dest / 'keep.txt').read_bytes())

    def test_regular_unspecified_and_dos_types_and_directory_extract_unchanged(self):
        for mode in (0, stat.S_IFREG):
            with self.subTest(mode=oct(mode)), tempfile.TemporaryDirectory() as root:
                root = Path(root); dest = root / 'dest'; dest.mkdir()
                path = self.make_archive(root, mode)
                with zipfile.ZipFile(path, 'a') as archive:
                    directory = zipfile.ZipInfo('empty/'); directory.create_system = 3
                    directory.external_attr = ((stat.S_IFDIR | 0o755) << 16) | 0x10
                    archive.writestr(directory, b'')
                    dos = zipfile.ZipInfo('dos.txt'); dos.create_system = 0; dos.external_attr = 0x20
                    archive.writestr(dos, b'DOS bytes')
                with zipfile.ZipFile(path) as archive:
                    pursena_lora_catalog._safe_extractall(archive, str(dest))
                self.assertEqual(b'known member bytes', (dest / 'train/clip.wav').read_bytes())
                self.assertEqual(b'DOS bytes', (dest / 'dos.txt').read_bytes())
                self.assertTrue((dest / 'empty').is_dir())


class ArchivePathAndSizeValidationTests(unittest.TestCase):
    def test_validator_rejects_cross_platform_traversal_drive_unc_and_nul_paths(self):
        unsafe_names = (
            '..\\evil.txt',
            'sub\\..\\..\\evil.txt',
            'dir/..\\..\\evil.txt',
            'sub\\..\\clip.wav',
            'sub\\..',
            '..',
            '../evil.txt',
            'sub/../../evil.txt',
            'sub/../clip.wav',
            '/etc/passwd',
            '\\Windows\\win.ini',
            '\\\\server\\share\\file.txt',
            '\\\\server',
            '//server/share/file.txt',
            '\\\\?\\C:\\Windows\\win.ini',
            'C:\\Windows\\win.ini',
            'c:/Windows/win.ini',
            'C:evil.txt',
            'c:sub/evil.txt',
            'C:',
            './C:evil.txt',
            './/C:evil.txt',
            '.\\C:\\Windows\\win.ini',
            'sub/a\x00b.wav',
            None,
        )
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / 'dest'
            dest.mkdir()
            _drive, dest_tail = os.path.splitdrive(os.path.realpath(str(dest)))
            rooted_inside_dest = (
                dest_tail.replace('\\', '/') + '/evil.txt',
                dest_tail.replace('/', '\\') + '\\evil.txt',
            )
            extra_held_out = (
                'a\\b\\..\\..\\..\\escape.wav',
                'Z:\\deep\\path\\file.wav',
                'd:relative\\path\\file.wav',
                '././D:/escape.wav',
                '\\\\127.0.0.1\\c$\\evil.txt',
                '///etc/passwd',
                'foo/bar/..',
            )
            for name in (*unsafe_names, *rooted_inside_dest, *extra_held_out):
                with self.subTest(name=name):
                    archive = SimpleNamespace(
                        infolist=lambda n=name: [
                            SimpleNamespace(filename=n, file_size=10, external_attr=0)
                        ]
                    )
                    with self.assertRaisesRegex(ValueError, 'unsafe path'):
                        archive_utils.validate_zip_members(archive, str(dest))

    def test_validator_checks_realpath_containment_for_both_raw_and_normalized_paths(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / 'dest'
            outside = Path(root) / 'outside'
            dest_sibling = Path(root) / 'dest_sibling'
            dest.mkdir()
            outside.mkdir()
            dest_sibling.mkdir()
            real_realpath = os.path.realpath

            for escape_dir in (outside, dest_sibling):
                real_escape = os.path.realpath(str(escape_dir))
                for escaping_candidate in ('sub/escape.wav', 'sub\\escape.wav'):
                    with self.subTest(escape_dir=escape_dir.name, escaping_candidate=escaping_candidate):
                        def fake_realpath(path, target_candidate=escaping_candidate, target_dir=real_escape):
                            if path == os.path.join(str(dest), target_candidate):
                                return os.path.join(target_dir, 'escape.wav')
                            return real_realpath(path)

                        archive = SimpleNamespace(
                            infolist=lambda: [
                                SimpleNamespace(filename='sub\\escape.wav', file_size=4, external_attr=0)
                            ]
                        )
                        with patch.object(archive_utils.os.path, 'realpath', side_effect=fake_realpath):
                            with self.assertRaisesRegex(ValueError, 'unsafe path'):
                                archive_utils.validate_zip_members(archive, str(dest))

    def test_validator_accepts_member_when_destination_realpath_ends_with_separator(self):
        root_sep = os.sep
        disk = SimpleNamespace(free=archive_utils.MIN_EXTRACTION_HEADROOM_BYTES + 1024)
        archive = SimpleNamespace(
            infolist=lambda: [SimpleNamespace(filename='clip.wav', file_size=4, external_attr=0)]
        )

        def fake_realpath(path):
            return root_sep if path == root_sep else root_sep + 'clip.wav'

        with patch.object(archive_utils.shutil, 'disk_usage', return_value=disk), \
                patch.object(archive_utils.os.path, 'realpath', side_effect=fake_realpath):
            archive_utils.validate_zip_members(archive, root_sep)

    def test_validator_rejects_negative_and_non_integer_member_sizes(self):
        bad_size_batches = (
            (-1,),
            (archive_utils.MAX_ARCHIVE_BYTES + 100, -200),
            (1024, -1024),
            (True,),
            (False,),
            (1.5,),
            (None,),
        )
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / 'dest'
            dest.mkdir()
            disk = SimpleNamespace(free=archive_utils.MAX_ARCHIVE_BYTES * 2)
            for sizes in bad_size_batches:
                with self.subTest(sizes=sizes):
                    members = [
                        SimpleNamespace(filename=f'clip_{index}.wav', file_size=size, external_attr=0)
                        for index, size in enumerate(sizes)
                    ]
                    archive = SimpleNamespace(infolist=lambda ms=members: ms)
                    with patch.object(archive_utils.shutil, 'disk_usage', return_value=disk):
                        with self.assertRaisesRegex(ValueError, 'invalid member size'):
                            archive_utils.validate_zip_members(archive, str(dest))

    def test_both_extractors_refuse_backslash_traversal_and_drive_paths_before_writing(self):
        for bad_name in ('..\\evil.txt', 'C:\\Windows\\win.ini', 'C:evil.txt', '\\\\server\\share\\evil.txt'):
            for kind in ('http', 'cli'):
                with self.subTest(bad_name=bad_name, kind=kind), tempfile.TemporaryDirectory() as root:
                    root_path = Path(root)
                    dest = root_path / 'dest'
                    dest.mkdir()
                    (dest / 'keep.txt').write_bytes(b'keep')
                    zip_path = root_path / 'bad.zip'
                    with zipfile.ZipFile(zip_path, 'w') as archive:
                        archive.writestr('metadata.jsonl', '{"text":"hello"}\n')
                        archive.writestr(bad_name, b'payload')
                    if kind == 'http':
                        with zipfile.ZipFile(zip_path) as archive, self.assertRaises(HTTPException) as error:
                            pursena_lora_catalog._safe_extractall(archive, str(dest))
                        self.assertEqual(400, error.exception.status_code)
                        self.assertIn('unsafe path', error.exception.detail)
                    else:
                        with self.assertRaisesRegex(ValueError, 'unsafe path'):
                            training.extract_zip(str(zip_path), str(dest))
                    self.assertEqual(['keep.txt'], [p.name for p in dest.iterdir()])
                    self.assertEqual(b'keep', (dest / 'keep.txt').read_bytes())

    def test_legitimate_nested_posix_unicode_and_dot_containing_names_pass_and_extract(self):
        extractable = (
            ('sub/dir/file.wav', b'nested wav'),
            ('nested/clip.wav', b'dot rel'),
            ('日本語/音声_01.wav', b'cjk wav'),
            ('café/naïve/résumé.wav', b'latin wav'),
            ('a..b.wav', b'dots inside'),
            ('..hidden.wav', b'leading dots'),
        )
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            dest = root_path / 'dest'
            dest.mkdir()
            zip_path = root_path / 'valid.zip'
            with zipfile.ZipFile(zip_path, 'w') as archive:
                archive.writestr('sub/dir/', b'')
                archive.writestr('./nested/clip.wav', b'dot rel')
                for name, data in extractable:
                    if name == 'nested/clip.wav':
                        continue
                    archive.writestr(name, data)
            with zipfile.ZipFile(zip_path) as archive:
                pursena_lora_catalog._safe_extractall(archive, str(dest))
            for name, data in extractable:
                self.assertEqual(data, (dest / name).read_bytes(), name)

            # Validate names that are legal archive paths on POSIX without writing NTFS-restricted chars.
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as archive:
                archive.writestr('sub/.../track.wav', b'triple dot')
                archive.writestr('sub/clip_12:30.wav', b'colon in name')
                archive.writestr('sub\\clip.wav', b'non-traversal backslash')
            buf.seek(0)
            with zipfile.ZipFile(buf) as archive:
                archive_utils.validate_zip_members(archive, str(dest))


class ArchiveSafetyPropertyTests(unittest.TestCase):
    @example(name='..\\evil.txt')
    @example(name='sub\\..\\..\\evil.txt')
    @example(name='C:\\Windows\\win.ini')
    @example(name='C:evil.txt')
    @example(name='\\\\server\\share\\file.txt')
    @example(name='sub/a\x00b.wav')
    @given(name=_unsafe_member_names())
    def test_unsafe_member_paths_are_always_rejected(self, name):
        with tempfile.TemporaryDirectory() as root:
            archive = SimpleNamespace(
                infolist=lambda: [SimpleNamespace(filename=name, file_size=8, external_attr=0)]
            )
            with self.assertRaisesRegex(ValueError, 'unsafe path'):
                archive_utils.validate_zip_members(archive, root)

    @example(prefix=[], negative=-1, suffix=[])
    @example(prefix=[archive_utils.MAX_ARCHIVE_BYTES + 100], negative=-200, suffix=[])
    @given(
        prefix=st.lists(st.integers(min_value=0, max_value=1024), max_size=3),
        negative=st.integers(min_value=-10**9, max_value=-1),
        suffix=st.lists(st.integers(min_value=0, max_value=1024), max_size=3),
    )
    def test_negative_member_sizes_are_always_rejected(self, prefix, negative, suffix):
        member_sizes = [*prefix, negative, *suffix]
        with tempfile.TemporaryDirectory() as root:
            members = [
                SimpleNamespace(filename=f'track_{i}.wav', file_size=sz, external_attr=0)
                for i, sz in enumerate(member_sizes)
            ]
            archive = SimpleNamespace(infolist=lambda: members)
            disk = SimpleNamespace(free=archive_utils.MAX_ARCHIVE_BYTES * 2)
            with patch.object(archive_utils.shutil, 'disk_usage', return_value=disk):
                with self.assertRaisesRegex(ValueError, 'invalid member size'):
                    archive_utils.validate_zip_members(archive, root)

    @example(names=['sub/dir/file.wav', '日本語/音声_01.wav', 'a..b.wav'])
    @given(names=st.lists(_legitimate_posix_names(), min_size=1, max_size=6))
    def test_legitimate_nested_posix_unicode_members_always_pass(self, names):
        with tempfile.TemporaryDirectory() as root:
            members = [
                SimpleNamespace(
                    filename=name,
                    file_size=0 if name.endswith('/') else 16,
                    external_attr=(stat.S_IFDIR if name.endswith('/') else stat.S_IFREG) << 16,
                )
                for name in names
            ]
            archive = SimpleNamespace(infolist=lambda: members)
            disk = SimpleNamespace(free=archive_utils.MIN_EXTRACTION_HEADROOM_BYTES + 10**6)
            with patch.object(archive_utils.shutil, 'disk_usage', return_value=disk):
                archive_utils.validate_zip_members(archive, root)

    @example(specs=[('..\\evil.txt', 0, 10)])
    @example(specs=[('C:\\Windows\\win.ini', 0, 10)])
    @example(specs=[('C:evil.txt', 0, 10)])
    @example(specs=[('\\\\server\\share\\file.txt', 0, 10)])
    @example(specs=[('a.wav', 0, -1)])
    @given(specs=st.lists(_MIXED_MEMBER_SPECS, min_size=1, max_size=5))
    def test_accepted_archive_always_satisfies_cross_platform_safety_invariants(self, specs):
        with tempfile.TemporaryDirectory() as root:
            members = [
                SimpleNamespace(filename=name, file_size=size, external_attr=mode << 16)
                for name, mode, size in specs
            ]
            archive = SimpleNamespace(infolist=lambda: members)
            disk = SimpleNamespace(free=archive_utils.MIN_EXTRACTION_HEADROOM_BYTES + 10**6)
            with patch.object(archive_utils.shutil, 'disk_usage', return_value=disk):
                try:
                    archive_utils.validate_zip_members(archive, root)
                except ValueError:
                    return
            for name, mode, size in specs:
                self.assertFalse(isinstance(size, bool))
                self.assertGreaterEqual(size, 0)
                self.assertIn(mode, (0, stat.S_IFREG, stat.S_IFDIR))
                self.assertNotIn('\x00', name)
                normalized = name.replace('\\', '/')
                self.assertFalse(normalized.startswith('/'), name)
                parts = normalized.split('/')
                self.assertNotIn('..', parts, name)
                first = next((part for part in parts if part not in ('', '.')), '')
                self.assertEqual('', ntpath.splitdrive(first)[0], name)

    def test_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(
            {
                'ArchiveSafetyPropertyTests.test_unsafe_member_paths_are_always_rejected',
                'ArchiveSafetyPropertyTests.test_negative_member_sizes_are_always_rejected',
                'ArchiveSafetyPropertyTests.test_legitimate_nested_posix_unicode_members_always_pass',
                'ArchiveSafetyPropertyTests.test_accepted_archive_always_satisfies_cross_platform_safety_invariants',
            },
            set(configured),
        )
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)
