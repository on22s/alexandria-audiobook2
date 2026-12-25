"""Regression tests for atomic mastering writes and dash-prefixed FFmpeg/FFprobe paths (#4185)."""
import errno
import hashlib
import json
import ntpath
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
from PIL import Image

import audio_mastering as mastering
import export_quality as quality
import m4b_cover
import m4b_encode
from tests.test_support import create_test_symlink_or_skip
from tts import ExportCancelled


def _write_tone_pcm(path, *, frames=24000, rate=24000):
    t = np.arange(frames) / rate
    samples = (np.sin(2 * np.pi * 440 * t) * 8000).astype('<i2')
    raw = samples.tobytes()
    Path(path).write_bytes(raw)
    return raw


def _write_tone_wav(path, *, frames=4800, rate=24000):
    t = np.arange(frames) / rate
    samples = (np.sin(2 * np.pi * 440 * t) * 8000).astype('<i2')
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def _write_m4b_with_cover(root, name, wav_path):
    cover = Path(root) / 'cover.png'
    Image.new('RGB', (16, 16), (30, 110, 190)).save(cover, format='PNG')
    cover_sha = hashlib.sha256(cover.read_bytes()).hexdigest()
    target = Path(root) / name
    subprocess.run(
        [
            'ffmpeg', '-nostdin', '-v', 'error', '-y',
            '-i', os.path.abspath(str(wav_path)),
            '-i', os.path.abspath(str(cover)),
            '-map', '0:a', '-map', '1:v',
            '-c:a', 'aac', '-c:v', 'copy',
            '-disposition:v:0', 'attached_pic',
            '-f', 'mp4', os.path.abspath(str(target)),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return target, cover_sha


def _default_settings(fmt='wav', bitrate='192k'):
    options = {'bitrate': bitrate} if fmt == 'mp3' else {}
    return {
        'sample_width': 2,
        'frame_rate': 24000,
        'channels': 1,
        'format': fmt,
        'options': options,
    }


def _stat_copy(info, **overrides):
    data = {
        'st_mode': info.st_mode,
        'st_ino': info.st_ino,
        'st_dev': info.st_dev,
        'st_nlink': info.st_nlink,
        'st_uid': info.st_uid,
        'st_gid': info.st_gid,
        'st_size': info.st_size,
        'st_atime_ns': info.st_atime_ns,
        'st_mtime_ns': info.st_mtime_ns,
        'st_ctime_ns': info.st_ctime_ns,
        'st_reparse_tag': getattr(info, 'st_reparse_tag', 0),
        'st_file_attributes': getattr(info, 'st_file_attributes', 0),
    }
    data.update(overrides)
    return SimpleNamespace(**data)


class AtomicMasteringWriteTests(unittest.TestCase):
    def test_preserves_prior_output_on_post_encode_report_failure_wav_and_mp3(self):
        for fmt in ('wav', 'mp3'):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                raw = root / 'in.pcm'
                _write_tone_pcm(raw)
                output = root / f'existing.{fmt}'
                prior = f'PRIOR_GOOD_AUDIO_{fmt}'.encode('ascii')
                output.write_bytes(prior)
                with patch.object(
                    mastering,
                    'get_mastering_report',
                    side_effect=ValueError('FFmpeg did not identify the normalization mode.'),
                ):
                    with self.assertRaisesRegex(ValueError, 'normalization mode'):
                        mastering.export_mastered_pcm(
                            raw, output, _default_settings(fmt), {'loudness': -18, 'true_peak': -2}
                        )
                self.assertEqual(prior, output.read_bytes())
                self.assertEqual([], list(root.glob('.mastering-*')))

    def test_preserves_prior_output_and_cleans_stage_on_any_base_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            prior = b'PRIOR_GOOD_AUDIO_BASE_EXCEPTION'
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}

            # 1. FFmpeg failure mid-encode
            output = root / 'ffmpeg_fail.wav'
            output.write_bytes(prior)
            with patch.object(mastering, 'get_loudness_measurements', return_value={
                'input_i': '-20', 'input_tp': '-3', 'input_lra': '2', 'input_thresh': '-30', 'target_offset': '0'
            }), patch.object(mastering, 'run_mastering_ffmpeg', side_effect=RuntimeError('synthetic ffmpeg failure')):
                with self.assertRaisesRegex(RuntimeError, 'synthetic ffmpeg failure'):
                    mastering.export_mastered_pcm(raw, output, settings, options)
            self.assertEqual(prior, output.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 2. KeyboardInterrupt (BaseException, not Exception) after ffmpeg wrote staged output
            output2 = root / 'kbd_fail.wav'
            output2.write_bytes(prior)
            with patch.object(mastering, 'get_mastering_report', side_effect=KeyboardInterrupt('interrupt')):
                with self.assertRaises(KeyboardInterrupt):
                    mastering.export_mastered_pcm(raw, output2, settings, options)
            self.assertEqual(prior, output2.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 3. Late cancellation right after get_mastering_report
            output3 = root / 'cancel_fail.wav'
            output3.write_bytes(prior)
            cancelled = False
            real_report = mastering.get_mastering_report

            def cancel_after_report(*args, **kwargs):
                nonlocal cancelled
                result = real_report(*args, **kwargs)
                cancelled = True
                return result

            with patch.object(mastering, 'get_mastering_report', side_effect=cancel_after_report):
                with self.assertRaises(ExportCancelled):
                    mastering.export_mastered_pcm(raw, output3, settings, options, cancel_check=lambda: cancelled)
            self.assertEqual(prior, output3.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 4. os.replace failure cleans staged file and preserves prior output
            output4 = root / 'replace_fail.wav'
            output4.write_bytes(prior)
            with patch.object(mastering.os, 'replace', side_effect=PermissionError('locked')):
                with self.assertRaises(PermissionError):
                    mastering.export_mastered_pcm(raw, output4, settings, options)
            self.assertEqual(prior, output4.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 5. Cleanup unlink OSError never masks the primary exception
            output5 = root / 'unlink_err.wav'
            output5.write_bytes(prior)
            with patch.object(mastering, 'get_mastering_report', side_effect=KeyboardInterrupt('primary')), \
                    patch.object(mastering.os, 'unlink', side_effect=OSError('cleanup failed')):
                with self.assertRaisesRegex(KeyboardInterrupt, 'primary'):
                    mastering.export_mastered_pcm(raw, output5, settings, options)
            self.assertEqual(prior, output5.read_bytes())
            for leftover in root.glob('.mastering-*'):
                leftover.unlink()

    def _assert_staged_write_order_and_fsync(self, fmt, out_name):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            output = root / out_name
            output.write_bytes(b'old bytes')

            events = []
            real_ffmpeg = mastering.run_mastering_ffmpeg
            real_report = mastering.get_mastering_report
            real_fsync = os.fsync
            real_replace = os.replace
            real_open = os.open
            opened_paths = {}

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                opened_paths[fd] = (Path(os.fspath(path)), flags)
                return fd

            def spy_ffmpeg(arguments, *args, **kwargs):
                if arguments[-1] != '-':
                    events.append(('ffmpeg_out', Path(arguments[-1])))
                return real_ffmpeg(arguments, *args, **kwargs)

            def spy_report(path, *args, **kwargs):
                events.append(('report', Path(path)))
                return real_report(path, *args, **kwargs)

            def spy_fsync(fd):
                path, flags = opened_paths.get(fd, (None, 0))
                events.append(('fsync', path, bool(flags & os.O_RDWR)))
                return real_fsync(fd)

            def spy_replace(src, dst):
                events.append(('replace', Path(src), Path(dst)))
                return real_replace(src, dst)

            with patch.object(mastering.os, 'open', side_effect=spy_open), \
                    patch.object(mastering, 'run_mastering_ffmpeg', side_effect=spy_ffmpeg), \
                    patch.object(mastering, 'get_mastering_report', side_effect=spy_report), \
                    patch.object(mastering.os, 'fsync', side_effect=spy_fsync), \
                    patch.object(mastering.os, 'replace', side_effect=spy_replace):
                report = mastering.export_mastered_pcm(
                    raw, output, _default_settings(fmt), {'loudness': -18, 'true_peak': -2}
                )

            self.assertEqual(mastering.get_audio_sha256(output), report['sha256'])
            self.assertEqual([], list(root.glob('.mastering-*')))

            ffmpeg_outs = [entry[1] for entry in events if entry[0] == 'ffmpeg_out']
            self.assertEqual(1, len(ffmpeg_outs))
            staged = ffmpeg_outs[0]
            self.assertEqual(root.resolve(), staged.parent.resolve())
            self.assertTrue(staged.name.startswith('.mastering-'))
            self.assertTrue(staged.name.endswith('.' + fmt))
            self.assertNotEqual(output.resolve(), staged.resolve())

            report_paths = [entry[1] for entry in events if entry[0] == 'report']
            self.assertEqual([staged], report_paths)

            replace_idx = next(i for i, e in enumerate(events) if e[0] == 'replace')
            self.assertEqual((staged, output.resolve()), (events[replace_idx][1], events[replace_idx][2].resolve()))

            staged_fsyncs = [i for i, e in enumerate(events) if e[0] == 'fsync' and e[1] == staged]
            self.assertEqual(1, len(staged_fsyncs))
            self.assertTrue(events[staged_fsyncs[0]][2], 'staged file fsync must open O_RDWR for Windows FlushFileBuffers')
            self.assertLess(staged_fsyncs[0], replace_idx)

            if os.name != 'nt' and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW'):
                parent_fsyncs = [
                    i for i, e in enumerate(events)
                    if e[0] == 'fsync' and e[1] is not None and e[1].resolve() == root.resolve()
                ]
                self.assertEqual(1, len(parent_fsyncs))
                self.assertGreater(parent_fsyncs[0], replace_idx)

    def test_stages_sibling_with_format_extension_and_fsyncs_staged_and_parent(self):
        for fmt, out_name in (('wav', 'delivery_no_ext'), ('mp3', 'delivery.MP3')):
            with self.subTest(fmt=fmt, out_name=out_name):
                self._assert_staged_write_order_and_fsync(fmt, out_name)

    def test_directory_fsync_ignores_unsupported_errno_and_propagates_io_error(self):
        with patch.object(mastering.os, 'fsync', side_effect=OSError(errno.EINVAL, 'unsupported')):
            mastering._fsync_directory_fd(999)
        with patch.object(mastering.os, 'fsync', side_effect=OSError(errno.EIO, 'disk failure')):
            with self.assertRaises(OSError) as caught:
                mastering._fsync_directory_fd(999)
            self.assertEqual(errno.EIO, caught.exception.errno)

    def test_refuses_symlinks_non_regular_outputs_reparse_points_and_bad_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}

            # Existing directory as destination
            dir_dest = root / 'as_dir.wav'
            dir_dest.mkdir()
            with patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                with self.assertRaisesRegex(ValueError, 'regular file'):
                    mastering.export_mastered_pcm(raw, dir_dest, settings, options)
                run_ff.assert_not_called()

            # Non-directory parent (regular file as parent)
            file_parent = root / 'not_a_dir'
            file_parent.write_bytes(b'x')
            with patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                with self.assertRaises(ValueError):
                    mastering.export_mastered_pcm(raw, file_parent / 'out.wav', settings, options)
                run_ff.assert_not_called()

            # Trailing slashes, trailing dot/dotdot, empty, NUL, non-path
            for bad_out in (
                '',
                b'',
                '.',
                '..',
                str(root / 'out.wav') + '/',
                str(root / 'out.wav') + '/.',
                str(root / 'out.wav') + '/..',
                str(root / 'bad\x00.wav'),
                None,
                123,
            ):
                with self.subTest(bad_out=bad_out), patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                    with self.assertRaises(ValueError):
                        mastering.export_mastered_pcm(raw, bad_out, settings, options)
                    run_ff.assert_not_called()

            # Simulated Windows drive-relative trailing dot/empty checks
            with patch.object(mastering.os, 'sep', '\\'), \
                    patch.object(mastering.os.path, 'splitdrive', side_effect=ntpath.splitdrive):
                for bad_win in ('C:', 'C:.', 'C:..', 'C:\\dir\\.', 'C:\\dir\\..', 'C:\\dir\\'):
                    with self.subTest(bad_win=bad_win), self.assertRaises(ValueError):
                        mastering._get_output_media_paths(bad_win)

            # Real FIFO on POSIX and mocked S_IFIFO everywhere
            fifo_target = root / 'fifo_out.wav'
            if hasattr(os, 'mkfifo'):
                os.mkfifo(fifo_target)
                with patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                    with self.assertRaisesRegex(ValueError, 'regular file'):
                        mastering.export_mastered_pcm(raw, fifo_target, settings, options)
                    run_ff.assert_not_called()

            reg_dest = root / 'mock_fifo.wav'
            reg_dest.write_bytes(b'prior')
            real_lstat = os.lstat
            root_resolved_str = str(root.resolve())
            reg_dest_str = str(reg_dest.resolve())

            def fifo_lstat(path):
                info = real_lstat(path)
                if os.path.abspath(os.fspath(path)) == reg_dest_str:
                    return _stat_copy(info, st_mode=stat.S_IFIFO | 0o600)
                return info

            with patch.object(mastering.os, 'lstat', side_effect=fifo_lstat), \
                    patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                with self.assertRaisesRegex(ValueError, 'regular file'):
                    mastering.export_mastered_pcm(raw, reg_dest, settings, options)
                run_ff.assert_not_called()

            # Mocked Windows reparse points on destination and parent
            for attr_override in ({'st_reparse_tag': 0xA000000C}, {'st_file_attributes': 0x400}):
                def reparse_dest_lstat(path, override=attr_override):
                    info = real_lstat(path)
                    if os.path.abspath(os.fspath(path)) == reg_dest_str:
                        return _stat_copy(info, **override)
                    return info

                with self.subTest(reparse_dest=attr_override), \
                        patch.object(mastering.os, 'lstat', side_effect=reparse_dest_lstat), \
                        patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                    with self.assertRaisesRegex(ValueError, 'regular file'):
                        mastering.export_mastered_pcm(raw, reg_dest, settings, options)
                    run_ff.assert_not_called()

                def reparse_parent_lstat(path, override=attr_override):
                    info = real_lstat(path)
                    if os.path.abspath(os.fspath(path)) == root_resolved_str:
                        return _stat_copy(info, **override)
                    return info

                with self.subTest(reparse_parent=attr_override), \
                        patch.object(mastering.os, 'lstat', side_effect=reparse_parent_lstat), \
                        patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                    with self.assertRaisesRegex(ValueError, 'real directory'):
                        mastering.export_mastered_pcm(raw, reg_dest, settings, options)
                    run_ff.assert_not_called()

            # Real symlink destination (existing + broken) and symlink parent (direct + uncollapsed ..)
            outside = root / 'outside_secret.wav'
            outside.write_bytes(b'OUTSIDE_SECRET')
            sym_existing = root / 'sym_existing.wav'
            create_test_symlink_or_skip(sym_existing, outside)
            with patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                with self.assertRaises(ValueError):
                    mastering.export_mastered_pcm(raw, sym_existing, settings, options)
                run_ff.assert_not_called()
            self.assertEqual(b'OUTSIDE_SECRET', outside.read_bytes())

            sym_broken = root / 'sym_broken.wav'
            create_test_symlink_or_skip(sym_broken, root / 'missing_target.wav')
            with patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                with self.assertRaises(ValueError):
                    mastering.export_mastered_pcm(raw, sym_broken, settings, options)
                run_ff.assert_not_called()

            real_sub = root / 'real_sub'
            real_sub.mkdir()
            link_sub = root / 'link_sub'
            create_test_symlink_or_skip(link_sub, real_sub, target_is_directory=True)
            for sym_parent_out in (link_sub / 'out.wav', os.path.join(str(link_sub), '..', 'escaped.wav')):
                with self.subTest(sym_parent_out=sym_parent_out), \
                        patch.object(mastering, 'run_mastering_ffmpeg') as run_ff:
                    with self.assertRaises(ValueError):
                        mastering.export_mastered_pcm(raw, sym_parent_out, settings, options)
                    run_ff.assert_not_called()

    def test_refuses_late_swaps_of_destination_parent_or_staged_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}
            real_report = mastering.get_mastering_report

            # 1. Destination swapped to symlink right after get_mastering_report
            outside = root / 'outside_late.wav'
            outside.write_bytes(b'OUTSIDE_LATE_SECRET')
            dest1 = root / 'late_sym.wav'
            dest1.write_bytes(b'prior')

            def swap_dest_to_symlink(*args, **kwargs):
                res = real_report(*args, **kwargs)
                dest1.unlink()
                create_test_symlink_or_skip(dest1, outside)
                return res

            with patch.object(mastering, 'get_mastering_report', side_effect=swap_dest_to_symlink):
                with self.assertRaises(ValueError):
                    mastering.export_mastered_pcm(raw, dest1, settings, options)
            self.assertEqual(b'OUTSIDE_LATE_SECRET', outside.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 2. Destination swapped to directory right after get_mastering_report
            dest2 = root / 'late_dir.wav'
            dest2.write_bytes(b'prior')

            def swap_dest_to_dir(*args, **kwargs):
                res = real_report(*args, **kwargs)
                dest2.unlink()
                dest2.mkdir()
                return res

            with patch.object(mastering, 'get_mastering_report', side_effect=swap_dest_to_dir):
                with self.assertRaisesRegex(ValueError, 'regular file'):
                    mastering.export_mastered_pcm(raw, dest2, settings, options)
            self.assertTrue(dest2.is_dir())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 3. Parent directory swapped right after staged fsync (before os.replace)
            sub_a = root / 'parent_a'
            sub_b = root / 'parent_b'
            sub_a.mkdir()
            sub_b.mkdir()
            dest3 = sub_a / 'out.wav'
            dest3.write_bytes(b'prior_parent_a')
            real_fsync_stage = mastering._fsync_staged_regular_file

            def swap_parent_after_fsync(*args, **kwargs):
                res = real_fsync_stage(*args, **kwargs)
                moved = root / 'parent_a_moved'
                sub_a.rename(moved)
                sub_b.rename(sub_a)
                return res

            with patch.object(mastering, '_fsync_staged_regular_file', side_effect=swap_parent_after_fsync):
                with self.assertRaisesRegex(ValueError, 'parent changed'):
                    mastering.export_mastered_pcm(raw, dest3, settings, options)
            self.assertFalse((sub_a / 'out.wav').exists())
            self.assertEqual(b'prior_parent_a', (root / 'parent_a_moved' / 'out.wav').read_bytes())

            # 4. Staged file mutated during verification (size/mtime changed)
            dest4 = root / 'staged_mut.wav'
            dest4.write_bytes(b'prior_staged_mut')

            def mutate_staged(staged_path, *args, **kwargs):
                res = real_report(staged_path, *args, **kwargs)
                with open(staged_path, 'ab') as handle:
                    handle.write(b'TAMPERED')
                return res

            with patch.object(mastering, 'get_mastering_report', side_effect=mutate_staged):
                with self.assertRaisesRegex(ValueError, 'staged output changed'):
                    mastering.export_mastered_pcm(raw, dest4, settings, options)
            self.assertEqual(b'prior_staged_mut', dest4.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 5. Staged file replaced with another inode during ffmpeg
            dest5 = root / 'staged_swap.wav'
            dest5.write_bytes(b'prior_staged_swap')
            real_ffmpeg = mastering.run_mastering_ffmpeg

            def swap_staged_during_ffmpeg(arguments, *args, **kwargs):
                res = real_ffmpeg(arguments, *args, **kwargs)
                if arguments[-1] != '-':
                    staged = Path(arguments[-1])
                    alt = staged.with_name('alt_inode.wav')
                    alt.write_bytes(staged.read_bytes())
                    os.replace(alt, staged)
                return res

            with patch.object(mastering, 'run_mastering_ffmpeg', side_effect=swap_staged_during_ffmpeg):
                with self.assertRaisesRegex(ValueError, 'staged output changed'):
                    mastering.export_mastered_pcm(raw, dest5, settings, options)
            self.assertEqual(b'prior_staged_swap', dest5.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

    def test_compatible_with_windows_st_ino_zero_drives_and_rejects_dev_or_mixed_swaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            output = root / 'win_zero_ino.wav'
            output.write_bytes(b'prior_win')
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}

            real_lstat = os.lstat
            real_fstat = os.fstat
            real_fsync = os.fsync
            root_resolved_str = str(root.resolve())
            fsync_calls = []

            def zero_ino_lstat(path):
                return _stat_copy(real_lstat(path), st_dev=42, st_ino=0, st_file_attributes=32)

            def zero_ino_fstat(fd):
                return _stat_copy(real_fstat(fd), st_dev=42, st_ino=0, st_file_attributes=32)

            def record_fsync(fd):
                fsync_calls.append(fd)
                return real_fsync(fd)

            with patch.object(mastering, '_open_pinned_parent_dir', return_value=None), \
                    patch.object(mastering, 'is_plain_path', return_value=True), \
                    patch.object(mastering, 'get_direct_spelling', side_effect=str), \
                    patch.object(mastering.os, 'lstat', side_effect=zero_ino_lstat), \
                    patch.object(mastering.os, 'fstat', side_effect=zero_ino_fstat), \
                    patch.object(mastering.os, 'fsync', side_effect=record_fsync):
                report = mastering.export_mastered_pcm(raw, output, settings, options)

            self.assertEqual(mastering.get_audio_sha256(output), report['sha256'])
            self.assertEqual(1, len(fsync_calls))
            self.assertEqual([], list(root.glob('.mastering-*')))

            # Cross-device swap with both st_ino == 0 must be refused!
            output2 = root / 'win_cross_dev.wav'
            output2.write_bytes(b'prior_cross_dev')
            parent_dev = {'value': 42}
            real_report = mastering.get_mastering_report

            def flip_parent_dev(*args, **kwargs):
                res = real_report(*args, **kwargs)
                parent_dev['value'] = 99
                return res

            def dev_lstat(path):
                info = real_lstat(path)
                dev = parent_dev['value'] if os.path.abspath(os.fspath(path)) == root_resolved_str else 42
                return _stat_copy(info, st_dev=dev, st_ino=0, st_file_attributes=32)

            with patch.object(mastering, '_open_pinned_parent_dir', return_value=None), \
                    patch.object(mastering, 'is_plain_path', return_value=True), \
                    patch.object(mastering, 'get_direct_spelling', side_effect=str), \
                    patch.object(mastering.os, 'lstat', side_effect=dev_lstat), \
                    patch.object(mastering.os, 'fstat', side_effect=zero_ino_fstat), \
                    patch.object(mastering, 'get_mastering_report', side_effect=flip_parent_dev):
                with self.assertRaisesRegex(ValueError, 'parent changed'):
                    mastering.export_mastered_pcm(raw, output2, settings, options)
            self.assertEqual(b'prior_cross_dev', output2.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # Mixed st_ino == 0 -> non-zero st_ino on same st_dev must be refused!
            output3 = root / 'win_mixed_ino.wav'
            output3.write_bytes(b'prior_mixed')
            parent_ino = {'value': 0}

            def flip_parent_ino(*args, **kwargs):
                res = real_report(*args, **kwargs)
                parent_ino['value'] = 777
                return res

            def mixed_lstat(path):
                info = real_lstat(path)
                ino = parent_ino['value'] if os.path.abspath(os.fspath(path)) == root_resolved_str else 0
                return _stat_copy(info, st_dev=42, st_ino=ino, st_file_attributes=32)

            with patch.object(mastering, '_open_pinned_parent_dir', return_value=None), \
                    patch.object(mastering, 'is_plain_path', return_value=True), \
                    patch.object(mastering, 'get_direct_spelling', side_effect=str), \
                    patch.object(mastering.os, 'lstat', side_effect=mixed_lstat), \
                    patch.object(mastering.os, 'fstat', side_effect=zero_ino_fstat), \
                    patch.object(mastering, 'get_mastering_report', side_effect=flip_parent_ino):
                with self.assertRaisesRegex(ValueError, 'parent changed'):
                    mastering.export_mastered_pcm(raw, output3, settings, options)
            self.assertEqual(b'prior_mixed', output3.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

    def test_handles_long_destination_filename_without_enametoolong(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            long_output = root / ('a' * 236 + '.wav')
            report = mastering.export_mastered_pcm(
                raw, long_output, _default_settings('wav'), {'loudness': -18, 'true_peak': -2}
            )
            self.assertTrue(long_output.is_file())
            self.assertEqual(mastering.get_audio_sha256(long_output), report['sha256'])
            self.assertEqual([], list(root.glob('.mastering-*')))


class DashPrefixedMediaPathTests(unittest.TestCase):
    def test_m4b_cover_handles_relative_dash_prefixed_paths_with_real_ffprobe_and_ffmpeg(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                wav = Path('source.wav')
                _write_tone_wav(wav)
                for name in ('-version', '-show_format', '-'):
                    _write_tone_wav(Path(name))
                    for candidate in (Path(name), Path('./' + name), name, name.encode('utf-8')):
                        with self.subTest(name=name, candidate=candidate):
                            identity = m4b_cover.ensure_m4b_output_cover(candidate, None)
                            self.assertGreater(identity['output_bytes'], 0)

                _, cover_sha = _write_m4b_with_cover(tmp, '-cover.m4b', wav)
                _, stdin_cover_sha = _write_m4b_with_cover(tmp, '-', wav)
                seen_cmds = []
                import media_process
                real_media_check = media_process.run_owned_media_check

                def spy_media_check(command, *args, **kwargs):
                    seen_cmds.append(list(command))
                    return real_media_check(command, *args, **kwargs)

                with patch.object(media_process, 'run_owned_media_check', side_effect=spy_media_check):
                    for candidate, sha in (
                        (Path('-cover.m4b'), cover_sha),
                        (Path('./-cover.m4b'), cover_sha),
                        ('-cover.m4b', cover_sha),
                        (Path('-'), stdin_cover_sha),
                        (Path('./-'), stdin_cover_sha),
                    ):
                        with self.subTest(cover_candidate=candidate):
                            seen_cmds.clear()
                            identity = m4b_cover.ensure_m4b_output_cover(candidate, sha)
                            self.assertGreater(identity['output_bytes'], 0)
                            self.assertEqual(2, len(seen_cmds))
                            expected_abs = os.path.abspath(os.fspath(candidate))
                            self.assertEqual(expected_abs, seen_cmds[0][-1])
                            self.assertEqual(expected_abs, seen_cmds[1][seen_cmds[1].index('-i') + 1])

                with self.assertRaisesRegex(m4b_cover.CoverValidationError, 'differs from approval'):
                    m4b_cover.ensure_m4b_output_cover(Path('./-cover.m4b'), '0' * 64)

                # Invalid paths fail cleanly
                for bad in ('', b'', 'bad\x00.m4b', None, 123):
                    with self.subTest(bad=bad), self.assertRaises(m4b_cover.CoverValidationError):
                        m4b_cover.ensure_m4b_output_cover(bad, None)

                # Symlink at dash-prefixed path is still refused (abspath does not follow symlinks)
                sym = Path('-symlink.wav')
                create_test_symlink_or_skip(sym, wav)
                with self.assertRaisesRegex(ValueError, 'regular private file'):
                    m4b_cover.ensure_m4b_output_cover(sym, None)
            finally:
                os.chdir(orig_cwd)

    def test_export_quality_handles_relative_dash_prefixed_paths_with_real_ffprobe_and_ffmpeg(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                plan = quality.get_export_quality_plan(4800, 24000, 1, format_name='wav')
                seen_cmds = []
                real_check = quality._run_owned_check

                def spy_quality_check(command, *args, **kwargs):
                    seen_cmds.append(list(command))
                    return real_check(command, *args, **kwargs)

                with patch.object(quality, '_run_owned_check', side_effect=spy_quality_check):
                    for name in ('-show_format', '-version', '-xerror.wav', '-'):
                        _write_tone_wav(Path(name), frames=4800)
                        for candidate in (Path(name), Path('./' + name), name):
                            with self.subTest(name=name, candidate=candidate):
                                seen_cmds.clear()
                                report = quality.validate_finished_export(candidate, plan)
                                self.assertEqual('verified', report['status'])
                                self.assertEqual(4800, report['decoded_frames'])
                                self.assertEqual(2, len(seen_cmds))
                                expected_abs = os.path.abspath(os.fspath(candidate))
                                self.assertEqual(expected_abs, seen_cmds[0][-1])
                                self.assertEqual(expected_abs, seen_cmds[1][seen_cmds[1].index('-i') + 1])

                for bad in ('', b'', 'bad\x00.wav', None, 123):
                    with self.subTest(bad=bad):
                        with self.assertRaisesRegex(ValueError, 'non-empty'):
                            quality._get_media_path(bad)
                        with self.assertRaisesRegex(quality.ExportQualityError, 'non-empty'):
                            quality.validate_finished_export(bad, plan)
            finally:
                os.chdir(orig_cwd)

    def _assert_dash_mastering_measurement_and_report(self, dash_name, options):
        dash_wav = Path(dash_name)
        _write_tone_wav(dash_wav, frames=24000)
        expected_abs = os.path.abspath(dash_name)
        caller_args = ['-i', Path('./' + dash_name)]
        caller_before = list(caller_args)
        seen_ffmpeg = []
        real_run_ff = mastering.run_mastering_ffmpeg

        def spy_run_ff(arguments, *args, **kwargs):
            seen_ffmpeg.append(list(arguments))
            return real_run_ff(arguments, *args, **kwargs)

        with patch.object(mastering, 'run_mastering_ffmpeg', side_effect=spy_run_ff):
            measured = mastering.get_loudness_measurements(caller_args, options)
        self.assertEqual(caller_before, caller_args)
        self.assertIn('input_i', measured)
        self.assertEqual(expected_abs, seen_ffmpeg[0][seen_ffmpeg[0].index('-i') + 1])

        fake_stderr = json.dumps({
            'input_i': '-18.0', 'input_tp': '-2.0', 'input_lra': '1.0',
            'input_thresh': '-28.0', 'target_offset': '0.0', 'normalization_type': 'linear',
        })
        seen_measure_args = []
        seen_sha_paths = []
        real_measure = mastering.get_loudness_measurements
        real_sha = mastering.get_audio_sha256

        def spy_measure(input_args, *args, **kwargs):
            seen_measure_args.append(list(input_args))
            return real_measure(input_args, *args, **kwargs)

        def spy_sha(path, *args, **kwargs):
            seen_sha_paths.append(path)
            return real_sha(path, *args, **kwargs)

        with patch.object(mastering, 'get_loudness_measurements', side_effect=spy_measure), \
                patch.object(mastering, 'get_audio_sha256', side_effect=spy_sha):
            report = mastering.get_mastering_report(Path('./' + dash_name), options, measured, fake_stderr)
        self.assertEqual(mastering.get_audio_sha256(dash_wav), report['sha256'])
        self.assertEqual(['-i', expected_abs], seen_measure_args[0])
        self.assertEqual([expected_abs], seen_sha_paths)

    def test_audio_mastering_handles_dash_prefixed_inputs_and_outputs_with_real_ffmpeg(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                raw = Path('-in.pcm')
                _write_tone_pcm(raw)
                options = {'loudness': -18, 'true_peak': -2}

                for fmt, out_arg in (
                    ('wav', Path('-bad.wav')),
                    ('wav', Path('./-dot-bad.wav')),
                    ('mp3', Path('./-bad.mp3')),
                ):
                    with self.subTest(fmt=fmt, out_arg=out_arg):
                        report = mastering.export_mastered_pcm(raw, out_arg, _default_settings(fmt), options)
                        self.assertTrue(out_arg.is_file())
                        self.assertEqual(mastering.get_audio_sha256(out_arg), report['sha256'])
                        self.assertIn(report['mode'], ('linear', 'dynamic'))
                        self.assertEqual([], list(Path('.').glob('.mastering-*')))

                # Direct get_loudness_measurements and get_mastering_report on dash-prefixed, '-i', and '-' files
                for dash_name in ('-i', '-'):
                    with self.subTest(dash_name=dash_name):
                        self._assert_dash_mastering_measurement_and_report(dash_name, options)
            finally:
                os.chdir(orig_cwd)

    def test_m4b_encode_handles_dash_prefixed_paths_and_rejects_malformed_commands(self):
        for bad_cmd in (
            [],
            (),
            ['ffmpeg'],
            'ffmpeg out.m4b',
            b'ffmpeg out.m4b',
            None,
            123,
            ['', 'out.m4b'],
            ['ffmpeg', ''],
            ['ffmpeg', b''],
            ['ffmpeg', 'bad\x00.m4b'],
            ['ffmpeg', None],
            [None, 'out.m4b'],
            ['ff\x00mpeg', 'out.m4b'],
        ):
            with self.subTest(bad_cmd=bad_cmd), self.assertRaises(ValueError):
                m4b_encode.encode_m4b(bad_cmd, 1.0)

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                _write_tone_wav(Path('-in.wav'), frames=24000)
                _write_tone_wav(Path('-i'), frames=24000)

                for inp_arg, out_arg in (
                    (Path('./-in.wav'), Path('./-bad.m4b')),
                    ('-i', '-out-from-i.m4b'),
                ):
                    with self.subTest(inp=inp_arg, out=out_arg):
                        cmd = ['ffmpeg', '-y', '-i', inp_arg, '-c:a', 'aac', '-f', 'mp4', out_arg]
                        cmd_before = list(cmd)
                        rc, stderr = m4b_encode.encode_m4b(cmd, 1.0)
                        self.assertEqual(cmd_before, cmd)
                        self.assertEqual(0, rc, stderr)
                        out_path = Path(out_arg)
                        self.assertTrue(out_path.is_file())
                        probe = json.loads(subprocess.check_output(
                            ['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name', '-of', 'json',
                             os.path.abspath(str(out_path))],
                            timeout=15,
                        ))
                        self.assertEqual('aac', probe['streams'][0]['codec_name'])
                        self.assertEqual([], list(Path('.').glob('.m4b-progress-*')))
            finally:
                os.chdir(orig_cwd)

    def test_normalization_preserves_valid_posix_and_windows_paths(self):
        helpers = (
            m4b_cover._get_media_path,
            quality._get_media_path,
            mastering._get_media_path,
            m4b_encode._get_media_path,
        )
        for helper in helpers:
            self.assertEqual('/abs/dir/-file.m4b', helper('/abs/dir/-file.m4b'))
            self.assertEqual('/abs/dir/-file.m4b', helper(Path('/abs/dir/-file.m4b')))
            normalized_dash = helper(Path('./-version'))
            self.assertTrue(os.path.isabs(normalized_dash))
            self.assertFalse(normalized_dash.startswith('-'))
            self.assertTrue(normalized_dash.endswith('-version'))

            with patch.object(os.path, 'abspath', side_effect=ntpath.abspath):
                for win_path in (
                    'C:\\exports\\-book.m4b',
                    '\\\\server\\share\\-book.m4b',
                    '\\\\?\\C:\\exports\\-book.m4b',
                ):
                    self.assertEqual(win_path, helper(win_path))
                win_rel = helper('.\\-version')
                self.assertFalse(win_rel.startswith('-'))
                self.assertTrue(win_rel.endswith('-version'))


if __name__ == '__main__':
    unittest.main()
