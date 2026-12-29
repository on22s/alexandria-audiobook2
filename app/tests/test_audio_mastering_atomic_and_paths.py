"""Regression tests for atomic mastering writes and dash-prefixed FFmpeg/FFprobe paths (#4185)."""
import errno
import hashlib
import json
import ntpath
import os
from pathlib import Path
import stat
import subprocess
import sys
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
from tests.descriptor_counts import get_descriptor_counts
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


def _export_once(root):
    root = Path(root)
    mastering.export_mastered_pcm(root / 'in.pcm', root / 'counted_ok.wav', _default_settings('wav'),
                                  {'loudness': -18, 'true_peak': -2})


def _refuse_one_export(root):
    root = Path(root)
    with patch.object(mastering, 'get_mastering_report', side_effect=ValueError('boom')):
        try:
            mastering.export_mastered_pcm(root / 'in.pcm', root / 'counted_fail.wav', _default_settings('wav'),
                                          {'loudness': -18, 'true_peak': -2})
        except ValueError as error:
            if str(error) == 'boom':
                return
            raise
    raise AssertionError('the damaged export was not refused')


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
                raw_path = Path(os.fspath(path))
                if not raw_path.is_absolute() and kwargs.get('dir_fd') is not None:
                    raw_path = root.resolve() / raw_path
                opened_paths[fd] = (raw_path, flags)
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

            def spy_replace(src, dst, **kwargs):
                src_path = Path(src)
                dst_path = Path(dst)
                if not src_path.is_absolute() and kwargs.get('src_dir_fd') is not None:
                    src_path = root.resolve() / src_path
                if not dst_path.is_absolute() and kwargs.get('dst_dir_fd') is not None:
                    dst_path = root.resolve() / dst_path
                events.append(('replace', src_path, dst_path))
                return real_replace(src, dst, **kwargs)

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

            # 4. Staged file mutated before report with size-only change (restored mtime, matching report sha256)
            # so staged_info.st_size != staged_encoded_info.st_size is independently caught (M15).
            dest4 = root / 'staged_mut.wav'
            dest4.write_bytes(b'prior_staged_mut')

            def mutate_staged(staged_path, *args, **kwargs):
                before_stat = os.lstat(staged_path)
                with open(staged_path, 'ab') as handle:
                    handle.write(b'TAMPERED')
                os.utime(staged_path, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
                return real_report(staged_path, *args, **kwargs)

            with patch.object(mastering, 'get_mastering_report', side_effect=mutate_staged):
                with self.assertRaisesRegex(ValueError, 'staged output changed during verification'):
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
            # Replacing the stage with a foreign inode must prevent finally from unlinking it.
            swapped_leftovers = list(root.glob('.mastering-*'))
            self.assertEqual(1, len(swapped_leftovers))
            swapped_leftovers[0].unlink()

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
            # On the non-dir_fd fallback, cleanup refuses to unlink inside a swapped parent.
            cross_dev_leftovers = list(root.glob('.mastering-*'))
            self.assertEqual(1, len(cross_dev_leftovers))
            cross_dev_leftovers[0].unlink()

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
            # On the non-dir_fd fallback, cleanup refuses to unlink inside a swapped parent.
            mixed_leftovers = list(root.glob('.mastering-*'))
            self.assertEqual(1, len(mixed_leftovers))
            mixed_leftovers[0].unlink()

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

    def test_finished_file_follows_umask_and_overwrite_keeps_its_mode(self):
        options = {'loudness': -18, 'true_peak': -2}
        if os.name == 'nt':
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                raw = root / 'in.pcm'
                _write_tone_pcm(raw)
                new_dest = root / 'new.wav'
                existing = root / 'existing.wav'
                existing.write_bytes(b'prior')
                rep_new = mastering.export_mastered_pcm(raw, new_dest, _default_settings('wav'), options)
                rep_old = mastering.export_mastered_pcm(raw, existing, _default_settings('wav'), options)
                self.assertEqual(mastering.get_audio_sha256(new_dest), rep_new['sha256'])
                self.assertEqual(mastering.get_audio_sha256(existing), rep_old['sha256'])
                self.assertEqual([], list(root.glob('.mastering-*')))
            return
        for umask, new_mode, old_mode in ((0o022, 0o644, 0o600), (0o027, 0o640, 0o664)):
            with self.subTest(umask=oct(umask)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                raw = root / 'in.pcm'
                _write_tone_pcm(raw)
                existing = root / 'existing.wav'
                existing.write_bytes(b'prior')
                os.chmod(existing, old_mode)
                previous = os.umask(umask)
                try:
                    mastering.export_mastered_pcm(raw, root / 'new.wav', _default_settings('wav'), options)
                    mastering.export_mastered_pcm(raw, existing, _default_settings('wav'), options)
                finally:
                    os.umask(previous)
                self.assertEqual(oct(new_mode), oct(stat.S_IMODE((root / 'new.wav').stat().st_mode)))
                self.assertEqual(oct(old_mode), oct(stat.S_IMODE(existing.stat().st_mode)))

        # Matching mode skips fchmod (covers filesystems like exFAT), and read-only 0444 is refused cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            same_mode_dest = root / 'same.wav'
            same_mode_dest.write_bytes(b'prior_same')
            os.chmod(same_mode_dest, 0o644)
            ro_dest = root / 'readonly.wav'
            ro_dest.write_bytes(b'prior_ro')
            os.chmod(ro_dest, 0o444)
            previous = os.umask(0o022)
            try:
                with patch.object(mastering.os, 'fchmod') as mock_fchmod:
                    mastering.export_mastered_pcm(raw, same_mode_dest, _default_settings('wav'), options)
                mock_fchmod.assert_not_called()
                if os.geteuid() != 0:
                    with self.assertRaises(RuntimeError):
                        mastering.export_mastered_pcm(raw, ro_dest, _default_settings('wav'), options)
                    self.assertEqual(b'prior_ro', ro_dest.read_bytes())
                    self.assertEqual('0o444', oct(stat.S_IMODE(ro_dest.stat().st_mode)))
                    self.assertEqual([], list(root.glob('.mastering-*')))
            finally:
                os.umask(previous)
                os.chmod(ro_dest, 0o644)

    def test_mastered_export_has_the_same_mode_as_an_unmastered_export(self):
        from pydub.generators import Sine
        from audio_export import export_audio_segment
        segment = Sine(440, sample_rate=24000).to_audio_segment(duration=1500).apply_gain(-20)
        for fmt in ('mp3', 'wav'):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                modes = {}
                previous = os.umask(0o022) if os.name != 'nt' else None
                try:
                    for name, mastered in (('plain', None), ('mastered', {'loudness': -18, 'true_peak': -2})):
                        output = Path(tmp) / f'{name}.{fmt}'
                        export_audio_segment(segment, output, fmt, lambda: False, mastering=mastered)
                        self.assertGreater(output.stat().st_size, 0)
                        modes[name] = oct(stat.S_IMODE(output.stat().st_mode))
                finally:
                    if previous is not None:
                        os.umask(previous)
                if os.name == 'nt':
                    self.assertEqual(modes['plain'], modes['mastered'])
                else:
                    self.assertEqual({'plain': '0o644', 'mastered': '0o644'}, modes)

    def test_staging_never_reuses_an_existing_name_and_fallback_keeps_extension(self):
        self.assertFalse(mastering._supports_dir_fd_ops(None))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Non-dir_fd fallback creates a sibling temp file with the requested format suffix.
            fb_path, fb_fd = mastering._create_staged_file(root, 'mp3', dir_fd=None)
            try:
                self.assertEqual(root.resolve(), fb_path.parent.resolve())
                self.assertTrue(fb_path.name.startswith('.mastering-'))
                self.assertTrue(fb_path.name.endswith('.mp3'))
            finally:
                os.close(fb_fd)
                fb_path.unlink()

            if not mastering._DIR_FD_OPS_SUPPORTED:
                return
            taken = root / '.mastering-taken.wav'
            taken.write_bytes(b'BYSTANDER')
            root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with patch.object(mastering.secrets, 'token_hex', side_effect=['taken', 'free']):
                    staged_path, staged_fd = mastering._create_staged_file(root, 'wav', dir_fd=root_fd)
                os.close(staged_fd)
                staged_path.unlink()
            finally:
                os.close(root_fd)
            self.assertEqual('.mastering-free.wav', staged_path.name)
            self.assertEqual(b'BYSTANDER', taken.read_bytes())

    def test_anchors_staging_replace_and_cleanup_to_pinned_parent_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}

            # Fallback unlink guard runs on every platform (including Windows without dir_fd).
            dest_fb = root / 'unlink_fb.wav'
            dest_fb.write_bytes(b'PRIOR_FB')
            bystander_fb = root / 'bystander_fb.wav'
            bystander_fb.write_bytes(b'BYSTANDER_FB')

            def swap_fb_then_interrupt(staged_path, *_args, **_kwargs):
                os.replace(bystander_fb, staged_path)
                raise KeyboardInterrupt('abort fb')

            with patch.object(mastering, '_open_pinned_parent_dir', return_value=None), \
                    patch.object(mastering, 'get_mastering_report', side_effect=swap_fb_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    mastering.export_mastered_pcm(raw, dest_fb, settings, options)
            self.assertEqual(b'PRIOR_FB', dest_fb.read_bytes())
            leftovers_fb = list(root.glob('.mastering-*'))
            self.assertEqual(1, len(leftovers_fb))
            self.assertEqual(b'BYSTANDER_FB', leftovers_fb[0].read_bytes())
            leftovers_fb[0].unlink()

            if sys.platform == 'linux':
                self.assertTrue(
                    mastering._supports_dir_fd_ops(0),
                    'Linux must activate dir_fd-anchored atomic mastering operations',
                )
            if (os.name == 'nt' or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW')
                    or not mastering._supports_dir_fd_ops(0)):
                return

            # 0. _create_staged_file and _fsync_staged_regular_file stay anchored to dir_fd
            # even when parent is renamed away immediately after opening dir_fd (R08, R14).
            dir_a = root / 'dirfd_a'
            dir_b = root / 'dirfd_b'
            dir_a.mkdir()
            dir_b.mkdir()
            dir_a_info = mastering._check_output_parent(dir_a)
            dir_a_fd = mastering._open_pinned_parent_dir(dir_a, dir_a_info)
            try:
                dir_a.rename(root / 'dirfd_a_moved')
                dir_b.rename(dir_a)
                staged_p, staged_f = mastering._create_staged_file(dir_a, 'wav', dir_fd=dir_a_fd)
                try:
                    os.write(staged_f, b'PINNED_STAGE_BYTES')
                    created_info = os.fstat(staged_f)
                finally:
                    os.close(staged_f)
                self.assertEqual([], list(dir_a.glob('.mastering-*')))
                self.assertTrue((root / 'dirfd_a_moved' / staged_p.name).is_file())
                synced_info = mastering._fsync_staged_regular_file(staged_p, created_info, dir_fd=dir_a_fd)
                self.assertEqual(created_info.st_ino, synced_info.st_ino)
                self.assertEqual(len(b'PINNED_STAGE_BYTES'), synced_info.st_size)
                mastering._unlink_staged_if_owned(staged_p, created_info, dir_a, dir_a_info, dir_fd=dir_a_fd)
                self.assertEqual([], list((root / 'dirfd_a_moved').glob('.mastering-*')))
            finally:
                os.close(dir_a_fd)

            # 1. Parent swapped immediately after _open_pinned_parent_dir:
            # pre-staging check refuses before creating any temp file or invoking ffmpeg.
            mk_a = root / 'mk_a'
            mk_b = root / 'mk_b'
            mk_a.mkdir()
            mk_b.mkdir()
            dest_mk = mk_a / 'out.wav'
            dest_mk.write_bytes(b'PRIOR_MK_A')
            real_pin = mastering._open_pinned_parent_dir

            def swap_after_pin(parent, parent_info):
                fd = real_pin(parent, parent_info)
                mk_a.rename(root / 'mk_a_moved')
                mk_b.rename(mk_a)
                return fd

            with patch.object(mastering, '_open_pinned_parent_dir', side_effect=swap_after_pin):
                with self.assertRaisesRegex(ValueError, 'parent changed'):
                    mastering.export_mastered_pcm(raw, dest_mk, settings, options)
            self.assertEqual([], list(mk_a.glob('.mastering-*')))
            self.assertEqual([], list((root / 'mk_a_moved').glob('.mastering-*')))
            self.assertEqual(b'PRIOR_MK_A', (root / 'mk_a_moved' / 'out.wav').read_bytes())

            # 1b. Parent swapped right after _create_staged_file (before ffmpeg writes):
            # pinned stage stays 0 bytes so encoding check refuses and cleans pinned stage.
            ff_a = root / 'ff_a'
            ff_b = root / 'ff_b'
            ff_a.mkdir()
            ff_b.mkdir()
            dest_ff = ff_a / 'out.wav'
            dest_ff.write_bytes(b'PRIOR_FF_A')
            real_create = mastering._create_staged_file

            def swap_after_create(parent, fmt, *, dir_fd=None):
                staged_p, staged_f = real_create(parent, fmt, dir_fd=dir_fd)
                ff_a.rename(root / 'ff_a_moved')
                ff_b.rename(ff_a)
                return staged_p, staged_f

            with patch.object(mastering, '_create_staged_file', side_effect=swap_after_create):
                with self.assertRaisesRegex(ValueError, 'staged output changed during encoding'):
                    mastering.export_mastered_pcm(raw, dest_ff, settings, options)
            self.assertEqual([], list((root / 'ff_a_moved').glob('.mastering-*')))
            self.assertEqual(b'PRIOR_FF_A', (root / 'ff_a_moved' / 'out.wav').read_bytes())

            # 2. Parent swapped right before os.replace with a matching decoy filename in B:
            # src_dir_fd/dst_dir_fd keeps replacement strictly inside pinned parent A.
            pr_a = root / 'pr_a'
            pr_b = root / 'pr_b'
            pr_a.mkdir()
            pr_b.mkdir()
            dest_pr = pr_a / 'out.wav'
            dest_pr.write_bytes(b'PRIOR_PR_A')
            swapped = {'done': False}
            real_replace = os.replace

            def swap_right_before_replace(src, dst, **kwargs):
                self.assertIsNotNone(kwargs.get('src_dir_fd'))
                self.assertEqual(kwargs.get('src_dir_fd'), kwargs.get('dst_dir_fd'))
                if not swapped['done']:
                    swapped['done'] = True
                    (pr_b / Path(src).name).write_bytes(b'B_DECOY')
                    pr_a.rename(root / 'pr_a_moved')
                    pr_b.rename(pr_a)
                return real_replace(src, dst, **kwargs)

            with patch.object(mastering.os, 'replace', side_effect=swap_right_before_replace):
                report = mastering.export_mastered_pcm(raw, dest_pr, settings, options)
            self.assertFalse((pr_a / 'out.wav').exists())
            moved_out = root / 'pr_a_moved' / 'out.wav'
            self.assertEqual(mastering.get_audio_sha256(moved_out), report['sha256'])

            # 3. Staged filename swapped with an unrelated file before failure cleanup:
            # finally must not unlink the bystander file.
            dest_unlink = root / 'unlink_guard.wav'
            dest_unlink.write_bytes(b'PRIOR_UNLINK')
            bystander = root / 'bystander.wav'
            bystander.write_bytes(b'BYSTANDER_DATA')

            def swap_stage_then_interrupt(staged_path, *_args, **_kwargs):
                os.replace(bystander, staged_path)
                raise KeyboardInterrupt('abort after swap')

            with patch.object(mastering, 'get_mastering_report', side_effect=swap_stage_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    mastering.export_mastered_pcm(raw, dest_unlink, settings, options)
            self.assertEqual(b'PRIOR_UNLINK', dest_unlink.read_bytes())
            leftovers = list(root.glob('.mastering-*'))
            self.assertEqual(1, len(leftovers))
            self.assertEqual(b'BYSTANDER_DATA', leftovers[0].read_bytes())
            leftovers[0].unlink()

    def test_guards_intermediate_sync_admission_and_fd_close_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}

            # Direct NUL-byte guard on mastering._get_media_path (I02)
            for bad_media in ('', b'', 'bad\x00.wav', b'bad\x00.wav', None):
                with self.subTest(bad_media=bad_media), self.assertRaisesRegex(ValueError, 'non-empty'):
                    mastering._get_media_path(bad_media)

            # _fsync_staged_regular_file rejects expected identity mismatch before open/fsync (I09)
            staged = root / 'staged.wav'
            staged.write_bytes(b'staged bytes')
            staged_stat = os.lstat(staged)
            wrong_expected = _stat_copy(staged_stat, st_ino=staged_stat.st_ino + 1)
            with patch.object(mastering.os, 'open') as mock_open, \
                    patch.object(mastering.os, 'fsync') as mock_fsync:
                with self.assertRaisesRegex(ValueError, 'not the expected regular file'):
                    mastering._fsync_staged_regular_file(staged, wrong_expected)
                mock_open.assert_not_called()
                mock_fsync.assert_not_called()

            # _fsync_staged_regular_file rejects fstat size mismatch and closes fd (I08)
            real_fstat = os.fstat
            real_close = os.close
            closed_fds = []

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            def size_mismatch_fstat(fd):
                info = real_fstat(fd)
                return _stat_copy(info, st_size=info.st_size + 1)

            with patch.object(mastering.os, 'fstat', side_effect=size_mismatch_fstat), \
                    patch.object(mastering.os, 'fsync') as mock_fsync, \
                    patch.object(mastering.os, 'close', side_effect=track_close):
                with self.assertRaisesRegex(ValueError, 'changed before sync'):
                    mastering._fsync_staged_regular_file(staged, staged_stat)
                mock_fsync.assert_not_called()
            self.assertEqual(1, len(closed_fds))

            # _open_pinned_parent_dir rejects fstat identity mismatch and closes fd (I10)
            if os.name != 'nt' and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW'):
                real_root_stat = os.lstat(root)
                wrong_parent_info = _stat_copy(real_root_stat, st_ino=real_root_stat.st_ino + 1)
                closed_fds.clear()
                with patch.object(mastering.os, 'close', side_effect=track_close):
                    with self.assertRaisesRegex(ValueError, 'parent changed during admission'):
                        mastering._open_pinned_parent_dir(root, wrong_parent_info)
                self.assertEqual(1, len(closed_fds))

                # parent_fd must always be closed on both success and failure (I18)
                pinned_fds = []
                closed_parent_fds = []
                real_pin = mastering._open_pinned_parent_dir

                def spy_pin(parent, parent_info):
                    fd = real_pin(parent, parent_info)
                    pinned_fds.append(fd)
                    return fd

                def spy_close_parent(fd):
                    if fd in pinned_fds:
                        closed_parent_fds.append(fd)
                    return real_close(fd)

                out_ok = root / 'fd_ok.wav'
                with patch.object(mastering, '_open_pinned_parent_dir', side_effect=spy_pin), \
                        patch.object(mastering.os, 'close', side_effect=spy_close_parent):
                    mastering.export_mastered_pcm(raw, out_ok, settings, options)
                self.assertEqual(1, len(pinned_fds))
                self.assertEqual(pinned_fds, closed_parent_fds)

                pinned_fds.clear()
                closed_parent_fds.clear()
                out_fail = root / 'fd_fail.wav'
                out_fail.write_bytes(b'prior_fd_fail')
                with patch.object(mastering, '_open_pinned_parent_dir', side_effect=spy_pin), \
                        patch.object(mastering.os, 'close', side_effect=spy_close_parent), \
                        patch.object(mastering, 'get_mastering_report', side_effect=ValueError('boom')):
                    with self.assertRaisesRegex(ValueError, 'boom'):
                        mastering.export_mastered_pcm(raw, out_fail, settings, options)
                self.assertEqual(1, len(pinned_fds))
                self.assertEqual(pinned_fds, closed_parent_fds)
                self.assertEqual(b'prior_fd_fail', out_fail.read_bytes())

                if sys.platform == 'linux':
                    before, exported, refused = get_descriptor_counts([_export_once, _refuse_one_export], root)
                    self.assertEqual((before, before), (exported, refused))

    def test_guards_late_plain_path_parent_fd_and_staged_stat_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / 'in.pcm'
            _write_tone_pcm(raw)
            settings = _default_settings('wav')
            options = {'loudness': -18, 'true_peak': -2}
            real_report = mastering.get_mastering_report
            real_stat_entry = mastering._stat_entry
            real_fstat = os.fstat

            # 1. Late is_plain_path flip right before publication (I11)
            dest_plain = root / 'late_plain.wav'
            dest_plain.write_bytes(b'prior_plain')
            with patch.object(mastering, 'is_plain_path', side_effect=[True, True, False]):
                with self.assertRaisesRegex(ValueError, 'direct regular file'):
                    mastering.export_mastered_pcm(raw, dest_plain, settings, options)
            self.assertEqual(b'prior_plain', dest_plain.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 2. Staged mtime-only mutation during get_mastering_report (I16)
            dest_mtime_verify = root / 'verify_mtime.wav'
            dest_mtime_verify.write_bytes(b'prior_verify_mtime')

            def bump_mtime_during_report(staged_path, *args, **kwargs):
                res = real_report(staged_path, *args, **kwargs)
                st = os.lstat(staged_path)
                os.utime(staged_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
                return res

            with patch.object(mastering, 'get_mastering_report', side_effect=bump_mtime_during_report):
                with self.assertRaisesRegex(ValueError, 'changed during verification'):
                    mastering.export_mastered_pcm(raw, dest_mtime_verify, settings, options)
            self.assertEqual(b'prior_verify_mtime', dest_mtime_verify.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 3. Late fstat(parent_fd) identity mismatch right before publication (I12)
            if os.name != 'nt' and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW'):
                dest_pfd = root / 'late_pfd.wav'
                dest_pfd.write_bytes(b'prior_pfd')
                parent_fd_box = {'fd': None}
                parent_fstat_calls = {'count': 0}
                real_pin = mastering._open_pinned_parent_dir

                def capture_pin(parent, parent_info):
                    fd = real_pin(parent, parent_info)
                    parent_fd_box['fd'] = fd
                    return fd

                def late_mismatch_fstat(fd):
                    info = real_fstat(fd)
                    if fd == parent_fd_box['fd']:
                        parent_fstat_calls['count'] += 1
                        if parent_fstat_calls['count'] == 1:
                            return _stat_copy(info, st_ino=info.st_ino + 1)
                    return info

                with patch.object(mastering, '_open_pinned_parent_dir', side_effect=capture_pin), \
                        patch.object(mastering.os, 'fstat', side_effect=late_mismatch_fstat):
                    with self.assertRaisesRegex(ValueError, 'parent changed before publication'):
                        mastering.export_mastered_pcm(raw, dest_pfd, settings, options)
                self.assertEqual(b'prior_pfd', dest_pfd.read_bytes())
                self.assertEqual([], list(root.glob('.mastering-*')))

            # 4. Pre-replace staged_now single-field mutations: mtime (I13), size (I14), inode (I15)
            for field, delta in (('st_mtime_ns', 1), ('st_size', 1), ('st_ino', 1)):
                with self.subTest(staged_now_field=field):
                    self._assert_staged_now_field_mutation_refused(
                        root, raw, settings, options, real_stat_entry, field, delta
                    )

            # 5. Same-size, same-mtime in-place byte tamper during get_mastering_report (Neon Low 1)
            dest_same_tick = root / 'same_tick.wav'
            dest_same_tick.write_bytes(b'prior_same_tick')

            def tamper_same_size_same_mtime(staged_path, *args, **kwargs):
                res = real_report(staged_path, *args, **kwargs)
                st = os.lstat(staged_path)
                data = bytearray(Path(staged_path).read_bytes())
                data[-16:] = bytes(b ^ 0xFF for b in data[-16:])
                with open(staged_path, 'r+b') as fh:
                    fh.seek(0)
                    fh.write(data)
                os.utime(staged_path, ns=(st.st_atime_ns, st.st_mtime_ns))
                return res

            with patch.object(mastering, 'get_mastering_report', side_effect=tamper_same_size_same_mtime):
                with self.assertRaisesRegex(ValueError, 'staged output changed during verification'):
                    mastering.export_mastered_pcm(raw, dest_same_tick, settings, options)
            self.assertEqual(b'prior_same_tick', dest_same_tick.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))

            # 6. Two-way parent swap A->B->A during get_mastering_report (Neon Low 1)
            # and early pinned destination check right after _open_pinned_parent_dir (N11).
            if (os.name != 'nt' and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW')
                    and mastering._DIR_FD_OPS_SUPPORTED):
                aba_a = root / 'aba_a'
                aba_b = root / 'aba_b'
                aba_a.mkdir()
                aba_b.mkdir()
                dest_aba = aba_a / 'out.wav'
                dest_aba.write_bytes(b'prior_aba')
                alt_wav = root / 'alt_tone.wav'
                _write_tone_wav(alt_wav, frames=24000)
                alt_bytes = alt_wav.read_bytes()

                def swap_aba_during_report(staged_path, *args, **kwargs):
                    (aba_b / Path(staged_path).name).write_bytes(alt_bytes)
                    moved = root / 'aba_a_moved'
                    aba_a.rename(moved)
                    aba_b.rename(aba_a)
                    try:
                        return real_report(staged_path, *args, **kwargs)
                    finally:
                        aba_a.rename(aba_b)
                        moved.rename(aba_a)

                with patch.object(mastering, 'get_mastering_report', side_effect=swap_aba_during_report):
                    with self.assertRaisesRegex(ValueError, 'staged output changed during verification'):
                        mastering.export_mastered_pcm(raw, dest_aba, settings, options)
                self.assertEqual(b'prior_aba', dest_aba.read_bytes())
                self.assertEqual([], list(aba_a.glob('.mastering-*')))

                dest_early_pin = root / 'early_pin.wav'
                dest_early_pin.write_bytes(b'prior_early')
                real_pin = mastering._open_pinned_parent_dir

                def swap_dest_to_dir_during_pin(parent, parent_info):
                    fd = real_pin(parent, parent_info)
                    dest_early_pin.unlink()
                    dest_early_pin.mkdir()
                    return fd

                with patch.object(mastering, '_open_pinned_parent_dir', side_effect=swap_dest_to_dir_during_pin), \
                        patch.object(mastering, 'get_loudness_measurements') as mock_measure:
                    with self.assertRaisesRegex(ValueError, 'regular file'):
                        mastering.export_mastered_pcm(raw, dest_early_pin, settings, options)
                    mock_measure.assert_not_called()

            # 7. Valid bytes output_path succeeds cleanly.
            bytes_out = root / 'bytes_out.wav'
            rep_bytes = mastering.export_mastered_pcm(raw, os.fsencode(bytes_out), settings, options)
            self.assertEqual(mastering.get_audio_sha256(bytes_out), rep_bytes['sha256'])
            self.assertEqual([], list(root.glob('.mastering-*')))

    def _assert_staged_now_field_mutation_refused(
        self, root, raw, settings, options, real_stat_entry, field, delta
    ):
        dest = root / f'staged_now_{field}.wav'
        prior = f'prior_{field}'.encode('ascii')
        dest.write_bytes(prior)
        staged_stat_calls = {'count': 0}

        def mutate_third_staged_stat(path, *, dir_fd=None):
            info = real_stat_entry(path, dir_fd=dir_fd)
            if path.name.startswith('.mastering-'):
                staged_stat_calls['count'] += 1
                # Call 1: after ffmpeg; call 2: inside _fsync_staged_regular_file; call 3: staged_now.
                if staged_stat_calls['count'] == 3:
                    return _stat_copy(info, **{field: getattr(info, field) + delta})
            return info

        with patch.object(mastering, '_stat_entry', side_effect=mutate_third_staged_stat):
            with self.assertRaisesRegex(ValueError, 'staged output changed before publication'):
                mastering.export_mastered_pcm(raw, dest, settings, options)
        self.assertEqual(prior, dest.read_bytes())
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
                expected_raw_abs = os.path.abspath('-in.pcm')
                options = {'loudness': -18, 'true_peak': -2}

                for fmt, out_arg in (
                    ('wav', Path('-bad.wav')),
                    ('wav', Path('./-dot-bad.wav')),
                    ('mp3', Path('./-bad.mp3')),
                ):
                    with self.subTest(fmt=fmt, out_arg=out_arg):
                        self._assert_export_mastered_dash_paths(raw, expected_raw_abs, out_arg, fmt, options)

                # Direct get_loudness_measurements and get_mastering_report on dash-prefixed, '-i', and '-' files
                for dash_name in ('-i', '-'):
                    with self.subTest(dash_name=dash_name):
                        self._assert_dash_mastering_measurement_and_report(dash_name, options)
            finally:
                os.chdir(orig_cwd)

    def _assert_export_mastered_dash_paths(self, raw, expected_raw_abs, out_arg, fmt, options):
        seen_ffmpeg = []
        real_run_ff = mastering.run_mastering_ffmpeg

        def spy_run_ff(arguments, *args, **kwargs):
            seen_ffmpeg.append(list(arguments))
            return real_run_ff(arguments, *args, **kwargs)

        with patch.object(mastering, 'run_mastering_ffmpeg', side_effect=spy_run_ff):
            report = mastering.export_mastered_pcm(raw, out_arg, _default_settings(fmt), options)
        self.assertTrue(out_arg.is_file())
        self.assertEqual(mastering.get_audio_sha256(out_arg), report['sha256'])
        self.assertIn(report['mode'], ('linear', 'dynamic'))
        self.assertEqual([], list(Path('.').glob('.mastering-*')))
        # Loudness pass (0) and encode pass (1) must both receive normalized absolute raw_path (I01).
        self.assertGreaterEqual(len(seen_ffmpeg), 2)
        for call_idx in (0, 1):
            in_arg = seen_ffmpeg[call_idx][seen_ffmpeg[call_idx].index('-i') + 1]
            self.assertTrue(os.path.isabs(in_arg))
            self.assertEqual(expected_raw_abs, in_arg)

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
            with self.subTest(bad_cmd=bad_cmd), \
                    patch.object(m4b_encode, 'create_export_staging') as mock_staging:
                with self.assertRaises(ValueError):
                    m4b_encode.encode_m4b(bad_cmd, 1.0)
                mock_staging.assert_not_called()
            if isinstance(bad_cmd, list) and len(bad_cmd) == 2 and bad_cmd[0] == 'ff\x00mpeg':
                with self.assertRaisesRegex(ValueError, 'executable'):
                    m4b_encode._normalize_encode_command(bad_cmd)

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

    def test_normalizes_bytes_dash_i_and_preserves_trailing_double_dash(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                _write_tone_wav(Path('-i'), frames=24000)
                expected_in = os.path.abspath('-i')
                norm_args = mastering._normalize_ffmpeg_input_args([b'-i', Path('./-i')])
                self.assertEqual(['-i', expected_in], norm_args)

                cmd_bi = ['ffmpeg', '-y', b'-i', Path('./-i'), '-c:a', 'aac', '-f', 'mp4', Path('./-bi.m4b')]
                prefix_bi, out_bi = m4b_encode._normalize_encode_command(cmd_bi)
                self.assertEqual(expected_in, prefix_bi[prefix_bi.index('-i') + 1])
                self.assertEqual(os.path.abspath('-bi.m4b'), out_bi)

                cmd_dd = ['ffmpeg', '-y', '-i', Path('./-i'), '-c:a', 'aac', '-f', 'mp4', '--', Path('./-dd.m4b')]
                rc, stderr = m4b_encode.encode_m4b(cmd_dd, 1.0)
                self.assertEqual(0, rc, stderr)
                self.assertTrue(Path('-dd.m4b').is_file())
                self.assertFalse(Path('-nostats').exists())
                self.assertFalse(Path('-progress').exists())

                # Bytes b'--' terminator, input literally named '--', and executable literally named '--'
                _write_tone_wav(Path('--'), frames=24000)
                captured_cmds = []

                class _DoneProc:
                    def poll(self):
                        return 0

                    def wait(self, timeout=None):
                        return 0

                def capture_start(cmd, **_kwargs):
                    captured_cmds.append(list(cmd))
                    return _DoneProc()

                with patch.object(m4b_encode, 'start_owned_subprocess', side_effect=capture_start):
                    m4b_encode.encode_m4b(
                        ['ffmpeg', '-y', '-i', Path('./-i'), b'--', Path('./-bytes-dd.m4b')], 1.0
                    )
                    m4b_encode.encode_m4b(
                        ['ffmpeg', '-y', '-i', Path('./--'), '-c:a', 'aac', Path('./-in-dd.m4b')], 1.0
                    )
                    m4b_encode.encode_m4b(['--', Path('./-exe-dd.m4b')], 1.0)
                    # '--' earlier than prefix[-1] (N15) and '--' at command[1].
                    m4b_encode.encode_m4b(
                        ['ffmpeg', '-y', '-i', Path('./-i'), '--', '-not-an-opt', Path('./-mid-dd.m4b')], 1.0
                    )
                    m4b_encode.encode_m4b(['ffmpeg', '--', Path('./-idx1-dd.m4b')], 1.0)

                # b'--': -nostats and -progress appear BEFORE b'--'
                self.assertLess(captured_cmds[0].index('-nostats'), captured_cmds[0].index(b'--'))
                self.assertLess(captured_cmds[0].index('-progress'), captured_cmds[0].index(b'--'))
                # -i '--' normalized to absolute path, not treated as option terminator
                self.assertEqual(os.path.abspath('--'), captured_cmds[1][captured_cmds[1].index('-i') + 1])
                self.assertEqual(os.path.abspath('-in-dd.m4b'), captured_cmds[1][-1])
                # Executable named '--' stays at cmd[0]
                self.assertEqual('--', captured_cmds[2][0])
                self.assertEqual('-nostats', captured_cmds[2][1])
                # '--' earlier than prefix[-1]: -nostats and -progress appear BEFORE '--' (N15)
                self.assertLess(captured_cmds[3].index('-nostats'), captured_cmds[3].index('--'))
                self.assertLess(captured_cmds[3].index('-progress'), captured_cmds[3].index('--'))
                # '--' at command[1]: -nostats and -progress appear BEFORE '--'
                self.assertLess(captured_cmds[4].index('-nostats'), captured_cmds[4].index('--'))
                self.assertLess(captured_cmds[4].index('-progress'), captured_cmds[4].index('--'))
                # Trailing '-i' at command[-2] must not swallow output path command[-1].
                prefix_trail, out_trail = m4b_encode._normalize_encode_command(
                    ['ffmpeg', '-y', '-i', Path('./-trail.m4b')]
                )
                self.assertEqual(['ffmpeg', '-y', '-i'], prefix_trail)
                self.assertEqual(os.path.abspath('-trail.m4b'), out_trail)
            finally:
                os.chdir(orig_cwd)


if __name__ == '__main__':
    unittest.main()
