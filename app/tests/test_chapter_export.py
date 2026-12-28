"""Chapter-by-chapter export: filenames from a template, chapters from the same
grouping the M4B uses, changed-only re-export, and the download routes."""
import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tests.export_quality_assertions import stable_chapter_evidence
from tests.export_staging_assertions import delivery_names
from tests.refactor_patch_helpers import patch_family
from tests.test_support import get_deep_json_array
import soundfile as sf
from fastapi import HTTPException
from tests.refactor_patch_helpers import get_editor_family, patch_family

sys.path.insert(0, str(Path(__file__).parent.parent))

import book_state_transaction
import ghislaine_book_exchange
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
from chapter_timing_cache import CACHE_FILENAME
from project import (CHAPTER_EXPORT_DIR, ProjectManager, build_chapter_filename,
                     build_chapter_filenames)
from routers import editor as editor_module

HAVE_FFMPEG = bool(shutil.which("ffmpeg"))


class FilenameTemplateTests(unittest.TestCase):
    def test_default_template_pads_and_adds_the_extension(self):
        self.assertEqual("03 - The Storm.mp3",
                         build_chapter_filename("{chapter_number} - {chapter_name}", 3, "The Storm", "mp3"))

    def test_every_field_and_padding_widths(self):
        t = "{series_name} {volume_number} {book_name} ch{chapter_number} {chapter_name}"
        self.assertEqual("seriesb 3 Volume Three ch012 Dawn.wav",
                         build_chapter_filename(t, 12, "Dawn", "wav", padding=3, book_name="Volume Three",
                                                series_name="seriesb", volume_number=3))
        self.assertEqual("7 - x.mp3", build_chapter_filename("{chapter_number} - {chapter_name}", 7, "x", "mp3", padding=0))

    def test_filesystem_hostile_titles_cannot_escape_or_break(self):
        name = build_chapter_filename("{chapter_name}", 1, '../../etc/passwd: "Part 1/2"?', "mp3")
        self.assertNotIn("/", name); self.assertNotIn("..", name.split(".mp3")[0][:2])
        self.assertTrue(name.endswith(".mp3"))

    def test_unknown_fields_and_empty_titles_still_yield_a_name(self):
        self.assertEqual("_nope_.mp3", build_chapter_filename("{nope}", 1, "x", "mp3"))
        self.assertEqual("chapter 4.mp3", build_chapter_filename("{chapter_name}", 4, "   ", "mp3"))
        self.assertEqual("02 - chapter 2.mp3", build_chapter_filename("", 2, "", "mp3"))
        self.assertTrue(build_chapter_filename("???", 2, "", "mp3").endswith(".mp3"))

    def test_tokens_inside_inserted_values_are_not_re_expanded(self):
        # Only the template's own tokens are expanded, in one pass. A known
        # token that is literal data inside a chapter/book/series name must
        # stay literal (braces sanitized to underscores) rather than being
        # replaced by that field's value in a later substitution pass.
        cases = [
            ("{chapter_number} - {chapter_name}", 1, "The {book_name} War", "mp3",
             {"book_name": "Emberfall"}, "01 - The _book_name_ War.mp3"),
            ("{book_name} {chapter_number}", 2, "x", "wav",
             {"book_name": "Tales of {series_name}", "series_name": "Z"},
             "Tales of _series_name_ 02.wav"),
            ("{series_name} {volume_number} {chapter_number}", 3, "x", "mp3",
             {"series_name": "The {volume_number}", "volume_number": 7},
             "The _volume_number_ 7 03.mp3"),
        ]
        for template, number, title, ext, kwargs, expected in cases:
            with self.subTest(template=template, expected=expected):
                self.assertEqual(expected, build_chapter_filename(
                    template, number, title, ext, **kwargs))

    def test_duplicate_names_are_rejected_before_an_export_can_overwrite_audio(self):
        groups = [("Chapter 1", 0, 0), ("Chapter 2", 1, 1)]
        with self.assertRaisesRegex(ValueError, "duplicate filenames"):
            build_chapter_filenames(groups, "{book_name}", "mp3", book_name="Novel")

    def test_case_only_name_collisions_are_rejected_for_portable_exports(self):
        groups = [("Part One", 0, 0), ("part one", 1, 1)]
        with self.assertRaisesRegex(ValueError, "duplicate filenames"):
            build_chapter_filenames(groups, "{chapter_name}", "wav")
        self.assertEqual(["01 - Part One.wav", "02 - part one.wav"],
                         build_chapter_filenames(groups, "{chapter_number} - {chapter_name}", "wav"))


def _tone(path, seconds, hz=220.0, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    sf.write(path, (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), rate)


class ChapterGroupingTests(unittest.TestCase):
    def test_short_dialogue_and_complete_narration_do_not_create_chapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            chunks = [{'speaker': speaker, 'text': text} for speaker, text in [
                ('NARRATOR', 'Chapter 1'), ('ALICE', 'Hello.'), ('ALICE', 'Hello'),
                ('NARRATOR', 'It ended.'), ('NARRATOR', '“It ended.”'),
                ('NARRATOR', '終わった。'), ('NARRATOR', 'The Awakening'),
                ('ALICE', 'Goodbye!'), ('NARRATOR', 'Chapter 2')]]
            expected = [('Chapter 1', 0, 5), ('The Awakening', 6, 7), ('Chapter 2', 8, 8)]
            self.assertEqual(expected, manager._chapter_groups(chunks, False))
            timeline = [(chunk, bytes(1000), i * 1000) for i, chunk in enumerate(chunks)]
            self.assertEqual([('Chapter 1', 0, 6000), ('The Awakening', 6000, 8000),
                              ('Chapter 2', 8000, 9000)],
                             manager._build_m4b_chapters(timeline, False))

    def test_keyword_dialogue_and_sentences_stay_inside_real_chapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            chunks = [{'speaker': speaker, 'text': text} for speaker, text in [
                ('NARRATOR', 'Chapter 1'), ('ALICE', 'Book me a room.'),
                ('ALICE', 'Chapter two'), ('NARRATOR', 'Part of her wanted to leave.'),
                ('NARRATOR', 'Book me a room!'), ('NARRATOR', '"Section one"'),
                ('NARRATOR', 'Chapter 2')]]
            expected = [('Chapter 1', 0, 5), ('Chapter 2', 6, 6)]
            self.assertEqual(expected, manager._chapter_groups(chunks, False))
            timeline = [(chunk, bytes(1000), i * 1000) for i, chunk in enumerate(chunks)]
            self.assertEqual([('Chapter 1', 0, 6000), ('Chapter 2', 6000, 7000)],
                             manager._build_m4b_chapters(timeline, False))

    def test_long_keyword_heading_is_preserved_but_long_keyword_sentence_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            title = 'Chapter 1: ' + 'A very long descriptive title ' * 3
            chunks = [{'speaker': 'NARRATOR', 'text': title},
                      {'speaker': 'NARRATOR', 'text': 'Part of the story ' * 6 + 'ended.'},
                      {'speaker': 'ALICE', 'text': 'Book ' + 'a long request ' * 7},
                      {'speaker': 'NARRATOR', 'text': 'Chapter 2'}]
            self.assertEqual([(title.strip(), 0, 2), ('Chapter 2', 3, 3)],
                             manager._chapter_groups(chunks, False))

    def test_punctuated_numbered_headings_preserve_m4b_and_export_audio_boundaries(self):
        for labels in (('Chapter 1.', 'Chapter 2.'), ('Chapter I.', 'Chapter II.')):
            with self.subTest(labels=labels), tempfile.TemporaryDirectory() as tmp:
                manager = ProjectManager(tmp)
                Path(manager.voicelines_dir).mkdir(exist_ok=True)
                chunks = [{'index': i, 'speaker': speaker, 'text': text,
                           'audio_path': f'voicelines/c{i}.wav'}
                          for i, (speaker, text) in enumerate([
                              ('NARRATOR', labels[0]), ('ALICE', 'First scene.'),
                              ('NARRATOR', labels[1]), ('ALICE', 'Second scene.')])]
                samples = []
                for i, chunk in enumerate(chunks):
                    pcm = np.full(2400, 1000 * (i + 1), dtype=np.int16)
                    sf.write(Path(tmp, chunk['audio_path']), pcm, 24000, subtype='PCM_16')
                    samples.append(pcm)
                expected = [(labels[0], 0, 1), (labels[1], 2, 3)]
                self.assertEqual(expected, manager._chapter_groups(chunks, False))
                with patch.object(manager, 'load_chunks', return_value=chunks), \
                     patch.object(manager, '_load_pause_defaults', return_value=(0, 0)):
                    pairs, skipped = manager._load_chunks_with_audio()
                    self.assertEqual(0, skipped)
                    timeline = [(chunk, segment, i * 100) for i, (chunk, segment) in enumerate(pairs)]
                    self.assertEqual([(labels[0], 0, 200), (labels[1], 200, 400)],
                                     manager._build_m4b_chapters(timeline, False))
                    ok, message = manager.export_chapters(fmt='wav')
                    self.assertTrue(ok, message)
                output = Path(tmp, CHAPTER_EXPORT_DIR)
                manifest = json.loads((output / 'manifest.json').read_text())
                self.assertEqual([[0, 1], [2, 3]], [row['chunks'] for row in manifest['chapters']])
                self.assertEqual(2, len(list(output.glob('*.wav'))))
                for index, row in enumerate(manifest['chapters']):
                    actual, rate = sf.read(output / row['file'], dtype='int16')
                    self.assertEqual(24000, rate)
                    np.testing.assert_array_equal(np.concatenate(samples[index * 2:index * 2 + 2]), actual)

    def test_no_heading_is_one_chapter_and_explicit_per_chunk_is_preserved(self):
        # No headings: one chapter, not one per line (#1921); per-chunk on request.
        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            chunks = [{'speaker': 'ALICE', 'text': 'Hello.'},
                      {'speaker': 'NARRATOR', 'text': 'It ended.'}]
            self.assertEqual([('Chapter 1', 0, 1)], manager._chapter_groups(chunks, False))
            self.assertEqual([('[ALICE] Hello.', 0, 0), ('[NARRATOR] It ended.', 1, 1)],
                             manager._chapter_groups(chunks, True))


def _project(tmp):
    """A heading, two lines, a second heading, a line. Narration lines are
    over 80 chars because the (pre-existing) heading rule treats any shorter
    unquoted line as a heading."""
    pm = ProjectManager(tmp)
    os.makedirs(pm.voicelines_dir, exist_ok=True)
    chunks = []
    for i, (speaker, text) in enumerate([("NARRATOR", "Chapter 1"), ("NARRATOR", "It began at night, as these things do, with the lamps guttering and the long road out of town empty of anyone."),
                                          ("MIA", "\"Are you awake?\" she asked, twice."), ("NARRATOR", "Chapter 2"),
                                          ("NARRATOR", "Morning came late and grey over the valley road, and nobody in the house had slept enough to say so.")]):
        rel = os.path.join("voicelines", f"c{i}.wav")
        _tone(os.path.join(tmp, rel), 0.4 + 0.1 * i, hz=200 + 40 * i)
        chunks.append({"index": i, "speaker": speaker, "text": text, "audio_path": rel})
    return pm, chunks


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg needed for mp3 export")
class ExportChaptersTests(unittest.TestCase):
    def test_suggested_gap_reexports_existing_takes_and_recovers_after_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, rows = _project(tmp)
            heading = rows[0]
            rows = rows[1:4]
            for index, (row, speaker, text) in enumerate(zip(rows,
                    ['Anna', 'NARRATOR', 'Anna'],
                    ['I will go,', 'Anna said, looking out at the long road while the rain kept falling beyond the open window,', 'when the rain stops.'])):
                row.update(id=index + 1, uid=f'gap-{index}', speaker=speaker, text=text,
                           instruct='', take=2, status='done')
            heading.update(id=0, uid='heading', take=2, instruct='', status='done')
            rows.insert(0, heading)
            pm.save_chunks(rows)
            sources = {row['audio_path']:Path(tmp, row['audio_path']).read_bytes() for row in rows}
            self.assertTrue(pm.export_chapters(fmt='wav')[0])
            out = Path(tmp, CHAPTER_EXPORT_DIR)
            before = {name:(out / name).read_bytes() for name in delivery_names(self, out)}
            before_frames = sum(sf.info(out / name).frames for name in before if name.endswith('.wav'))
            proposal = pm.get_gap_suggestion(1)
            pm.apply_gap_suggestion(1, 'gap-0', proposal['revision'])
            self.assertEqual((False, 'Export cancelled'),
                             pm.export_chapters(fmt='wav', changed_only=True, cancel_check=lambda:True))
            self.assertEqual(before, {name:(out / name).read_bytes() for name in delivery_names(self, out)})
            self.assertTrue(ProjectManager(tmp).export_chapters(fmt='wav', changed_only=True)[0])
            after = {name:(out / name).read_bytes() for name in delivery_names(self, out)}
            self.assertNotEqual(before, after)
            after_frames = sum(sf.info(out / name).frames for name in after if name.endswith('.wav'))
            self.assertLess(after_frames, before_frames)
            for name, contents in sources.items():
                self.assertEqual(contents, Path(tmp, name).read_bytes())
            expected = pm.load_chunks()
            for row in expected:
                self.assertEqual(('done', 2, ''), (row['status'], row['take'], row['instruct']))

    def test_cancel_during_publication_restores_old_files_or_removes_new_files(self):
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as tmp:
                pm, chunks = _project(tmp)
                out = Path(tmp, CHAPTER_EXPORT_DIR)
                cancelled = False
                with patch.object(pm, 'load_chunks', return_value=chunks):
                    if existing:
                        self.assertTrue(pm.export_chapters(fmt='wav')[0])
                    before = {name: (out / name).read_bytes() for name in delivery_names(self, out)} if existing else {}
                    _tone(str(Path(tmp, 'voicelines', 'c0.wav')), 0.9, hz=700)
                    move = ghislaine_book_exchange._move
                    def cancel_after_first_publication(src, dst, **kwargs):
                        nonlocal cancelled
                        result = move(src, dst, **kwargs)
                        if Path(dst).parent == out and Path(dst).suffix == '.wav':
                            cancelled = True
                        return result
                    with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, book_state_transaction), '_move',
                                      side_effect=cancel_after_first_publication):
                        result = pm.export_chapters(fmt='wav', cancel_check=lambda: cancelled)
                    self.assertEqual((False, 'Export cancelled'), result)
                    self.assertEqual(set(before), delivery_names(self, out))
                    for name, contents in before.items():
                        self.assertTrue(contents == (out / name).read_bytes(), name)

    def test_cancel_with_incomplete_rollback_reports_pending_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            out = Path(tmp, CHAPTER_EXPORT_DIR)
            cancelled = False
            with patch.object(pm, 'load_chunks', return_value=chunks):
                self.assertTrue(pm.export_chapters(fmt='wav')[0])
                _tone(str(Path(tmp, 'voicelines', 'c0.wav')), 0.9, hz=700)
                move = ghislaine_book_exchange._move

                def cancel_after_first_publication(src, dst, **kwargs):
                    nonlocal cancelled
                    result = move(src, dst, **kwargs)
                    if Path(dst).parent == out and Path(dst).suffix == '.wav':
                        cancelled = True
                    return result

                import geese_export_journals
                import project_scope_exports
                with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, book_state_transaction), '_move',
                                  side_effect=cancel_after_first_publication), \
                        patch_family((geese_export_journals, project_scope_exports),
                                     'recover_failed_export_set', return_value=False):
                    success, message = pm.export_chapters(
                        fmt='wav', cancel_check=lambda: cancelled)
            self.assertFalse(success)
            self.assertIn('Export rollback is pending recovery', message)
            self.assertNotEqual('Export cancelled', message)

    def test_failed_rollback_preserves_backups_and_reports_their_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            out = Path(tmp, CHAPTER_EXPORT_DIR)
            with patch.object(pm, 'load_chunks', return_value=chunks):
                self.assertTrue(pm.export_chapters(fmt='wav')[0])
                old = (out / '01 - Chapter 1.wav').read_bytes()
                old_manifest = (out / 'manifest.json').read_bytes()
                _tone(str(Path(tmp, 'voicelines', 'c0.wav')), 0.9, hz=700)
                move = ghislaine_book_exchange._move
                def refuse_publish_and_restore(src, dst, **kwargs):
                    target = Path(dst)
                    if target.parent == out and (target.name == '02 - Chapter 2.wav'
                            or Path(src).parent.name == 'old'):
                        raise OSError('synthetic publish/restore failure')
                    return move(src, dst, **kwargs)
                with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, book_state_transaction), '_move', side_effect=refuse_publish_and_restore):
                    with self.assertRaisesRegex(RuntimeError, 'recovery files kept at') as error:
                        pm.export_chapters(fmt='wav')
                staging = (list(out.glob('.chapter-export-*'))
                           + list(out.glob('.aa2-export-retirement/*/stage')))
                self.assertEqual(1, len(staging))
                self.assertIn(str(staging[0]), str(error.exception))
                self.assertTrue(old == (staging[0] / 'old' / '01 - Chapter 1.wav').read_bytes())
                self.assertTrue(old_manifest == (out / 'manifest.json').read_bytes())

    def test_failed_selected_export_keeps_previous_audio_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as snapshot:
            pm, chunks = _project(tmp)
            out = Path(tmp, CHAPTER_EXPORT_DIR)
            source = Path(tmp, 'voicelines', 'c0.wav')
            with patch.object(pm, 'load_chunks', return_value=chunks):
                self.assertTrue(pm.export_chapters(fmt='wav')[0])
            shutil.copytree(out, snapshot, dirs_exist_ok=True)
            cache = Path(tmp, CACHE_FILENAME)
            baseline_cache = cache.read_bytes() if cache.exists() else None
            before = {path.name: path.read_bytes() for path in out.iterdir()
                      if path.is_file() and path.suffix in ('.wav', '.json')}
            names = [row['file'] for row in json.loads(before['manifest.json'])['chapters']]
            for boundary in ('encode', 'publish', 'manifest'):
                with self.subTest(boundary=boundary):
                    shutil.rmtree(out)
                    shutil.copytree(snapshot, out)
                    if baseline_cache is None:
                        cache.unlink(missing_ok=True)
                    else:
                        cache.write_bytes(baseline_cache)
                    _tone(str(source), 0.9, hz=700)
                    from project import _export_audio_segment
                    move = ghislaine_book_exchange._move
                    def fail_encode(segment, path, fmt, **kwargs):
                        if boundary == 'encode' and Path(path).name == names[1]:
                            raise OSError('synthetic encode failure')
                        return _export_audio_segment(segment, path, fmt, **kwargs)
                    def fail_publish(src, dst, **kwargs):
                        target = Path(dst)
                        if target.parent == out and ((boundary == 'publish' and target.name == names[1])
                                or (boundary == 'manifest' and target.name == 'manifest.json')):
                            # Only reject publication, allowing restoration of old files.
                            if Path(src).parent.name != 'old':
                                raise OSError('synthetic publication failure')
                        return move(src, dst, **kwargs)
                    with patch.object(pm, 'load_chunks', return_value=chunks), \
                            patch('project._export_audio_segment', side_effect=fail_encode), \
                            patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, book_state_transaction), '_move', side_effect=fail_publish):
                        with self.assertRaises(OSError):
                            pm.export_chapters(fmt='wav')
                    for name, contents in before.items():
                        self.assertTrue(contents == (out / name).read_bytes(), name)
                    self.assertEqual(set(before), delivery_names(self, out))
                    with patch.object(pm, 'load_chunks', return_value=chunks):
                        ok, message = pm.export_chapters(fmt='wav')
                    self.assertTrue(ok, message)
                    self.assertNotEqual(before[names[0]], (out / names[0]).read_bytes())
                    manifest = json.loads((out / 'manifest.json').read_text())
                    self.assertEqual(2, len(manifest['chapters']))
                    for row in manifest['chapters']:
                        path = out / row['file']
                        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                         row['output_sha256'])
                        info = sf.info(str(path))
                        self.assertEqual(path.stat().st_size, row['output_bytes'])
                        self.assertAlmostEqual(info.frames / info.samplerate * 1000,
                                               row['duration_ms'], places=3)

    def test_same_size_subsecond_audio_replacement_rebuilds_changed_chapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            source = Path(tmp, "voicelines", "c4.wav")
            first_ns = 1700000000100000000
            os.utime(source, ns=(first_ns, first_ns))
            before_stat = source.stat()
            out = Path(tmp, CHAPTER_EXPORT_DIR)
            with patch.object(pm, "load_chunks", return_value=chunks):
                ok, msg = pm.export_chapters(fmt="wav")
                self.assertTrue(ok, msg)
                first_chapter = (out / "01 - Chapter 1.wav").read_bytes()
                old_second = (out / "02 - Chapter 2.wav").read_bytes()
                old_manifest = json.loads((out / "manifest.json").read_text())
                _tone(str(source), 0.8, hz=550)
                second_ns = first_ns + 100000000
                os.utime(source, ns=(second_ns, second_ns))
                after_stat = source.stat()
                self.assertEqual(before_stat.st_size, after_stat.st_size)
                self.assertEqual(int(before_stat.st_mtime), int(after_stat.st_mtime))
                self.assertNotEqual(before_stat.st_mtime_ns, after_stat.st_mtime_ns)
                ok, msg = pm.export_chapters(fmt="wav", changed_only=True)
                self.assertTrue(ok, msg)
                self.assertIn("1 chapter file(s) written, 1 unchanged and kept", msg)
                self.assertEqual(first_chapter, (out / "01 - Chapter 1.wav").read_bytes())
                new_second = (out / "02 - Chapter 2.wav").read_bytes()
                self.assertNotEqual(old_second, new_second)
                new_manifest = json.loads((out / "manifest.json").read_text())
                self.assertNotEqual(old_manifest["chapters"][1]["fingerprint"],
                                    new_manifest["chapters"][1]["fingerprint"])
                ok, msg = pm.export_chapters(fmt="wav", changed_only=True)
                self.assertTrue(ok, msg)
                self.assertIn("0 chapter file(s) written, 2 unchanged and kept", msg)
                self.assertEqual(new_second, (out / "02 - Chapter 2.wav").read_bytes())

    def test_changed_pause_defaults_rebuild_actual_audio_and_then_reuse_it(self):
        for field in ("pause_between_speakers_ms", "pause_same_speaker_ms"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                pm, chunks = _project(tmp)
                pm.config_path = os.path.join(tmp, "config.json")
                settings = {"pause_between_speakers_ms": 300, "pause_same_speaker_ms": 100}
                Path(pm.config_path).write_text(json.dumps({"tts": settings}))
                out = Path(tmp, CHAPTER_EXPORT_DIR)
                with patch.object(pm, "load_chunks", return_value=chunks):
                    ok, msg = pm.export_chapters(fmt="wav")
                    self.assertTrue(ok, msg)
                    original = sf.info(str(out / "01 - Chapter 1.wav")).duration
                    old_manifest = json.loads((out / "manifest.json").read_text())
                    settings[field] += 400
                    Path(pm.config_path).write_text(json.dumps({"tts": settings}))
                    ok, msg = pm.export_chapters(fmt="wav", changed_only=True)
                    self.assertTrue(ok, msg)
                    current = sf.info(str(out / "01 - Chapter 1.wav")).duration
                    self.assertAlmostEqual(0.4, current - original, places=3)
                    new_manifest = json.loads((out / "manifest.json").read_text())
                    self.assertNotEqual(old_manifest["chapters"][0]["fingerprint"],
                                        new_manifest["chapters"][0]["fingerprint"])
                    ok, msg = pm.export_chapters(fmt="wav", changed_only=True)
                    self.assertTrue(ok, msg)
                    self.assertIn("0 chapter file(s) written, 2 unchanged and kept", msg)

    def test_grouping_matches_the_m4b_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            groups = pm._chapter_groups(chunks, per_chunk_chapters=False)
            self.assertEqual([("Chapter 1", 0, 2), ("Chapter 2", 3, 4)], groups)
            with patch.object(pm, "load_chunks", return_value=chunks):
                loaded, _ = pm._load_chunks_with_audio()
            from tts import compute_timeline
            timeline = compute_timeline(loaded, 500, 200)
            m4b = pm._build_m4b_chapters(timeline, per_chunk_chapters=False)
            self.assertEqual(["Chapter 1", "Chapter 2"], [c[0] for c in m4b])
            self.assertEqual(timeline[3][2], m4b[1][1], "chapter 2 starts where its heading chunk starts")

    def test_writes_one_file_per_chapter_with_a_manifest_and_reuses_unchanged_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            with patch.object(pm, "load_chunks", return_value=chunks):
                ok, msg = pm.export_chapters(fmt="wav", book_name="Test Book",
                                             template="{book_name} {chapter_number} {chapter_name}")
                self.assertTrue(ok, msg); self.assertIn("2 chapter file(s) written", msg)
                out = os.path.join(tmp, CHAPTER_EXPORT_DIR)
                self.assertEqual(sorted(["Test Book 01 Chapter 1.wav", "Test Book 02 Chapter 2.wav", "manifest.json"]),
                                 sorted(delivery_names(self, out)))
                info = sf.info(os.path.join(out, "Test Book 02 Chapter 2.wav"))
                self.assertGreater(info.frames / info.samplerate, 1.0)   # 0.7 s + 0.8 s of audio + a pause
                with open(os.path.join(out, "manifest.json")) as handle:
                    manifest = json.load(handle)
                self.assertEqual([1, 2], [r["number"] for r in manifest["chapters"]])
                # Second export with nothing changed: nothing rewritten.
                ok, msg = pm.export_chapters(fmt="wav", book_name="Test Book",
                                             template="{book_name} {chapter_number} {chapter_name}", changed_only=True)
                self.assertIn("0 chapter file(s) written, 2 unchanged and kept", msg)
                # Re-render chunk 4 (chapter 2's audio changes): only chapter 2 is rewritten.
                _tone(os.path.join(tmp, "voicelines", "c4.wav"), 1.5, hz=330)
                os.utime(os.path.join(tmp, "voicelines", "c4.wav"), (0, 10 ** 9))
                original = pm._load_chunks_with_audio
                loaded_groups = []
                def record_load(*args, **kwargs):
                    loaded_groups.append(kwargs.get("chunks"))
                    return original(*args, **kwargs)
                with patch.object(pm, "_load_chunks_with_audio", side_effect=record_load):
                    ok, msg = pm.export_chapters(fmt="wav", book_name="Test Book",
                                                 template="{book_name} {chapter_number} {chapter_name}",
                                                 changed_only=True)
                self.assertTrue(ok, msg)
                self.assertEqual([2], [len(group) for group in loaded_groups])
                self.assertEqual([chunks[3:5]], loaded_groups)
                self.assertIn("1 chapter file(s) written, 1 unchanged and kept", msg)

    def test_subset_and_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            with patch.object(pm, "load_chunks", return_value=chunks):
                ok, msg = pm.export_chapters(fmt="wav", chapters=[1])
                self.assertTrue(ok); self.assertIn("1 chapter file(s) written", msg)
                self.assertEqual(["02 - Chapter 2.wav", "manifest.json"], sorted(delivery_names(self, Path(tmp, CHAPTER_EXPORT_DIR))))
                ok, msg = pm.export_chapters(fmt="wav", cancel_check=lambda: True)
                self.assertEqual((False, "Export cancelled"), (ok, msg))

    def test_preview_matches_export_names_and_drops_missing_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            with patch.object(pm, "load_chunks", return_value=chunks):
                names = [r["file"] for r in pm.preview_chapter_filenames(fmt="mp3")]
                self.assertEqual(["01 - Chapter 1.mp3", "02 - Chapter 2.mp3"], names)
                for chunk in chunks:
                    os.remove(os.path.join(tmp, chunk["audio_path"]))
                self.assertEqual([], pm.preview_chapter_filenames(fmt="mp3"))
                self.assertEqual((False, "No audio segments found"), pm.export_chapters())

    def test_unsupported_format_is_refused_before_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm = ProjectManager(tmp)
            with patch.object(pm, "load_chunks", side_effect=AssertionError("must not load")):
                self.assertEqual((False, "Unsupported format: ogg"), pm.export_chapters(fmt="ogg"))

    def test_duplicate_template_refuses_before_it_can_write_over_a_chapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm, chunks = _project(tmp)
            with patch.object(pm, "load_chunks", return_value=chunks):
                ok, message = pm.export_chapters(fmt="wav", template="{book_name}",
                                                  book_name="Novel")
            self.assertFalse(ok)
            self.assertIn("duplicate filenames", message)
            self.assertFalse(os.path.exists(os.path.join(tmp, CHAPTER_EXPORT_DIR)))


class RouteTests(unittest.TestCase):
    def test_export_can_require_every_speaker_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "script.json")
            voices = os.path.join(tmp, "voice_config.json")
            Path(script).write_text(json.dumps([{"speaker": "Hero"}, {"speaker": "NARRATOR"}]), encoding="utf-8")
            Path(voices).write_text(json.dumps({"Hero": {"ready": True}}), encoding="utf-8")
            with patch_family(get_editor_family(), "SCRIPT_PATH", script), \
                 patch_family(get_editor_family(), "DATA_DIR", tmp), \
                 patch_family(get_editor_family(), "_reserve_export_task") as reserve:
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(editor_module.export_chapters(
                        editor_module.ChapterExportRequest(require_ready=True),
                        editor_module.BackgroundTasks()))
            self.assertEqual(409, ctx.exception.status_code)
            self.assertIn("NARRATOR", ctx.exception.detail["speakers"])
            reserve.assert_not_called()

    def test_preview_rejects_the_same_invalid_padding_as_export(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(editor_module.preview_chapter_filenames(padding=7))
        self.assertEqual(400, ctx.exception.status_code)
        with self.assertRaises(Exception):
            editor_module.ChapterExportRequest(padding=7)

    def test_zip_404s_when_nothing_is_exported_and_serves_only_listed_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch_family(get_editor_family(), "DATA_DIR", tmp):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(editor_module.download_chapters_zip())
            self.assertEqual(404, ctx.exception.status_code)
            out = os.path.join(tmp, CHAPTER_EXPORT_DIR); os.makedirs(out)
            for n in ("a.mp3", "b.mp3", "stray.mp3"):
                with open(os.path.join(out, n), "wb") as handle:
                    handle.write(b"X" + n.encode())
            with open(os.path.join(out, "manifest.json"), "w") as handle:
                json.dump({"chapters": [{"index": 0, "file": "a.mp3"},
                                         {"index": 1, "file": "b.mp3"}]}, handle)
            resp = asyncio.run(editor_module.download_chapters_zip(names="b.mp3"))
            with zipfile.ZipFile(resp.path) as zf:
                self.assertEqual(["b.mp3"], zf.namelist())
            asyncio.run(resp.background())
            self.assertFalse(os.path.exists(resp.path))
            listed = asyncio.run(editor_module.list_chapter_exports())
            self.assertEqual([True, True], [r["exists"] for r in listed["chapters"]])
            with self.assertRaises(HTTPException):
                asyncio.run(editor_module.download_chapter("../manifest.json"))
            with self.assertRaises(HTTPException):
                asyncio.run(editor_module.download_chapter("stray.mp3".replace("stray", "missing")))




class DeferredExportCancelTests(unittest.TestCase):
    def run_export(self, chapter, cancel_before_start):
        import copy
        from contextlib import ExitStack
        from fastapi import BackgroundTasks
        from fastapi.testclient import TestClient
        from fastapi import FastAPI
        import core
        state = copy.deepcopy(core.process_state)
        for entry in state.values():
            entry["running"] = False
        key = "chapter_export" if chapter else "audio"
        state[key]["cancel"] = True
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            pm, chunks = _project(tmp)
            pm.save_chunks(chunks)
            pm.load_chunks()
            if not chapter:
                source=Path(tmp)/'source.txt'
                source.write_text(' '.join(row['text'] for row in chunks))
                (Path(tmp)/'state.json').write_text(json.dumps({'input_file_path':str(source)}))
                with editor_module.ensure_book_state(tmp):
                    pass
            output = Path(tmp, CHAPTER_EXPORT_DIR) if chapter else Path(tmp, "cloned_audiobook.mp3")
            if chapter:
                output.mkdir()
                (output / "previous.wav").write_bytes(b"previous chapter")
                (output / "manifest.json").write_text('{"chapters": []}')
            else:
                output.write_bytes(b"previous merged output")
            # Admission creates persistent lock files; include them in both
            # snapshots so the assertion still checks every payload byte.
            from script_selection_binding import require_published_selection
            require_published_selection(tmp)
            before = {str(path.relative_to(tmp)): path.read_bytes()
                      for path in Path(tmp).rglob("*") if path.is_file()}
            task_data = stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(patch.object(core, "DATA_DIR", task_data))
            stack.enter_context(patch.object(core, "process_state", state))
            stack.enter_context(patch_family(get_editor_family(), "process_state", state))
            stack.enter_context(patch.object(core, "_gpu_leases", {}))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(get_editor_family(), "project_manager", pm))
            stack.enter_context(patch_family(get_editor_family(), "DATA_DIR", tmp))
            stack.enter_context(patch_family(get_editor_family(), "SCRIPT_PATH", pm.script_path))
            background = BackgroundTasks()
            if chapter:
                response = asyncio.run(editor_module.export_chapters(
                    editor_module.ChapterExportRequest(format="wav"), background))
            else:
                response = asyncio.run(editor_module.merge_audio_endpoint(background))
            self.assertEqual("started", response["status"])
            self.assertTrue(state[key]["running"])
            self.assertFalse(state[key]["cancel"], "claim must clear only the earlier run's cancel")
            if cancel_before_start:
                app = FastAPI()
                app.include_router(editor_module.router)
                endpoint = "/api/export_chapters/cancel" if chapter else "/api/cancel_audio"
                with TestClient(app) as client:
                    cancelled = client.post(endpoint)
                self.assertEqual(200, cancelled.status_code, cancelled.text)
                self.assertEqual("cancelling", cancelled.json()["status"])
                self.assertTrue(state[key]["cancel"])
            with patch("project._load_audio_segment", wraps=__import__("project")._load_audio_segment) as decoder:
                asyncio.run(background())
            self.assertFalse(state[key]["running"])
            self.assertFalse(state[key]["cancel"])
            if cancel_before_start:
                decoder.assert_not_called()
                self.assertTrue(any("cancelled" in line.lower() for line in state[key]["logs"]))
                self.assertFalse(any("complete" in line.lower() for line in state[key]["logs"]))
                after = {str(path.relative_to(tmp)): path.read_bytes()
                         for path in Path(tmp).rglob("*") if path.is_file()}
                self.assertEqual(before, after)
            elif chapter:
                self.assertEqual(len(chunks), decoder.call_count)
                manifest = json.loads((output / "manifest.json").read_text())
                self.assertEqual(2, len(manifest["chapters"]))
                for row in manifest["chapters"]:
                    self.assertGreater(sf.info(output / row["file"]).frames, 0)
                self.assertTrue(any("complete" in line.lower() for line in state[key]["logs"]))
            else:
                from pydub import AudioSegment
                self.assertEqual(len(chunks), decoder.call_count)
                self.assertNotEqual(before[output.name], output.read_bytes())
                self.assertGreater(len(AudioSegment.from_mp3(output)), 0)
                self.assertTrue(any("complete" in line.lower() for line in state[key]["logs"]))
            for name, data in before.items():
                if name.startswith("voicelines/") or name == "chunks.json":
                    self.assertEqual(data, Path(tmp, name).read_bytes())

    def test_cancel_between_claim_and_merge_worker_preserves_audio_artifacts(self):
        self.run_export(chapter=False, cancel_before_start=True)

    def test_cancel_between_claim_and_chapter_worker_preserves_audio_artifacts(self):
        self.run_export(chapter=True, cancel_before_start=True)

    def test_new_merge_and_chapter_runs_still_clear_previous_run_cancel_and_export(self):
        for chapter in (False, True):
            with self.subTest(chapter=chapter):
                self.run_export(chapter=chapter, cancel_before_start=False)


class MalformedChapterManifestTests(unittest.TestCase):
    MALFORMED = ({"chapters": ["bad"]}, {"chapters": None}, {"chapters": {}},
                 {"chapters": [{}]}, {"chapters": [{"index": 0, "file": None}]},
                 {"chapters": [{"index": [], "file": "01 - Chapter 1.wav"}]},
                 {"chapters": [{"index": True, "file": "01 - Chapter 1.wav"}]},
                 {"chapters": [{"index": -1, "file": "01 - Chapter 1.wav"}]},
                 {"chapters": [{"index": 0, "file": ""}]},
                 {"chapters": [{"index": 0, "file": "01 - Chapter 1.wav"}, "bad"]},
                 {"chapters": [{"index": 0, "file": "01 - Chapter 1.wav"},
                               {"index": 0, "file": "02 - Chapter 2.wav"}]}, ["bad-root"])

    def test_deep_manifest_preserves_existing_chapter_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager, chunks = _project(tmp)
            with patch.object(manager, "load_chunks", return_value=chunks):
                self.assertTrue(manager.export_chapters(fmt="wav")[0])
                output = Path(tmp, CHAPTER_EXPORT_DIR)
                path = output / "manifest.json"
                valid_manifest = path.read_bytes()
                nested = get_deep_json_array()
                unreadable = valid_manifest.rstrip()[:-1] + b',"extra":' + nested + b"}"
                path.write_bytes(unreadable)
                before = {name: (output / name).read_bytes() for name in delivery_names(self, output)}
                _tone(Path(tmp, "voicelines", "c0.wav"), 0.9, hz=440)

                for options in ({"changed_only": True}, {}):
                    with self.subTest(options=options), self.assertRaises(RecursionError):
                        manager.export_chapters(fmt="wav", **options)
                with patch("chapter_timing_cache.ensure_chapter_timing_facts", return_value=None):
                    with self.assertRaises(RecursionError):
                        manager.export_chapters(fmt="wav")

                self.assertEqual(before, {name: (output / name).read_bytes()
                                          for name in delivery_names(self, output)})
                path.write_bytes(valid_manifest)
                self.assertTrue(manager.export_chapters(fmt="wav")[0])
                chapter = "01 - Chapter 1.wav"
                self.assertNotEqual(before[chapter], (output / chapter).read_bytes())

    def test_default_export_rechecks_the_manifest_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager, chunks = _project(tmp)
            output = Path(tmp, CHAPTER_EXPORT_DIR)
            path = output / "manifest.json"
            with patch.object(manager, "load_chunks", return_value=chunks):
                self.assertTrue(manager.export_chapters(fmt="wav")[0])
                chapter = output / "01 - Chapter 1.wav"
                before = chapter.read_bytes()
                _tone(Path(tmp, "voicelines", "c0.wav"), 0.9, hz=440)
                publish = manager._apply_chapter_export_plans
                deep = b'{"extra":' + get_deep_json_array() + b'}'

                def replace_after_planning(*args, **kwargs):
                    path.write_bytes(deep)
                    return publish(*args, **kwargs)

                with patch.object(manager, "_apply_chapter_export_plans", replace_after_planning):
                    with self.assertRaises(RecursionError):
                        manager.export_chapters(fmt="wav")
                self.assertEqual(deep, path.read_bytes())
                self.assertEqual(before, chapter.read_bytes())

    def test_corrupt_previous_rows_render_complete_audio_then_reuse_it(self):
        timing_cases = ({"chapters": [{"index": 0, "file": "01 - Chapter 1.wav"}]},
                        {"chapters": [{"index": 0, "file": "01 - Chapter 1.wav",
                                       "start_ms": None, "end_ms": 100}]},
                        {"chapters": [{"index": 0, "file": "01 - Chapter 1.wav",
                                       "start_ms": 0, "end_ms": "not a time"}]})
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as snapshot:
            pm, chunks = _project(tmp)
            with patch.object(pm, "load_chunks", return_value=chunks), \
                 patch.object(pm, "_load_pause_defaults", return_value=(10, 5)):
                ok, msg = pm.export_chapters(fmt="wav")
                self.assertTrue(ok, msg)
            output = Path(tmp, CHAPTER_EXPORT_DIR)
            shutil.copytree(output, snapshot, dirs_exist_ok=True)
            cache = Path(tmp, CACHE_FILENAME)
            baseline_cache = cache.read_bytes() if cache.exists() else None
            expected_manifest = json.loads((output / "manifest.json").read_text())
            expected_evidence = stable_chapter_evidence(expected_manifest)
            expected_audio = {row["file"]: sf.read(output / row["file"], dtype="int16")
                              for row in expected_manifest["chapters"]}
            # Preserve a valid plan and matching audio while corrupting one row:
            # stale outputs alone must not explain rejecting the manifest.
            valid_plan_bad_row = json.loads(json.dumps(expected_manifest))
            valid_plan_bad_row["chapters"][0]["index"] = False
            from project import _export_audio_segment
            for malformed in self.MALFORMED + timing_cases + (valid_plan_bad_row,):
                for changed in (False, True):
                    with self.subTest(manifest=malformed, changed=changed):
                        shutil.rmtree(output)
                        shutil.copytree(snapshot, output)
                        if baseline_cache is None:
                            cache.unlink(missing_ok=True)
                        else:
                            cache.write_bytes(baseline_cache)
                        if not changed:
                            for name in expected_audio:
                                (output / name).write_bytes(b"stale previous chapter")
                        (output / "manifest.json").write_text(json.dumps(malformed))
                        with patch.object(pm, "load_chunks", return_value=chunks), \
                             patch.object(pm, "_load_pause_defaults", return_value=(10, 5)):
                            with patch('project._export_audio_segment', wraps=_export_audio_segment) as render:
                                ok, msg = pm.export_chapters(fmt="wav", changed_only=changed)
                            self.assertEqual(2, render.call_count)
                            self.assertTrue(ok, msg)
                            self.assertIn("2 chapter file(s) written", msg)
                            self.assertEqual(expected_evidence,
                                             stable_chapter_evidence(json.loads((output / "manifest.json").read_text())))
                            for name, (samples, rate) in expected_audio.items():
                                actual, actual_rate = sf.read(output / name, dtype="int16")
                                self.assertEqual(rate, actual_rate)
                                np.testing.assert_array_equal(samples, actual)
                            before = {name: (output / name).read_bytes() for name in expected_audio}
                            with patch.object(
                                    pm, "_load_chunks_with_audio",
                                    side_effect=AssertionError(
                                        "changed-only export decoded unchanged chapters")), \
                                 patch.object(
                                    pm, "get_chunk_audio_segment",
                                    side_effect=AssertionError(
                                        "changed-only export decoded unchanged chunks")):
                                ok, msg = pm.export_chapters(fmt="wav", changed_only=True)
                            self.assertTrue(ok, msg)
                            self.assertIn("0 chapter file(s) written, 2 unchanged and kept", msg)
                            self.assertEqual(before, {name: (output / name).read_bytes() for name in expected_audio})

    def test_http_listing_and_zip_reject_corrupt_whole_set_without_rewriting_manifest(self):
        import io
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(editor_module.router)
        with tempfile.TemporaryDirectory() as tmp, patch_family(get_editor_family(), "DATA_DIR", tmp), TestClient(app) as client:
            output = Path(tmp, CHAPTER_EXPORT_DIR)
            output.mkdir()
            for name in ("01 - Chapter 1.wav", "02 - Chapter 2.wav"):
                (output / name).write_bytes(b"existing audio " + name.encode())
            path = output / "manifest.json"
            for malformed in self.MALFORMED:
                with self.subTest(manifest=malformed):
                    path.write_text(json.dumps(malformed))
                    before = path.read_bytes()
                    listed = client.get("/api/chapter_exports")
                    self.assertEqual(200, listed.status_code, listed.text)
                    self.assertEqual([], listed.json()["chapters"])
                    zipped = client.get("/api/chapter_exports/zip")
                    self.assertEqual(404, zipped.status_code, zipped.text)
                    self.assertEqual(before, path.read_bytes())
            valid = {"custom": "keep", "chapters": [{"index": 0, "file": "01 - Chapter 1.wav"},
                                                    {"index": 1, "file": "02 - Chapter 2.wav"}]}
            path.write_text(json.dumps(valid))
            before = path.read_bytes()
            listed = client.get("/api/chapter_exports")
            self.assertEqual(200, listed.status_code, listed.text)
            self.assertEqual("keep", listed.json()["custom"])
            self.assertEqual([True, True], [row["exists"] for row in listed.json()["chapters"]])
            zipped = client.get("/api/chapter_exports/zip", params={"names": "02 - Chapter 2.wav"})
            self.assertEqual(200, zipped.status_code, zipped.text)
            with zipfile.ZipFile(io.BytesIO(zipped.content)) as archive:
                self.assertEqual(["02 - Chapter 2.wav"], archive.namelist())
                self.assertEqual((output / "02 - Chapter 2.wav").read_bytes(), archive.read("02 - Chapter 2.wav"))
            self.assertEqual(before, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
