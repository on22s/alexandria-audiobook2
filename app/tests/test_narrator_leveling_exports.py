"""Exercise opt-in leveling through request admission and real file publication."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydub import AudioSegment
import soundfile as sf

import audio_mastering
from ariel_export_helpers import MergeRequest, ensure_export_mastering_context
from project import CHAPTER_EXPORT_DIR, ProjectManager
from routers.ariel_exports import ChapterExportRequest, M4bExportRequest
from tests.test_narrator_leveling import tone
from tts import ExportCancelled


class NarratorExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manager = ProjectManager(directory.name)
        self.chapters = self.root / CHAPTER_EXPORT_DIR
        self.chunks = []
        roles = ('NARRATOR', 'Mira', 'Narrator', 'narrator', 'Narrator')
        for i, (speaker, db) in enumerate(zip(roles, (-37.9, -26, -30.2, -22.2, -30.2), strict=True)):
            path = self.root / f'{i}.wav'
            sf.write(path, tone(db, seconds=.28 if i == 4 else 1), 24000)
            self.chunks.append(dict(speaker=speaker, id=i, uid=f'line{i}', text='A line.',
                                    audio_path=path.name, status='done', pause_after=100))
        self.manager.save_chunks(self.chunks)
        self.original = self.get_sources()

    def get_sources(self):
        return [path.read_bytes() for path in sorted(self.root.glob('*.wav'))] + [
            (self.root / 'chunks.json').read_bytes()]

    def assert_scene(self, path, *, enabled):
        with path.open('rb') as stream:
            audio = AudioSegment.from_file(stream)
        levels = [audio[i*1100+60:i*1100+220].dBFS for i in range(5)]
        self.assertAlmostEqual(levels[1], -26, delta=.8)
        narration = [levels[i] for i in (0, 2, 3, 4)]
        spread = max(narration) - min(narration)
        if enabled:
            self.assertLess(spread, .4)
            self.assertAlmostEqual(levels[0], -30.2, delta=.9)
        else:
            self.assertGreater(spread, 15)
        self.assertEqual(self.original, self.get_sources())
        return audio

    def test_real_chapter_selection_reuse_role_changes_and_unchanged_dialogue(self):
        opts = dict(fmt='wav', changed_only=True)
        original = None
        for setting in ({}, {'level_narrator': False}, {'level_narrator': True}, {}):
            enabled = setting.get('level_narrator', False)
            plan = self.manager.preview_chapter_filenames(**opts, **setting)
            self.assertEqual(int(setting != {'level_narrator': False}), len(plan))
            ok, message = self.manager.export_chapters(**opts, **setting)
            self.assertTrue(ok, message)
            path = next(self.chapters.glob('*.wav'))
            audio = self.assert_scene(path, enabled=enabled)
            self.assertEqual([], self.manager.preview_chapter_filenames(**opts, **setting))
            if enabled:
                self.assertEqual(original[1000:2200].raw_data, audio[1000:2200].raw_data)
                self.assertEqual(len(original.raw_data), len(audio.raw_data))
                rows = [dict(row) for row in self.chunks]
                rows[0]['speaker'] = 'Mira'
                self.assertEqual(1, len(self.manager.preview_chapter_filenames(**opts, **setting, rows=rows)))
                for field, value in (('spoken', True), ('narrator_version', 'alt')):
                    meta_rows = [dict(row) for row in self.chunks]
                    meta_rows[0][field] = value
                    self.assertEqual(1, len(self.manager.preview_chapter_filenames(**opts, **setting, rows=meta_rows)))
                report = json.loads((self.chapters / 'manifest.json').read_bytes())['chapters'][0]
                self.assertEqual([0, 2, 3, 4], [g['index'] for g in report['narrator_gains']])
            elif original is None:
                original = audio
                self.before = path.read_bytes()
            else:
                self.assertEqual(self.before, path.read_bytes())

    def test_merge_and_m4b_use_real_post_trim_frame_ranges(self):
        for method, filename in ((self.manager.merge_audio, 'cloned_audiobook.mp3'),
                                 (self.manager.merge_m4b, 'audiobook.m4b')):
            with self.subTest(filename=filename):
                ok, message = method()
                self.assertTrue(ok, message)
                self.assert_scene(self.root / filename, enabled=False)
                ok, message = method(level_narrator=True)
                self.assertTrue(ok, message)
                self.assert_scene(self.root / filename, enabled=True)

    def test_mastering_sees_leveled_pcm_and_cancellation_preserves_last_file(self):
        reports = []
        ok, message = self.manager.merge_audio(level_narrator=True, mastering={},
                                               mastering_callback=reports.append)
        self.assertTrue(ok, message)
        self.assertEqual([0, 2, 3, 4], [g['index'] for g in reports[0]['narrator_gains']])
        path = self.root / 'cloned_audiobook.mp3'
        before = path.read_bytes()
        with patch.object(audio_mastering, '_get_take_level', side_effect=ExportCancelled):
            self.assertFalse(self.manager.merge_audio(level_narrator=True)[0])
        self.assertEqual(before, path.read_bytes())
        self.assertEqual(self.original, self.get_sources())


class LevelingRequestTests(unittest.TestCase):
    def test_only_explicit_true_opts_in(self):
        for request in (MergeRequest, ChapterExportRequest, M4bExportRequest):
            with self.subTest(request=request):
                for value in ('true', 'false', 1, 0, None):
                    with self.assertRaises(ValueError):
                        request(level_narrator=value)
                self.assertEqual({}, ensure_export_mastering_context(request(), {}))
                self.assertEqual({}, ensure_export_mastering_context(request(level_narrator=False), {}))
                self.assertEqual({'level_narrator': True},
                                 ensure_export_mastering_context(request(level_narrator=True), {}))
