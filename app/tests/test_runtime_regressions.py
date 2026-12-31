import asyncio
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ruijerd_epub_text_import
import numpy as np
import soundfile as sf
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

import app as app_module
import archive_utils
import core as core_module
import device_utils
import tts as tts_module
import tts_vram_benchmark as tts_benchmark_module
from routers import preparer as preparer_module
from routers import script as script_module
from routers import dataset_builder as dataset_builder_module
from routers import lora as lora_module
from routers import voice_design as voice_design_module
from routers import scripts_library as scripts_library_module
from routers import system as system_module
import julie_gpu_stats
from tests.refactor_patch_helpers import patch_family
from routers import voicelab as voicelab_module
import pursena_lora_catalog
from tests.refactor_patch_helpers import patch_family
import utils
from tests.test_frontend_regressions import _read_frontend_source
import hf_utils
import project as project_module
from tests.test_support import _Upload, use_private_cpu_fixture_lock
import ruijerd_batch_script_jobs
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


class RuntimeTests(unittest.TestCase):
    def test_training_blocks_dataset_deletion_until_worker_exits(self):
        with tempfile.TemporaryDirectory() as root, use_private_cpu_fixture_lock():
            dataset = Path(root) / "book"
            dataset.mkdir()
            (dataset / "metadata.jsonl").write_text("sample\n")
            state = core_module.process_state["lora_training"]
            was_running = state["running"]
            try:
                with patch.object(core_module, "DATA_DIR", root), \
                     patch_family((lora_module, pursena_lora_catalog), "LORA_DATASETS_DIR", root):
                    state["running"] = True
                    with self.assertRaises(HTTPException) as raised:
                        asyncio.run(lora_module.lora_delete_dataset("book"))
                    self.assertEqual(409, raised.exception.status_code)
                    self.assertTrue((dataset / "metadata.jsonl").exists())
                    state["running"] = False
                    asyncio.run(lora_module.lora_delete_dataset("book"))
                    self.assertFalse(dataset.exists())
            finally:
                state["running"] = was_running

    def test_voicelab_start_rejects_pending_checkpoint_recovery(self):
        request = voicelab_module.VoiceLabRequest(
            stages=["name"], preflight_id="ready")
        preflight = {"preflight_id": "ready", "blockers": [],
                     "_zips_dir": "/unused", "_profiler_model": ""}
        with patch.object(voicelab_module, "_load_voicelab_config", return_value={}), \
             patch.object(voicelab_module, "_build_voicelab_preflight",
                          return_value=preflight), \
             patch.object(voicelab_module, "_validate_voicelab_path"), \
             patch.object(voicelab_module, "_voicelab_build_commands",
                          return_value=[("name", ["python"], "/unused", {})]), \
             patch.object(voicelab_module, "check_global_gpu_lock"), \
             patch.object(voicelab_module, "list_adapters_needing_recovery",
                          return_value=[{"adapter_id": "voice", "operation": "swap"}]), \
             patch_family((core_module, voicelab_module), "claim_gpu_task") as claim:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(voicelab_module.voicelab_start(request, object()))
        self.assertEqual(409, raised.exception.status_code)
        self.assertIn("voice", raised.exception.detail)
        claim.assert_not_called()

    def test_upload_epub_extractor_rejects_oversized_member_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "book.epub")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("first.xhtml", "one")
                archive.writestr("second.xhtml", "two")
            with patch.dict(ruijerd_epub_text_import.validate_epub_archive.__globals__,
                            {"EPUB_MAX_MEMBERS": 1}):
                with self.assertRaisesRegex(ValueError, "too many entries"):
                    script_module.extract_epub_text(path)

    def _write_epub(self, path, opf, members):
        container = b'''<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
          <rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>'''
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("META-INF/container.xml", container)
            archive.writestr("OEBPS/content.opf", opf)
            for member_path, content in members.items():
                archive.writestr(member_path, content)

    def test_epub_adjacent_table_cells_keep_word_boundaries_and_row_structure(self):
        opf = '<package><manifest><item id="body" href="body.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="body"/></spine></package>'
        chapter = '<html><body><table><tr><th>Speaker</th><th>Words</th></tr><tr><td>Alice</td><td>said <em>hello</em></td></tr><tr><td>Bob</td><td>replied</td></tr></table></body></html>'
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, 'cells.epub')
            self._write_epub(epub, opf, {'OEBPS/body.xhtml': chapter})
            text = script_module.extract_epub_text(epub)
        self.assertEqual('Speaker\nWords\n\nAlice\nsaid hello\n\nBob\nreplied', text)

    def test_epub_toc_labels_sharing_anchor_keep_nested_toc_order(self):
        opf = '<package><manifest><item id="body" href="body.xhtml" media-type="application/xhtml+xml"/><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/></manifest><spine><itemref idref="body"/></spine></package>'
        nav = '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><ol><li><a href="body.xhtml#chapter">First</a><ol><li><a href="body.xhtml#chapter">Second</a></li></ol></li></ol></nav></body></html>'
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, 'same-anchor.epub')
            self._write_epub(epub, opf, {'OEBPS/body.xhtml': '<html><body><p id="chapter">Body</p></body></html>', 'OEBPS/nav.xhtml': nav})
            self.assertEqual('First\n\nSecond\n\nBody', script_module.extract_epub_text(epub))

    def test_epub_xhtml_respects_unicode_encoding_and_declared_legacy_charset(self):
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <manifest><item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/></manifest>
          <spine><itemref idref="chapter"/></spine></package>'''
        for encoding in ("utf-8", "utf-16", "utf-16-le", "utf-16-be", "iso-8859-1"):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as tmp:
                declaration = "UTF-16" if encoding.startswith("utf-16") else encoding
                chapter = ('<?xml version="1.0" encoding="' + declaration + '"?>'
                           '<html><head><title>Metadata</title></head>'
                           '<body><h1>Chapter</h1><p>Café readable prose.</p></body></html>').encode(encoding)
                epub = os.path.join(tmp, "book.epub")
                self._write_epub(epub, opf, {"OEBPS/chapter.xhtml": chapter})
                text = script_module.extract_epub_text(epub)
                self.assertIn("Café readable prose.", text)
                self.assertNotIn("Metadata", text)
                self.assertNotIn("\x00", text)
                self.assertNotIn("�", text)

    def test_epub_does_not_read_document_title_metadata_aloud(self):
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <manifest><item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/></manifest>
          <spine><itemref idref="chapter"/></spine></package>'''
        chapter = b'''<html><head><title>Metadata Only Title</title></head>
          <body><h1>Spoken Chapter Title</h1><p>Readable prose.</p></body></html>'''
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, "book.epub")
            self._write_epub(epub, opf, {"OEBPS/chapter.xhtml": chapter})
            text = script_module.extract_epub_text(epub)

        self.assertNotIn("Metadata Only Title", text)
        self.assertIn("Spoken Chapter Title", text)
        self.assertIn("Readable prose.", text)

    def test_epub_extracts_spine_with_known_malformed_refines_metadata(self):
        container = b'''<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
          <rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>'''
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <metadata><meta refines="#pub-id" property="identifier-type" refines">"#pub-i">15</meta></metadata>
          <manifest><item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/></manifest>
          <spine><itemref idref="chapter"/></spine></package>'''
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, "book.epub")
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr("META-INF/container.xml", container)
                archive.writestr("OEBPS/content.opf", opf)
                archive.writestr("OEBPS/chapter.xhtml", "<p>Readable chapter.</p>")
            self.assertEqual("Readable chapter.", script_module.extract_epub_text(epub))

    def test_epub3_inserts_toc_titles_at_anchors_without_duplicates(self):
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <manifest>
            <item id="nav" href="toc.xhtml" media-type="application/xhtml+xml" properties="nav"/>
            <item id="chapters" href="chapter%20one.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine><itemref idref="chapters"/></spine></package>'''
        nav = b'''<html xmlns="http://www.w3.org/1999/xhtml"
                    xmlns:epub="http://www.idpf.org/2007/ops"><body>
          <nav epub:type="landmarks"><a href="chapter%20one.xhtml#first">Start Reading</a></nav>
          <nav epub:type="toc"><ol>
            <li><a href="chapter%20one.xhtml#first">Chapter One: An Image Heading</a></li>
            <li><a href="chapter%20one.xhtml#second">Chapter Two: Already Visible</a></li>
          </ol></nav></body></html>'''
        chapter = b'''<html><body>
          <section id="first"><img src="heading.jpg" alt=""/><p>First chapter prose.</p></section>
          <section id="second"><h2>Chapter Two: Already Visible</h2><p>Second chapter prose.</p></section>
        </body></html>'''
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, "book.epub")
            self._write_epub(epub, opf, {
                "OEBPS/toc.xhtml": nav,
                "OEBPS/chapter one.xhtml": chapter,
            })
            text = script_module.extract_epub_text(epub)

        self.assertIn("Chapter One: An Image Heading\n\n", text)
        self.assertEqual(1, text.count("Chapter Two: Already Visible"))
        self.assertNotIn("Start Reading", text)
        self.assertLess(text.index("First chapter prose."),
                        text.index("Chapter Two: Already Visible"))

    def test_epub2_inserts_ncx_title_at_fragment(self):
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <manifest>
            <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
            <item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine toc="ncx"><itemref idref="chapter"/></spine></package>'''
        ncx = b'''<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">
          <navMap><navPoint id="chapter-1">
            <navLabel><text>Chapter One: From NCX</text></navLabel>
            <content src="chapter.xhtml#chapter-1"/>
          </navPoint></navMap></ncx>'''
        chapter = b'''<html><body><a name="chapter-1"></a><img src="title.png"/>
          <p>NCX chapter prose.</p></body></html>'''
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, "book.epub")
            self._write_epub(epub, opf, {
                "OEBPS/toc.ncx": ncx,
                "OEBPS/chapter.xhtml": chapter,
            })
            text = script_module.extract_epub_text(epub)

        self.assertIn("Chapter One: From NCX\n\n", text)
        self.assertLess(text.index("Chapter One: From NCX"),
                        text.index("NCX chapter prose."))

    def test_epub_title_already_present_with_different_punctuation_is_not_repeated(self):
        """A book and its own TOC may punctuate the same title differently.

        Found by running the feature over six real local_title_001 EPUBs: 89 TOC
        entries resolved, and all four the exact-match test called "missing"
        were already in the text, differing only in curly quotes, dash
        variants, or a `Volume 40` / `Light Novel` prefix. Inserting them
        gave the narrator each heading twice, which is the opposite of what
        the feature is for - and every synthetic fixture passed, because a
        fixture matches itself exactly.
        """
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <manifest>
            <item id="nav" href="toc.xhtml" media-type="application/xhtml+xml" properties="nav"/>
            <item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine><itemref idref="chapter"/></spine></package>'''
        # TOC uses curly quotes and an en dash; the page uses neither.
        nav = '''<html xmlns="http://www.w3.org/1999/xhtml"
                   xmlns:epub="http://www.idpf.org/2007/ops"><body>
          <nav epub:type="toc"><ol>
            <li><a href="chapter.xhtml#c47">Arc 9, Chapter 47 – “Voice”</a></li>
          </ol></nav></body></html>'''.encode("utf-8")
        chapter = '''<html><body>
          <section id="c47"><h2>Arc 9, Chapter 47 - "Voice"</h2>
          <p>Chapter prose follows.</p></section></body></html>'''.encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, "book.epub")
            self._write_epub(epub, opf, {
                "OEBPS/toc.xhtml": nav,
                "OEBPS/chapter.xhtml": chapter,
            })
            text = script_module.extract_epub_text(epub)

        self.assertEqual(1, text.count("Voice"),
                         "the heading is already on the page; punctuation "
                         "differences must not add a second copy")
        self.assertNotIn("“Voice”", text)

    def test_epub_toc_listing_a_later_anchor_first_still_places_titles(self):
        """A TOC need not list anchors in document order.

        Each insertion shifts every offset after it, so inserts have to run
        back to front BY POSITION. Ordering by the TOC instead lands a title
        short by the length of everything already inserted before it - here
        "Second Section" would be pulled 16 characters into the preceding
        prose, mid-word, while every existing test passes because both of
        them happen to list their anchors in order.
        """
        opf = b'''<package xmlns="http://www.idpf.org/2007/opf">
          <manifest>
            <item id="nav" href="toc.xhtml" media-type="application/xhtml+xml" properties="nav"/>
            <item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine><itemref idref="chapter"/></spine></package>'''
        # The TOC names the SECOND anchor before the first.
        nav = b'''<html xmlns="http://www.w3.org/1999/xhtml"
                    xmlns:epub="http://www.idpf.org/2007/ops"><body>
          <nav epub:type="toc"><ol>
            <li><a href="chapter.xhtml#second">Second Section</a></li>
            <li><a href="chapter.xhtml#first">First Section Heading</a></li>
          </ol></nav></body></html>'''
        chapter = b'''<html><body>
          <section id="first"><img src="a.jpg" alt=""/><p>Alpha prose here.</p></section>
          <section id="second"><img src="b.jpg" alt=""/><p>Beta prose here.</p></section>
        </body></html>'''
        with tempfile.TemporaryDirectory() as tmp:
            epub = os.path.join(tmp, "book.epub")
            self._write_epub(epub, opf, {
                "OEBPS/toc.xhtml": nav,
                "OEBPS/chapter.xhtml": chapter,
            })
            text = script_module.extract_epub_text(epub)

        # Each title belongs immediately before its own section's prose.
        self.assertLess(text.index("First Section Heading"),
                        text.index("Alpha prose here."))
        self.assertLess(text.index("Alpha prose here."),
                        text.index("Second Section"))
        self.assertLess(text.index("Second Section"),
                        text.index("Beta prose here."))
        # and neither title was spliced into the middle of the prose
        self.assertIn("Second Section\n\n", text)
        self.assertNotIn("Beta prose", text[:text.index("Second Section")])

    def test_concurrent_identical_uploads_keep_one_canonical_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = os.path.join(tmp, "uploads")
            os.makedirs(uploads)

            async def upload():
                source = _Upload([b"same concurrent book"])
                source.filename = "book.txt"
                return await script_module.upload_file(source)

            async def upload_both():
                return await asyncio.gather(upload(), upload())

            with patch.object(core_module, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", uploads), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                results = asyncio.run(upload_both())

            self.assertEqual([False, True], sorted(result["reused"] for result in results))
            self.assertEqual(1, len(os.listdir(uploads)))
            self.assertEqual(results[0]["stored_filename"], results[1]["stored_filename"])

    def test_identical_script_upload_reuses_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = os.path.join(tmp, "uploads")
            os.makedirs(uploads)

            async def upload(filename):
                source = _Upload([b"same book"])
                source.filename = filename
                return await script_module.upload_file(source)

            with patch.object(core_module, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", uploads), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                first = asyncio.run(upload("book.txt"))
                second = asyncio.run(upload("book.txt"))

            self.assertFalse(first["reused"])
            self.assertTrue(second["reused"])
            self.assertEqual(first["stored_filename"], second["stored_filename"])
            self.assertEqual(["book.txt"], os.listdir(uploads))

    def test_existing_upload_can_be_listed_and_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = os.path.join(tmp, "uploads")
            os.makedirs(uploads)
            Path(uploads, "book.txt").write_text("book", encoding="utf-8")
            Path(uploads, "ignore.epub").write_bytes(b"archive")

            with patch.object(core_module, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", uploads), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                listed = script_module._get_reusable_uploads()
                selected = script_module._select_upload("book.txt")

            self.assertEqual(["book.txt"], [item["filename"] for item in listed])
            self.assertEqual(64, len(listed[0]["sha256"]))
            self.assertEqual(os.path.join(uploads, "book.txt"), selected)
            state = json.loads(Path(tmp, "state.json").read_text(encoding="utf-8"))
            self.assertEqual(selected, state["input_file_path"])

    def test_script_collision_helpers_version_and_backup_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "book.json")
            Path(script).write_text("old", encoding="utf-8")
            Path(tmp, "book_2.json").write_text("version", encoding="utf-8")

            versioned = ruijerd_batch_script_jobs._get_versioned_script_path(script)
            backup = utils.backup_file_with_timestamp(script)

            self.assertEqual(os.path.join(tmp, "book_3.json"), versioned)
            self.assertEqual("old", Path(backup).read_text(encoding="utf-8"))
            self.assertEqual("old", Path(script).read_text(encoding="utf-8"))

    def test_dataset_builder_save_rejects_done_sample_with_missing_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            builder_root = os.path.join(tmp, "builder")
            datasets_root = os.path.join(tmp, "datasets")
            work_dir = os.path.join(builder_root, "voice")
            os.makedirs(work_dir)
            Path(work_dir, "state.json").write_text(json.dumps({
                "samples": [{"status": "done", "text": "Missing audio"}],
            }), encoding="utf-8")

            with patch.object(core_module, "DATA_DIR", tmp), \
                 patch.object(dataset_builder_module, "DATASET_BUILDER_DIR", builder_root), \
                 patch.object(dataset_builder_module, "LORA_DATASETS_DIR", datasets_root):
                with self.assertRaises(HTTPException) as raised:
                    asyncio.run(dataset_builder_module.dataset_builder_save(
                        dataset_builder_module.DatasetSaveRequest(name="voice", ref_index=0)))

            self.assertEqual(400, raised.exception.status_code)
            self.assertIn("sample_000.wav", raised.exception.detail)
            self.assertFalse(os.path.exists(os.path.join(datasets_root, "voice")))

    def test_same_name_designed_voices_get_independent_ids_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            previews = os.path.join(tmp, "previews")
            os.makedirs(previews)
            Path(previews, "first.wav").write_bytes(b"first")
            Path(previews, "second.wav").write_bytes(b"second")
            manifest_path = os.path.join(tmp, "manifest.json")

            async def save(preview_file):
                return await voice_design_module.voice_design_save(
                    voice_design_module.VoiceDesignSaveRequest(
                        name="Same Voice", description="test", sample_text="test",
                        preview_file=preview_file))

            with patch.object(voice_design_module, "DESIGNED_VOICES_DIR", tmp), \
                 patch.object(voice_design_module, "DESIGNED_VOICES_MANIFEST", manifest_path):
                first = asyncio.run(save("first.wav"))
                second = asyncio.run(save("second.wav"))

            self.assertNotEqual(first["voice_id"], second["voice_id"])
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            self.assertEqual(2, len(manifest))
            self.assertEqual(b"first", Path(tmp, manifest[0]["filename"]).read_bytes())
            self.assertEqual(b"second", Path(tmp, manifest[1]["filename"]).read_bytes())

    def test_same_name_clone_uploads_get_independent_ids_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = os.path.join(tmp, "manifest.json")

            # Two different real clips: the gate now decodes and measures uploads,
            # so opaque bytes no longer stand in for audio.
            from tests.test_voice_reference_import import _tone, _wav_bytes

            async def upload(content):
                source = _Upload([content])
                source.filename = "Same Voice.wav"
                return await voice_design_module.clone_voices_upload(
                    source, ref_text="Same voice.", rights_confirmed=True)

            with patch.object(voice_design_module, "CLONE_VOICES_DIR", tmp), \
                 patch.object(voice_design_module, "CLONE_VOICES_MANIFEST", manifest_path):
                first = asyncio.run(upload(_wav_bytes(_tone(4.0, hz=220))))
                second = asyncio.run(upload(_wav_bytes(_tone(4.0, hz=330))))

            self.assertNotEqual(first["voice_id"], second["voice_id"])
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            self.assertNotEqual(manifest[0]["filename"], manifest[1]["filename"])
            self.assertNotEqual(manifest[0]["sha256"], manifest[1]["sha256"])
            self.assertTrue(all(Path(tmp, m["filename"]).exists() for m in manifest))

    def test_lora_zip_validation_rejects_insufficient_extraction_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            member = SimpleNamespace(filename="audio.wav", file_size=10)
            archive = SimpleNamespace(infolist=lambda: [member], extractall=Mock())
            with patch.object(archive_utils.shutil, "disk_usage",
                              return_value=SimpleNamespace(free=5)), \
                 self.assertRaises(HTTPException) as raised:
                pursena_lora_catalog._safe_extractall(archive, tmp)

            self.assertEqual(400, raised.exception.status_code)
            self.assertIn("available extraction disk", raised.exception.detail)
            archive.extractall.assert_not_called()

    def test_app_import_does_not_run_stuck_chunk_recovery(self):
        with patch.object(core_module.project_manager, "load_chunks") as load_chunks:
            importlib.reload(app_module)

        load_chunks.assert_not_called()

    def test_reset_stuck_chunks_changes_only_generating_statuses(self):
        chunks = [
            {"status": "generating", "text": "first"},
            {"status": "pending", "text": "second"},
            {"status": "done", "text": "third"},
            {"status": "error", "text": "fourth"},
            {"status": "generating", "text": "fifth"},
        ]
        with patch.object(core_module.project_manager, "load_chunks", return_value=chunks), \
             patch.object(core_module.project_manager, "save_chunks") as save_chunks:
            reset_count = app_module.reset_stuck_chunks()

        self.assertEqual(2, reset_count)
        self.assertEqual(
            ["pending", "pending", "done", "error", "pending"],
            [chunk["status"] for chunk in chunks],
        )
        save_chunks.assert_called_once_with(chunks)

    def test_reset_stuck_chunks_does_not_save_when_nothing_changed(self):
        for chunks in ([], [{"status": "pending"}, {"status": "done"}]):
            with self.subTest(chunks=chunks), \
                 patch.object(core_module.project_manager, "load_chunks", return_value=chunks), \
                 patch.object(core_module.project_manager, "save_chunks") as save_chunks:
                self.assertEqual(0, app_module.reset_stuck_chunks())
                save_chunks.assert_not_called()

    def test_app_lifespan_runs_stuck_chunk_recovery_once(self):
        async def run_lifespan():
            async with app_module.app.router.lifespan_context(app_module.app):
                pass

        with tempfile.TemporaryDirectory() as root, \
             patch.object(app_module, "DATA_DIR", root), \
             patch.object(app_module, "RUN_HISTORY_DIR", str(Path(root) / "history")), \
             patch.object(app_module, "EVALUATION_REVIEWS_DIR", str(Path(root) / "reviews")), \
             patch.object(app_module, "reset_stuck_chunks") as reset_stuck_chunks:
            asyncio.run(run_lifespan())

        reset_stuck_chunks.assert_called_once_with()

    def test_app_lifespan_prunes_abandoned_review_sessions(self):
        # Abandoned blind-review sessions must be cleared at startup, not only
        # when the next session is opened.
        async def run_lifespan():
            async with app_module.app.router.lifespan_context(app_module.app):
                pass

        with tempfile.TemporaryDirectory() as root, \
             patch.object(app_module, "DATA_DIR", root), \
             patch.object(app_module, "RUN_HISTORY_DIR", str(Path(root) / "history")), \
             patch.object(app_module, "EVALUATION_REVIEWS_DIR", str(Path(root) / "reviews")), \
             patch.object(app_module.evaluation_reviews, "prune_sessions") as prune, \
             patch.object(app_module, "reset_stuck_chunks"):
            asyncio.run(run_lifespan())
            prune.assert_called_once_with(app_module.EVALUATION_REVIEWS_DIR)

    def test_index_stamps_served_build_for_stale_tab_detection(self):
        # The served page must carry the current build so a tab open across a
        # backend update can detect it is stale (Phase 7).
        with patch.object(system_module, "get_runtime_info",
                          return_value={"short_revision": "abc1234"}):
            response = asyncio.run(system_module.read_index())
        body = response.body.decode("utf-8")
        self.assertIn('<meta name="app-build" content="abc1234">', body)
        # The split static/js/app-*.js files are cache-busted the same way, via
        # a "?v=" query placeholder on each <script src>.
        self.assertIn('src="/static/js/app-core.js?v=abc1234"', body)
        self.assertIn('src="/static/js/app-voicelab.js?v=abc1234"', body)
        self.assertNotIn('content="__APP_BUILD__"', body)
        self.assertNotIn("?v=__APP_BUILD__", body)
        # The JS placeholder literal the frontend compares against now lives in
        # app-kishirika-system-stats.js (not index.html at all, since the split moved it out
        # of the file read_index() touches) and MUST survive untouched — a
        # blanket replace would rewrite the guard (PAGE_BUILD !== '<placeholder>')
        # and permanently disable detection on served pages.
        workbench_js = (Path(__file__).resolve().parent.parent / "static" / "js"
                        / "app-kishirika-system-stats.js").read_text(encoding="utf-8")
        self.assertIn("'__APP_BUILD__'", workbench_js)
        self.assertNotIn("'__APP_BUILD__'", body)

    def test_index_stamps_empty_build_when_revision_unavailable(self):
        # An unknown revision must render an empty meta stamp (informational),
        # not the literal placeholder, so the frontend never false-positives a
        # stale-tab warning. Script and CSS "?v=" queries still receive a
        # deterministic content hash so browsers never mix stale cached scripts
        # with split files (#4304).
        with patch.object(system_module, "get_runtime_info", return_value={}):
            first = asyncio.run(system_module.read_index()).body.decode("utf-8")
            second = asyncio.run(system_module.read_index()).body.decode("utf-8")
        self.assertEqual(first, second)
        self.assertIn('<meta name="app-build" content="">', first)
        self.assertNotIn('content="__APP_BUILD__"', first)
        self.assertNotIn("?v=__APP_BUILD__", first)
        self.assertNotIn('src="/static/js/app-core.js?v="', first)
        self.assertRegex(first, r'src="/static/js/app-core\.js\?v=[0-9a-f]{12}"')
        self.assertRegex(first, r'src="/static/js/app-voicelab\.js\?v=[0-9a-f]{12}"')

    def test_index_asset_hash_fallback_tracks_asset_edits_without_git(self):
        import re as _re
        with tempfile.TemporaryDirectory() as static_dir:
            js_dir = Path(static_dir) / "js"
            css_dir = Path(static_dir) / "css"
            js_dir.mkdir()
            css_dir.mkdir()
            index_path = Path(static_dir) / "index.html"
            core_path = js_dir / "app-core.js"
            css_path = css_dir / "app.css"
            index_path.write_text(
                '<meta name="app-build" content="__APP_BUILD__">'
                '<link rel="stylesheet" href="/static/css/app.css?v=__APP_BUILD__">'
                '<script src="/static/js/app-core.js?v=__APP_BUILD__"></script>',
                encoding="utf-8",
            )
            core_path.write_text("function a() { return 1; }\n", encoding="utf-8")
            css_path.write_text("body { color: black; }\n", encoding="utf-8")
            system_module._INDEX_HTML_CACHE.update(key=None, html=None)
            system_module._ASSET_VERSION_CACHE.update(key=None, version=None)
            try:
                with patch.object(system_module, "STATIC_DIR", static_dir), \
                     patch.object(system_module, "get_runtime_info", return_value={}):
                    r1 = asyncio.run(system_module.read_index()).body.decode("utf-8")
                    core_path.write_text("function a() { return 22; }\n", encoding="utf-8")
                    r2 = asyncio.run(system_module.read_index()).body.decode("utf-8")
                    # Same length, so only the time differs. Set it: a coarse file
                    # clock can give both writes the same time.
                    css_time = css_path.stat().st_mtime_ns + 1_000_000_000
                    css_path.write_text("body { color: white; }\n", encoding="utf-8")
                    os.utime(css_path, ns=(css_time, css_time))
                    r3 = asyncio.run(system_module.read_index()).body.decode("utf-8")
            finally:
                system_module._INDEX_HTML_CACHE.update(key=None, html=None)
                system_module._ASSET_VERSION_CACHE.update(key=None, version=None)
            v1 = _re.findall(r"\?v=([0-9a-f]{12})", r1)
            v2 = _re.findall(r"\?v=([0-9a-f]{12})", r2)
            v3 = _re.findall(r"\?v=([0-9a-f]{12})", r3)
            self.assertEqual(2, len(v1))
            self.assertEqual(v1[0], v1[1])
            self.assertNotEqual(v1[0], v2[0])
            self.assertNotEqual(v2[0], v3[0])
            self.assertIn('<meta name="app-build" content="">', r2)

    def test_asset_hash_sees_a_swapped_file_with_the_same_size_and_time(self):
        """An update can swap in a file with the old length and time (#4368)."""
        with tempfile.TemporaryDirectory() as static_dir:
            js_dir = Path(static_dir) / "js"
            js_dir.mkdir()
            script = js_dir / "app-core.js"
            script.write_text("function a() { return 1; }\n", encoding="utf-8")
            before = script.stat()
            self.addCleanup(system_module._ASSET_VERSION_CACHE.update, key=None, version=None)
            system_module._ASSET_VERSION_CACHE.update(key=None, version=None)
            first = system_module._get_static_asset_version(static_dir)
            self.assertEqual(first, system_module._get_static_asset_version(static_dir))
            swapped = js_dir / "app-core.js.new"
            swapped.write_text("function a() { return 2; }\n", encoding="utf-8")
            os.utime(swapped, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(swapped, script)
            after = script.stat()
            self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))
            second = system_module._get_static_asset_version(static_dir)
            self.assertNotEqual(first, second)
            # A new length in the same file at the same time counts as well.
            script.write_text("function a() { return 33; }\n", encoding="utf-8")
            os.utime(script, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertNotEqual(second, system_module._get_static_asset_version(static_dir))

    def test_asset_hash_sees_the_same_file_number_on_another_disk(self):
        """File numbers repeat between disks, so the disk counts too (#4368)."""
        with tempfile.TemporaryDirectory() as static_dir:
            js_dir = Path(static_dir) / "js"
            js_dir.mkdir()
            script = js_dir / "app-core.js"
            script.write_text("function a() { return 1; }\n", encoding="utf-8")
            before = script.stat()
            self.addCleanup(system_module._ASSET_VERSION_CACHE.update, key=None, version=None)
            system_module._ASSET_VERSION_CACHE.update(key=None, version=None)
            first = system_module._get_static_asset_version(static_dir)
            script.write_text("function a() { return 2; }\n", encoding="utf-8")
            os.utime(script, ns=(before.st_atime_ns, before.st_mtime_ns))
            real_stat = os.stat

            def stat_on_another_disk(path, *args, **kwargs):
                info = real_stat(path, *args, **kwargs)
                return SimpleNamespace(st_mode=info.st_mode, st_mtime_ns=info.st_mtime_ns, st_size=info.st_size,
                                       st_ino=info.st_ino, st_dev=info.st_dev + 1)

            with patch.object(system_module.os, "stat", stat_on_another_disk):
                self.assertNotEqual(first, system_module._get_static_asset_version(static_dir))

    def test_index_html_is_cached_until_mtime_or_build_changes(self):
        from unittest.mock import mock_open
        system_module._INDEX_HTML_CACHE.update(key=None, html=None)
        fake = ('<meta name="app-build" content="__APP_BUILD__">'
                '<script src="/static/js/app-core.js?v=__APP_BUILD__"></script>'
                '<script>b !== "__APP_BUILD__"</script>')
        opener = mock_open(read_data=fake)
        with patch("routers.system.open", opener, create=True), \
             patch.object(system_module.os.path, "getmtime", return_value=111.0), \
             patch.object(system_module, "get_runtime_info", return_value={"short_revision": "rev1"}):
            r1 = asyncio.run(system_module.read_index())
            r2 = asyncio.run(system_module.read_index())
            # Second request served from cache — the file is read only once.
            self.assertEqual(1, opener.call_count)
            self.assertEqual(r1.body, r2.body)
            self.assertIn(b'content="rev1"', r1.body)
            self.assertIn(b'?v=rev1', r1.body)
            self.assertNotIn(b'?v=__APP_BUILD__', r1.body)
            # The JS placeholder literal must survive (only the meta + script-src
            # "?v=" query are stamped).
            self.assertIn(b'"__APP_BUILD__"', r1.body)
        # A changed file mtime invalidates the cache -> re-read.
        with patch("routers.system.open", opener, create=True), \
             patch.object(system_module.os.path, "getmtime", return_value=222.0), \
             patch.object(system_module, "get_runtime_info", return_value={"short_revision": "rev1"}):
            asyncio.run(system_module.read_index())
            self.assertEqual(2, opener.call_count)
        system_module._INDEX_HTML_CACHE.update(key=None, html=None)

    def test_system_stats_does_not_block_eta_requests(self):
        async def exercise_requests():
            probe_started = threading.Event()
            release_probe = threading.Event()

            def slow_gpu_probe():
                probe_started.set()
                if not release_probe.wait(timeout=3):
                    raise AssertionError("ETA request could not run while GPU probe was blocked")
                return None

            transport = ASGITransport(app=app_module.app)
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                with patch.object(system_module, "get_gpu_stats", side_effect=slow_gpu_probe), \
                     patch.object(system_module, "check_disk_space", return_value=(True, 10.0)), \
                     patch_family((system_module, julie_gpu_stats), "_get_torch", return_value=None), \
                     patch_family((system_module, julie_gpu_stats), "run_rocm_smi_json", return_value=None), \
                     patch.object(system_module, "system_has_gpu", return_value=(False, None)), \
                     patch.object(system_module, "get_runtime_info",
                                  return_value={"short_revision": "stubbed"}):
                    stats_request = asyncio.create_task(client.get("/api/system/stats"))
                    try:
                        # Only the ETA limit is part of the check. The two 10 s waits
                        # end a hung run and leave time for a busy machine (#4640).
                        probe_ready = await asyncio.to_thread(probe_started.wait, 10)
                        self.assertTrue(probe_ready, "system-stats probe did not start")
                        eta_response = await asyncio.wait_for(
                            client.get("/api/status/eta"), timeout=1
                        )
                    finally:
                        release_probe.set()

                    stats_response = await asyncio.wait_for(stats_request, timeout=10)

            self.assertEqual(200, eta_response.status_code)
            self.assertEqual(200, stats_response.status_code)
            # The stub was used: the real lookup runs git status, which can be slow.
            self.assertEqual({"short_revision": "stubbed"}, stats_response.json()["runtime"])

        asyncio.run(exercise_requests())

    def test_eta_and_task_status_agree_for_a_claimed_unflipped_task(self):
        async def exercise():
            transport = ASGITransport(app=app_module.app)
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                with patch.dict(core_module.process_state, {
                        "benchmark": {"running": False, "status": "idle", "logs": ["starting"]}}), \
                     patch.dict(core_module._task_claims, {
                         "benchmark": {"id": "fixture-claim", "phase": "pending", "lease": None}}):
                    eta = await client.get("/api/status/eta")
                    status = await client.get("/api/status/benchmark")
            return eta, status

        eta_response, status_response = asyncio.run(exercise())
        self.assertEqual(200, eta_response.status_code, eta_response.text)
        self.assertEqual(200, status_response.status_code, status_response.text)
        eta = eta_response.json()
        status = status_response.json()
        self.assertTrue(eta["running"])
        self.assertEqual("benchmark", eta["task"])
        self.assertTrue(status["running"])

    def test_static_status_routes_survive_dynamic_status_route(self):
        async def exercise():
            transport = ASGITransport(app=app_module.app)
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                with patch.object(system_module, "get_runtime_info",
                                  return_value={"short_revision": "static-version"}), \
                     patch.dict(core_module.process_state, {}, clear=True):
                    version = await client.get("/api/status/version")
                    eta = await client.get("/api/status/eta")
            return version, eta

        version_response, eta_response = asyncio.run(exercise())
        self.assertEqual(200, version_response.status_code, version_response.text)
        self.assertEqual("static-version", version_response.json()["short_revision"])
        self.assertEqual(200, eta_response.status_code, eta_response.text)
        self.assertIn("running", eta_response.json())

    def test_gpu_stats_cache_preserves_rocm_fallback_result(self):
        fallback_stats = {
            "allocated_gb": 1.0,
            "reserved_gb": 1.0,
            "total_gb": 8.0,
            "allocated_percent": 12.5,
            "utilization_percent": 25.0,
        }
        with patch.dict(julie_gpu_stats._gpu_stats_cache,
                        {"data": None, "timestamp": 0}, clear=True), \
             patch.object(julie_gpu_stats.time, "time", side_effect=(100.0, 101.0)), \
             patch.object(julie_gpu_stats, "_get_torch", return_value=None), \
             patch.object(julie_gpu_stats, "_gpu_stats_via_rocm_smi",
                          return_value=fallback_stats) as rocm_fallback:
            first = system_module.get_gpu_stats()
            second = system_module.get_gpu_stats()

        self.assertEqual(fallback_stats, first)
        self.assertIs(first, second)
        rocm_fallback.assert_called_once_with()

    def test_runtime_data_dir_ignores_empty_environment_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "expected root")
            os.mkdir(root)
            for override in ("", "   ", "\t\r\n"):
                with self.subTest(override=override), \
                     patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": override}):
                    self.assertEqual(root, utils.get_runtime_data_dir(root))

    def test_gpu_worker_environment_pins_the_admitted_data_root(self):
        spelled = os.path.join('spelled', 'data')
        admitted = os.path.join('admitted', 'data')
        with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': spelled}), \
                patch.object(core_module, 'DATA_DIR', admitted):
            self.assertEqual(admitted, core_module.get_gpu_task_environment(
                {}, {'ALEXANDRIA_DATA_DIR': spelled})['ALEXANDRIA_DATA_DIR'])
            self.assertEqual('isolated', core_module.get_gpu_task_environment(
                {}, {'ALEXANDRIA_DATA_DIR': 'isolated'})['ALEXANDRIA_DATA_DIR'])
            self.assertNotIn('ALEXANDRIA_DATA_DIR',
                             core_module.get_gpu_task_environment({}, {'KEEP': 'value'}))

    def test_voice_design_claims_gpu_before_engine_initialization(self):
        core_module.process_state["audio"]["running"] = True
        try:
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.object(core_module, "DATA_DIR", tmp), \
                 patch.object(core_module.project_manager, "get_engine") as get_engine:
                with self.assertRaises(HTTPException) as raised:
                    asyncio.run(voice_design_module.voice_design_preview(
                        voice_design_module.VoiceDesignPreviewRequest(
                            description="voice", sample_text="text", language="english")))
            self.assertEqual(raised.exception.status_code, 400)
            get_engine.assert_not_called()
        finally:
            core_module.process_state["audio"]["running"] = False

    def test_voice_design_logs_unexpected_failure_and_returns_sanitized_500(self):
        request = voice_design_module.VoiceDesignPreviewRequest(
            description="voice", sample_text="text", language="english")
        with use_private_cpu_fixture_lock(), \
             tempfile.TemporaryDirectory() as tmp, \
             patch.object(core_module, "DATA_DIR", tmp), \
             patch.object(core_module.project_manager, "get_engine",
                          side_effect=RuntimeError("internal model path")), \
             patch.object(voice_design_module.logger, "exception") as log_exception:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(voice_design_module.voice_design_preview(request))

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(
            raised.exception.detail,
            "Voice design preview failed — see server logs for details.")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        log_exception.assert_called_once_with("Voice design preview failed")
        self.assertFalse(core_module.process_state["voice_design"]["running"])

    def test_lora_hyperparameters_are_validated_at_api_boundary(self):
        invalid_values = {
            "epochs": (0, 1001),
            "lr": (0, float("nan"), float("inf"), 1.1),
            "batch_size": (0, 65),
            "lora_r": (0, 1025),
            "lora_alpha": (0, 4097),
            "gradient_accumulation_steps": (0, 1025),
        }
        for field, values in invalid_values.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    lora_module.LoraTrainingRequest(
                        name="x", dataset_id="d", **{field: value})

    def test_builtin_manifest_normalization_skips_bad_entries(self):
        entries = hf_utils._normalize_manifest_entries([
            "bad", {}, {"id": " good ", "name": 42, "final_loss": "bad"}
        ])
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["id"], "good")
        self.assertEqual(entries[0]["name"], "42")
        self.assertIsNone(entries[0]["final_loss"])

    def test_lora_style_attribute_escapes_persisted_content(self):
        html = _read_frontend_source()
        self.assertIn("value=\"${escapeHtml(voiceType === 'lora' ? (config.character_style || '') : '')}\"", html)
        self.assertIn("No downloaded voice matched the known gender; fallback used.", html)
        self.assertIn("Existing recurring voice retained despite a trait mismatch.", html)
        self.assertIn("escapeHtml(sugg.trait_evidence)", html)
        self.assertIn("escapeHtml(config.ref_text || '')", html)
        self.assertIn("escapeHtml(config.ref_audio || '')", html)
        self.assertIn("escapeHtml(config.description || '')", html)
        self.assertNotIn("onclick='downloadBuiltinAdapter(${JSON.stringify(m.id)})'", html)

    def test_queued_cancel_survives_background_start(self):
        key = "_test_claimed_task"
        core_module.process_state[key] = {
            "running": False, "cancel": True, "logs": [], "process": None,
        }
        core_module.GPU_TASKS.add(key)
        try:
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.object(core_module, "DATA_DIR", tmp), \
                 use_private_cpu_fixture_lock():
                core_module.claim_gpu_task(key)
                self.assertFalse(core_module.process_state[key]["cancel"])
                core_module.process_state[key]["cancel"] = True
                observed = []
                core_module._run_claimed_background_task(
                    key, lambda: observed.append(core_module.process_state[key]["cancel"])
                )
                self.assertEqual(observed, [True])
                self.assertFalse(core_module.process_state[key]["running"])
        finally:
            core_module.GPU_TASKS.discard(key)
            core_module.process_state.pop(key, None)

    def test_cancel_escalates_process_group_after_grace_period(self):
        process = SimpleNamespace(pid=123)
        with patch.object(core_module, "_send_signal_tree") as send_signal, \
             patch.object(core_module, "terminate_windows_process_tree") as terminate_tree, \
             patch.object(core_module.time, "monotonic",
                          side_effect=[10.0, 19.9, 20.0, 21.0]):
            requested_at, killed = core_module.apply_cancel_escalation(
                process, None, False)
            requested_at, killed = core_module.apply_cancel_escalation(
                process, requested_at, killed)
            self.assertFalse(killed)
            requested_at, killed = core_module.apply_cancel_escalation(
                process, requested_at, killed)
            core_module.apply_cancel_escalation(process, requested_at, killed)

        if sys.platform == "win32":
            self.assertEqual([signal.SIGTERM],
                             [call.args[1] for call in send_signal.call_args_list])
            terminate_tree.assert_called_once_with(process, force=True)
        else:
            self.assertEqual([signal.SIGTERM, signal.SIGKILL],
                             [call.args[1] for call in send_signal.call_args_list])
            terminate_tree.assert_not_called()
        self.assertTrue(killed)

    def test_active_cancel_arms_escalation_before_signalling(self):
        key = '_test_active_cancel'
        process = SimpleNamespace(pid=123)
        core_module.process_state[key] = {
            'running': True, 'cancel': False, 'process': process,
            'pid': 123, 'paused': False,
        }
        try:
            with patch.object(core_module, '_send_signal_tree') as send_signal:
                result = core_module._cancel_task(key, 'idle', 'exited')
            self.assertEqual('cancel signal sent', result['status'])
            self.assertTrue(core_module.process_state[key]['cancel'])
            send_signal.assert_called_once_with(process, signal.SIGTERM)
        finally:
            core_module.process_state.pop(key, None)

    @unittest.skipUnless(os.name == "posix", "SIGTERM-ignore behavior is POSIX-specific")
    def test_cancel_force_stops_subprocess_that_ignores_sigterm(self):
        state = {"cancel": True, "logs": [], "process": None, "pid": None,
                 "paused": False}
        code = ("import signal,time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "print('ready', flush=True); time.sleep(60)")
        with patch.object(core_module, "CANCEL_TERMINATE_GRACE_SECONDS", 0.1):
            return_code, lines = core_module._stream_subprocess_to_logs(
                [sys.executable, "-c", code], os.getcwd(), state)

        self.assertEqual(-signal.SIGKILL, return_code)
        self.assertEqual(["ready"], lines)

    def test_run_process_returns_the_actual_subprocess_exit_code_after_cleanup(self):
        key = "_test_subprocess_result"
        state = {"running": True, "logs": [], "cancel": False, "process": None, "status": "running"}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(core_module.process_state, {key:state}), \
             patch.object(core_module, "_init_task_log", return_value=os.path.join(tmp, "run.log")):
            for code in (0, 17):
                result = core_module.run_process([sys.executable, "-c", f"raise SystemExit({code})"], key)
                self.assertEqual(code, result)
                self.assertFalse(state["running"])
                self.assertIsNone(state["process"])
                self.assertEqual("done" if code == 0 else "failed", state["status"])

    def test_subprocess_log_replaces_invalid_utf8_and_drains(self):
        state = {"cancel": False, "logs": [], "process": None, "pid": None,
                 "paused": False}
        code = "import sys; sys.stdout.buffer.write(b'first\\xff\\nsecond\\n')"
        return_code, lines = core_module._stream_subprocess_to_logs(
            [sys.executable, "-c", code], os.getcwd(), state)
        self.assertEqual(0, return_code)
        self.assertEqual(["first\ufffd", "second"], lines)

    def test_safe_subpath_rejects_base_directory_itself(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(HTTPException) as raised:
                core_module._safe_subpath(root, ".")
            self.assertEqual(400, raised.exception.status_code)
            self.assertEqual(os.path.realpath(os.path.join(root, "child")),
                             core_module._safe_subpath(root, "child"))

    def test_failed_claimed_task_releases_running_state(self):
        key = "_test_failed_task"
        core_module.process_state[key] = {"running": True, "logs": [], "process": None}
        try:
            with tempfile.TemporaryDirectory() as history_dir, \
                 patch.object(core_module, "RUN_HISTORY_DIR", history_dir):
                core_module._run_claimed_background_task(
                    key, lambda: (_ for _ in ()).throw(OSError("launch failed"))
                )
            self.assertFalse(core_module.process_state[key]["running"])
            self.assertIn("launch failed", core_module.process_state[key]["logs"][-1])
        finally:
            core_module.process_state.pop(key, None)

    def test_oversized_upload_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "upload.bin")
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(core_module._save_upload_limited(
                    _Upload([b"1234", b"5678"]), path, 6
                ))
            self.assertEqual(raised.exception.status_code, 413)
            self.assertFalse(os.path.exists(path))

    def test_preparer_rejects_unimplemented_skip_before_startup(self):
        config = {
            "audio_filename": "book.wav",
            "output_filename": "dataset.zip",
            "skip_annotation": True,
        }
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(preparer_module.preparer_start(
                None, json.dumps(config), None, None
            ))
        self.assertEqual(raised.exception.status_code, 400)

    def test_preparer_prefers_its_isolated_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            isolated = os.path.join(tmp, "python")
            Path(isolated).touch()
            with patch.object(preparer_module, "PREPARER_ENV_PYTHON", isolated), \
                 patch.object(preparer_module, "_load_voicelab_config",
                              return_value={"rocm_python": "/voice-lab/python"}), \
                 patch.object(preparer_module, "_validate_voicelab_path"):
                self.assertEqual(
                    isolated, preparer_module._resolve_preparer_interpreter())

    def test_preparer_interpreter_override_is_explicit_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            override = os.path.join(tmp, "python")
            Path(override).touch()
            with patch.dict(os.environ, {"ALEXANDRIA_PREPARER_PYTHON": override}), \
                 patch.object(preparer_module, "PREPARER_ENV_PYTHON",
                              "/installed/preparer/python"), \
                 patch.object(preparer_module, "_validate_voicelab_path") as validate:
                resolved = preparer_module._resolve_preparer_interpreter()

        self.assertEqual(override, resolved)
        validate.assert_called_once_with(override, "preparer_python")

    def test_preparer_falls_back_to_voicelab_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = os.path.join(tmp, "python")
            Path(legacy).touch()
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(preparer_module, "PREPARER_ENV_PYTHON",
                              os.path.join(tmp, "missing-python")), \
                 patch.object(preparer_module, "_load_voicelab_config",
                              return_value={"rocm_python": legacy}), \
                 patch.object(preparer_module, "_validate_voicelab_path"):
                self.assertEqual(
                    legacy, preparer_module._resolve_preparer_interpreter())

    def test_preparer_diarization_token_stays_out_of_command_line(self):
        token = preparer_module.SecretStr("hf_private")

        args = preparer_module.get_preparer_diarization_args(False, True)
        env = preparer_module.get_preparer_subprocess_env(token)

        self.assertEqual(["--auto-detect-speakers"], args)
        self.assertNotIn("hf_private", args)
        self.assertEqual("hf_private", env["HF_TOKEN"])

    def test_preparer_diarization_requires_token_before_startup(self):
        with patch.dict(os.environ, {}, clear=True), \
             self.assertRaises(HTTPException) as raised:
            preparer_module.ensure_preparer_diarization_token(
                True, False, None)
        self.assertEqual(400, raised.exception.status_code)

    def test_explicit_diarization_wins_over_auto_detection(self):
        self.assertEqual(
            ["--diarize"],
            preparer_module.get_preparer_diarization_args(True, True),
        )

    def test_voicelab_default_interpreter_is_the_running_one(self):
        # app/env carries the Voice Lab stack now, so the default is the
        # interpreter that is running - never a guessed sibling path that may
        # not resolve. The preflight probe still reports what it lacks.
        value = core_module.VOICELAB_DEFAULTS["rocm_python"]
        self.assertEqual(value, sys.executable)
        self.assertTrue(os.path.isfile(value) and os.access(value, os.X_OK))

    def test_voicelab_stage_scripts_ship_with_this_repo(self):
        # train/profile run scripts this repo owns; Voice Lab has no setting to
        # point them elsewhere, so a miss is a broken install.
        for fname in ("audit_voice_datasets.py", "batch_train_lora.py", "evaluate_lora.py", "voice_profiler.py",
                      "voice_analysis.py", "name_voices.py"):
            self.assertTrue(
                os.path.isfile(os.path.join(core_module.ROOT_DIR, "tools", "voice_lab", fname)),
                f"{fname} must ship with this repo",
            )

    # ── Ensemble ("X and Y" lines voiced by several characters at once) ──

    def _write_tone(self, path, seconds, freq=220.0, sr=24000):
        t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
        sf.write(path, (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)
        return path

    def test_voice_category_routes_ensemble(self):
        self.assertEqual(tts_module.voice_category({"type": "ensemble"}), "ensemble")

    def test_mix_to_unison_aligns_and_mixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._write_tone(os.path.join(tmp, "a.wav"), 1.0, 220.0)
            b = self._write_tone(os.path.join(tmp, "b.wav"), 1.2, 330.0)
            out = os.path.join(tmp, "out.wav")
            tts_module.mix_to_unison([a, b], out)

            mixed, sr = sf.read(out)
            longest = max(len(sf.read(p)[0]) for p in (a, b))
            # Aligned to the longest clip: they start and end together.
            self.assertEqual(len(mixed), longest)
            # Mixing must not clip.
            self.assertLessEqual(float(np.abs(mixed).max()), 1.0)
            # Both voices must actually be present, not one silently dropped.
            spectrum = np.abs(np.fft.rfft(mixed))
            freqs = np.fft.rfftfreq(len(mixed), 1 / sr)
            for expected in (220.0, 330.0):
                band = spectrum[(freqs > expected - 15) & (freqs < expected + 15)]
                self.assertGreater(band.max(), spectrum.mean() * 10,
                                   f"{expected}Hz voice missing from the mix")

    def test_mix_to_unison_leaves_extreme_outlier_unstretched(self):
        # Stretching a 3x-shorter clip that far smears it audibly; drifting is
        # the better failure. Output still spans the longest clip.
        with tempfile.TemporaryDirectory() as tmp:
            short = self._write_tone(os.path.join(tmp, "s.wav"), 1.0)
            long = self._write_tone(os.path.join(tmp, "l.wav"), 3.0)
            out = os.path.join(tmp, "out.wav")
            tts_module.mix_to_unison([short, long], out, max_stretch=1.35)
            self.assertEqual(len(sf.read(out)[0]), len(sf.read(long)[0]))

    def _ensemble_engine(self):
        return tts_module.TTSEngine({"tts": {}})

    def test_ensemble_renders_each_member_with_its_own_voice(self):
        # The point of the feature: members are ordinary speaker keys, so a
        # member that already has a LoRA is rendered through its LoRA.
        engine = self._ensemble_engine()
        engine._mode = "local"
        voice_config = {
            "Delna and Vunaro": {"type": "ensemble", "members": ["Delna", "Vunaro"]},
            "Delna": {"type": "lora", "adapter_path": "delna.safetensors"},
            "Vunaro": {"type": "custom", "voice": "Ryan"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            rendered = []

            def fake_generate_voice(text, instruct, speaker, cfg, path):
                rendered.append(speaker)
                self._write_tone(path, 1.0 + 0.1 * len(rendered))
                return True

            out = os.path.join(tmp, "out.wav")
            with patch.object(engine, "generate_voice", side_effect=fake_generate_voice):
                ok = engine.generate_ensemble_voice(
                    "Together!", "", voice_config["Delna and Vunaro"], voice_config, out)
            self.assertTrue(ok)
            self.assertEqual(rendered, ["Delna", "Vunaro"])
            self.assertTrue(os.path.isfile(out))

    def test_ensemble_rejects_nested_ensemble(self):
        # Must fail loudly rather than recurse forever.
        engine = self._ensemble_engine()
        voice_config = {
            "A": {"type": "ensemble", "members": ["B"]},
            "B": {"type": "ensemble", "members": ["A"]},
        }
        with self.assertRaises(ValueError) as raised:
            engine.generate_ensemble_voice("hi", "", voice_config["A"], voice_config, "x.wav")
        self.assertIn("nested", str(raised.exception))

    def test_ensemble_rejects_unknown_or_empty_members(self):
        engine = self._ensemble_engine()
        with self.assertRaises(ValueError):
            engine.generate_ensemble_voice(
                "hi", "", {"type": "ensemble", "members": ["Ghost"]}, {"Real": {}}, "x.wav")
        with self.assertRaises(ValueError):
            engine.generate_ensemble_voice(
                "hi", "", {"type": "ensemble", "members": []}, {}, "x.wav")

    def test_generate_batch_routes_ensemble_to_sequential_path(self):
        engine = self._ensemble_engine()
        voice_config = {
            "Duo": {"type": "ensemble", "members": ["X"]},
            "X": {"type": "custom"},
        }
        chunks = [{"index": 0, "text": "hi", "instruct": "", "speaker": "Duo"}]
        # generate_batch clears the GPU cache after each bucket, which imports
        # torch. Production always has it (install.js declares bundle "ai"), but
        # CI deliberately installs without it, so stand torch in here.
        with patch.object(engine, "_sequential_ensemble",
                          return_value={"completed": [0], "failed": []}) as seq, \
                patch.dict(sys.modules, {"torch": self._fake_torch(8 * 10**9)}):
            results = engine.generate_batch(chunks, voice_config, "/tmp")
        seq.assert_called_once()
        self.assertEqual(results["completed"], [0])

    def test_generate_batch_uses_dynamic_narrator_config_for_each_chunk(self):
        engine = self._ensemble_engine()
        voice_config = {
            "NARRATOR": {
                "type": "custom", "voice": "Ryan", "narrator_strategy": "focus",
            },
            "HERO": {"type": "custom", "voice": "Serena"},
        }
        rendered = []

        def fake_generate_voice(text, instruct, speaker, cfg, path):
            rendered.append((speaker, cfg[speaker]["voice"]))
            Path(path).write_bytes(b"wav")
            return True

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                engine, "generate_voice", side_effect=fake_generate_voice):
            results = engine.generate_batch([
                {"index": 0, "text": "A calm scene.", "instruct": "", "speaker": "NARRATOR",
                 "focus_speaker": "HERO"},
            ], voice_config, tmp)

        self.assertEqual({"completed": [0], "failed": []}, results)
        self.assertEqual([("NARRATOR", "Serena")], rendered)

    def test_project_batch_preserves_narrator_selection_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm = project_module.ProjectManager(tmp)
            Path(pm.voice_config_path).write_text(json.dumps({"NARRATOR": {"type": "custom"}}), encoding="utf-8")
            chunks = [{"index": 0, "text": "A scene.", "speaker": "NARRATOR",
                       "focus_speaker": "HERO", "narrator_version": "dramatic"}]
            captured = []
            fake_engine = SimpleNamespace(generate_batch=lambda batch, *_args: (
                captured.extend(batch) or {"completed": [0], "failed": []}))
            pm.save_chunks(chunks)
            with patch.object(pm, "get_engine", return_value=fake_engine), \
                    patch.object(pm, "_finalize_completed_chunk", return_value=("completed", 0, "ok")):
                result = pm.generate_chunks_batch([0], batch_size=1)
            self.assertEqual([0], result["completed"])
            self.assertEqual("HERO", captured[0]["focus_speaker"])
            self.assertEqual("dramatic", captured[0]["narrator_version"])

    def test_tts_engine_reads_configured_max_new_tokens(self):
        self.assertEqual(
            tts_module.TTSEngine({"tts": {"max_new_tokens": 4096}})._max_new_tokens, 4096)
        self.assertEqual(tts_module.TTSEngine({"tts": {}})._max_new_tokens, 2048)

    def test_tts_custom_warmup_retries_failure_and_runs_once_after_success(self):
        engine = tts_module.TTSEngine({"tts": {}})
        failed_model = SimpleNamespace(generate_custom_voice=Mock(
            side_effect=RuntimeError("warmup failed")))
        self.assertFalse(engine.ensure_custom_warmup(failed_model))
        self.assertTrue(engine._custom_warmup_needed)

        working_model = SimpleNamespace(generate_custom_voice=Mock())
        self.assertTrue(engine.ensure_custom_warmup(working_model))
        self.assertTrue(engine.ensure_custom_warmup(working_model))
        working_model.generate_custom_voice.assert_called_once()
        self.assertFalse(engine._custom_warmup_needed)

    def test_tts_benchmark_builds_nested_engine_config_without_mutation(self):
        original = {"language": "Spanish", "max_new_tokens": 4096}
        result = tts_benchmark_module.get_benchmark_engine_config(original)

        self.assertEqual({"language": "Spanish", "max_new_tokens": 4096}, original)
        self.assertEqual("local", result["tts"]["mode"])
        self.assertEqual("Spanish", result["tts"]["language"])
        self.assertEqual(4096, result["tts"]["max_new_tokens"])

    def _fake_torch(self, free_bytes):
        """Minimal torch stand-in, so the estimate is exercised without a GPU:
        _estimate_max_batch_size imports torch inside the function, so injecting
        sys.modules is enough to control mem_get_info."""
        torch = SimpleNamespace()
        torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda device: (free_bytes, free_bytes),
            memory_reserved=lambda device: 0,
            memory_allocated=lambda device: 0,
            empty_cache=lambda: None,
        )
        return torch

    def _max_batch_for(self, max_new_tokens):
        engine = tts_module.TTSEngine({"tts": {"max_new_tokens": max_new_tokens}})
        model = SimpleNamespace(model=SimpleNamespace(talker=SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=24, num_key_value_heads=4,
                                   hidden_size=1024, num_attention_heads=16))))
        with patch.dict(sys.modules, {"torch": self._fake_torch(8 * 10**9)}):
            return engine._estimate_max_batch_size(model, max_text_chars=300)

    def test_batch_estimate_uses_configured_max_new_tokens(self):
        # The estimator and the generate calls must read ONE value. If the
        # estimator kept assuming 2048 while generation used a larger cap, it
        # would under-count VRAM per sequence and over-size the batch -> OOM.
        low = self._max_batch_for(2048)
        high = self._max_batch_for(8192)
        self.assertGreater(low, high,
                           "a larger max_new_tokens must shrink the estimated batch")

    def test_tts_has_no_hardcoded_max_new_tokens(self):
        # Two independent 2048 literals (estimator default + generate calls) are
        # exactly the drift this consolidation removes; keep them from returning.
        source = Path(__file__).resolve().parent.parent.joinpath("tts.py").read_text(encoding="utf-8")
        # assertFalse, not assertNotIn: the latter dumps all of tts.py on failure.
        self.assertFalse("max_new_tokens=2048" in source,
                         "tts.py must read max_new_tokens from config, not hardcode it")

    def test_voicelab_start_reports_unconfigured_rocm_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(core_module.VOICELAB_DEFAULTS,
                       zips_dir=tmp, rocm_python="")
            report = voicelab_module._build_voicelab_preflight(
                voicelab_module.VoiceLabRequest(stages=["train"]), cfg)
        self.assertIn("interpreter_missing",
                      [finding["code"] for finding in report["blockers"]])

    def test_voicelab_preflight_is_read_only_sanitized_and_stage_specific(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(voicelab_module, "_probe_voicelab_interpreter",
                          return_value={"python": "3.10", "torch": "2.7+rocm", "hip": "6.3",
                                        "gpu": "AMD Test", "vram": [12 * 1024**3, 16 * 1024**3],
                                        "deps": {"librosa": True, "peft": True}}), \
             patch.object(voicelab_module.shutil, "disk_usage",
                          return_value=SimpleNamespace(free=20 * 1024**3)):
            os.makedirs(os.path.join(tmp, "_deduped"))
            Path(tmp, "_deduped", "voice.zip").write_bytes(b"zip")
            cfg = dict(core_module.VOICELAB_DEFAULTS,
                       zips_dir=tmp, rocm_python=sys.executable)
            report = voicelab_module._build_voicelab_preflight(
                voicelab_module.VoiceLabRequest(stages=["train"]), cfg)
        self.assertTrue(report["ready"])
        self.assertEqual(1, report["dataset"]["deduped_count"])
        self.assertNotIn(tmp, json.dumps({key: value for key, value in report.items()
                                         if not key.startswith("_")}))

    def test_voicelab_start_rejects_stale_preflight_before_gpu_claim(self):
        request = voicelab_module.VoiceLabRequest(
            stages=["train"], preflight_id="old")
        report = {"preflight_id": "new", "blockers": [], "_zips_dir": "/zips",
                  "_profiler_model": ""}
        with patch.object(voicelab_module, "_build_voicelab_preflight", return_value=report), \
             patch_family((core_module, voicelab_module), "claim_gpu_task") as claim:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(voicelab_module.voicelab_start(request, None))
        self.assertEqual(409, raised.exception.status_code)
        claim.assert_not_called()

    def test_voicelab_request_rejects_unbounded_training_values(self):
        for values in ({"target_loss": 0}, {"target_loss": 101},
                       {"max_epochs": 0}, {"max_epochs": 101},
                       {"lora_r": 0}, {"lora_r": 1025},
                       {"device": "vulkan"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                voicelab_module.VoiceLabRequest(**values)

    def test_device_normalization_canonicalizes_amd_and_preserves_cuda_index(self):
        self.assertEqual("cuda", device_utils.normalize_device(" ROCm "))
        self.assertEqual("cuda", device_utils.normalize_device("hip"))
        self.assertEqual("cuda:2", device_utils.normalize_device("CUDA:2"))
        self.assertEqual("cuda", voicelab_module.VoiceLabRequest(
            stages=["train"], device=" ROCm ").device)

    def test_device_normalization_refuses_a_number_that_is_no_device_index(self):
        """#3817: isdigit() accepts "²", and int() then stopped on it and on 4,301 digits."""
        for device in ("cuda:²", "cuda:٣", "cuda:３", "cuda:" + "1" * 4301, "cuda:1000", "cuda:", "cuda:-1", "cuda:1 2"):
            with self.subTest(device=device[:12]):
                with self.assertRaisesRegex(ValueError, "^Unsupported device"):
                    device_utils.normalize_device(device)
                with self.assertRaises(ValueError):
                    voicelab_module.VoiceLabRequest(device=device)
        for device, index in (("cuda:0", 0), ("CUDA:7 ", 7), ("cuda:127", 127)):
            with self.subTest(device=device):
                self.assertEqual(index, device_utils.get_cuda_device_index(device_utils.normalize_device(device)))

    def test_voicelab_passes_canonical_device_to_all_device_aware_stages(self):
        request = voicelab_module.VoiceLabRequest(
            stages=["dedup", "train", "evaluate"], device="hip")
        cfg = {"rocm_python": "/python", "profiler_model": "",
               "epub_dirs": []}

        steps = voicelab_module._voicelab_build_commands(request, cfg, "/zips")

        for stage, command, _cwd, _env in steps:
            with self.subTest(stage=stage):
                index = command.index("--device")
                self.assertEqual("cuda", command[index + 1])

    def test_voicelab_config_ignores_invalid_stored_shapes(self):
        defaults = {"rocm_python": "python", "profiler_model": "model",
                    "epub_dirs": ["books"], "zips_dir": "zips"}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            Path(path).write_text(json.dumps({"rocm_python": 7,
                                              "profiler_model": [],
                                              "epub_dirs": ["valid", 9],
                                              "zips_dir": {}}), encoding="utf-8")
            with patch.object(core_module, "VOICELAB_CONFIG_PATH", path), \
                 patch.object(core_module, "VOICELAB_DEFAULTS", defaults):
                loaded = core_module._load_voicelab_config()

        self.assertEqual(defaults, loaded)
        self.assertIsNot(defaults["epub_dirs"], loaded["epub_dirs"])

    def test_voicelab_preflight_is_dispatched_off_event_loop(self):
        calls = []

        async def fake_to_thread(function, *args):
            calls.append((function, args))
            return {}

        cfg = {"rocm_python": sys.executable, "profiler_model": "",
               "epub_dirs": [], "zips_dir": ""}
        with patch.object(voicelab_module, "_load_voicelab_config", return_value=cfg), \
             patch.object(voicelab_module.asyncio, "to_thread", side_effect=fake_to_thread):
            result = asyncio.run(voicelab_module.voicelab_get_config())

        self.assertEqual(1, len(calls))
        self.assertIs(voicelab_module._run_profiler_preflight, calls[0][0])
        self.assertTrue(result["checks"]["profiler_environment"])

    def test_voicelab_runtime_revalidation_detects_missing_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            error = voicelab_module._revalidate_voicelab_runtime(
                tmp, os.path.join(tmp, "missing-python"), "", ["train"])
        self.assertIsNotNone(error)
        self.assertIn("not found or not executable", error.detail)

    def test_pair_write_rolls_back_first_file_when_second_replace_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = os.path.join(tmp, "first.json"), os.path.join(tmp, "second.json")
            Path(first).write_text('{"old": 1}', encoding="utf-8")
            Path(second).write_text('{"old": 2}', encoding="utf-8")
            real_replace = os.replace
            def fail_second(src, dst):
                if dst == second and os.path.basename(src).startswith(".pair-"):
                    raise OSError("disk failure")
                return real_replace(src, dst)
            with patch.object(utils.os, "replace", side_effect=fail_second):
                with self.assertRaises(OSError):
                    utils.atomic_json_write_pair({"new": 1}, first, {"new": 2}, second)
            self.assertEqual(json.loads(Path(first).read_text()), {"old": 1})
            self.assertEqual(json.loads(Path(second).read_text()), {"old": 2})

    def test_saved_book_metadata_preserves_original_identity(self):
        with tempfile.TemporaryDirectory() as tmp, \
            patch.object(core_module, "SCRIPTS_DIR", tmp):
            utils.atomic_json_write({"book_id": "original-upload"},
                                    core_module._saved_book_meta_path("volume-1"))
            self.assertEqual(core_module._get_saved_book_id("volume-1"), "original-upload")

    def test_saved_book_metadata_is_not_listed_as_a_script(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scripts_library_module, "SCRIPTS_DIR", tmp):
            Path(tmp, "volume-1.json").write_text("[]", encoding="utf-8")
            Path(tmp, "volume-1.meta.json").write_text('{"book_id":"original"}', encoding="utf-8")
            Path(tmp, "volume-1.json.generation_checkpoint.json").write_text("{}", encoding="utf-8")
            Path(tmp, "volume-1.json.generation_quality.json").write_text("{}", encoding="utf-8")
            listed = asyncio.run(scripts_library_module.list_saved_scripts())
        self.assertEqual([item["name"] for item in listed], ["volume-1"])

    def test_delete_saved_script_removes_generation_companions(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "book.json")
            quality = Path(str(script) + ".generation_quality.json")
            generation_checkpoint = Path(str(script) + ".generation_checkpoint.json")
            script.write_text("[]", encoding="utf-8")
            quality.write_text("{}", encoding="utf-8")
            generation_checkpoint.write_text("{}", encoding="utf-8")
            with patch.object(scripts_library_module, "SCRIPTS_DIR", tmp), \
                 patch.object(scripts_library_module, "_saved_book_meta_path",
                              return_value=str(Path(tmp, "book.meta.json"))), \
                 patch.object(scripts_library_module, "_checkpoint_path",
                              return_value=str(Path(tmp, "book.review_checkpoint.json"))):
                asyncio.run(scripts_library_module.delete_script("book"))
            self.assertFalse(script.exists())
            self.assertFalse(quality.exists())
            self.assertFalse(generation_checkpoint.exists())

    def test_runtime_data_dir_isolates_mutable_app_paths(self):
        root = Path(__file__).resolve().parent.parent.parent
        code = (
            "import core; print(core.DATA_DIR); print(core.SCRIPT_PATH); "
            "print(core.VOICE_LIBRARY_PATH); print(core.CONFIG_PATH); print(core.UPLOADS_DIR)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, ALEXANDRIA_DATA_DIR=tmp)
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=root / "app", env=env,
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            paths = [Path(line) for line in result.stdout.splitlines() if line.strip()]
            self.assertTrue(paths)
            for path in paths:
                self.assertTrue(utils.is_path_inside(path, tmp), path)

    def test_lora_cancel_idle_reports_not_running(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(lora_module.lora_cancel_training())
        self.assertEqual(raised.exception.status_code, 400)
