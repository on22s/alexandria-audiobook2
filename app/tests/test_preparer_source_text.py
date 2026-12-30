"""The Preparer and Compare read a TXT without damage, and refuse a file that is no book text (#4652, #4653)."""
import asyncio
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
import zipfile
import zlib

from fastapi import BackgroundTasks, HTTPException, UploadFile
from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
import alexandria_compare as compare
from audio_channel_staging import AudioChannelStaging
import core
from routers import preparer
from tests import hypothesis_profile  # noqa: F401 - install the shared test profile
import zanoba_preparer_annotation

ROOT = Path(__file__).resolve().parents[2]
STORY = ("“It’s the harbour that keeps us here,” Mara said — quietly.\n"
         "She carried the lamp past the café… and nobody answered.\n") * 40
JAPANESE = "小さな船が静かな海を渡っていきました。港では子どもたちが手を振っています。明日は何をしようかな。"
PDF = (b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n"
       + zlib.compress(STORY.encode()) + b"\nendstream\nendobj\n%%EOF")
FORMATS = r"EPUB \(\.epub\), TXT \(\.txt\) and Markdown \(\.md\)"


def get_zip_bytes():
    with io.BytesIO() as raw:
        with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", STORY)
        return raw.getvalue()


# No decoder reads these as text. The last two are valid Windows-1252, but only with a NUL beside the letters.
UNREADABLE = {
    "one undefined Windows-1252 byte": STORY.encode("cp1252") + b"\x81",
    "UTF-8 cut inside a letter": STORY.encode() + "é".encode()[:1],
    "UTF-16 cut inside a letter": STORY.encode("utf-16")[:-1],
    "a PDF with the wrong name": PDF,
    "a DOCX with the wrong name": get_zip_bytes(),
    "every byte": bytes(range(256)),
    "Japanese UTF-16 without a signature": (JAPANESE + "\n").encode("utf-16-le") * 40,
    "the start of a PNG": b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x10",
}


class SourceFileCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, raw, name="book.txt"):
        path = self.folder / name
        path.write_bytes(raw)
        return str(path)


class LoadSourceTests(SourceFileCase):
    def test_the_same_story_reads_the_same_in_every_common_encoding(self):
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "utf-16", "utf-16-le", "utf-16-be"):
            for newline in ("\n", "\r\n", "\r"):
                with self.subTest(encoding=encoding, newline=newline):
                    raw = STORY.replace("\n", newline).encode(encoding)
                    self.assertEqual(STORY, alignment.load_source(self.write(raw)))

    def test_a_windows_1252_book_gives_the_dataset_undamaged_words(self):
        source = self.write(STORY.encode("cp1252"))
        state = zanoba_preparer_annotation._build_source_state(source, no_auto_anchor=True)
        self.assertEqual("“It’s the harbour that keeps us here,” Mara said".split(), state["orig_display"][:9])
        heard = alignment.to_words("It's the harbour that keeps us here Mara said")
        self.assertEqual((0, 9, 1.0), alignment.find_best_match(heard, state["orig_match"], 0)[:3])

    def test_a_replacement_character_that_the_book_itself_holds_stays(self):
        text = "The sign read \ufffd and nobody could say why.\n"
        self.assertEqual(text, alignment.load_source(self.write(text.encode())))

    def test_unreadable_text_is_refused_and_never_replaced(self):
        for name, raw in UNREADABLE.items():
            with self.subTest(name), self.assertRaisesRegex(alignment.EpubMarkupRefusal, "Save it as UTF-8"):
                alignment.load_source(self.write(raw))

    def test_another_file_format_is_refused_by_its_name(self):
        for name in ("book.pdf", "BOOK.PDF", "book.docx", "book.txt.pdf", "book.mobi", "book"):
            with self.subTest(name), self.assertRaisesRegex(alignment.EpubMarkupRefusal, FORMATS):
                alignment.load_source(self.write(STORY.encode(), name))

    def test_supported_text_names_are_read_in_any_case(self):
        for name in ("book.txt", "BOOK.TXT", "book.md", "Book.v2.Txt"):
            with self.subTest(name):
                self.assertEqual(STORY, alignment.load_source(self.write(STORY.encode(), name)))
        with patch.object(alignment, "load_epub", return_value="from the EPUB reader"):
            self.assertEqual("from the EPUB reader", alignment.load_source(self.write(b"", "BOOK.EPUB")))

    def test_both_command_line_tools_stop_with_the_reason(self):
        rows = self.write(b'{"text": "It\'s the harbour"}\n', "metadata.jsonl")
        for name, raw, reason in (("book.pdf", PDF, FORMATS), ("book.txt", PDF, "Save it as UTF-8")):
            source = self.write(raw, name)
            with self.subTest("compare", name=name), self.assertRaisesRegex(SystemExit, reason), \
                    patch("builtins.input", side_effect=AssertionError("Compare asked about a file it cannot read")), \
                    patch.object(sys, "argv", ["compare", "--jsonl", rows, "--source", source,
                                               "--output", str(self.folder / "out.jsonl")]):
                compare.main()
            with self.subTest("preparer", name=name), self.assertRaisesRegex(SystemExit, reason):
                zanoba_preparer_annotation._build_source_state(source, no_auto_anchor=True)
        self.assertFalse((self.folder / "out.jsonl").exists())

    def test_a_command_line_tool_reads_legacy_text_with_only_the_root_on_its_path(self):
        # The dense opening makes the detector miss. The decoder then imports a second app module.
        japanese = (("「一、二、三、四。」" * 5 + JAPANESE * 120)[:3200]) * 5
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for text, encoding in ((STORY, "cp1252"), (STORY, "utf-16"), (japanese, "shift_jis")):
            with self.subTest(encoding=encoding):
                run = subprocess.run(
                    [sys.executable, "-c", "import sys, alexandria_alignment as a; "
                     "sys.stdout.buffer.write(a.load_source(sys.argv[1]).encode())",
                     self.write(text.encode(encoding))],
                    cwd=ROOT, env=env, capture_output=True, timeout=60)
                self.assertEqual(0, run.returncode, run.stderr.decode(errors="replace"))
                self.assertEqual(text, run.stdout.decode())


class LoadSourcePropertyTests(unittest.TestCase):
    def load(self, raw):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "book.txt")
            path.write_bytes(raw)
            return alignment.load_source(str(path))

    @given(st.lists(st.lists(st.sampled_from("the lamp harbour keeps nobody quietly past river It’s didn’t".split()),
                             min_size=3, max_size=8), min_size=1, max_size=6),
           st.sampled_from(("utf-8", "utf-8-sig", "cp1252", "utf-16")), st.sampled_from(("\n", "\r\n", "\r")))
    @example([["It’s", "the", "harbour"]], "cp1252", "\n")
    @example([["It’s", "the", "harbour"]], "utf-16", "\r\n")
    def test_how_a_book_was_saved_never_changes_its_words(self, sentences, encoding, newline):
        text = "".join(f"“{' '.join(words)},” she said — once…\n" for words in sentences)
        self.assertEqual(text, self.load(text.replace("\n", newline).encode(encoding)))

    @given(st.binary(max_size=200))
    @example("“It’s the harbour".encode("cp1252") + b"\x81")
    @example("“It’s the harbour".encode("utf-16")[:-1])
    @example("The sign read \ufffd.".encode())
    def test_loading_never_adds_a_replacement_character(self, raw):
        try:
            text = self.load(raw)
        except alignment.EpubMarkupRefusal:
            return
        self.assertNotIn("\0", text)
        in_the_book = any("\ufffd".encode(codec) in raw for codec in ("utf-8", "utf-16-le", "utf-16-be"))
        self.assertTrue("\ufffd" not in text or in_the_book, ascii(text))


class PreparerStartSourceTests(SourceFileCase):
    def setUp(self):
        super().setUp()
        self.uploads = self.folder / "uploads"
        self.uploads.mkdir()
        state = copy.deepcopy(core.process_state)
        for row in state.values():
            row["running"] = False
        for context in (
                patch.object(core, "process_state", state), patch.object(preparer, "process_state", state),
                patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}),
                patch.object(core, "DATA_DIR", str(self.folder)),
                patch.object(core, "acquire_gpu_lock", return_value=None),
                patch.object(preparer, "UPLOADS_DIR", str(self.uploads)),
                patch.object(preparer, "PREPARER_OUTPUT_DIR", str(self.folder)),
                patch.object(preparer, "ensure_preparer_can_start", AsyncMock(return_value=sys.executable)),
                patch.object(preparer, "_get_preparer_path_error", return_value=None),
                patch.object(preparer, "check_disk_space", return_value=(True, 100)),
                patch.object(preparer, "_run_claimed_background_task", side_effect=lambda name, run: run())):
            context.start()
            self.addCleanup(context.stop)
        stream = patch.object(preparer, "_stream_subprocess_to_logs", return_value=(0, []))
        self.stream = stream.start()
        self.addCleanup(stream.stop)

    def start(self, name, raw, config_name=None, preview_token=""):
        """Start one book. Return the command that the Preparer would run."""
        config = {"model": "model.gguf", "audio_filename": "book.wav", "source_filename": config_name}
        tasks = BackgroundTasks()

        async def run():
            response = await preparer.preparer_start(
                tasks, json.dumps(config),
                None if preview_token else UploadFile(io.BytesIO(b"audio"), filename="book.wav"),
                UploadFile(io.BytesIO(raw), filename=name), preview_token)
            self.assertEqual({"status": "started"}, response)
            await tasks()
        asyncio.run(run())
        return self.stream.call_args.args[0]

    def get_refusal(self, *args):
        with self.assertRaises(HTTPException) as refused:
            self.start(*args)
        self.assertEqual(400, refused.exception.status_code)
        self.assertEqual({}, core._task_claims)
        self.stream.assert_not_called()
        return refused.exception.detail

    def test_another_format_is_refused_before_any_upload_is_saved(self):
        with patch.object(preparer, "_save_upload_limited", wraps=preparer._save_upload_limited) as save:
            for args in (("story.pdf", PDF), ("STORY.PDF", PDF), ("story.docx", get_zip_bytes()), ("story", b"Text."),
                         ("story.txt", PDF, "story.pdf"), ("story.pdf. ", PDF)):
                with self.subTest(args[0]):
                    self.assertRegex(self.get_refusal(*args), FORMATS)
        save.assert_not_awaited()
        self.assertEqual([], list(self.uploads.iterdir()))

    def test_unreadable_text_is_refused_before_the_run_and_keeps_the_earlier_upload(self):
        earlier = self.uploads / "story.txt"
        earlier.write_bytes(b"earlier upload")
        for name, raw in UNREADABLE.items():
            with self.subTest(name):
                self.assertIn("Save it as UTF-8", self.get_refusal("story.txt", raw))
                self.assertEqual([earlier], list(self.uploads.iterdir()))
                self.assertEqual(b"earlier upload", earlier.read_bytes())

    def test_refused_text_keeps_the_previewed_audio_for_the_next_start(self):
        token, previewed = AudioChannelStaging(self.uploads).create_stage("book.wav", "preparer")
        previewed.write_bytes(b"previewed audio")
        self.assertIn("Save it as UTF-8", self.get_refusal("story.txt", UNREADABLE["every byte"], None, token))
        self.start("story.txt", STORY.encode(), None, token)
        self.assertEqual(b"previewed audio", (self.uploads / "book.wav").read_bytes())

    def test_supported_sources_start_and_reach_the_run_unchanged(self):
        for name, raw in (("story.txt", STORY.encode("cp1252")), ("STORY.TXT", STORY.encode("utf-16")),
                          ("story.md", STORY.encode()), ("story.epub", UNREADABLE["every byte"]), ("story.txt. ", b"Text.")):
            with self.subTest(name):
                command = self.start(name, raw)
                source = Path(command[command.index("--source") + 1])
                self.assertEqual(name.rstrip(". "), source.name)
                self.assertEqual(raw, source.read_bytes())

    def test_a_long_name_keeps_the_extension_that_the_run_needs(self):
        for ending in (".txt", ".EPUB", ".txt. "):
            extension = ending.rstrip(". ")
            with self.subTest(ending):
                command = self.start("港の灯り" * 20 + ending, b"Text.")
                source = Path(command[command.index("--source") + 1])
                self.assertEqual(extension.lower(), source.suffix.lower())
                self.assertEqual(b"Text.", source.read_bytes())


if __name__ == "__main__":
    unittest.main()
