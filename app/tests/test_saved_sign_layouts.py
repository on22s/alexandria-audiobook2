"""A book that was cut before the sign rules of #3831 and later issues keeps its layout, its audio and its read-along.

SAVED holds what `project.group_into_chunks` gave at commit 401dd3035, except for the two #4343 cuts at 30a5674e5.
"""
import contextlib
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from delivery_review import get_delivery_retry_chunks
import epub_readaloud
import project
from project import ProjectManager, get_sign_readings, group_into_chunks
from project_scope_partition import get_scope_partition
import qwen_runtime
from readalong_export import build_epub_export
from speaker_traits import get_persona_state_chunk_indices
from speech_policy import SIGNS_OF_3768, is_read_as_in_3768
from speech_text import SPEECH_BEFORE_TCI3, get_speech_preparation
from stored_company_grouping import find_stored_chunk_grouping
from tests import test_qwen_scenarios, test_readalong_r4
from tests.test_epub_hidden_attribute import make_epub
from tests.test_readaloud_source_normalization import _make_epub

JOINED, ENTRIES = "\n\n", None  # one script entry with every paragraph, or one entry for each
# (entries, paragraphs, [(text of the chunk, pause after it)]). Each script ends with LAST.
LAST = {"speaker": "ANN", "instruct": "", "text": "I am old."}
# After #3831, before #4343, a silent ornament split two takes that still spoke struck words.
BEFORE_4343 = (ENTRIES, ['He ~~ran~~ left.', '――☆――', 'She stayed.'],
               [('He ran left.', 500), ('She stayed.', None), ('I am old.', None)])
SAVED = [
    (JOINED, ['He left.', '♥ ◆ ♥', 'She stayed.'],
     [('He left. heart', 1000), ('heart She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '――☆――', 'She stayed.'],
     [('He left.', 1000), ('star', 1000), ('She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '☆─☆─☆', 'She stayed.'],
     [('He left. star', 1000), ('star', 1000), ('star She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '*:･ﾟ✧*:･ﾟ✧', 'She stayed.'],
     [('He left.', 1000), ('･ﾟ', 1000), ('･ﾟ', 1000), ('She stayed.', None), ('I am old.', None)]),
    (ENTRIES, ['He left.', '*:･ﾟ✧*:･ﾟ✧', 'She stayed.'],
     [('He left.', 1000), ('･ﾟ', 1000), ('･ﾟ', 1000), ('She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '❦', 'She stayed.'],
     [('He left. ❦ She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '———', 'She stayed.'],
     [('He left. ——— She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '＊\u3000＊\u3000＊', 'She stayed.'],
     [('He left. ＊ ＊ ＊ She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '❤️', '❤️', '☆', 'She stayed.'],
     [('He left. ❤️ ❤️ star She stayed.', None), ('I am old.', None)]),
    (ENTRIES, ['He left.', '❤️', 'She stayed.'],
     [('He left.', 500), ('She stayed.', None), ('I am old.', None)]),
    (JOINED, ['*♥* The Storm *♥*', 'He left.'],
     [('heart', 1000), ('The Storm', 1000), ('heart', 1000), ('He left.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '**※ The Storm ※**', 'She stayed.'],
     [('He left. ※ The Storm ※ She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '（○○と○○）', 'She stayed.'],
     [('He left. （', 1000), ('と', 1000), ('） She stayed.', None), ('I am old.', None)]),
    (ENTRIES, ['I ❤️ you!', 'She left.'],
     [('I ❤️ you! She left.', None), ('I am old.', None)]),
    (ENTRIES, ['I love you ❤️❤️❤️ so much.', 'She left.'],
     [('I love you ❤️❤️❤️ so much. She left.', None), ('I am old.', None)]),
    (JOINED, ['He left. ⭐⭐⭐ She stayed.', 'Then he slept.'],
     [('He left. ⭐⭐⭐ She stayed. Then he slept.', None), ('I am old.', None)]),
    (ENTRIES, ['That was in 一九○三年.', 'She left.'],
     [('That was in 一九 三年. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['A 🧙\u200d♂️ walked.', 'Press 1️⃣ now.'],
     [('A 🧙\u200d♂️ walked. Press 1️⃣ now.', None), ('I am old.', None)]),
    (ENTRIES, ['Mr. *** was old.', 'She left.'],
     [('Mr.', 1000), ('was old. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['Agent ███ was here.', 'She left.'],
     [('Agent', 1000), ('was here. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['哈利 · 波特笑了。', '他走了。'],
     [('哈利', 1000), ('波特笑了。 他走了。', None), ('I am old.', None)]),
    (ENTRIES, ['He wrote 5 * 3 = 15.', 'She left.'],
     [('He wrote 5', 1000), ('3 = 15. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['He read _Emma! _ and left.', 'She left.'],
     [('He read _Emma!', 1000), ('and left. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['“How kind!” * he said.', 'She left.'],
     [('“How kind!”', 1000), ('he said. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['“Wait! ─── No!” he said.', 'She left.'],
     [('“Wait!', 1000), ('No!” he said. She left.', None), ('I am old.', None)]),
    (ENTRIES, ['He read □؟ Then he left.', 'She left.'],
     [('He read', 1000), ('؟ Then he left. She left.', None), ('I am old.', None)]),
    (JOINED, ['♪ ♪ La la ♪ ♪', 'She sang.'],
     [('♪ ♪ La la ♪ ♪ She sang.', None), ('I am old.', None)]),
    (ENTRIES, ['Mr. *** was old.', 'It was─a lamp.', '“Wait! ─── No!” he said.'],
     [('Mr.', 1000), ('was old. It was—a lamp. “Wait!', 1000), ('No!” he said.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '――☆――', 'I ❤️ you!', 'She stayed.'],
     [('He left.', 1000), ('star', 1000), ('I ❤️ you! She stayed.', None), ('I am old.', None)]),
    (ENTRIES, ['He left.', '❤️', '――☆――', '❤️', 'She stayed.'],
     [('He left.', 500), ('She stayed.', None), ('I am old.', None)]),
    (JOINED, ['He left.', '*♥*', 'She stayed.', '❤️', '❤️', 'He slept.'],
     [('He left.', 1000), ('heart', 1000), ('She stayed. ❤️ ❤️ He slept.', None), ('I am old.', None)]),
    (JOINED, ['He left.', 'Love ❤️', '⭐ ⭐', 'She stayed.'],
     [('He left. Love ❤️ ⭐ ⭐ She stayed.', None), ('I am old.', None)]),
    (ENTRIES, ['He left.', '❤️', '*♥* The Storm *♥*', 'She stayed.'],
     [('He left.', 1000), ('heart', 1000), ('The Storm', 1000), ('heart', 1000), ('She stayed.', None), ('I am old.', None)]),
    (ENTRIES, ['He ~~ran~~ left.', 'She stayed.'],  # #4343
     [('He ran left.', None), ('She stayed.', None), ('I am old.', None)]),
    BEFORE_4343,
    (JOINED, ['He left.', '*♥* The Storm *♥*', 'I ❤️ you!', 'She stayed.'],
     [('He left.', 1000), ('heart', 1000), ('The Storm', 1000), ('heart', 1000), ('I ❤️ you! She stayed.', None), ('I am old.', None)]),
]
SILENT_IN_MAIN = "\ufe0f"  # "❤️" was dropped and left this mark


def get_script(kind, paragraphs):
    texts = [kind.join(paragraphs)] if kind else paragraphs
    return [{"speaker": "NARRATOR", "instruct": "", "text": text} for text in texts] + [LAST]


def get_epub(books):
    return _make_epub(["".join(f"<p>{text}</p>" for text in [*paragraphs, LAST["text"]]) for paragraphs in books])


def get_takes(texts):
    return [{"index": i, "text": text, "prepared_text": get_speech_preparation(text)["text"], "sample_rate": 24000,
             "start_frame": i * 24000, "end_frame": (i + 1) * 24000} for i, text in enumerate(texts)]


class SavedSignLayoutTests(unittest.TestCase):
    def test_the_saved_layout_is_recognised(self):
        for kind, paragraphs, saved in SAVED:
            with self.subTest(paragraphs=paragraphs, kind=kind):
                script = get_script(kind, paragraphs)
                profile, groups = find_stored_chunk_grouping(
                    script, [{"text": text, "pause_after": pause} for text, pause in saved],
                    lambda groups, rows: [(row["text"], row.get("pause_after")) for row in groups]
                    == [(row["text"], row["pause_after"]) for row in rows])
                self.assertIsNotNone(groups)
                rows = [{**row, "id": i, "uid": f"row-{i}", "status": "done", "audio_path": f"{i}.wav"}
                        for i, row in enumerate(groups)]
                self.assertEqual(len(rows) - 1, get_scope_partition(script, rows, len(script) - 1)["chunk_start"])
                self.assertEqual(rows, get_delivery_retry_chunks(script, script, rows))
                self.assertEqual({len(script) - 1: len(rows) - 1},
                                 get_persona_state_chunk_indices(script, rows, "ANN", state_targets={}))
                if "✧" not in "".join(paragraphs):  # A state that says only "･ﾟ" had no match at 401dd3035 either.
                    self.assertEqual(0, get_persona_state_chunk_indices(script, rows, "NARRATOR", state_targets={})[0])

    def test_the_other_readings_are_tried_only_for_a_script_that_needs_them(self):
        """Every reading costs seconds for a long novel."""
        self.assertEqual([{}], get_sign_readings(["He left.\n* * *\nShe stayed.", "It was—a lamp."]))
        self.assertEqual([{}, {"contextual_breaks": SIGNS_OF_3768}], get_sign_readings(["I ❤️ you!"]))
        self.assertEqual([{}, {"contextual_breaks": False}], get_sign_readings(["It was─a lamp."]))

    def test_every_saved_book_still_exports(self):
        audio = {"audio_bytes": b"\xff\xfbmp3", "audio_filename": "audiobook.mp3"}
        for kind, paragraphs, saved in SAVED:
            for cut in ("saved", "today"):
                texts = [text for text, _ in saved] if cut == "saved" else [
                    row["text"] for row in group_into_chunks(get_script(kind, paragraphs))]
                entries = get_takes(texts)
                with self.subTest(paragraphs=paragraphs, cut=cut):
                    build = {"retained_epub_bytes": get_epub([paragraphs]), "script_entries": entries, **audio}
                    epub_readaloud.build_epub_readaloud(**build)
                    self.assertEqual((True, None), epub_readaloud._matched_book.get())
                    entries[-1].update(text="I am very old.", prepared_text="I am very old.")
                    with self.assertRaises(ValueError) as refusal:
                        epub_readaloud._build_epub_readaloud(**build)
                    with self.assertRaisesRegex(ValueError, f"^{re.escape(str(refusal.exception))}$"):
                        epub_readaloud.build_epub_readaloud(**build)

    def test_the_former_reading_covers_every_file_and_every_take(self):
        _, first, first_cut = SAVED[0]
        for books, texts in (
                ([first, ["I ❤️ you!", "She left."]],
                 [text for text, _ in first_cut] + ["I ❤️ you! She left.", LAST["text"]]),
                ([["He left.", "star", "She stayed."]], ["He left.", "――☆――", "She stayed.", LAST["text"]])):
            with self.subTest(texts=texts):
                build = {"retained_epub_bytes": get_epub(books), "script_entries": get_takes(texts),
                         "audio_bytes": b"\xff\xfbmp3", "audio_filename": "audiobook.mp3"}
                with self.assertRaises(ValueError):
                    epub_readaloud._build_epub_readaloud(**build)
                epub_readaloud.build_epub_readaloud(**build)

    def test_a_book_with_a_merged_number_range_still_exports(self):
        """Before #4441 the takes of "3~5 days" said "35 days". An even older reading does not fit these books."""
        for paragraphs, takes in (
                (["He waited 3~5 days.", "It lost £−500.", "I ❤️ you!"],
                 ["He waited {} days. It lost £−500. I heart you!"]),
                (["He waited 3~5 days.", "――☆――", "She left."], ["He waited {} days.", "She left."]),
                (["He ~~ran~~ waited 3~5 days.", "She left."], ["He waited {} days. She left."]),
                (["He ~~ran~~ waited 3~5 days.", "――☆――", "She left."], ["He waited {} days.", "She left."])):
            for days in ("3-5", "35", "36"):
                texts = [take.format(days) for take in takes] + [LAST["text"]]
                entries = get_takes(texts)
                build = dict(retained_epub_bytes=get_epub([paragraphs]), script_entries=entries,
                             audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3")
                with self.subTest(paragraphs=paragraphs, days=days):
                    if days == "36":
                        with self.assertRaisesRegex(ValueError, "no exact contiguous normalized coverage"):
                            epub_readaloud.build_epub_readaloud(**build)
                        continue
                    if days == "3-5":  # what the app cuts today
                        self.assertEqual(texts, [row["text"] for row in group_into_chunks(get_script(JOINED, paragraphs))])
                    epub_readaloud.build_epub_readaloud(**build)
                    # The aligner gets the words that these takes say, such as "£ 500".
                    spoken = entries if days == "3-5" else epub_readaloud.get_former_entries(entries, SPEECH_BEFORE_TCI3)
                    self.assertEqual(spoken, epub_readaloud.get_entries_to_align(**build))

    def test_the_former_reading_covers_an_html_chapter(self):
        """A book from before #3831 has takes of "star", and only a browser's reading fits "<br>" and "&nbsp;" (#3651)."""
        for body in ("<p>He left.<br>――☆――<br>She stayed.</p>", "<p>He&nbsp;left.<p>――☆――<p>She stayed."):
            with self.subTest(body=body):
                epub_readaloud.build_epub_readaloud(
                    retained_epub_bytes=make_epub(body, media_type="text/html"),
                    script_entries=get_takes(["He left.", "star", "She stayed."]),
                    audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3")

    def test_one_cancel_stops_the_export_in_both_readings(self):
        checks = []

        def build(paragraphs, saved, stop=None):
            checks.clear()
            epub_readaloud.build_epub_readaloud(
                retained_epub_bytes=get_epub([paragraphs]), script_entries=get_takes([text for text, _ in saved]),
                audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3",
                cancel_check=lambda: checks.append(1) or len(checks) == stop)

        # The first book needs the second reading. The second book has one that differs, but does not need it.
        for paragraphs, saved in (SAVED[0][1:], (["I ❤️ you!"], [("I ❤️ you!", None), ("I am old.", None)]),
                                  BEFORE_4343[1:]):
            build(paragraphs, saved)
            for stop in range(1, len(checks) + 1):
                with self.subTest(paragraphs=paragraphs, stop=stop):
                    with self.assertRaisesRegex(ValueError, "^EPUB read-aloud cancelled.$"):
                        build(paragraphs, saved, stop)

    def test_a_heart_that_ends_a_saved_book_needs_no_audio(self):
        texts = ["He left.", "star", "She stayed."]
        entries = [{"index": i, "prepared_text": text, "sample_rate": 24000, "start_frame": i * 24000,
                    "end_frame": (i + 1) * 24000} for i, text in enumerate(texts)]
        for ornament, exports in (("――☆――", True), ("* * *", False)):  # The second book never had a take of "star".
            with self.subTest(ornament=ornament):
                book = _make_epub([f"<p>He left.</p><p>{ornament}</p><p>She stayed.</p><p>❤️</p>"])
                with contextlib.nullcontext() if exports else self.assertRaises(ValueError):
                    epub_readaloud.build_epub_readaloud(retained_epub_bytes=book, script_entries=entries,
                                                        audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3")

    def test_saved_books_export_through_the_real_route(self):
        """The books with an ornament or a frame in one, a chapter for each, with real clips."""
        books = [paragraphs for _, paragraphs, _ in SAVED[:11:2]]
        texts = [text for _, _, saved in SAVED[:11:2] for text, _ in saved]
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(test_readalong_r4, "_make_source_epub_nested", return_value=get_epub(books)):
                test_readalong_r4._setup_epub_book(tmp, texts)
            ok, message = build_epub_export(ProjectManager(tmp), lambda: False)
            self.assertTrue(ok, message)

    def test_the_aligner_gets_the_same_words_for_an_html_chapter(self):
        """An HTML chapter that is no XML fits today's words as well, once it is read as a browser reads it (#3651)."""
        entries = get_takes(["He left. He ran. I ❤️ you! She stayed."])
        former = epub_readaloud.get_former_entries(entries)
        self.assertNotEqual(former, entries)
        audio = {"audio_bytes": b"\xff\xfbmp3", "audio_filename": "audiobook.mp3"}
        for media_type, line_break in (("application/xhtml+xml", "<br/>"), ("text/html", "<br>")):
            for heart, expected in (("❤️", entries), ("", former)):
                with self.subTest(media_type=media_type, heart=heart):
                    book = make_epub(f"<p>He left.{line_break}He ran.</p><p>I {heart} you!</p><p>She stayed.</p>",
                                     media_type=media_type)
                    self.assertEqual(expected, epub_readaloud.get_entries_to_align(
                        retained_epub_bytes=book, script_entries=entries, **audio))
                    epub_readaloud.build_epub_readaloud(retained_epub_bytes=book, script_entries=expected, **audio)

    def test_the_aligner_keeps_spoken_hearts_and_struck_words_from_before_4343(self):
        entries = get_takes(["He ran left.", "I ❤️ you!", LAST["text"]])
        build = dict(retained_epub_bytes=get_epub([["He ~~ran~~ left.", "――☆――", "I ❤️ you!"]]),
                     script_entries=entries, audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3")
        self.assertNotEqual(entries, epub_readaloud.get_former_entries(entries))
        self.assertEqual(entries, epub_readaloud.get_entries_to_align(**build))
        epub_readaloud.build_epub_readaloud(**build)

    def test_books_with_a_heart_in_a_take_export_with_word_timing(self):
        """The aligner gets the words that match the EPUB: a saved take of "❤️" is silent, a new one says "heart"."""
        _, saved_book, saved = SAVED[-1]
        new_book = ["He left.", "――☆――", "I ❤️ you!"], ["He left.", "I ❤️ you!", LAST["text"]]
        worker = Path(__file__).parent / "fixtures" / "qwen_fake_worker.py"
        for paragraphs, texts in ((saved_book, [text for text, _ in saved]), new_book):
            with self.subTest(texts=texts), tempfile.TemporaryDirectory() as tmp:
                with patch.object(test_readalong_r4, "_make_source_epub_nested", return_value=get_epub([paragraphs])):
                    test_readalong_r4._setup_epub_book(tmp, texts)
                ready = test_qwen_scenarios.StaleDownloadTests()._capability_for(tmp)
                timing = {**ready, "timing_mode": "qwen", "device": "cpu", "language": "English", "dtype": "float32",
                          "capability": ready}
                with patch.object(qwen_runtime, "get_qwen_worker_command", lambda _: [sys.executable, str(worker)]), \
                        patch.object(qwen_runtime, "get_qwen_capability", return_value=ready), \
                        patch.dict(os.environ, {"ALEXANDRIA_QWEN_MODEL": ready["model_dir"]}):
                    ok, message = build_epub_export(ProjectManager(tmp), lambda: False, timing=timing)
                self.assertTrue(ok, message)


if __name__ == "__main__":
    unittest.main()
