"""A program that replaces a voice resets the lines that the old voice spoke (#3674).

The persona program and the repair tool write voice_config.json without the page. They must reset
the lines themselves, because the page can't tell an old line from a new one. These tests run the
real programs, routes, page code and chunk store. All text is synthetic.
"""
import contextlib
import copy
import errno
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy
import soundfile

import book_state_transaction
import generate_personas
import repair_voice_config
import replaced_voice_lines
from project import ProjectManager
from routers import voices
from tests.test_voice_candidate_page_save import DESIGNED, LINES
from tests.test_voice_design_text_range import run_main, state_book
from tests.test_voice_page_unedited_save import DESIGNER, PRESET, TRAINED, FinishedBookCase
import voice_config_store

NEW = {"description": "Low, slow voice.", "ref_text": LINES[2]}


class PersonaRunTests(FinishedBookCase):
    def test_a_new_voice_resets_its_old_lines_and_no_others(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav"},
                                 "CARA": {"type": "custom", "voice": "Ryan", "seed": 7}})
        for rewrites in (False, True):  # the stored form of the program, then the form of the page
            with self.subTest(rewrites=rewrites):
                self.rewrites = rewrites
                self.save_page()
                self.finish_lines()
                self.design(LINES[1])
                self.assertEqual({"ALICE"}, self.get_reset_speakers())
                self.finish_lines()
                self.rewrites = False
                self.save_page({"CARA": {"voice-select": "Serena" if rewrites else "Aiden"}}, {})
                self.assertEqual({"CARA"}, self.get_reset_speakers())

    def test_a_new_design_of_one_state_resets_that_state_once_the_book_uses_it(self):
        self.speaker = "ARTHUR"
        targets, saved = state_book(self.root)
        self.version = targets[1]["version_id"]
        used = [{"from_index": target["from_entry"], "version_id": target["version_id"]} for target in targets]
        for timeline, reset in (([], set()), (used, {"adult"})):
            with self.subTest(timeline=timeline):
                saved["ARTHUR"]["version_timeline"] = timeline
                (self.root / "voice_config.json").write_text(json.dumps(saved))
                self.rewrites = True  # the state is in the page's form, which no later save changes
                self.save_page()
                self.finish_lines()
                self.design("This is adult line number 3.")
                rows = json.loads((self.root / "chunks.json").read_text())
                self.assertEqual(reset, {row["text"].split()[2] for row in rows if row["status"] == "pending"})

    def test_a_failed_preview_resets_the_lines_only_if_it_changes_the_voice(self):
        for card in (DESIGNED, DESIGNER, PRESET, TRAINED, None):
            for external in (True, False):
                with self.subTest(card=card, external=external):
                    self.open_finished_book({"ALICE": card or PRESET, "BOB": PRESET})
                    if card is None:
                        (self.root / "voice_config.json").write_text(json.dumps({"BOB": PRESET}))
                    with patch.object(self.engine, "generate_voice_design", side_effect=RuntimeError("no preview")), \
                            patch("external_tts_design.is_external_design_engine", return_value=external), \
                            self.assertRaisesRegex(RuntimeError, "Persona generation failed"):
                        run_main(str(self.root), ["--speaker", "ALICE"], engine=self.engine, reply=lambda *_, **__: NEW)
                    saved = self.get_card()
                    self.assertEqual((NEW, (card or {}).get("type") if external else "design"),
                                     ({key: saved[key] for key in NEW}, saved.get("type")))
                    self.assertEqual(set() if external else {"ALICE"}, self.get_reset_speakers())


class PersonaSaveTests(FinishedBookCase):
    """The one function that publishes the voices of a run."""
    def setUp(self):
        super().setUp()
        self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
        self.lines = self.root / "chunks.json"

    def save_run(self, started_with=None, **options):
        """-> what the run printed. Its new voice is ALICE's."""
        path = self.root / "voice_config.json"
        cards = started_with or json.loads(path.read_text())
        self.voice = {**DESIGNED, "ref_audio": "designed_voices/persona/new/preview.wav"}
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            generate_personas.save_generated_voice_config(
                str(path), {"ALICE": self.voice}, copy.deepcopy(cards), list(cards), {}, **options)
        return printed.getvalue()

    def test_it_says_how_many_lines_were_reset(self):
        self.assertIn("lines have a new voice. Render them again.", self.save_run())
        self.assertEqual({"ALICE"}, self.get_reset_speakers())
        self.finish_lines()
        self.assertEqual("", self.save_run())  # the same voice again
        self.assertEqual(set(), self.get_reset_speakers())

    def test_a_voice_edited_during_the_run_keeps_the_lines_rendered_since(self):
        started_with = json.loads((self.root / "voice_config.json").read_text())
        self.save_page({"BOB": {"voice-select": "Serena"}})
        self.finish_lines()
        self.save_run(started_with)
        self.assertEqual(({"ALICE"}, "Serena"), (self.get_reset_speakers(), self.get_card("BOB")["voice"]))

    def test_damaged_lines_stay_as_they_are_and_the_voice_is_saved(self):
        good = self.lines.read_text()
        rows = json.loads(good)
        for text in ("{", "{}", "[1, 2]", json.dumps([{**rows[0], "speaker": ["ALICE"]}, *rows[1:]])):
            with self.subTest(text=text[:20]):
                self.lines.write_text(text)
                self.assertIn("WARNING: The rendered lines could not be checked", self.save_run())
                self.assertEqual((self.voice, text), (self.get_card(), self.lines.read_text()))
                self.assertEqual(["chunks.json", "chunks.json.lock"], sorted(path.name for path in self.root.glob("chunks.json*")))
                self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
        self.lines.write_text(good)
        with patch.object(ProjectManager, "_get_saved_chunk_rows_locked", side_effect=PermissionError("denied")):
            self.assertIn("WARNING: The rendered lines could not be checked", self.save_run())
        self.assertEqual((self.voice, good), (self.get_card(), self.lines.read_text()))

    def test_a_missing_audio_file_does_not_lose_the_run(self):
        """The history of takes reads the audio of every line that is reset."""
        (self.root / ".take_history_policy.json").write_text('{"enabled":true,"version":1}')
        (self.root / "voicelines" / "0.mp3").unlink()  # a line of ALICE
        self.assertIn("WARNING: The rendered lines could not be checked", self.save_run())
        self.assertEqual((self.voice, set()), (self.get_card(), self.get_reset_speakers()))

    def test_a_damaged_card_of_another_character_does_not_lose_the_run(self):
        for card, reset in (("Ryan", set()), (None, {"ALICE"})):
            with self.subTest(card=card):
                self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
                (self.root / "voice_config.json").write_text(json.dumps({"ALICE": DESIGNED, "BOB": card}))
                self.assertEqual(not reset, "WARNING" in self.save_run())
                self.assertEqual((self.voice, card, reset), (self.get_card(), self.get_card("BOB"), self.get_reset_speakers()))

    def test_a_book_without_lines(self):
        self.lines.unlink()
        self.assertEqual("", self.save_run())
        self.assertEqual((self.voice, False), (self.get_card(), self.lines.exists()))

    def test_an_interrupted_save_never_leaves_a_new_voice_with_old_lines(self):
        full = OSError(errno.ENOSPC, "No space left on device")
        for owner, name, reset in ((ProjectManager, "_save_chunks_locked", set()),
                                   (generate_personas, "_atomic_json_write", {"ALICE"})):
            with self.subTest(name=name):
                with patch.object(owner, name, side_effect=full), self.assertRaises(OSError):
                    self.save_run()
                self.assertEqual((DESIGNED, reset), (self.get_card(), self.get_reset_speakers()))

    def test_a_line_that_is_rendering_does_not_finish_in_the_old_voice(self):
        def render(text, instruct, speaker, config, output):
            self.assertEqual(DESIGNED["ref_audio"], config[speaker]["ref_audio"])
            self.save_run()
            soundfile.write(output, numpy.full(800, 0.5), 8000)
            return True

        manager = voices.project_manager
        manager.engine = SimpleNamespace(generate_voice=render)
        with patch("project._export_audio_segment", side_effect=RuntimeError("native WAV fallback")), \
                contextlib.redirect_stdout(io.StringIO()):
            finished, reason = manager.generate_chunk_audio(0)
        self.assertEqual((False, True), (finished, "generation inputs changed" in reason), reason)
        self.assertEqual({"ALICE"}, self.get_reset_speakers())

    def test_it_takes_the_locks_in_the_order_of_a_page_save(self):
        taken, held = [], []

        def watch(owner, name, label=None):
            real = getattr(owner, name)

            @contextlib.contextmanager
            def lock(path, *args, **options):
                lock_name = label or Path(path).name
                with real(path, *args, **options) as value:
                    taken.append(lock_name)
                    held.append(lock_name)
                    try:
                        yield value
                    finally:
                        held.remove(lock_name)
            return patch.object(owner, name, lock)

        real_reset = ProjectManager._apply_voice_timeline_audio_invalidation_locked

        def reset(*args, **options):
            taken.append(list(held))
            return real_reset(*args, **options)

        with watch(book_state_transaction, "book_operator_locked", "book"), watch(replaced_voice_lines, "file_lock"), \
                watch(generate_personas, "file_lock"), watch(voices, "file_lock"), watch(voice_config_store, "file_lock"), \
                patch.object(ProjectManager, "_apply_voice_timeline_audio_invalidation_locked", reset):
            self.save_page({"BOB": {"voice-select": "Serena"}})
            page = taken[-4:]
            taken.clear()
            self.save_run(book_snapshot=book_state_transaction.get_book_snapshot(str(self.root)))
            run = taken[:4]
            taken.clear()
            self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
            (self.root / ".take_history_policy.json").write_text('{"enabled":true,"version":1}')
            taken.clear()
            self.save_run()  # it kept no snapshot of the book, but the history of its takes needs the book lock
        order = ["book", "chunks.json", "voice_config.json"]
        self.assertEqual([[*order, order]] * 3, [page, run, taken[:4]])


class RepairToolTests(FinishedBookCase):
    def repair(self, name="voice_config.json"):
        arguments = ["repair_voice_config.py", "--config", str(self.root / name), "--aliases", str(self.root / "none.json"),
                     "--script", str(self.root / "chunks.json"), "--apply"]
        with patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
            repair_voice_config.main()

    def test_a_merge_resets_the_lines_of_the_losing_spelling(self):
        cards = {"Alice": PRESET, "ALICE": DESIGNED, "BOB": PRESET}
        for stored in (cards, {"characters": cards}):
            with self.subTest(keys=list(stored)):
                self.open_finished_book(cards)
                (self.root / "voice_config.json").write_text(json.dumps(stored))
                self.repair()
                saved = json.loads((self.root / "voice_config.json").read_text())
                self.assertEqual(DESIGNED["ref_audio"], saved.get("characters", saved)["Alice"]["ref_audio"])
                self.assertEqual({"Alice"}, self.get_reset_speakers())

    def test_a_refused_merge_resets_nothing(self):
        self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
        with patch("voice_config_store.shutil.copy2", side_effect=OSError(errno.ENOSPC, "No space left on device")), \
                self.assertRaises(OSError):
            self.repair()
        self.assertEqual((PRESET, set()), (self.get_card("Alice"), self.get_reset_speakers()))

    def test_an_interrupted_merge_never_leaves_a_new_voice_with_old_lines(self):
        self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
        with patch.object(repair_voice_config, "atomic_json_write", side_effect=OSError(errno.ENOSPC, "No space left on device")) as save, \
                self.assertRaises(OSError):
            self.repair()
        self.assertEqual((PRESET, {"Alice"}), (self.get_card("Alice"), self.get_reset_speakers()))
        self.assertEqual({"allow_nonatomic_fallback": False}, save.call_args.kwargs)

    def test_the_voices_of_a_saved_book_do_not_touch_the_open_one(self):
        self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
        (self.root / "Harbour.voice_config.json").write_text(json.dumps({"Alice": PRESET, "ALICE": DESIGNED}))
        self.repair("Harbour.voice_config.json")
        saved = json.loads((self.root / "Harbour.voice_config.json").read_text())
        self.assertEqual((DESIGNED["ref_audio"], set()), (saved["Alice"]["ref_audio"], self.get_reset_speakers()))


if __name__ == "__main__":
    unittest.main()
