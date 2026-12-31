"""A program that replaces a voice resets the lines that the old voice spoke (#3674).

The persona program and the repair tool write voice_config.json without the page. They must reset
the lines themselves, because the page can't tell an old line from a new one. These tests run the
real programs, routes, page code and chunk store. All text is synthetic.
"""
import contextlib
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import copy
import errno
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy
import soundfile

from audio_generation_owner import AudioGenerationCancelled
import book_state_transaction
import generate_personas
import elinalise_advanced_personas
import elinalise_voice_config
import shutil
import repair_voice_config
import replaced_voice_lines
from project import ProjectManager
from routers import voices
from tests.test_voice_candidate_page_save import DESIGNED, LINES, SUGGESTED
from tests.test_voice_design_text_range import run_main, state_book
from tests.test_voice_page_unedited_save import DESIGNER, PRESET, TRAINED, FinishedBookCase
from tts import VOICE_RENDER_IDENTITY_FIELDS, voice_is_set
from utils import file_lock
import voice_config_store

NEW = {"description": "Low, slow voice.", "ref_text": LINES[2]}
DESCRIBED = {"type": "design", "description": "Bright, quick voice.", "seed": 7}
CROWD = {"type": "ensemble", "members": ["ONE", "TWO"], "seed": 7}
MEMBERS = {"ONE": PRESET, "TWO": {**PRESET, "voice": "Serena"}, "THREE": {**PRESET, "voice": "Serena", "seed": -1}}
STORM = {"version_timeline": [{"from_index": 0, "version_id": "storm"}]}
UNCHECKED = "Render the lines of every changed voice again."

# Two cards that sound the same. A program may put either in place of the other.
SAME_SOUND = {
    "seed as text, blank boxes": (DESIGNED, {**DESIGNED, "seed": str(DESIGNED["seed"]), "default_style": "", "voice": ""}),
    "no seed": (DESIGNER, {**DESIGNER, "seed": "-1"}),
    "empty preset": (PRESET, {}),
    "null boxes": (PRESET, {**PRESET, "character_style": None, "default_style": None, "ref_audio": None, "members": None}),
    "persona text of a clone": (DESIGNED, {**DESIGNED, "description": "Low, slow voice."}),
    "fields of an earlier voice": (DESIGNED, {**DESIGNED, "voice": "Aiden", "adapter_id": "a", "adapter_path": "lora_models/a", "members": ["ONE"]}),
    "a clip on a preset": (PRESET, {**PRESET, "ref_audio": "designed_voices/fern.wav", "ref_text": LINES[1]}),
    "a clip on an adapter": (TRAINED, {**TRAINED, "ref_audio": "designed_voices/fern.wav", "ref_text": LINES[1], "voice": "Aiden"}),
    "a clip on a described voice": (DESCRIBED, {**DESCRIBED, "ref_audio": "designed_voices/fern.wav", "ref_text": LINES[1]}),
    "both types of adapter": (TRAINED, {**TRAINED, "type": "builtin_lora"}),
    "another label of one adapter": (TRAINED, {**TRAINED, "adapter_id": "Warm tenor"}),
    "order of an ensemble": (CROWD, {**CROWD, "members": ["TWO", "ONE"]}),
    "another member with the same voice": (CROWD, {**CROWD, "members": ["ONE", "THREE"]}),
    "a state for every line": ({**PRESET, "versions": {"storm": DESIGNED}, **STORM}, DESIGNED),
}
SPLIT = {"another label of one adapter", "another member with the same voice"}  # the app never merges these by itself
# Every field that the renderer reads -> two cards that differ in it.
NEW_SOUND = {
    "type": ({"type": "custom"}, {"type": "design"}),
    "voice": (PRESET, {**PRESET, "voice": "Serena"}),
    "character_style": (PRESET, {**PRESET, "character_style": "Hushed"}),
    "default_style": (PRESET, {**PRESET, "default_style": "Hushed"}),
    "seed": (DESIGNED, {**DESIGNED, "seed": 7}),
    "ref_audio": (DESIGNED, {**DESIGNED, "ref_audio": "designed_voices/fern.wav"}),
    "ref_text": (DESIGNED, {**DESIGNED, "ref_text": LINES[1]}),
    "description": (DESCRIBED, {**DESCRIBED, "description": "Low, slow voice."}),
    "adapter_id": ({"type": "lora", "adapter_id": "warm_tenor"}, {"type": "lora", "adapter_id": "dark_alto"}),
    "adapter_path": (TRAINED, {**TRAINED, "adapter_path": "lora_models/dark_alto"}),
    "adapter_generation_sha256": ({**TRAINED, "adapter_generation_sha256": "a" * 64}, {**TRAINED, "adapter_generation_sha256": "b" * 64}),
    "members": (CROWD, {**CROWD, "members": ["ONE"]}),
}


@contextlib.contextmanager
def hold_lines(root):
    """Another program holds the lines. This one waits for a moment instead of ten seconds."""
    def wait_briefly(path):
        return file_lock(path, timeout=0.05)
    with file_lock(str(root / "chunks.json")), patch.object(replaced_voice_lines, "file_lock", wait_briefly):
        yield "TimeoutError"


def replace_lock(error, make):
    @contextlib.contextmanager
    def replaced(root):
        lock = root / "chunks.json.lock"
        lock.unlink(missing_ok=True)
        make(lock)
        try:
            yield error
        finally:
            lock.rmdir() if lock.is_dir() else lock.unlink()
    return replaced


@contextlib.contextmanager
def damage_history(root):
    (root / ".take_history_policy.json").write_text("{broken")
    try:
        yield "ValueError"
    finally:
        (root / ".take_history_policy.json").unlink()


# Each way that the lines cannot be locked -> what the warning names.
BLOCKED_LINES = {"busy": hold_lines, "damaged history settings": damage_history, "the lock is a folder": replace_lock("IsADirectoryError", Path.mkdir),
                 "the lock links to itself": replace_lock("OSError", lambda lock: lock.symlink_to(lock)),
                 "the lock links to nothing": replace_lock("FileNotFoundError", lambda lock: lock.symlink_to(lock.parent / "gone" / "lock"))}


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

    def fail_preview(self, card, external, arguments=()):
        """A run for ALICE that gets NEW from the model and then no preview. -> her card, or None."""
        self.open_finished_book({"ALICE": card or PRESET, "BOB": PRESET})
        cards = {"BOB": PRESET} if card is None else {"ALICE": card, "BOB": PRESET}
        (self.root / "voice_config.json").write_text(json.dumps(cards))
        self.run_without_preview("ALICE", external, arguments)
        return self.get_card()

    def run_without_preview(self, speaker, external, arguments=()):
        def is_external(engine):
            self.assertIs(self.engine, engine)
            return external
        with patch.object(self.engine, "generate_voice_design", side_effect=RuntimeError("no preview")), \
                patch("external_tts_design.is_external_design_engine", side_effect=is_external), \
                patch.object(elinalise_advanced_personas, "_discover_batch_characters", return_value=[]), \
                self.assertRaisesRegex(RuntimeError, "Persona generation failed"):
            run_main(str(self.root), ["--speaker", speaker, *arguments], engine=self.engine, reply=lambda *_, **__: NEW)

    def test_a_failed_preview_leaves_an_existing_voice_alone(self):
        state = {**DESIGNED, **NEW, "age_group": "adult"}
        recover = ["--recovered-speaker", "ALICE"]
        cards = (DESIGNED, DESIGNER, TRAINED, SUGGESTED, DESCRIBED, {"type": "ensemble", "members": ["BOB"]}, {"voice": "Serena", **NEW},
                 {**PRESET, "description": "Soft alto."}, {"description": "Soft alto.", "ref_text": LINES[1], "persona_status": "generated"},
                 {**DESIGNED, "versions": {"adult": state}, "active_version": "teen"})
        for arguments in ([], ["--advanced"], ["--age-group", "adult"], ["--advanced", "--age-group", "adult"],
                          recover, ["--advanced", *recover], [*recover, "--age-group", "adult"],
                          ["--advanced", *recover, "--age-group", "adult"]):
            for card in cards:
                if arguments[-2:] == ["--age-group", "adult"] and recover[0] in arguments and "versions" not in card:
                    continue  # there is no such state to recover
                if recover[0] in arguments and not {"description", "ref_text"} <= card.keys():
                    continue  # nor a persona
                for external in (True, False):
                    with self.subTest(arguments=arguments, card=card, external=external):
                        self.assertEqual(card, self.fail_preview(card, external, arguments))
                        self.assertEqual(set(), self.get_reset_speakers())

    def test_a_failed_preview_gives_a_preset_its_text_and_no_other_voice(self):
        for card in (PRESET, {"voice": "Serena"}, {"character_style": "Hushed"}, {"seed": 7}):
            for external in (True, False):
                for arguments in ([], ["--advanced"]):
                    with self.subTest(card=card, external=external, arguments=arguments):
                        saved = self.fail_preview(card, external, arguments)
                        self.assertEqual(bool(arguments), saved.pop("persona_ref", "").startswith("persona_refs/"))
                        self.assertEqual({**card, **NEW, "persona_status": "generated"}, saved)
                        self.assertEqual(set(), self.get_reset_speakers())

    def test_a_failed_preview_gives_a_character_without_a_voice_the_text(self):
        for external, voice, reset in ((True, {}, set()), (False, {"type": "design"}, {"ALICE"})):
            with self.subTest(external=external):
                self.assertEqual({**voice, **NEW, "persona_status": "generated"}, self.fail_preview(None, external))
                self.assertEqual(reset, self.get_reset_speakers())

    def test_a_failed_preview_leaves_a_narrator_with_the_card_of_another_spelling(self):
        for speaker in ("Narrator", "narrator"):
            for card in (TRAINED, DESIGNED, PRESET):
                for external in (True, False):
                    with self.subTest(speaker=speaker, card=card, external=external):
                        self.open_finished_book({speaker: card})
                        (self.root / "voice_config.json").write_text(json.dumps({"NARRATOR": card}))
                        self.run_without_preview(speaker, external)
                        self.assertEqual({"NARRATOR": card}, json.loads((self.root / "voice_config.json").read_text()))
                        self.assertEqual(set(), self.get_reset_speakers())

    def test_a_failed_advanced_run_leaves_a_narrator_with_the_card_of_another_spelling(self):
        for arguments in (["--advanced"], ["--advanced", "--age-group", "adult"]):
            for external in (True, False):
                with self.subTest(arguments=arguments, external=external):
                    self.open_finished_book({"Narrator": TRAINED})
                    (self.root / "voice_config.json").write_text(json.dumps({"NARRATOR": TRAINED}))
                    self.run_without_preview("Narrator", external, arguments)
                    self.assertEqual({"NARRATOR": TRAINED}, json.loads((self.root / "voice_config.json").read_text()))
                    self.assertEqual(set(), self.get_reset_speakers())

    def test_a_preview_that_cannot_be_stored_leaves_a_narrator_with_the_card_of_another_spelling(self):
        for arguments in ([], ["--advanced"]):
            with self.subTest(arguments=arguments):
                self.open_finished_book({"Narrator": TRAINED})
                (self.root / "voice_config.json").write_text(json.dumps({"NARRATOR": TRAINED}))
                with patch.object(shutil, "copy2", side_effect=OSError(errno.ENOSPC, "full")), \
                        patch.object(elinalise_advanced_personas, "_discover_batch_characters", return_value=[]), \
                        self.assertRaisesRegex(RuntimeError, "Persona generation failed"):
                    run_main(str(self.root), ["--speaker", "Narrator", *arguments], engine=self.engine, reply=lambda *_, **__: NEW)
                self.assertEqual({"NARRATOR": TRAINED}, json.loads((self.root / "voice_config.json").read_text()))
                self.assertEqual(set(), self.get_reset_speakers())

    def test_a_failed_state_keeps_the_voice_of_a_character_with_the_card_of_another_spelling(self):
        for failing in (1, 2):
            with self.subTest(failing=failing):
                self.speaker = "ARTHUR"
                state_book(self.root)
                (self.root / "voice_config.json").write_text(json.dumps({"Arthur": TRAINED, "GUARD": {"alias_of": "ARTHUR"}}))
                self.finish_lines()
                previews = [self.engine.generate_voice_design("a voice", "a line") for _ in range(2)]
                previews[failing - 1] = RuntimeError("no preview")
                with patch.object(self.engine, "generate_voice_design", side_effect=previews), \
                        patch.object(elinalise_advanced_personas, "_discover_batch_characters", return_value=[]), \
                        self.assertRaisesRegex(RuntimeError, "Persona generation failed"):
                    run_main(str(self.root), ["--advanced", "--speaker", "ARTHUR"], engine=self.engine,
                             reply=lambda *args, **_: {**NEW, "ref_text": json.loads(re.search(r'"reference_sample": ("[^"]*")', args[3](args[4]))[1])})
                card = self.get_card("ARTHUR")
                self.assertEqual((TRAINED, 1), ({field: card[field] for field in TRAINED}, len(card["versions"])))
                self.assertEqual(set(), self.get_reset_speakers())

    def test_a_recovered_persona_gets_its_age_group_with_its_voice(self):
        card = {**DESIGNED, "versions": {"adult": {**DESIGNED, **NEW, "age_group": "adult"}}, "active_version": "teen"}
        for arguments in ([], ["--advanced"]):
            with self.subTest(arguments=arguments):
                self.open_finished_book({"ALICE": card, "BOB": PRESET})
                run_main(str(self.root), [*arguments, "--speaker", "ALICE", "--recovered-speaker", "ALICE", "--age-group", "adult"], engine=self.engine)
                saved = self.get_card()
                self.assertEqual(("adult", "adult", NEW), (saved["active_version"], saved["age_group"], {key: saved[key] for key in NEW}))
                self.assertNotEqual(DESIGNED["ref_audio"], saved["ref_audio"])
                self.assertEqual({"ALICE"}, self.get_reset_speakers())
                run_main(str(self.root), [*arguments, "--speaker", "ALICE"], engine=self.engine, reply=lambda *_, **__: NEW)
                self.assertEqual((saved["versions"], "adult"), (self.get_card()["versions"], self.get_card()["active_version"]))

    def test_a_spelling_that_joins_another_card_keeps_the_lines_that_sound_the_same(self):
        for name, (card, other), reset in (
                *((name, pair, set()) for name, pair in SAME_SOUND.items() if name not in SPLIT),
                *((field, NEW_SOUND[field], {"Pip"}) for field in ("seed", "character_style", "default_style", "ref_text", "adapter_generation_sha256"))):
            with self.subTest(name=name):
                self.open_finished_book({"Pip": card, "PIP": other, **MEMBERS})
                run_main(str(self.root), ["--speaker", "Pip"], engine=self.engine, reply=lambda *_, **__: NEW)
                has_voice = voice_is_set(other or {})  # an empty card and a preset have no voice to share, so Pip gets a new one
                self.assertEqual("PIP" if has_voice else None, self.get_card("Pip").get("alias_of"))
                self.assertEqual(reset if has_voice else {"Pip", "PIP"}, self.get_reset_speakers())


class PersonaSaveTests(FinishedBookCase):
    """The one function that publishes the voices of a run."""
    def setUp(self):
        super().setUp()
        self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
        self.lines = self.root / "chunks.json"

    def save_run(self, started_with=None, voice=None, **options):
        """-> what the run printed. Its new voice is ALICE's."""
        path = self.root / "voice_config.json"
        cards = started_with or json.loads(path.read_text())
        self.voice = voice or {**DESIGNED, "ref_audio": "designed_voices/persona/new/preview.wav"}
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            generate_personas.save_generated_voice_config(
                str(path), {"ALICE": self.voice}, copy.deepcopy(cards), list(cards), {}, **options)
        return printed.getvalue()

    def test_only_a_voice_that_sounds_different_resets_lines(self):
        self.assertEqual(set(VOICE_RENDER_IDENTITY_FIELDS), set(NEW_SOUND))
        for name, pair, reset in (*((name, pair, set()) for name, pair in SAME_SOUND.items()),
                                  *((name, pair, {"ALICE"}) for name, pair in NEW_SOUND.items())):
            for card, voice in (pair, pair[::-1]):
                if not voice:
                    continue
                with self.subTest(name=name, voice=voice):
                    self.open_finished_book({"ALICE": card, **MEMBERS})
                    self.save_run(voice=voice)
                    self.assertEqual((voice, reset), (self.get_card(), self.get_reset_speakers()))

    def test_a_new_voice_resets_the_ensembles_it_speaks_in(self):
        self.open_finished_book({"ALICE": PRESET, "CROWD": {**CROWD, "members": ["ALICE", "TWO"]}, "TWO": PRESET})
        self.save_run()
        self.assertEqual({"ALICE", "CROWD"}, self.get_reset_speakers())

    def test_a_card_that_changes_between_two_lines_resets_only_the_lines_that_sound_different(self):
        card = {**PRESET, "versions": {"storm": DESIGNED}, "version_timeline": [{"from_index": 1, "version_id": "storm"}]}
        (self.root / "voice_config.json").write_text(json.dumps({"ALICE": card}))
        self.lines.write_text(json.dumps([{"speaker": "ALICE", "text": line} for line in LINES]))
        self.finish_lines()
        self.save_run(voice={**DESIGNED, "versions": {}, "version_timeline": []})
        self.assertEqual(["pending", "done", "done"], [row["status"] for row in json.loads(self.lines.read_text())])

    def test_an_adapter_that_was_renamed_is_one_voice(self):
        models = self.root / "lora_models"
        (models / "warm_tenor").mkdir(parents=True)
        (models / "manifest.json").write_text("[]")
        (models / "adapter_id_aliases.json").write_text(json.dumps({"version": 1, "aliases": {"first_try": "warm_tenor"}}))
        old, new = ({"type": "lora", "adapter_id": name, "adapter_path": str(models / name)} for name in ("first_try", "warm_tenor"))
        for error, reset in ((None, set()), (TimeoutError("busy"), {"ALICE"}), (ValueError("recovery is required"), {"ALICE"})):
            with self.subTest(error=error):
                self.open_finished_book({"ALICE": old, "BOB": old})
                resolve = replaced_voice_lines.get_resolved_adapter_path
                with patch.object(replaced_voice_lines, "get_resolved_adapter_path", side_effect=error or resolve):
                    self.save_run(voice=new)
                self.assertEqual((new, reset), (self.get_card(), self.get_reset_speakers()))

    def test_a_busy_adapter_folder_is_waited_for_once(self):
        def adapter(folder, name):
            return {"type": "lora", "adapter_id": name, "adapter_path": str(self.root / folder / name)}
        self.open_finished_book({"ALICE": DESIGNED, "BOB": adapter("lora_models", "a"), "CARA": adapter("lora_models", "b"),
                                 "DAN": adapter("builtin_lora", "c")})
        for error, asked in ((TimeoutError("busy"), ["a", "c"]), (ValueError("recovery is required"), ["a", "b", "c"])):
            with self.subTest(error=error), \
                    patch.object(replaced_voice_lines, "get_resolved_adapter_path", side_effect=error) as resolve:
                self.save_run(voice={**DESIGNED, "seed": len(asked)})
                self.assertEqual(asked, sorted(Path(call.args[0]).name for call in resolve.call_args_list))
                self.assertEqual({"ALICE"}, self.get_reset_speakers())
                self.finish_lines()

    def test_it_says_how_many_lines_were_reset(self):
        self.lines.write_text(json.dumps([{"speaker": name, "text": line} for name in ("ALICE", "BOB") for line in LINES]))
        self.finish_lines()
        self.assertEqual("3 lines have a new voice. Render them again.\n", self.save_run())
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
            self.assertEqual(f"WARNING: The rendered lines could not be checked: PermissionError (denied). {UNCHECKED}\n", self.save_run())
        self.assertEqual((self.voice, good), (self.get_card(), self.lines.read_text()))

    def test_lines_that_keep_their_voice_are_not_written(self):
        """The reader that repairs a line list adds what is missing, or sets a damaged list aside for a new one."""
        rows = [{key: value for key, value in row.items() if key != "uid"} for row in json.loads(self.lines.read_text())]
        self.lines.write_text(json.dumps(rows))
        with patch.object(ProjectManager, "_read_chunks", side_effect=AssertionError("the reader that repairs")):
            self.assertEqual("", self.save_run(voice={**DESIGNED, "description": "Low, slow voice."}))
            self.assertEqual((self.voice, rows), (self.get_card(), json.loads(self.lines.read_text())))
            self.save_run()
        self.assertEqual({"ALICE"}, self.get_reset_speakers())

    def test_lines_that_cannot_be_locked_do_not_lose_the_run(self):
        for name, spoil in BLOCKED_LINES.items():
            with self.subTest(name=name):
                self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
                before = self.lines.read_bytes()
                with spoil(self.root) as reason:
                    self.assertRegex(self.save_run(), rf"^WARNING: The rendered lines could not be checked: {reason}.*\. {UNCHECKED}\n$")
                    self.assertEqual("", self.save_run())  # nothing to save and nothing to warn about
                self.assertEqual((self.voice, before), (self.get_card(), self.lines.read_bytes()))

    def test_lines_that_can_be_neither_locked_nor_read_do_not_lose_the_run(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
        with hold_lines(self.root), patch.object(ProjectManager, "_get_saved_chunk_rows_locked", side_effect=OSError(errno.EIO, "broken disk")):
            self.assertIn(UNCHECKED, self.save_run())
        self.assertEqual(self.voice, self.get_card())

    def test_a_run_on_a_book_without_audio_makes_no_audio_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            generate_personas.save_generated_voice_config(os.path.join(folder, "voice_config.json"), {"Pip": DESIGNED}, {}, ["Pip"], {})
            self.assertEqual((True, False), tuple(os.path.exists(os.path.join(folder, name)) for name in ("voice_config.json", "voicelines")))

    def test_a_name_that_only_the_editor_knows_keeps_its_voice_when_the_lines_are_busy(self):
        for name, spoil in BLOCKED_LINES.items():
            with self.subTest(name=name):
                self.open_finished_book({"ALICE": DESIGNED, "BOB": TRAINED})
                lines = [{**line, "speaker": "Bob"} if line["speaker"] == "BOB" else line for line in json.loads(self.lines.read_text())]
                self.lines.write_text(json.dumps(lines))
                path, cards = self.root / "voice_config.json", {"ALICE": DESIGNED, "BOB": TRAINED}
                path.write_text(json.dumps(cards))
                with spoil(self.root), contextlib.redirect_stdout(io.StringIO()):
                    generate_personas.save_generated_voice_config(str(path), {"bob": DESIGNED}, cards, ["bob"], {})
                self.assertEqual({**cards, "bob": DESIGNED, "Bob": {"alias_of": "BOB", "seed": -1}}, json.loads(path.read_text()))

    def test_a_cancel_or_an_unknown_failure_stops_the_save(self):
        before = self.lines.read_bytes()
        for error in (KeyboardInterrupt(), AudioGenerationCancelled("stopped"), RuntimeError("unknown")):
            for owner, name in ((replaced_voice_lines, "admit_take_history_edit"), (replaced_voice_lines, "file_lock"),
                                (ProjectManager, "_get_saved_chunk_rows_locked"), (ProjectManager, "_save_chunks_locked")):
                with self.subTest(error=error, name=name), patch.object(owner, name, side_effect=error), self.assertRaises(type(error)):
                    self.save_run()
                self.assertEqual((DESIGNED, before), (self.get_card(), self.lines.read_bytes()))

    def test_text_that_cannot_be_stored_stops_the_save_before_a_line_is_reset(self):
        before = self.lines.read_bytes()
        with self.assertRaises(UnicodeEncodeError):
            self.save_run(voice={**DESIGNED, "ref_audio": "new.wav", "ref_text": "Half an emoji: \ud83d"})
        self.assertEqual((DESIGNED, before), (self.get_card(), self.lines.read_bytes()))

    def test_a_missing_audio_file_does_not_lose_the_run(self):
        """Automatic take history skips a missing audio file so the run saves and resets the line (#3733)."""
        (self.root / ".take_history_policy.json").write_text('{"enabled":true,"version":1}')
        (self.root / "voicelines" / "0.mp3").unlink()  # a line of ALICE
        output = self.save_run()
        self.assertNotIn("WARNING", output)
        self.assertEqual("1 lines have a new voice. Render them again.\n", output)
        self.assertEqual((self.voice, {"ALICE"}), (self.get_card(), self.get_reset_speakers()))

    def test_an_unreadable_audio_file_does_not_lose_the_run(self):
        """A take-retention permission failure keeps the saved voice, warns, and leaves lines intact."""
        import take_retention
        (self.root / ".take_history_policy.json").write_text('{"enabled":true,"version":1}')
        real_open = take_retention._open_regular

        def deny_audio(path, *args, **kwargs):
            if Path(path).name == "0.mp3":
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real_open(path, *args, **kwargs)

        with patch.object(take_retention, "_open_regular", side_effect=deny_audio):
            output = self.save_run()
        self.assertIn("WARNING: The rendered lines could not be checked", output)
        self.assertIn("0.mp3", output)
        self.assertNotIn(str(self.root), output)
        self.assertEqual((self.voice, set()), (self.get_card(), self.get_reset_speakers()))

    def test_a_damaged_card_of_another_character_does_not_lose_the_run(self):
        for card, reset in (("Ryan", set()), (None, {"ALICE"})):
            with self.subTest(card=card):
                self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
                (self.root / "voice_config.json").write_text(json.dumps({"ALICE": DESIGNED, "BOB": card}))
                self.assertEqual(not reset, "WARNING" in self.save_run())
                self.assertEqual((self.voice, card, reset), (self.get_card(), self.get_card("BOB"), self.get_reset_speakers()))

    def test_a_damaged_style_of_another_character_does_not_lose_the_run(self):
        for field in ("character_style", "default_style"):
            for style in (["Hushed"], 7):
                with self.subTest(field=field, style=style):
                    self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
                    card = {**PRESET, field: style, "style_timeline": [{"from_index": 0, "style": "Hushed"}]}
                    (self.root / "voice_config.json").write_text(json.dumps({"ALICE": DESIGNED, "BOB": card}))
                    self.assertIn("WARNING: The rendered lines could not be checked", self.save_run())
                    self.assertEqual((self.voice, card, set()), (self.get_card(), self.get_card("BOB"), self.get_reset_speakers()))

    def test_a_book_without_lines(self):
        self.lines.unlink()
        self.assertEqual("", self.save_run())
        self.assertEqual((self.voice, False), (self.get_card(), self.lines.exists()))

    def test_an_interrupted_save_never_leaves_a_new_voice_with_old_lines(self):
        full = OSError(errno.ENOSPC, "No space left on device")
        for owner, name, reset in ((ProjectManager, "_save_chunks_locked", set()),
                                   (elinalise_voice_config, "_atomic_json_write", {"ALICE"})):
            with self.subTest(name=name):
                with patch.object(owner, name, side_effect=full), self.assertRaises(OSError):
                    self.save_run()
                self.assertEqual((DESIGNED, reset), (self.get_card(), self.get_reset_speakers()))

    def test_a_persona_run_never_makes_the_voice_file_too_large_to_read(self):
        """#4663: the refusal comes before the run clears a recording."""
        self.save_run()
        path = self.root / "voice_config.json"
        updated = json.dumps(json.loads(path.read_text()), ensure_ascii=False, separators=(",", ":"))
        for limit, is_saved in ((len(updated) - 1, False), (len(updated), True)):
            self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
            path.write_text(before := json.dumps({"ALICE": DESIGNED, "BOB": PRESET}, separators=(",", ":")))
            with self.subTest(is_saved=is_saved), patch("voice_config_store.MAX_VOICE_CONFIG_BYTES", limit, create=True):
                if is_saved:
                    self.save_run()
                else:
                    with self.assertRaisesRegex(ValueError, "The voices were not saved"):
                        self.save_run()
                self.assertEqual((updated, {"ALICE"}) if is_saved else (before, set()),
                                 (path.read_text(), self.get_reset_speakers()))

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

        from tests.refactor_patch_helpers import patch_family
        from tests.voice_route_family import VOICE_ROUTE_MODULES
        def watch(owner, name, label=None):
            real = next(getattr(m, name) for m in owner if name in vars(m)) if isinstance(owner, tuple) else getattr(owner, name)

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
            return patch_family(owner, name, lock) if isinstance(owner, tuple) else patch.object(owner, name, lock)

        real_reset = ProjectManager._apply_voice_timeline_audio_invalidation_locked

        def reset(*args, **options):
            taken.append(list(held))
            return real_reset(*args, **options)

        with watch(book_state_transaction, "book_operator_locked", "book"), watch(replaced_voice_lines, "file_lock"), \
                watch(elinalise_voice_config, "file_lock"), watch(VOICE_ROUTE_MODULES, "file_lock"), watch(voice_config_store, "file_lock"), \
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


class SaveAtTheSameMomentTests(FinishedBookCase):
    """A request of the page saves a voice at the moment when the run saves its own. Both really run."""
    def setUp(self):
        super().setUp()
        takes = [{**DESIGNED, "candidate_id": "first"}, {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav", "candidate_id": "second"}]
        card = {**DESIGNED, "candidates": takes, "active_candidate": "first"}
        self.open_finished_book({"ALICE": card, "BOB": card, "CARA": PRESET})

    def run_persona(self):
        run_main(str(self.root), ["--speaker", "ALICE"], engine=self.engine, reply=lambda *_, **__: NEW)

    def meet(self, request, run_first):
        """The run and `request` come to their saves together, and the second one has to wait for the first. -> the answer to the request"""
        ready, go, arrived, waiting, met = threading.Event(), threading.Event(), threading.Event(), [], []
        design, reset = self.engine.generate_voice_design, ProjectManager._apply_voice_timeline_audio_invalidation_locked

        def design_slowly(**options):
            ready.set()
            self.assertTrue(go.wait(10))
            return design(**options)

        def arrive(path, *args, **options):
            arrived.set()
            return file_lock(path, *args, **options)

        def reset_slowly(*args, **options):  # the first one has read the voices and has not written them
            if not met:
                met.append(True)
                arrived.clear()
                go.set()
                waiting.extend([pool.submit(request)] if run_first else [])
                self.assertTrue(arrived.wait(10))
                self.assertRaises(FutureTimeoutError, waiting[0].result, timeout=0.2)
            return reset(*args, **options)

        with ThreadPoolExecutor(1) as pool, patch.object(self.engine, "generate_voice_design", design_slowly), \
                patch.object(book_state_transaction, "file_lock", arrive), patch.object(replaced_voice_lines, "file_lock", arrive), \
                patch.object(ProjectManager, "_apply_voice_timeline_audio_invalidation_locked", reset_slowly):
            if run_first:
                go.set()
                self.run_persona()
                return waiting[0].result(timeout=30)
            waiting.append(pool.submit(self.run_persona))
            self.assertTrue(ready.wait(10))
            answer = request()
            waiting[0].result(timeout=30)
            return answer

    def test_neither_save_loses_the_voice_of_the_other(self):
        for run_first in (True, False):
            with self.subTest(run_first=run_first):
                self.setUp()
                self.meet(lambda: self.use("second", "BOB"), run_first)
                self.assertEqual((NEW["description"], "second"), (self.get_card("ALICE")["description"], self.get_card("BOB")["active_candidate"]))
                self.assertEqual({"ALICE", "BOB"}, self.get_reset_speakers())

    def test_the_voice_that_the_user_chose_for_the_same_character_stays(self):
        for run_first in (True, False):
            with self.subTest(run_first=run_first):
                self.setUp()
                self.meet(lambda: self.use("second", "ALICE"), run_first)
                card = self.get_card("ALICE")
                self.assertEqual(("second", "designed_voices/persona/b/preview.wav", DESIGNED["ref_text"]),
                                 (card["active_candidate"], card["ref_audio"], card["ref_text"]))
                self.assertEqual({"ALICE"}, self.get_reset_speakers())

    def test_a_page_that_was_opened_before_the_run_does_not_undo_its_save(self):
        page = self.client.get("/api/voice_config/snapshot").json()
        saved = self.meet(lambda: self.client.post("/api/voice_config/save", json={
            "voices": {"ALICE": PRESET}, "revision": page["revision"], "book_token": page["book_token"]}), True)
        self.assertEqual((409, NEW["description"]), (saved.status_code, self.get_card("ALICE")["description"]))
        self.assertEqual({"ALICE"}, self.get_reset_speakers())


class RepairToolTests(FinishedBookCase):
    def repair(self, name="voice_config.json", *options):
        """-> what the tool printed."""
        arguments = ["repair_voice_config.py", "--config", str(self.root / name), "--aliases", str(self.root / "none.json"),
                     "--script", str(self.root / "chunks.json"), *(options or ["--apply"])]
        with patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()) as printed:
            repair_voice_config.main()
        return printed.getvalue()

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

    def test_a_merge_never_makes_the_voice_file_too_large_to_read(self):
        """#4663: the winning card is written once more for each spelling, and the tool added indents."""
        cards = {"Alice": PRESET, "ALICE": DESIGNED}
        self.open_finished_book(cards)
        self.repair()
        merged = json.dumps(json.loads((self.root / "voice_config.json").read_text()), ensure_ascii=False, separators=(",", ":"))
        for limit, is_saved in ((len(merged) - 1, False), (len(merged), True)):
            self.open_finished_book(cards)
            path = self.root / "voice_config.json"
            path.write_text(before := json.dumps(cards, separators=(",", ":")))
            with self.subTest(is_saved=is_saved), patch("voice_config_store.MAX_VOICE_CONFIG_BYTES", limit, create=True):
                if is_saved:
                    self.repair()
                else:
                    with self.assertRaisesRegex(ValueError, "The voices were not saved"):
                        self.repair()
                self.assertEqual((merged, {"Alice"}) if is_saved else (before, set()),
                                 (path.read_text(), self.get_reset_speakers()))

    def test_an_interrupted_merge_never_leaves_a_new_voice_with_old_lines(self):
        self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
        with patch.object(repair_voice_config, "atomic_json_write", side_effect=OSError(errno.ENOSPC, "No space left on device")) as save, \
                self.assertRaises(OSError):
            self.repair()
        self.assertEqual((PRESET, {"Alice"}), (self.get_card("Alice"), self.get_reset_speakers()))
        self.assertEqual({"allow_nonatomic_fallback": False}, save.call_args.kwargs)

    def test_the_voices_of_a_saved_book_do_not_touch_the_open_one(self):
        for name in ("Harbour.voice_config.json", "zebra.voice_config.json"):  # sorted before and after the open book
            with self.subTest(name=name):
                self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
                (self.root / name).write_text(json.dumps({"Alice": PRESET, "ALICE": DESIGNED}))
                self.repair(name)
                saved = json.loads((self.root / name).read_text())
                self.assertEqual((DESIGNED["ref_audio"], set()), (saved["Alice"]["ref_audio"], self.get_reset_speakers()))

    def test_a_merge_keeps_the_lines_that_sound_the_same(self):
        """The tool compares the cards as they are stored, so it also merges two forms of one voice."""
        merged = set()
        for name, (card, other), reset in (*((name, pair, set()) for name, pair in SAME_SOUND.items()),
                                           *((name, pair, {"Alice", "ALICE"}) for name, pair in NEW_SOUND.items())):
            with self.subTest(name=name):
                cards = {"Alice": card, "ALICE": other, "Al": PRESET, **MEMBERS}
                self.open_finished_book(cards)
                self.repair("voice_config.json", "--apply", "--force-ambiguous")
                changed = {speaker for speaker in cards if self.get_card(speaker) != cards[speaker]}
                self.assertEqual(changed & reset, self.get_reset_speakers())
                merged |= {name} if changed else set()
        self.assertLess({"seed as text, blank boxes", "no seed", "null boxes", "a clip on a preset", "another label of one adapter",
                         "another member with the same voice", "type", "voice", "character_style", "seed", "ref_audio", "members"}, merged)

    def test_lines_that_cannot_be_locked_do_not_stop_the_repair(self):
        for name, spoil in BLOCKED_LINES.items():
            with self.subTest(name=name):
                self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
                before = (self.root / "chunks.json").read_bytes()
                with spoil(self.root) as reason:
                    printed = self.repair()
                self.assertRegex(printed, rf"\nWARNING: The rendered lines could not be checked: {reason}.*\. {UNCHECKED}\n")
                self.assertIn("merged 1 lines onto their character's main voice", printed)
                self.assertEqual((DESIGNED["ref_audio"], before), (self.get_card("Alice")["ref_audio"], (self.root / "chunks.json").read_bytes()))

    def test_text_that_cannot_be_stored_stops_the_repair_before_a_line_is_reset(self):
        self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED, "BOB": {**PRESET, "description": "Half an emoji: \ud83d"}})
        with self.assertRaises(ValueError):
            self.repair()
        self.assertEqual((PRESET, set()), (self.get_card("Alice"), self.get_reset_speakers()))

    def test_a_python_without_the_packages_of_the_app(self):
        """Such a Python can report, and repair a saved book, which has no lines. It stops before it changes the open book."""
        self.open_finished_book({"Alice": PRESET, "ALICE": DESIGNED})
        (self.root / "Harbour.voice_config.json").write_text(json.dumps({"Alice": PRESET, "ALICE": DESIGNED}))
        blocked = "import sys, runpy; sys.modules.update(dict.fromkeys(('numpy', 'soundfile', 'torch'))); sys.argv = sys.argv[1:]; " \
                  "runpy.run_path(sys.argv[0], run_name='__main__')"

        def run(name, *options):
            return subprocess.run([sys.executable, "-c", blocked, repair_voice_config.__file__, "--config", str(self.root / name),
                                   "--aliases", str(self.root / "none.json"), "--script", str(self.root / "chunks.json"), *options],
                                  capture_output=True, text=True, encoding="utf-8", timeout=60)

        before = {path.name: path.read_bytes() for path in self.root.iterdir() if path.is_file()}
        report, refused = run("voice_config.json"), run("voice_config.json", "--apply")
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.root.iterdir() if path.is_file()})
        self.assertEqual((0, "", 1), (report.returncode, report.stderr, refused.returncode))
        self.assertIn("Report only.", report.stdout)
        python = re.escape(os.path.join(repair_voice_config.REPO, "app", "env"))
        self.assertRegex(refused.stderr, rf"^Nothing was changed\. --apply needs the app's Python: {python}\S+python\S* \(.*\)\n$")
        saved = run("Harbour.voice_config.json", "--apply")
        self.assertEqual((0, ""), (saved.returncode, saved.stderr))
        self.assertEqual(DESIGNED["ref_audio"], json.loads((self.root / "Harbour.voice_config.json").read_text())["Alice"]["ref_audio"])


if __name__ == "__main__":
    unittest.main()
