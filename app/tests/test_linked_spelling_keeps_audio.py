"""A link to a card with the same voice keeps the finished audio (#3734).

The saved lines were compared with the name of the card that speaks them, so a link
between two spellings of one character counted as a new voice. All text is synthetic.
"""
import json
from pathlib import Path
import tempfile
import unittest

from project import ProjectManager
from tests.test_voice_alias_saved import save
from tts import VOICE_RENDER_IDENTITY_FIELDS

RYAN = {"type": "custom", "voice": "Ryan", "seed": "1", "character_style": "calm"}
CLONE = {"type": "clone", "ref_audio": "clone_voices/a.wav", "ref_text": "Hello.", "seed": "1"}


class LinkedSpellingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save_book(self, voices, speakers=("PIP", "Pip", "PIP", "Pip")):
        manager = ProjectManager(str(self.root))
        Path(manager.voice_config_path).write_text(json.dumps(voices))
        manager.save_chunks([{"id": index, "uid": f"u{index}", "speaker": speaker, "text": f"Line {index}.",
                              "status": "done", "audio_path": f"voicelines/{index}.wav"}
                             for index, speaker in enumerate(speakers)])
        return manager

    def get_reset(self, before, after, speakers=("PIP", "Pip", "PIP", "Pip")):
        """-> the lines without audio after the voices `before` became the voices `after`."""
        manager = self.save_book(before, speakers)
        manager._apply_voice_timeline_audio_invalidation_locked(before, after)
        rows = manager.load_chunks()
        for row in rows:
            self.assertEqual(row["status"] == "done", bool(row["audio_path"]))
        return [index for index, row in enumerate(rows) if row["status"] != "done"]

    def test_a_link_on_the_voices_page_keeps_every_finished_line(self):
        for linked, target in (("Pip", "PIP"), ("PIP", "Pip")):
            with self.subTest(linked=linked):
                voices = {"PIP": RYAN, "Pip": RYAN}
                manager = self.save_book(voices)
                rows = manager.load_chunks()
                saved = save(manager.voice_config_path, {linked: {**RYAN, "alias_of": target}})
                self.assertEqual(target, saved[linked]["alias_of"])
                self.assertEqual(rows, manager.load_chunks())
                # Without the link the card speaks for itself again, with the same voice.
                save(manager.voice_config_path, {linked: {**RYAN, "alias_of": None}})
                self.assertEqual(rows, manager.load_chunks())

    def test_a_link_to_another_voice_resets_the_linked_lines(self):
        manager = self.save_book({"PIP": {**RYAN, "voice": "Serena"}, "Pip": RYAN})
        save(manager.voice_config_path, {"Pip": {**RYAN, "alias_of": "PIP"}})
        self.assertEqual(["done", "pending", "done", "pending"], [row["status"] for row in manager.load_chunks()])

    def test_every_field_of_the_voice_still_counts(self):
        cards = {"description": {"type": "design", "description": "Low.", "seed": "1"},
                 "members": {"type": "ensemble", "members": ["BEN"], "seed": "1"}}
        for field in VOICE_RENDER_IDENTITY_FIELDS:
            with self.subTest(field=field):
                card = cards.get(field, CLONE if field.startswith("ref_") else RYAN)
                value = {"type": "design", "seed": "2", "members": ["PIP"]}.get(field, "another value")
                voices = {"PIP": {**card, field: value}, "Pip": card, "BEN": RYAN}
                linked = {**voices, "Pip": {**card, "alias_of": "PIP"}}
                self.assertEqual([1, 3], self.get_reset(voices, linked))
                same = {**voices, "PIP": card}
                self.assertEqual([], self.get_reset(same, {**same, "Pip": {**card, "alias_of": "PIP"}}))
                # The same edit without a link.
                self.assertEqual([1, 3], self.get_reset(voices, {**voices, "Pip": voices["PIP"]}))

    def test_a_voice_change_on_the_linked_card_counts_from_its_line(self):
        changed = {**RYAN, "versions": {"old": {**RYAN, "voice": "Serena"}},
                   "version_timeline": [{"from_index": 2, "from_uid": "u2", "version_id": "old"}]}
        voices = {"PIP": changed, "Pip": RYAN}
        self.assertEqual([3], self.get_reset(voices, {**voices, "Pip": {**RYAN, "alias_of": "PIP"}}))

    def test_a_link_to_a_name_without_a_voice_resets_the_lines(self):
        for card in (RYAN, {}):
            with self.subTest(card=card):
                self.assertEqual([1, 3], self.get_reset({"Pip": card, "PIP": RYAN},
                                                        {"Pip": {**card, "alias_of": "GHOST"}, "PIP": RYAN}))

    def test_a_group_keeps_its_audio_while_the_same_voices_speak(self):
        serena = {**RYAN, "voice": "Serena"}
        group = {"type": "ensemble", "members": ["Pip", "BEN"]}
        voices = {"PIP": RYAN, "Pip": RYAN, "BEN": serena, "ALL": group}
        linked = {**voices, "Pip": {**RYAN, "alias_of": "PIP"}}
        self.assertEqual([], self.get_reset(voices, linked, ("ALL", "Pip", "BEN")))
        self.assertEqual([0, 1], self.get_reset(voices, {**linked, "PIP": serena}, ("ALL", "Pip", "BEN")))
        # Ryan, Serena and Serena become Ryan, Ryan and Serena. Each voice is listed once in both.
        three = {"ONE": RYAN, "TWO": serena, "THREE": serena, "ALL": {**group, "members": ["ONE", "TWO", "THREE"]}}
        before = {**three, "THREE": {**serena, "alias_of": "TWO"}}
        after = {**three, "TWO": {**serena, "alias_of": "ONE"}}
        self.assertEqual([0, 1], self.get_reset(before, after, ("ALL", "TWO", "THREE")))

    def test_only_an_external_server_hears_the_name_of_a_cloned_voice(self):
        for mode, card, expected in (("local", CLONE, []), ("external", CLONE, [1, 3]), ("external", RYAN, [])):
            with self.subTest(mode=mode, type=card["type"]):
                manager = self.save_book({})
                Path(manager.config_path).write_text(json.dumps({"tts": {"mode": mode}}))
                voices = {"PIP": card, "Pip": card}
                self.assertEqual(expected, self.get_reset(voices, {**voices, "Pip": {**card, "alias_of": "PIP"}}))
                self.assertEqual([], self.get_reset(voices, {**voices, "PIP": {**card, "ready": True}}))
                # In a group, only the name of the linked member changes.
                group = {**voices, "BEN": CLONE, "ALL": {"type": "ensemble", "members": ["Pip", "BEN"]}}
                linked = {**group, "Pip": {**card, "alias_of": "PIP"}}
                self.assertEqual([0] if expected else [], self.get_reset(group, linked, ("ALL",)))

    def test_undo_after_a_link_brings_the_audio_back(self):
        for target, status in ((RYAN, "done"), ({**RYAN, "seed": "2"}, "pending")):
            with self.subTest(status=status):
                manager = self.save_book({"PIP": target, "Pip": RYAN})
                deleted, _rows = manager.delete_chunk(1)
                save(manager.voice_config_path, {"Pip": {**RYAN, "alias_of": "PIP"}})
                self.assertEqual(status, manager.restore_chunk(1, deleted)[1]["status"])

    def test_a_line_that_moves_into_a_linked_version_keeps_its_audio(self):
        # A change without a line identity stays at its line number, so an insert moves a line into it.
        for target, status in ((RYAN, "done"), ({**RYAN, "seed": "2"}, "pending")):
            with self.subTest(status=status):
                card = {**RYAN, "versions": {"linked": {"alias_of": "PIP"}},
                        "version_timeline": [{"from_index": 2, "version_id": "linked"}]}
                manager = self.save_book({"PIP": target, "Pip": card})
                manager.insert_chunk(0)
                self.assertEqual(["done", "pending", status, "done", "done"],
                                 [row["status"] for row in manager.load_chunks()])


if __name__ == "__main__":
    unittest.main()
