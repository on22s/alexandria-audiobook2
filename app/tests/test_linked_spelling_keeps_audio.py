"""A link to a card with the same voice keeps the finished audio (#3734).

The saved lines were compared with the name of the card that speaks them, so a link
between two spellings of one character counted as a new voice. All text is synthetic.
"""
import json
from pathlib import Path
import tempfile
import unittest

from project import ProjectManager
import pronunciation
import speech_text
from tests.test_voice_alias_saved import save
from tts import VOICE_RENDER_IDENTITY_FIELDS, get_pronunciation_render_context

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

    def test_a_voice_scoped_pronunciation_rule_resets_only_affected_lines(self):
        text = "I lead the team."
        prepared = speech_text.get_prelexicon_speech_normalization(text)["text"]
        start = prepared.index("lead")
        anchor = {
            "id": "r1",
            "coordinate_space": pronunciation.OCCURRENCE_COORDINATE_SPACE,
            "offset_unit": "unicode_codepoint",
            "text_sha256": pronunciation.get_pronunciation_text_digest(text),
            "prepared_sha256": pronunciation.get_pronunciation_text_digest(prepared),
            "start": start,
            "end": start + len("lead"),
            "original": "lead",
            "replacement": "leed",
        }
        before = {"PIP": RYAN, "Pip": RYAN}
        after = {"PIP": RYAN, "Pip": {**RYAN, "alias_of": "PIP"}}
        settings = {"mode": "local", "language": "English"}
        sample = {"id": 1, "uid": "u1", "speaker": "Pip", "text": text, "instruct": ""}
        pip_sha = get_pronunciation_render_context(before, sample, 1, settings)["voice_sha256"]
        target_sha = get_pronunciation_render_context(after, sample, 1, settings)["voice_sha256"]
        self.assertNotEqual(pip_sha, target_sha)

        def make_rows(rule_by_index):
            return [{"id": i, "uid": f"u{i}", "speaker": speaker, "text": text, "instruct": "",
                     "status": "done", "audio_path": f"voicelines/{i}.wav",
                     **({"pronunciation_rules": [{**anchor, "uid": f"u{i}", **rule_by_index[i]}]} if i in rule_by_index else {})}
                    for i, speaker in enumerate(("PIP", "Pip", "Pip", "Pip", "Pip"))]

        rows = make_rows({
            1: {"state": "approved", "restrictions": {"voice_sha256": pip_sha}},
            2: {"state": "approved", "restrictions": {"voice_sha256": target_sha}},
            3: {"state": "approved", "restrictions": {"speaker": "Pip"}},
            4: {"state": "draft", "restrictions": {"voice_sha256": pip_sha}},
        })
        manager = ProjectManager(str(self.root))
        Path(manager.voice_config_path).write_text(json.dumps(before))
        manager.save_chunks(rows)
        manager._apply_voice_timeline_audio_invalidation_locked(before, after)
        self.assertEqual(["done", "pending", "pending", "done", "done"],
                         [row["status"] for row in manager.load_chunks()])

        # An approved rule for every voice says the same words after the link.
        manager.save_chunks(make_rows({1: {"state": "approved"}}))
        manager._apply_voice_timeline_audio_invalidation_locked(before, after)
        self.assertEqual(["done"] * 5, [row["status"] for row in manager.load_chunks()])
        # Without a line there is no rule to check, so only the voices count.
        self.assertTrue(manager._is_same_voice({"Pip": RYAN}, {"PIP": RYAN}))

        # Undo after linking also resets a line carrying an approved voice-scoped rule.
        manager.save_chunks(make_rows({1: {"state": "approved", "restrictions": {"voice_sha256": pip_sha}}}))
        deleted, _rows = manager.delete_chunk(1)
        save(manager.voice_config_path, {"Pip": {**RYAN, "alias_of": "PIP"}})
        self.assertEqual("pending", manager.restore_chunk(1, deleted)[1]["status"])

        # Reindexing into a linked version also resets a line carrying an approved voice-scoped rule.
        card = {**RYAN, "versions": {"linked": {"alias_of": "PIP"}},
                "version_timeline": [{"from_index": 2, "version_id": "linked"}]}
        Path(manager.voice_config_path).write_text(json.dumps({"PIP": RYAN, "Pip": card}))
        manager.save_chunks(make_rows({1: {"state": "approved", "restrictions": {"voice_sha256": pip_sha}}}))
        manager.insert_chunk(0)
        self.assertEqual("pending", manager.load_chunks()[2]["status"])


if __name__ == "__main__":
    unittest.main()
