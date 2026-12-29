"""A link to a card with the same voice keeps the finished audio (#3734).

The saved lines were compared with the name of the card that speaks them, so a link
between two spellings of one character counted as a new voice. All text is synthetic.

A group mixes a voice once for each member. A link that moves from one member to another
changes the mix, although the same cards speak (#3920).
"""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from hypothesis import event, example, given, strategies as st

from project import ProjectManager
import pronunciation
from publication_chunks import get_interrupted_chunk_status, get_prior_done_evidence
from replaced_voice_lines import get_chunk_voice_sound, lock_book_lines, reset_replaced_voice_lines_locked
import speech_text
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_voice_alias_saved import save
from tts import VOICE_RENDER_IDENTITY_FIELDS, get_pronunciation_render_context, resolve_flat_ensemble_members

RYAN = {"type": "custom", "voice": "Ryan", "seed": "1", "character_style": "calm"}
SERENA = {**RYAN, "voice": "Serena"}
VIVIAN = {**RYAN, "voice": "Vivian"}
CLONE = {"type": "clone", "ref_audio": "clone_voices/a.wav", "ref_text": "Hello.", "seed": "1"}
CAST = ("ANNA", "BEN", "CARL", "DORA")


def get_group(*members):
    return {"type": "ensemble", "members": list(members), "seed": "1"}


@st.composite
def get_group_books(draw):
    """The voices of a book before and after links moved. A link leads to a card that has no link of its own."""
    own = {name: draw(st.sampled_from((RYAN, SERENA, VIVIAN))) for name in CAST}
    group = get_group(*draw(st.lists(st.sampled_from(CAST), min_size=2, max_size=5)))

    def get_voices():
        linked = draw(st.sets(st.sampled_from(CAST), max_size=3))
        targets = st.sampled_from([name for name in CAST if name not in linked])
        return {**{name: {**card, "alias_of": draw(targets)} if name in linked else card for name, card in own.items()},
                "CROWD": group}
    return get_voices(), get_voices()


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

    def get_statuses(self, manager):
        return {row["speaker"]: row["status"] for row in manager.load_chunks()}

    def get_program_reset(self, before, after, speakers):
        """-> the lines without audio after a program, and not the Voices page, replaced the voices."""
        manager = self.save_book(before, speakers)
        with lock_book_lines(self.root) as lines, contextlib.redirect_stdout(io.StringIO()) as printed:
            reset_replaced_voice_lines_locked(lines, before, after)
        self.assertNotIn("WARNING", printed.getvalue())
        return [index for index, row in enumerate(manager.load_chunks()) if row["status"] != "done"]

    def test_a_member_link_that_moves_to_another_member_resets_the_group(self):
        own = {"ANNA": RYAN, "BEN": VIVIAN, "CARL": SERENA, "DORA": CLONE}
        speakers = (*own, "CROWD")
        for members in (("ANNA", "BEN", "CARL"), ("BEN", "ANNA", "CARL"), ("CARL", "ANNA", "BEN"),
                        ("ANNA", "BEN", "CARL", "DORA"), ("DORA", "CARL", "BEN", "ANNA"), ("ANNA", "BEN", "CARL", "BEN")):
            with self.subTest(members=members):
                voices = {**own, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CROWD": get_group(*members)}
                manager = self.save_book(voices, speakers)
                # Ryan, Ryan and Serena become Ryan, Serena and Serena.
                saved = save(manager.voice_config_path, {"BEN": {**VIVIAN, "alias_of": "CARL"}})
                self.assertEqual("CARL", saved["BEN"]["alias_of"])
                self.assertEqual({"ANNA": "done", "BEN": "pending", "CARL": "done", "DORA": "done", "CROWD": "pending"},
                                 self.get_statuses(manager))
                self.assertEqual([1, 4], self.get_program_reset(
                    voices, {**voices, "BEN": {**VIVIAN, "alias_of": "CARL"}}, speakers))

    def test_a_group_with_a_shared_card_keeps_its_audio_while_the_mix_stays(self):
        voices = {"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA, "DORA": RYAN,
                  "CROWD": get_group("ANNA", "BEN", "CARL")}
        speakers = ("CROWD", "ANNA", "BEN", "CARL")
        for label, edit in (("the voice under the link", {"BEN": {**CLONE, "alias_of": "ANNA"}}),
                            ("another character", {"DORA": {**SERENA, "alias_of": "CARL"}}),
                            ("the older name of the link", {"BEN": {**VIVIAN, "alias": "ANNA"}})):
            with self.subTest(label):
                self.assertEqual([], self.get_reset(voices, {**voices, **edit}, speakers))
                self.assertEqual([], self.get_program_reset(voices, {**voices, **edit}, speakers))
        # The two links trade places. Ryan, Ryan and Serena still speak.
        four = {**voices, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "DORA": {**VIVIAN, "alias_of": "CARL"},
                "CROWD": get_group("ANNA", "BEN", "CARL", "DORA")}
        traded = {**four, "BEN": {**VIVIAN, "alias_of": "CARL"}, "DORA": {**VIVIAN, "alias_of": "ANNA"}}
        self.assertEqual([2], self.get_reset(four, traded, speakers))
        # A program can put a copy of the voice in the place of a link.
        self.assertEqual([], self.get_program_reset(voices, {**voices, "BEN": RYAN}, speakers))

    def test_a_group_without_a_shared_card_keeps_its_audio_when_a_member_gets_a_link(self):
        voices = {"PIP": RYAN, "Pip": RYAN, "BEN": SERENA, "CARL": VIVIAN, "CROWD": get_group("Pip", "BEN", "CARL")}
        linked = {**voices, "Pip": {**RYAN, "alias_of": "PIP"}}
        for before, after in ((voices, linked), (linked, voices)):
            self.assertEqual([], self.get_reset(before, after, ("CROWD", "Pip", "BEN")))
            self.assertEqual([], self.get_program_reset(before, after, ("CROWD", "Pip", "BEN")))

    def test_a_program_that_names_a_member_once_more_resets_the_group(self):
        voices = {"ANNA": RYAN, "BEN": SERENA, "CROWD": get_group("ANNA", "BEN", "ANNA")}
        for members in (("ANNA", "BEN"), ("ANNA", "BEN", "BEN")):
            with self.subTest(members=members):
                self.assertEqual([0], self.get_program_reset(
                    voices, {**voices, "CROWD": get_group(*members)}, ("CROWD", "ANNA", "BEN")))
        # The mixer takes the voices in any order.
        self.assertEqual([], self.get_program_reset(
            voices, {**voices, "CROWD": get_group("BEN", "ANNA", "ANNA")}, ("CROWD", "ANNA", "BEN")))

    def test_names_without_a_card_and_old_member_lists_stay_readable(self):
        # A voice that replaced a group can still have its member list. A group can name a member twice that has no card.
        voices = {"ANNA": {**RYAN, "members": ["BEN", "CARL"]}, "BEN": SERENA, "DORA": RYAN, "CROWD": get_group("GONE", "BEN", "GONE")}
        speakers = ("ANNA", "BEN", "CROWD", "DORA")
        self.assertEqual([3], self.get_program_reset(voices, {**voices, "DORA": SERENA}, speakers))
        self.assertEqual([3], self.get_reset(voices, {**voices, "DORA": SERENA}, speakers))

    def test_undo_brings_the_audio_of_a_group_back_only_for_the_same_mix(self):
        voices = {"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA,
                  "CROWD": get_group("ANNA", "BEN", "CARL")}
        for target, status in (("ANNA", "done"), ("CARL", "pending")):
            with self.subTest(target=target):
                manager = self.save_book(voices, ("ANNA", "CROWD", "CARL"))
                deleted, _rows = manager.delete_chunk(1)
                deleted = json.loads(json.dumps(deleted))
                save(manager.voice_config_path, {"BEN": {**VIVIAN, "alias_of": target}})
                self.assertEqual(status, manager.restore_chunk(1, deleted)[1]["status"])

    def test_a_group_line_that_moves_into_another_link_of_a_member_is_reset(self):
        # A change without a line identity stays at its line number, so an insert moves a line into it.
        for target, status in (("ANNA", "done"), ("CARL", "pending")):
            with self.subTest(target=target):
                ben = {**VIVIAN, "alias_of": "ANNA", "versions": {"late": {"alias_of": target}},
                       "version_timeline": [{"from_index": 2, "version_id": "late"}]}
                manager = self.save_book({"ANNA": RYAN, "BEN": ben, "CARL": SERENA,
                                          "CROWD": get_group("ANNA", "BEN", "CARL")}, ("ANNA", "CROWD", "CARL"))
                manager.insert_chunk(0)
                self.assertEqual(["done", "pending", status, "done"], [row["status"] for row in manager.load_chunks()])

    def test_a_kept_damaged_timeline_does_not_hide_the_mix_of_its_group(self):
        damaged = {**RYAN, "versions": {"old": SERENA}, "version_timeline": [{"from_index": "x", "version_id": "old"}]}
        voices = {"ANNA": damaged, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA, "DORA": RYAN,
                  "CROWD": get_group("ANNA", "BEN", "CARL")}
        speakers = ("CROWD", "ANNA", "BEN", "CARL", "DORA")
        for edit, reset in (({"DORA": SERENA}, {"DORA"}), ({"BEN": {**VIVIAN, "alias_of": "CARL"}}, {"CROWD", "BEN"})):
            with self.subTest(edit=edit):
                manager = self.save_book(voices, speakers)
                self.assertEqual(damaged["version_timeline"], save(manager.voice_config_path, edit)["ANNA"]["version_timeline"])
                self.assertEqual({name: "pending" if name in reset else "done" for name in speakers}, self.get_statuses(manager))

    @example(({"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA, "DORA": CLONE, "CROWD": get_group("ANNA", "BEN", "CARL")},
              {"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "CARL"}, "CARL": SERENA, "DORA": CLONE, "CROWD": get_group("ANNA", "BEN", "CARL")}))
    # Both links move at once: Ryan, Ryan and Serena become Serena, Serena and Ryan.
    @example(({"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA, "DORA": {**VIVIAN, "alias_of": "CARL"}, "CROWD": get_group("ANNA", "BEN", "DORA")},
              {"ANNA": {**RYAN, "alias_of": "CARL"}, "BEN": {**VIVIAN, "alias_of": "CARL"}, "CARL": SERENA, "DORA": RYAN, "CROWD": get_group("ANNA", "BEN", "DORA")}))
    @given(get_group_books())
    def test_a_group_is_reset_whenever_its_mix_changes(self, book):
        def get_mix(voices):  # the renderer's own list of the voices that it mixes
            return sorted(((name, voices[name]["voice"] if voices[name]["type"] == "custom" else "clone")
                           for name in resolve_flat_ensemble_members(voices, voices["CROWD"])))
        cards_before, cards_after = map(get_mix, book)
        heard_before, heard_after = (sorted(voice for _, voice in mix) for mix in (cards_before, cards_after))
        event(f"same cards={cards_before == cards_after} same sound={heard_before == heard_after}")
        with patch.object(os, "fsync"):
            reset, program_reset = self.get_reset(*book, ("CROWD",)), self.get_program_reset(*book, ("CROWD",))
        self.assertEqual([] if heard_before == heard_after else [0], program_reset)
        if heard_before != heard_after:
            self.assertEqual([0], reset, "old audio on a group that sounds different now")
        elif cards_before == cards_after:
            self.assertEqual([], reset, "the same cards speak, but the group lost its audio")

    def test_interrupted_recovery_invalidates_a_group_whose_member_alias_moved(self):
        from tests.test_take_code_identity import RenderTrace
        voices = {"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA,
                  "CROWD": get_group("ANNA", "BEN", "CARL")}
        manager = self.save_book(voices, ("CROWD",))
        wav_path = Path(manager.root_dir) / "voicelines" / "0.wav"
        with wave.open(str(wav_path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(24000)
            stream.writeframes(b"\x00\x00" * 2400)
        row = manager.load_chunks()[0]
        with RenderTrace() as trace:
            prior = get_prior_done_evidence(manager, row, 0, voices)
        # A render makes this record, so code that `take_code_identity` covers may not call back into the manager.
        self.assertEqual([], [key for key in trace.escaped if key.startswith("project.")])
        self.assertIsNotNone(prior)
        moved = {**voices, "BEN": {**VIVIAN, "alias_of": "CARL"}}
        self.assertNotEqual(prior, get_prior_done_evidence(manager, row, 0, moved))
        generating = {**row, "status": "generating", "_prior_done": prior}
        for target_voices, expected in ((voices, "done"), (moved, "pending")):
            with self.subTest(ben_target=target_voices["BEN"]["alias_of"]):
                Path(manager.voice_config_path).write_text(json.dumps(target_voices))
                manager.save_chunks([generating])
                self.assertEqual(expected, get_interrupted_chunk_status(manager, [generating], 0))

    def test_get_chunk_voice_sound_handles_member_cards_directly(self):
        manager = ProjectManager(str(self.root))
        voices = {"ANNA": RYAN, "BEN": {**VIVIAN, "alias_of": "ANNA"}, "CARL": SERENA,
                  "CROWD": get_group("ANNA", "BEN", "CARL")}
        moved = {**voices, "BEN": {**VIVIAN, "alias_of": "CARL"}}
        inputs_before = manager.get_chunk_voice_inputs(voices, {"speaker": "CROWD"}, 0)
        snapshot = copy.deepcopy(inputs_before)
        sound_before = get_chunk_voice_sound(inputs_before)
        sound_after = get_chunk_voice_sound(manager.get_chunk_voice_inputs(moved, {"speaker": "CROWD"}, 0))
        self.assertEqual(snapshot, inputs_before)
        self.assertTrue({"members", "member_cards"}.isdisjoint(sound_before[0]))
        self.assertEqual(4, len(sound_before))
        self.assertNotEqual(sound_before, sound_after)
        # Moving a member link between two cards with the same voice keeps the same sound.
        same_voice_before = {**voices, "CARL": RYAN}
        same_voice_after = {**same_voice_before, "BEN": {**VIVIAN, "alias_of": "CARL"}}
        self.assertEqual(
            get_chunk_voice_sound(manager.get_chunk_voice_inputs(same_voice_before, {"speaker": "CROWD"}, 0)),
            get_chunk_voice_sound(manager.get_chunk_voice_inputs(same_voice_after, {"speaker": "CROWD"}, 0)),
        )
        # A member that the cast does not have stays missing, also when a card has the same letters.
        missing = {**voices, "CROWD": get_group("ANNA", "BEN", "anna")}
        self.assertEqual(["ANNA", "ANNA", "anna"],
                         manager.get_chunk_voice_inputs(missing, {"speaker": "CROWD"}, 0)["CROWD"]["member_cards"])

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
