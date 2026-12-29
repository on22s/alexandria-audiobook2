"""An alias chosen in the Voices tab must survive the save it rides on.

Voice saves send `alias_of` inside each speaker's entry. The legacy raw-map
route now requires snapshot query guards. The handler stores `VoiceConfigItem.model_dump()`, and
the model did not declare `alias_of`, so pydantic discarded it: every alias a
user set was gone by the next render, silently. These tests go through the real
handler and then through the renderer's own alias resolution.
"""
import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import generate_personas
from project import ProjectManager
from routers import voices as voices_module
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tts import (get_chunk_render_voice_selection, get_chunk_voice_inputs,
                 get_resolved_speaker, resolve_flat_ensemble_members, VoiceAliasResolutionError)


def save(voice_path, payload):
    items = {name: voices_module.VoiceConfigItem(**entry) for name, entry in payload.items()}
    with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
        snapshot = voices_module._ensure_voice_snapshot()
        asyncio.run(voices_module.save_voice_config(items, snapshot['revision'], snapshot['book_token']))
    with open(voice_path, encoding="utf-8") as fh:
        return json.load(fh)


class AliasSurvivesSaveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name
        self.path = os.path.join(self.dir, "voice_config.json")
        # the shape collectVoiceConfig() in app-core.js sends
        self.payload = {
            "ELENA": {"type": "clone", "ref_audio": "designed_voices/elena.wav", "ref_text": "Hello.", "seed": "-1"},
            "YOUNG ELENA": {"type": "custom", "voice": "Ryan", "character_style": "", "seed": "-1",
                            "alias_of": "ELENA"},
        }

    def test_the_saved_file_keeps_the_alias(self):
        saved = save(self.path, self.payload)
        self.assertEqual("ELENA", saved["YOUNG ELENA"]["alias_of"])

    def test_the_renderer_resolves_the_saved_alias(self):
        saved = save(self.path, self.payload)
        pm = ProjectManager.__new__(ProjectManager)
        self.assertEqual("ELENA", pm._resolve_alias("YOUNG ELENA", saved))
        self.assertEqual("ELENA", pm._resolve_alias("ELENA", saved))

    def test_clearing_the_alias_in_the_tab_clears_it_in_the_file(self):
        save(self.path, self.payload)
        self.payload["YOUNG ELENA"]["alias_of"] = None   # the tab explicitly clears an empty alias
        saved = save(self.path, self.payload)
        pm = ProjectManager.__new__(ProjectManager)
        self.assertIsNone(saved["YOUNG ELENA"]["alias_of"])
        self.assertEqual("YOUNG ELENA", pm._resolve_alias("YOUNG ELENA", saved))


class VoiceSpellingResolutionTests(unittest.TestCase):
    """#2497: a script spelling reaches the stored voice entry it already names.

    Persona selection reads `José` as the saved `JOSÉ` through the shared
    identity key; the renderer used an exact dict lookup and missed it. The
    lookup must follow the existing entity, not merge separately configured
    voices that share an accent-folded identity.
    """

    def test_render_lookup_resolves_the_script_spelling_through_the_saved_alias(self):
        voices = {"ANNA": {"type": "custom", "voice": "Ryan", "seed": "-1"},
                  "JOSÉ": {"alias_of": "ANNA", "seed": "-1"}}
        self.assertEqual("ANNA", get_resolved_speaker("José", voices))
        canonical, resolved, _ = get_chunk_render_voice_selection(
            voices, "José", {"speaker": "José", "text": "Hello."}, 0)
        self.assertEqual("ANNA", canonical)
        self.assertEqual("Ryan", resolved["ANNA"]["voice"])
        self.assertEqual({"ANNA"}, set(get_chunk_voice_inputs(
            voices, {"speaker": "José", "text": "Hello."}, 0)))

    def test_the_saved_config_path_resolves_the_script_spelling_after_a_save(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "voice_config.json")
        saved = save(path, {
            "ANNA": {"type": "custom", "voice": "Ryan", "seed": "-1"},
            "JOSÉ": {"type": "custom", "voice": "Eric", "seed": "-1",
                     "alias_of": "ANNA"},
        })
        self.assertEqual("ANNA", saved["JOSÉ"]["alias_of"])
        pm = ProjectManager.__new__(ProjectManager)
        self.assertEqual("ANNA", pm._resolve_alias("José", saved))
        canonical, resolved, _ = get_chunk_render_voice_selection(
            saved, "José", {"speaker": "José", "text": "Hello."}, 0)
        self.assertEqual("ANNA", canonical)
        self.assertEqual("Ryan", resolved["ANNA"]["voice"])

    def test_render_batch_scans_variants_once_and_skips_exact_keys(self):
        import luke_identity_keys
        import speaker_identity as identity
        from tests.refactor_patch_helpers import patch_family
        voices = {f"PERSON{i}": {"type": "custom", "voice": "Ryan"} for i in range(500)}
        for spelling, expected, main_calls, folded_calls in (
                ("PERSON499", "PERSON499", 0, 0),
                ("Person499", "PERSON499", 501, 0),
                ("Pérson499", "PERSON499", 501, 501),
                ("Other", "Other", 501, 501)):
            with self.subTest(spelling=spelling), \
                 patch_family([identity, luke_identity_keys], "get_main_speaker_identity_key",
                              wraps=identity.get_main_speaker_identity_key) as main, \
                 patch_family([identity, luke_identity_keys], "get_speaker_identity_key",
                              wraps=identity.get_speaker_identity_key) as folded:
                root, _, _ = get_chunk_render_voice_selection(
                    voices, spelling, {"speaker": spelling, "text": "Hello."}, 0)
                self.assertEqual(expected, root)
                self.assertLessEqual(main.call_count, main_calls)
                self.assertLessEqual(folded.call_count, folded_calls)

    def test_stored_alias_and_member_names_never_use_script_fallback(self):
        voices = {"JOSÉ": {"type": "custom", "voice": "Ryan"},
                  "LEAD": {"alias_of": "José"},
                  "GROUP": {"type": "ensemble", "members": ["José"]}}
        self.assertEqual("JOSÉ", get_resolved_speaker("José", voices))
        self.assertEqual("José", get_resolved_speaker("Lead", voices))
        self.assertEqual("José", get_chunk_render_voice_selection(
            voices, "Lead", {"speaker": "Lead"}, 0)[0])
        self.assertEqual({"GROUP", "José"}, set(get_chunk_voice_inputs(voices, {"speaker": "Group"}, 0)))
        with self.assertRaisesRegex(ValueError, "José.*no voice configuration"):
            resolve_flat_ensemble_members(voices, voices["GROUP"])
        self.assertEqual(["JOSÉ"], resolve_flat_ensemble_members(voices, {"members": ["JOSÉ"]}))

    def test_variant_roots_preserve_ambiguity_cycles_and_corrupt_entries(self):
        voices = {"MIRA": {"alias_of": "Mira"}, "Mira": {"alias_of": "MIRA"}}
        self.assertEqual("mira", get_resolved_speaker("mira", voices))
        for config, error in (({"MIRA": {"alias_of": "BEA"}, "BEA": {"alias": "MIRA"}}, "cycle"),
                              ({"MIRA": "broken"}, "malformed")):
            with self.assertRaisesRegex(VoiceAliasResolutionError, error):
                get_resolved_speaker("mira", config)

    def test_narrator_script_variant_selects_the_configured_voice(self):
        voices = {"NARRATOR": {"type": "custom", "voice": "Ryan"}}
        self.assertEqual("Ryan", get_chunk_voice_inputs(
            voices, {"speaker": "Narrator", "text": "Hello."}, 0)["NARRATOR"]["voice"])

    def test_an_ordinary_exact_alias_control_still_resolves(self):
        voices = {"ALICE": {"type": "custom", "voice": "Serena", "seed": "-1"},
                  "BOB": {"alias_of": "ALICE", "seed": "-1"}}
        self.assertEqual("ALICE", get_resolved_speaker("BOB", voices))
        self.assertEqual("ALICE", get_chunk_render_voice_selection(
            voices, "BOB", {"speaker": "BOB", "text": "Hello."}, 0)[0])

    def test_separately_configured_voices_keep_their_own_entries(self):
        voices = {"ANNA": {"type": "custom", "voice": "Aiden", "seed": "-1"},
                  "JOSÉ": {"alias_of": "ANNA", "seed": "-1"},
                  "JOSE": {"type": "custom", "voice": "Eric", "seed": "5"}}
        # The main-key spelling reaches the saved alias.
        self.assertEqual("ANNA", get_resolved_speaker("José", voices))
        # The independently configured plain case keeps its own voice.
        self.assertEqual("JOSE", get_resolved_speaker("Jose", voices))
        self.assertEqual("Eric",
                         voices[get_resolved_speaker("Jose", voices)]["voice"])
        # A spelling only the accent fold would join is ambiguous: neither
        # independently configured voice is chosen for it.
        self.assertEqual("JOSÊ", get_resolved_speaker("JOSÊ", voices))
        self.assertEqual("JOSÊ", get_chunk_render_voice_selection(
            voices, "JOSÊ", {"speaker": "JOSÊ", "text": "Hello."}, 0)[0])

    def test_a_third_spelling_speaks_with_the_one_voice_of_the_others(self):
        """#3698: the audio start accepts this book, so every line of it must have a voice."""
        eric = {"type": "custom", "voice": "Eric", "seed": "-1"}
        older = {**eric, "versions": {"older": {"type": "custom", "voice": "Ryan"}}}
        for label, speaker, expected, cards in (
                ("one voice", "Jose", "JOSE", {"jose": eric, "JOSE": eric}),
                ("an accent apart", "Jose", "JOSÉ", {"José": eric, "JOSÉ": eric}),
                ("own seed and style", "Jose", "JOSE", {"JOSE": {**eric, "seed": "5"}, "jose": {**eric, "character_style": "calm"}}),
                ("linked to one card", "Jose", "ANNA", {"JOSE": {"alias_of": "ANNA"}, "jose": {"alias_of": "ANNA"}, "ANNA": eric}),
                ("linked to each other", "Jose", "jose", {"JOSE": {"alias_of": "jose"}, "jose": eric}),
                ("both change at line 4", "Jose", "JOSE", {
                    name: {**older, "version_timeline": [{"from_index": 4, "version_id": "older"}]} for name in ("JOSE", "jose")}),
                ("one recording", "Jose", "JOSE", {
                    name: {"type": "clone", "ref_audio": "designed_voices/jose.wav", "ref_text": name} for name in ("JOSE", "jose")}),
                ("an empty card has no say", "Jose", "jose", {"JOSE": {}, "jose": eric}),
                ("a damaged card has no say", "Jose", "jose", {"JOSE": ["Eric"], "jose": eric}),
                ("two empty cards and an accent", "Jose", "JOSÉ", {"JOSE": {}, "jose": {}, "JOSÉ": eric}),
                ("a narrator", "narrator", "NARRATOR", {"Narrator": eric, "NARRATOR": eric}),
                ("the card of the same person first", "anna bell", "ANNA BELL", {"ANN ABELL": eric, "ANNA BELL": eric})):
            for order in (list(cards), list(reversed(cards))):
                with self.subTest(label, order=order):
                    voices = {name: cards[name] for name in order}
                    before = json.dumps(voices)
                    self.assertEqual(expected, get_resolved_speaker(speaker, voices))
                    row = {"speaker": speaker, "text": "Hello."}
                    name, resolved, _ = get_chunk_render_voice_selection(voices, speaker, row, 0)
                    self.assertEqual((expected, "clone" if label == "one recording" else "custom"), (name, resolved[name]["type"]))
                    self.assertEqual({expected}, set(get_chunk_voice_inputs(voices, row, 0)))
                    self.assertEqual(before, json.dumps(voices))

    def test_two_voices_are_never_chosen_between(self):
        eric, ryan = ({"type": "custom", "voice": voice, "seed": "-1"} for voice in ("Eric", "Ryan"))
        later = {**eric, "versions": {"older": ryan}, "version_timeline": [{"from_index": 4, "version_id": "older"}]}
        lora = {"type": "lora", "adapter_id": "tenor", "adapter_path": "lora_models/tenor"}
        for label, cards in (
                ("two presets", {"JOSE": eric, "jose": ryan}),
                ("only one changes later in the book", {"JOSE": eric, "jose": later}),
                ("they change on other lines", {"JOSE": {**later, "version_timeline": [{"from_index": 5, "version_id": "older"}]},
                                                "jose": later}),
                ("two recordings", {"JOSE": {"type": "clone", "ref_audio": "a.wav"}, "jose": {"type": "clone", "ref_audio": "b.wav"}}),
                ("two trained voices", {"JOSE": lora, "jose": {**lora, "adapter_id": "alto"}}),
                ("a preset and a trained voice", {"JOSE": {**lora, "adapter_id": "Eric"}, "jose": eric}),
                ("two descriptions", {"JOSE": {"type": "design", "description": "low"}, "jose": {"type": "design", "description": "high"}}),
                ("another person", {"JO SE": eric, "JOS E": ryan}),
                ("no card can speak", {"JOSE": {}, "jose": "broken"}),
                ("no cards", {})):
            with self.subTest(label):
                self.assertEqual("Jose", get_resolved_speaker("Jose", cards))
        # As with one card for each: capital letters are closer than accents.
        cards = {"JOSE": eric, "jose": eric, "JOSÉ": ryan}
        self.assertEqual(["JOSE", "JOSÉ", "Jòse"], [get_resolved_speaker(name, cards) for name in ("Jose", "José", "Jòse")])

    def test_invisible_only_legacy_alias_is_ignored_by_render_but_still_invalid(self):
        # #2408: the runtime reads an invisible-only alias as no alias, while
        # the persona/alias registry diagnostic still refuses to save it.
        voices = {"JOSÉ": {"type": "custom", "voice": "Ryan", "seed": "-1",
                          "alias_of": "\u00ad"}}
        self.assertEqual("JOSÉ", get_resolved_speaker("JOSÉ", voices))
        self.assertEqual("JOSÉ", get_resolved_speaker("José", voices))
        self.assertEqual("JOSÉ", get_chunk_render_voice_selection(
            voices, "José", {"speaker": "José", "text": "Hello."}, 0)[0])
        self.assertEqual("Ryan", get_chunk_voice_inputs(
            voices, {"speaker": "José", "text": "Hello."}, 0)["JOSÉ"]["voice"])
        with self.assertRaises(ValueError):
            generate_personas.get_validated_voice_alias_map(voices)


if __name__ == "__main__":
    unittest.main()
