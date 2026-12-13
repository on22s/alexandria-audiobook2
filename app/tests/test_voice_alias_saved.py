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
from tts import (get_chunk_render_voice_selection, get_chunk_voice_inputs,
                 get_resolved_speaker, resolve_flat_ensemble_members, VoiceAliasResolutionError)


def save(voice_path, payload):
    items = {name: voices_module.VoiceConfigItem(**entry) for name, entry in payload.items()}
    with patch.object(voices_module, "VOICE_CONFIG_PATH", voice_path):
        snapshot = voices_module._ensure_voice_snapshot()
        asyncio.run(voices_module.save_voice_config(items, snapshot['revision'], snapshot['book_token']))
    with open(voice_path, encoding="utf-8") as fh:
        return json.load(fh)


class AliasSurvivesSaveTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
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
        import speaker_identity as identity
        voices = {f"PERSON{i}": {"type": "custom", "voice": "Ryan"} for i in range(500)}
        for spelling, expected, main_calls, folded_calls in (
                ("PERSON499", "PERSON499", 0, 0),
                ("Person499", "PERSON499", 501, 0),
                ("Pérson499", "PERSON499", 501, 501),
                ("Other", "Other", 501, 501)):
            with self.subTest(spelling=spelling), \
                 patch.object(identity, "get_main_speaker_identity_key",
                              wraps=identity.get_main_speaker_identity_key) as main, \
                 patch.object(identity, "get_speaker_identity_key",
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
