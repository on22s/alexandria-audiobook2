"""Standalone tests for damaged persona voice cards (#4107, #3842).

Kept separate from test_generate_personas.py to stay bare-Python CI safe and
conflict-free with unrelated persona test changes.
"""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import generate_personas as gp
import elinalise_advanced_personas
import elinalise_persona_llm
from tests.refactor_patch_helpers import patch_family
from speaker_traits import get_persona_state_targets


def _state_script(speaker_a="PIP", speaker_b="BOB"):
    rows = []
    for age in ("child", "adult"):
        rows.append({"speaker": "NARRATOR", "text": f"{age} scene begins."})
        rows.extend(
            {"speaker": speaker_a, "text": f"{age} dialogue {index}.",
             "speaker_gender": "male", "speaker_age_group": age}
            for index in range(10)
        )
    rows.append({"speaker": speaker_b, "text": "Hello from the other character."})
    return rows


class SaveGeneratedVoiceConfigCorruptVersionsTests(unittest.TestCase):
    """#4107: truthy and falsy non-dict `versions` must not crash save_generated_voice_config."""

    def test_save_handles_non_dict_versions_when_unchanged_on_disk(self):
        new_version = {"type": "clone", "ref_audio": "designed_voices/v1.wav",
                       "ref_text": "Hello.", "description": "Warm."}
        for bad_versions in (123, ["bad"], "corrupt", True, None, [], "", 0):
            with self.subTest(bad_versions=bad_versions), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "voice_config.json"
                initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": bad_versions}}
                path.write_text(json.dumps(initial), encoding="utf-8")
                generated = {"ALICE": {"type": "custom", "voice": "Ryan",
                                       "versions": {"v1": dict(new_version)}}}
                merged = gp.save_generated_voice_config(
                    str(path), generated, initial, ["ALICE"], {})
                self.assertIsInstance(merged["ALICE"]["versions"], dict)
                self.assertEqual(new_version, merged["ALICE"]["versions"]["v1"])
                on_disk = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(new_version, on_disk["ALICE"]["versions"]["v1"])

    def test_save_preserves_concurrent_non_dict_versions_without_crashing(self):
        new_version = {"type": "clone", "ref_audio": "designed_voices/v1.wav",
                       "ref_text": "Hello.", "description": "Warm."}
        for bad_latest in (123, ["bad"], "corrupt", True):
            with self.subTest(bad_latest=bad_latest), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "voice_config.json"
                initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {}}}
                on_disk_before = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": bad_latest}}
                path.write_text(json.dumps(on_disk_before), encoding="utf-8")
                generated = {"ALICE": {"type": "custom", "voice": "Ryan",
                                       "versions": {"v1": dict(new_version)}}}
                merged = gp.save_generated_voice_config(
                    str(path), generated, initial, ["ALICE"], {})
                self.assertEqual(bad_latest, merged["ALICE"]["versions"])
                self.assertIs(type(bad_latest), type(merged["ALICE"]["versions"]))
                self.assertEqual(bad_latest, json.loads(path.read_text(encoding="utf-8"))["ALICE"]["versions"])
        for before_versions, bad_latest in ((1, True), (0, False), (True, 1), (False, 0)):
            with self.subTest(before=before_versions, bad_latest=bad_latest), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "voice_config.json"
                initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": before_versions}}
                on_disk_before = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": bad_latest}}
                path.write_text(json.dumps(on_disk_before), encoding="utf-8")
                generated = {"ALICE": {"type": "custom", "voice": "Ryan",
                                       "versions": {"v1": dict(new_version)}}}
                merged = gp.save_generated_voice_config(
                    str(path), generated, initial, ["ALICE"], {})
                self.assertEqual(bad_latest, merged["ALICE"]["versions"])
                self.assertIs(type(bad_latest), type(merged["ALICE"]["versions"]))

    def test_save_handles_non_dict_initial_versions_repaired_concurrently_on_disk(self):
        human_v2 = {"type": "lora", "adapter_id": "human_v2", "adapter_path": "lora_models/human_v2"}
        gen_v1 = {"type": "clone", "ref_audio": "designed_voices/v1.wav",
                  "ref_text": "Hello.", "description": "Warm."}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_config.json"
            initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": 123}}
            on_disk_before = {"ALICE": {"type": "custom", "voice": "Ryan",
                                        "versions": {"v2": dict(human_v2)}}}
            path.write_text(json.dumps(on_disk_before), encoding="utf-8")
            generated = {"ALICE": {"type": "custom", "voice": "Ryan",
                                   "versions": {"v1": dict(gen_v1)}}}
            merged = gp.save_generated_voice_config(
                str(path), generated, initial, ["ALICE"], {})
            self.assertEqual({"v2": human_v2, "v1": gen_v1}, merged["ALICE"]["versions"])

    def test_state_publisher_handles_non_dict_versions_in_base(self):
        new_version = {"type": "clone", "ref_audio": "designed_voices/v1.wav",
                       "ref_text": "Hello.", "description": "Warm."}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_config.json"
            initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": 123}}
            path.write_text(json.dumps(initial), encoding="utf-8")
            publisher = gp.StatePublisher(str(path), initial, book_snapshot=None, roster=["ALICE"])
            generated = {"ALICE": {"type": "custom", "voice": "Ryan",
                                   "versions": {"v1": dict(new_version)}}}
            result = publisher.publish(generated, "ALICE", "v1")
            self.assertEqual(new_version, result["ALICE"]["versions"]["v1"])
            self.assertEqual(new_version, publisher.base["ALICE"]["versions"]["v1"])
        for bad_disk in ([1], 123, "bad", True):
            with self.subTest(bad_disk=bad_disk), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "voice_config.json"
                initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {}}}
                path.write_text(json.dumps({"ALICE": {"type": "custom", "voice": "Ryan", "versions": bad_disk}}),
                                encoding="utf-8")
                publisher = gp.StatePublisher(str(path), initial, book_snapshot=None, roster=["ALICE"])
                gen1 = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {"v1": dict(new_version)}}}
                res1 = publisher.publish(gen1, "ALICE", "v1")
                gen2 = {"ALICE": {"type": "custom", "voice": "Ryan",
                                  "versions": {"v1": dict(new_version), "v2": dict(new_version)}}}
                res2 = publisher.publish(gen2, "ALICE", "v2")
                self.assertEqual(bad_disk, res1["ALICE"]["versions"])
                self.assertIs(type(bad_disk), type(res1["ALICE"]["versions"]))
                self.assertEqual(bad_disk, res2["ALICE"]["versions"])
                self.assertIs(type(bad_disk), type(res2["ALICE"]["versions"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_config.json"
            initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {}}}
            path.write_text(json.dumps({"ALICE": "text"}), encoding="utf-8")
            publisher = gp.StatePublisher(str(path), initial, book_snapshot=None, roster=["ALICE"])
            gen1 = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {"v1": dict(new_version)}}}
            res1 = publisher.publish(gen1, "ALICE", "v1")
            res2 = publisher.publish(gen1, "ALICE", "v1")
            self.assertEqual("text", res1["ALICE"])
            self.assertEqual("text", res2["ALICE"])
            self.assertEqual("text", publisher.base["ALICE"])


class DamagedVoiceCardNewOnlyTests(unittest.TestCase):
    """#3842: --new-only persona runs must not crash on damaged saved voice cards."""

    def test_get_selected_speakers_new_only_handles_damaged_cards_without_crashing(self):
        script = [{"speaker": "PIP", "text": "Hi."}, {"speaker": "BOB", "text": "Yo."}]
        options = SimpleNamespace(new_only=True, speaker="", speakers="")
        damaged_cards = (
            "text",
            123,
            ["bad"],
            True,
            None,
            {"type": "custom", "description": 123},
            {"type": "custom", "description": ["bad"]},
        )
        for bad in damaged_cards:
            with self.subTest(bad=bad):
                selected = gp.get_selected_speakers(script, {"PIP": bad}, options, {})
                self.assertEqual(["PIP", "BOB"], selected)

        # Valid set card with non-dict versions does not crash get_pending_state_targets.
        state_script = _state_script()
        targets = get_persona_state_targets(state_script)
        self.assertTrue(targets.get("PIP"))
        for bad_versions in ([], 123, "bad", True, None):
            with self.subTest(bad_versions=bad_versions):
                voice_cfg = {"PIP": {"type": "custom", "description": "ok", "versions": bad_versions}}
                selected = gp.get_selected_speakers(state_script, voice_cfg, options, targets)
                self.assertEqual(["NARRATOR", "PIP", "BOB"], selected)

        # Valid unset vs valid set control cases remain unchanged.
        self.assertEqual(
            ["PIP", "BOB"],
            gp.get_selected_speakers(script, {"PIP": {"type": "custom", "voice": "Ryan"}}, options, {}),
        )
        self.assertEqual(
            ["BOB"],
            gp.get_selected_speakers(script, {"PIP": {"type": "custom", "description": "Warm."}}, options, {}),
        )

    def test_get_pending_state_targets_handles_damaged_version_entry(self):
        state_script = _state_script()
        targets = get_persona_state_targets(state_script)
        first_id = targets["PIP"][0]["version_id"]
        for bad_entry in ("text", 123, {"type": "custom", "description": 123}):
            with self.subTest(bad_entry=bad_entry):
                pending = gp.get_pending_state_targets(
                    state_script, "PIP",
                    {"type": "custom", "description": "Warm.", "versions": {first_id: bad_entry}},
                    new_only=True, state_targets=targets,
                )
                self.assertTrue(any(t["version_id"] == first_id for t in pending))

    def test_run_advanced_persona_generation_skips_and_reports_damaged_state_card(self):
        state_script = _state_script()
        targets = get_persona_state_targets(state_script)
        args = SimpleNamespace(new_only=True, age_group="", state_version="",
                               narration_window=2, context_lines=10, recovered_speaker="")
        called_regular = []

        def fake_regular(script, speakers, samples, voice_config, *a, **kw):
            called_regular.extend(speakers)
            for name in speakers:
                voice_config[name] = {"type": "clone", "ref_audio": f"designed_voices/{name}.wav",
                                      "ref_text": "Hello.", "description": "Clear voice."}
            return []

        with patch.object(elinalise_advanced_personas, "_run_advanced_speaker_generation", side_effect=fake_regular):
            failures, updated = gp.run_advanced_persona_generation(
                state_script, ["PIP", "BOB"], {"PIP": ["Hi."], "BOB": ["Yo."]},
                {"PIP": "text"}, None, "model", None, ".", args, state_targets=targets,
            )
        self.assertEqual(["PIP"], failures)
        self.assertEqual(["BOB"], called_regular)
        self.assertEqual("text", updated["PIP"])
        self.assertEqual("clone", updated["BOB"]["type"])

    def test_main_new_only_regular_and_advanced_voice_bob_and_report_damaged_pip(self):
        for extra_args in (["--new-only"], ["--new-only", "--advanced"]):
            with self.subTest(args=extra_args), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "annotated_script.json").write_text(json.dumps([
                    {"speaker": "PIP", "text": "A long enough line for Pip to speak clearly."},
                    {"speaker": "BOB", "text": "A long enough line for Bob to speak clearly."},
                ]), encoding="utf-8")
                (root / "voice_config.json").write_text(json.dumps({"PIP": "text"}), encoding="utf-8")
                (root / "state.json").write_text(
                    json.dumps({"active_book_id": "book1", "book_generation": "gen1"}),
                    encoding="utf-8",
                )

                def fake_generate_wav(data_dir, engine, description, ref_text):
                    wav = Path(data_dir) / "tmp_preview.wav"
                    wav.write_bytes(b"RIFF0000WAVE")
                    return str(wav)

                def fake_persona(*args, **kwargs):
                    label = args[6] if len(args) > 6 else ""
                    line = ("A long enough line for Pip to speak clearly."
                            if "PIP" in str(label) else "A long enough line for Bob to speak clearly.")
                    return {"description": "Warm, steady baritone voice.", "ref_text": line}

                with patch.object(sys, "argv", ["generate_personas.py", *extra_args]), \
                        patch.object(gp, "get_runtime_data_dir", return_value=str(root)), \
                        patch.object(gp, "load_app_config", return_value={}), \
                        patch.object(gp, "ensure_ideal_settings", return_value=(None, {"context_length": 4096}, "ok")), \
                        patch.object(gp, "make_run_client", return_value=object()), \
                        patch.object(gp, "TTSEngine", return_value=object()), \
                        patch_family((elinalise_persona_llm, elinalise_advanced_personas), "request_persona_with_evidence", side_effect=fake_persona), \
                        patch.object(elinalise_advanced_personas, "_discover_batch_characters", return_value={"PIP": {}, "BOB": {}}), \
                        patch.object(elinalise_advanced_personas, "_generate_persona_preview_wav", side_effect=fake_generate_wav), \
                        patch("builtins.print") as mock_print:
                    with self.assertRaisesRegex(RuntimeError, r"^Persona generation failed for: PIP$"):
                        gp.main()
                printed = "\n".join(" ".join(str(part) for part in call.args) for call in mock_print.call_args_list)
                self.assertNotIn("PersonaContextRecoveryError", printed)

                saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
                self.assertEqual("text", saved["PIP"])
                self.assertIsInstance(saved.get("BOB"), dict)
                self.assertEqual("clone", saved["BOB"].get("type"))
                self.assertTrue(saved["BOB"].get("ref_audio"))

    def test_refuse_split_persona_run_does_not_swallow_damaged_card_attribute_error(self):
        from core import AppError
        import routers.voices as voices_router
        from tests.refactor_patch_helpers import patch_family
        from tests.voice_route_family import VOICE_ROUTE_MODULES

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotated_script.json").write_text(json.dumps([
                {"speaker": "PIP", "text": "Hi."},
                {"speaker": "MIRA", "text": "Hello."},
                {"speaker": "Mira", "text": "Again."},
                {"speaker": "mira", "text": "Third spelling."},
            ]), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps({
                "PIP": "text",
                "MIRA": {"type": "lora", "adapter_id": "a", "adapter_path": "lora_models/a"},
                "Mira": {"type": "lora", "adapter_id": "b", "adapter_path": "lora_models/b"},
            }), encoding="utf-8")
            (root / "state.json").write_text(
                json.dumps({"active_book_id": "book1", "book_generation": "gen1"}),
                encoding="utf-8",
            )
            request = SimpleNamespace(new_only=True, advanced=False, state_version="", speaker="", speakers="")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")):
                with self.assertRaises(AppError) as caught:
                    voices_router._refuse_split_persona_run(request)
            self.assertEqual(409, caught.exception.status_code)
