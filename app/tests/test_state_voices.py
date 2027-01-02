"""A character's voice follows its settled age/gender states (#653 PR 2): the
state timeline, script line -> chunk, the per-chunk version overlay, the
ranked voice sources for a state (premade library voices before generating,
unused before used), and the routes that suggest, apply and clear it."""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

import tts
from routers import voices as voices_module
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from speaker_traits import (PERSIST_LINES, get_chunk_index_for_entry, get_speaker_trait_summary,
                            get_state_timeline)


def line(speaker, text, gender="male", age="toddler"):
    return {"speaker": speaker, "text": text, "speaker_gender": gender,
            "speaker_age_group": age, "speaker_ageless": False}


def grow_up_script():
    """ZAVY: 12 toddler lines, a stray 3-line 'adult' stretch, then 12 child
    lines; VELA one steady state throughout."""
    script = [{"speaker": "NARRATOR", "text": "Chapter 1: Birth"}]
    script += [line("ZAVY", f"baby line {i}") for i in range(12)]
    script += [line("ZAVY", f"stray line {i}", age="adult") for i in range(3)]
    script += [line("VELA", f"vela line {i}", "female", "young_adult") for i in range(12)]
    script += [{"speaker": "NARRATOR", "text": "Years passed. Chapter 5: The Child"}]
    script += [line("ZAVY", f"child line {i}", age="child") for i in range(12)]
    return script


class StateTimelineTests(unittest.TestCase):
    def test_states_match_the_summary_and_start_at_the_settling_line(self):
        script = grow_up_script()
        timeline = get_state_timeline(script)
        self.assertNotIn("VELA", timeline)   # one state -> nothing to switch
        zavy = timeline["ZAVY"]
        self.assertEqual([("male", "toddler"), ("male", "child")],
                         [(s["gender"], s["age_group"]) for s in zavy])
        summary = get_speaker_trait_summary([e for e in script if e.get("speaker") == "ZAVY"])
        self.assertEqual([{"gender": s["gender"], "age_group": s["age_group"]} for s in zavy],
                         summary["states"])
        self.assertEqual("baby line 0", script[zavy[0]["from_entry"]]["text"])
        self.assertEqual("child line 0", script[zavy[1]["from_entry"]]["text"])

    def test_a_short_stray_stretch_is_not_a_state(self):
        script = grow_up_script()
        self.assertLess(3, PERSIST_LINES)
        ages = [s["age_group"] for s in get_state_timeline(script)["ZAVY"]]
        self.assertNotIn("adult", ages)


class LineToChunkTests(unittest.TestCase):
    chunks = [{"speaker": "NARRATOR", "text": "Chapter 1"},
              {"speaker": "Zavy", "text": "Hello there.  How are\nyou? I'm fine."},
              {"speaker": "VELA", "text": "I'm fine."},
              {"speaker": "ZAVY", "text": "I'm fine. Edited later."}]

    def test_merged_and_reflowed_chunks_still_map_by_content(self):
        self.assertEqual(1, get_chunk_index_for_entry(self.chunks, "ZAVY", "How are you?"))

    def test_the_search_starts_at_start_and_respects_the_speaker(self):
        self.assertEqual(1, get_chunk_index_for_entry(self.chunks, "ZAVY", "I'm fine."))
        self.assertEqual(3, get_chunk_index_for_entry(self.chunks, "ZAVY", "I'm fine.", start=2))
        self.assertEqual(2, get_chunk_index_for_entry(self.chunks, "VELA", "I'm fine."))

    def test_an_unmatched_line_is_none_not_a_guess(self):
        self.assertIsNone(get_chunk_index_for_entry(self.chunks, "ZAVY", "never said"))
        self.assertIsNone(get_chunk_index_for_entry(self.chunks, "ZAVY", ""))


class VersionOverlayTests(unittest.TestCase):
    entry = {"type": "custom", "voice": "Ryan", "character_style": "toddler voice", "seed": "7",
             "versions": {"child": {"type": "lora", "adapter_id": "kid_a",
                                    "adapter_path": "lora_models/kid_a", "age_group": "child"}},
             "version_timeline": [{"from_index": 40, "version_id": "child"}]}

    def test_the_version_applies_from_its_chunk_on(self):
        config = {"ZAVY": self.entry}
        before = tts.voice_config_for_chunk(config, "ZAVY", 39)["ZAVY"]
        after = tts.voice_config_for_chunk(config, "ZAVY", 40)["ZAVY"]
        self.assertEqual(("custom", None), (before["type"], before.get("adapter_id")))
        self.assertEqual(("lora", "kid_a", "lora_models/kid_a"),
                         (after["type"], after["adapter_id"], after["adapter_path"]))
        self.assertEqual("7", after["seed"])                       # untouched fields carry over
        self.assertNotEqual("child", after.get("age_group"))       # the version's label is not
        self.assertEqual("custom", config["ZAVY"]["type"])         # the file is untouched

    def test_no_timeline_returns_the_same_object(self):
        config = {"ZAVY": {k: v for k, v in self.entry.items() if k != "version_timeline"}}
        self.assertIs(config, tts.voice_config_for_chunk(config, "ZAVY", 500))

    def test_a_missing_version_falls_back_to_the_main_voice(self):
        entry = {**self.entry, "version_timeline": [{"from_index": 0, "version_id": "gone"}]}
        self.assertEqual("custom", tts.voice_config_for_chunk({"ZAVY": entry}, "ZAVY", 5)["ZAVY"]["type"])

    def test_a_null_point_returns_to_the_main_voice(self):
        entry = {**self.entry, "version_timeline": [{"from_index": 40, "version_id": "child"},
                                                    {"from_index": 90, "version_id": None}]}
        types = [tts.voice_config_for_chunk({"ZAVY": entry}, "ZAVY", i)["ZAVY"]["type"] for i in (39, 40, 89, 90)]
        self.assertEqual(["custom", "lora", "lora", "custom"], types)

    def test_style_timeline_still_applies_on_top(self):
        entry = {**self.entry, "style_timeline": [{"from_index": 60, "character_style": "seven, bright"}]}
        at_70 = tts.voice_config_for_chunk({"ZAVY": entry}, "ZAVY", 70)["ZAVY"]
        self.assertEqual(("lora", "seven, bright"), (at_70["type"], at_70["character_style"]))


def candidate(adapter_id, gender, age, kind="lora"):
    return {"adapter_id": adapter_id, "name": adapter_id.title(), "type": kind,
            "gender": gender, "age_group": age, "description": ""}


class VoiceSourceTests(unittest.TestCase):
    candidates = [candidate("girl_a", "female", "child"), candidate("boy_used", "male", "child"),
                  candidate("boy_free", "male", "child", "builtin_lora"),
                  candidate("man_free", "male", "adult"), candidate("boy_unknown_age", "male", "unknown"),
                  candidate("teen_free", "male", "teen")]
    users = {"boy_used": ["PAUL"], "mine": ["ZAVY"]}

    def sources(self, state, entry=None, users=None):
        return voices_module.get_state_voice_sources(state, "ZAVY", entry or {}, self.candidates,
                                                     self.users if users is None else users)

    def test_unused_library_voices_come_before_used_ones_and_gender_is_respected(self):
        got = self.sources({"gender": "male", "age_group": "child"})
        self.assertEqual("boy_free", got["library_unused"][0]["adapter_id"])
        self.assertEqual(["boy_used"], [c["adapter_id"] for c in got["library_used"]])
        self.assertEqual(["PAUL"], got["library_used"][0]["used_by"])
        ids = [c["adapter_id"] for c in got["library_unused"] + got["library_used"]]
        self.assertNotIn("girl_a", ids)
        self.assertNotIn("man_free", ids)            # 3 bands from child
        self.assertNotIn("boy_unknown_age", ids)     # an unknown age is not a match
        self.assertFalse(got["offer_generate"])

    def test_early_childhood_stages_match_the_librarys_child(self):
        for age in ("infant", "toddler", "young_child"):
            got = self.sources({"gender": "male", "age_group": age})
            self.assertEqual("boy_free", got["library_unused"][0]["adapter_id"], age)

    def test_the_library_voice_is_saved_with_the_suggestion_shape(self):
        got = self.sources({"gender": "male", "age_group": "child"})
        self.assertEqual({"type": "builtin_lora", "adapter_id": "boy_free",
                          "adapter_path": "builtin_lora/boy_free"}, got["library_unused"][0]["config"])
        self.assertEqual("lora_models/boy_used", got["library_used"][0]["config"]["adapter_path"])

    def test_a_matching_version_is_offered_first(self):
        entry = {"versions": {"young": {"type": "design", "age_group": "child"},
                              "old": {"type": "design", "age_group": "elderly"},
                              "girl": {"type": "design", "age_group": "child", "gender": "female"}}}
        got = self.sources({"gender": "male", "age_group": "toddler"}, entry)
        self.assertEqual(["young"], [v["version_id"] for v in got["versions"]])

    def test_generating_is_offered_only_when_nothing_fits(self):
        got = self.sources({"gender": "female", "age_group": "elderly"})
        self.assertEqual(([], [], [], True), (got["versions"], got["library_unused"],
                                              got["library_used"], got["offer_generate"]))

    def test_a_voice_this_character_already_uses_is_not_suggested(self):
        got = self.sources({"gender": "male", "age_group": "child"}, users={"boy_free": ["ZAVY"]})
        ids = [c["adapter_id"] for c in got["library_unused"] + got["library_used"]]
        self.assertNotIn("boy_free", ids)

    def test_users_count_main_voices_and_versions(self):
        config = {"PAUL": {"type": "lora", "adapter_id": "a"},
                  "OLVERA": {"type": "custom", "versions": {"old": {"type": "builtin_lora", "adapter_id": "b"}}},
                  "NIVEL": {"type": "custom", "adapter_id": "stale_custom_field"}}
        self.assertEqual({"a": ["PAUL"], "b": ["OLVERA"]}, voices_module.get_adapter_users(config))


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = self.tmp.name
        self.script_path = os.path.join(tmp, "script.json")
        self.voice_path = os.path.join(tmp, "voices.json")
        self.chunks_path = os.path.join(tmp, "chunks.json")
        script = grow_up_script()
        Path(self.script_path).write_text(json.dumps(script), encoding="utf-8")
        chunks = [{"speaker": e["speaker"], "text": e["text"]} for e in script]
        Path(self.chunks_path).write_text(json.dumps(chunks), encoding="utf-8")
        Path(self.voice_path).write_text(json.dumps({
            "ZAVY": {"type": "custom", "voice": "Ryan",
                     "versions": {"child": {"type": "lora", "adapter_id": "kid", "age_group": "child"}}},
            "VELA": {"type": "lora", "adapter_id": "boy_used"}}), encoding="utf-8")
        self.patches = [patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", self.script_path),
                        patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", self.voice_path),
                        patch_family(VOICE_ROUTE_MODULES, "CHUNKS_PATH", self.chunks_path),
                        patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates",
                                     return_value=VoiceSourceTests.candidates)]
        for p in self.patches:
            p.__enter__()

    def tearDown(self):
        for p in reversed(self.patches):
            p.__exit__(None, None, None)
        self.tmp.cleanup()

    def saved(self):
        return json.loads(Path(self.voice_path).read_text(encoding="utf-8"))

    def test_channel_returns_select_the_same_version_and_reject_wrong_boundaries(self):
        from speaker_traits import get_persona_state_targets
        script = [line("ZAVY", "Here.", age="child"), dict(line("ZAVY", "Wait.", "female", "unknown"),
                  voice_channel="telepathy"), line("ZAVY", "Yes.", age="child")]
        Path(self.script_path).write_text(json.dumps(script), encoding="utf-8")
        Path(self.chunks_path).write_text(json.dumps(script), encoding="utf-8")
        targets = get_persona_state_targets(script)["ZAVY"]
        versions = {t["version_id"]: {"type": "custom", "voice": "Ryan", "age_group": t["age_group"],
                                      "persona_state": t} for t in targets}
        Path(self.voice_path).write_text(json.dumps({"ZAVY": {"versions": versions}}), encoding="utf-8")
        states = asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))["states"]
        self.assertEqual(["outward", "telepathy", "outward"], [s["voice_channel"] for s in states])
        self.assertEqual([0, 1, 2], [s["from_index"] for s in states])
        self.assertFalse(any(s["possible_gender_reveal"] for s in states))
        for state in states:
            self.assertEqual([state["state_version"]], [v["version_id"] for v in state["sources"]["versions"]])
        points = [{"from_index": s["from_index"], "version_id": s["state_version"]} for s in states]
        self.assertEqual(points[0]["version_id"], points[2]["version_id"])
        request = voices_module.VersionTimelineRequest(points=points)
        asyncio.run(voices_module.save_version_timeline("ZAVY", request))
        self.assertEqual([p["version_id"] for p in points],
                         [p["version_id"] for p in self.saved()["ZAVY"]["version_timeline"]])
        points[1]["version_id"] = points[0]["version_id"]
        with self.assertRaises(HTTPException) as caught:
            asyncio.run(voices_module.save_version_timeline("ZAVY", voices_module.VersionTimelineRequest(points=points)))
        self.assertEqual(409, caught.exception.status_code)

    def test_a_gender_review_shows_once_and_a_damaged_channel_is_refused(self):
        script = []
        for i in range(10):
            script += [line("ZAVY", f"Here {i}.", "female", "adult"),
                       dict(line("ZAVY", f"Wait {i}.", "female", "adult"), voice_channel="telepathy")]
        script[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "adult"}
        for path in (self.script_path, self.chunks_path):
            Path(path).write_text(json.dumps(script), encoding="utf-8")
        states = asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))["states"]
        self.assertEqual([0], [s["from_entry"] for s in states if s["possible_gender_reveal"]])
        script[1]["voice_channel"] = "whisper"
        Path(self.script_path).write_text(json.dumps(script), encoding="utf-8")
        with self.assertRaises(HTTPException):
            asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))

    def test_malformed_voice_channel_returns_client_error_across_state_routes(self):
        for metadata in ({"voice_channel": "bogus"}, {"speaker_trait_seed": {"gender": 3}}):
            with self.subTest(metadata=metadata):
                self.check_invalid_metadata(metadata)

    def check_invalid_metadata(self, metadata):
        from book_state_transaction import ensure_book_state, get_book_snapshot, get_book_snapshot_token
        with tempfile.TemporaryDirectory() as book_dir:
            sp = os.path.join(book_dir, "annotated_script.json")
            vp = os.path.join(book_dir, "voice_config.json")
            cp = os.path.join(book_dir, "chunks.json")
            bad_script = [dict(line("ZAVY", "Here.", age="child"), **metadata)]
            Path(sp).write_text(json.dumps(bad_script), encoding="utf-8")
            Path(cp).write_text(json.dumps([{"speaker": "ZAVY", "text": "Here."}]), encoding="utf-8")
            state_id = "state_000000000000000000000000"
            Path(vp).write_text(json.dumps({
                "ZAVY": {"type": "custom", "voice": "Ryan",
                         "versions": {state_id: {"type": "custom", "voice": "Ryan",
                                                 "persona_state": {"from_entry": 0}}}}
            }), encoding="utf-8")
            book_patches = [patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", sp),
                            patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", vp),
                            patch_family(VOICE_ROUTE_MODULES, "CHUNKS_PATH", cp)]
            for patcher in book_patches:
                patcher.__enter__()
            try:
                with ensure_book_state(book_dir):
                    token = get_book_snapshot_token(
                        get_book_snapshot(book_dir, allow_missing_script=True, include_voices=False))
                with self.assertRaises(HTTPException) as refused:
                    asyncio.run(voices_module.get_voices())
                self.assertEqual(400, refused.exception.status_code)
                before = Path(vp).read_bytes()
                for label, action in (
                    ("state_timeline", lambda: asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))),
                    ("persona_steps", lambda: asyncio.run(voices_module.get_persona_steps())),
                    ("save_persona_step", lambda: asyncio.run(voices_module.save_persona_step(
                        voices_module.PersonaDescriptionRequest(
                            speaker="ZAVY", version_id=state_id, book_token=token, description="Warm")))),
                    ("design_lines", lambda: asyncio.run(voices_module.get_voice_design_lines(
                        "ZAVY", version_id=state_id, book_token=token))),
                    ("save_version", lambda: asyncio.run(voices_module.save_voice_version(
                        "ZAVY", voices_module.VoiceVersionRequest(
                            version_id=state_id, config={"type": "custom", "voice": "Ryan"}, book_token=token)))),
                    ("remove_version", lambda: asyncio.run(voices_module.remove_voice_version(
                        "ZAVY", state_id, book_token=token))),
                    ("approval", lambda: asyncio.run(voices_module.set_voice_approval(
                        "ZAVY", voices_module.VoiceApprovalRequest(
                            version_id=state_id, persona_status="approved", book_token=token)))),
                    ("generate_personas", lambda: asyncio.run(voices_module.generate_personas(
                        None, voices_module.GeneratePersonasRequest(
                            speaker="ZAVY", state_version=state_id, book_token=token)))),
                    ("advanced_personas", lambda: asyncio.run(voices_module.generate_personas(
                        None, voices_module.GeneratePersonasRequest(speaker="ZAVY", advanced=True, book_token=token)))),
                    ("suggest_voices", lambda: voices_module._suggest_voices_impl(
                        voices_module.SuggestVoicesRequest(
                            characters=["ZAVY"], state_version=state_id, book_token=token))),
                ):
                    with self.subTest(route=label):
                        with self.assertRaises(HTTPException) as caught:
                            action()
                        self.assertEqual(409, caught.exception.status_code)
                self.assertEqual(before, Path(vp).read_bytes())
            finally:
                for patcher in reversed(book_patches):
                    patcher.__exit__(None, None, None)

    def test_the_suggestion_maps_states_to_chunks_and_ranks_sources(self):
        got = asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))
        self.assertEqual([1, 29], [s["from_index"] for s in got["states"]])
        self.assertEqual(["Chapter 1", "Chapter 5"], [s["chapter"] for s in got["states"]])
        child = got["states"][1]["sources"]
        self.assertEqual(["child"], [v["version_id"] for v in child["versions"]])
        self.assertEqual("boy_free", child["library_unused"][0]["adapter_id"])
        self.assertEqual(["VELA"], child["library_used"][0]["used_by"])
        self.assertEqual([], asyncio.run(voices_module.get_voice_state_timeline("VELA"))["states"])

    def test_a_line_said_twice_maps_to_its_own_place(self):
        script = grow_up_script()
        script[5]["text"] = script[29]["text"] = "Yes."
        Path(self.script_path).write_text(json.dumps(script), encoding="utf-8")
        chunks = [{"speaker": e["speaker"], "text": e["text"]} for e in script]
        Path(self.chunks_path).write_text(json.dumps(chunks), encoding="utf-8")
        got = asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))
        self.assertEqual([1, 29], [s["from_index"] for s in got["states"]])

    def test_without_chunks_the_states_are_still_listed(self):
        os.remove(self.chunks_path)
        got = asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))
        self.assertEqual([None, None], [s["from_index"] for s in got["states"]])
        self.assertFalse(got["chunks_built"])

    def test_apply_saves_sorted_points_and_clear_removes_them(self):
        request = voices_module.VersionTimelineRequest(points=[
            {"from_index": 29, "version_id": "child"}, {"from_index": 1, "version_id": "child"}])
        res = asyncio.run(voices_module.save_version_timeline("ZAVY", request))
        self.assertEqual([1, 29], [p["from_index"] for p in res["version_timeline"]])
        self.assertEqual(res["version_timeline"], self.saved()["ZAVY"]["version_timeline"])
        view = asyncio.run(voices_module.get_voice_state_timeline("ZAVY"))
        asyncio.run(voices_module.clear_version_timeline(
            "ZAVY", expected_timeline_revision=view["timeline_revision"]))
        self.assertNotIn("version_timeline", self.saved()["ZAVY"])
        self.assertEqual("custom", self.saved()["ZAVY"]["type"])

    def test_an_unknown_version_is_refused_and_nothing_is_written(self):
        before = Path(self.voice_path).read_bytes()
        request = voices_module.VersionTimelineRequest(points=[
            {"from_index": 1, "version_id": "child"}, {"from_index": 29, "version_id": "nope"}])
        with self.assertRaises(HTTPException) as caught:
            asyncio.run(voices_module.save_version_timeline("ZAVY", request))
        self.assertEqual(400, caught.exception.status_code)
        self.assertEqual(before, Path(self.voice_path).read_bytes())

    def test_a_return_to_the_main_voice_is_saved(self):
        request = voices_module.VersionTimelineRequest(points=[
            {"from_index": 1, "version_id": "child"}, {"from_index": 29, "version_id": None}])
        asyncio.run(voices_module.save_version_timeline("ZAVY", request))
        self.assertEqual([None], [p["version_id"] for p in self.saved()["ZAVY"]["version_timeline"]][1:])

    def test_a_negative_index_is_refused_by_the_model(self):
        with self.assertRaises(ValueError):
            voices_module.VersionTimelineRequest(points=[{"from_index": -1, "version_id": "child"}])

    def test_the_voices_tab_save_model_keeps_the_timeline(self):
        dumped = voices_module.VoiceConfigItem(
            version_timeline=[{"from_index": 3, "version_id": "child"}]).model_dump()
        self.assertEqual([{"from_index": 3, "version_id": "child"}], dumped["version_timeline"])


if __name__ == "__main__":
    unittest.main()
