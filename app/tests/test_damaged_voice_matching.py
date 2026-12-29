"""Damaged JSON rows must not become nickname evidence or suggested voices (#3927)."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import core
import find_nicknames
from routers import voices
from tests import hypothesis_profile  # noqa: F401 - installs the bounded CI profile
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES


DAMAGED = (19, 2.5, True, ["female"], {"age": "elderly"}, None, 0, False, [], {})
NON_TEXT = st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False, allow_infinity=False),
                     st.lists(st.text(), max_size=3), st.dictionaries(st.text(), st.integers(), max_size=3))


class DamagedRowTests(unittest.TestCase):
    def test_nickname_prompt_omits_damaged_rows_even_when_they_mention_two_speakers(self):
        entries = [{"speaker": "Clara", "text": "Hello."},
                   {"speaker": None, "type": "Robin", "text": "Clara and Robin wave."}]
        for value in DAMAGED:
            entries.extend([{"speaker": value, "text": "Clara and Robin leave."},
                            {"type": value, "text": "Robin calls Clara."},
                            {"speaker": "Ghost", "text": value}])
        with patch.object(find_nicknames, "call_llm_for_object", return_value={
                "aliases": {"Clara": "Robin"}}) as model, redirect_stdout(io.StringIO()) as out:
            result = find_nicknames.find_nicknames(object(), "fixture", entries)
        self.assertEqual(({"Clara": "Robin"}, {}), result)
        self.assertIn(f"WARNING: {3 * len(DAMAGED)} script line(s)", out.getvalue())
        prompt = model.call_args.args[3]
        self.assertIn("Clara and Robin wave.", prompt)
        self.assertNotIn("Clara and Robin leave.", prompt)
        self.assertNotIn("Robin calls Clara.", prompt)
        self.assertNotIn("Ghost", prompt)

    @given(NON_TEXT)
    @example(19)
    @example(None)
    def test_non_text_fields_cannot_supply_nickname_evidence(self, value):
        rows = [{"speaker": "Clara", "text": "Hello."}, {"type": "Robin", "text": "Hi."}]
        damaged = [{"speaker": value, "text": "Clara and Robin wave."}, {"speaker": "Clara", "text": value}]
        self.assertEqual(find_nicknames.collect_context(rows), find_nicknames.collect_context(rows + damaged))

    @given(NON_TEXT)
    @example(19)
    @example(None)
    @example(["elderly"])
    def test_ranking_allocation_and_state_sources_drop_the_same_damaged_rows(self, value):
        good = {"adapter_id": "ok", "type": "lora", "name": "Bright", "description": "clear",
                "age_group": "adult", "gender": "female"}
        rows = [dict(good, adapter_id="bad", favorite=True, **{field: value})
                for field in ("description", "gender", "age_group", "name")]
        rows.extend([dict(good, adapter_id=value), dict(good, adapter_id=""), value, good])
        traits = {"gender": "female", "age_group": "adult", "gender_confidence": "high", "age_confidence": "high"}
        self.assertEqual(["ok"], voices._rank_heuristic_candidates("clear", [dict(good, description=value), good]))
        self.assertEqual(["ok"], voices._rank_heuristic_candidates("clear", rows, "female", "adult"))
        self.assertEqual(["ok"], voices._rank_heuristic_candidates(value, rows, value, value))
        result = voices.get_voice_allocation(value, rows, [value, "bad"], traits, value, {}, "minor")
        self.assertEqual(("ok", ["ok"], True, False, False), result)
        rows.extend([
            dict(good, adapter_id="broken", type="clone", config={"ref_audio": value}),
            dict(good, adapter_id="nul_clone", type="clone", config={"ref_audio": "a\x00b"}),
            dict(good, adapter_id="bad_type", type=value),
            dict(good, adapter_id="empty_type", type=""),
            {"adapter_id": "no_type", "name": "NoType", "gender": "female", "age_group": "adult"},
        ])
        sources = voices.get_state_voice_sources(traits, "Clara", {}, rows, {})
        self.assertEqual(["ok"], [item["adapter_id"] for item in sources["library_unused"]])
        unnamed = {"adapter_id": "unnamed", "type": "lora", "gender": "female", "age_group": "adult"}
        unnamed_sources = voices.get_state_voice_sources(traits, "Clara", {}, [unnamed], {})
        self.assertEqual([("unnamed", "unnamed")],
                         [(item["adapter_id"], item["name"]) for item in unnamed_sources["library_unused"]])

    def test_state_sources_and_usage_ignore_broken_clone_paths_beside_valid_ones(self):
        traits = json.loads('{"gender": "female", "age_group": "adult", "type": "clone"}')
        valid = dict(traits, ref_audio="designed_voices/voice.wav")
        for path in ("", "a\x00b", None):
            with self.subTest(path=path):
                broken = dict(traits, ref_audio=path)
                candidates = [dict(traits, adapter_id="bad", config=broken),
                              dict(traits, adapter_id="ok", name="Clear", config=valid)]
                entry = dict(valid, versions={"bad": broken, "inherited": traits})
                users = voices.get_adapter_users({"Robin": entry}, candidates)
                self.assertEqual({"ok": ["Robin"]}, users)
                sources = voices.get_state_voice_sources(traits, "Clara", entry, candidates, users)
                self.assertEqual(["inherited"], [v["version_id"] for v in sources["versions"]])
                self.assertEqual([], sources["library_unused"])
                self.assertEqual([("Clear", valid)], [(v["name"], v["config"]) for v in sources["library_used"]])

    def test_state_matching_uses_clone_paths_only_for_clones_and_keeps_saved_ages(self):
        state = {"gender": "female", "age_group": "adult"}
        clone = dict(state, type="clone", ref_audio="designed_voices/voice.wav")
        candidates = [dict(clone, adapter_id="clip", age_group="child", config=clone)]
        versions = {"fixed": dict(clone, reference_age_group="adult"),
                    "distant": dict(clone, age_group="child", ref_audio="unlisted.wav")}
        cards = {"Robin": clone}
        for kind in ("lora", "builtin_lora"):
            card = dict(clone, type=kind, adapter_id=kind)
            cards[kind] = card
            candidates.append(dict(card, config=card))
            versions[kind] = dict(card, ref_audio="")
        users = voices.get_adapter_users(cards, candidates)
        self.assertEqual({"clip": ["Robin"], "lora": ["lora"], "builtin_lora": ["builtin_lora"]}, users)
        sources = voices.get_state_voice_sources(state, "Clara", {"versions": versions}, candidates, {})
        self.assertEqual(["builtin_lora", "fixed", "lora"], [v["version_id"] for v in sources["versions"]])
        self.assertCountEqual(["lora", "builtin_lora"], [row["adapter_id"] for row in sources["library_unused"]])

    def test_inference_never_reads_container_contents_as_words(self):
        self.assertEqual("elderly", voices._infer_lora_age({"age": 67}))
        self.assertEqual("unknown", voices._infer_lora_age({"age": ["elderly"], "name": {"boy": 6}}))
        self.assertEqual("unknown", voices._infer_lora_gender({"gender": 19, "description": ["alto"]}))
        self.assertEqual("unknown", voices._infer_age_group(["child"]))
        self.assertEqual("unknown", voices._infer_character_gender({"he": 1}))
        self.assertEqual("", voices.get_voice_matching_profile(["old"], {}))


class DamagedSuggestionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.script = root / "annotated_script.json"
        self.config = root / "voice_config.json"
        self.manifest = root / "lora_models" / "manifest.json"
        self.manifest.parent.mkdir()
        self.script.write_text(json.dumps([{"speaker": "Clara", "text": "Listen."}]))
        for key, path in (("SCRIPT_PATH", self.script), ("VOICE_CONFIG_PATH", self.config),
                          ("LORA_MODELS_DIR", self.manifest.parent), ("LORA_MODELS_MANIFEST", self.manifest)):
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, key, str(path)))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_script_line_counts",
                                         side_effect=lambda: core._script_line_counts(str(self.script))))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="book"))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_load_voice_library",
                                         return_value={"casts": {}, "favorites": ["old"]}))
        self.builtins = stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_load_builtin_lora_manifest",
                                                        return_value=[]))
        self.model = stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_make_llm_client",
                                                     side_effect=RuntimeError("offline fixture")))
        app = FastAPI()
        app.include_router(voices.router)
        self.client = stack.enter_context(TestClient(app))
        self.good = {"id": "ok", "name": "Bright", "voice_profile": "warm alto", "age_group": "elderly",
                     "previous_ids": ["old"], "tags": ["clear"]}

    def suggest(self, rows, cards, status=200):
        self.manifest.write_text(json.dumps(rows))
        self.config.write_text(json.dumps(cards))
        files = self.script, self.config, self.manifest
        before = [file.read_bytes() for file in files]
        response = self.client.post("/api/suggest_voices", json={"only_unset": True})
        self.assertEqual(before, [file.read_bytes() for file in files])
        self.assertEqual(status, response.status_code, response.text)
        return response.json()

    def test_manifest_rows_are_checked_before_inference_and_ranking(self):
        rows = [{"id": f"bad_{field}_{index}", field: value}
                for field in ("description", "voice_profile", "name", "age_group", "gender")
                for index, value in enumerate(DAMAGED)]
        self.builtins.return_value = [{"id": "bad_builtin", "downloaded": True, "description": 19}]
        result = self.suggest([*rows, self.good], {})
        self.assertEqual(1, result["candidate_count"])
        self.assertEqual(["ok"], result["favorites"])
        suggestion = result["suggestions"]["Clara"]
        self.assertEqual(["ok"], suggestion["ranked_adapter_ids"])
        self.assertEqual(("Bright", "female", "elderly"),
                         (suggestion["adapter_name"], suggestion["voice_gender"], suggestion["voice_age_group"]))
        self.suggest(rows, {}, 400)

    def test_invalid_identity_still_refuses_the_catalog_before_the_model(self):
        for row in ({"id": []}, {"id": "bad", "previous_ids": [False]}, {"id": "old"}):
            with self.subTest(row=row):
                result = self.suggest([self.good, row], {}, 409)
                self.assertIn("manifest", result["detail"])
        self.model.assert_not_called()

    def test_model_sees_only_valid_metadata_and_cannot_restore_a_skipped_voice(self):
        client = Mock()
        create = client.chat.completions.create
        response = Mock()
        response.message.content = json.dumps({"characters": [
            {"name": "Clara", "ranked_adapter_ids": ["damaged", [], "ok"]}]})
        create.return_value.choices = [response]
        self.model.side_effect = None
        self.model.return_value = (client, "fixture")
        with patch_family(VOICE_ROUTE_MODULES, "load_app_config", return_value={}), \
             patch_family(VOICE_ROUTE_MODULES, "get_current_status", return_value={}):
            result = self.suggest([{"id": "damaged", "name": 19}, self.good],
                                  {"Clara": {"description": "Soft", "character_style": ["loud"],
                                             "default_style": "calm"}})
        prompt = create.call_args.kwargs["messages"][1]["content"]
        self.assertIn("warm alto", prompt)
        self.assertIn("Soft calm", prompt)
        self.assertNotIn("loud", prompt)
        self.assertNotIn("damaged", prompt)
        self.assertEqual("llm", result["method"])
        self.assertEqual(["ok"], result["suggestions"]["Clara"]["ranked_adapter_ids"])

    def test_only_unset_ignores_damaged_profile_fields_and_unusable_reuse_ids(self):
        for value in DAMAGED:
            with self.subTest(value=value):
                cards = {"Clara": {"description": value, "default_style": value, "character_style": "Calm",
                                   "voice_presentation": value},
                         "Other": {"type": "lora", "adapter_id": value}, "Broken": value}
                result = self.suggest([self.good], cards)
                self.assertEqual("Calm", result["suggestions"]["Clara"]["character_style"])
                self.assertEqual(["ok"], list(result["adapter_usage"]))
                damaged_lora = {"Clara": {"type": "lora", "adapter_id": value}}
                retry = self.suggest([self.good], damaged_lora)
                self.assertEqual(["ok"], retry["suggestions"]["Clara"]["ranked_adapter_ids"])

    def test_only_unset_preserves_assigned_voices_and_ignores_non_lora_ids(self):
        for kind in ("lora", "builtin_lora", "clone"):
            with self.subTest(kind=kind):
                cards = {"Clara": {"type": kind, "adapter_id": "ok"}}
                result = self.suggest([self.good], cards)
                self.assertEqual(["Clara"] if kind == "clone" else [], list(result["suggestions"]))
        cards = {"Robin": {"type": "lora", "adapter_id": "old"}, "Clara": {"type": "lora", "adapter_id": 19}}
        result = self.suggest([self.good], cards)
        self.assertEqual(1, result["suggestions"]["Clara"]["reuse_count_before"])
        self.assertEqual(["Robin", "Clara"], result["adapter_usage"]["ok"]["characters"])

    def test_suggest_refuses_non_list_script(self):
        self.manifest.write_text(json.dumps([self.good]))
        self.config.write_text("{}")
        self.script.write_text(json.dumps({"speaker": "Clara", "text": "Listen."}))
        before = [file.read_bytes() for file in (self.script, self.config, self.manifest)]
        bad_script = self.client.post("/api/suggest_voices", json={})
        self.assertEqual(400, bad_script.status_code, bad_script.text)
        self.assertEqual(before, [file.read_bytes() for file in (self.script, self.config, self.manifest)])

    def test_suggest_treats_non_object_voice_config_as_empty_without_rewriting_it(self):
        result = self.suggest([self.good], [])
        self.assertEqual("ok", result["suggestions"]["Clara"]["adapter_id"])

    def test_suggest_refuses_malformed_state_versions(self):
        self.manifest.write_text(json.dumps([self.good]))
        self.config.write_text(json.dumps({"Clara": {"versions": 19}}))
        before = self.config.read_bytes()
        token = "0" * 64
        with patch_family(VOICE_ROUTE_MODULES, "require_current_state_target",
                          return_value={"version_id": "state_" + "a" * 24}):
            bad_versions = self.client.post("/api/suggest_voices", json={
                "characters": ["Clara"], "state_version": "state_" + "a" * 24, "book_token": token})
        self.assertEqual(400, bad_versions.status_code, bad_versions.text)
        self.assertIn("malformed voice versions", bad_versions.json()["detail"])
        self.assertEqual(before, self.config.read_bytes())

    def check_catalog_refusal(self):
        suggestion = {"adapter_id": "ok", "book_id": "book", "character_style": "Calm"}
        files = self.script, self.config, self.manifest
        before = [file.read_bytes() for file in files]
        for route, body in (("/api/suggest_voices", {}),
                            ("/api/suggest_voices/apply", {"character": "Clara", "suggestion": suggestion}),
                            ("/api/suggest_voices/apply_bulk", {"suggestions": {"Clara": suggestion}})):
            with self.subTest(route=route):
                response = self.client.post(route, json=body)
                self.assertEqual(409, response.status_code, response.text)
                self.assertIn("manifest", response.json()["detail"])
                self.assertNotIn(str(self.manifest), response.json()["detail"])
                self.assertEqual(before, [file.read_bytes() for file in files])
        self.model.assert_not_called()

    def test_suggest_and_apply_refuse_a_damaged_catalog_before_writing(self):
        self.config.write_text("{}")
        for raw in (b"{broken", b"\xff\xfe", b"{}", b'[null, {"id": "ok"}]', b'[{"id": []}]'):
            with self.subTest(raw=raw):
                self.manifest.write_bytes(raw)
                self.check_catalog_refusal()

    def test_suggest_and_apply_refuse_catalog_read_and_identity_errors(self):
        self.config.write_text("{}")
        self.manifest.write_text(json.dumps([self.good]))
        for operation in ("_build_lora_candidates", "get_lora_candidate_id_map"):
            for error in (PermissionError(str(self.manifest)), ValueError(str(self.manifest))):
                with self.subTest(operation=operation, error=error), \
                     patch_family(VOICE_ROUTE_MODULES, operation, side_effect=error):
                    self.check_catalog_refusal()

    def test_apply_keeps_only_text_in_the_persona_audit(self):
        self.manifest.write_text(json.dumps([self.good]))
        suggestion = {"adapter_id": "ok", "book_id": "book", "character_style": "Calm"}
        for route, body in (("apply", {"character": "Clara", "suggestion": suggestion}),
                            ("apply_bulk", {"suggestions": {"Clara": suggestion}})):
            for value in (19, ["loud"], True, {"text": "x"}, "a" * 1000 + "b"):
                with self.subTest(route=route, description=value):
                    self.config.write_text(json.dumps({"Clara": {"type": "lora", "description": value}}))
                    response = self.client.post("/api/suggest_voices/" + route, json=body)
                    self.assertEqual(200, response.status_code, response.text)
                    saved = json.loads(self.config.read_text())["Clara"]
                    self.assertEqual("ok", saved["adapter_id"])
                    self.assertEqual("ok", saved["persona_voice_audit"]["voice_adapter_id"])
                    self.assertEqual(value, saved["description"])
                    self.assertEqual("a" * 1000 if isinstance(value, str) else "",
                                     saved["persona_voice_audit"]["persona_description"])
