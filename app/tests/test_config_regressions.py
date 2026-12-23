import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as app_module
import config_settings
import project as project_module
import review_script
from completed_review_receipt import get_review_entries_fingerprint
from generate_script import LLMGenParams
from routers import system as system_module


class ConfigTests(unittest.TestCase):
    def test_prompt_presets_validate_and_round_trip(self):
        preset = config_settings.PromptPreset(
            name="Local", description="For local books", system_prompt="system", user_prompt="{chunk}"
        )
        self.assertEqual("Local", preset.name)
        with self.assertRaises(ValueError):
            config_settings.PromptPreset(name="", system_prompt="x", user_prompt="y")
        with self.assertRaises(ValueError):
            config_settings.AppConfig.model_validate({
                "llm": {"base_url": "http://localhost:1/v1", "api_key": "local", "model_name": "m"},
                "tts": {}, "prompt_presets": [{"name": "x"}] * 51,
            })

    def test_keep_unsent_prompt_presets_for_legacy_client(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model"
        )
        incoming = system_module.AppConfig(
            llm=profile, llm_local=profile, tts=system_module.TTSConfig()
        )
        saved = {"prompt_presets": [config_settings.PromptPreset(name="Saved", system_prompt="s", user_prompt="u")]}
        merged = system_module.keep_unsent_fields(incoming, saved)
        self.assertEqual("Saved", merged.prompt_presets[0].name)

    def test_llm_failure_logs_retain_distinct_safe_records_within_one_second(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(system_module, "API_LOG_DIR", tmp):
            first = system_module._log_llm_failure("test", RuntimeError("PRIVATE_FIRST_BOOK_TEXT"))
            second = system_module._log_llm_failure("test", ValueError("PRIVATE_SECOND_CREDENTIAL"))
            self.assertEqual(first, second)
            self.assertEqual("llm_test-latest.log", Path(first).name)
            text = Path(first).read_text(encoding="utf-8")
            records = [json.loads(line) for line in text.splitlines()]
            self.assertEqual(["RuntimeError", "ValueError"], [record["error_type"] for record in records])
            self.assertEqual(2, len({record["id"] for record in records}))
            self.assertTrue(all(record["stage"] == "llm_test_failed" and record["task"] == "llm" for record in records))
            self.assertNotIn("PRIVATE_FIRST_BOOK_TEXT", text)
            self.assertNotIn("PRIVATE_SECOND_CREDENTIAL", text)

    def test_app_config_loader_returns_fresh_shape_safe_data(self):
        documents = (
            ("null", {}),
            ("[]", {}),
            ('{"llm": [], "tts": null, "prompts": "bad", '
             '"generation": 3, "llm_local": [], "llm_remote": "bad", '
             '"unknown": {"keep": true}}',
             {"prompts": None, "generation": None, "llm_local": None,
              "llm_remote": None, "unknown": {"keep": True}}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for document, expected in documents:
                with self.subTest(document=document):
                    path.write_text(document, encoding="utf-8")
                    loaded = config_settings.load_app_config(str(path))
                    self.assertEqual(expected, loaded)
                    loaded["changed"] = True
                    self.assertEqual(expected, config_settings.load_app_config(str(path)))

    def test_an_update_never_starts_from_settings_that_could_not_be_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp, 'config.json')); Path(path).write_text('{"tts": {"language": "German"}}')
            with patch.object(config_settings, 'open', side_effect=PermissionError(13, 'Access is denied', path),
                              create=True):
                self.assertEqual({}, config_settings.load_app_config(path))
                with self.assertRaises(ValueError) as refused:
                    config_settings.load_app_config(path, for_update=True)
            self.assertNotIn(tmp, str(refused.exception))

    def test_presegment_quotes_bool_loads_as_the_three_way_mode(self):
        """The pass-1 knob was a bool until 2026-09-18. A saved config keeps
        its meaning (True was the automatic rule, False was always-the-model),
        the old key never reaches the API, and the profile bool maps the same
        way. A saved mode wins over a stale bool."""
        cases = (
            ('{"generation": {"three_pass_presegment_quotes": false}}', "llm", None),
            ('{"generation": {"three_pass_presegment_quotes": true}}', "auto", None),
            ('{"generation": {"three_pass_presegment_quotes": false, '
             '"three_pass_segmentation": "quotes"}}', "quotes", None),
            ('{"generation": {"three_pass_model_profiles": {"m": {"presegment_quotes": false}}}}',
             None, "llm"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for document, mode, profile_mode in cases:
                with self.subTest(document=document):
                    path.write_text(document, encoding="utf-8")
                    gen = config_settings.load_app_config(str(path))["generation"]
                    self.assertNotIn("three_pass_presegment_quotes", gen)
                    self.assertEqual(mode, gen.get("three_pass_segmentation"))
                    if profile_mode:
                        profile = gen["three_pass_model_profiles"]["m"]
                        self.assertNotIn("presegment_quotes", profile)
                        self.assertEqual(profile_mode, profile["segmentation"])

    def test_llm_transport_is_bounded_and_defaults_to_http(self):
        profile = dict(base_url="http://localhost:1234/v1", api_key="k", model_name="m")
        self.assertEqual("http", config_settings.LLMConfig(**profile).transport)
        self.assertEqual("manual", config_settings.LLMConfig(**profile, transport="manual").transport)
        with self.assertRaises(ValueError):
            config_settings.LLMConfig(**profile, transport="carrier-pigeon")

    def test_segmentation_mode_is_bounded(self):
        with self.assertRaises(ValueError):
            config_settings.GenerationConfig(three_pass_segmentation="regex")
        self.assertEqual("quotes", config_settings.GenerationConfig(
            three_pass_segmentation="quotes").three_pass_segmentation)

    def test_fidelity_gate_controls_default_strict_and_round_trip(self):
        defaults = config_settings.GenerationConfig()
        self.assertTrue(defaults.three_pass_quoted_must_be_spoken)
        self.assertTrue(defaults.three_pass_unquoted_must_be_narrator)
        relaxed = config_settings.GenerationConfig(
            three_pass_quoted_must_be_spoken=False,
            three_pass_unquoted_must_be_narrator=False)
        saved = relaxed.model_dump()
        loaded = config_settings.GenerationConfig(**saved)
        self.assertFalse(loaded.three_pass_quoted_must_be_spoken)
        self.assertFalse(loaded.three_pass_unquoted_must_be_narrator)

    def test_keep_whole_batch_defaults_off_and_round_trips(self):
        self.assertFalse(config_settings.GenerationConfig().three_pass_keep_whole_batch)
        saved = config_settings.GenerationConfig(three_pass_keep_whole_batch=True).model_dump()
        self.assertTrue(config_settings.GenerationConfig(**saved).three_pass_keep_whole_batch)

    def test_app_config_loader_ignores_invalid_legacy_values_without_writing(self):
        document = json.dumps({
            "llm_mode": "cloud",
            "llm": {"base_url": 5, "api_key": "key", "unknown": "keep"},
            "tts": {"parallel_workers": 0, "language": "English"},
            "generation": {
                "max_tokens": 12,
                "temperature": "0.7",
                "banned_tokens": "bad",
                "review_batch_size": 31,
            },
            "unknown_top": True,
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(document, encoding="utf-8")

            result = config_settings.load_app_config_result(str(path))

            self.assertEqual("key", result.data["llm"]["api_key"])
            self.assertEqual("keep", result.data["llm"]["unknown"])
            self.assertNotIn("base_url", result.data["llm"])
            self.assertNotIn("parallel_workers", result.data["tts"])
            self.assertNotIn("max_tokens", result.data["generation"])
            self.assertNotIn("banned_tokens", result.data["generation"])
            self.assertEqual(0.7, result.data["generation"]["temperature"])
            self.assertEqual(31, result.data["generation"]["review_batch_size"])
            self.assertTrue(result.data["unknown_top"])
            self.assertNotIn("llm_mode", result.data)
            self.assertEqual(
                {"llm.base_url", "tts.parallel_workers", "generation.max_tokens",
                 "generation.banned_tokens", "llm_mode"},
                {warning.field for warning in result.warnings},
            )
            self.assertEqual(document, path.read_text(encoding="utf-8"))

            generation = result.data["generation"]
            self.assertEqual(4096, generation.get("max_tokens", 4096))
            self.assertEqual(8000, generation.get("max_tokens", 8000))

    def test_config_models_accept_documented_boundaries(self):
        tts = system_module.TTSConfig(
            mode="external",
            parallel_workers=1,
            sub_batch_min_size=1,
            sub_batch_ratio=1,
            sub_batch_max_items=0,
            pause_between_speakers_ms=0,
            pause_same_speaker_ms=0,
        )
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model"
        )
        generation_boundaries = (
            system_module.GenerationConfig(
                chunk_size=500,
                max_tokens=256,
                temperature=2,
                top_p=1,
                top_k=200,
                min_p=0,
                presence_penalty=-2,
            ),
            system_module.GenerationConfig(
                chunk_size=500,
                max_tokens=256,
                temperature=0,
                top_p=0,
                top_k=0,
                min_p=1,
                presence_penalty=2,
            ),
        )

        with patch.object(system_module, "atomic_json_write") as write_config, \
             patch.object(system_module.project_manager, "engine", object()):
            client = TestClient(app_module.app)
            for generation in generation_boundaries:
                payload = system_module.AppConfig(
                    llm=profile,
                    llm_mode="local",
                    llm_local=profile,
                    tts=tts,
                    generation=generation,
                ).model_dump(mode="json")
                response = client.post("/api/config", json=payload)
                self.assertEqual(200, response.status_code, response.text)

        self.assertEqual(2, write_config.call_count)

    def test_config_api_rejects_out_of_range_values_without_writing(self):
        invalid_values = (
            ("tts", "mode", "invalid"),
            ("tts", "parallel_workers", 0),
            ("tts", "sub_batch_min_size", 0),
            ("tts", "sub_batch_ratio", 0.5),
            ("tts", "sub_batch_max_items", -1),
            ("tts", "pause_between_speakers_ms", -1),
            ("tts", "pause_same_speaker_ms", -1),
            ("generation", "chunk_size", 499),
            ("generation", "max_tokens", 255),
            ("generation", "temperature", -0.1),
            ("generation", "temperature", 2.1),
            ("generation", "top_p", -0.1),
            ("generation", "top_p", 1.1),
            ("generation", "top_k", -1),
            ("generation", "top_k", 201),
            ("generation", "min_p", -0.1),
            ("generation", "min_p", 1.1),
            ("generation", "presence_penalty", -2.1),
            ("generation", "presence_penalty", 2.1),
        )
        profile = {
            "base_url": "http://localhost:1234/v1",
            "api_key": "key",
            "model_name": "model",
        }
        base_payload = {
            "llm": profile,
            "llm_mode": "local",
            "llm_local": profile,
            "llm_remote": None,
            "tts": system_module.TTSConfig().model_dump(mode="json"),
            "generation": system_module.GenerationConfig().model_dump(mode="json"),
        }

        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            original = b'{"preserve": true}'
            client = TestClient(app_module.app)
            with patch.object(system_module, "CONFIG_PATH", str(config_path)):
                for section, field, value in invalid_values:
                    with self.subTest(section=section, field=field, value=value):
                        config_path.write_bytes(original)
                        payload = json.loads(json.dumps(base_payload))
                        payload[section][field] = value
                        response = client.post("/api/config", json=payload)
                        self.assertEqual(422, response.status_code, response.text)
                        self.assertEqual(original, config_path.read_bytes())

    def test_generation_config_banned_tokens_default_is_not_shared(self):
        first = system_module.GenerationConfig()
        second = system_module.GenerationConfig()
        first.banned_tokens.append("token")
        self.assertEqual([], second.banned_tokens)

    def test_llm_normalization_returns_copy_without_mutating_profile(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/", api_key="key", model_name="model"
        )

        normalized = system_module._normalize_and_validate_llm(profile)

        self.assertIsNot(profile, normalized)
        self.assertEqual("http://localhost:1234/", profile.base_url)
        self.assertEqual("http://localhost:1234/v1", normalized.base_url)
        self.assertEqual(profile.api_key, normalized.api_key)
        self.assertEqual(profile.model_name, normalized.model_name)

    def test_llm_normalization_preserves_validation_behavior(self):
        normalized = system_module._normalize_and_validate_llm(
            system_module.LLMConfig(
                base_url="http://localhost:1234/v1/", api_key="key", model_name="model"
            )
        )
        self.assertEqual("http://localhost:1234/v1", normalized.base_url)

        for base_url in (" ", "https://example.com/v1"):
            with self.subTest(base_url=base_url):
                profile = system_module.LLMConfig(
                    base_url=base_url, api_key="key", model_name="model"
                )
                with self.assertRaises(system_module.HTTPException) as raised:
                    system_module._normalize_and_validate_llm(profile)
                self.assertEqual(400, raised.exception.status_code)
                self.assertEqual(base_url, profile.base_url)

    def test_save_config_persists_normalized_copy_without_mutating_request(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/", api_key="key", model_name="model"
        )
        config = system_module.AppConfig(
            llm=profile,
            llm_mode="local",
            llm_local=profile,
            llm_remote=None,
            tts=system_module.TTSConfig(),
        )
        original = config.model_dump()

        with patch.object(system_module, "atomic_json_write") as write_config, \
             patch.object(system_module.project_manager, "invalidate_config_cache") as invalidate, \
             patch.object(system_module.project_manager, "engine", object()):
            asyncio.run(system_module.save_config(config))
            self.assertIsNone(system_module.project_manager.engine)

        self.assertEqual(original, config.model_dump())
        invalidate.assert_called_once_with()
        saved = write_config.call_args.args[0]
        self.assertEqual("http://localhost:1234/v1", saved["llm"]["base_url"])
        self.assertEqual("http://localhost:1234/v1", saved["llm_local"]["base_url"])

    def test_project_config_cache_can_be_invalidated_when_mtime_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = project_module.ProjectManager(tmp)
            manager.config_path = str(Path(tmp) / "config.json")
            Path(manager.config_path).write_text('{"value": "aa"}', encoding="utf-8")

            with patch.object(project_module.os.path, "getmtime", return_value=123):
                self.assertEqual("aa", manager._read_config()["value"])
                Path(manager.config_path).write_text('{"value": "bb"}', encoding="utf-8")
                self.assertEqual("aa", manager._read_config()["value"])

                manager.invalidate_config_cache()

                self.assertEqual("bb", manager._read_config()["value"])

    def test_failed_config_save_preserves_cache_and_engine(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model"
        )
        config = system_module.AppConfig(
            llm=profile,
            llm_mode="local",
            llm_local=profile,
            tts=system_module.TTSConfig(),
        )
        engine = object()

        with patch.object(system_module, "atomic_json_write", side_effect=OSError("write failed")), \
             patch.object(system_module.project_manager, "invalidate_config_cache") as invalidate, \
             patch.object(system_module.project_manager, "engine", engine):
            with self.assertRaisesRegex(OSError, "write failed"):
                asyncio.run(system_module.save_config(config))

            invalidate.assert_not_called()
            self.assertIs(engine, system_module.project_manager.engine)

    def test_config_save_backs_up_damaged_source_before_replacing_it(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model"
        )
        config = system_module.AppConfig(
            llm=profile, llm_mode="local", llm_local=profile,
            tts=system_module.TTSConfig(),
        )
        damaged_documents = (b"{bad", b"[]", b'{"tts": []}')

        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            for damaged in damaged_documents:
                with self.subTest(damaged=damaged):
                    for old_backup in config_path.parent.glob("config.json.damaged-*.bak"):
                        old_backup.unlink()
                    config_path.write_bytes(damaged)
                    config_path.chmod(0o640)
                    source_mode = config_path.stat().st_mode & 0o777
                    with patch.object(system_module, "CONFIG_PATH", str(config_path)):
                        asyncio.run(system_module.save_config(config))

                    backups = list(config_path.parent.glob("config.json.damaged-*.bak"))
                    self.assertEqual(1, len(backups))
                    self.assertEqual(damaged, backups[0].read_bytes())
                    self.assertEqual(source_mode, backups[0].stat().st_mode & 0o777)
                    self.assertIsInstance(json.loads(config_path.read_text()), dict)

    def test_config_save_does_not_back_up_valid_partial_source(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model"
        )
        config = system_module.AppConfig(
            llm=profile, llm_mode="local", llm_local=profile,
            tts=system_module.TTSConfig(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text('{"unknown": true}', encoding="utf-8")
            with patch.object(system_module, "CONFIG_PATH", str(config_path)):
                asyncio.run(system_module.save_config(config))

            self.assertEqual([], list(config_path.parent.glob("config.json.damaged-*.bak")))

    def test_damaged_config_backup_names_are_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_bytes(b"{bad")

            first = config_settings.backup_damaged_app_config(str(config_path))
            second = config_settings.backup_damaged_app_config(str(config_path))

            self.assertNotEqual(first, second)
            self.assertEqual(b"{bad", Path(first).read_bytes())
            self.assertEqual(b"{bad", Path(second).read_bytes())

    def test_config_save_stops_when_damaged_backup_fails(self):
        profile = system_module.LLMConfig(
            base_url="http://localhost:1234/v1", api_key="key", model_name="model"
        )
        config = system_module.AppConfig(
            llm=profile, llm_mode="local", llm_local=profile,
            tts=system_module.TTSConfig(),
        )
        result = config_settings.AppConfigLoadResult({}, (), True)
        with patch.object(system_module, "load_app_config_result", return_value=result), \
             patch.object(system_module, "backup_damaged_app_config",
                          side_effect=OSError("backup failed")), \
             patch.object(system_module, "atomic_json_write") as write_config, \
             patch.object(system_module.project_manager, "invalidate_config_cache") as invalidate:
            with self.assertRaises(system_module.HTTPException) as raised:
                asyncio.run(system_module.save_config(config))

        self.assertEqual(500, raised.exception.status_code)
        write_config.assert_not_called()
        invalidate.assert_not_called()

    def test_get_config_reports_pause_capability_and_a_save_does_not_keep_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            with patch.object(system_module, "CONFIG_PATH", str(config_path)):
                with patch.object(system_module, "pause_resume_supported", return_value=False):
                    config = asyncio.run(system_module.get_config())
                from tts_capabilities import get_tts_capability_modes
                self.assertEqual({"pause_resume": False, "tts_modes": get_tts_capability_modes()}, config["capabilities"])
                config = asyncio.run(system_module.get_config())
                self.assertIs(sys.platform != "win32", config["capabilities"]["pause_resume"])
                profile = system_module.LLMConfig(
                    base_url="http://localhost:1234/v1", api_key="x", model_name="m")
                payload = system_module.AppConfig(
                    llm=profile, llm_mode="local", llm_local=profile,
                    tts=system_module.TTSConfig(), generation=system_module.GenerationConfig(),
                ).model_dump(mode="json")
                payload["capabilities"] = {"pause_resume": False, "tts_modes": get_tts_capability_modes()}
                with TestClient(app_module.app) as client:
                    response = client.post("/api/config", json=payload)
                self.assertEqual(200, response.status_code, response.text)
                saved = json.loads(config_path.read_text(encoding="utf-8"))
                self.assertEqual("m", saved["llm"]["model_name"])   # the save happened
                self.assertNotIn("capabilities", saved)

    def test_get_config_recovers_without_rewriting_invalid_json(self):
        invalid_documents = (
            "", "{bad", "null", "[]",
            '{"llm": [], "tts": "bad", "prompts": [], '
            '"llm_local": "bad", "llm_remote": []}',
        )
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            for document in invalid_documents:
                with self.subTest(document=document):
                    config_path.write_text(document, encoding="utf-8")
                    with patch.object(system_module, "CONFIG_PATH", str(config_path)):
                        config = asyncio.run(system_module.get_config())

                    self.assertIn("llm", config)
                    self.assertIn("tts", config)
                    self.assertTrue(config["prompts"]["system_prompt"])
                    self.assertTrue(config["config_warnings"])
                    self.assertTrue(config["config_needs_backup"])
                    self.assertEqual(document, config_path.read_text(encoding="utf-8"))

    def test_get_config_backfills_partial_top_level_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(
                json.dumps({"tts": {"language": "French"}, "custom": "preserved"}),
                encoding="utf-8",
            )
            with patch.object(system_module, "CONFIG_PATH", str(config_path)):
                config = asyncio.run(system_module.get_config())

            self.assertIn("llm", config)
            self.assertEqual("French", config["tts"]["language"])
            self.assertIn("parallel_workers", config["tts"])
            self.assertEqual("preserved", config["custom"])
            self.assertEqual([], config["config_warnings"])
            self.assertFalse(config["config_needs_backup"])


class ThreePassKnobBoundsTests(unittest.TestCase):
    def test_chunk_size_cap_and_the_pass2_knobs(self):
        import config_settings as cs
        self.assertEqual(30000, cs.GenerationConfig(three_pass_chunk_size=30000).three_pass_chunk_size)
        with self.assertRaises(Exception):
            cs.GenerationConfig(three_pass_chunk_size=1000001)
        g = cs.GenerationConfig()
        self.assertEqual((25, 2000), (g.three_pass_attribute_batch_size, g.three_pass_attribute_context_chars))
        self.assertEqual(100, cs.GenerationConfig(three_pass_attribute_batch_size=100).three_pass_attribute_batch_size)
        for bad in ({"three_pass_attribute_batch_size": 4}, {"three_pass_attribute_batch_size": 101},
                    {"three_pass_attribute_context_chars": -1}, {"three_pass_attribute_context_chars": 1000001}):
            with self.assertRaises(Exception):
                cs.GenerationConfig(**bad)
        self.assertEqual(30000, cs.ThreePassModelProfile(chunk_size=30000).chunk_size)
        self.assertEqual("michel2_full", g.three_pass_attribute_prompt_variant)   # the winner on every base, 2026-09-19
        self.assertEqual("michel2", cs.GenerationConfig(three_pass_attribute_prompt_variant="michel2").three_pass_attribute_prompt_variant)
        with self.assertRaises(Exception):
            cs.GenerationConfig(three_pass_attribute_prompt_variant="judge")   # gold-labelling only

    def test_prompt_presets_carry_a_variant_and_legacy_ones_load_as_default(self):
        import config_settings as cs
        self.assertEqual("default", cs.PromptPreset(name="old", system_prompt="s", user_prompt="u").variant)
        self.assertEqual("michel2_shot", cs.PromptPreset(name="n", variant="michel2_shot", example="E").variant)
        with self.assertRaises(Exception):
            cs.PromptPreset(name="n", variant="judge")
        self.assertEqual("michel2_full", cs.PromptConfig().attribution_preset)

    def test_numbered_pass_prompt_presets_are_named_and_bounded(self):
        import config_settings as cs
        prompt = cs.PromptConfig(
            pass1_preset="clean",
            pass1_prompt_presets=[cs.TextPromptPreset(
                name="clean", system_prompt="S", user_prompt="U")],
            pass3_preset="review",
            pass3_prompt_presets=[cs.TextPromptPreset(
                name="review", system_prompt="RS", user_prompt="RU")])
        self.assertEqual("U", prompt.pass1_prompt_presets[0].user_prompt)
        self.assertEqual("review", prompt.pass3_preset)
        with self.assertRaises(Exception):
            cs.TextPromptPreset(name="x", system_prompt="x" * 100001)


    def test_stored_prompt_presets_load_as_dicts(self):
        import json, os, tempfile
        import config_settings as cs
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"prompt_presets": [{"name": "mine", "variant": "michel2",
                                               "system_prompt": "S", "user_prompt": "U"}]}, fh)
            loaded = cs.load_app_config_result(path).data
        self.assertEqual([{"name": "mine", "variant": "michel2"}],
                         [{"name": p["name"], "variant": p["variant"]} for p in loaded["prompt_presets"]])


class StoredFailoverValidationTests(unittest.TestCase):
    def test_stored_failover_bool_is_validated_before_profile_dispatch(self):
        from lmstudio_settings import get_failover_llm_config
        cases = ((False, False), (True, True), ('false', False), ('true', True),
                 (0, False), (1, True), ('broken', None), ([], None), ({}, None))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            for stored, expected in cases:
                with self.subTest(stored=stored):
                    document = json.dumps({'llm_mode': 'local', 'llm_failover': stored,
                        'llm_remote': {'base_url': 'http://remote:1/v1', 'model_name': 'm', 'api_key': 'k'},
                        'custom': {'keep': 9}})
                    path.write_text(document, encoding='utf-8')
                    result = config_settings.load_app_config_result(str(path))
                    if expected is None:
                        self.assertNotIn('llm_failover', result.data)
                        self.assertIn('llm_failover', {w.field for w in result.warnings})
                    else:
                        self.assertIs(expected, result.data['llm_failover'])
                        self.assertNotIn('llm_failover', {w.field for w in result.warnings})
                    self.assertEqual(bool(expected), bool(get_failover_llm_config(result.data)))
                    self.assertEqual({'keep': 9}, result.data['custom'])
                    self.assertEqual(document, path.read_text(encoding='utf-8'))


class ReviewBatchSizeSaveTests(unittest.TestCase):
    """#2335: a Settings save must keep the review batching it did not edit."""

    PROFILE = {"base_url": "http://127.0.0.1:1234/v1", "api_key": "local",
               "model_name": "fixture"}

    def _save(self, path):
        existing = config_settings.load_app_config_result(str(path))
        loaded = config_settings.load_app_config(str(path))
        proposal = system_module.get_config_to_save(
            config_settings.AppConfig.model_validate(loaded), loaded)
        with patch.object(system_module, "CONFIG_PATH", str(path)):
            system_module.apply_config_save(existing, proposal)

    def _document(self, generation):
        return {"llm": dict(self.PROFILE), "llm_local": dict(self.PROFILE),
                "llm_mode": "local", "tts": {}, "generation": generation}

    def test_settings_save_keeps_review_batch_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(self._document(
                {"chunk_size": 2500, "review_batch_size": 10})), encoding="utf-8")
            self.assertEqual(10, config_settings.load_app_config(
                str(path))["generation"]["review_batch_size"])

            self._save(path)

            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(10, saved["generation"]["review_batch_size"])
            self.assertEqual(2500, saved["generation"]["chunk_size"])
            self.assertEqual((10, 0), review_script.get_review_batching(
                saved["generation"]))

    def test_invalid_stored_review_batch_size_is_ignored_with_a_warning(self):
        # Before the fix an undeclared invalid value survived loading and made
        # every review run raise; a declared field is sanitized like its peers.
        for bad in (0, -3, True, False, None, "10", 10.0, 10.5):
            with self.subTest(value=bad), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.json"
                path.write_text(json.dumps(self._document(
                    {"review_batch_size": bad})), encoding="utf-8")
                result = config_settings.load_app_config_result(str(path))
                self.assertNotIn("review_batch_size", result.data["generation"])
                self.assertIn("generation.review_batch_size",
                              {warning.field for warning in result.warnings})
                self.assertEqual((25, 0), review_script.get_review_batching(
                    result.data["generation"]))

    def test_interrupted_checkpoint_survives_a_save_that_does_not_touch_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(self._document({"chunk_size": 2500})),
                            encoding="utf-8")
            # A save normalizes the profile so the later save changes only the
            # batching key under test (as a config the app itself wrote).
            self._save(path)
            document = json.loads(path.read_text(encoding="utf-8"))
            document["generation"]["review_batch_size"] = 10
            path.write_text(json.dumps(document), encoding="utf-8")

            entries = [{"speaker": "ANN", "text": f"Synthetic line {index}.",
                        "instruct": ""} for index in range(25)]
            output = Path(tmp) / "book.json"
            output.write_text(json.dumps(entries), encoding="utf-8")
            args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                                   alias_registry=None, remap_voice_config=None)
            params = LLMGenParams(system_prompt="system",
                                  user_prompt_template="{batch}")

            def fingerprint(config):
                return review_script.get_completed_review_fingerprint(
                    config, config["llm"], params, args, object(), "fixture")

            config = config_settings.load_app_config(str(path))
            batch_size, _ = review_script.get_review_batching(config["generation"])
            self.assertEqual(10, batch_size)
            review_script.save_checkpoint(
                str(output), 1, 3, batch_size, 0, entries[:10],
                {"batches_skipped_vram": 0, "entries_changed": 0,
                 "annotations_changed": 0, "batches_failed": 0},
                None, [10], [], get_review_entries_fingerprint(entries),
                execution_sha256=fingerprint(config))

            self._save(path)

            resumed = config_settings.load_app_config(str(path))
            self.assertEqual(10, resumed["generation"]["review_batch_size"])
            resumed_size, _ = review_script.get_review_batching(
                resumed["generation"])
            checkpoint = review_script.load_checkpoint(
                str(output), 3, resumed_size, 0, entries,
                execution_sha256=fingerprint(resumed))
            self.assertIsNotNone(
                checkpoint, "a save that did not touch batching discarded the checkpoint")
            self.assertEqual(1, checkpoint["completed_batches"])
