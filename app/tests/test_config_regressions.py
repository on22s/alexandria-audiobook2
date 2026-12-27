import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from tests import hypothesis_profile  # noqa: F401

import app as app_module
import config_settings
import project as project_module
import review_script
from completed_review_receipt import get_review_entries_fingerprint
from generate_script import LLMGenParams
from routers import system as system_module
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
import julie_llm_diagnostics
from tests.refactor_patch_helpers import patch_family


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
             patch.object(julie_llm_diagnostics, "API_LOG_DIR", tmp):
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

        with patch.object(julie_config_validation, "atomic_json_write") as write_config, \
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
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(config_path)):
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

        with patch.object(julie_config_validation, "atomic_json_write") as write_config, \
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

        with patch.object(julie_config_validation, "atomic_json_write", side_effect=OSError("write failed")), \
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
                    with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(config_path)):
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
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(config_path)):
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
        with patch_family((system_module, julie_config_validation), "load_app_config_result", return_value=result), \
             patch.object(julie_config_validation, "backup_damaged_app_config",
                          side_effect=OSError("backup failed")), \
             patch.object(julie_config_validation, "atomic_json_write") as write_config, \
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
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(config_path)):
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
                    with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(config_path)):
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
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(config_path)):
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
        with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(path)):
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


class ConfigEncodingDepthAndFiniteJsonTests(unittest.TestCase):
    """#4098: BOM configs load cleanly; deep or non-finite JSON never crashes."""

    VALID_DOC = {
        "llm": {
            "base_url": "http://127.0.0.1:1234/v1",
            "api_key": "local",
            "model_name": "fixture-model",
            "provider_extra_body": {"seed": 9007199254740993, "temp": 0.6},
        },
        "llm_mode": "local",
        "llm_local": {
            "base_url": "http://127.0.0.1:1234/v1",
            "api_key": "local",
            "model_name": "fixture-model",
            "provider_extra_body": {"seed": 9007199254740993, "temp": 0.6},
        },
        "tts": {"language": "French"},
        "generation": {"temperature": 0.6, "presence_penalty": -2.0},
    }

    def test_utf8_bom_config_loads_normally_without_backup_flag(self):
        raw = b"\xef\xbb\xbf" + json.dumps(self.VALID_DOC).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(raw)

            result = config_settings.load_app_config_result(str(path))
            self.assertFalse(result.needs_backup)
            self.assertIsNone(result.read_error)
            self.assertEqual((), result.warnings)
            self.assertEqual("fixture-model", result.data["llm"]["model_name"])
            self.assertEqual(9007199254740993, result.data["llm"]["provider_extra_body"]["seed"])
            self.assertEqual("French", result.data["tts"]["language"])
            self.assertEqual(raw, path.read_bytes())

            for_update = config_settings.load_app_config(str(path), for_update=True)
            self.assertEqual("French", for_update["tts"]["language"])

            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(path)):
                shown = asyncio.run(system_module.get_config())
                self.assertFalse(shown["config_needs_backup"])
                self.assertEqual([], shown["config_warnings"])
                self.assertEqual("French", shown["tts"]["language"])

                model = config_settings.AppConfig.model_validate(for_update)
                asyncio.run(system_module.save_config(model))

            self.assertEqual([], list(path.parent.glob("config.json.damaged-*.bak")))

    def test_utf8_bom_with_damaged_json_or_double_bom_still_flags_backup(self):
        cases = (b"\xef\xbb\xbf", b"\xef\xbb\xbf{bad", b"\xef\xbb\xbf\xef\xbb\xbf{}")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for raw in cases:
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    result = config_settings.load_app_config_result(str(path))
                    self.assertEqual({}, result.data)
                    self.assertTrue(result.needs_backup)
                    self.assertIsNone(result.read_error)
                    self.assertEqual(("$",), tuple(w.field for w in result.warnings))
                    self.assertEqual(raw, path.read_bytes())

    def test_invalid_utf8_bytes_return_damaged_result_without_crashing(self):
        cases = (b'\xff\xfe{"llm":{}}', b'\xef\xbb\xbf\x80', b'\xef\xbb')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for raw in cases:
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    result = config_settings.load_app_config_result(str(path))
                    self.assertEqual({}, result.data)
                    self.assertTrue(result.needs_backup)
                    self.assertIsNone(result.read_error)
                    self.assertEqual(("$",), tuple(w.field for w in result.warnings))
                    self.assertEqual(raw, path.read_bytes())

    def test_depth_1500_json_in_config_file_is_marked_damaged_without_recursion_error(self):
        nested_obj = '{"a":' * 1500 + "0" + "}" * 1500
        nested_arr = "[" * 1500 + "0" + "]" * 1500
        nested_peb = '{"llm":{"provider_extra_body":' + '{"a":' * 1500 + "0" + "}" * 1500 + "}}"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for label, payload in (("obj1500", nested_obj), ("arr1500", nested_arr), ("peb1500", nested_peb)):
                with self.subTest(label=label):
                    path.write_text(payload, encoding="utf-8")
                    result = config_settings.load_app_config_result(str(path))
                    self.assertEqual({}, result.data)
                    self.assertTrue(result.needs_backup)
                    self.assertIsNone(result.read_error)
                    self.assertEqual(("$",), tuple(w.field for w in result.warnings))
                    self.assertEqual({}, config_settings.load_app_config(str(path)))
                    with self.assertRaises(ValueError):
                        config_settings.load_app_config(str(path), for_update=True)
                    with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(path)):
                        shown = asyncio.run(system_module.get_config())
                    self.assertTrue(shown["config_needs_backup"])
                    self.assertTrue(shown["config_warnings"])

    def test_depth_1500_json_in_restore_exact_provider_body_raises_value_error(self):
        nested_arr = "[" * 1500 + "0" + "]" * 1500
        nested_obj = '{"a":' * 1500 + "0" + "}" * 1500
        for label, raw in (("arr1500", nested_arr), ("obj1500", nested_obj)):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    config_settings.AppConfig.restore_exact_provider_body({
                        "llm": {
                            "provider_extra_body_raw": True,
                            "provider_extra_body_json": raw,
                        }
                    })
                with self.assertRaises(ValueError):
                    config_settings.AppConfig.model_validate({
                        "llm": {
                            "base_url": "http://127.0.0.1:1234/v1",
                            "api_key": "local",
                            "model_name": "m",
                            "provider_extra_body_raw": True,
                            "provider_extra_body_json": raw,
                        },
                        "tts": {},
                    })

        deep_structured = 0
        for _ in range(1500):
            deep_structured = {"a": deep_structured}
        with self.assertRaises(ValueError):
            config_settings.AppConfig.restore_exact_provider_body({
                "llm": {"provider_extra_body": deep_structured}
            })

    def test_restore_exact_provider_body_rejects_nonfinite_structured_and_raw_values(self):
        structured_cases = (
            ("dict_nan", {"x": float("nan")}),
            ("list_inf", {"nested": [1, float("inf")]}),
            ("tuple_ninf", {"nested": (float("-inf"),)}),
        )
        for label, body in structured_cases:
            with self.subTest(label=label), self.assertRaises(ValueError):
                config_settings.AppConfig.restore_exact_provider_body({
                    "llm": {"provider_extra_body": body}
                })
        for label, raw in (("raw_nan", '{"x":NaN}'), ("raw_inf", '{"x":Infinity}'), ("raw_overflow", '{"x":1e310}')):
            with self.subTest(label=label), self.assertRaises(ValueError):
                config_settings.AppConfig.restore_exact_provider_body({
                    "llm": {"provider_extra_body_raw": True, "provider_extra_body_json": raw}
                })

    def test_nonfinite_json_constants_and_overflow_floats_are_marked_damaged(self):
        cases = (
            ("peb_nan", '{"llm":{"base_url":"http://127.0.0.1:1234/v1","api_key":"k","model_name":"m","provider_extra_body":{"x":NaN}},"tts":{}}'),
            ("peb_inf", '{"llm":{"base_url":"http://127.0.0.1:1234/v1","api_key":"k","model_name":"m","provider_extra_body":{"x":Infinity}},"tts":{}}'),
            ("peb_ninf", '{"llm":{"base_url":"http://127.0.0.1:1234/v1","api_key":"k","model_name":"m","provider_extra_body":{"x":-Infinity}},"tts":{}}'),
            ("peb_overflow", '{"llm":{"base_url":"http://127.0.0.1:1234/v1","api_key":"k","model_name":"m","provider_extra_body":{"x":1e310}},"tts":{}}'),
            ("peb_neg_overflow", '{"llm":{"base_url":"http://127.0.0.1:1234/v1","api_key":"k","model_name":"m","provider_extra_body":{"x":-1e310}},"tts":{}}'),
            ("unknown_nan", '{"unknown":{"x":NaN},"tts":{}}'),
        )
        client = TestClient(app_module.app, raise_server_exceptions=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for label, payload in cases:
                with self.subTest(label=label):
                    for old_backup in path.parent.glob("config.json.damaged-*.bak"):
                        old_backup.unlink()
                    path.write_text(payload, encoding="utf-8")
                    result = config_settings.load_app_config_result(str(path))
                    self.assertEqual({}, result.data)
                    self.assertTrue(result.needs_backup)
                    self.assertIsNone(result.read_error)
                    self.assertEqual(("$",), tuple(w.field for w in result.warnings))
                    with self.assertRaises(ValueError):
                        config_settings.load_app_config(str(path), for_update=True)
                    with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(path)):
                        response = client.get("/api/config")
                        self.assertEqual(200, response.status_code, response.text)
                        body = response.json()
                        self.assertTrue(body["config_needs_backup"])
                        self.assertTrue(body["config_warnings"])

                        model = config_settings.AppConfig.model_validate(self.VALID_DOC)
                        asyncio.run(system_module.save_config(model))
                    backups = list(path.parent.glob("config.json.damaged-*.bak"))
                    self.assertEqual(1, len(backups))
                    self.assertEqual(payload, backups[0].read_text(encoding="utf-8"))

    def test_valid_config_without_bom_and_moderate_nesting_preserve_exact_parity(self):
        nested_body = {"leaf": 1e-5}
        for _ in range(40):
            nested_body = {"nested": [nested_body]}
        doc = json.loads(json.dumps(self.VALID_DOC))
        doc["llm"]["provider_extra_body"] = nested_body
        doc["llm_local"]["provider_extra_body"] = nested_body
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            result = config_settings.load_app_config_result(str(path))
            self.assertFalse(result.needs_backup)
            self.assertIsNone(result.read_error)
            self.assertEqual((), result.warnings)
            self.assertEqual(doc, result.data)
            validated = config_settings.AppConfig.model_validate(result.data)
            self.assertEqual(nested_body, validated.llm.provider_extra_body)
            self.assertEqual(-2.0, validated.generation.presence_penalty)

    @staticmethod
    def _nested_value(depth: int, container: str = "dict", *, empty: bool = False, leaf=0):
        """Build a value nesting exactly ``depth`` containers deep."""
        if empty:
            node = {} if container == "dict" else []
            start = 1
        else:
            node = leaf
            start = 0
        for _ in range(start, depth):
            node = {"a": node} if container == "dict" else [node]
        return node

    def test_depth_250_vs_251_boundary_matches_across_load_restore_and_routes(self):
        client = TestClient(app_module.app, raise_server_exceptions=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for container in ("dict", "list"):
                for empty in (False, True):
                    with self.subTest(side="file", container=container, empty=empty):
                        ok_doc = {"unknown": self._nested_value(249, container, empty=empty)}
                        bad_doc = {"unknown": self._nested_value(250, container, empty=empty)}
                        path.write_text(json.dumps(ok_doc), encoding="utf-8")
                        ok_res = config_settings.load_app_config_result(str(path))
                        self.assertFalse(ok_res.needs_backup)
                        self.assertEqual((), ok_res.warnings)

                        path.write_text(json.dumps(bad_doc), encoding="utf-8")
                        bad_res = config_settings.load_app_config_result(str(path))
                        self.assertEqual({}, bad_res.data)
                        self.assertTrue(bad_res.needs_backup)
                        self.assertEqual(("$",), tuple(w.field for w in bad_res.warnings))

            for section in ("llm", "llm_local", "llm_remote"):
                with self.subTest(side="restore", section=section):
                    ok_inner = self._nested_value(248, "dict", empty=True)
                    bad_inner = self._nested_value(249, "dict", empty=True)
                    config_settings.AppConfig.restore_exact_provider_body({
                        section: {"provider_extra_body": ok_inner}
                    })
                    config_settings.AppConfig.restore_exact_provider_body({
                        section: {
                            "provider_extra_body_raw": True,
                            "provider_extra_body_json": json.dumps(ok_inner),
                        }
                    })
                    with self.assertRaises(ValueError):
                        config_settings.AppConfig.restore_exact_provider_body({
                            section: {"provider_extra_body": bad_inner}
                        })
                    with self.assertRaises(ValueError):
                        config_settings.AppConfig.restore_exact_provider_body({
                            section: {
                                "provider_extra_body_raw": True,
                                "provider_extra_body_json": json.dumps(bad_inner),
                            }
                        })

            for mode in ("struct", "raw"):
                for empty in (False, True):
                    for inner_kind in ("dict", "list"):
                        with self.subTest(side="routes", mode=mode, empty=empty, inner_kind=inner_kind):
                            if path.exists():
                                path.unlink()
                            ok_payload = json.loads(json.dumps(self.VALID_DOC))
                            bad_payload = json.loads(json.dumps(self.VALID_DOC))
                            if inner_kind == "dict":
                                ok_inner = self._nested_value(248, "dict", empty=empty)
                                bad_inner = self._nested_value(249, "dict", empty=empty)
                            else:
                                ok_inner = {"a": self._nested_value(247, "list", empty=empty)}
                                bad_inner = {"a": self._nested_value(248, "list", empty=empty)}
                            if mode == "struct":
                                ok_payload["llm_local"]["provider_extra_body"] = ok_inner
                                bad_payload["llm_local"]["provider_extra_body"] = bad_inner
                            else:
                                ok_payload["llm_local"]["provider_extra_body_raw"] = True
                                ok_payload["llm_local"]["provider_extra_body_json"] = json.dumps(ok_inner)
                                bad_payload["llm_local"]["provider_extra_body_raw"] = True
                                bad_payload["llm_local"]["provider_extra_body_json"] = json.dumps(bad_inner)
                            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", str(path)):
                                preview_bad = client.post("/api/config/preview", json=bad_payload)
                                save_bad = client.post("/api/config", json=bad_payload)
                                self.assertEqual(400, preview_bad.status_code)
                                self.assertEqual(400, save_bad.status_code)
                                self.assertFalse(path.exists())

                                save_ok = client.post("/api/config", json=ok_payload)
                                self.assertEqual(200, save_ok.status_code, save_ok.text)
                                reloaded = config_settings.load_app_config_result(str(path))
                                self.assertFalse(reloaded.needs_backup)
                                self.assertEqual((), reloaded.warnings)
                                get_ok = client.get("/api/config")
                                self.assertEqual(200, get_ok.status_code)
                                self.assertFalse(get_ok.json()["config_needs_backup"])

    def test_utf8_bom_non_dict_roots_and_extreme_finite_floats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for raw in (b"\xef\xbb\xbf[]", b'\xef\xbb\xbf"x"', b"\xef\xbb\xbf123", b"\xef\xbb\xbfnull"):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    res = config_settings.load_app_config_result(str(path))
                    self.assertEqual({}, res.data)
                    self.assertTrue(res.needs_backup)
                    self.assertEqual(
                        ("Configuration must be a JSON object",),
                        tuple(w.message for w in res.warnings),
                    )

            payload = (
                '{"unknown":{"max":1.7976931348623157e+308,"neg_max":-1.7976931348623157e+308,'
                '"big":1e308,"neg_big":-1e308,"zero":0.0,"neg_zero":-0.0,"tiny":1e-308,"under":1e-400}}'
            )
            path.write_text(payload, encoding="utf-8")
            res = config_settings.load_app_config_result(str(path))
            self.assertFalse(res.needs_backup)
            self.assertEqual((), res.warnings)
            self.assertEqual(1e308, res.data["unknown"]["big"])
            self.assertEqual(-1e308, res.data["unknown"]["neg_big"])
            self.assertEqual(0.0, res.data["unknown"]["under"])

    @given(
        depth=st.integers(min_value=1, max_value=260),
        container=st.sampled_from(["dict", "list"]),
        empty=st.booleans(),
        with_bom=st.booleans(),
        finite_val=st.floats(allow_nan=False, allow_infinity=False),
    )
    @example(depth=250, container="dict", empty=True, with_bom=True, finite_val=1e308)
    @example(depth=251, container="dict", empty=True, with_bom=False, finite_val=0.0)
    @example(depth=251, container="list", empty=True, with_bom=False, finite_val=-0.0)
    def test_property_bom_roundtrip_and_depth_limit(self, depth, container, empty, with_bom, finite_val):
        doc = (
            {"unknown": self._nested_value(depth - 1, container, empty=empty, leaf=finite_val)}
            if depth > 1
            else {"unknown": finite_val}
        )
        raw = json.dumps(doc).encode("utf-8")
        if with_bom:
            raw = b"\xef\xbb\xbf" + raw
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(raw)
            res = config_settings.load_app_config_result(str(path))
        self.assertEqual(depth > 250, res.needs_backup)
        try:
            system_module._validate_settings_json(doc)
            accepted_by_route = True
        except system_module.HTTPException as exc:
            self.assertEqual(400, exc.status_code)
            accepted_by_route = False
        self.assertEqual(depth <= 250, accepted_by_route)
