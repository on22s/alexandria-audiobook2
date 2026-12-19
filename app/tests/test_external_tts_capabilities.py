"""Synthetic external schema discovery and validated adapter tests."""
import json
import os
import unittest
from unittest.mock import patch

import external_tts_capabilities as capabilities
import external_tts_client as transport


SIZE_ERROR_TEXT = "External TTS design endpoint details exceed the capability report size limit."


def parameter(name, kind, default=None, use_default=False, enum=None):
    entry = {"parameter_name": name, "type": {"type": kind}, "python_type": {"type": kind}}
    if use_default:
        entry["parameter_has_default"] = True
        entry["parameter_default"] = default
    if enum is not None:
        entry["type"]["enum"] = enum
    return entry


def custom_parameters(seed_default=False, seed_kind="int", model_name="model_size", speaker_enum=None, instruct_name="instruct"):
    entries = [parameter("text", "str"), parameter("language", "str"), parameter("speaker", "str", enum=speaker_enum), parameter(instruct_name, "str"), parameter(model_name, "str")]
    seed_entry = parameter("seed", seed_kind)
    if seed_default:
        seed_entry["parameter_has_default"] = True
        seed_entry["parameter_default"] = -1
    entries.append(seed_entry)
    return entries


def clone_parameters(audio_name="ref_audio", model_name="model_size", optional_clone=False, omit_model=False):
    entries = [parameter(audio_name, "file"), parameter("ref_text", "str"), parameter("text", "str"), parameter("language", "str"), parameter("use_xvector_only", "bool")]
    if not omit_model:
        entries.append(parameter(model_name, "str"))
    entries.extend([parameter("max_chunk_chars", "int"), parameter("chunk_gap", "int"), parameter("seed", "int")])
    if optional_clone:
        entries.extend([parameter("speaker", "str", default="", use_default=True),
                        parameter("instruct", "str", default="", use_default=True),
                        parameter("character_style", "str", default="", use_default=True)])
    return entries


def design_parameters(include_optional=True, include_model=False):
    entries = [parameter("description", "str"), parameter("sample_text", "str")]
    if include_optional:
        entries.extend([parameter("language", "str", default="", use_default=True),
                        parameter("seed", "int", default=-1, use_default=True),
                        parameter("instruct", "str", default="", use_default=True)])
    if include_model:
        entries.append(parameter("model_size", "str", default="1.7B", use_default=True))
    return entries


def schema(custom_endpoint="/generate_custom_voice", clone_endpoint="/generate_voice_clone", custom_entries=None, clone_entries=None, design_endpoint=None, design_entries=None):
    named = {custom_endpoint: {"parameters": custom_entries if custom_entries is not None else custom_parameters()},
             clone_endpoint: {"parameters": clone_entries if clone_entries is not None else clone_parameters()}}
    if design_endpoint is not None:
        named[design_endpoint] = {"parameters": design_entries if design_entries is not None else design_parameters()}
    return {"named_endpoints": named, "unnamed_endpoints": {}}


class CapabilityReportTests(unittest.TestCase):
    def test_known_model_and_utf8_inspection_limits_are_honest(self):
        entries = custom_parameters()
        entries[4]['type']['enum'] = ['0.6B']
        report = capabilities.build_capability_report('http://fixture', schema(custom_entries=entries))
        self.assertEqual('unsupported', report['operations']['custom']['status'])
        self.assertIn('1.7B', report['operations']['custom']['error'])
        metadata = schema()
        metadata['description'] = '\u58f0' * 40000
        self.assertEqual('supported', capabilities.build_capability_report('http://fixture', metadata)['operations']['custom']['status'])
        metadata['description'] = '\u58f0' * 50000
        limited = capabilities.build_capability_report('http://fixture', metadata)
        self.assertEqual('unknown', limited['operations']['custom']['status'])
        self.assertEqual(capabilities.LIMIT_ERROR, limited['operations']['custom']['error'])

    def test_bad_operation_does_not_poison_valid_sibling_and_optional_unknown_defaults_are_omitted(self):
        entries = custom_parameters()
        entries[0]['python_type']['type'] = 'unknown'
        entries[0]['type'] = {}
        report = capabilities.build_capability_report('http://fixture', schema(custom_entries=entries))
        self.assertEqual('unknown', report['operations']['custom']['status'])
        self.assertEqual('supported', report['operations']['clone']['status'])
        extra = parameter('advanced_options', 'list[str]', default=[], use_default=True)
        values = {'text': 'hello', 'language': 'English', 'speaker': 'Ryan', 'instruct': '', 'model_size': '1.7B', 'seed': 0, 'api_name': '/generate_custom_voice'}
        call = capabilities.build_compatible_call('http://fixture', schema(custom_entries=custom_parameters()+[extra]), (), values)
        self.assertNotIn('advanced_options', call[1])

    def test_parameter_names_require_full_match_and_filedata_meta_can_carry_extra_keys(self):
        entries = custom_parameters()+[parameter('extra\n', 'str', default='', use_default=True)]
        self.assertEqual('unknown', capabilities.build_capability_report('http://fixture', schema(custom_entries=entries))['operations']['custom']['status'])
        reference = {'path': 'synthetic.wav', 'meta': {'_type': 'gradio.FileData', 'future_key': True}}
        call = capabilities.build_compatible_call('http://fixture', schema(), (reference,'reference','target','English',False,'1.7B',200,0,0), {'api_name':'/generate_voice_clone'})
        self.assertEqual(reference, call[0][0])

    def test_canonical_schema_reports_supported_operations_and_unsupported_categories(self):
        report = capabilities.build_capability_report("http://fixture", schema())
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertEqual("supported", report["operations"]["clone"]["status"])
        self.assertEqual("/generate_custom_voice", report["operations"]["custom"]["endpoint"])
        self.assertEqual(["text", "language", "speaker", "instruct", "model_size", "seed"], report["operations"]["custom"]["parameters"])
        self.assertEqual(["design", "ensemble"], report["unsupported_operations"])
        self.assertLessEqual(len(__import__("json").dumps(report).encode("utf-8")), 16384)

    def test_alias_endpoints_and_parameter_aliases_are_supported(self):
        report = capabilities.build_capability_report("http://fixture", schema("/custom_voice", "/voice_clone", custom_parameters(instruct_name="instruct_text"), clone_parameters(audio_name="audio")))
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertEqual("supported", report["operations"]["clone"]["status"])
        self.assertIn("instruct", report["operations"]["custom"]["parameters"])
        self.assertIn("ref_audio", report["operations"]["clone"]["parameters"])

    def test_missing_operation_and_missing_semantics_are_unsupported(self):
        entries = [entry for entry in custom_parameters() if entry["parameter_name"] != "seed"]
        report = capabilities.build_capability_report("http://fixture", schema(custom_entries=entries))
        self.assertEqual("unsupported", report["operations"]["custom"]["status"])
        self.assertIn("seed", report["operations"]["custom"]["missing"])
        missing_clone = {"named_endpoints": {"/generate_custom_voice": {"parameters": custom_parameters()}}, "unnamed_endpoints": {}}
        clone_report = capabilities.build_capability_report("http://fixture", missing_clone)
        self.assertEqual("unsupported", clone_report["operations"]["clone"]["status"])
        self.assertIsNone(clone_report["operations"]["clone"]["endpoint"])

    def test_malformed_and_unavailable_metadata_report_unknown_with_safe_error(self):
        report = capabilities.build_capability_report("http://fixture", {"named_endpoints": []})
        self.assertEqual("unknown", report["operations"]["custom"]["status"])
        self.assertEqual(capabilities.MALFORMED_ERROR, report["operations"]["custom"]["error"])
        unavailable = capabilities.make_unknown_capability_report("http://fixture", capabilities.UNAVAILABLE_ERROR)
        self.assertEqual("unknown", unavailable["operations"]["clone"]["status"])
        self.assertEqual(capabilities.UNAVAILABLE_ERROR, unavailable["operations"]["clone"]["error"])

    def test_fingerprint_changes_with_schema_and_url(self):
        first = capabilities.build_capability_report("http://fixture-a", schema())
        second = capabilities.build_capability_report("http://fixture-a", schema(custom_entries=custom_parameters(seed_default=True)))
        third = capabilities.build_capability_report("http://fixture-b", schema())
        self.assertNotEqual(first["fingerprint"], second["fingerprint"])
        self.assertNotEqual(first["fingerprint"], third["fingerprint"])

    def test_extra_required_unknown_parameter_is_unsupported(self):
        entries = custom_parameters() + [parameter("mystery", "str")]
        report = capabilities.build_capability_report("http://fixture", schema(custom_entries=entries))
        self.assertEqual("unsupported", report["operations"]["custom"]["status"])
        self.assertIn("mystery", report["operations"]["custom"]["missing"])


class ExternalDesignCapabilityTests(unittest.TestCase):
    """Synthetic servers covering the v1 contract, design+optional, and unknown fields."""

    def test_v1_server_report_keeps_main_shape_without_new_capability_fields(self):
        report = capabilities.build_capability_report("http://fixture", schema())
        self.assertEqual({"fingerprint", "operations", "unsupported_operations"}, set(report))
        self.assertEqual(["custom", "clone"], list(report["operations"]))
        for operation in ("custom", "clone"):
            self.assertEqual({"status", "endpoint", "adapter", "parameters", "missing", "error"},
                             set(report["operations"][operation]))
            self.assertEqual([], report["operations"][operation]["missing"])
            self.assertEqual("supported", report["operations"][operation]["status"])
        self.assertEqual(["design", "ensemble"], report["unsupported_operations"])

    def test_design_and_optional_clone_parameters_report_features_and_defaults(self):
        metadata = schema(clone_entries=clone_parameters(optional_clone=True),
                          design_endpoint="/voice_design", design_entries=design_parameters())
        report = capabilities.build_capability_report("http://fixture", metadata)
        clone = report["operations"]["clone"]
        self.assertEqual("supported", clone["status"])
        self.assertEqual([], clone["missing"])
        self.assertEqual(["ref_audio", "ref_text", "text", "language", "use_xvector_only", "model_size", "max_chunk_chars", "chunk_gap", "seed"], clone["parameters"])
        self.assertEqual(["speaker", "instruct", "character_style"], clone["optional_parameters"])
        self.assertEqual({"design_preview": True, "per_line_instruct": True, "speaker_name": True}, clone["features"])
        design = report["operations"]["design"]
        self.assertEqual("supported", design["status"])
        self.assertEqual("/voice_design", design["endpoint"])
        self.assertEqual(["language", "seed", "instruct"], design["optional_parameters"])
        # Design authors previews only: instruct is listed, per-line instruct is not claimed.
        self.assertEqual({"design_preview": True, "per_line_instruct": False, "speaker_name": False}, design["features"])
        self.assertIn("instruct", design["parameters"])
        self.assertEqual([], design["missing"])
        self.assertEqual(["ensemble"], report["unsupported_operations"])

    def test_model_size_not_required_when_undeclared(self):
        metadata = schema(custom_entries=[item for item in custom_parameters() if item["parameter_name"] != "model_size"],
                          clone_entries=clone_parameters(omit_model=True),
                          design_endpoint="/generate_voice_design", design_entries=design_parameters(include_model=False))
        report = capabilities.build_capability_report("http://fixture", metadata)
        # Custom and clone keep main's rule: model_size must be declared.
        for operation in ("custom", "clone"):
            self.assertEqual("unsupported", report["operations"][operation]["status"], operation)
            self.assertEqual(["model_size"], report["operations"][operation]["missing"], operation)
        self.assertEqual("supported", report["operations"]["design"]["status"])
        self.assertEqual([], report["operations"]["design"]["missing"])

    def test_unknown_required_param_stays_unsupported(self):
        metadata = schema(custom_entries=custom_parameters() + [parameter("mystery", "str")],
                          clone_entries=clone_parameters(optional_clone=True) + [parameter("needed", "str")])
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual("unsupported", report["operations"]["custom"]["status"])
        self.assertIn("mystery", report["operations"]["custom"]["missing"])
        self.assertEqual("unsupported", report["operations"]["clone"]["status"])
        self.assertIn("needed", report["operations"]["clone"]["missing"])
        # No usable clone endpoint and no design alias: main's report shape.
        self.assertNotIn("features", report["operations"]["clone"])

    def test_unknown_optional_param_is_ignored_and_not_forwarded(self):
        metadata = schema(clone_entries=clone_parameters(optional_clone=True)
                          + [parameter("advanced_options", "list[str]", default=[], use_default=True)])
        report = capabilities.build_capability_report("http://fixture", metadata)
        clone = report["operations"]["clone"]
        self.assertEqual("supported", clone["status"])
        self.assertNotIn("advanced_options", clone["parameters"])
        self.assertEqual([], clone["missing"])
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        call_args, call_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata,
            (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3),
            {"api_name": "/generate_voice_clone"})
        # Main's call: extras present, so keyword form with only legacy fields.
        self.assertEqual((), call_args)
        self.assertEqual({"api_name": "/generate_voice_clone", "ref_audio": reference, "ref_text": "reference",
                          "text": "target", "language": "English", "use_xvector_only": False,
                          "model_size": "1.7B", "max_chunk_chars": 200, "chunk_gap": 0, "seed": 3}, call_kwargs)
        # A declared delivery field is sent; the unknown optional one never is.
        call_args, call_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata,
            (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3),
            {"api_name": "/generate_voice_clone", "speaker": "Alice"})
        self.assertEqual((), call_args)
        self.assertEqual("Alice", call_kwargs["speaker"])
        self.assertNotIn("advanced_options", call_kwargs)
        self.assertNotIn("instruct", call_kwargs)


    def test_v1_custom_ignores_optional_field_name_from_another_operation(self):
        metadata = schema(custom_entries=custom_parameters()
                          + [parameter("description", "dict[str, str]", default={}, use_default=True)])
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertNotIn("description", report["operations"]["custom"]["parameters"])
        self.assertEqual([], report["operations"]["custom"]["missing"])
        values = {"text": "hello", "language": "English", "speaker": "Ryan",
                  "instruct": "Quiet.", "model_size": "1.7B", "seed": 0,
                  "api_name": "/generate_custom_voice"}
        call_args, call_kwargs = capabilities.build_compatible_call("http://fixture", metadata, (), values)
        self.assertEqual((), call_args)
        self.assertEqual({"text": "hello", "language": "English", "speaker": "Ryan",
                          "instruct": "Quiet.", "model_size": "1.7B", "seed": 0,
                          "api_name": "/generate_custom_voice"}, call_kwargs)

    def test_same_field_name_is_classified_and_typed_per_operation(self):
        custom_optional = schema(custom_entries=custom_parameters()
                                 + [parameter("description", "dict[str, str]", default={}, use_default=True)])
        design_text = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        design_bad = schema(design_endpoint="/voice_design",
                            design_entries=[parameter("description", "int"), parameter("sample_text", "str")])
        custom_required = schema(custom_entries=custom_parameters() + [parameter("description", "dict[str, str]")])
        self.assertEqual("supported", capabilities.build_capability_report("http://fixture", custom_optional)["operations"]["custom"]["status"])
        self.assertEqual("supported", capabilities.build_capability_report("http://fixture", design_text)["operations"]["design"]["status"])
        bad_design = capabilities.build_capability_report("http://fixture", design_bad)["operations"]["design"]
        self.assertEqual("unsupported", bad_design["status"])
        self.assertIn("incompatible type", bad_design["error"])
        required_custom = capabilities.build_capability_report("http://fixture", custom_required)["operations"]["custom"]
        self.assertEqual("unsupported", required_custom["status"])
        self.assertIn("description", required_custom["missing"])

    def test_declared_defaults_are_optional_for_report_and_call(self):
        design = schema(design_endpoint="/generate_voice_design",
                        design_entries=design_parameters() + [parameter("model_size", "str", default="1.7B", use_default=True)])
        design_report = capabilities.build_capability_report("http://fixture", design)["operations"]["design"]
        self.assertIn("model_size", design_report["optional_parameters"])
        call_args, call_kwargs = capabilities.build_compatible_call(
            "http://fixture", design, (), {"api_name": "/generate_voice_design",
                                           "description": "warm narrator", "sample_text": "Synthetic line."})
        self.assertEqual((), call_args)
        self.assertEqual("1.7B", call_kwargs["model_size"])
        custom_entries = custom_parameters()[:-1] + [parameter("seed", "number", default=-1, use_default=True)]
        custom_metadata = schema(custom_entries=custom_entries)
        custom_report = capabilities.build_capability_report("http://fixture", custom_metadata)["operations"]["custom"]
        self.assertNotIn("optional_parameters", custom_report)
        self.assertNotIn("features", custom_report)
        # Main requires the renderer to submit seed; the default is left to Gradio.
        with self.assertRaisesRegex(ValueError, "missing: seed"):
            capabilities.build_compatible_call(
                "http://fixture", custom_metadata, (),
                {"api_name": "/generate_custom_voice", "text": "hello", "language": "English",
                 "speaker": "Ryan", "instruct": "Quiet.", "model_size": "1.7B"})
        clone_entries = clone_parameters()[:-1] + [parameter("seed", "int", default=4, use_default=True)]
        clone_metadata = schema(clone_entries=clone_entries)
        clone_report = capabilities.build_capability_report("http://fixture", clone_metadata)["operations"]["clone"]
        self.assertNotIn("optional_parameters", clone_report)
        self.assertIn("seed", clone_report["parameters"])
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        with self.assertRaisesRegex(ValueError, "missing: seed"):
            capabilities.build_compatible_call(
                "http://fixture", clone_metadata,
                (reference, "reference", "target", "English", False, "1.7B", 200, 0),
                {"api_name": "/generate_voice_clone"})

    def test_optional_clone_delivery_fields_without_defaults_stay_supported(self):
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)
        base_kwargs = {
            "ref_audio": reference, "ref_text": "reference", "text": "target",
            "language": "English", "use_xvector_only": False, "model_size": "1.7B",
            "max_chunk_chars": 200, "chunk_gap": 0, "seed": 3,
            "api_name": "/generate_voice_clone",
        }
        cases = (
            ("speaker", [("speaker", "str")], ["speaker"], {"speaker": "Riley"}, {"speaker": "Riley"}, ("speaker",)),
            ("instruct", [("instruct", "str")], ["instruct"], {"instruct": "Whispering."}, {"instruct": "Whispering."}, ("instruct",)),
            ("character_style", [("character_style", "str")], ["character_style"], {"character_style": "Dry and low."}, {"character_style": "Dry and low."}, ("character_style",)),
            ("all-three", [("speaker", "str"), ("instruct", "str"), ("character_style", "str")],
             ["speaker", "instruct", "character_style"],
             {"speaker": "Riley", "instruct": "Whispering.", "character_style": "Dry and low."},
             {"speaker": "Riley", "instruct": "Whispering.", "character_style": "Dry and low."},
             ("speaker", "instruct", "character_style")),
            ("instruct_text-alias", [("instruct_text", "str")], ["instruct"], {"instruct": "Softly."}, {"instruct_text": "Softly."}, ("instruct_text",)),
        )
        for label, fields, expected_fields, submitted, sent_kwargs, declared_names in cases:
            with self.subTest(case=label):
                extras = [parameter(name, kind) for name, kind in fields]
                self.assertTrue(all("parameter_has_default" not in entry for entry in extras))
                metadata = schema(clone_entries=clone_parameters() + extras)
                report = capabilities.build_capability_report("http://fixture", metadata)["operations"]["clone"]
                self.assertEqual("supported", report["status"])
                self.assertEqual([], report["missing"])
                self.assertEqual(expected_fields, report["optional_parameters"])
                self.assertEqual(expected_fields, capabilities.get_clone_delivery_fields("http://fixture", metadata))
                self.assertEqual("instruct" in expected_fields, report["features"]["per_line_instruct"])
                self.assertEqual("speaker" in expected_fields, report["features"]["speaker_name"])
                # Absent and empty delivery values without defaults send "" so
                # gradio_client.utils.construct_args accepts the call.
                expected_empty = dict(base_kwargs, **{name: "" for name in declared_names})
                for empty_payload in ({}, {key: "" for key in submitted}):
                    call_args, call_kwargs = capabilities.build_compatible_call(
                        "http://fixture", metadata, legacy_args, dict({"api_name": "/generate_voice_clone"}, **empty_payload))
                    self.assertEqual((), call_args)
                    self.assertEqual(expected_empty, call_kwargs)
                # Non-empty delivery values are sent under the server's declared name.
                call_args, call_kwargs = capabilities.build_compatible_call(
                    "http://fixture", metadata, legacy_args, dict({"api_name": "/generate_voice_clone"}, **submitted))
                self.assertEqual((), call_args)
                self.assertEqual(dict(base_kwargs, **sent_kwargs), call_kwargs)

    def test_required_non_delivery_and_unusable_delivery_fields_without_defaults_stay_unsupported(self):
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)
        cases = (
            ("unknown-required", clone_parameters() + [parameter("mystery", "str")], ["mystery"], "clone"),
            ("delivery-plus-unknown-required", clone_parameters() + [parameter("instruct", "str"), parameter("mystery", "str")], ["mystery"], "clone"),
            ("duplicate-instruct-alias", clone_parameters() + [parameter("instruct", "str"), parameter("instruct_text", "str")], ["instruct_text"], "clone"),
            ("int-instruct", clone_parameters() + [parameter("instruct", "int")], ["instruct"], "clone"),
            ("enum-speaker", clone_parameters() + [parameter("speaker", "str", enum=["Ryan", "Vivian"])], ["speaker"], "clone"),
            ("list-character-style", clone_parameters() + [parameter("character_style", "list[str]")], ["character_style"], "clone"),
            ("custom-extra-character-style", None, ["character_style"], "custom"),
        )
        for label, clone_entries, expected_missing, operation in cases:
            with self.subTest(case=label):
                if operation == "clone":
                    metadata = schema(clone_entries=clone_entries)
                else:
                    metadata = schema(custom_entries=custom_parameters() + [parameter("character_style", "str")])
                report = capabilities.build_capability_report("http://fixture", metadata)["operations"][operation]
                self.assertEqual("unsupported", report["status"])
                self.assertEqual(expected_missing, report["missing"])
                if operation == "clone":
                    self.assertEqual([], capabilities.get_clone_delivery_fields("http://fixture", metadata))
                    with self.assertRaisesRegex(ValueError, "required unknown parameters"):
                        capabilities.build_compatible_call(
                            "http://fixture", metadata, legacy_args,
                            {"api_name": "/generate_voice_clone", "instruct": "Whispering."})

    def test_clone_delivery_features_follow_declared_fields(self):
        metadata = schema(clone_entries=clone_parameters(optional_clone=True),
                          design_endpoint="/voice_design", design_entries=design_parameters())
        report = capabilities.build_capability_report("http://fixture", metadata)
        clone = report["operations"]["clone"]
        self.assertEqual("supported", clone["status"])
        self.assertEqual(["speaker", "instruct", "character_style"], clone["optional_parameters"])
        self.assertEqual(["ref_audio", "ref_text", "text", "language", "use_xvector_only", "model_size", "max_chunk_chars", "chunk_gap", "seed"], clone["parameters"])
        self.assertTrue(clone["features"]["per_line_instruct"])
        self.assertTrue(clone["features"]["speaker_name"])
        self.assertTrue(report["operations"]["custom"]["features"]["per_line_instruct"])
        self.assertTrue(report["operations"]["custom"]["features"]["speaker_name"])
        self.assertFalse(report["operations"]["design"]["features"]["per_line_instruct"])

    def test_two_malformed_design_aliases_are_unknown_and_one_valid_alias_falls_back(self):
        malformed = {"named_endpoints": {
            "/generate_voice_design": {"parameters": None},
            "/voice_design": {"parameters": None},
        }}
        report = capabilities.build_capability_report("http://fixture", malformed)["operations"]["design"]
        self.assertEqual("unknown", report["status"])
        self.assertIsNone(report["endpoint"])
        self.assertIn("/generate_voice_design", report["error"])
        self.assertIn("/voice_design", report["error"])
        with self.assertRaisesRegex(ValueError, "/voice_design"):
            capabilities.build_compatible_call(
                "http://fixture", malformed, (),
                {"api_name": "/generate_voice_design", "description": "warm narrator",
                 "sample_text": "Synthetic line."})
        fallback = {"named_endpoints": {
            "/generate_voice_design": {"parameters": None},
            "/voice_design": {"parameters": design_parameters()},
        }}
        fallback_report = capabilities.build_capability_report("http://fixture", fallback)["operations"]["design"]
        self.assertEqual("supported", fallback_report["status"])
        self.assertEqual("/voice_design", fallback_report["endpoint"])
        call_args, call_kwargs = capabilities.build_compatible_call(
            "http://fixture", fallback, (),
            {"description": "warm narrator", "sample_text": "Synthetic line."})
        self.assertEqual((), call_args)
        self.assertEqual("/voice_design", call_kwargs["api_name"])
        self.assertEqual("warm narrator", call_kwargs["description"])

    def test_design_engine_model_choices_with_valid_default_and_legacy_token_mapping(self):
        cases = (
            ("model_size", parameter("model_size", "str", default="medium", use_default=True, enum=["medium", "large"]),
             "model_size", "medium"),
            ("model_id", parameter("model_id", "str", default="voice-v2", use_default=True, enum=["voice-v2"]),
             "model_id", "voice-v2"),
        )
        for name, entry, expected_key, expected_value in cases:
            with self.subTest(name=name):
                metadata = schema(design_endpoint="/voice_design",
                                  design_entries=design_parameters() + [entry])
                report = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
                self.assertEqual("supported", report["status"], report)
                self.assertIn("model_size", report["parameters"])
                self.assertIn("model_size", report["optional_parameters"])
                self.assertTrue(report["features"]["design_preview"])
                call_args, call_kwargs = capabilities.build_compatible_call(
                    "http://fixture", metadata, (),
                    {"api_name": "/generate_voice_design", "description": "warm narrator",
                     "sample_text": "Synthetic line."})
                self.assertEqual((), call_args)
                self.assertEqual("/voice_design", call_kwargs["api_name"])
                self.assertEqual(expected_value, call_kwargs[expected_key])
                self.assertNotIn("1.7B", call_kwargs.values())
        custom_call = capabilities.build_compatible_call(
            "http://fixture", schema(custom_entries=custom_parameters(model_name="model_id")), (),
            {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "",
             "model_size": "1.7B", "seed": 1, "api_name": "/generate_custom_voice"})
        self.assertEqual(capabilities.MODEL_IDS["custom"], custom_call[1]["model_id"])
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        clone_call = capabilities.build_compatible_call(
            "http://fixture", schema(clone_entries=clone_parameters(model_name="model_id")),
            (reference, "reference", "target", "English", False, "1.7B", 200, 0, 1),
            {"api_name": "/generate_voice_clone"})
        self.assertEqual(capabilities.MODEL_IDS["clone"], clone_call[0][5])

    def test_invalid_declared_default_is_incompatible_at_inspection_and_call_time(self):
        invalid = schema(design_endpoint="/voice_design", design_entries=[
            parameter("description", "str"), parameter("sample_text", "str"),
            parameter("language", "str", default="Klingon", use_default=True, enum=["Auto", "Spanish"])])
        report = capabilities.build_capability_report("http://fixture", invalid)["operations"]["design"]
        self.assertEqual("unsupported", report["status"])
        self.assertIn("default", report["error"])
        self.assertIn("incompatible", report["error"])
        self.assertIn("language", report["parameters"])
        with self.assertRaisesRegex(ValueError, "incompatible with its declared parameter schema"):
            capabilities.build_compatible_call(
                "http://fixture", invalid, (),
                {"api_name": "/generate_voice_design", "description": "warm narrator",
                 "sample_text": "Synthetic line."})
        valid = schema(design_endpoint="/voice_design", design_entries=[
            parameter("description", "str"), parameter("sample_text", "str"),
            parameter("language", "str", default="Auto", use_default=True)])
        valid_report = capabilities.build_capability_report("http://fixture", valid)["operations"]["design"]
        self.assertEqual("supported", valid_report["status"])
        self.assertIn("language", valid_report["optional_parameters"])
        _, valid_kwargs = capabilities.build_compatible_call(
            "http://fixture", valid, (),
            {"api_name": "/generate_voice_design", "description": "warm narrator",
             "sample_text": "Synthetic line."})
        self.assertEqual("Auto", valid_kwargs["language"])

    def test_gradio_v1_null_defaults_and_nullable_string_keep_the_default_contract(self):
        import gradio as gr

        def generate_custom_voice(text, language, speaker, instruct=None, model_size="1.7B", seed=-1):
            raise AssertionError("schema generation must not call the handler")

        def generate_voice_clone(ref_audio, ref_text, text, language, use_xvector_only,
                                 model_size, max_chunk_chars, chunk_gap, seed):
            raise AssertionError("schema generation must not call the handler")

        with gr.Blocks(analytics_enabled=False) as demo:
            text, language, speaker, instruct, ref_text = [gr.Textbox() for _ in range(5)]
            model = gr.Dropdown(["1.7B"], value="1.7B")
            seed = gr.Number(value=-1, precision=0)
            reference = gr.Audio(type="filepath")
            audio = gr.File()
            gr.Button("Custom").click(
                generate_custom_voice, [text, language, speaker, instruct, model, seed],
                audio, api_name="generate_custom_voice")
            gr.Button("Clone").click(
                generate_voice_clone,
                [reference, ref_text, text, language, gr.Checkbox(),
                 model, gr.Number(), gr.Number(), seed],
                audio, api_name="generate_voice_clone")
        metadata = demo.get_api_info()
        instruct_schema = next(item for item in metadata["named_endpoints"]["/generate_custom_voice"]["parameters"]
                               if item["parameter_name"] == "instruct")
        self.assertTrue(instruct_schema["parameter_has_default"])
        self.assertIsNone(instruct_schema["parameter_default"])
        gradio_report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual("supported", gradio_report["operations"]["custom"]["status"], gradio_report)
        self.assertEqual("supported", gradio_report["operations"]["clone"]["status"], gradio_report)
        args, call = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "language": "English",
             "speaker": "Riley", "instruct": "Quiet.", "model_size": "1.7B", "seed": 7})
        self.assertEqual((), args)
        self.assertEqual("Quiet.", call["instruct"])
        self.assertEqual("/generate_custom_voice", call["api_name"])

        nullable = {
            "parameter_name": "language",
            "python_type": {"type": "str | None"},
            "type": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "parameter_has_default": True,
            "parameter_default": None,
        }
        nullable_metadata = schema(custom_entries=[
            nullable if item["parameter_name"] == "language" else item for item in custom_parameters()])
        nullable_report = capabilities.build_capability_report("http://fixture", nullable_metadata)
        self.assertEqual("supported", nullable_report["operations"]["custom"]["status"], nullable_report)
        _, nullable_kwargs = capabilities.build_compatible_call(
            "http://fixture", nullable_metadata, (),
            {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "language": "English",
             "speaker": "Riley", "instruct": "Quiet.", "model_size": "1.7B", "seed": 0})
        self.assertEqual("English", nullable_kwargs["language"])
        with self.assertRaisesRegex(ValueError, "missing: language"):
            capabilities.build_compatible_call(
                "http://fixture", nullable_metadata, (),
                {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "speaker": "Riley",
                 "instruct": "Quiet.", "model_size": "1.7B", "seed": 0})

        # An optional design field with a null default is left out of the
        # call, so the SDK fills in the declared default.
        null_design = schema(design_endpoint="/voice_design", design_entries=[
            parameter("description", "str"), parameter("sample_text", "str"),
            parameter("language", "str", default=None, use_default=True)])
        null_report = capabilities.build_capability_report("http://fixture", null_design)["operations"]["design"]
        self.assertEqual("supported", null_report["status"], null_report)
        self.assertIn("language", null_report["optional_parameters"])
        _, null_kwargs = capabilities.build_compatible_call(
            "http://fixture", null_design, (),
            {"api_name": "/generate_voice_design", "description": "Synthetic narrator",
             "sample_text": "Synthetic line."})
        self.assertNotIn("language", null_kwargs)
        valid_design = schema(design_endpoint="/voice_design", design_entries=[
            parameter("description", "str"), parameter("sample_text", "str"),
            parameter("language", "str", default="Auto", use_default=True)])
        valid_report = capabilities.build_capability_report("http://fixture", valid_design)["operations"]["design"]
        self.assertEqual("supported", valid_report["status"])
        self.assertIn("language", valid_report["optional_parameters"])
        _, valid_kwargs = capabilities.build_compatible_call(
            "http://fixture", valid_design, (),
            {"api_name": "/generate_voice_design", "description": "Synthetic narrator",
             "sample_text": "Synthetic line."})
        self.assertEqual("Auto", valid_kwargs["language"])

    def test_malformed_design_alias_body_preserves_valid_sibling_and_other_operations(self):
        metadata = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        metadata["named_endpoints"]["/generate_voice_design"] = None
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual("supported", report["operations"]["custom"]["status"], report)
        self.assertEqual("supported", report["operations"]["clone"]["status"], report)
        self.assertEqual("supported", report["operations"]["design"]["status"], report)
        self.assertEqual("/voice_design", report["operations"]["design"]["endpoint"])
        _, custom_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "language": "English",
             "speaker": "Riley", "instruct": "Quiet.", "model_size": "1.7B", "seed": 0})
        self.assertEqual("/generate_custom_voice", custom_kwargs["api_name"])
        _, design_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"api_name": "/generate_voice_design", "description": "Synthetic narrator",
             "sample_text": "Synthetic line."})
        self.assertEqual("/voice_design", design_kwargs["api_name"])

        malformed_custom_sibling = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        malformed_custom_sibling["named_endpoints"]["/custom_voice"] = None
        sibling_report = capabilities.build_capability_report("http://fixture", malformed_custom_sibling)
        # A non-object custom alias body is main's whole-schema malformed report.
        self.assertEqual({"unknown"}, {operation["status"] for operation in sibling_report["operations"].values()})
        self.assertEqual(capabilities.MALFORMED_ERROR, sibling_report["operations"]["custom"]["error"])
        top_level = capabilities.build_capability_report("http://fixture", {"named_endpoints": None})
        self.assertEqual({"unknown"}, {operation["status"] for operation in top_level["operations"].values()})

    def test_required_design_model_uses_legacy_fallback_or_reports_route_unavailable(self):
        cases = (
            ("model_size", parameter("model_size", "str", enum=["1.7B"]), "model_size", "1.7B"),
            ("model_id", parameter("model_id", "str", enum=[capabilities.DESIGN_MODEL_ID]),
             "model_id", capabilities.DESIGN_MODEL_ID),
        )
        for name, entry, expected_key, expected_value in cases:
            with self.subTest(name=name):
                metadata = schema(design_endpoint="/voice_design",
                                  design_entries=design_parameters() + [entry])
                report = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
                self.assertEqual("supported", report["status"], report)
                self.assertTrue(report["features"]["design_preview"])
                _, call_kwargs = capabilities.build_compatible_call(
                    "http://fixture", metadata, (),
                    {"api_name": "/generate_voice_design", "description": "Synthetic narrator",
                     "sample_text": "Synthetic line."})
                self.assertEqual(expected_value, call_kwargs[expected_key])
        unavailable = schema(design_endpoint="/voice_design", design_entries=design_parameters() + [
            parameter("model_size", "str", enum=["medium", "large"])])
        report = capabilities.build_capability_report("http://fixture", unavailable)["operations"]["design"]
        self.assertEqual("unsupported", report["status"])
        self.assertFalse(report["features"]["design_preview"])
        with self.assertRaisesRegex(ValueError, "1.7B"):
            capabilities.build_compatible_call(
                "http://fixture", unavailable, (),
                {"api_name": "/generate_voice_design", "description": "Synthetic narrator",
                 "sample_text": "Synthetic line."})

    def test_undeclared_model_size_keeps_main_custom_clone_rule_with_and_without_design_alias(self):
        custom_entries = [item for item in custom_parameters() if item["parameter_name"] != "model_size"]
        clone_entries = clone_parameters(omit_model=True)
        legacy = schema(custom_entries=custom_entries, clone_entries=clone_entries)
        with_design = schema(custom_entries=custom_entries, clone_entries=clone_entries,
                             design_endpoint="/voice_design", design_entries=design_parameters())
        main_rows = capabilities.build_capability_report("http://fixture", legacy)["operations"]
        for name, metadata in (("legacy-only", legacy), ("with-design", with_design)):
            with self.subTest(name=name):
                report = capabilities.build_capability_report("http://fixture", metadata)
                for operation in ("custom", "clone"):
                    operation_report = report["operations"][operation]
                    self.assertEqual("unsupported", operation_report["status"], operation_report)
                    self.assertEqual(["model_size"], operation_report["missing"])
                    # The design alias adds keys; it never changes main's fields.
                    self.assertEqual(main_rows[operation], {key: operation_report[key] for key in main_rows[operation]})
                with self.assertRaisesRegex(ValueError, "missing required parameters"):
                    capabilities.build_compatible_call(
                        "http://fixture", metadata, (),
                        {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "language": "English",
                         "speaker": "Riley", "instruct": "Quiet.", "seed": 0})

    def test_two_valid_design_aliases_report_alias_conflict_and_keep_other_operations(self):
        metadata = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        metadata["named_endpoints"]["/generate_voice_design"] = {"parameters": design_parameters()}
        report = capabilities.build_capability_report("http://fixture", metadata)
        design = report["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertIsNone(design["endpoint"])
        self.assertTrue(design["alias_conflict"])
        self.assertIn("/generate_voice_design", design["error"])
        self.assertIn("/voice_design", design["error"])
        self.assertIn("ambiguous", design["error"])
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertEqual("supported", report["operations"]["clone"]["status"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            capabilities.build_compatible_call(
                "http://fixture", metadata, (),
                {"api_name": "/generate_voice_design", "description": "Synthetic narrator",
                 "sample_text": "Synthetic line."})
        _, custom_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "language": "English",
             "speaker": "Riley", "instruct": "Quiet.", "model_size": "1.7B", "seed": 0})
        self.assertEqual("/generate_custom_voice", custom_kwargs["api_name"])


    def test_unknown_envelope_report_is_mains_report_exactly(self):
        def main_shape(error):
            return {"fingerprint": capabilities._fingerprint("http://fixture", None),
                    "operations": {name: {"status": "unknown", "endpoint": None, "adapter": capabilities.ADAPTER_VERSION,
                                          "parameters": [], "missing": [], "error": error} for name in ("custom", "clone")},
                    "unsupported_operations": ["design", "ensemble"]}
        design_schema = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        design_schema["named_endpoints"]["/generate_custom_voice"] = None
        for label, report, error in (
                ("malformed-v1", capabilities.build_capability_report("http://fixture", {"named_endpoints": {"/generate_custom_voice": None}}), capabilities.MALFORMED_ERROR),
                ("malformed-with-design", capabilities.build_capability_report("http://fixture", design_schema), capabilities.MALFORMED_ERROR),
                ("not-a-schema", capabilities.build_capability_report("http://fixture", None), capabilities.MALFORMED_ERROR),
                ("inspection-failed", capabilities.make_unknown_capability_report("http://fixture", capabilities.UNAVAILABLE_ERROR), capabilities.UNAVAILABLE_ERROR)):
            with self.subTest(label=label):
                self.assertEqual(main_shape(error), report)
        # A readable v1 schema keeps main's two rows, even when both endpoint
        # bodies are unreadable (their rows name the endpoint).
        valid = capabilities.build_capability_report("http://fixture", schema())
        unreadable = capabilities.build_capability_report("http://fixture", {"named_endpoints": {
            "/generate_custom_voice": {"parameters": None}, "/generate_voice_clone": {"parameters": None}}})
        self.assertEqual(["unknown", "unknown"], [row["status"] for row in unreadable["operations"].values()])
        for report in (valid, unreadable):
            self.assertEqual({"custom", "clone"}, set(report["operations"]))
            self.assertTrue(all(row["endpoint"] for row in report["operations"].values()))

    def test_two_unsupported_design_aliases_are_declared_without_conflict(self):
        base = design_parameters(include_optional=False)
        metadata = schema()
        metadata["named_endpoints"]["/generate_voice_design"] = {"parameters": base + [parameter("mode_hint", "str")]}
        metadata["named_endpoints"]["/voice_design"] = {"parameters": base + [parameter("voice_backend", "str")]}
        design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertIsNone(design["endpoint"])
        self.assertNotIn("alias_conflict", design)
        self.assertEqual(["/generate_voice_design", "/voice_design"], design["declared_aliases"])
        self.assertIn("/generate_voice_design: External TTS endpoint is missing", design["error"])
        self.assertIn("/voice_design: External TTS endpoint is missing", design["error"])
        self.assertNotIn("ambiguous", design["error"])
        self.assertEqual(["mode_hint", "voice_backend"], design["missing"])
        absent = capabilities.build_capability_report("http://fixture", schema(clone_entries=clone_parameters(optional_clone=True)))["operations"]["design"]
        self.assertNotIn("declared_aliases", absent)
        single = schema(design_endpoint="/voice_design", design_entries=base + [parameter("mode_hint", "str")])
        self.assertEqual("/voice_design", capabilities.build_capability_report("http://fixture", single)["operations"]["design"]["endpoint"])

    def test_generated_null_defaults_are_omitted_for_any_component(self):
        import gradio as gr

        def generated(name, component):
            def handler(description, sample_text, value=None):
                raise AssertionError("schema generation must not call the handler")
            with gr.Blocks(analytics_enabled=False) as demo:
                gr.Button("Preview").click(handler, [gr.Textbox(), gr.Textbox(), component()], gr.File(),
                                           api_name="voice_design")
            entries = demo.get_api_info()["named_endpoints"]["/voice_design"]["parameters"]
            entries[-1]["parameter_name"] = name
            return schema(design_endpoint="/voice_design", design_entries=entries), entries[-1]
        request = {"api_name": "/voice_design", "description": "Synthetic narrator", "sample_text": "Synthetic line."}
        for label, name, component in (
                ("textbox-instruct", "instruct", gr.Textbox),
                ("dropdown-instruct", "instruct", lambda: gr.Dropdown(["neutral", "warm"], value=None)),
                ("dropdown-model", "model_size", lambda: gr.Dropdown(["small", "large"], value=None))):
            with self.subTest(label=label):
                metadata, entry = generated(name, component)
                self.assertEqual((True, None), (entry["parameter_has_default"], entry["parameter_default"]))
                design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
                self.assertEqual("supported", design["status"], design)
                self.assertIn(name, design["optional_parameters"])
                _, kwargs = capabilities.build_compatible_call("http://fixture", metadata, (), dict(request))
                self.assertNotIn(name, kwargs)
        # Explicit values are still validated against the generated Dropdown.
        metadata, _entry = generated("instruct", lambda: gr.Dropdown(["neutral", "warm"], value=None))
        _, kwargs = capabilities.build_compatible_call("http://fixture", metadata, (), dict(request, instruct="warm"))
        self.assertEqual("warm", kwargs["instruct"])
        with self.assertRaisesRegex(ValueError, "not an allowed value"):
            capabilities.build_compatible_call("http://fixture", metadata, (), dict(request, instruct="shouting"))
        # A required generated Dropdown with no value is still refused.
        def required(description, sample_text, instruct):
            raise AssertionError("schema generation must not call the handler")
        with gr.Blocks(analytics_enabled=False) as demo:
            gr.Button("Preview").click(required, [gr.Textbox(), gr.Textbox(), gr.Dropdown(["neutral", "warm"], value=None)],
                                       gr.File(), api_name="voice_design")
        entries = demo.get_api_info()["named_endpoints"]["/voice_design"]["parameters"]
        self.assertFalse(entries[-1]["parameter_has_default"])
        metadata = schema(design_endpoint="/voice_design", design_entries=entries)
        design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertEqual(["instruct"], design["missing"])
        with self.assertRaises(ValueError):
            capabilities.build_compatible_call("http://fixture", metadata, (), dict(request))

    def test_unusable_design_aliases_keep_optional_fields_out_of_required(self):
        base = design_parameters(include_optional=False)
        optional = [parameter("seed", "int", default=-1, use_default=True),
                    parameter("instruct", "str", default="", use_default=True)]
        metadata = schema()
        metadata["named_endpoints"]["/generate_voice_design"] = {"parameters": base + optional + [parameter("mode_hint", "str")]}
        metadata["named_endpoints"]["/voice_design"] = {"parameters": base + optional + [parameter("voice_backend", "str")]}
        design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertEqual(["seed", "instruct"], design["optional_parameters"])
        self.assertEqual(["description", "sample_text"], [name for name in design["parameters"] if name not in design["optional_parameters"]])
        # A field required by one alias is not listed as optional.
        metadata["named_endpoints"]["/voice_design"] = {"parameters": base + [parameter("seed", "int"), optional[1], parameter("voice_backend", "str")]}
        design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual(["instruct"], design["optional_parameters"])
        single = schema(design_endpoint="/voice_design", design_entries=base + optional + [parameter("mode_hint", "str")])
        design = capabilities.build_capability_report("http://fixture", single)["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertEqual(["seed", "instruct"], design["optional_parameters"])

    def test_design_preview_language_is_resolved_from_the_dispatch_schema_only(self):
        def metadata(language_entry):
            entries = design_parameters(include_optional=False) + ([language_entry] if language_entry else [])
            return schema(design_endpoint="/voice_design", design_entries=entries)

        def build(meta, requested, hint):
            call = capabilities.design_preview_kwargs("warm narrator", "Synthetic line.")
            _args, kwargs, effective = capabilities.build_design_preview_call(
                "http://fixture", meta, call, language=requested, language_hint=hint)
            return kwargs.get("language", "<omitted>"), effective
        dropdown = metadata(parameter("language", "str", default="Auto", use_default=True, enum=["Auto", "Spanish"]))
        # The design row no longer carries language detail: the worker reads it at dispatch.
        self.assertNotIn("language", capabilities.build_capability_report("http://fixture", dropdown)["operations"]["design"])
        # The selected default is sent explicitly, so the record and the call agree.
        self.assertEqual(("Auto", "Auto"), build(dropdown, None, "English"))
        self.assertEqual(("Spanish", "Spanish"), build(dropdown, "", "Spanish"))
        self.assertEqual(("Spanish", "Spanish"), build(dropdown, "Spanish", "English"))
        with self.assertRaises(capabilities.DesignLanguageError) as raised:
            build(dropdown, "English", "Spanish")
        self.assertEqual(("English", ["Auto", "Spanish"], True),
                         (raised.exception.language, raised.exception.choices, raised.exception.declared))
        required = metadata(parameter("language", "str", enum=["Auto", "Spanish"]))
        with self.assertRaises(capabilities.DesignLanguageError) as raised:
            build(required, None, "English")
        self.assertEqual("English", raised.exception.language)
        with self.assertRaises(capabilities.DesignLanguageError) as raised:
            build(required, None, None)
        self.assertIsNone(raised.exception.language)
        # An unset value submitted for a required field records no language.
        unset = metadata(parameter("language", "str", enum=["", "Spanish"]))
        self.assertEqual(("", None), build(unset, None, "English"))
        free = metadata(parameter("language", "str"))
        self.assertEqual(("English", "English"), build(free, None, "English"))
        # A null default is omitted and recorded as absent.
        null_default = metadata(parameter("language", "str", default=None, use_default=True, enum=["Auto", "Spanish"]))
        self.assertEqual(("<omitted>", None), build(null_default, None, "English"))
        # No language field: nothing is sent and nothing is recorded, not the hint.
        undeclared = metadata(None)
        self.assertEqual(("<omitted>", None), build(undeclared, None, "English"))
        with self.assertRaises(capabilities.DesignLanguageError) as raised:
            build(undeclared, "Spanish", "English")
        self.assertEqual(("Spanish", [], False),
                         (raised.exception.language, raised.exception.choices, raised.exception.declared))
        # No character cap here: the worker checks the encoded response it would write.
        long_value = "L" * 257
        self.assertEqual((long_value, long_value), build(metadata(parameter("language", "str")), long_value, None))

    def test_design_row_does_not_claim_per_line_instruct(self):
        metadata = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual("supported", design["status"])
        self.assertIn("instruct", design["parameters"])
        self.assertFalse(design["features"]["per_line_instruct"])
        self.assertTrue(design["features"]["design_preview"])

class Round5MainParityTests(unittest.TestCase):
    """#3029 round 5: custom and clone follow main's code; design never changes them."""

    REFERENCE = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
    CUSTOM_CALL = {"api_name": "/generate_custom_voice", "text": "Synthetic line.", "language": "English",
                   "speaker": "Riley", "instruct": "Quiet.", "model_size": "1.7B", "seed": 0}

    def clone_args(self):
        return (self.REFERENCE, "reference", "target", "English", False, "1.7B", 200, 0, 3)

    def test_model_free_sibling_alias_keeps_main_custom_and_clone_selection(self):
        custom_free = [item for item in custom_parameters() if item["parameter_name"] != "model_size"]
        clone_free = clone_parameters(omit_model=True)
        for toggled in (False, True):
            with self.subTest(operation="custom", toggled=toggled):
                metadata = schema(custom_entries=custom_free if toggled else custom_parameters())
                metadata["named_endpoints"]["/custom_voice"] = {"parameters": custom_parameters() if toggled else custom_free}
                endpoint = "/custom_voice" if toggled else "/generate_custom_voice"
                report = capabilities.build_capability_report("http://fixture", metadata)["operations"]["custom"]
                self.assertEqual(("supported", endpoint, []), (report["status"], report["endpoint"], report["missing"]))
                self.assertEqual(((), dict(self.CUSTOM_CALL, api_name=endpoint)),
                                 capabilities.build_compatible_call("http://fixture", metadata, (), dict(self.CUSTOM_CALL)))
            with self.subTest(operation="clone", toggled=toggled):
                metadata = schema(clone_entries=clone_free if toggled else clone_parameters(),
                                  design_endpoint="/voice_design", design_entries=design_parameters())
                metadata["named_endpoints"]["/voice_clone"] = {"parameters": clone_parameters() if toggled else clone_free}
                endpoint = "/voice_clone" if toggled else "/generate_voice_clone"
                report = capabilities.build_capability_report("http://fixture", metadata)["operations"]["clone"]
                self.assertEqual(("supported", endpoint, []), (report["status"], report["endpoint"], report["missing"]))
                self.assertEqual((self.clone_args(), {"api_name": endpoint}), capabilities.build_compatible_call(
                    "http://fixture", metadata, self.clone_args(), {"api_name": "/generate_voice_clone"}))

    def test_over_limit_design_alias_is_design_only_unavailable(self):
        oversized = design_parameters() + [parameter("provider_option_%d" % index, "str", default="", use_default=True)
                                           for index in range(capabilities.MAX_PARAMETER_COUNT)]
        metadata = schema(design_endpoint="/voice_design", design_entries=oversized)
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertEqual("supported", report["operations"]["clone"]["status"])
        design = report["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertEqual("External TTS design endpoint exceeds the inspection limit (32 parameters).", design["error"])
        self.assertNotIn("alias_conflict", design)
        self.assertFalse(report["operations"]["custom"]["features"]["design_preview"])
        self.assertEqual(((), self.CUSTOM_CALL),
                         capabilities.build_compatible_call("http://fixture", metadata, (), dict(self.CUSTOM_CALL)))
        with self.assertRaisesRegex(ValueError, "32 parameters"):
            capabilities.build_compatible_call("http://fixture", metadata, (), {
                "api_name": "/voice_design", "description": "Synthetic narrator", "sample_text": "Synthetic line."})
        # A capped design alias beside a usable one leaves the usable one selected.
        metadata["named_endpoints"]["/generate_voice_design"] = {"parameters": design_parameters()}
        sibling = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual(("supported", "/generate_voice_design"), (sibling["status"], sibling["endpoint"]))

    def test_oversized_design_diagnostics_never_turn_main_rows_unknown(self):
        long_names = ["required_provider_field_%02d_" % index + "x" * 400 for index in range(30)]
        metadata = schema()
        for alias, prefix in (("/voice_design", "a"), ("/generate_voice_design", "b")):
            metadata["named_endpoints"][alias] = {"parameters": design_parameters() + [
                parameter(prefix + name, "str") for name in long_names[:capabilities.MAX_PARAMETER_COUNT - 5]]}
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertLessEqual(capabilities.get_protocol_response_bytes({"capabilities": report}),
                             capabilities.MAX_PROTOCOL_RESPONSE_BYTES)
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertEqual("supported", report["operations"]["clone"]["status"])
        # A compact row keeps the declared aliases and names the report size limit.
        self.assertEqual({"status": "unsupported", "endpoint": None, "adapter": capabilities.ADAPTER_VERSION,
                          "parameters": [], "missing": [], "optional_parameters": [],
                          "features": {"design_preview": False, "per_line_instruct": False, "speaker_name": False},
                          "error": "%s Declared aliases: /generate_voice_design, /voice_design." % SIZE_ERROR_TEXT,
                          "declared_aliases": ["/generate_voice_design", "/voice_design"],
                          "reason": "report_size_limited"},
                         report["operations"]["design"])
        self.assertNotIn("32 parameters", report["operations"]["design"]["error"])
        self.assertEqual(SIZE_ERROR_TEXT, capabilities.DESIGN_REPORT_SIZE_ERROR)
        self.assertTrue(capabilities.is_design_report_size_limited(report["operations"]["design"]))
        for other in ({**report["operations"]["design"], "declared_aliases": []},
                      {key: value for key, value in report["operations"]["design"].items() if key != "reason"},
                      {**report["operations"]["design"], "status": "unknown"},
                      {**report["operations"]["design"], "error": capabilities.DESIGN_LIMIT_ERROR}, None):
            self.assertFalse(capabilities.is_design_report_size_limited(other))
        self.assertEqual(["design", "ensemble"], report["unsupported_operations"])

    def test_oversized_report_without_a_design_alias_keeps_the_hidden_design_row(self):
        # Long new clone fields overflow the report; no design alias is declared.
        long_clone = clone_parameters() + [parameter("speaker", "str", default="", use_default=True)]
        metadata = schema(clone_entries=long_clone)
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual(None, report["operations"]["design"]["endpoint"])
        self.assertNotIn("declared_aliases", report["operations"]["design"])
        with patch.object(capabilities, "MAX_PROTOCOL_RESPONSE_BYTES",
                          capabilities.get_protocol_response_bytes({"capabilities": report}) - 1):
            limited = capabilities.build_capability_report("http://fixture", metadata)
        # Without a design alias there is nothing to keep: main's v1 report is returned.
        self.assertEqual(capabilities._build_main_capability_report("http://fixture", metadata)[0], limited)

    def test_capability_report_keeps_compact_design_row_at_exact_16384_written_bytes(self):
        import tempfile
        from utils import atomic_json_write

        def make_metadata(pad_len):
            design_entries = design_parameters() + [
                parameter("required_design_field_%02d_" % index + "x" * 600, "str")
                for index in range(25)
            ]
            return schema(
                clone_entries=clone_parameters() + [parameter("p" * pad_len, "str")],
                design_endpoint="/voice_design",
                design_entries=design_entries,
            )

        def written_bytes(report):
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "response.json")
                atomic_json_write({"version": capabilities.PROTOCOL_VERSION, "id": "0" * 32, "capabilities": report},
                                  path, allow_nonatomic_fallback=False)
                return os.path.getsize(path)

        self.assertEqual(16384, capabilities.MAX_PROTOCOL_RESPONSE_BYTES)
        base_metadata = make_metadata(1)
        base_report = capabilities.build_capability_report("http://fixture", base_metadata)
        self.assertTrue(capabilities.is_design_report_size_limited(base_report["operations"]["design"]))
        pad_len = 1 + (capabilities.MAX_PROTOCOL_RESPONSE_BYTES - written_bytes(base_report))
        exact_metadata = make_metadata(pad_len)
        # Check the uncompacted extended report exceeds the limit so the second check decides.
        main_exact, _ = capabilities._build_main_capability_report("http://fixture", exact_metadata)
        design_row, _ = capabilities._design_analyze_operation(capabilities._design_endpoints(exact_metadata))
        uncompacted_design = {"fingerprint": main_exact["fingerprint"], "operations": {**main_exact["operations"], "design": design_row}}
        self.assertGreater(written_bytes(uncompacted_design), capabilities.MAX_PROTOCOL_RESPONSE_BYTES)
        exact_report = capabilities.build_capability_report("http://fixture", exact_metadata)
        self.assertEqual(16384, written_bytes(exact_report))
        self.assertTrue(capabilities.is_design_report_size_limited(exact_report["operations"]["design"]))
        self.assertNotEqual(main_exact, exact_report)
        # One byte over the limit falls back to main's report.
        over_metadata = make_metadata(pad_len + 1)
        main_over = capabilities._build_main_capability_report("http://fixture", over_metadata)[0]
        over_report = capabilities.build_capability_report("http://fixture", over_metadata)
        self.assertEqual(main_over, over_report)
        self.assertNotIn("design", over_report["operations"])
        # Confirm the compact version of the over-limit report really is 16,385 written bytes.
        over_compact = json.loads(json.dumps(exact_report))
        over_compact["operations"]["clone"]["missing"] = ["p" * (pad_len + 1)]
        self.assertEqual(16385, written_bytes(over_compact))

    def test_design_dispatch_row_follows_the_design_schema_alone(self):
        url = "http://fixture"
        supported = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        self.assertEqual(capabilities.build_capability_report(url, supported)["operations"]["design"],
                         capabilities.build_design_dispatch_report(url, supported))
        # Custom diagnostics too large for the display report do not hide a usable design endpoint.
        crowded = schema(custom_entries=custom_parameters() + [parameter("required_option_%02d_" % index + "x" * 700, "str")
                                                               for index in range(24)],
                         design_endpoint="/voice_design", design_entries=design_parameters())
        self.assertNotIn("design", capabilities.build_capability_report(url, crowded)["operations"])
        row = capabilities.build_design_dispatch_report(url, crowded)
        self.assertEqual(("supported", "/voice_design", True), (row["status"], row["endpoint"], row["features"]["design_preview"]))
        # A v1 schema has no design endpoint; a malformed schema is unknown.
        absent = capabilities.build_design_dispatch_report(url, schema())
        self.assertEqual(("unsupported", None), (absent["status"], absent["endpoint"]))
        self.assertNotIn("declared_aliases", absent)
        self.assertEqual("unknown", capabilities.build_design_dispatch_report(url, {"named_endpoints": {"/generate_custom_voice": None}})["status"])
        # Only a design row too large on its own becomes the compact keyed row.
        oversized = schema(design_endpoint="/voice_design", design_entries=design_parameters() + [
            parameter("required_provider_field_%02d_" % index + "x" * 600, "str") for index in range(27)])
        limited = capabilities.build_design_dispatch_report(url, oversized)
        self.assertTrue(capabilities.is_design_report_size_limited(limited))
        self.assertLessEqual(capabilities.get_protocol_response_bytes({"design": limited}), capabilities.MAX_PROTOCOL_RESPONSE_BYTES)
        whole = capabilities._design_analyze_operation(capabilities._design_endpoints(oversized))[0]
        self.assertGreater(capabilities.get_protocol_response_bytes({"design": whole}), capabilities.MAX_PROTOCOL_RESPONSE_BYTES)

    def test_protocol_size_counts_the_document_the_worker_writes(self):
        import tempfile
        from utils import atomic_json_write
        for document in ({"version": 1, "id": "0" * 32, "capabilities": {"rows": [{"name": "x" * 40}] * 5}},
                         {"choices": ["\x01" * 10, "\U0001F600" * 10, "caf\u00e9"], "nested": {"empty": [], "flag": True}}):
            with self.subTest(keys=sorted(document)), tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "response.json")
                atomic_json_write(document, path, allow_nonatomic_fallback=False)
                self.assertEqual(os.path.getsize(path), capabilities.get_protocol_document_bytes(document))
        # Windows text streams write CRLF, one more byte for each line break.
        document = {"rows": [1, 2], "name": "line\nbreak"}
        lines = json.dumps(document, indent=2).count("\n")
        with patch.object(capabilities.os, "linesep", "\n"):
            unix = capabilities.get_protocol_document_bytes(document)
        with patch.object(capabilities.os, "linesep", "\r\n"):
            self.assertEqual(unix + lines, capabilities.get_protocol_document_bytes(document))
        fields = {"audio": "audio.wav", "language": "Auto"}
        self.assertEqual(capabilities.get_protocol_document_bytes({"version": 1, "id": "f" * 32, **fields}),
                         capabilities.get_protocol_response_bytes(fields))

    def test_two_unusable_design_aliases_are_not_an_alias_conflict(self):
        metadata = schema(design_endpoint="/voice_design",
                          design_entries=design_parameters() + [parameter("unknown_required", "str")])
        metadata["named_endpoints"]["/generate_voice_design"] = {
            "parameters": design_parameters() + [parameter("another_required", "str")]}
        design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
        self.assertEqual("unsupported", design["status"])
        self.assertNotIn("alias_conflict", design)
        self.assertNotIn("ambiguous", design["error"])
        self.assertIn("/voice_design: External TTS endpoint is missing required parameters", design["error"])
        self.assertIn("/generate_voice_design: External TTS endpoint is missing required parameters", design["error"])
        self.assertEqual({"unknown_required", "another_required"}, set(design["missing"]))
        # Control: two usable aliases are the conflict.
        usable = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        usable["named_endpoints"]["/generate_voice_design"] = {"parameters": design_parameters()}
        self.assertTrue(capabilities.build_capability_report("http://fixture", usable)["operations"]["design"]["alias_conflict"])

    def test_preview_submission_rule_is_shared_by_inspection_and_call(self):
        unconstrained = [item for item in design_parameters() if item["parameter_name"] != "instruct"]
        kwargs = capabilities.design_preview_kwargs("Synthetic narrator", "Synthetic line.", language="", instruct="")
        self.assertEqual({"api_name": "/generate_voice_design", "description": "Synthetic narrator",
                          "sample_text": "Synthetic line.", "seed": -1}, kwargs)
        cases = (
            ("provider-default", parameter("instruct", "str", default="neutral", use_default=True, enum=["neutral", "bright"]), "supported", "neutral"),
            ("required-free-text", parameter("instruct", "str"), "supported", ""),
            ("required-choices", parameter("instruct", "str", enum=["neutral", "bright"]), "unsupported", None),
            ("undeclared", None, "supported", None),
        )
        for name, entry, status, sent in cases:
            with self.subTest(name=name):
                metadata = schema(design_endpoint="/voice_design",
                                  design_entries=unconstrained + ([entry] if entry else []))
                design = capabilities.build_capability_report("http://fixture", metadata)["operations"]["design"]
                self.assertEqual(status, design["status"], design)
                if status == "unsupported":
                    self.assertEqual(["instruct"], design["missing"])
                    with self.assertRaisesRegex(ValueError, "does not supply: instruct"):
                        capabilities.build_compatible_call("http://fixture", metadata, (), dict(kwargs))
                    continue
                _, call = capabilities.build_compatible_call("http://fixture", metadata, (), dict(kwargs))
                if sent is None:
                    self.assertNotIn("instruct", call)
                else:
                    self.assertEqual(sent, call["instruct"])
        explicit = schema(design_endpoint="/voice_design", design_entries=unconstrained + [cases[0][1]])
        with self.assertRaisesRegex(ValueError, "not an allowed value"):
            capabilities.build_compatible_call("http://fixture", explicit, (), dict(kwargs, instruct="loud"))
        self.assertEqual("bright", capabilities.build_compatible_call(
            "http://fixture", explicit, (), dict(kwargs, instruct="bright"))[1]["instruct"])

    def test_gradio_optional_clone_fields_send_only_text_delivery_through_real_clone_dispatch(self):
        import threading
        import tempfile
        from pathlib import Path
        import gradio as gr
        import gradio_client
        import tts
        from tests.test_external_design_preview import RealWorkerClient, WorkerSdk, _tone

        def blocks(extra_name, component):
            namespace = {}
            exec("def generate_voice_clone(ref_audio, ref_text, text, language, use_xvector_only, model_size, "
                 "max_chunk_chars, chunk_gap, seed, %s=None):\n    raise AssertionError('not called')\n" % extra_name,
                 namespace)
            generate_voice_clone = namespace["generate_voice_clone"]
            with gr.Blocks(analytics_enabled=False) as demo:
                reference = gr.Audio(type="filepath")
                ref_text, text, language = [gr.Textbox() for _ in range(3)]
                gr.Button("Clone").click(generate_voice_clone, [
                    reference, ref_text, text, language, gr.Checkbox(), gr.Dropdown(["1.7B"], value="1.7B"),
                    gr.Number(), gr.Number(), gr.Number(value=-1, precision=0), component()], gr.File(),
                    api_name="generate_voice_clone")
            return demo.get_api_info()

        class CloneEngine:
            _language = "English"
            def __init__(self, client):
                self.client = client
            def _external_endpoint(self, url=None):
                return self.client, threading.Lock()
            def _save_external_prediction(self, prediction, output, cancelled, text):
                with prediction:
                    return Path(prediction[0]).is_file()

        # The last item is the delivery the call adds: non-empty text fields
        # only. The line has no instruct, so the server's null default applies.
        cases = (("instruct-null", "instruct", lambda: gr.Textbox(), None, {}),
                 ("speaker-int", "speaker", lambda: gr.Number(value=7, precision=0), 7, {}),
                 ("speaker-string", "speaker", lambda: gr.Textbox(value="server default"), "server default",
                  {"speaker": "Riley"}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference.wav"
            reference.write_bytes(b"synthetic reference bytes")
            audio = _tone(root / "provider.wav", rate=24000, frames=240)
            for name, extra_name, component, default, delivery in cases:
                with self.subTest(name=name):
                    metadata = blocks(extra_name, component)
                    declared = metadata["named_endpoints"]["/generate_voice_clone"]["parameters"][-1]
                    self.assertEqual((extra_name, True, default), (declared["parameter_name"],
                                     declared["parameter_has_default"], declared["parameter_default"]))
                    sdk = WorkerSdk(metadata=metadata, audio_path=audio)
                    engine = CloneEngine(RealWorkerClient(sdk, root / ("transport-" + name)))
                    with patch.object(gradio_client, "handle_file", lambda path: {
                            "path": path, "meta": {"_type": "gradio.FileData"}}):
                        self.assertTrue(tts.TTSEngine._external_generate_clone(
                            engine, "Synthetic clone line.", "Riley",
                            {"Riley": {"ref_audio": str(reference), "ref_text": "Reference line."}},
                            str(root / (name + ".wav"))))
                    self.assertEqual(1, len(sdk.calls))
                    args, kwargs = sdk.calls[0]
                    self.assertEqual((), args)
                    self.assertTrue(kwargs.pop("ref_audio")["path"].endswith("reference.wav"))
                    # Main's keyword call plus the accepted delivery field; Gradio fills the rest.
                    self.assertEqual({"api_name": "/generate_voice_clone", "ref_text": "Reference line.",
                                      "text": "Synthetic clone line.", "language": "English",
                                      "use_xvector_only": False, "model_size": "1.7B", "max_chunk_chars": 200,
                                      "chunk_gap": 0, "seed": -1, **delivery}, kwargs)

    def test_gradio_clone_delivery_defaults_work_with_construct_args(self):
        import threading
        import tempfile
        from pathlib import Path
        import gradio as gr
        import gradio_client
        from gradio_client.utils import construct_args
        import tts
        from tests.test_external_design_preview import RealWorkerClient, WorkerSdk, _tone

        def clone_no_default(ref_audio, ref_text, text, language, use_xvector_only, model_size,
                             max_chunk_chars, chunk_gap, seed, instruct):
            return None

        def clone_with_default(ref_audio, ref_text, text, language, use_xvector_only, model_size,
                               max_chunk_chars, chunk_gap, seed, instruct="neutral"):
            return None

        def clone_multi_no_default(ref_audio, ref_text, text, language, use_xvector_only, model_size,
                                   max_chunk_chars, chunk_gap, seed, speaker, instruct, character_style,
                                   note="server-note"):
            return None

        def clone_alias_no_default(ref_audio, ref_text, text, language, use_xvector_only, model_size,
                                   max_chunk_chars, chunk_gap, seed, instruct_text):
            return None

        def build_blocks(handler, extra_factories):
            with gr.Blocks(analytics_enabled=False) as demo:
                inputs = [
                    gr.File(), gr.Textbox(), gr.Textbox(), gr.Textbox(), gr.Checkbox(),
                    gr.Textbox(), gr.Number(), gr.Number(), gr.Number(),
                    *(factory() for factory in extra_factories),
                ]
                gr.Button("Clone").click(handler, inputs, gr.File(), api_name="generate_voice_clone")
            meta = demo.get_api_info()
            return meta, meta["named_endpoints"]["/generate_voice_clone"]["parameters"], inputs

        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)

        meta_no_def, params_no_def, inputs_no_def = build_blocks(clone_no_default, [gr.Textbox])
        self.assertFalse(params_no_def[-1]["parameter_has_default"])
        for submitted, expected in (({}, ""), ({"instruct": ""}, ""), ({"instruct": "Whispering."}, "Whispering.")):
            with self.subTest(case="no-default", submitted=submitted):
                args, kwargs = capabilities.build_compatible_call(
                    "http://fixture", meta_no_def, legacy_args, {"api_name": "/generate_voice_clone", **submitted})
                self.assertEqual(expected, kwargs["instruct"])
                assembled = construct_args(params_no_def, args, {k: v for k, v in kwargs.items() if k != "api_name"})
                self.assertEqual(expected, inputs_no_def[-1].preprocess(assembled[-1]))

        meta_def, params_def, inputs_def = build_blocks(clone_with_default, [lambda: gr.Textbox(value="neutral")])
        self.assertTrue(params_def[-1]["parameter_has_default"])
        for submitted, expected_key_present, expected_value in (
            ({}, False, "neutral"),
            ({"instruct": ""}, False, "neutral"),
            ({"instruct": "Urgent."}, True, "Urgent."),
        ):
            with self.subTest(case="with-default", submitted=submitted):
                args, kwargs = capabilities.build_compatible_call(
                    "http://fixture", meta_def, legacy_args, {"api_name": "/generate_voice_clone", **submitted})
                self.assertEqual(expected_key_present, "instruct" in kwargs)
                assembled = construct_args(params_def, args, {k: v for k, v in kwargs.items() if k != "api_name"})
                self.assertEqual(expected_value, inputs_def[-1].preprocess(assembled[-1]))

        meta_multi, params_multi, inputs_multi = build_blocks(
            clone_multi_no_default,
            [gr.Textbox, gr.Textbox, gr.Textbox, lambda: gr.Textbox(value="server-note")])
        args, kwargs = capabilities.build_compatible_call(
            "http://fixture", meta_multi, legacy_args, {"api_name": "/generate_voice_clone", "speaker": "Riley", "instruct": ""})
        self.assertEqual("Riley", kwargs["speaker"])
        self.assertEqual("", kwargs["instruct"])
        self.assertEqual("", kwargs["character_style"])
        self.assertNotIn("note", kwargs)
        assembled = construct_args(params_multi, args, {k: v for k, v in kwargs.items() if k != "api_name"})
        self.assertEqual(["Riley", "", "", "server-note"],
                         [comp.preprocess(val) for comp, val in zip(inputs_multi[-4:], assembled[-4:], strict=True)])

        meta_alias, params_alias, inputs_alias = build_blocks(clone_alias_no_default, [gr.Textbox])
        for submitted, expected in (({}, ""), ({"instruct": ""}, ""), ({"instruct": "Softly."}, "Softly.")):
            with self.subTest(case="alias-no-default", submitted=submitted):
                args, kwargs = capabilities.build_compatible_call(
                    "http://fixture", meta_alias, legacy_args, {"api_name": "/generate_voice_clone", **submitted})
                self.assertEqual(expected, kwargs["instruct_text"])
                self.assertNotIn("instruct", kwargs)
                assembled = construct_args(params_alias, args, {k: v for k, v in kwargs.items() if k != "api_name"})
                self.assertEqual(expected, inputs_alias[-1].preprocess(assembled[-1]))

        # Nullable str | None without default also sends "" when empty.
        nullable_meta = schema(clone_entries=clone_parameters() + [{
            "parameter_name": "instruct",
            "python_type": {"type": "str | None"},
            "type": {"type": "string"},
            "parameter_has_default": False,
        }])
        _, nullable_empty = capabilities.build_compatible_call(
            "http://fixture", nullable_meta, legacy_args, {"api_name": "/generate_voice_clone", "instruct": ""})
        _, nullable_set = capabilities.build_compatible_call(
            "http://fixture", nullable_meta, legacy_args, {"api_name": "/generate_voice_clone", "instruct": "Calmly."})
        self.assertEqual("", nullable_empty["instruct"])
        self.assertEqual("Calmly.", nullable_set["instruct"])

        # Drive the real _external_generate_clone path through construct_args on a no-default Gradio endpoint.
        class ValidatingSdk(WorkerSdk):
            def __init__(self, metadata, entries, inputs, audio_path):
                super().__init__(metadata=metadata, audio_path=audio_path)
                self.entries = entries
                self.inputs = inputs
                self.received = []

            def predict(self, *call_args, **call_kwargs):
                super().predict(*call_args, **call_kwargs)
                assembled = construct_args(self.entries, call_args,
                                           {k: v for k, v in call_kwargs.items() if k != "api_name"})
                # Gradio's HTTP layer converts FileData JSON dicts before preprocess;
                # validate the FileData envelope and preprocess every non-file input.
                assert assembled[0]["meta"]["_type"] == "gradio.FileData", assembled[0]
                self.received.append([assembled[0], *[
                    comp.preprocess(val) for comp, val in zip(self.inputs[1:], assembled[1:], strict=True)
                ]])
                return str(self.audio_path)

        class CloneEngine:
            _language = "English"
            def __init__(self, client):
                self.client = client
            def _external_endpoint(self, url=None):
                return self.client, threading.Lock()
            def _save_external_prediction(self, prediction, output, cancelled, text):
                with prediction:
                    return Path(prediction[0]).is_file()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_wav = root / "reference.wav"
            ref_wav.write_bytes(b"synthetic reference bytes")
            audio = _tone(root / "provider.wav", rate=24000, frames=240)
            sdk = ValidatingSdk(meta_no_def, params_no_def, inputs_no_def, audio)
            engine = CloneEngine(RealWorkerClient(sdk, root / "no-default-dispatch"))
            with patch.object(gradio_client, "handle_file", lambda path: {
                    "path": path, "meta": {"_type": "gradio.FileData"}}):
                self.assertTrue(tts.TTSEngine._external_generate_clone(
                    engine, "Synthetic clone line.", "Riley",
                    {"Riley": {"ref_audio": str(ref_wav), "ref_text": "Reference line."}},
                    str(root / "out.wav")))
            self.assertEqual(1, len(sdk.received))
            self.assertEqual("", sdk.received[0][-1])


class CompatibleCallTests(unittest.TestCase):
    def test_schema_file_type_and_choice_labels_preserve_semantics(self):
        entries = clone_parameters()
        entries[0]['type'] = {'type': 'string'}
        report = capabilities.build_capability_report('http://fixture', schema(clone_entries=entries))
        self.assertEqual('supported', report['operations']['clone']['status'])
        custom = custom_parameters()
        custom[2]['choices'] = [['Friendly label', 'Ryan']]
        values = {'text': 'hello', 'language': 'English', 'speaker': 'Ryan', 'instruct': '', 'model_size': '1.7B', 'seed': 0, 'api_name': '/generate_custom_voice'}
        self.assertEqual('Ryan', capabilities.build_compatible_call('http://fixture', schema(custom_entries=custom), (), values)[1]['speaker'])

    def test_model_id_short_enum_is_an_explicit_accepted_identifier(self):
        entries = custom_parameters(model_name='model_id')
        entries[4]['type']['enum'] = ['1.7B']
        values = {'text': 'hello', 'language': 'English', 'speaker': 'Ryan', 'instruct': '', 'model_size': '1.7B', 'seed': 0, 'api_name': '/generate_custom_voice'}
        self.assertEqual('1.7B', capabilities.build_compatible_call('http://fixture', schema(custom_entries=entries), (), values)[1]['model_id'])

    def test_missing_remote_default_or_falsy_parameter_list_is_unknown(self):
        for malformed in (False, 0, '', {}):
            metadata = schema()
            metadata['named_endpoints']['/generate_custom_voice']['parameters'] = malformed
            self.assertEqual('unknown', capabilities.build_capability_report('http://fixture', metadata)['operations']['custom']['status'])
        entries = custom_parameters(seed_default=True)
        entries[-1].pop('parameter_default')
        self.assertEqual('unknown', capabilities.build_capability_report('http://fixture', schema(custom_entries=entries))['operations']['custom']['status'])

    def test_remote_audio_default_cannot_choose_an_upload(self):
        entries = clone_parameters()
        entries[0].update(parameter_has_default=True, parameter_default={'path': 'server-chosen.wav', 'meta': {'_type': 'gradio.FileData'}})
        values = {'ref_text': 'reference', 'text': 'target', 'language': 'English', 'use_xvector_only': False, 'model_size': '1.7B', 'max_chunk_chars': 200, 'chunk_gap': 0, 'seed': 0, 'api_name': '/generate_voice_clone'}
        with self.assertRaisesRegex(ValueError, 'missing'):
            capabilities.build_compatible_call('http://fixture', schema(clone_entries=entries), (), values)

    def test_unowned_audio_none_and_nonfinite_values_refuse(self):
        custom = custom_parameters()
        custom[3].update(parameter_has_default=True, parameter_default='Calm')
        custom[-1]['python_type']['type'] = 'int | float'
        custom[-1]['type'] = {'type': 'number'}
        values = {'text': 'hello', 'language': 'English', 'speaker': 'Ryan', 'instruct': '', 'model_size': '1.7B', 'seed': 0, 'api_name': '/generate_custom_voice'}
        for changed in ({'instruct': None}, {'seed': float('nan')}, {'seed': float('inf')}):
            with self.assertRaises(ValueError):
                capabilities.build_compatible_call('http://fixture', schema(custom_entries=custom), (), dict(values, **changed))
        for audio in ('unowned.wav', {'path': 'unowned.wav'}, {'path': 'https://invalid.example/reference.wav', 'meta': {'_type': 'gradio.FileData'}}):
            with self.assertRaises(ValueError):
                capabilities.build_compatible_call('http://fixture', schema(), (audio, 'reference', 'target', 'English', False, '1.7B', 200, 0, 0), {'api_name': '/generate_voice_clone'})

    def test_endpoint_alias_selected_from_actual_server_schema(self):
        call_args, call_kwargs = capabilities.build_compatible_call("http://fixture", schema(custom_endpoint="/custom_voice"), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 0, "api_name": "/generate_custom_voice"})
        self.assertEqual((), call_args)
        self.assertEqual("/custom_voice", call_kwargs["api_name"])
        self.assertEqual(0, call_kwargs["seed"])

    def test_number_union_and_json_schema_enum_preserve_requested_values(self):
        entries = custom_parameters(speaker_enum=["Ryan"])
        entries[-1]["python_type"]["type"] = "int | float"
        entries[-1]["type"] = {"type": "number"}
        values = {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 0, "api_name": "/generate_custom_voice"}
        self.assertEqual(0, capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), values)[1]["seed"])
        with self.assertRaisesRegex(ValueError, "allowed value"):
            capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), dict(values, speaker="Other"))
        with self.assertRaisesRegex(ValueError, "incompatible type"):
            capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), dict(values, seed=True))

    def test_unknown_callable_name_or_type_is_unknown_not_compatible(self):
        for missing_key in ("parameter_name", "python_type"):
            entries = custom_parameters()
            entries[0].pop(missing_key)
            entries[0]["label"] = "text"
            report = capabilities.build_capability_report("http://fixture", schema(custom_entries=entries))
            self.assertEqual("unknown", report["operations"]["custom"]["status"])

    def test_optional_unknown_fields_are_not_submitted_and_required_ones_refuse(self):
        values = {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 7, "api_name": "/generate_custom_voice"}
        entries = custom_parameters() + [parameter("unrelated", "str", default="server", use_default=True)]
        call = capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), values)
        self.assertNotIn("unrelated", call[1])
        entries[-1]["parameter_has_default"] = False
        with self.assertRaisesRegex(ValueError, "required unknown"):
            capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), values)

    def test_clone_order_follows_schema_and_unnamed_endpoints_do_not_poison_it(self):
        entries = clone_parameters(model_name="model_id")
        entries = entries[-1:] + entries[:-1]
        metadata = schema(clone_endpoint="/voice_clone", clone_entries=entries)
        metadata["unnamed_endpoints"] = {0: {"parameters": []}}
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        call_args, call_kwargs = capabilities.build_compatible_call("http://fixture", metadata, (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3), {"api_name": "/generate_voice_clone"})
        self.assertEqual((3, reference, "reference", "target", "English", False, capabilities.MODEL_IDS["clone"], 200, 0), call_args)
        self.assertEqual({"api_name": "/voice_clone"}, call_kwargs)

    def test_competing_endpoint_or_model_aliases_refuse_ambiguity(self):
        metadata = schema()
        metadata["named_endpoints"]["/custom_voice"] = {"parameters": custom_parameters()}
        self.assertEqual("unsupported", capabilities.build_capability_report("http://fixture", metadata)["operations"]["custom"]["status"])
        metadata = schema(custom_entries=custom_parameters() + [parameter("model_id", "str")])
        self.assertEqual("unsupported", capabilities.build_capability_report("http://fixture", metadata)["operations"]["custom"]["status"])

    def test_exact_custom_payload_uses_canonical_kwargs_and_passes_optional_seed(self):
        entries = custom_parameters(seed_default=True)
        call_args, call_kwargs = capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 7, "api_name": "/custom_voice"})
        self.assertEqual((), call_args)
        self.assertEqual({"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 7, "api_name": "/generate_custom_voice"}, call_kwargs)

    def test_exact_clone_payload_uses_canonical_positional_order(self):
        reference = {"path": "/tmp/reference.wav", "meta": {"_type": "gradio.FileData"}}
        call_args, call_kwargs = capabilities.build_compatible_call("http://fixture", schema(), (reference, "reference words", "target", "English", False, "1.7B", 200, 0, 3), {"api_name": "/generate_voice_clone"})
        self.assertEqual((reference, "reference words", "target", "English", False, "1.7B", 200, 0, 3), call_args)
        self.assertEqual({"api_name": "/generate_voice_clone"}, call_kwargs)

    def test_clone_alias_audio_maps_to_ref_audio_position(self):
        reference = {"path": "/tmp/reference.wav", "meta": {"_type": "gradio.FileData"}}
        call_args, call_kwargs = capabilities.build_compatible_call("http://fixture", schema(clone_entries=clone_parameters(audio_name="audio")), (), {"audio": reference, "ref_text": "reference", "text": "target", "language": "English", "use_xvector_only": True, "model_size": "1.7B", "max_chunk_chars": 10, "chunk_gap": 1, "seed": 2, "api_name": "/voice_clone"})
        self.assertEqual((reference, "reference", "target", "English", True, "1.7B", 10, 1, 2), call_args)
        self.assertEqual("/generate_voice_clone", call_kwargs["api_name"])

    def test_model_id_mapping_for_custom_and_clone_never_passes_size_blindly(self):
        custom_call = capabilities.build_compatible_call("http://fixture", schema(custom_entries=custom_parameters(model_name="model_id")), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 1, "api_name": "/generate_custom_voice"})
        self.assertEqual("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", custom_call[1]["model_id"])
        self.assertNotIn("model_size", custom_call[1])
        reference = {"path": "/tmp/reference.wav", "meta": {"_type": "gradio.FileData"}}
        clone_call = capabilities.build_compatible_call("http://fixture", schema(clone_entries=clone_parameters(model_name="model_id")), (reference, "reference", "target", "English", False, "1.7B", 200, 0, 1), {"api_name": "/generate_voice_clone"})
        self.assertEqual("Qwen/Qwen3-TTS-12Hz-1.7B-Base", clone_call[0][5])

    def test_type_and_enum_mismatch_are_refused_before_predict(self):
        entries = custom_parameters(speaker_enum=["Ryan"])
        with self.assertRaisesRegex(ValueError, "incompatible type"):
            capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": "bad", "api_name": "/generate_custom_voice"})
        with self.assertRaisesRegex(ValueError, "allowed value"):
            capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), {"text": "hello", "language": "English", "speaker": "Other", "instruct": "", "model_size": "1.7B", "seed": 1, "api_name": "/generate_custom_voice"})

    def test_unknown_metadata_and_ambiguous_alias_refuse_compatible_generation(self):
        with self.assertRaisesRegex(ValueError, "malformed"):
            capabilities.build_compatible_call("http://fixture", {"broken": True}, (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 1, "api_name": "/generate_custom_voice"})
        entries = custom_parameters() + [parameter("instruct_text", "str")]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            capabilities.build_compatible_call("http://fixture", schema(custom_entries=entries), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "seed": 1, "api_name": "/generate_custom_voice"})

    def test_ambiguous_submitted_alias_and_missing_semantic_refuse_generation(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            capabilities.build_compatible_call("http://fixture", schema(), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "instruct_text": "", "model_size": "1.7B", "seed": 1, "api_name": "/generate_custom_voice"})
        with self.assertRaisesRegex(ValueError, "missing"):
            capabilities.build_compatible_call("http://fixture", schema(), (), {"text": "hello", "language": "English", "speaker": "Ryan", "instruct": "", "model_size": "1.7B", "api_name": "/generate_custom_voice"})


    def test_design_operation_builds_call_and_omits_undeclared_optionals(self):
        metadata = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        call_args, call_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"api_name": "/generate_voice_design", "description": "warm narrator",
             "sample_text": "Synthetic line.", "language": "English", "seed": 4,
             "instruct": "gently", "model_size": "1.7B"})
        self.assertEqual((), call_args)
        self.assertEqual("/voice_design", call_kwargs["api_name"])
        self.assertEqual("warm narrator", call_kwargs["description"])
        self.assertEqual("Synthetic line.", call_kwargs["sample_text"])
        self.assertEqual("English", call_kwargs["language"])
        self.assertEqual(4, call_kwargs["seed"])
        self.assertEqual("gently", call_kwargs["instruct"])
        self.assertNotIn("model_size", call_kwargs)
        minimal = schema(design_endpoint="/generate_voice_design",
                         design_entries=[parameter("description", "str"), parameter("sample_text", "str")])
        call_args, call_kwargs = capabilities.build_compatible_call(
            "http://fixture", minimal, (),
            {"description": "warm narrator", "sample_text": "Synthetic line.",
             "language": "English", "seed": 4, "instruct": "gently", "model_size": "1.7B"})
        self.assertEqual((), call_args)
        self.assertEqual({"description": "warm narrator", "sample_text": "Synthetic line.", "api_name": "/generate_voice_design"}, call_kwargs)

    def test_clone_delivery_fields_are_sent_only_where_declared(self):
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)
        main_kwargs = {"ref_audio": reference, "ref_text": "reference", "text": "target", "language": "English",
                       "use_xvector_only": False, "model_size": "1.7B", "max_chunk_chars": 200,
                       "chunk_gap": 0, "seed": 3, "api_name": "/generate_voice_clone"}
        for name, entries in (("all", clone_parameters(optional_clone=True)),
                              ("speaker-only", clone_parameters() + [parameter("speaker", "str", default="", use_default=True)])):
            with self.subTest(name=name):
                metadata = schema(clone_entries=entries)
                # Main sends declared extras as Gradio defaults: keyword form, legacy fields only.
                self.assertEqual(((), main_kwargs), capabilities.build_compatible_call(
                    "http://fixture", metadata, legacy_args, {"api_name": "/generate_voice_clone"}))
                sent = {"speaker": "Alice", "instruct": "Whispering.", "character_style": "Calm and low."}
                expected = dict(main_kwargs, **({"speaker": "Alice"} if name == "speaker-only" else sent))
                self.assertEqual(((), expected), capabilities.build_compatible_call(
                    "http://fixture", metadata, legacy_args, dict(sent, api_name="/generate_voice_clone")))
        # A v1 server gets main's positional call whatever delivery is submitted.
        for submitted in ({}, {"speaker": "Alice", "instruct": "Whispering.", "character_style": "Calm and low."}):
            v1_args, v1_kwargs = capabilities.build_compatible_call(
                "http://fixture", schema(), legacy_args, dict(submitted, api_name="/generate_voice_clone"))
            self.assertEqual(legacy_args, v1_args)
            self.assertEqual({"api_name": "/generate_voice_clone"}, v1_kwargs)

    def test_clone_delivery_field_edges(self):
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)
        def optional(name, kind="str", default=""):
            return parameter(name, kind, default=default, use_default=True)
        # An alias repeating an accepted field keeps the server's default.
        metadata = schema(clone_entries=clone_parameters() + [optional("instruct"), optional("instruct_text")])
        kwargs = capabilities.build_compatible_call("http://fixture", metadata, legacy_args,
                                                    {"api_name": "/generate_voice_clone", "instruct": "Softly."})[1]
        self.assertEqual("Softly.", kwargs["instruct"])
        self.assertNotIn("instruct_text", kwargs)
        # A delivery value must be text.
        with self.assertRaisesRegex(ValueError, "incompatible type"):
            capabilities.build_compatible_call("http://fixture", metadata, legacy_args,
                                               {"api_name": "/generate_voice_clone", "instruct": 5})
        # An odd character_style type is not accepted, and never breaks the endpoint.
        odd = schema(clone_entries=clone_parameters() + [optional("instruct"),
                                                         optional("character_style", "list[str]", [])])
        report = capabilities.build_capability_report("http://fixture", odd)["operations"]["clone"]
        self.assertEqual("supported", report["status"])
        self.assertEqual(["instruct"], report["optional_parameters"])
        kwargs = capabilities.build_compatible_call(
            "http://fixture", odd, legacy_args,
            {"api_name": "/generate_voice_clone", "instruct": "Softly.", "character_style": "Dry."})[1]
        self.assertEqual("Softly.", kwargs["instruct"])
        self.assertNotIn("character_style", kwargs)
        self.assertEqual(["character_style"], report["unusable_parameters"])

    def test_empty_clone_delivery_is_omitted_so_the_server_default_applies(self):
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)
        metadata = schema(clone_entries=clone_parameters() + [
            parameter("speaker", "str", default="Default", use_default=True),
            parameter("instruct", "str", default="calm narration", use_default=True),
            parameter("character_style", "str", default="house style", use_default=True)])
        kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, legacy_args,
            {"api_name": "/generate_voice_clone", "speaker": "Riley", "instruct": "", "character_style": ""})[1]
        self.assertEqual("Riley", kwargs["speaker"])
        self.assertNotIn("instruct", kwargs)
        self.assertNotIn("character_style", kwargs)
        self.assertEqual(["speaker", "instruct", "character_style"], capabilities.get_clone_delivery_fields(
            "http://fixture", metadata))

    def test_instruct_text_server_is_reported_and_called_under_its_own_name(self):
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        legacy_args = (reference, "reference", "target", "English", False, "1.7B", 200, 0, 3)
        metadata = schema(clone_entries=clone_parameters() + [
            parameter("instruct_text", "str", default="", use_default=True)])
        report = capabilities.build_capability_report("http://fixture", metadata)["operations"]["clone"]
        self.assertEqual(["instruct"], report["optional_parameters"])
        self.assertTrue(report["features"]["per_line_instruct"])
        self.assertNotIn("unusable_parameters", report)
        self.assertEqual(["instruct"], capabilities.get_clone_delivery_fields("http://fixture", metadata))
        kwargs = capabilities.build_compatible_call("http://fixture", metadata, legacy_args, {
            "api_name": "/generate_voice_clone", "speaker": "Riley", "instruct": "Softly.",
            "character_style": "Dry."})[1]
        self.assertEqual("Softly.", kwargs["instruct_text"])
        for absent in ("instruct", "speaker", "character_style"):
            self.assertNotIn(absent, kwargs)

    def test_setup_report_lists_declared_delivery_fields_aa2_cannot_use(self):
        for name, extra, unusable in (
                ("choices", parameter("instruct", "str", default="calm", use_default=True, enum=["calm", "loud"]),
                 ["instruct"]),
                ("int", parameter("instruct", "int", default=0, use_default=True), ["instruct"]),
                ("list-style", parameter("character_style", "list[str]", default=[], use_default=True),
                 ["character_style"])):
            with self.subTest(name=name):
                metadata = schema(clone_entries=clone_parameters() + [extra])
                clone = capabilities.build_capability_report("http://fixture", metadata)["operations"]["clone"]
                self.assertEqual("supported", clone["status"])
                self.assertEqual([], clone["optional_parameters"])
                self.assertEqual(unusable, clone["unusable_parameters"])
                self.assertFalse(clone["features"]["per_line_instruct"])
                self.assertEqual([], capabilities.get_clone_delivery_fields("http://fixture", metadata))
        # A v1 server keeps main's report exactly.
        self.assertNotIn("unusable_parameters",
                         capabilities.build_capability_report("http://fixture", schema())["operations"]["clone"])
        self.assertEqual([], capabilities.get_clone_delivery_fields("http://fixture", schema()))
        with self.assertRaises(ValueError):
            capabilities.get_clone_delivery_fields("http://fixture", {"named_endpoints": []})

    def test_optional_canonical_design_parameters_are_never_missing(self):
        metadata = schema(design_endpoint="/generate_voice_design",
                          design_entries=design_parameters(include_optional=False))
        report = capabilities.build_capability_report("http://fixture", metadata)
        self.assertEqual("supported", report["operations"]["design"]["status"])
        self.assertEqual([], report["operations"]["design"]["missing"])
        self.assertEqual([], report["operations"]["design"]["optional_parameters"])


    def test_inference_keeps_main_custom_clone_and_uses_design_only_inputs(self):
        metadata = schema(clone_entries=clone_parameters(optional_clone=True),
                          design_endpoint="/voice_design", design_entries=design_parameters())
        reference = {"path": "synthetic.wav", "meta": {"_type": "gradio.FileData"}}
        clone_args, clone_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"ref_audio": reference, "ref_text": "reference", "text": "target",
             "language": "English", "use_xvector_only": False, "model_size": "1.7B",
             "max_chunk_chars": 200, "chunk_gap": 0, "seed": 3})
        self.assertEqual((), clone_args)
        self.assertEqual("/generate_voice_clone", clone_kwargs["api_name"])
        self.assertNotIn("speaker", clone_kwargs)
        design_args, design_kwargs = capabilities.build_compatible_call(
            "http://fixture", metadata, (),
            {"description": "warm narrator", "sample_text": "Synthetic line."})
        self.assertEqual((), design_args)
        self.assertEqual("/voice_design", design_kwargs["api_name"])
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            capabilities.build_compatible_call(
                "http://fixture", metadata, (),
                {"api_name": "/generate_custom_voice", "ref_audio": reference})

    def test_design_endpoint_does_not_change_positional_custom_inference(self):
        positional = ("Synthetic line.", "English", "Riley", "Quiet.", "1.7B", 0)
        expected = ((), {"text": "Synthetic line.", "language": "English", "speaker": "Riley",
                         "instruct": "Quiet.", "model_size": "1.7B", "seed": 0,
                         "api_name": "/generate_custom_voice"})
        # Only custom is usable on these servers, so main infers custom.
        bad_clone = clone_parameters() + [parameter("needed", "str")]
        for name, metadata in (
                ("v1", schema(clone_entries=bad_clone)),
                ("with-design", schema(clone_entries=bad_clone, design_endpoint="/voice_design",
                                       design_entries=design_parameters()))):
            with self.subTest(name=name):
                self.assertEqual(expected, capabilities.build_compatible_call("http://fixture", metadata, positional, {}))

class ClientDispatchTests(unittest.TestCase):
    def test_new_methods_retire_worker_before_request_and_generic_predict_does_not(self):
        client = transport.ExternalTTSClient("http://fixture", timeout=3)
        calls = []
        def dispatch(operation, args, kwargs, retire_worker):
            calls.append((operation, retire_worker))
            if operation == "capabilities":
                return {"capabilities": {"fingerprint": "fixture", "operations": {}, "unsupported_operations": []}}, None
            return {"audio": None}, None
        client._dispatch = dispatch
        client._prediction_from_response = lambda response, directory: ("prediction", response["audio"])
        self.assertEqual("fixture", client.get_capabilities()["fingerprint"])
        self.assertEqual(("prediction", None), client.predict_compatible(text="hello"))
        self.assertEqual(("prediction", None), client.predict(text="hello"))
        self.assertEqual([("capabilities", True), ("compatible_predict", True), ("predict", False)], calls)

    def test_predict_design_dispatches_design_predict_and_returns_the_worker_language(self):
        client = transport.ExternalTTSClient("http://fixture", timeout=3)
        calls = []
        responses = []

        class Prediction(tuple):
            closed = False

            def close(self):
                self.closed = True
        made = []

        def make(response, directory):
            made.append(Prediction(("prediction",)))
            return made[-1]
        def dispatch(operation, args, kwargs, retire_worker):
            calls.append((operation, args, kwargs, retire_worker))
            return responses.pop(0), None
        client._dispatch = dispatch
        client._prediction_from_response = make
        responses.append({"audio": "audio.wav", "language": "Spanish"})
        prediction, language = client.predict_design("warm narrator", "Synthetic line.", language="English",
                                                     language_hint="French", seed=5, instruct="gently")
        self.assertEqual((("prediction",), "Spanish"), (tuple(prediction), language))
        operation, args, kwargs, retire_worker = calls[0]
        self.assertEqual("design_predict", operation)
        self.assertEqual((), args)
        self.assertTrue(retire_worker)
        self.assertEqual({"api_name": "/generate_voice_design", "description": "warm narrator", "sample_text": "Synthetic line.",
                          "language": "English", "language_hint": "French", "seed": 5, "instruct": "gently"}, kwargs)
        responses.append({"audio": "audio.wav"})
        self.assertIsNone(client.predict_design("warm narrator", "Synthetic line.", model_size="medium")[1])
        self.assertEqual("medium", calls[1][2]["model_size"])
        self.assertEqual((None, None), (calls[1][2]["language"], calls[1][2]["language_hint"]))
        # A worker refusal closes the empty prediction and raises the keyed language error.
        for truncated in (False, True):
            responses.append({"audio": None, "design_language_error": {
                "language": "English", "choices": ["Auto"], "declared": True, "truncated": truncated}})
            with self.assertRaises(capabilities.DesignLanguageError) as raised:
                client.predict_design("warm narrator", "Synthetic line.", language="English")
            self.assertEqual(("English", ["Auto"], True, truncated), (
                raised.exception.language, raised.exception.choices, raised.exception.declared, raised.exception.truncated))
            self.assertTrue(made[-1].closed)
        # A language too long for the worker response raises its own keyed error.
        responses.append({"audio": None, "design_language_too_long": True})
        with self.assertRaises(capabilities.DesignLanguageSizeError):
            client.predict_design("warm narrator", "Synthetic line.")
        self.assertTrue(made[-1].closed)
        for bad in ({"audio": None, "design_language_error": {"language": 3, "choices": [], "declared": True, "truncated": False}},
                    {"audio": None, "design_language_error": {"language": None, "choices": [1], "declared": True, "truncated": False}},
                    {"audio": None, "design_language_error": {"language": None, "choices": [], "declared": "yes", "truncated": False}},
                    {"audio": None, "design_language_error": {"language": None, "choices": [], "declared": True}},
                    {"audio": None, "design_language_error": {"language": None, "choices": [], "declared": True, "truncated": "no"}},
                    {"audio": "audio.wav", "language": 7}):
            with self.subTest(bad=bad):
                responses.append(bad)
                with self.assertRaises(ValueError) as raised:
                    client.predict_design("warm narrator", "Synthetic line.")
                self.assertNotIsInstance(raised.exception, capabilities.DesignLanguageError)
                self.assertTrue(made[-1].closed)


if __name__ == "__main__":
    unittest.main()
