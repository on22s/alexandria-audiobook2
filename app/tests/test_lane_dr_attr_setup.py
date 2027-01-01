"""Regression and property tests for #4736 and #4739 (synthetic inputs only).

What this verifies:
- #4736:
  - Later-quotation lead-in tag bounds in pass_quality.get_attribution_tag_proofs
    (may_introduce_next_quote at span_pos >= 1 across 2-, 3-, and 4-quote paragraphs).
  - _count_spoken_prefix_rows when a repeated paragraph-continuation opening mark
    appears inside a row's text (leading or embedded in a prefix row or the final row),
    without breaking single-quote contractions or inline quotations.
- #4739:
  - GET /api/config, POST /api/config/preview, POST /api/config, experimental_prompts,
    and Setup JS (loadConfig / reloadPromptPresets / buildConfigPayload) resolve legacy
    configs without prompts.attribution_preset, configs with "prompts": null, and configs
    whose active preset was removed from generation.three_pass_attribute_prompt_variant,
    matching resolve_attribution_preset without spurious preview diffs.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

from attribution_prompt_variants import USER_VARIANTS, builtin_presets, resolve_attribution_preset
import experimental_prompts
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from pass_quality import (
    _count_spoken_prefix_rows,
    get_attribution_tag_evidence,
    get_preceding_entries,
    validate_attribution,
)
from routers import system as system_module
from tests import hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from tests.test_issue_3225_pass2_quote_split import narrator, spoken
from tests.test_review_preset_upgrade_js import HARNESS, SOURCE, make_defaults

CAST = {"MARA", "TOM"}
PROFILE = {"base_url": "http://127.0.0.1:1234/v1", "api_key": "k", "model_name": "m"}
BASE_PAYLOAD = {
    "llm": PROFILE,
    "llm_mode": "local",
    "llm_local": PROFILE,
    "tts": {"mode": "local"},
}
OWN_PRESET = {
    "name": "mine",
    "variant": "michel",
    "system_prompt": "Synthetic system prompt",
    "user_prompt": "Synthetic user instruction",
    "example": "",
}


def _get_contradictions(rows, speakers, source, **options):
    answers = [{"n": index, "speaker": speaker} for index, speaker in enumerate(speakers)]
    findings = validate_attribution(rows, answers, source, CAST, **options)["findings"]
    return [
        finding["entry_number"]
        for finding in findings
        if finding["code"] == "speaker_contradicts_source_tag"
    ]


class LaterQuotationLeadInTagBoundsTests(unittest.TestCase):
    """#4736 / #4546: kill boundary and span-index mutants on later quotations."""

    PAIRS = ("“”", '""', "«»", "「」")

    def _evidence(self, target_text, source):
        return get_attribution_tag_evidence([spoken(target_text)], source, CAST)

    def test_later_quotation_lead_in_tag_bounds_across_positions(self):
        # span_pos = 1 of 2 (no next quotation) -> keeps MARA.
        # span_pos = 1 of 3 (lead-in clause to 3rd quotation) -> abstains.
        # span_pos = 2 of 3 (no next quotation) -> keeps MARA.
        # span_pos = 2 of 4 (lead-in clause to 4th quotation) -> abstains.
        for marks in self.PAIRS:
            o, c = marks[0], marks[1]
            p1 = f"{o}No.{c} Tom left. "
            p2 = f"{o}No.{c} Tom left. {o}Wait.{c} He sighed. "
            for target in ("I won't go.", "I was only trying to—", "I was only trying to--"):
                with self.subTest(marks=marks, target=target):
                    # Last quotation at span_pos = 1 (len = 2) and span_pos = 2 (len = 3).
                    self.assertEqual(
                        {0: "MARA"},
                        self._evidence(target, f"{p1}{o}{target}{c} Mara replied, turning to the door."),
                    )
                    self.assertEqual(
                        {0: "MARA"},
                        self._evidence(target, f"{p2}{o}{target}{c} Mara replied, turning to the door."),
                    )
                    # Middle quotation leading into uppercase next quote at span_pos = 1 (len = 3)
                    # and span_pos = 2 (len = 4).
                    self.assertEqual(
                        {},
                        self._evidence(
                            target,
                            f"{p1}{o}{target}{c} Mara replied, turning to the door, {o}Then stay.{c}",
                        ),
                    )
                    self.assertEqual(
                        {},
                        self._evidence(
                            target,
                            f"{p2}{o}{target}{c} Mara replied, turning to the door, {o}Then stay.{c}",
                        ),
                    )
                    # Middle quotation leading into lowercase continuation at span_pos = 1 (len = 3 and 4).
                    self.assertEqual(
                        {0: "MARA"},
                        self._evidence(
                            target,
                            f"{p1}{o}{target}{c} Mara replied, turning to the door, {o}then stay.{c}",
                        ),
                    )
                    self.assertEqual(
                        {0: "MARA"},
                        self._evidence(
                            target,
                            f"{p1}{o}{target}{c} Mara replied, turning to the door, {o}then stay.{c} "
                            f"The rain fell, {o}Go.{c}",
                        ),
                    )

    def test_later_quotation_clause_after_tag_with_trailing_quote_does_not_leak(self):
        # span_pos = 1 of 4: span 2 is uppercase ("Then stay."), span 3 is lowercase ("go on.").
        source = (
            "“No.” Tom left. “I won't go.” Mara replied, turning to the door, "
            "“Then stay.” The rain fell. “go on.”"
        )
        self.assertEqual({}, self._evidence("I won't go.", source))
        # span_pos = 2 of 4: span 3 is uppercase ("Then stay."), even after an earlier lowercase quote.
        source_third = (
            "“No.” Tom left. “wait.” He sighed. “I won't go.” Mara replied, turning to the door, "
            "“Then stay.”"
        )
        self.assertEqual({}, self._evidence("I won't go.", source_third))

    @given(
        prefix_count=st.integers(0, 3),
        ending=st.sampled_from((".", "!", "?", "—", "--")),
        follow_kind=st.sampled_from(("none", "upper", "lower", "period_then_upper")),
    )
    @example(prefix_count=1, ending=".", follow_kind="none")
    @example(prefix_count=1, ending=".", follow_kind="upper")
    @example(prefix_count=2, ending="—", follow_kind="upper")
    @example(prefix_count=2, ending=".", follow_kind="none")
    def test_prefix_quotations_never_change_later_lead_in_tag_decision(self, prefix_count, ending, follow_kind):
        lead_ins = [f"“Note {index}.” Tom sighed. " for index in range(prefix_count)]
        target = f"I cannot stay{ending}"
        tails = {
            "none": "Mara replied, turning to the door.",
            "upper": "Mara replied, turning to the door, “Then stay.”",
            "lower": "Mara replied, turning to the door, “then stay.”",
            "period_then_upper": "Mara replied, turning to the door. “Then stay.”",
        }
        base_source = f"“{target}” {tails[follow_kind]}"
        prefixed_source = "".join(lead_ins) + base_source
        self.assertEqual(
            self._evidence(target, base_source),
            self._evidence(target, prefixed_source),
        )


class EmbeddedOpeningMarkPrefixTests(unittest.TestCase):
    """#4736: _count_spoken_prefix_rows must stop at repeated opening marks inside a row."""

    def test_preceding_row_with_leading_or_embedded_repeated_opening_mark(self):
        for marks in ("“”", '""', "「」"):
            o, c = marks[0], marks[1]
            for gap in ("\n\n", "\r\n \r\n", "\u2029"):
                source = f"{o}Let us dine quietly.{gap}{o}Agreed, my friend,{c} Tom said."
                with self.subTest(marks=marks, gap=gap):
                    # Preceding row keeps leading repeated opener: tag covers row 1 and row 2, never row 0.
                    leading_rows = [
                        spoken("Let us dine quietly."),
                        spoken(f"{o}Agreed,"),
                        spoken("my friend,"),
                        narrator("Tom said."),
                    ]
                    self.assertEqual(
                        {1: "TOM", 2: "TOM"},
                        get_attribution_tag_evidence(leading_rows, source, CAST),
                    )
                    self.assertEqual(
                        [],
                        _get_contradictions(leading_rows, ("MARA", "TOM", "TOM", "NARRATOR"), source),
                    )
                    self.assertEqual(
                        [2],
                        _get_contradictions(leading_rows, ("MARA", "MARA", "TOM", "NARRATOR"), source),
                    )
                    # Batch splits reading forward agree with whole-batch evidence.
                    self.assertEqual(
                        {},
                        get_attribution_tag_evidence(
                            [leading_rows[0]], source, CAST, None, get_preceding_entries(leading_rows, [0])
                        ),
                    )
                    self.assertEqual(
                        {0: "TOM"},
                        get_attribution_tag_evidence(
                            [leading_rows[1]], source, CAST, None, get_preceding_entries(leading_rows, [1])
                        ),
                    )

                    # Preceding row spans across an embedded repeated opener: tag covers only row 1.
                    embedded_rows = [
                        spoken(f"Let us dine quietly.{gap}{o}Agreed,"),
                        spoken("my friend,"),
                        narrator("Tom said."),
                    ]
                    self.assertEqual(
                        {1: "TOM"},
                        get_attribution_tag_evidence(embedded_rows, source, CAST),
                    )
                    self.assertEqual(
                        {},
                        get_attribution_tag_evidence(
                            [embedded_rows[0]], source, CAST, None, get_preceding_entries(embedded_rows, [0])
                        ),
                    )

                    # Final row itself starts with the repeated opening mark: never tags row 0.
                    final_leading_rows = [
                        spoken("Let us dine quietly."),
                        spoken(f"{o}Agreed, my friend,"),
                        narrator("Tom said."),
                    ]
                    self.assertEqual(
                        {1: "TOM"},
                        get_attribution_tag_evidence(final_leading_rows, source, CAST),
                    )
                    self.assertEqual(
                        {},
                        get_attribution_tag_evidence(
                            [final_leading_rows[0]],
                            source,
                            CAST,
                            None,
                            get_preceding_entries(final_leading_rows, [0]),
                        ),
                    )

    def test_both_leading_and_embedded_opening_marks_in_same_row(self):
        source = "“First line.\n\n“Second line.\n\n“Third line, my friend,” Tom said."
        rows = [
            spoken("First line."),
            spoken("“Second line.\n\n“Third line,"),
            spoken("my friend,"),
            narrator("Tom said."),
        ]
        self.assertEqual({2: "TOM"}, get_attribution_tag_evidence(rows, source, CAST))

        # Final row spans across an embedded repeated opener after an earlier prefix row.
        source_final = "“Wait. Let us dine quietly.\n\n“Agreed, my friend,” Tom said."
        rows_final = [
            spoken("Wait."),
            spoken("Let us dine quietly.\n\n“Agreed, my friend,"),
            narrator("Tom said."),
        ]
        self.assertEqual({1: "TOM"}, get_attribution_tag_evidence(rows_final, source_final, CAST))

        # Leading continuation opener followed by a same-line unclosed opening mark
        # skips the non-continuation mark and still stops at the continuation opener.
        source_inline = "“First line.\n\n“He said “hi to us, my friend,” Tom said."
        rows_inline = [
            spoken("First line."),
            spoken("“He said “hi to us,"),
            spoken("my friend,"),
            narrator("Tom said."),
        ]
        prec_inline = get_preceding_entries(rows_inline, [0, 1, 2])
        self.assertEqual(
            1,
            _count_spoken_prefix_rows(
                source_inline,
                [(1, source_inline.index("”"))],
                0,
                1,
                source_inline.index("my friend,"),
                prec_inline[2],
            ),
        )

    def test_missing_words_still_refuse_prefix_and_normal_quotes_keep_parity(self):
        # Missing words before a repeated opening mark still refuse the quotation match.
        source_missing = "“Let us dine quietly.\n\n“Agreed, my friend,” Tom said."
        rows_missing = [spoken("dine quietly."), spoken("“Agreed,"), spoken("my friend,")]
        self.assertEqual({}, get_attribution_tag_evidence(rows_missing, source_missing, CAST))

        # Contractions inside single-quoted dialogue keep every row tagged.
        single_source = "'I don't know, we'll wait here,' Mara whispered."
        single_rows = [spoken("I don't know,"), spoken("we'll wait here,"), narrator("Mara whispered.")]
        self.assertEqual({0: "MARA", 1: "MARA"}, get_attribution_tag_evidence(single_rows, single_source, CAST))

        # Inline unclosed same-mark opener on the same line (no blank line) keeps every row tagged.
        inline_source = "“He said “hi to us, my friend,” Mara whispered."
        inline_rows = [spoken("He said “hi to us,"), spoken("my friend,"), narrator("Mara whispered.")]
        self.assertEqual({0: "MARA", 1: "MARA"}, get_attribution_tag_evidence(inline_rows, inline_source, CAST))

        # Single newline (not a blank line) before an inline mark keeps every row tagged.
        wrap_source = "“He said\n“hi to us, my friend,” Mara whispered."
        wrap_rows = [spoken("He said\n“hi to us,"), spoken("my friend,"), narrator("Mara whispered.")]
        self.assertEqual({0: "MARA", 1: "MARA"}, get_attribution_tag_evidence(wrap_rows, wrap_source, CAST))

        # Doubled opening mark at the very start of a quotation keeps every row tagged.
        doubled_source = "““Hey, look here,” Mara whispered."
        doubled_rows = [spoken("“Hey,"), spoken("look here,"), narrator("Mara whispered.")]
        self.assertEqual({0: "MARA", 1: "MARA"}, get_attribution_tag_evidence(doubled_rows, doubled_source, CAST))

    @given(
        marks=st.sampled_from(("“”", '""', "「」")),
        gap=st.sampled_from(("\n\n", "\r\n \r\n", "\u2029")),
        layout=st.sampled_from(("stripped", "leading_prefix", "embedded_prefix", "leading_final", "embedded_final")),
    )
    @example(marks="“”", gap="\n\n", layout="leading_prefix")
    @example(marks="“”", gap="\n\n", layout="embedded_prefix")
    @example(marks="“”", gap="\n\n", layout="leading_final")
    @example(marks="“”", gap="\n\n", layout="embedded_final")
    def test_repeated_opening_mark_never_tags_text_before_it(self, marks, gap, layout):
        o, c = marks[0], marks[1]
        if layout == "embedded_final":
            source = f"{o}Wait. Let us stay.{gap}{o}Agreed, my friend,{c} Tom said."
            rows = [spoken("Wait."), spoken(f"Let us stay.{gap}{o}Agreed, my friend,"), narrator("Tom said.")]
            expected = {1: "TOM"}
        else:
            source = f"{o}Let us stay.{gap}{o}Agreed, my friend,{c} Tom said."
            if layout == "stripped":
                rows = [spoken("Let us stay."), spoken("Agreed,"), spoken("my friend,"), narrator("Tom said.")]
                expected = {1: "TOM", 2: "TOM"}
            elif layout == "leading_prefix":
                rows = [spoken("Let us stay."), spoken(f"{o}Agreed,"), spoken("my friend,"), narrator("Tom said.")]
                expected = {1: "TOM", 2: "TOM"}
            elif layout == "embedded_prefix":
                rows = [spoken(f"Let us stay.{gap}{o}Agreed,"), spoken("my friend,"), narrator("Tom said.")]
                expected = {1: "TOM"}
            else:
                rows = [spoken("Let us stay."), spoken(f"{o}Agreed, my friend,"), narrator("Tom said.")]
                expected = {1: "TOM"}
        self.assertEqual(expected, get_attribution_tag_evidence(rows, source, CAST))


class LegacyAttributionPresetSetupAndPreviewTests(unittest.TestCase):
    """#4739: legacy, null-prompts, and removed-preset configs keep their attribution variant."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "config.json"
        self.manager = Mock()
        config_ctx = patch_family(
            (system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats),
            "CONFIG_PATH",
            str(self.path),
        )
        config_ctx.__enter__()
        self.addCleanup(config_ctx.__exit__, None, None, None)
        data_ctx = patch.object(system_module, "DATA_DIR", str(self.root))
        data_ctx.start()
        self.addCleanup(data_ctx.stop)
        pm = patch.object(system_module, "project_manager", self.manager)
        pm.start()
        self.addCleanup(pm.stop)
        api = FastAPI()
        api.include_router(system_module.router)
        self.client = TestClient(api)
        self.addCleanup(self.client.close)

    def _write_config(self, doc):
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        return self.path.read_bytes()

    def test_get_config_resolves_legacy_null_and_removed_attribution_preset(self):
        for variant in ("michel", "default", "passage", "michel2", "michel2_shot"):
            shapes = (
                ("no_prompts", {**BASE_PAYLOAD, "generation": {"three_pass_attribute_prompt_variant": variant}}),
                (
                    "prompts_without_preset",
                    {
                        **BASE_PAYLOAD,
                        "generation": {"three_pass_attribute_prompt_variant": variant},
                        "prompts": {"review_labels_only": True},
                    },
                ),
                (
                    "prompts_null",
                    {
                        **BASE_PAYLOAD,
                        "generation": {"three_pass_attribute_prompt_variant": variant},
                        "prompts": None,
                    },
                ),
                (
                    "removed_preset",
                    {
                        **BASE_PAYLOAD,
                        "generation": {"three_pass_attribute_prompt_variant": variant},
                        "prompts": {"attribution_preset": "removed_preset"},
                        "prompt_presets": [],
                    },
                ),
            )
            for label, doc in shapes:
                with self.subTest(variant=variant, shape=label):
                    before = self._write_config(doc)
                    response = self.client.get("/api/config")
                    self.assertEqual(200, response.status_code, response.text)
                    data = response.json()
                    self.assertEqual(variant, data["prompts"]["attribution_preset"])
                    self.assertEqual(resolve_attribution_preset(doc)[2], data["prompts"]["attribution_preset"])
                    self.assertEqual(before, self.path.read_bytes())

        # Custom saved preset stays intact; missing config.json still resolves to michel2_full.
        custom_doc = {
            **BASE_PAYLOAD,
            "generation": {"three_pass_attribute_prompt_variant": "michel"},
            "prompts": {"attribution_preset": "mine"},
            "prompt_presets": [OWN_PRESET],
        }
        self._write_config(custom_doc)
        self.assertEqual("mine", self.client.get("/api/config").json()["prompts"]["attribution_preset"])
        self.path.unlink()
        self.assertEqual("michel2_full", self.client.get("/api/config").json()["prompts"]["attribution_preset"])

    def test_preview_reports_no_spurious_preset_change_for_legacy_and_null_prompts(self):
        shapes = (
            ("no_prompts", {**BASE_PAYLOAD, "generation": {"three_pass_attribute_prompt_variant": "michel"}}),
            (
                "prompts_without_preset",
                {
                    **BASE_PAYLOAD,
                    "generation": {"three_pass_attribute_prompt_variant": "michel"},
                    "prompts": {"review_labels_only": True},
                },
            ),
            (
                "prompts_null",
                {
                    **BASE_PAYLOAD,
                    "generation": {"three_pass_attribute_prompt_variant": "michel"},
                    "prompts": None,
                },
            ),
        )
        for label, doc in shapes:
            with self.subTest(shape=label):
                before = self._write_config(doc)
                # Unchanged partial preview: zero changes.
                same = self.client.post("/api/config/preview", json=BASE_PAYLOAD)
                self.assertEqual(200, same.status_code, same.text)
                self.assertEqual([], same.json()["changes"])

                # Unrelated TTS edit: only tts.parallel_workers changes, never prompts.attribution_preset.
                unrelated = self.client.post(
                    "/api/config/preview",
                    json={**BASE_PAYLOAD, "tts": {"mode": "local", "parallel_workers": 3}},
                )
                self.assertEqual(200, unrelated.status_code, unrelated.text)
                self.assertEqual(["tts.parallel_workers"], [row["path"] for row in unrelated.json()["changes"]])

                # Explicit switch to michel2_full reports the real change from michel (not hidden as no-op).
                switched = self.client.post(
                    "/api/config/preview",
                    json={**BASE_PAYLOAD, "prompts": {"attribution_preset": "michel2_full"}},
                )
                self.assertEqual(200, switched.status_code, switched.text)
                rows = {row["path"]: row for row in switched.json()["changes"]}
                self.assertIn("prompts.attribution_preset", rows)
                self.assertEqual(("michel", "michel2_full"), (rows["prompts.attribution_preset"]["before"], rows["prompts.attribution_preset"]["after"]))
                self.assertTrue(rows["prompts.attribution_preset"]["was_default"])
                self.assertIn("generation.three_pass_attribute_prompt_variant", rows)
                self.assertEqual(before, self.path.read_bytes())

    def test_setup_js_round_trip_keeps_legacy_null_and_removed_variant_with_zero_spurious_preview_diff(self):
        js_round_trip = r"""
(async () => {
    await ctx.loadConfig();
    for (const field of Object.values(elements)) { field.value = String(field.value); }
    const payload = ctx.buildConfigPayload(2);
    const activeAfterLoad = read('activePromptPreset');
    const selected = ctx.selectedPromptPreset();
    const reloadProbe = {
        prompt_presets: input.config.prompt_presets,
        prompts: null,
        generation: {three_pass_attribute_prompt_variant: 'passage'},
    };
    await ctx.reloadPromptPresets(undefined, reloadProbe, ctx.getPromptPresetEditorSnapshot('attribution'));
    const activeAfterNullReload = read('activePromptPreset');
    const removedReloadProbe = {
        prompt_presets: input.config.prompt_presets,
        prompts: {attribution_preset: 'removed_preset'},
        generation: {three_pass_attribute_prompt_variant: 'default'},
    };
    await ctx.reloadPromptPresets(undefined, removedReloadProbe, ctx.getPromptPresetEditorSnapshot('attribution'));
    const activeAfterRemovedReload = read('activePromptPreset');
    console.log(JSON.stringify({
        activeAfterLoad,
        selectedName: selected ? selected.name : null,
        selectedVariant: selected ? selected.variant : null,
        payload,
        activeAfterNullReload,
        activeAfterRemovedReload,
    }));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        shapes = (
            ("no_prompts", {**BASE_PAYLOAD, "generation": {"three_pass_attribute_prompt_variant": "michel"}}),
            (
                "prompts_without_preset",
                {
                    **BASE_PAYLOAD,
                    "generation": {"three_pass_attribute_prompt_variant": "michel"},
                    "prompts": {"review_labels_only": True},
                },
            ),
            (
                "prompts_null",
                {
                    **BASE_PAYLOAD,
                    "generation": {"three_pass_attribute_prompt_variant": "michel"},
                    "prompts": None,
                },
            ),
            (
                "removed_preset",
                {
                    **BASE_PAYLOAD,
                    "generation": {"three_pass_attribute_prompt_variant": "michel"},
                    "prompts": {"attribution_preset": "removed_preset"},
                    "prompt_presets": [],
                },
            ),
        )
        for label, doc in shapes:
            with self.subTest(shape=label):
                self._write_config(doc)
                config = self.client.get("/api/config").json()
                data = json.dumps({"config": config, "defaults": make_defaults()})
                result = subprocess.run(
                    ["node", "-e", HARNESS + js_round_trip, str(SOURCE), data],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=20,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                out = json.loads(result.stdout)
                self.assertEqual("michel", out["activeAfterLoad"])
                self.assertEqual("michel", out["selectedName"])
                self.assertEqual("michel", out["selectedVariant"])
                self.assertEqual("passage", out["activeAfterNullReload"])
                self.assertEqual("default", out["activeAfterRemovedReload"])

                proposal = out["payload"]
                self.assertEqual("michel", proposal["prompts"]["attribution_preset"])
                self.assertEqual("michel", proposal["generation"]["three_pass_attribute_prompt_variant"])

                preview = self.client.post("/api/config/preview", json=proposal)
                self.assertEqual(200, preview.status_code, preview.text)
                changed_paths = {row["path"]: row for row in preview.json()["changes"]}
                self.assertNotIn("generation.three_pass_attribute_prompt_variant", changed_paths)
                if label == "removed_preset":
                    self.assertEqual(
                        ("removed_preset", "michel"),
                        (
                            changed_paths["prompts.attribution_preset"]["before"],
                            changed_paths["prompts.attribution_preset"]["after"],
                        ),
                    )
                else:
                    self.assertNotIn("prompts.attribution_preset", changed_paths)

                save_resp = self.client.post("/api/config", json=proposal)
                self.assertEqual(200, save_resp.status_code, save_resp.text)
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self.assertEqual("michel", saved["prompts"]["attribution_preset"])
                self.assertEqual("michel", saved["generation"]["three_pass_attribute_prompt_variant"])
                self.assertEqual(("michel", None, "michel"), resolve_attribution_preset(saved))

        # Direct JS check: even if a caller passes a raw legacy/null/removed config to loadConfig
        # without server-side resolution, loadConfig still derives the legacy variant.
        raw_js = r"""
(async () => {
    await ctx.loadConfig();
    console.log(JSON.stringify({active: read('activePromptPreset'), selected: ctx.selectedPromptPreset()?.name || null}));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        builtins = builtin_presets()
        for raw_config in (
            {**BASE_PAYLOAD, "prompt_presets": builtins, "prompts": {}, "generation": {"three_pass_attribute_prompt_variant": "michel"}},
            {**BASE_PAYLOAD, "prompt_presets": builtins, "prompts": None, "generation": {"three_pass_attribute_prompt_variant": "michel"}},
            {
                **BASE_PAYLOAD,
                "prompt_presets": builtins,
                "prompts": {"attribution_preset": "removed_preset"},
                "generation": {"three_pass_attribute_prompt_variant": "michel"},
            },
        ):
            with self.subTest(raw_prompts=raw_config["prompts"]):
                data = json.dumps({"config": raw_config, "defaults": make_defaults()})
                result = subprocess.run(
                    ["node", "-e", HARNESS + raw_js, str(SOURCE), data],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=20,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual({"active": "michel", "selected": "michel"}, json.loads(result.stdout))

    def test_experimental_prompts_save_validation_uses_legacy_variant_when_preset_omitted(self):
        saved_legacy = {
            **BASE_PAYLOAD,
            "generation": {"three_pass_attribute_prompt_variant": "default"},
            "prompts": None,
        }
        checks = experimental_prompts.get_prompt_templates_to_check(
            {"user_prompt": "Roster {roster}\nEntries {batch} {bad}"},
            mode="save",
            saved_config=saved_legacy,
        )
        self.assertEqual(1, len(checks))
        self.assertEqual("Step 2", checks[0].step)
        self.assertEqual("default", checks[0].preset)

        # Fresh unsaved config ({}) still honors generation on the submitted config dict.
        fresh_checks = experimental_prompts.get_prompt_templates_to_check(
            {
                "prompts": {"user_prompt": "Roster {roster}\nEntries {batch} {bad}"},
                "generation": {"three_pass_attribute_prompt_variant": "default"},
            },
            mode="save",
            saved_config={},
        )
        self.assertEqual(1, len(fresh_checks))
        self.assertEqual(("Step 2", "default"), (fresh_checks[0].step, fresh_checks[0].preset))

        # Partial POST/preview updating prompts.user_prompt while a saved custom passage preset
        # is active must keep that custom preset's passage variant when prompt_presets is omitted.
        saved_custom_passage = {
            **BASE_PAYLOAD,
            "generation": {"three_pass_attribute_prompt_variant": "michel"},
            "prompts": {"attribution_preset": "mine"},
            "prompt_presets": [OWN_PRESET],
        }
        self._write_config(saved_custom_passage)
        partial_passage = {**BASE_PAYLOAD, "prompts": {"user_prompt": 'Respond with {"n": 0, "speaker": "TOM"}'}}
        preview_resp = self.client.post("/api/config/preview", json=partial_passage)
        self.assertEqual(200, preview_resp.status_code, preview_resp.text)
        save_resp = self.client.post("/api/config", json=partial_passage)
        self.assertEqual(200, save_resp.status_code, save_resp.text)

        # Symmetric check for a saved custom template preset: valid Step 2 template succeeds,
        # and an unescaped extra brace reports Step 2 for that custom preset.
        saved_custom_template = {
            **BASE_PAYLOAD,
            "generation": {"three_pass_attribute_prompt_variant": "default"},
            "prompts": {"attribution_preset": "mine"},
            "prompt_presets": [
                {**OWN_PRESET, "variant": "default", "user_prompt": "Roster {roster}\nEntries {batch}"}
            ],
        }
        self._write_config(saved_custom_template)
        valid_tpl = {**BASE_PAYLOAD, "prompts": {"user_prompt": "Updated {roster}\nEntries {batch}"}}
        self.assertEqual(200, self.client.post("/api/config", json=valid_tpl).status_code)
        bad_tpl_checks = experimental_prompts.get_prompt_templates_to_check(
            {"user_prompt": "Updated {roster}\nEntries {batch} {bad}"},
            mode="save",
            saved_config=saved_custom_template,
        )
        self.assertEqual(1, len(bad_tpl_checks))
        self.assertEqual(("Step 2", "mine"), (bad_tpl_checks[0].step, bad_tpl_checks[0].preset))

        # Non-dict / non-list defensive guards in resolve_attribution_preset (#4739).
        self.assertEqual(("michel2_full", None, "michel2_full"), resolve_attribution_preset("bad"))
        self.assertEqual(
            ("michel", None, "michel"),
            resolve_attribution_preset(
                {"prompts": "bad", "generation": {"three_pass_attribute_prompt_variant": "michel"}}
            ),
        )
        self.assertEqual(
            ("michel2_full", None, "michel2_full"),
            resolve_attribution_preset({"prompts": {}, "generation": "bad"}),
        )
        self.assertEqual(
            ("michel", None, "michel"),
            resolve_attribution_preset(
                {"prompts": {"attribution_preset": "michel"}, "prompt_presets": 123}
            ),
        )

    @given(
        variant=st.sampled_from(USER_VARIANTS),
        prompts_shape=st.sampled_from(("omitted", "null", "without_preset", "removed_preset", "custom_preset")),
    )
    @example(variant="michel", prompts_shape="omitted")
    @example(variant="michel", prompts_shape="null")
    @example(variant="michel", prompts_shape="without_preset")
    @example(variant="michel", prompts_shape="removed_preset")
    @example(variant="michel", prompts_shape="custom_preset")
    def test_get_config_and_preview_match_runtime_preset_resolution(self, variant, prompts_shape):
        doc = {**BASE_PAYLOAD, "generation": {"three_pass_attribute_prompt_variant": variant}}
        if prompts_shape == "null":
            doc["prompts"] = None
        elif prompts_shape == "without_preset":
            doc["prompts"] = {"review_labels_only": True}
        elif prompts_shape == "removed_preset":
            doc["prompts"] = {"attribution_preset": "removed_preset"}
            doc["prompt_presets"] = []
        elif prompts_shape == "custom_preset":
            template_prompt = (
                "Roster {roster}\nEntries {batch}"
                if variant in ("default", "aliases", "incremental", "continuity")
                else OWN_PRESET["user_prompt"]
            )
            doc["prompts"] = {"attribution_preset": "mine"}
            doc["prompt_presets"] = [{**OWN_PRESET, "variant": variant, "user_prompt": template_prompt}]
        self._write_config(doc)

        expected_variant, _, expected_preset = resolve_attribution_preset(doc)
        get_data = self.client.get("/api/config").json()
        self.assertEqual(expected_preset, get_data["prompts"]["attribution_preset"])

        preview = self.client.post("/api/config/preview", json=BASE_PAYLOAD).json()
        changed_paths = {row["path"] for row in preview["changes"]}
        self.assertNotIn("prompts.attribution_preset", changed_paths)
        self.assertNotIn("generation.three_pass_attribute_prompt_variant", changed_paths)

        saved_resp = self.client.post(
            "/api/config",
            json={**BASE_PAYLOAD, "prompts": {"attribution_preset": expected_preset}},
        )
        self.assertEqual(200, saved_resp.status_code, saved_resp.text)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(expected_variant, resolve_attribution_preset(saved)[0])
        self.assertEqual(expected_preset, saved["prompts"]["attribution_preset"])


class SharedHypothesisProfileTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        settings = list(hypothesis_profile.given_test_settings(sys.modules[__name__]).values())
        self.assertEqual(3, len(settings))
        for item in settings:
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item)


if __name__ == "__main__":
    unittest.main()
