from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

import core
import routers.lora as lora_router
import routers.voice_design as voice_design_router
import tts


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WIKI_DIR = REPO_ROOT / "docs" / "wiki"
I18N_DIR = REPO_ROOT / "app" / "static" / "i18n"
INDEX_HTML = REPO_ROOT / "app" / "static" / "index.html"
PORTABILITY_DOC = REPO_ROOT / "docs" / "windows-readiness-portability.md"

API_REFERENCE_EDITIONS = (
    "API-Reference.md",
    "API-Reference-CN.md",
    "API-Reference-ES.md",
    "API-Reference-JA.md",
)

TRAINING_GUIDE_EDITIONS = (
    ("Training-Guide.md", "ui.en.json", "Language"),
    ("Training-Guide-CN.md", "ui.zh-CN.json", "语言"),
    ("Training-Guide-ES.md", "ui.es-419.json", "Idioma"),
    ("Training-Guide-JA.md", "ui.ja.json", "言語"),
)

VOICE_TYPES_EDITIONS = (
    "Voice-Types.md",
    "Voice-Types-CN.md",
    "Voice-Types-ES.md",
    "Voice-Types-JA.md",
)

_VOICE_DESIGN_SAVE_JSON_RE = re.compile(
    r"/api/voice_design/save\b.*?-d\s+'(\{[^\n']+\})'",
    re.DOTALL,
)
_VOICE_DESIGN_PREVIEW_JSON_RE = re.compile(
    r"/api/voice_design/preview\b.*?-d\s+'(\{[^\n']+\})'",
    re.DOTALL,
)
_PREVIEW_FILE_VALUE_RE = re.compile(r'"preview_file"\s*:\s*"([^"]*)"')
_PLACEHOLDER_WIN_USER_PATH_RE = re.compile(
    r"(?:[A-Z]:[/\\]Users[/\\]<[^>\s/\\]+>|%USERPROFILE%|\$env:USERPROFILE)[/\\]", re.IGNORECASE
)
_CONCRETE_USER_PATH_RE = re.compile(
    r"(?:[A-Z]:|(?<![\w.>-])(?:/[a-z])?)[/\\]+(?:Users|home)[/\\]+([^<%$\s/\\'\"]+)", re.IGNORECASE
)


def _markdown_row_cells(text: str, bold_first_cell: str) -> list[str]:
    prefix = f"| **{bold_first_cell}** |"
    matches = [line for line in text.splitlines() if line.strip().startswith(prefix)]
    if len(matches) != 1:
        raise AssertionError(f"Expected 1 row starting with {prefix!r}, found {len(matches)}")
    return [cell.strip() for cell in matches[0].strip().strip("|").split("|")]


class DocsWikiAccuracyTests(unittest.TestCase):
    def test_api_reference_voice_design_save_examples_use_basename_and_save(self):
        for name in API_REFERENCE_EDITIONS:
            with self.subTest(edition=name):
                text = (WIKI_DIR / name).read_text(encoding="utf-8")
                save_payloads = _VOICE_DESIGN_SAVE_JSON_RE.findall(text)
                self.assertEqual(1, len(save_payloads), f"Expected 1 save example in {name}")
                payload = json.loads(save_payloads[0])
                preview_payloads = _VOICE_DESIGN_PREVIEW_JSON_RE.findall(text)
                self.assertEqual(1, len(preview_payloads), f"Expected 1 preview example in {name}")
                preview_payload = json.loads(preview_payloads[0])

                preview_file = payload.get("preview_file")
                self.assertEqual("preview_123.wav", preview_file)
                self.assertNotIn("/", preview_file)
                self.assertNotIn("\\", preview_file)

                all_preview_values = _PREVIEW_FILE_VALUE_RE.findall(text)
                self.assertTrue(all_preview_values)
                for value in all_preview_values:
                    self.assertNotIn("/", value, f"Path separator in preview_file in {name}: {value!r}")
                    self.assertNotIn("\\", value, f"Path separator in preview_file in {name}: {value!r}")

                with tempfile.TemporaryDirectory() as tmp:
                    designed_dir = os.path.join(tmp, "designed_voices")
                    previews_dir = os.path.join(designed_dir, "previews")
                    os.makedirs(previews_dir, exist_ok=True)
                    preview_path = Path(previews_dir, "preview_123.wav")
                    preview_path.write_bytes(b"RIFFdemo")
                    manifest_path = os.path.join(designed_dir, "manifest.json")

                    with (
                        patch.object(core, "DATA_DIR", tmp),
                        patch.object(voice_design_router, "DESIGNED_VOICES_DIR", designed_dir),
                        patch.object(voice_design_router, "DESIGNED_VOICES_MANIFEST", manifest_path),
                    ):
                        # Every real preview leaves this receipt, and save refuses other text.
                        preview_req = voice_design_router.VoiceDesignPreviewRequest(**preview_payload)
                        voice_design_router._write_preview_receipt(
                            "preview_123.wav", str(preview_path), seed=preview_req.seed,
                            language=preview_req.language or "english",
                            description=preview_req.description,
                            sample_text=preview_req.sample_text,
                        )
                        saved = voice_design_router._save_voice_design(
                            voice_design_router.VoiceDesignSaveRequest(**payload)
                        )
                        self.assertEqual("saved", saved["status"])
                        self.assertTrue(Path(designed_dir, f"{saved['voice_id']}.wav").is_file())

                        doubled = dict(payload, preview_file="designed_voices/previews/preview_123.wav")
                        with self.assertRaises(HTTPException) as err:
                            voice_design_router._save_voice_design(
                                voice_design_router.VoiceDesignSaveRequest(**doubled)
                            )
                        self.assertEqual(404, err.exception.status_code)
                        self.assertEqual("Preview file not found", err.exception.detail)

    def test_training_guide_default_language_matches_ui_and_router(self):
        self.assertIsNone(lora_router.LoraTrainingRequest.model_fields["language"].default)

        html = INDEX_HTML.read_text(encoding="utf-8")
        select_match = re.search(
            r'<select\b[^>]*\bid="lora-language"[^>]*>(.*?)</select>',
            html,
            re.DOTALL,
        )
        self.assertIsNotNone(select_match, "Missing #lora-language select in index.html")
        selected_match = re.search(
            r'<option\b([^>]*\bselected\b[^>]*)>([^<]+)</option>',
            select_match.group(1),
        )
        self.assertIsNotNone(selected_match, "Missing selected option in #lora-language")
        attrs, html_label = selected_match.groups()
        self.assertRegex(attrs, r'\bvalue=""')
        self.assertRegex(attrs, r'\bdata-i18n="training\.language\.from-dataset"')

        en_catalog = json.loads((I18N_DIR / "ui.en.json").read_text(encoding="utf-8"))
        self.assertEqual(en_catalog["training.language.from-dataset"], html_label.strip())

        for doc_name, catalog_name, row_label in TRAINING_GUIDE_EDITIONS:
            with self.subTest(edition=doc_name):
                catalog = json.loads((I18N_DIR / catalog_name).read_text(encoding="utf-8"))
                expected = catalog["training.language.from-dataset"]
                cells = _markdown_row_cells((WIKI_DIR / doc_name).read_text(encoding="utf-8"), row_label)
                self.assertEqual(expected, cells[1])

    def test_voice_types_custom_voice_model_id_matches_tts_engine(self):
        expected_id = tts.TTSEngine._LOCAL_MODEL_IDS["custom"].split("/", 1)[-1]
        self.assertTrue(expected_id.endswith("-CustomVoice"), expected_id)

        for name in VOICE_TYPES_EDITIONS:
            with self.subTest(edition=name):
                cells = _markdown_row_cells((WIKI_DIR / name).read_text(encoding="utf-8"), "CustomVoice")
                self.assertEqual(f"`{expected_id}`", cells[1])
                self.assertIn("-CustomVoice", cells[1])

    def test_windows_readiness_portability_uses_placeholder_user_path(self):
        text = PORTABILITY_DOC.read_text(encoding="utf-8")
        self.assertIsNotNone(
            _PLACEHOLDER_WIN_USER_PATH_RE.search(text),
            "Expected a generic Windows user path placeholder such as C:/Users/<user>/...",
        )
        concrete_users = _CONCRETE_USER_PATH_RE.findall(text)
        self.assertEqual(
            0,
            len(concrete_users),
            f"Found concrete local user directory path(s) in {PORTABILITY_DOC.name}",
        )


if __name__ == "__main__":
    unittest.main()
