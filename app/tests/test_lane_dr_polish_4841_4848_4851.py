"""Regression tests for DR-Polish-4841-4848-4851 (#4841, #4848, #4851).

Covers:
1. #4841: .github/workflows/dependency-review.yml least-privilege permissions
   (contents: read only, no pull-requests permission while comment-summary-in-pr
   stays disabled).
2. #4851: Voice Preparer source label names EPUB/TXT/MD in index.html and all
   four UI catalogs; CLI --source help covers EPUB, TXT, and Markdown (.md);
   low source coverage warning uses format-neutral source text wording; and
   validate_inputs distinguishes missing --source paths from directories.
"""
import html.parser
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alexandria_preparer_rocm_compatible as preparer_cli
from alexandria_run_manifest import get_run_identity
from tests.refactor_patch_helpers import patch_family
from tests.test_ui_help_js import DOM_FIXTURE
from tests.test_workflow_permissions import (
    get_effective_job_permissions,
    load_workflow_yaml,
)
import zanoba_preparer_annotation
import zanoba_preparer_runtime

WORKFLOWS_DIR = ROOT / ".github" / "workflows"
STATIC = ROOT / "app" / "static"
I18N = STATIC / "i18n"
EXPECTED_SOURCE_LABELS = {
    "en": "Source Text (EPUB/TXT/MD, optional)",
    "es-419": "Texto fuente (EPUB/TXT/MD, opcional)",
    "ja": "ソーステキスト（EPUB/TXT/MD、任意）",
    "zh-CN": "来源文本（EPUB/TXT/MD，可选）",
}


class _LabelFinder(html.parser.HTMLParser):
    def __init__(self, target_for: str):
        super().__init__(convert_charrefs=True)
        self.target_for = target_for
        self.attrs = None
        self._capturing = False
        self._parts: list[str] = []

    @property
    def text(self) -> str:
        return "".join(self._parts).strip()

    def handle_starttag(self, tag, attrs):
        if tag == "label":
            mapping = dict(attrs)
            if mapping.get("for") == self.target_for:
                self.attrs = mapping
                self._capturing = True

    def handle_data(self, data):
        if self._capturing:
            self._parts.append(data)

    def handle_endtag(self, tag):
        if tag == "label" and self._capturing:
            self._capturing = False


def _write_wav(path: Path, seconds: float = 1.0, samplerate: int = 16000) -> str:
    samples = np.zeros(int(seconds * samplerate), dtype=np.float32)
    sf.write(str(path), samples, samplerate)
    return str(path)


class DependencyReviewPermissionsTests(unittest.TestCase):
    def test_dependency_review_workflow_requests_contents_read_only(self):
        workflow_path = WORKFLOWS_DIR / "dependency-review.yml"
        workflow = load_workflow_yaml(workflow_path.read_text(encoding="utf-8"))
        self.assertIsInstance(workflow, dict)
        top_permissions = workflow.get("permissions")
        self.assertEqual({"contents": "read"}, top_permissions)
        self.assertNotIn("pull-requests", top_permissions)

        jobs = workflow.get("jobs") or {}
        self.assertIn("dependency-review", jobs)
        found_action = False
        for job_name, job in jobs.items():
            with self.subTest(job=job_name):
                effective = get_effective_job_permissions(workflow, job)
                self.assertEqual({"contents": "read"}, effective)
                self.assertNotIn("pull-requests", effective)
            for step in job.get("steps") or []:
                uses = step.get("uses", "") if isinstance(step, dict) else ""
                if uses.startswith("actions/dependency-review-action@"):
                    found_action = True
                    options = step.get("with") or {}
                    comment_mode = options.get("comment-summary-in-pr", "never")
                    self.assertEqual("never", comment_mode)
        self.assertTrue(found_action, "dependency-review-action step not found")


class PreparerSourceLabelsAndCliHelpTests(unittest.TestCase):
    def test_preparer_source_label_names_epub_txt_md_in_index_html_and_all_catalogs(self):
        finder = _LabelFinder("prep-source-file")
        finder.feed((STATIC / "index.html").read_text(encoding="utf-8"))
        self.assertIsNotNone(finder.attrs, "prep-source-file label not found in index.html")
        self.assertEqual("preparer.source.label", finder.attrs.get("data-i18n"))
        self.assertEqual(EXPECTED_SOURCE_LABELS["en"], finder.text)

        catalogs = {}
        for locale, expected in EXPECTED_SOURCE_LABELS.items():
            payload = json.loads((I18N / f"ui.{locale}.json").read_text(encoding="utf-8"))
            catalogs[locale] = payload
            with self.subTest(locale=locale):
                self.assertEqual(expected, payload.get("preparer.source.label"))
                self.assertIn("EPUB/TXT/MD", payload["preparer.source.label"])

        js_lines = [
            DOM_FIXTURE,
            "document.documentElement = new Element('html');",
            f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / 'js' / 'app-i18n.js'))}, 'utf8'), context);",
        ]
        for locale in ("zh-CN", "ja", "es-419"):
            msgs = {"preparer.source.label": catalogs[locale]["preparer.source.label"]}
            payload = {
                "meta": {"review_status": {"all": "machine-draft", "safety": "not-reviewed"}},
                "messages": msgs,
            }
            js_lines.append(
                "vm.runInContext('uiCatalogs.set(' + "
                f"{json.dumps(json.dumps(locale))} + ',' + {json.dumps(json.dumps(payload))} + ')', context);"
            )
        js_lines.append(f"""
const results = {{}};
for (const locale of ['en', 'es-419', 'ja', 'zh-CN']) {{
  context.applyUiLocale(locale);
  results[locale] = context.t('preparer.source.label', {json.dumps(EXPECTED_SOURCE_LABELS['en'])});
}}
console.log(JSON.stringify(results));
""")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
            handle.write("\n".join(js_lines))
            script_path = Path(handle.name)
        try:
            run = subprocess.run(
                ["node", str(script_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
            )
        finally:
            script_path.unlink(missing_ok=True)
        self.assertEqual(0, run.returncode, run.stdout + run.stderr)
        rendered = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(EXPECTED_SOURCE_LABELS, rendered)

    def test_preparer_cli_source_help_mentions_epub_txt_and_markdown(self):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{ROOT / 'app'}"
        run = subprocess.run(
            [sys.executable, "-B", str(ROOT / "alexandria_preparer_rocm_compatible.py"), "--help"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(0, run.returncode, run.stdout + run.stderr)
        normalized = " ".join(run.stdout.split())
        self.assertIn("--source PATH", normalized)
        self.assertIn("Optional source EPUB, TXT, or Markdown (.md).", normalized)
        self.assertNotIn("Optional source EPUB or TXT.", normalized)


class PreparerLowCoverageLogTests(unittest.TestCase):
    def test_low_source_coverage_warning_uses_format_neutral_source_text_wording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "book.wav"
            audio.write_bytes(b"synthetic audio fixture")
            opening = "The lantern burned beside the quiet stone harbour."
            rest = " ".join(
                f"Sentence {idx} describes another calm evening along the distant coastal ridge."
                for idx in range(1, 16)
            )
            source = root / "book.md"
            source.write_text(f"# Chapter One\n\n{opening}\n\n{rest}\n", encoding="utf-8")

            source_state = zanoba_preparer_annotation._build_source_state(
                str(source), no_auto_anchor=True
            )
            args = SimpleNamespace(
                audio=str(audio),
                source=str(source),
                summary_output=None,
                asr_output=None,
                scratch_audio=None,
            )
            identity = get_run_identity(args)
            tokens = opening.split()
            words = [
                {
                    "word": token,
                    "start": idx * 0.35,
                    "end": (idx + 1) * 0.35,
                    "confidence": 1.0,
                    "speaker": "ONLY",
                }
                for idx, token in enumerate(tokens)
            ]
            samples = np.sin(np.arange(int(3.2 * 24000)) * 0.05).astype("float32") * 0.1

            def complete(**request):
                text = request["messages"][1]["content"].split("Annotate this segment:\n", 1)[1]
                return {"choices": [{"message": {"content": text}}]}

            llm = SimpleNamespace(create_chat_completion=Mock(side_effect=complete))
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                with (
                    patch_family((zanoba_preparer_annotation, preparer_cli), "ensure_run_manifest"),
                    patch.object(zanoba_preparer_annotation, "_load_llm", return_value=llm),
                    patch.object(zanoba_preparer_runtime, "log_gpu_stats"),
                    patch.object(zanoba_preparer_annotation, "_calculate_chunk_snr", return_value=80),
                    self.assertLogs(zanoba_preparer_annotation.logger, "WARNING") as logs,
                ):
                    metadata = zanoba_preparer_annotation.annotate_chunks(
                        words,
                        "mock.gguf",
                        10.0,
                        samples,
                        source_state=source_state,
                        min_chunk_duration=1.0,
                        batch_size=1,
                        run_identity=identity,
                    )
            finally:
                os.chdir(previous_cwd)

            self.assertEqual(1, len(metadata))
            self.assertGreater(source_state["cursor"], 0)
            self.assertLess(source_state["cursor"] / len(source_state["orig_match"]), 0.60)
            warning_text = "\n".join(logs.output)
            self.assertIn("Low source coverage", warning_text)
            self.assertIn(
                "the source text likely contains more content than this audio file",
                warning_text,
            )
            self.assertNotIn("the EPUB likely contains", warning_text)


class PreparerMissingPathHintTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = _write_wav(self.root / "book.wav", seconds=1.5)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"fixture")

    def _make_args(self, source_path):
        return SimpleNamespace(
            audio=self.audio,
            model=str(self.model),
            fallback_model=None,
            source=source_path,
            phase="asr",
        )

    def test_validate_inputs_distinguishes_missing_source_path_from_directory(self):
        previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous_cwd)

        # Missing relative path -> _missing_path_hint with resolved path, CWD, and hint.
        rel_missing = "missing_notes.md"
        with (
            patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")),
            self.assertLogs(preparer_cli.logger, "ERROR") as logs,
            self.assertRaises(SystemExit) as caught,
        ):
            preparer_cli.validate_inputs(self._make_args(rel_missing))
        self.assertEqual(1, caught.exception.code)
        rel_text = "\n".join(logs.output)
        self.assertIn("--source: file not found", rel_text)
        self.assertIn(f"requested        : {rel_missing}", rel_text)
        self.assertIn(f"resolved to      : {os.path.abspath(rel_missing)}", rel_text)
        self.assertIn(f"current dir      : {os.getcwd()}", rel_text)
        self.assertIn("hint: pass an absolute path", rel_text)
        self.assertNotIn("--source: not a regular file:", rel_text)

        # Missing absolute path -> _missing_path_hint without redundant resolved/relative hint.
        abs_missing = str(self.root / "missing_abs.txt")
        with (
            patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")),
            self.assertLogs(preparer_cli.logger, "ERROR") as logs,
            self.assertRaises(SystemExit) as caught,
        ):
            preparer_cli.validate_inputs(self._make_args(abs_missing))
        self.assertEqual(1, caught.exception.code)
        abs_text = "\n".join(logs.output)
        self.assertIn("--source: file not found", abs_text)
        self.assertIn(f"requested        : {abs_missing}", abs_text)
        self.assertIn(f"current dir      : {os.getcwd()}", abs_text)
        self.assertNotIn("resolved to      :", abs_text)
        self.assertNotIn("hint: pass an absolute path", abs_text)
        self.assertNotIn("--source: not a regular file:", abs_text)

        # Existing directory -> exact non-regular-file refusal, not file-not-found hint.
        for dirname in ("folder.txt", "folder.md", "folder.epub"):
            folder = self.root / dirname
            folder.mkdir()
            with (
                self.subTest(dirname=dirname),
                patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")),
                self.assertLogs(preparer_cli.logger, "ERROR") as logs,
                self.assertRaises(SystemExit) as caught,
            ):
                preparer_cli.validate_inputs(self._make_args(str(folder)))
            self.assertEqual(1, caught.exception.code)
            dir_text = "\n".join(logs.output)
            self.assertIn(f"--source: not a regular file: {folder}", dir_text)
            self.assertNotIn("--source: file not found", dir_text)
            self.assertNotIn("hint: pass an absolute path", dir_text)


if __name__ == "__main__":
    unittest.main()
