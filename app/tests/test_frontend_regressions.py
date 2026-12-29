from tests.test_support import assert_file_lock_released
import base64
import importlib.util
import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch
from urllib.parse import unquote

import config_settings
import three_pass_generate as tp
import utils
from fastapi.testclient import TestClient
from tests.frontend_source import build_frontend_js_dir, read_core_source

# Frontend JS was split out of index.html's one inline <script> into a few
# static/js/app-*.js files (kept in their original relative order) to reduce
# merge-conflict surface on high-churn areas (training/review, voice lab).
# This helper reproduces the pre-split "one big string" view so every existing
# string-presence assertion below keeps working unchanged against the split
# files, without each test needing to know about the new layout.
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_FRONTEND_JS_FILES = (
    "app-core.js", "app-eris-setup.js", "app-eris-book-state.js",
    "app-eris-script-source.js", "app-eris-script-pickers.js",
    "app-eris-script-generate.js", "app-eris-script-runs.js",
    "app-eris-script-batch.js", "app-eris-review.js", "app-eris-cast-list.js",
    "app-eris-personas.js", "app-eris-voice-roster.js",
    "app-eris-voice-cards.js", "app-eris-voice-actions.js",
    "app-eris-voice-suggestions.js", "app-eris-cast-series.js",
    "app-eris-voice-states.js", "app-eris-voice-save.js",
    "app-eris-progress-bars.js", "app-eris-editor-integrity.js",
    "app-eris-editor.js", "app-eris-playback.js", "app-eris-export.js",
    "app-eris-task-polling.js",
    "app-scripts.js", "app-training.js",
    "app-kishirika-dataset.js", "app-kishirika-system-stats.js",
    "app-kishirika-preparer.js", "app-workbench.js", "app-voicelab.js",
    "app-reports.js", "app-help.js",
)


def _read_frontend_source():
    html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = "".join((_STATIC_DIR / "js" / name).read_text(encoding="utf-8")
                 for name in _FRONTEND_JS_FILES)
    return html + js


def _strip_css_comments(source):
    """Drop /* ... */ blocks so a commented-out rule cannot pass a presence check."""
    return re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)


class FrontendJsSplitTests(unittest.TestCase):
    def test_split_js_files_exist_are_referenced_in_order_and_non_empty(self):
        # The split files must exist, be non-empty, and be referenced by
        # index.html as plain <script src> tags (no defer/async/module — those
        # would change execution-order semantics relative to the original
        # single inline block) in the exact original relative order.
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        positions = []
        for name in _FRONTEND_JS_FILES:
            path = _STATIC_DIR / "js" / name
            self.assertTrue(path.is_file(), f"missing {path}")
            self.assertGreater(path.stat().st_size, 0, f"{path} is empty")
            tag = f'src="/static/js/{name}?v=__APP_BUILD__"'
            self.assertIn(tag, html)
            self.assertNotIn(f'defer src="/static/js/{name}',
                             html.replace(tag, tag))  # no defer on this tag
            positions.append(html.index(tag))
        self.assertEqual(positions, sorted(positions),
                         "script tags must appear in the original file order")
        for name in _FRONTEND_JS_FILES:
            self.assertNotIn(f'<script src="/static/js/{name}" defer', html)
            self.assertNotIn(f'<script src="/static/js/{name}" async', html)
            self.assertNotIn(f'type="module" src="/static/js/{name}"', html)

    def test_cross_file_forward_reference_lands_in_a_later_script_tag(self):
        # reattachRunningPollers (app-workbench.js, called at page-init time,
        # behind an awaited network fetch) calls pollVoicelab, which is defined
        # in app-voicelab.js — a chunk loaded AFTER app-workbench.js. This is
        # safe only because the call happens after the await resolves, by which
        # point every <script> tag has already finished loading (see plan for
        # the full reasoning) — and only because app-voicelab.js is still
        # ordered after app-workbench.js. This test pins that ordering so a
        # future reshuffle can't silently break the forward reference.
        workbench = (_STATIC_DIR / "js" / "app-workbench.js").read_text(encoding="utf-8")
        voicelab = (_STATIC_DIR / "js" / "app-voicelab.js").read_text(encoding="utf-8")
        self.assertIn("pollVoicelab();", workbench)
        self.assertRegex(voicelab, r"\bfunction\s+pollVoicelab\s*\(")
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertLess(html.index("app-workbench.js"), html.index("app-voicelab.js"))


class FrontendTests(unittest.TestCase):
    def test_voice_cards_expose_age_version_generation(self):
        frontend = _read_frontend_source()
        for required in (
                "Generate age version", "generateAgeVersion(this)",
                "age_group: values.name", "/api/generate_personas"):
            self.assertIn(required, frontend)

    def test_narrator_preview_uses_inline_scenario_selectors(self):
        frontend = _read_frontend_source()
        for required in (
                'id="narrator-focus"', 'id="narrator-version"',
                "updateNarratorPreviewFields", "window._voicesNames",
                "focus_speaker: focus", "narrator_version: version"):
            self.assertIn(required, frontend)
        self.assertNotIn("window.prompt('Focus character (optional):')", frontend)
        self.assertNotIn("window.prompt('Narrator version ID (optional):')", frontend)

    def test_chapter_presets_can_be_imported_and_exported(self):
        frontend = _read_frontend_source()
        for required in (
                "exportChapterTemplatePresets", "importChapterTemplatePresets",
                "alexandria-chapter-presets.json", "chapter-preset-import",
                "no valid presets found"):
            self.assertIn(required, frontend)

    def test_persona_failure_opens_manual_recovery(self):
        frontend = _read_frontend_source()
        for required in (
                "const failed = isTaskFailed(status)",
                "recoveryPanel.open = true",
                "persona-recovery-context",
                "Stage: persona generation",
                "manual recovery is available"):
            self.assertIn(required, frontend)

    def test_review_failure_shows_downloadable_recovery_details(self):
        frontend = _read_frontend_source()
        for required in (
                'id="review-recovery-panel"', "function _onReviewDone(status)",
                "/api/logs/review?download=true", "Inspect the log"):
            self.assertIn(required, frontend)

    def test_batch_review_and_nickname_failures_share_recovery_details(self):
        frontend = _read_frontend_source()
        for required in (
                'id="review-batch-recovery-panel"',
                'id="nickname-recovery-panel"',
                "_showTaskRecoveryPanel('review-batch-recovery-panel'",
                "_showTaskRecoveryPanel('nickname-recovery-panel'"):
            self.assertIn(required, frontend)

    def test_batch_script_failures_show_recovery_details(self):
        frontend = _read_frontend_source()
        self.assertIn('id="script-batch-recovery-panel"', frontend)
        self.assertIn("_showTaskRecoveryPanel('script-batch-recovery-panel'", frontend)

    def test_saved_script_audit_surfaces_nonprose_validation_state(self):
        frontend = _read_frontend_source()
        for required in ("saved-script-preflight", "auditSavedScript",
                         "nonprose_speech_risk", "details.validation",
                         "/preflight`, {}"):
            self.assertIn(required, frontend)

    def test_voicelab_requires_visible_preflight_before_start(self):
        frontend = _read_frontend_source()
        for required in ("vl-preflight", "/api/voicelab/preflight",
                         "renderVoicelabPreflight", "preflight.preflight_id"):
            self.assertIn(required, frontend)

    def test_voicelab_health_dashboard_is_rendered_and_wired(self):
        frontend = _read_frontend_source()
        for required in ("vl-health", "vl-health-body", "renderVoicelabHealth",
                         "refreshVoicelabHealth", "/api/voicelab/health",
                         "openLoraModelsTab", "pending_recovery"):
            self.assertIn(required, frontend)

    def test_voicelab_diagnostics_actions_are_present_and_sanitized(self):
        frontend = _read_frontend_source()
        for required in ("copyVoicelabDiagnostics", "downloadVoicelabDiagnostics",
                         "/api/voicelab/diagnostics", "Copy diagnostics",
                         "Download diagnostics"):
            self.assertIn(required, frontend)

    def test_review_summary_and_health_eta_are_rendered(self):
        frontend = _read_frontend_source()
        for required in ("renderReviewSummary", "review_summary", "human review",
                         "prefer candidate", "active.eta_seconds", "left"):
            self.assertIn(required, frontend)

    def test_stale_build_banner_is_wired_without_a_new_timer(self):
        frontend = _read_frontend_source()
        for required in ('name="app-build"', "__APP_BUILD__", "stale-build-banner",
                         "PAGE_BUILD", "checkStaleBuild", "location.reload()"):
            self.assertIn(required, frontend)
        # The check must piggyback on the existing stats poll, adding no timer:
        # checkStaleBuild is called from updateSystemStats, and there is no new
        # setInterval referencing it.
        self.assertIn("checkStaleBuild(runtime.short_revision)", frontend)
        self.assertNotIn("setInterval(checkStaleBuild", frontend)

    def test_runtime_build_and_package_versions_are_visible_in_navbar(self):
        frontend = _read_frontend_source()
        for required in ("sys-build", "sys-build-val", "stats.runtime",
                         "runtime.short_revision", "runtime.packages",
                         "Revision unavailable"):
            self.assertIn(required, frontend)
        # Above 1600px the badges lose their compaction, which needs room the
        # 1320px-capped .container never provides, so the bar follows the page
        # content width instead of wrapping onto a second row. Comments are
        # stripped so a commented-out rule cannot satisfy this; it still pins
        # active-CSS presence only — the one-row fit is a browser measurement.
        self.assertRegex(
            _strip_css_comments(frontend),
            r"@media\s*\(min-width:\s*1600px\)\s*\{[^}]*"
            r"\.navbar\s*>\s*\.container\s*\{[^}]*max-width:\s*85%",
        )

    def test_lora_candidate_comparison_is_advisory_and_separate_from_promotion(self):
        frontend = _read_frontend_source()
        for required in (
                "lora-comparison-panel", "openLoraCandidateComparison",
                "/comparison", "Advisory only", "Production", "Candidate",
                "promoteLoraCandidate"):
            self.assertIn(required, frontend)

    def test_blind_human_review_is_present_and_kept_separate_from_automated(self):
        frontend = _read_frontend_source()
        for required in ("openLoraBlindReview", "submitLoraBlindReview",
                         "renderBlindReviewResult", "openLoraReviewHistory",
                         "clearLoraReviewHistory", "/review/session",
                         "/reviews", "Identities are hidden until you submit",
                         "Automated recommendation (separate)",
                         # Submit disables itself so a double-click can't fire twice.
                         'id="btn-blind-submit"', "submitBtn.disabled = true"):
            self.assertIn(required, frontend)

    def test_lora_candidate_lifecycle_summary_is_rendered(self):
        frontend = _read_frontend_source()
        for required in ("renderCandidateSummary", "candidate_summary",
                         "awaiting evaluation", "candidate promoted",
                         "duplicate skipped", "production unchanged"):
            self.assertIn(required, frontend)

    def test_script_ui_reuses_uploads_and_sends_collision_policy(self):
        frontend = _read_frontend_source()
        for required in (
                "existing-upload-select", "script-existing-uploads", "/api/uploads/select",
                "script-collision-policy", "collision_policy: collisionPolicy",
                "/api/generate_script/batch/preflight", "Largest predicted request",
                "scriptBatchSelectAll(true)", "scriptBatchSelectAll(false)",
                "scriptBatchSort('num-asc')", "scriptBatchSort('reverse')",
                "script-batch-selected-count", "Failed books may have validated checkpoints",
                "completed, {failed} failed, {cancelled} cancelled",
                # Checkboxes instead of a native <select multiple> - selecting a
                # subset normally requires ctrl/shift-click, unusable over a
                # remote-desktop session with no modifier keys.
                "script-batch-upload-check", "renderScriptBatchUploads",
                # Toggle for stripping known non-narrative compiler front matter
                # (translator's notes / tables of contents) before generation.
                "script-strip-front-matter", "_isStripFrontMatterChecked",
                "strip_front_matter: _isStripFrontMatterChecked()"):
            self.assertIn(required, frontend)

        # Single generation, batch generation, book sample preflight and the
        # cast-list build all forward the same front-matter toggle, so a cast
        # is built from the same text generation receives.
        self.assertEqual(4, frontend.count("strip_front_matter: _isStripFrontMatterChecked()"))

        sort_start = frontend.index("window.scriptBatchSort =")
        sort_end = frontend.index("window.cancelBatchScript", sort_start)
        sort_function = frontend[sort_start:sort_end]
        self.assertIn("_sortScriptList(sortable, mode)", sort_function)
        self.assertIn("renderScriptBatchUploads();", sort_function)
        self.assertIn("replace(/_\\d+$/, '')", sort_function)
        self.assertIn("onScriptBatchFilesChange();", sort_function)

    def test_launcher_contracts_cover_dynamic_ports_failures_and_rocm_constraints(self):
        root = Path(__file__).resolve().parent.parent.parent
        start = (root / "start.js").read_text(encoding="utf-8")
        start_llm = (root / "start_llm.js").read_text(encoding="utf-8")
        install = (root / "install.js").read_text(encoding="utf-8")
        self.assertIn('port: "{{port}}"', start)
        self.assertIn('ALEXANDRIA_PORT: "{{local.port}}"', start)
        self.assertIn('PYTHONUNBUFFERED: "1"', start)
        self.assertIn('url: "{{input.event[1]}}"', start)
        self.assertIn("ModuleNotFoundError", start)
        self.assertIn("Address already in use", start)
        self.assertIn("Application startup failed", start)
        self.assertIn("break: true", start)
        self.assertIn('method: "script.return"', start_llm)
        self.assertIn("triton-rocm", install)

        readme = (root / "README.md").read_text(encoding="utf-8")
        for diagnostic in ("logs/api/start.js/latest", "logs/sessions/",
                           "Get Help", "navbar build label"):
            self.assertIn(diagnostic, readme)

    def test_issue_templates_link_only_to_this_repository(self):
        root = Path(__file__).resolve().parent.parent.parent
        repository = "on22s/alexandria-audiobook2"
        github_link = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
        templates = sorted((root / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
        self.assertTrue(templates)
        for template in templates:
            for linked_repository in github_link.findall(template.read_text(encoding="utf-8")):
                self.assertEqual(repository, linked_repository,
                                 f"{template.name} links to {linked_repository}")

    def test_readme_docs_wiki_links_point_at_existing_files(self):
        root = Path(__file__).resolve().parent.parent.parent
        wiki_link = re.compile(r"\]\((docs/wiki/[^)\s]+)\)")
        checked = 0
        for name in ("README.md", "README_ES.md", "README_CN.md", "README_JA.md"):
            readme = (root / name).read_text(encoding="utf-8")
            for target in wiki_link.findall(readme):
                path = unquote(target.split("#", 1)[0])
                self.assertTrue((root / path).is_file(),
                                f"{name} links to missing {path}")
                checked += 1
        self.assertTrue(checked)

    def test_readme_api_examples_do_not_reference_removed_routes(self):
        root = Path(__file__).resolve().parent.parent.parent
        for name in ("README.md", "docs/wiki/API-Reference.md"):
            text = (root / name).read_text(encoding="utf-8")
            for removed in ("/api/parse_voices", "/api/lora/generate_dataset",
                            "/api/voice_design/delete/", "/api/status/script_generation"):
                self.assertNotIn(removed, text, name)

    def test_docker_image_includes_root_runtime_dependencies(self):
        root = Path(__file__).resolve().parent.parent.parent
        dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
        for required in ("gpu_stats.py", "persona_prompts.txt", "alexandria_alignment.py",
                         "alexandria_preparer_rocm_compatible.py", "llm_enricher.py",
                         "COPY tools/voice_lab/ /alexandria/tools/voice_lab/"):
            self.assertIn(required, dockerfile)
        for name in ("audit_voice_datasets.py", "voice_analysis.py", "batch_train_lora.py",
                     "evaluate_lora.py", "voice_profiler.py", "name_voices.py"):
            self.assertTrue((root / "tools" / "voice_lab" / name).is_file())

    def test_docker_mounts_single_persistent_runtime_root(self):
        root = Path(__file__).resolve().parent.parent.parent
        dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
        compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("ALEXANDRIA_DATA_DIR=/alexandria/runtime", dockerfile)
        self.assertIn("./data/runtime:/alexandria/runtime", compose)
        self.assertIn('127.0.0.1:4200:4200', compose)
        self.assertNotIn('- "4200:4200"', compose)

    def test_basic_auth_middleware_guards_api_and_mounted_files(self):
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        spec = importlib.util.spec_from_file_location("authenticated_test_app", app_path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {
            "ALEXANDRIA_AUTH_USERNAME": "reviewer",
            "ALEXANDRIA_AUTH_PASSWORD": "secret",
        }):
            spec.loader.exec_module(module)

        client = TestClient(module.app)
        credentials = base64.b64encode(b"reviewer:secret").decode()
        headers = {"Authorization": f"Basic {credentials}"}
        for path in ("/api/status/eta", "/static/index.html",
                     "/voicelines/missing.wav", "/lora_models/missing.wav"):
            with self.subTest(path=path):
                self.assertEqual(401, client.get(path).status_code)
                self.assertNotEqual(401, client.get(path, headers=headers).status_code)

    def test_frontend_wires_preparer_duration_and_lora_cancel(self):
        html = _read_frontend_source()
        self.assertIn("min_chunk_duration: getNumFieldValue('prep-min-chunk-duration', 2)", html)
        self.assertIn("id=\"btn-lora-cancel\"", html)
        self.assertIn("/api/lora/train/cancel", html)
        self.assertIn("promoteLoraCandidate", html)
        self.assertIn("/promote`, {expected_candidate_id: candidateId}", html)
        self.assertIn("rollbackLoraPromotion", html)
        self.assertIn("/rollback-promotion`, {}", html)
        self.assertIn("recoverLoraCheckpointSwap", html)
        self.assertIn("/recover-checkpoint-swap`, {}", html)
        self.assertIn("deleteLoraRollbackBackup", html)
        self.assertIn("/api/lora/backups", html)
        self.assertIn("/rollback-backup`, { method: 'DELETE' }", html)
        self.assertNotIn("id=\"prep-skip-annotation\"", html)

    def test_frontend_renders_config_warnings_as_text_and_refreshes_after_save(self):
        html = _read_frontend_source()
        self.assertIn('id="config-warning-banner"', html)
        self.assertIn('id="config-warning-msg"', html)
        start = html.index("function renderConfigWarnings(config)")
        end = html.index("function populateLlmInputs", start)
        renderer = html[start:end]
        self.assertIn("message.textContent", renderer)
        self.assertNotIn("message.innerHTML", renderer)
        self.assertIn("renderConfigWarnings(config);", html)
        start = html.index("async function refreshSavedConfigFeedback(")
        refresh = html[start:html.index("window.savePromptPreset =", start)]
        self.assertIn("renderConfigWarnings(config);", refresh)
        start = html.index("document.getElementById('config-form').addEventListener")
        save = html[start:html.index("// --- Script Tab ---", start)]
        self.assertLess(save.index("await saveConfigPayload(config, async () =>"), save.index("await refreshSavedConfigFeedback(true)"))

    def test_script_tab_activity_line_shares_the_markers_with_the_pipeline(self):
        """One wording in three places: the pipeline prints it, the ETA parser
        reads cur/total from it, and the page's activity line matches it."""
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        pipeline = (Path(__file__).resolve().parent.parent / "three_pass_generate.py").read_text(encoding="utf-8")
        retry = (Path(__file__).resolve().parent.parent / "badigadi_llm.py").read_text(encoding="utf-8")
        self.assertIn('id="script-activity"', html)
        self.assertIn("function renderActivity(", js)
        self.assertEqual({"script", "review", "nicknames", "cast_list"},
                         set(re.findall(r"pollScriptLogs\('(\w+)'", js)))
        self.assertIn("'script-logs', status => {", js)
        self.assertIn("}, 'script-activity', scriptRunToken, initialStatus);", js)
        self.assertEqual({1: "split", 2: "speakers", 3: "delivery"}, tp.STEP_NAMES)
        # {piece} is " (part k)" for later pieces of a split window (#1925).
        self.assertIn('print(f"Step {step} ({STEP_NAMES[step]}): {unit} {number} of {total}{piece} - asking the model"', pipeline)
        self.assertIn(r"Step \d \([a-z]+\): ", js)   # the activity line's regex literal
        self.assertIn('return f"Retrying... (attempt {attempt + 2} of {max_retries + 1})"', retry)
        self.assertNotIn('print("Retrying...")', retry)
        self.assertIn("waiting on the model for", js)
        self.assertIn("status.eta.eta_seconds", js)
    def test_every_pause_button_is_greyed_by_the_capability_hook(self):
        """The hook disables buttons by selector; a Pause button wired any
        other way would still fail on click on Windows."""
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        self.assertIn("function applyPauseSupport(capabilities)", js)
        self.assertIn("applyPauseSupport(config.capabilities);", js)
        selector = re.search(r"querySelectorAll\('button\[onclick\^=\"(\w+)\"\]'\)", js)
        self.assertIsNotNone(selector)
        prefix = selector.group(1)
        pause_buttons = re.findall(r'<button\b[^>]*\bonclick="(\w+)\(\)"[^>]*>', html)
        pause_buttons = [name for name in pause_buttons if "pause" in name.lower()]
        self.assertEqual(6, len(pause_buttons))
        self.assertTrue(all(name.startswith(prefix) for name in pause_buttons), pause_buttons)
        self.assertIn("Use Cancel", js)

    def test_every_copy_button_goes_through_the_clipboard_fallback(self):
        """navigator.clipboard is undefined outside a secure context (#594:
        every Copy button failed on a non-localhost host). One helper owns
        the modern API, the execCommand fallback and the manual-copy dialog;
        no caller may touch navigator.clipboard directly."""
        js = _read_frontend_source()
        self.assertIn("async function copyToClipboard(text", js)
        self.assertIn("document.execCommand('copy')", js)
        self.assertIn("await showManualCopy(text, what);", js)
        self.assertNotIn("window.prompt(", js)
        direct = [m.start() for m in re.finditer(r"navigator\.clipboard\.writeText", js)]
        helper_start = js.index("async function copyToClipboard(text")
        helper_end = js.index("function escapeHtml(str)")
        self.assertTrue(all(helper_start < i < helper_end for i in direct), direct)
        self.assertGreaterEqual(len(re.findall(r"await copyToClipboard\(", js)), 3)

    def test_start_over_button_sends_the_flag_and_generate_alone_resumes(self):
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        self.assertIn('id="btn-gen-script-fresh"', html)
        self.assertIn("start_over: startOver,", js)
        self.assertIn("_scriptStartOver = true;", js)
        self.assertIn("Discard the saved progress for this text", js)

    def test_start_over_while_running_cancels_first_then_waits(self):
        """#613: the server answers 409 while a run is active; the click must
        cancel, wait for the task to stop, and only then generate."""
        js = _read_frontend_source()
        start = js.index("btn-gen-script-fresh').addEventListener")
        block = js[start:js.index("btn-gen-script').addEventListener", start)]
        self.assertIn("await API.get('/api/status/script')", block)
        self.assertIn("Cancel the current run, discard its saved progress", block)
        stop = block.index("await stopScriptForRestart(claimId,")
        go = block.index("btn-gen-script').click()")
        self.assertLess(stop, go)
        helper = js[js.index("async function stopScriptForRestart("):start]
        self.assertLess(helper.index("API.post('/api/generate_script/cancel'"),
                        helper.index("await waitForScriptToStop(claimId,"))
        self.assertIn("The run has not stopped yet", block)
    def test_manual_transport_is_selectable_and_the_panel_is_wired(self):
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        select = re.search(r'<select[^>]*id="llm-transport"[^>]*>(.*?)</select>', html, re.S)
        self.assertIsNotNone(select)
        options = re.findall(r'<option value="([^"]+)"', select.group(1))
        self.assertEqual(config_settings.LLMConfig.model_json_schema()["properties"]["transport"]["enum"], options)
        for element in ("manual-llm-panel", "manual-llm-prompt", "manual-llm-reply", "manual-llm-submit"):
            self.assertIn(f'id="{element}"', html)
        self.assertIn("transport: document.getElementById('llm-transport').value", js)
        self.assertIn("document.getElementById('llm-transport').value = p.transport", js)
        self.assertIn("async function renderManualRequest(status, taskName)", js)
        self.assertIn("if (activityId) { renderManualRequest(status, taskName); }", js)
        self.assertIn("await copyToClipboard(manualPromptText(req), t('core.copy.subject-prompt', 'Prompt'))", js)
        self.assertIn("API.post('/api/manual_llm/response'", js)

    def test_voices_scope_control_drives_personas_and_suggestions(self):
        """#602: one scope select feeds both runs; an "all" run offers to save
        the current voices to the library first and does not start if that
        save fails."""
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        self.assertIn('id="voices-scope"', html)
        self.assertIn('id="voices-keep-in-library"', html)
        self.assertIn("new_only: newOnly", js)
        self.assertIn("only_unset: onlyUnset", js)
        self.assertIn("refreshVoicesScope();", js)
        personas = js[js.index("async function generatePersonas()"):js.index("API.post('/api/generate_personas'", js.index("async function generatePersonas()"))]
        self.assertIn("keepCurrentVoicesIfAsked()", personas)
        self.assertIn("return; }", personas)
        keep = js[js.index("async function keepCurrentVoicesIfAsked()"):js.index("async function generatePersonas()")]
        self.assertIn("API.post('/api/voice_library/save'", keep)
        self.assertIn("return false;", keep)

    def test_keep_current_voices_stops_on_a_busy_library_but_not_on_an_existing_cast(self):
        """Both answers are 409. Only the unkeyed duplicate-cast refusal means
        the cast exists; a keyed busy refusal must not go on to save."""
        import subprocess
        script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const body=source.slice(source.indexOf('async function keepCurrentVoicesIfAsked()'),source.indexOf('async function generatePersonas()'));
async function run(castError){
 const posts=[],errors=[];
 const el={style:{display:''},checked:true};
 const ctx={document:{getElementById:()=>el},_voicesScopeState:()=>({have:['ALICE']}),_keepCastName:()=>'Keep',
  t:(k,f)=>f,showToast(){},showActionError:(...a)=>errors.push(a),
  API:{post:async(url,data)=>{posts.push(url);if(url.endsWith('/casts')&&castError){throw castError;}return {ok:true};}}};
 vm.createContext(ctx);vm.runInContext(body+';this.keep=keepCurrentVoicesIfAsked;',ctx);
 return {result:await ctx.keep(),posts,errors};
}
(async()=>{
 const dup=Object.assign(new Error("Cast 'Keep' already exists."),{status:409});
 let r=await run(dup);
 assert.strictEqual(r.result,true);
 assert.deepStrictEqual(r.posts,['/api/voice_library/casts','/api/voice_library/save']);
 const busy=Object.assign(new Error('busy'),{status:409,messageKey:'error.voice.library_busy'});
 r=await run(busy);
 assert.strictEqual(r.result,false);
 assert.deepStrictEqual(r.posts,['/api/voice_library/casts']);
 assert.strictEqual(r.errors.length,1);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', script, str(build_frontend_js_dir(_STATIC_DIR) / 'app-core.js')],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_snapshot_button_shows_with_the_run_and_posts_a_name(self):
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        self.assertIn('id="btn-snapshot-script"', html)
        self.assertIn("API.post('/api/generate_script/snapshot', { name })", js)
        # #612: one rule, on every status tick, instead of per-path toggles that
        # the Resume-failed-run path (manual recovery) never had.
        self.assertIn("function syncSnapshotButton(status)", js)
        self.assertIn("if (taskName === 'script') { syncSnapshotButton(status); }", js)
        self.assertEqual(1, js.count("getElementById('btn-snapshot-script')"),
                         "the button's visibility must be decided in one place")
        self.assertNotIn("_snap.style.display", js)

    def test_voice_change_points_are_reachable_from_the_editor_and_survive_a_save(self):
        js = _read_frontend_source()
        self.assertIn('onclick="voiceChangesHere(${chunk.id})"', js)
        self.assertIn("API.post(`/api/voices/${encodeURIComponent(speaker)}/style_timeline`", js)
        self.assertIn("renderStyleTimeline(voice.name, config)", js)
        # Exercise metadata preservation rather than require a particular key whitelist.
        import subprocess
        script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const indexStart=source.indexOf('function getLoraModelsById(');const indexHelper=indexStart>=0?source.slice(indexStart,source.indexOf('async function suggestVoices(',indexStart)):'';
const cardHelpers=source.slice(source.indexOf('function getVoiceCardMetadata('),source.indexOf('function createVoiceCard('));
const code=indexHelper+cardHelpers+source.slice(source.indexOf('function collectVoiceConfig()'),source.indexOf('function onVoiceReadyChange('));
const timeline=[{from_index:0,character_style:'Warm'},{from_index:8,from_uid:'row/8',display_index:10,character_style:'Tense'}];
const metadata={type:'custom',voice:'Ryan',style_timeline:timeline,seed:0};
const before=JSON.stringify(metadata);
const fields={'.voice-type:checked':{value:'custom'},'.voice-select':{value:'Aiden'},'.character-style':{value:'Calm'}};
const card={dataset:{voice:'ALICE'},querySelector:selector=>fields[selector]||null};
const context={window:{_voicesByName:{ALICE:{config:metadata}}},document:{querySelectorAll:()=>[card]}};
vm.runInNewContext(code,context);
const collected=JSON.parse(JSON.stringify(context.collectVoiceConfig()));
assert.deepStrictEqual(collected.ALICE.style_timeline,timeline);
assert.strictEqual(collected.ALICE.voice,'Aiden');
assert.strictEqual(collected.ALICE.seed,'0');
assert.strictEqual(JSON.stringify(metadata),before);
const calls=[], posts=[];
Object.assign(context, {
 currentBookFilename:'synthetic', showPresetEditor:async()=>({name:'Warm'}),
 URLSearchParams, _voiceCardsBookToken:'b'.repeat(64), _voiceSaveSnapshot:{book_token:'b'.repeat(64)},
 formatUiSafetyText:(_key,text)=>text, t:(_key,text)=>text,
 applyConfirmedVoiceRemoval:async(_button,_message,action)=>action(),
 API:{post:async(url,data)=>posts.push({url,data}),del:async url=>calls.push(url)},
 loadVoices:async()=>calls.push('refresh'), showToast:()=>{},
 showActionError:(_message,error)=>{throw error;}
});
context.document.querySelector=()=>({querySelector:()=>({value:'ALICE'})});
const removeStart=source.indexOf('function getStyleTimelineActionIndex(');
const editorStart=source.indexOf('async function voiceChangesHere(');
vm.runInContext(source.slice(removeStart,source.indexOf('// Voices tab:',removeStart))
 +source.slice(editorStart,source.indexOf('function collectVoiceConfig(',editorStart)),context);
(async()=>{
 await context.voiceChangesHere(0);
 assert.deepStrictEqual(JSON.parse(JSON.stringify(posts)),[
  {url:'/api/voices/ALICE/style_timeline',data:{from_index:0,character_style:'Warm'}}
 ]);
 assert.deepStrictEqual(calls.splice(0),['refresh']);
 await context.removeStylePoint('ALICE',0);
 const legacy=new URL(calls[0],'http://test');
 assert.strictEqual(legacy.pathname,'/api/voices/ALICE/style_timeline/0');
 assert.strictEqual(legacy.searchParams.get('legacy_only'),'true');
 assert.strictEqual(legacy.searchParams.get('book_token'),'b'.repeat(64));
 assert.strictEqual(calls.splice(0)[1],'refresh');
 await context.removeStylePoint('ALICE',8,null,'row/8',10);
 const request=new URL(calls[0],'http://test');
 assert.strictEqual(request.pathname,'/api/voices/ALICE/style_timeline/8');
 assert.strictEqual(request.searchParams.get('from_uid'),'row/8');
 assert.strictEqual(request.searchParams.get('book_token'),'b'.repeat(64));
 assert.strictEqual(calls[1],'refresh');
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', script, str(build_frontend_js_dir(_STATIC_DIR) / 'app-core.js')],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_dialogue_detection_select_offers_exactly_the_config_modes(self):
        """A select whose options drift from the pydantic Literal saves a value
        the API refuses, or hides one it accepts."""
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        select = re.search(r'<select[^>]*id="tp-segmentation"[^>]*>(.*?)</select>', html, re.S)
        self.assertIsNotNone(select)
        options = re.findall(r'<option value="([^"]+)"', select.group(1))
        schema = config_settings.GenerationConfig.model_json_schema()
        self.assertEqual(schema["properties"]["three_pass_segmentation"]["enum"], options)
        self.assertNotIn("tp-presegment-quotes", html)
        js = _read_frontend_source()
        self.assertIn("three_pass_segmentation", js)
        self.assertNotIn("three_pass_presegment_quotes", js)

    def test_fidelity_gate_controls_are_strict_by_default_and_saved(self):
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        for control, field in (
                ("tp-quoted-must-be-spoken", "three_pass_quoted_must_be_spoken"),
                ("tp-unquoted-must-be-narrator", "three_pass_unquoted_must_be_narrator")):
            tag = re.search(rf'<input\b[^>]*id="{control}"[^>]*>', html)
            self.assertIsNotNone(tag)
            self.assertIn("checked", tag.group(0))
            self.assertIn(field, js)
            self.assertIn(f"getElementById('{control}').checked", js)

    def test_keep_whole_batch_switch_is_off_by_default_and_saved(self):
        """#729: opt-in only - the A/B could not rule out an accuracy cost."""
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = _read_frontend_source()
        tag = re.search(r'<input\b[^>]*id="tp-keep-whole-batch"[^>]*>', html)
        self.assertIsNotNone(tag)
        self.assertNotIn("checked", tag.group(0))
        self.assertIn("three_pass_keep_whole_batch: document.getElementById('tp-keep-whole-batch').checked", js)
        self.assertIn("getElementById('tp-keep-whole-batch').checked = g.three_pass_keep_whole_batch === true", js)

    def test_frontend_config_controls_match_backend_schema(self):
        html = _read_frontend_source()
        input_tags = {
            match.group(1): match.group(0)
            for match in re.finditer(r'<input\b[^>]*\bid="([^"]+)"[^>]*>', html)
        }
        mappings = {
            "parallel-workers": (config_settings.TTSConfig, "parallel_workers"),
            "tts-max-new-tokens": (config_settings.TTSConfig, "max_new_tokens"),
            "sub-batch-min-size": (config_settings.TTSConfig, "sub_batch_min_size"),
            "sub-batch-ratio": (config_settings.TTSConfig, "sub_batch_ratio"),
            "sub-batch-max-items": (config_settings.TTSConfig, "sub_batch_max_items"),
            "pause-between-speakers": (config_settings.TTSConfig, "pause_between_speakers_ms"),
            "pause-same-speaker": (config_settings.TTSConfig, "pause_same_speaker_ms"),
            # generation.chunk_size has no control: it drives only the legacy
            # generate_script.py CLI, and the UI runs three-pass everywhere.
            "tp-chunk-size": (config_settings.GenerationConfig, "three_pass_chunk_size"),
            "tp-attribute-batch-size": (config_settings.GenerationConfig, "three_pass_attribute_batch_size"),
            "tp-attribute-context-chars": (config_settings.GenerationConfig, "three_pass_attribute_context_chars"),
            "max-tokens": (config_settings.GenerationConfig, "max_tokens"),
            "temperature": (config_settings.GenerationConfig, "temperature"),
            "top-p": (config_settings.GenerationConfig, "top_p"),
            "top-k": (config_settings.GenerationConfig, "top_k"),
            "min-p": (config_settings.GenerationConfig, "min_p"),
            "presence-penalty": (config_settings.GenerationConfig, "presence_penalty"),
        }
        for control_id, (model, field_name) in mappings.items():
            with self.subTest(control_id=control_id):
                tag = input_tags[control_id]
                attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
                schema = model.model_json_schema()["properties"][field_name]
                self.assertEqual(float(schema["default"]), float(attrs["value"]))
                for schema_key, attr_name in (("minimum", "min"), ("maximum", "max")):
                    if schema_key in schema:
                        self.assertEqual(float(schema[schema_key]), float(attrs[attr_name]))
                    else:
                        self.assertNotIn(attr_name, attrs)
                step = float(attrs.get("step", "1"))
                self.assertGreater(step, 0)
                if schema["type"] == "integer":
                    self.assertTrue(step.is_integer())

        selects = {
            match.group(1): set(re.findall(r'<option\s+value="([^"]+)"', match.group(2)))
            for match in re.finditer(
                r'<select\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</select>', html, re.DOTALL
            )
        }
        app_mode = config_settings.AppConfig.model_json_schema()["properties"]["llm_mode"]
        tts_mode = config_settings.TTSConfig.model_json_schema()["properties"]["mode"]
        # the attribution prompt is chosen through the preset select (built-ins
        # are one per variant, rendered by JS); the schema enum and the module's
        # user-selectable variants must agree
        import attribution_prompt_variants
        variant = config_settings.GenerationConfig.model_json_schema()["properties"]["three_pass_attribute_prompt_variant"]
        self.assertEqual(set(variant["enum"]), set(attribution_prompt_variants.USER_VARIANTS))
        self.assertIn("prompt-preset-select", html)
        self.assertIn("prompt-example", html)
        self.assertIn("prompt-preview-panel", html)
        self.assertEqual(set(app_mode["enum"]), selects["llm-mode"])
        self.assertEqual(set(tts_mode["enum"]), selects["tts-mode"])
        self.assertIn(app_mode["default"], selects["llm-mode"])
        self.assertIn(tts_mode["default"], selects["tts-mode"])

    def test_check_basic_auth_accepts_and_rejects_credentials(self):
        make = lambda raw: "Basic " + base64.b64encode(raw.encode()).decode()
        # Correct credentials pass.
        self.assertTrue(utils.check_basic_auth(
            make("alexandria:secret"), "alexandria", "secret"))
        # Wrong password and wrong username both fail.
        self.assertFalse(utils.check_basic_auth(
            make("alexandria:wrong"), "alexandria", "secret"))
        self.assertFalse(utils.check_basic_auth(
            make("intruder:secret"), "alexandria", "secret"))
        # Malformed / missing inputs fail closed rather than raising.
        self.assertFalse(utils.check_basic_auth(
            make("nocolonhere"), "alexandria", "secret"))
        self.assertFalse(utils.check_basic_auth(
            "Basic !!!not-base64!!!", "alexandria", "secret"))
        self.assertFalse(utils.check_basic_auth(
            "Bearer " + base64.b64encode(b"alexandria:secret").decode(),
            "alexandria", "secret"))
        self.assertFalse(utils.check_basic_auth("", "alexandria", "secret"))


class VoiceCardScopeTests(unittest.TestCase):
    """createVoiceCard(voice, index) is one big template literal, so a name that is not bound
    there throws ReferenceError only when the function RUNS. `renderStyleTimeline(v.name, ...)`
    did exactly that from 2026-09-18 (#602/#603): `v` is bound only inside the `.map(v => ...)`
    arrows, not in the function itself, so every card threw, loadVoices() rejected, the Voices tab
    stayed empty and Load Script reported "v is not defined" (issue #692).

    These read the source, like the tests above: the suite has no JS runtime."""

    @staticmethod
    def _voice_card_body():
        lines = read_core_source(_STATIC_DIR).split("\n")
        start = next(i for i, l in enumerate(lines) if "function createVoiceCard(" in l)
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == "        }")
        return start + 1, lines[start:end + 1]

    def test_style_timeline_is_given_this_cards_own_voice_name(self):
        _, body = self._voice_card_body()
        text = "\n".join(body)
        self.assertIn("renderStyleTimeline(voice.name, config)", text)
        self.assertNotIn("renderStyleTimeline(v.name", text)

    def test_no_line_of_the_card_template_uses_v_without_binding_it(self):
        # `v` is a parameter of an arrow function, never of createVoiceCard itself, so a line that
        # uses it must also bind it (`v =>`) or it is a free variable that throws when the card renders.
        first, body = self._voice_card_body()
        free = re.compile(r"(?<![\w.$'\"`])v(?![\w$'\"`:])")
        bound = re.compile(r"\bv\s*=>|\(\s*v\s*[,)]")
        offenders = [(first + i, l.strip()[:100]) for i, l in enumerate(body)
                     if free.search(l) and not bound.search(l)]
        self.assertEqual([], offenders, "createVoiceCard uses `v` where nothing binds it")

    def test_the_binding_check_would_catch_the_original_line(self):
        # The instrument must reject the known-bad line and accept a properly bound one (Rule 21).
        free = re.compile(r"(?<![\w.$'\"`])v(?![\w$'\"`:])")
        bound = re.compile(r"\bv\s*=>|\(\s*v\s*[,)]")
        bad = "${renderStyleTimeline(v.name, config)}"
        ok = "${AVAILABLE_VOICES.map(v => `<option value=\"${v}\">${v}</option>`).join('')}"
        self.assertTrue(free.search(bad) and not bound.search(bad))
        self.assertTrue(free.search(ok) and bound.search(ok))


class BuiltinAdapterCollectionTests(unittest.TestCase):
    def test_actual_collector_and_http_save_retain_supported_builtin_path(self):
        import json
        import subprocess
        import tempfile
        from fastapi import FastAPI
        from routers import voices
        from tests.refactor_patch_helpers import patch_family
        from tests.voice_route_family import VOICE_ROUTE_MODULES
        script = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const start = source.indexOf('function collectVoiceConfig()');
const indexStart = source.indexOf('function getLoraModelsById(');
const indexHelper = indexStart >= 0 ? source.slice(indexStart, source.indexOf('async function suggestVoices(', indexStart)) : '';
const cardHelpers = source.slice(source.indexOf('function getVoiceCardMetadata('), source.indexOf('function createVoiceCard('));
const collector = indexHelper + cardHelpers + source.slice(start, source.indexOf('function onVoiceReadyChange(', start));
const cases = [
    [{id:'builtin',path:'builtin_models/path_only'}, 'builtin_models/path_only'],
    [{id:'builtin',adapter_path:'builtin_models/adapter_only'}, 'builtin_models/adapter_only'],
    [{id:'builtin',adapter_path:'builtin_models/explicit',path:'builtin_models/fallback'}, 'builtin_models/explicit'],
    [{id:'builtin',adapter_path:'',path:'builtin_models/fallback'}, 'builtin_models/fallback'],
    [{id:'builtin'}, ''], [null, '']
];
const results = [];
for (const [model, expected] of cases) {
    const fields = {'.alias-select':{value:''}, '.voice-type:checked':{value:'builtin_lora'},
        '.builtin-lora-select':{value:'builtin'}, '.builtin-lora-style':{value:'Measured'},
        '.voice-ready':{checked:true}};
    const card = {dataset:{voice:'ALICE'}, querySelector: selector => fields[selector]};
    const context = {window:{_loraModelsCache:model ? [model] : []},
        document:{querySelectorAll: () => [card]}};
    vm.runInNewContext(collector, context);
    const before = JSON.stringify(context.window);
    const config = context.collectVoiceConfig();
    assert.strictEqual(config.ALICE.adapter_path, expected);
    assert.strictEqual(config.ALICE.adapter_id, 'builtin');
    assert.strictEqual(config.ALICE.character_style, 'Measured');
    assert.strictEqual(config.ALICE.ready, true);
    assert.strictEqual(JSON.stringify(context.window), before);
    results.push(config);
}
console.log(JSON.stringify(results));
"""
        source = build_frontend_js_dir(_STATIC_DIR) / "app-core.js"
        result = subprocess.run(["node", "-e", script, str(source)], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
        configs = json.loads(result.stdout)
        app = FastAPI()
        app.include_router(voices.router)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "voice_config.json")
            untouched = {"type": "custom", "voice": "Ryan"}
            path.write_text(json.dumps({"OTHER": untouched}))
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(path)), TestClient(app) as client:
                for config in configs:
                    snapshot = client.get('/api/voice_config/snapshot').json()
                    response = client.post("/api/save_voice_config", json=config, params={k: snapshot[k] for k in ('revision', 'book_token')})
                    self.assertEqual(200, response.status_code, response.text)
                    saved = json.loads(path.read_text())
                    self.assertEqual(config["ALICE"]["adapter_path"], saved["ALICE"]["adapter_path"])
                    self.assertEqual("builtin", saved["ALICE"]["adapter_id"])
                    self.assertEqual(untouched, saved["OTHER"])
            assert_file_lock_released(str(path))


class LlmModeValidationTests(unittest.TestCase):
    def test_real_mode_handler_keeps_invalid_edits_and_reverts_selection(self):
        import subprocess
        script = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const code = source.slice(source.indexOf('function getConfigValidationError('), source.indexOf('function getIntListInput(')) + source.slice(source.indexOf('function populateLlmInputs('), source.indexOf('async function testLlmConnection('));
for (const previous of ['local','remote']) {
    for (const [field,value,diagnostic] of [
        ['llm-request-timeout','not-a-number','Request timeout'],
        ['llm-provider-headers','{broken','Custom headers'],
        ['llm-provider-extra-body','[]','Custom request body']
    ]) {
        const next = previous === 'local' ? 'remote' : 'local';
        const elements = {};
        function element(id) {
            if (!elements[id]) {
                let value = '';
                elements[id] = {attributes:{}, setAttribute(name,value){this.attributes[name]=String(value);}, getAttribute(name){return this.attributes[name] ?? null;}, hasAttribute(name){return name in this.attributes;}, style:{display:'original'}, innerHTML:'previous result', closest(){return null;}, focus(){this.focused=true;}, scrollIntoView(){}};
                Object.defineProperty(elements[id], 'value', {get() { return value; }, set(v) { value = String(v); }});
            }
            return elements[id];
        }
        const notifications = [];
        const context = {window:{}, currentLlmMode:previous, savedLlmMode:previous,
            llmProfiles:{local:{base_url:'local-url',model_name:'local-model'}, remote:{base_url:'remote-url',model_name:'remote-model'}},
            document:{getElementById:element}, showToast:(message,level) => notifications.push({message,level})};
        vm.createContext(context);
        vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'), context);
        vm.runInContext(code, context);
        context.populateLlmInputs(previous);
        element('llm-mode').value = next;
        element(field).value = value;
        element('llm-url').value = 'unsaved-' + previous;
        const originalProfiles = JSON.stringify(context.llmProfiles);
        const originalFields = Object.fromEntries(Object.entries(elements).map(([key,e]) => [key,e.value]));
        context.onLlmModeChange(false);
        assert.strictEqual(context.currentLlmMode, previous);
        assert.strictEqual(element('llm-mode').value, previous);
        assert.strictEqual(JSON.stringify(context.llmProfiles), originalProfiles);
        for (const [key,value] of Object.entries(originalFields)) {
            if (key !== 'llm-mode') { assert.strictEqual(element(key).value, value); }
        }
        assert.strictEqual(notifications.length, 1);
        assert.strictEqual(notifications[0].level, 'error');
        assert(notifications[0].message.includes(diagnostic));
        assert(element(field).focused, 'invalid field must receive focus');
        assert.strictEqual(element('llm-ssh-group').style.display, 'original');
        assert.strictEqual(element('llm-test-result').innerHTML, 'previous result');
        // Correcting the input permits the same requested mode switch and saves the leaving profile.
        element(field).value = field === 'llm-request-timeout' ? '12.5' : '{"valid":true}';
        element('llm-mode').value = next;
        context.onLlmModeChange(false);
        assert.strictEqual(context.currentLlmMode, next);
        assert.strictEqual(element('llm-mode').value, next);
        assert.strictEqual(context.llmProfiles[previous].base_url, 'unsaved-' + previous);
        assert.strictEqual(element('llm-url').value, next + '-url');
        assert.strictEqual(element('llm-ssh-group').style.display, next === 'remote' ? '' : 'none');
        assert.strictEqual(element('llm-test-result').innerHTML, '');
        assert.strictEqual(notifications.length, 1);
        context.onLlmModeChange(true);
        assert.strictEqual(context.currentLlmMode, next);
    }
}
"""
        result = subprocess.run(["node", "-e", script, str(build_frontend_js_dir(_STATIC_DIR) / "app-core.js")], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
