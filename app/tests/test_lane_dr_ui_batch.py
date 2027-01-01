"""Regression tests for DR-UI-Batch-Followups (#4698, #4700, #4805).

Covers:
- #4698: Early script-batch cancel marks queued pending rows cancelled, and
  batch-review pre-loop setup failures fail queued pending rows with sanitized
  reasons (plus early cancel alignment), keeping rows, counts, and run history
  in sync.
- #4700: Night, Super Night, and Leek alerts (including secondary/light) use
  dark fills with >= 4.5:1 text and >= 3:1 focus rings; Night, Super Night,
  Leek, and Cyberpunk close buttons in alerts and dialogs use Bootstrap's white
  SVG without filter distortion while preserving dark marks on light toasts;
  ESLint cross-script global declaration collection catches sloppy-mode
  block-scoped FunctionDeclarations without false positives.
- #4805: _read_annotated_script_comparison releases ensure_book_state(DATA_DIR)
  before JSON decoding, entry validation, and get_source_integrity, and rejects
  TOCTOU book/script changes with HTTP 409 while preserving all contracts.
"""
import asyncio
import contextlib
import copy
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import merge_integrity
import project_scope_files
import ruijerd_script_requests
from routers import ruijerd_script_batch, script, scripts_library
from script_selection_binding import BINDING_NAME, make_script_selection_binding
from tests.frontend_source import build_frontend_js_dir
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_dropdown_layers import find_browser
from tests.test_table_themes import extract_function
from tests.test_ui_themes_contrast import _inline_stylesheets

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parents[1] / "static"
ESLINT_CONFIG = ROOT / "tools" / "eslint" / "eslint.config.mjs"
CLEAN_REVIEW = ["Review complete: 2 -> 2 entries", "Total changes: 0"]


def _make_script_app():
    app = FastAPI()
    app.add_exception_handler(core.AppError, core.handle_app_error)
    app.include_router(script.router)
    return app


class ScriptBatchEarlyCancelTests(unittest.TestCase):
    """#4698: Early script-batch cancellation must not leave queued rows pending."""

    def _run_batch(self, names, *, existing=(), overrides=None, after_start=None,
                   cancel_before_run=False):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            source = data / "active.json"
            source.write_text('[{"text":"manual save"}]', encoding="utf-8")
            for name in names:
                (root / name).write_text("A short synthetic story.", encoding="utf-8")
            for name in existing:
                (root / name).write_text('[{"text":"saved earlier"}]', encoding="utf-8")
            api_logs = root / "api-logs"
            api_logs.mkdir()
            (api_logs / "batch_script-latest.log").write_text("previous batch log", encoding="utf-8")
            for owner, attr, value in (
                (scripts_library, "DATA_DIR", str(data)),
                (scripts_library, "SCRIPTS_DIR", str(root)),
                (scripts_library, "SCRIPT_PATH", str(source)),
                (scripts_library, "VOICE_CONFIG_PATH", str(data / "absent-voices.json")),
            ):
                stack.enter_context(patch.object(owner, attr, value))
            stack.enter_context(patch.object(scripts_library, "get_active_book_id", return_value="book-id"))
            stack.enter_context(patch.object(
                scripts_library, "_saved_book_meta_path",
                side_effect=lambda stem: str(root / f"{stem}.meta.json"),
            ))
            states = copy.deepcopy(core.process_state)
            for item in states.values():
                item["running"] = False
            for owner, attr, value in (
                (core, "process_state", states),
                (script, "process_state", states),
                (core, "_task_claims", {}),
                (core, "_gpu_leases", {}),
                (script, "UPLOADS_DIR", str(root)),
                (script, "SCRIPTS_DIR", str(root)),
                (script, "DATA_DIR", str(data)),
                (core, "DATA_DIR", str(data)),
                (core, "RUN_HISTORY_DIR", str(root / "run_history")),
                (core, "API_LOG_DIR", str(api_logs)),
            ):
                if owner is script:
                    stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, attr, value))
                else:
                    stack.enter_context(patch.object(owner, attr, value))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={}))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None))
            workers_spy = stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "_get_batch_script_workers", return_value=(2, 100, 4096),
            ))
            ideal_spy = stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings", return_value=(True, {}, "CPU test provider"),
            ))
            streamed = stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", return_value=(0, []),
            ))
            for attr, value in (overrides or {}).items():
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, attr, value))
            tasks = BackgroundTasks()
            request = script.BatchScriptRequest(
                tasks=[script.BatchScriptTask(filename=name) for name in names],
            )
            try:
                response = asyncio.run(script.generate_script_batch_start(request, tasks))
                self.assertEqual("started", response["status"])
                if cancel_before_run:
                    cancel_resp = asyncio.run(script.generate_script_batch_cancel())
                    self.assertEqual("cancel_requested", cancel_resp["status"])
                if after_start is not None:
                    after_start(root, states["batch_script"])
                asyncio.run(tasks())
                runs = [json.loads(p.read_text(encoding="utf-8"))
                        for p in (root / "run_history").glob("*.json")]
                return states["batch_script"], runs, streamed, ideal_spy, workers_spy
            finally:
                core.release_pending_task_claims()

    def test_early_cancel_before_first_book_marks_queued_rows_cancelled(self):
        state, runs, streamed, ideal_spy, workers_spy = self._run_batch(
            ["book-1.txt", "book-2.txt"], cancel_before_run=True,
        )
        streamed.assert_not_called()
        ideal_spy.assert_not_called()
        workers_spy.assert_not_called()
        self.assertFalse(state["running"])
        self.assertEqual(
            [{"filename": "book-1.txt", "status": "cancelled"},
             {"filename": "book-2.txt", "status": "cancelled"}],
            state["tasks"],
        )
        self.assertEqual(["cancelled"], [run["status"] for run in runs])

    def test_mid_loop_cancel_preserves_existing_outcomes_and_cancels_pending_rows(self):
        real_output = ruijerd_script_batch.get_batch_script_output
        calls = []

        def cancel_after_third(input_path, index, policy, reserved):
            result = real_output(input_path, index, policy, reserved)
            calls.append(index)
            # First pass is during get_prepared_batch_script_jobs (4 books); second pass is _run_queued_books.
            if len(calls) == 6:
                core.process_state["batch_script"]["cancel"] = True
            return result

        state, runs, streamed, _, _ = self._run_batch(
            ["book-1.txt", "book-2.txt", "book-3.txt", "book-4.txt"],
            existing=["book-1.json"],
            overrides={"get_batch_script_output": cancel_after_third},
            after_start=lambda root, _s: (root / "book-2.txt").unlink(),
        )
        streamed.assert_not_called()
        self.assertFalse(state["running"])
        self.assertEqual(
            ["skipped", "failed", "cancelled", "cancelled"],
            [task["status"] for task in state["tasks"]],
        )
        self.assertEqual(["cancelled"], [run["status"] for run in runs])

    def test_cancel_after_loop_before_dispatch_cancels_queued_rows(self):
        real_output = ruijerd_script_batch.get_batch_script_output
        calls = []

        def cancel_on_last_book(input_path, index, policy, reserved):
            result = real_output(input_path, index, policy, reserved)
            calls.append(index)
            # 2 calls during preflight + 2 calls during _run_queued_books loop.
            if len(calls) == 4:
                core.process_state["batch_script"]["cancel"] = True
            return result

        state, runs, streamed, ideal_spy, workers_spy = self._run_batch(
            ["book-1.txt", "book-2.txt"],
            overrides={"get_batch_script_output": cancel_on_last_book},
        )
        streamed.assert_not_called()
        ideal_spy.assert_not_called()
        workers_spy.assert_not_called()
        self.assertFalse(state["running"])
        self.assertEqual(["cancelled", "cancelled"], [task["status"] for task in state["tasks"]])
        self.assertEqual(["cancelled"], [run["status"] for run in runs])

    def test_cancel_during_ideal_settings_and_worker_sizing_skips_worker_pool(self):
        def cancel_in_ideal(*args, **kwargs):
            core.process_state["batch_script"]["cancel"] = True
            return True, {}, "CPU test provider"

        state, runs, streamed, _, workers_spy = self._run_batch(
            ["book-1.txt", "book-2.txt"],
            overrides={"ensure_ideal_settings": cancel_in_ideal},
        )
        streamed.assert_not_called()
        workers_spy.assert_not_called()
        self.assertFalse(state["running"])
        self.assertEqual(["cancelled", "cancelled"], [task["status"] for task in state["tasks"]])
        self.assertEqual(["cancelled"], [run["status"] for run in runs])

        pool_entered = []

        def cancel_in_sizing(*args, **kwargs):
            core.process_state["batch_script"]["cancel"] = True
            return 2, 100, 4096

        def forbid_pool(*args, **kwargs):
            pool_entered.append(True)
            raise AssertionError("ThreadPoolExecutor must not start after cancel during sizing")

        state, runs, streamed, _, _ = self._run_batch(
            ["book-1.txt", "book-2.txt"],
            overrides={"_get_batch_script_workers": cancel_in_sizing, "ThreadPoolExecutor": forbid_pool},
        )
        streamed.assert_not_called()
        self.assertEqual([], pool_entered)
        self.assertFalse(state["running"])
        self.assertEqual(["cancelled", "cancelled"], [task["status"] for task in state["tasks"]])
        self.assertEqual(["cancelled"], [run["status"] for run in runs])

    def test_cancel_with_setup_exception_keeps_failed_rows_and_history_in_sync(self):
        def fail_during_cancel(*args, **kwargs):
            core.process_state["batch_script"]["cancel"] = True
            raise ValueError("Blocked at /srv/private/book.txt with api_key=prefix/secretTail999")

        state, runs, streamed, _, _ = self._run_batch(
            ["book-1.txt", "book-2.txt"],
            overrides={"ensure_ideal_settings": fail_during_cancel},
        )
        streamed.assert_not_called()
        expected = "Blocked at book.txt with api_key=[REDACTED]"
        self.assertEqual(
            [("failed", expected), ("failed", expected)],
            [(task["status"], task.get("failure_message")) for task in state["tasks"]],
        )
        self.assertEqual(["failed"], [run["status"] for run in runs])


class BatchReviewSetupFailureAndCancelTests(unittest.TestCase):
    """#4698: Batch review pre-loop setup failures and early cancel keep rows and history in sync."""

    def _run_batch_review(self, names, *, overrides=None, cancel_before_run=False,
                          stream=None, bidirectional=False):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            scripts = root / "scripts"
            reports = root / "reports"
            api_logs = root / "api-logs"
            scripts.mkdir()
            api_logs.mkdir()
            (api_logs / "batch_review-latest.log").write_text("previous review log", encoding="utf-8")
            (root / "config.json").write_text("{}", encoding="utf-8")
            for name in names:
                (scripts / f"{name}.json").write_text(
                    json.dumps([{"speaker": "ALICE", "text": f"Synthetic line for {name}."}]),
                    encoding="utf-8",
                )
            states = copy.deepcopy(core.process_state)
            for item in states.values():
                item["running"] = False
                item["cancel"] = False
            for owner, attr, value in (
                (core, "process_state", states),
                (script, "process_state", states),
                (core, "_task_claims", {}),
                (core, "_gpu_leases", {}),
                (core, "DATA_DIR", str(root)),
                (core, "RUN_HISTORY_DIR", str(root / "run_history")),
                (core, "API_LOG_DIR", str(api_logs)),
                (script, "DATA_DIR", str(root)),
                (script, "CONFIG_PATH", str(root / "config.json")),
                (script, "SCRIPTS_DIR", str(scripts)),
                (script, "CHARACTER_ALIASES_PATH", str(root / "aliases.json")),
                (script, "REPORTS_DIR", str(reports)),
                (script, "ROOT_DIR", str(root)),
            ):
                if owner is script:
                    stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, attr, value))
                else:
                    stack.enter_context(patch.object(owner, attr, value))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=False))
            stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "_insert_llm_summary", side_effect=lambda lines, *_a, **_k: lines,
            ))
            streamed = stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs",
                side_effect=stream or (lambda *_a, **_k: (0, CLEAN_REVIEW)),
            ))
            for attr, value in (overrides or {}).items():
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, attr, value))
            tasks = BackgroundTasks()
            request = script.BatchReviewRequest(
                script_names=list(names),
                dedupe_speakers=False,
                find_nicknames=False,
                bidirectional=bidirectional,
            )
            try:
                response = asyncio.run(script.review_script_batch_start(request, tasks))
                self.assertEqual("started", response["status"])
                if cancel_before_run:
                    cancel_resp = asyncio.run(script.review_script_batch_cancel())
                    self.assertEqual("cancel_requested", cancel_resp["status"])
                asyncio.run(tasks())
                runs = [json.loads(p.read_text(encoding="utf-8"))
                        for p in (root / "run_history").glob("*.json")]
                log_text = (api_logs / "batch_review-latest.log").read_text(encoding="utf-8")
                report_texts = [p.read_text(encoding="utf-8") for p in reports.glob("*.md")]
                return states["batch_review"], runs, streamed, log_text, report_texts
            finally:
                core.release_pending_task_claims()

    def test_ensure_saved_book_state_error_fails_queued_rows_with_sanitized_reason(self):
        def fail_recovery(*args, **kwargs):
            raise ValueError("Recovery failed at /srv/private/scripts/book1.json with api_key=head/SecretTail987")

        state, runs, streamed, log_text, _ = self._run_batch_review(
            ["book1", "book2"], overrides={"ensure_saved_book_state": fail_recovery},
        )
        streamed.assert_not_called()
        expected = "Recovery failed at book1.json with api_key=[REDACTED]"
        self.assertFalse(state["running"])
        self.assertEqual(
            [{"name": "book1", "status": "failed", "failure_message": expected},
             {"name": "book2", "status": "failed", "failure_message": expected}],
            state["tasks"],
        )
        self.assertEqual([("failed", expected)], [(run["status"], run["error"]) for run in runs])
        self.assertEqual("previous review log", log_text)
        self.assertNotIn("/srv/private", json.dumps(state["tasks"]))
        self.assertNotIn("SecretTail987", json.dumps(state["tasks"]))

    def test_pre_loop_setup_errors_fail_queued_rows_and_agree_with_run_history(self):
        def fail(*args, **kwargs):
            raise RuntimeError("pre-loop setup exploded")

        for step, overrides in (
            ("saved book recovery", {"ensure_saved_book_state": fail}),
            ("batch state init", {"_init_batch_state": fail}),
            ("log start", {"_init_task_log": fail}),
        ):
            with self.subTest(step=step):
                state, runs, streamed, log_text, _ = self._run_batch_review(
                    ["book1", "book2"], overrides=overrides,
                )
                streamed.assert_not_called()
                self.assertFalse(state["running"])
                self.assertEqual(
                    [{"name": "book1", "status": "failed", "failure_message": "pre-loop setup exploded"},
                     {"name": "book2", "status": "failed", "failure_message": "pre-loop setup exploded"}],
                    state["tasks"],
                )
                self.assertEqual([("failed", "pre-loop setup exploded")],
                                 [(run["status"], run["error"]) for run in runs])
                self.assertEqual("previous review log", log_text)

    def test_early_and_mid_batch_review_cancel_marks_unreached_rows_cancelled(self):
        # Cancel before first book.
        state, runs, streamed, _, reports = self._run_batch_review(
            ["book1", "book2"], cancel_before_run=True,
        )
        streamed.assert_not_called()
        self.assertFalse(state["running"])
        self.assertEqual(["cancelled", "cancelled"], [task["status"] for task in state["tasks"]])
        self.assertEqual(["cancelled"], [run["status"] for run in runs])
        self.assertEqual(1, len(reports))
        self.assertEqual(2, reports[0].count("cancelled before reaching this book"))

        # Cancel during first book leaves second book cancelled (not pending).
        def cancel_in_first(_cmd, _cwd, current, **_kw):
            current["cancel"] = True
            return 0, CLEAN_REVIEW

        state, runs, _, _, reports = self._run_batch_review(["book1", "book2"], stream=cancel_in_first)
        self.assertFalse(state["running"])
        self.assertEqual(["cancelled", "cancelled"], [task["status"] for task in state["tasks"]])
        self.assertEqual(["cancelled"], [run["status"] for run in runs])
        self.assertEqual(2, reports[0].count("cancelled before reaching this book"))


def _load_dark_alerts_and_close_probe():
    source = (STATIC / "index.html").read_text(encoding="utf-8")
    source = re.sub(r"<script\b[^>]*>.*?</script>", "", source, flags=re.S | re.I)
    source = _inline_stylesheets(source)
    source = source.replace("/static/", STATIC.as_uri() + "/")
    core_js = (build_frontend_js_dir() / "app-core.js").read_text(encoding="utf-8")
    theme_list = re.search(r"const THEMES = \[[\s\S]*?\];", core_js)
    if not theme_list:
        raise RuntimeError("Could not extract THEMES from app-core.js")
    i18n = (STATIC / "js/app-i18n.js").read_text(encoding="utf-8")
    theme_js = theme_list.group(0) + "\n" + "\n".join(
        extract_function(core_js, name)
        for name in ("applyTheme", "getThemeLabel", "renderThemeControl")
    )
    probe = r"""
(() => {
    const parseRgba = (color) => {
        const match = String(color || '').match(/rgba?\(([^)]+)\)/);
        if (!match) { return null; }
        const parts = match[1].split(/[,\s/]+/).filter(Boolean).map(Number);
        if (parts.length < 3 || parts.slice(0, 3).some(Number.isNaN)) { return null; }
        return [parts[0], parts[1], parts[2], parts.length > 3 && !Number.isNaN(parts[3]) ? parts[3] : 1];
    };
    const composite = (fg, bg) => {
        const a = fg[3];
        return [fg[0] * a + bg[0] * (1 - a), fg[1] * a + bg[1] * (1 - a), fg[2] * a + bg[2] * (1 - a), 1];
    };
    const effectiveBg = (el) => {
        const layers = [];
        let node = el;
        while (node && node.nodeType === 1) {
            const rgba = parseRgba(getComputedStyle(node).backgroundColor);
            if (rgba && rgba[3] > 0) {
                layers.push(rgba);
                if (rgba[3] >= 0.999) { break; }
            }
            node = node.parentElement;
        }
        let acc = [255, 255, 255, 1];
        for (let i = layers.length - 1; i >= 0; i--) { acc = composite(layers[i], acc); }
        return acc;
    };
    const lum = (rgba) => {
        const ch = rgba.slice(0, 3).map((v) => {
            const s = v / 255;
            return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
        });
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
    };
    const contrast = (c1, c2) => {
        const l1 = lum(c1), l2 = lum(c2);
        return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    };
    const fadedRatio = (color, bg, opacity = 1) => {
        const [r, g, b, a] = parseRgba(color);
        return contrast(composite([r, g, b, a * opacity], bg), bg);
    };
    const textRatio = (el) => {
        const bg = effectiveBg(el);
        return contrast(composite(parseRgba(getComputedStyle(el).color), bg), bg);
    };
    const ringRatio = (el) => {
        el.focus();
        const cs = getComputedStyle(el);
        const drawn = el.matches(':focus-visible') && cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) >= 2;
        const behind = effectiveBg(parseFloat(cs.outlineOffset) < 0 ? el : el.parentElement);
        const ratio = drawn ? fadedRatio(cs.outlineColor, behind) : 0;
        el.blur();
        return ratio;
    };
    const inspectCloseButton = (btn) => {
        const fill = effectiveBg(btn.parentElement);
        const cs = getComputedStyle(btn);
        const whiteIcon = /fill=['"]%23(?:fff|ffffff)['"]/i.test(cs.backgroundImage);
        const blackIcon = /fill=['"]%23(?:000|000000)['"]/i.test(cs.backgroundImage);
        const markChannel = whiteIcon || cs.filter.startsWith('invert(1)') ? 255 : 0;
        const markRatio = contrast(composite([markChannel, markChannel, markChannel, Number(cs.opacity)], fill), fill);
        btn.focus();
        const focusFilter = getComputedStyle(btn).filter;
        btn.blur();
        return {
            whiteIcon,
            blackIcon,
            filter: cs.filter,
            focusFilter,
            markRatio,
            ring: ringRatio(btn),
        };
    };

    const settled = document.createElement('style');
    settled.textContent = '*, *::before, *::after { transition: none !important; }';
    document.head.appendChild(settled);

    document.querySelectorAll('.tab-content').forEach((tab) => {
        tab.style.display = tab.id === 'audio-tab' ? 'block' : 'none';
    });
    const host = document.querySelector('#audio-tab .card-body');
    const staleBanner = document.getElementById('stale-build-banner');
    staleBanner.style.display = 'block';
    const modal = document.getElementById('confirmModal');
    modal.classList.add('show');
    modal.style.display = 'block';

    const toastWrap = document.createElement('div');
    toastWrap.innerHTML = `
        <div class="toast show align-items-center text-dark fw-medium bg-warning border-0" id="probe-toast-warning">
            <div class="d-flex"><div class="toast-body">Warn</div>
            <button type="button" class="btn-close me-2 m-auto" style="filter: none;"></button></div>
        </div>
        <div class="toast show align-items-center text-dark fw-medium bg-info border-0" id="probe-toast-info">
            <div class="d-flex"><div class="toast-body">Info</div>
            <button type="button" class="btn-close me-2 m-auto" style="filter: none;"></button></div>
        </div>
        <div class="toast show align-items-center text-white bg-warning border-0" id="probe-toast-undo">
            <div class="d-flex"><div class="toast-body text-dark">Undo</div>
            <button type="button" class="btn-close me-2 m-auto"></button></div>
        </div>`;
    host.appendChild(toastWrap);

    const out = { themes: {} };
    const darkThemes = ['night', 'super-night', 'leek', 'cyberpunk'];
    const kinds = ['primary', 'secondary', 'success', 'danger', 'warning', 'info', 'light', 'dark'];
    for (const theme of darkThemes) {
        applyTheme(theme, false);
        const alerts = {};
        for (const kind of kinds) {
            const alert = document.createElement('div');
            alert.className = `alert alert-dismissible alert-${kind}`;
            alert.innerHTML = `Text <span class="text-muted">x</span> <span class="text-warning">x</span> <span class="text-success">x</span>
                <a href="#">x</a> <a href="#" class="alert-link">x</a>
                <button type="button" class="btn btn-sm btn-outline-secondary">x</button><button type="button" class="btn-close"></button>`;
            host.appendChild(alert);
            const fill = effectiveBg(alert);
            const closeBtn = alert.querySelector('.btn-close');
            alerts[kind] = {
                fill: fill.map(Math.round).join(','),
                fillOnCard: contrast(fill, effectiveBg(alert.parentElement)),
                border: fadedRatio(getComputedStyle(alert).borderTopColor, fill),
                text: Math.min(...[alert, ...alert.querySelectorAll('span, a, .btn')].map(textRatio)),
                ring: Math.min(...Array.from(alert.querySelectorAll('a, button'), ringRatio)),
                close: inspectCloseButton(closeBtn),
            };
            alert.remove();
        }
        out.themes[theme] = {
            alerts,
            staleBannerClose: inspectCloseButton(staleBanner.querySelector('.btn-close')),
            modalClose: inspectCloseButton(modal.querySelector('.btn-close')),
            lightToasts: {
                warning: inspectCloseButton(toastWrap.querySelector('#probe-toast-warning .btn-close')),
                info: inspectCloseButton(toastWrap.querySelector('#probe-toast-info .btn-close')),
                undo: inspectCloseButton(toastWrap.querySelector('#probe-toast-undo .btn-close')),
            },
        };
    }

    toastWrap.remove();
    settled.remove();
    const pre = document.createElement('pre');
    pre.id = 'lane-dr-ui-batch-results';
    pre.textContent = JSON.stringify(out);
    document.body.appendChild(pre);
})();
"""
    source = source.replace("</body>", f"<script>{i18n}\n{theme_js}\n{probe}</script></body>")
    with tempfile.TemporaryDirectory(prefix="aa2-dr-ui-contrast-") as directory:
        fixture = Path(directory) / "fixture.html"
        fixture.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [
                find_browser(),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--user-data-dir=" + str(Path(directory) / "profile"),
                "--window-size=1280,900",
                "--virtual-time-budget=3000",
                "--dump-dom",
                fixture.as_uri(),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
        )
    if result.returncode:
        raise RuntimeError(f"Browser failed ({result.returncode}): {result.stderr[-2000:]}")
    match = re.search(r'<pre id="lane-dr-ui-batch-results">(.*?)</pre>', result.stdout, re.S)
    if not match:
        raise RuntimeError(f"Theme probe did not finish: {result.stderr[-2000:]}")
    return json.loads(html.unescape(match.group(1)))


class DarkThemeAlertsAndCloseButtonTests(unittest.TestCase):
    """#4700: Dark theme alert contrast and close-button icon/focus-ring contrast."""

    @classmethod
    def setUpClass(cls):
        cls.data = _load_dark_alerts_and_close_probe()

    def test_all_dark_themes_render_dark_readable_alerts_across_all_eight_kinds(self):
        for theme in ("night", "super-night", "leek", "cyberpunk"):
            alerts = self.data["themes"][theme]["alerts"]
            self.assertEqual(8, len(alerts))
            for kind, row in alerts.items():
                with self.subTest(theme=theme, alert=kind):
                    self.assertLess(row["fillOnCard"], 1.5, f"{theme} alert-{kind} stayed pale: {row['fill']}")
                    self.assertLess(row["border"], 3.0, f"{theme} alert-{kind} kept pale border")
                    self.assertGreaterEqual(row["text"], 4.5, f"{theme} alert-{kind} text contrast too low")
                    self.assertGreaterEqual(row["ring"], 3.0, f"{theme} alert-{kind} focus ring contrast too low")
                    self.assertTrue(row["close"]["whiteIcon"], f"{theme} alert-{kind} close mark is not white SVG")
                    self.assertEqual("none", row["close"]["filter"])
                    self.assertEqual("none", row["close"]["focusFilter"])
                    self.assertGreaterEqual(row["close"]["markRatio"], 3.0)
                    self.assertGreaterEqual(row["close"]["ring"], 3.0)

    def test_dark_theme_dialogs_and_banners_use_white_unfiltered_close_buttons(self):
        for theme in ("night", "super-night", "leek", "cyberpunk"):
            for surface in ("staleBannerClose", "modalClose"):
                row = self.data["themes"][theme][surface]
                with self.subTest(theme=theme, surface=surface):
                    self.assertTrue(row["whiteIcon"], f"{theme} {surface} must use white SVG")
                    self.assertEqual("none", row["filter"])
                    self.assertEqual("none", row["focusFilter"])
                    self.assertGreaterEqual(row["markRatio"], 3.0)
                    self.assertGreaterEqual(row["ring"], 3.0)

    def test_light_background_toasts_keep_dark_close_marks_in_dark_themes(self):
        for theme in ("night", "super-night", "leek", "cyberpunk"):
            toasts = self.data["themes"][theme]["lightToasts"]
            for name, row in toasts.items():
                with self.subTest(theme=theme, toast=name):
                    self.assertTrue(row["blackIcon"], f"{theme} {name} toast must keep dark close mark")
                    self.assertEqual("none", row["filter"])
                    self.assertGreaterEqual(row["markRatio"], 3.0)


class EslintBlockFunctionDeclarationTests(unittest.TestCase):
    """#4700: collectTopLevelDeclarations catches sloppy-mode block-scoped functions without false positives."""

    def _run_collector(self, cases_js):
        config_text = ESLINT_CONFIG.read_text(encoding="utf-8")
        start = config_text.index("function collectPatternIds(")
        end = config_text.index("function isWindowPropertyTarget(")
        snippet = config_text[start:end]
        harness = (
            snippet
            + "\nconst cases = " + cases_js + ";\n"
            + "const results = {};\n"
            + "for (const [label, program] of Object.entries(cases)) {\n"
            + "  results[label] = collectTopLevelDeclarations(program).map(d => `${d.kind}:${d.name}`);\n"
            + "}\n"
            + "process.stdout.write(JSON.stringify(results));\n"
        )
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, proc.returncode, proc.stderr)
        return json.loads(proc.stdout)

    def test_block_function_hoisting_and_scope_boundaries(self):
        cases_js = r"""(() => {
            const id = (name) => ({ type: 'Identifier', name });
            const fn = (name, extra = {}) => ({
                type: 'FunctionDeclaration', id: id(name), async: false, generator: false, body: { type: 'BlockStatement', body: [] }, ...extra,
            });
            const block = (...body) => ({ type: 'BlockStatement', body });
            const prog = (...body) => ({ type: 'Program', body });
            const letDecl = (name) => ({ type: 'VariableDeclaration', kind: 'let', declarations: [{ type: 'VariableDeclarator', id: id(name) }] });
            const constDecl = (name) => ({ type: 'VariableDeclaration', kind: 'const', declarations: [{ type: 'VariableDeclarator', id: id(name) }] });
            const classDecl = (name) => ({ type: 'ClassDeclaration', id: id(name), body: { type: 'ClassBody', body: [] } });
            const strict = { type: 'ExpressionStatement', directive: 'use strict', expression: { type: 'Literal', value: 'use strict', raw: '"use strict"' } };
            return {
                if_block: prog({ type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper')), alternate: null }),
                else_block: prog({ type: 'IfStatement', test: id('a'), consequent: block(), alternate: block(fn('sharedHelper')) }),
                nested_block: prog(block(block(fn('sharedHelper')))),
                while_block: prog({ type: 'WhileStatement', test: id('a'), body: block(fn('sharedHelper')) }),
                for_block: prog({ type: 'ForStatement', init: null, test: null, update: null, body: block(fn('sharedHelper')) }),
                try_catch_finally: prog({
                    type: 'TryStatement',
                    block: block(fn('inTry')),
                    handler: { type: 'CatchClause', param: id('err'), body: block(fn('inCatch')) },
                    finalizer: block(fn('inFinally')),
                }),
                switch_case: prog({
                    type: 'SwitchStatement', discriminant: id('a'),
                    cases: [{ type: 'SwitchCase', test: null, consequent: [fn('inSwitch')] }],
                }),
                labeled_fn: prog({ type: 'LabeledStatement', label: id('outer'), body: fn('sharedHelper') }),
                simple_catch_nested: prog({
                    type: 'TryStatement', block: block(),
                    handler: { type: 'CatchClause', param: id('sharedHelper'), body: block(block(fn('sharedHelper'))) },
                    finalizer: null,
                }),
                destructured_catch_nested: prog({
                    type: 'TryStatement', block: block(),
                    handler: {
                        type: 'CatchClause',
                        param: { type: 'ObjectPattern', properties: [{ type: 'Property', key: id('x'), value: id('sharedHelper') }] },
                        body: block(block(fn('sharedHelper'))),
                    },
                    finalizer: null,
                }),
                strict_mode_block: prog(strict, { type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper')), alternate: null }),
                async_block: prog({ type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper', { async: true })), alternate: null }),
                generator_block: prog({ type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper', { generator: true })), alternate: null }),
                top_level_async_and_gen: prog(fn('topAsync', { async: true }), fn('topGen', { generator: true })),
                outer_let_blocks_hoist: prog(block(letDecl('sharedHelper'), block(fn('sharedHelper')))),
                outer_const_blocks_hoist: prog(block(block(fn('sharedHelper')), constDecl('sharedHelper'))),
                outer_class_blocks_hoist: prog(block(classDecl('sharedHelper'), block(fn('sharedHelper')))),
                outer_async_blocks_hoist: prog(block(fn('sharedHelper', { async: true }), block(fn('sharedHelper')))),
                outer_gen_blocks_hoist: prog(block(fn('sharedHelper', { generator: true }), block(fn('sharedHelper')))),
                switch_async_blocks_hoist: prog({
                    type: 'SwitchStatement', discriminant: id('a'),
                    cases: [
                        { type: 'SwitchCase', test: id('b'), consequent: [fn('sharedHelper', { async: true })] },
                        { type: 'SwitchCase', test: null, consequent: [block(fn('sharedHelper'))] },
                    ],
                }),
                top_let_blocks_nested_fn: prog(letDecl('sharedHelper'), block(fn('sharedHelper'))),
                top_async_does_not_block_nested_fn: prog(fn('sharedHelper', { async: true }), block(fn('sharedHelper'))),
                for_let_blocks_hoist: prog({ type: 'ForStatement', init: letDecl('sharedHelper'), test: null, update: null, body: block(block(fn('sharedHelper'))) }),
                for_in_let_blocks_hoist: prog({ type: 'ForInStatement', left: letDecl('sharedHelper'), right: id('a'), body: block(block(fn('sharedHelper'))) }),
                for_of_let_blocks_hoist: prog({ type: 'ForOfStatement', left: letDecl('sharedHelper'), right: id('a'), body: block(block(fn('sharedHelper'))) }),
                post_stmt_strict_still_hoists: prog(
                    { type: 'ExpressionStatement', expression: { type: 'Literal', value: 1 } },
                    { type: 'ExpressionStatement', expression: { type: 'Literal', value: 'use strict', raw: '"use strict"' } },
                    { type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper')), alternate: null },
                ),
                escaped_strict_still_hoists: prog(
                    { type: 'ExpressionStatement', directive: 'use\\x20strict', expression: { type: 'Literal', value: 'use strict', raw: '"use\\x20strict"' } },
                    { type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper')), alternate: null },
                ),
                switch_let_blocks_hoist: prog({
                    type: 'SwitchStatement', discriminant: id('a'),
                    cases: [{ type: 'SwitchCase', test: null, consequent: [letDecl('sharedHelper'), block(fn('sharedHelper'))] }],
                }),
                named_fn_expr_in_for: prog({
                    type: 'ForStatement',
                    init: { type: 'ConditionalExpression', test: id('a'), consequent: { type: 'FunctionExpression', id: id('sharedHelper'), body: block() }, alternate: { type: 'Literal', value: 0 } },
                    test: null, update: null, body: block(),
                }),
                inside_function: prog({
                    type: 'FunctionDeclaration', id: id('own'), async: false, generator: false,
                    body: block({ type: 'IfStatement', test: id('a'), consequent: block(fn('sharedHelper')), alternate: null }),
                }),
            };
        })()"""
        got = self._run_collector(cases_js)
        for label in ("if_block", "else_block", "nested_block", "while_block",
                      "for_block", "labeled_fn", "simple_catch_nested",
                      "post_stmt_strict_still_hoists", "escaped_strict_still_hoists"):
            with self.subTest(case=label):
                self.assertEqual(["function:sharedHelper"], got[label])
        self.assertEqual(["function:inTry", "function:inCatch", "function:inFinally"], got["try_catch_finally"])
        self.assertEqual(["function:inSwitch"], got["switch_case"])
        self.assertEqual(["function:topAsync", "function:topGen"], got["top_level_async_and_gen"])
        self.assertEqual(["let:sharedHelper"], got["top_let_blocks_nested_fn"])
        self.assertEqual(["function:sharedHelper", "function:sharedHelper"], got["top_async_does_not_block_nested_fn"])
        self.assertEqual(["function:own"], got["inside_function"])
        for label in (
            "destructured_catch_nested", "strict_mode_block", "async_block", "generator_block",
            "outer_let_blocks_hoist", "outer_const_blocks_hoist", "outer_class_blocks_hoist",
            "outer_async_blocks_hoist", "outer_gen_blocks_hoist", "switch_async_blocks_hoist",
            "for_let_blocks_hoist", "for_in_let_blocks_hoist", "for_of_let_blocks_hoist",
            "switch_let_blocks_hoist", "named_fn_expr_in_for",
        ):
            with self.subTest(non_hoisting_case=label):
                self.assertEqual([], got[label])


class AnnotatedScriptComparisonLockScopeTests(unittest.TestCase):
    """#4805: _read_annotated_script_comparison releases ensure_book_state during decode & integrity."""

    def _make_book(self, root, *, text="Chapter 1\n\nAnna said hello.\n"):
        source = root / "book.txt"
        source.write_text(text, encoding="utf-8")
        entries = [{"speaker": "NARRATOR", "text": text}]
        script_path = root / "annotated_script.json"
        script_path.write_text(json.dumps(entries), encoding="utf-8")
        state = {
            "active_book_id": "book-one",
            "book_generation": "gen-1",
            "input_file_path": str(source),
        }
        (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
        return source, script_path

    def _probe_concurrent_lock(self, root):
        acquired = []

        def try_lock():
            try:
                with books.ensure_book_state(root, timeout=0):
                    acquired.append(True)
            except TimeoutError:
                acquired.append(False)

        worker = threading.Thread(target=try_lock)
        worker.start()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        return acquired

    def _check_lock_released_during(self, step):
        real_fn = getattr(ruijerd_script_requests, step)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, script_path = self._make_book(root)
            observed = []

            def wrapped(*args, **kwargs):
                observed.extend(self._probe_concurrent_lock(root))
                return real_fn(*args, **kwargs)

            app = _make_script_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, step, side_effect=wrapped), \
                 TestClient(app, raise_server_exceptions=False) as client:
                diff_resp = client.get("/api/annotated_script/diff")
                ingest_resp = client.get("/api/script/ingest-status")
            self.assertEqual(200, diff_resp.status_code, diff_resp.text)
            self.assertEqual("verified", diff_resp.json()["status"])
            self.assertEqual(200, ingest_resp.status_code, ingest_resp.text)
            self.assertEqual("verified", ingest_resp.json()["script"]["status"])
            self.assertEqual([True, True], observed,
                             f"ensure_book_state was still held during {step}: {observed}")

    def test_book_lock_is_released_during_decode_and_source_integrity(self):
        for step in ("decode_annotated_script_document", "get_source_integrity"):
            with self.subTest(step=step):
                self._check_lock_released_during(step)

    def test_benign_concurrent_voice_write_during_integrity_succeeds_for_both_callers(self):
        real_integrity = ruijerd_script_requests.get_source_integrity
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, script_path = self._make_book(root)
            writer_ok = []

            def approve_voice_during_integrity(*args, **kwargs):
                def write_voice():
                    with books.ensure_book_state(root, timeout=0):
                        (root / "voice_config.json").write_text('{"NARRATOR": "voice-1"}', encoding="utf-8")
                        writer_ok.append(True)

                worker = threading.Thread(target=write_voice)
                worker.start()
                worker.join(timeout=5)
                self.assertFalse(worker.is_alive())
                return real_integrity(*args, **kwargs)

            app = _make_script_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_source_integrity",
                              side_effect=approve_voice_during_integrity), \
                 TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/annotated_script/diff")
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual("verified", resp.json()["status"])
            self.assertEqual([True], writer_ok)
            self.assertEqual('{"NARRATOR": "voice-1"}', (root / "voice_config.json").read_text(encoding="utf-8"))

    def _check_transient_mutation(self, kind):
        real_integrity = ruijerd_script_requests.get_source_integrity
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, script_path = self._make_book(root)
            other_source = root / "book2.txt"
            other_source.write_text("Different book.", encoding="utf-8")
            calls = []

            def mutate_once_then_compare(*args, **kwargs):
                result = real_integrity(*args, **kwargs)
                calls.append(True)
                if len(calls) == 1:
                    with books.ensure_book_state(root, timeout=0):
                        if kind == "script_edited":
                            script_path.write_text(json.dumps([{"speaker": "NARRATOR", "text": "Changed words."}]),
                                                   encoding="utf-8")
                        elif kind == "script_deleted":
                            script_path.unlink()
                        elif kind == "book_switched":
                            (root / "state.json").write_text(json.dumps({
                                "active_book_id": "book-two",
                                "book_generation": "gen-2",
                                "input_file_path": str(other_source),
                            }), encoding="utf-8")
                            script_path.write_text(json.dumps([{"speaker": "NARRATOR", "text": "Different book."}]),
                                                   encoding="utf-8")
                        elif kind == "selection_pending":
                            (root / "state.json").write_text(json.dumps({
                                "active_book_id": "book-one",
                                "book_generation": "gen-1",
                                "input_file_path": str(source),
                                "script_selection_pending": True,
                            }), encoding="utf-8")
                return result

            app = _make_script_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_source_integrity",
                              side_effect=mutate_once_then_compare), \
                 TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/annotated_script/diff")
            self.assertNotIn(str(root), resp.text)
            if kind == "script_edited":
                self.assertEqual(200, resp.status_code, resp.text)
                self.assertEqual("differences", resp.json()["status"])
                self.assertEqual(2, len(calls))
            elif kind == "script_deleted":
                self.assertEqual(404, resp.status_code, resp.text)
                self.assertEqual(1, len(calls))
            elif kind == "book_switched":
                self.assertEqual(200, resp.status_code, resp.text)
                self.assertEqual("book2.txt", resp.json()["source_name"])
                self.assertEqual("verified", resp.json()["status"])
                self.assertEqual(2, len(calls))
            elif kind == "selection_pending":
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertNotEqual(books.BOOK_STATE_BUSY_DETAIL, resp.json().get("detail"))
                self.assertEqual(1, len(calls))

    def test_transient_concurrent_mutation_retries_and_never_returns_stale_comparison(self):
        for kind in ("script_edited", "script_deleted", "book_switched", "selection_pending"):
            with self.subTest(mutation=kind):
                self._check_transient_mutation(kind)

    def _check_persistent_mutation(self, kind):
        real_integrity = ruijerd_script_requests.get_source_integrity
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, script_path = self._make_book(root)
            calls = []
            token_counter = iter(f"{i:064x}" for i in range(1, 10))

            def mutate_every_time(*args, **kwargs):
                result = real_integrity(*args, **kwargs)
                n = len(calls) + 1
                calls.append(n)
                with books.ensure_book_state(root, timeout=0):
                    if kind == "script_edited":
                        script_path.write_text(json.dumps([{"speaker": "NARRATOR", "text": f"Revision {n}."}]),
                                               encoding="utf-8")
                    elif kind == "state_edited":
                        (root / "state.json").write_text(json.dumps({
                            "active_book_id": f"book-{n}",
                            "book_generation": f"gen-{n}",
                            "input_file_path": str(source),
                        }), encoding="utf-8")
                return result

            def next_token(*_args, **_kwargs):
                return next(token_counter)

            app = _make_script_app()
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_source_integrity",
                                                 side_effect=mutate_every_time))
                if kind == "book_token_changed":
                    stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_book_operation_token",
                                                     side_effect=next_token))
                client = stack.enter_context(TestClient(app, raise_server_exceptions=False))
                resp = client.get("/api/annotated_script/diff")
            self.assertEqual([1, 2], calls, f"{kind} should execute exact bounded retries")
            self.assertEqual(409, resp.status_code, resp.text)
            self.assertEqual(books.BOOK_STATE_BUSY_KEY, resp.json().get("message_key"))
            self.assertNotIn(str(root), resp.text)

    def test_persistent_concurrent_mutation_bounds_retries_and_returns_409(self):
        for kind in ("script_edited", "state_edited", "book_token_changed"):
            with self.subTest(mutation=kind):
                self._check_persistent_mutation(kind)

    def test_concurrent_save_updating_active_binding_retries_instead_of_returning_torn_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts_dir = root / "scripts"
            uploads_dir = root / "uploads"
            scripts_dir.mkdir()
            uploads_dir.mkdir()
            orig_txt = uploads_dir / "novel.txt"
            orig_txt.write_text("Chapter 1\n\nAlice said hello.\n", encoding="utf-8")
            v1_bytes = json.dumps([{"speaker": "NARRATOR", "text": "Chapter 1\n\nAlice said hello.\n"}]).encode("utf-8")
            v2_bytes = json.dumps([{"speaker": "NARRATOR", "text": "Chapter 1\n\nAlice said hello!\n"}]).encode("utf-8")
            saved_script = scripts_dir / "book1.json"
            saved_script.write_bytes(v1_bytes)
            active_script = root / "annotated_script.json"
            active_script.write_bytes(v2_bytes)
            state = {
                "active_book_id": "book1",
                "book_generation": "gen-1",
                "input_file_path": str(saved_script),
                "script_binding_required": True,
            }
            (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
            token = books.get_book_operation_token(root, state=state)
            orig_sha = hashlib.sha256(orig_txt.read_bytes()).hexdigest()
            saved_binding = make_script_selection_binding(
                token, orig_sha, v1_bytes, source_path=str(orig_txt))
            (scripts_dir / "book1.selection_binding.json").write_bytes(
                json.dumps(saved_binding, sort_keys=True, separators=(",", ":")).encode())
            (scripts_dir / "book1.meta.json").write_text(
                json.dumps({"book_id": "book1", "strip_front_matter": False}), encoding="utf-8")
            v1_sha = hashlib.sha256(v1_bytes).hexdigest()
            active_binding = make_script_selection_binding(
                token, v1_sha, v2_bytes, source_path=str(saved_script))
            (root / BINDING_NAME).write_bytes(
                json.dumps(active_binding, sort_keys=True, separators=(",", ":")).encode())

            real_expected = merge_integrity._active_saved_script_expected_sha256
            calls = []
            save_results = []

            def interleave_save(*args, **kwargs):
                expected = real_expected(*args, **kwargs)
                calls.append(expected)
                if len(calls) == 1:
                    def do_save():
                        res = scripts_library._save_script_sync(scripts_library.ScriptSaveRequest(name="book1"))
                        save_results.append(res)
                    worker = threading.Thread(target=do_save)
                    worker.start()
                    worker.join(timeout=5)
                    self.assertFalse(worker.is_alive())
                return expected

            app = _make_script_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(active_script)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(scripts_dir)), \
                 patch.object(scripts_library, "DATA_DIR", str(root)), \
                 patch.object(scripts_library, "SCRIPTS_DIR", str(scripts_dir)), \
                 patch.object(scripts_library, "SCRIPT_PATH", str(active_script)), \
                 patch.object(scripts_library, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(merge_integrity, "_active_saved_script_expected_sha256",
                              side_effect=interleave_save), \
                 TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/annotated_script/diff")
            self.assertEqual([{"status": "saved", "name": "book1"}], save_results)
            self.assertEqual(2, len(calls))
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual("verified", resp.json()["status"])

    def _check_concurrent_voice_only_save(self, target_rel):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts_dir = root / "scripts"
            uploads_dir = root / "uploads"
            scripts_dir.mkdir()
            uploads_dir.mkdir()
            orig_txt = uploads_dir / "novel.txt"
            orig_txt.write_text("Chapter 1\n\nAlice said hello.\n", encoding="utf-8")
            v1_bytes = json.dumps(
                [{"speaker": "NARRATOR", "text": "Chapter 1\n\nAlice said hello.\n"}]
            ).encode("utf-8")
            saved_script = scripts_dir / "book1.json"
            saved_script.write_bytes(v1_bytes)
            active_script = root / "annotated_script.json"
            active_script.write_bytes(v1_bytes)
            (root / "voice_config.json").write_text(
                json.dumps({"NARRATOR": "voice-updated"}), encoding="utf-8"
            )
            state = {
                "active_book_id": "book1",
                "book_generation": "gen-1",
                "input_file_path": str(saved_script),
                "script_binding_required": True,
            }
            (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
            token = books.get_book_operation_token(root, state=state)
            orig_sha = hashlib.sha256(orig_txt.read_bytes()).hexdigest()
            saved_binding = make_script_selection_binding(
                token, orig_sha, v1_bytes, source_path=str(orig_txt)
            )
            (scripts_dir / "book1.selection_binding.json").write_bytes(
                json.dumps(saved_binding, sort_keys=True, separators=(",", ":")).encode()
            )
            (scripts_dir / "book1.meta.json").write_text(
                json.dumps({"book_id": "book1", "strip_front_matter": False}), encoding="utf-8"
            )
            v1_sha = hashlib.sha256(v1_bytes).hexdigest()
            active_binding = make_script_selection_binding(
                token, v1_sha, v1_bytes, source_path=str(saved_script)
            )
            binding_before = json.dumps(
                active_binding, sort_keys=True, separators=(",", ":")
            ).encode()
            (root / BINDING_NAME).write_bytes(binding_before)

            real_open = project_scope_files._open_regular
            real_integrity = ruijerd_script_requests.get_source_integrity
            integrity_calls = []
            save_results = []
            triggered = []
            in_save = threading.local()

            def count_integrity(*args, **kwargs):
                integrity_calls.append(True)
                return real_integrity(*args, **kwargs)

            def interleave_voice_save(path, *args, **kwargs):
                stream, before = real_open(path, *args, **kwargs)
                rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
                if not getattr(in_save, "active", False) and rel == target_rel and not triggered:
                    triggered.append(rel)

                    def do_save():
                        in_save.active = True
                        save_results.append(
                            scripts_library._save_script_sync(
                                scripts_library.ScriptSaveRequest(name="book1")
                            )
                        )

                    worker = threading.Thread(target=do_save)
                    worker.start()
                    worker.join(timeout=5)
                    self.assertFalse(worker.is_alive())
                return stream, before

            app = _make_script_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)),                  patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(active_script)),                  patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(scripts_dir)),                  patch_family(SCRIPT_ROUTER_FAMILY, "get_source_integrity",
                              side_effect=count_integrity),                  patch.object(scripts_library, "DATA_DIR", str(root)),                  patch.object(scripts_library, "SCRIPTS_DIR", str(scripts_dir)),                  patch.object(scripts_library, "SCRIPT_PATH", str(active_script)),                  patch.object(scripts_library, "VOICE_CONFIG_PATH", str(root / "voice_config.json")),                  patch.object(project_scope_files, "_open_regular",
                              side_effect=interleave_voice_save),                  TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/annotated_script/diff")
            self.assertEqual([{"status": "saved", "name": "book1"}], save_results)
            self.assertEqual(binding_before, (root / BINDING_NAME).read_bytes())
            self.assertEqual(
                {"NARRATOR": "voice-updated"},
                json.loads((scripts_dir / "book1.voice_config.json").read_text(encoding="utf-8")),
            )
            self.assertEqual(2, len(integrity_calls))
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual("verified", resp.json()["status"])

    def test_concurrent_voice_only_save_replacing_binding_inode_retries_instead_of_returning_torn_404(self):
        for target_rel in (
            BINDING_NAME,
            "scripts/book1.json",
            "scripts/book1.selection_binding.json",
            "scripts/book1.meta.json",
        ):
            with self.subTest(target=target_rel):
                self._check_concurrent_voice_only_save(target_rel)


if __name__ == "__main__":
    unittest.main()
