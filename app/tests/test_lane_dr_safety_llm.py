"""Regression and property tests for Drain Mode lane DR-Safety-LLM-Followups.

Covers:
- #4796: Credential masking before path shortening in install_path_free_excepthook
  and app.py startup recovery warning.
- #4728: Setup retry-delay defaults in badigadi_llm.get_failover_request_policy.
- #4738: ChunkStatusJournal same-journal_id snapshot guard, stale-save tracking
  across intermediate single-row reads, restart-adoption INFO log, and
  bidirectional rollback digest-ordering coverage.
- #4750: .gitignore coverage for chunks.json.status.jsonl and .torn-* backups.
- #4751: Over-4,300-digit format specs raise PromptTemplateBraceError (HTTP
  400 on /api/config/preview and localized HTTP 422 on /api/config) instead of
  an unhandled ValueError / HTTP 500.
"""
import builtins
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import string
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import app as app_module
import badigadi_llm
import chunk_status_journal as journal
from config_settings import LLMConfig, get_llm_retry_delay_settings
from core import AppError, handle_app_error
import diagnostics
from experimental_prompts import PromptTemplateBraceError, validate_prompt_template_braces
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
import llm_provider
import review_startup
from routers import system
from tests import hypothesis_profile  # noqa: F401
from tests.refactor_patch_helpers import patch_family

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "app"


def _config_payload(prompts, prompt_presets=None):
    profile = {"base_url": "http://localhost:1/v1", "api_key": "local", "model_name": "fixture"}
    body = {
        "llm": profile,
        "llm_local": profile,
        "llm_mode": "local",
        "tts": {},
        "prompts": prompts,
    }
    if prompt_presets is not None:
        body["prompt_presets"] = prompt_presets
    return body


class Issue4796CredentialScrubberGapTests(unittest.TestCase):
    """#4796: CLI excepthook and app.py startup warning mask credentials first."""

    def _run_installed_excepthook(self, exc):
        original = sys.excepthook
        buf = io.StringIO()
        try:
            review_startup.install_path_free_excepthook()
            try:
                raise exc
            except type(exc) as caught:
                with contextlib.redirect_stderr(buf):
                    sys.excepthook(type(caught), caught, caught.__traceback__)
        finally:
            sys.excepthook = original
        return buf.getvalue()

    def test_install_path_free_excepthook_masks_credentials_before_shortening_paths(self):
        cases = (
            (
                ValueError("401 refused api_key=ab/opaque"),
                ("opaque",),
                ("api_key=[REDACTED]",),
            ),
            (
                RuntimeError("failed at /home/alice/secret_dir/worker.py with Bearer SyntheticToken123456/tailPart"),
                ("tailPart", "alice", "secret_dir"),
                ("Bearer [REDACTED]", "worker.py"),
            ),
            (
                ValueError("GET https://reader:secretPart@host.example/v1 failed at /srv/private/book.txt"),
                ("secretPart", "reader", "host.example", "private"),
                ("GET <redacted> failed at book.txt",),
            ),
            (
                ValueError("failed at /srv/private/book.txt Authorization: Basic headPart/tailSecret"),
                ("headPart", "tailSecret", "private"),
                ("Authorization: [REDACTED]", "book.txt"),
            ),
            (
                ValueError("sk-Synthetic0123456789/opaqueTail"),
                ("opaqueTail", "Synthetic0123456789"),
                ("[REDACTED]",),
            ),
        )
        for error, forbidden, required in cases:
            with self.subTest(error=str(error)):
                rendered = self._run_installed_excepthook(error)
                for secret in forbidden:
                    self.assertNotIn(secret, rendered)
                for expected in required:
                    self.assertIn(expected, rendered)
                self.assertIn('File "test_lane_dr_safety_llm.py"', rendered)
                self.assertNotIn(str(APP_DIR), rendered)

    def test_cli_scripts_real_excepthook_masks_slash_credentials_and_strips_paths(self):
        cli_scripts = (
            ("generate_script.py", "os"),
            ("three_pass_generate.py", "os"),
            ("train_lora.py", "os"),
        )
        message = "401 refused api_key=ab/opaque while opening /srv/private_dir/input.txt"
        for filename, trigger_module in cli_scripts:
            script_path = APP_DIR / filename
            with self.subTest(script=filename):
                original_hook = sys.excepthook
                original_import = builtins.__import__
                buf = io.StringIO()

                def synthetic_import(
                    name, globals=None, locals=None, fromlist=(), level=0,
                    *, _trigger=trigger_module, _filename=filename, _orig=original_import,
                ):
                    if (name == _trigger and globals
                            and Path(globals.get("__file__", "")).name == _filename):
                        raise ValueError(message)
                    return _orig(name, globals, locals, fromlist, level)

                try:
                    with patch.object(builtins, "__import__", synthetic_import):
                        try:
                            runpy.run_path(str(script_path), run_name="__main__")
                        except ValueError as caught:
                            with contextlib.redirect_stderr(buf):
                                sys.excepthook(type(caught), caught, caught.__traceback__)
                finally:
                    sys.excepthook = original_hook
                rendered = buf.getvalue()
                self.assertIn("api_key=[REDACTED]", rendered)
                self.assertIn("input.txt", rendered)
                self.assertNotIn("opaque", rendered)
                self.assertNotIn("private_dir", rendered)
                self.assertNotIn(str(APP_DIR), rendered)

    def test_real_subprocess_excepthook_masks_slash_secret(self):
        code = (
            "from review_startup import install_path_free_excepthook\n"
            "install_path_free_excepthook()\n"
            "raise ValueError('401 refused api_key=ab/opaque at /srv/private_dir/book.txt')\n"
        )
        env = dict(os.environ, PYTHONPATH=str(APP_DIR))
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertNotEqual(0, proc.returncode)
        self.assertIn("api_key=[REDACTED]", proc.stderr)
        self.assertIn("book.txt", proc.stderr)
        self.assertNotIn("opaque", proc.stderr)
        self.assertNotIn("private_dir", proc.stderr)

    def test_app_startup_recovery_warning_masks_credentials(self):
        self.assertIs(diagnostics.get_safe_error, app_module.get_safe_error)
        error = ValueError("401 refused api_key=ab/opaque at /srv/private_dir/state.json")
        with patch.object(app_module, "record_failure") as recorded, \
                self.assertLogs(app_module.logger, level="WARNING") as captured:
            app_module._skip_startup_recovery("book_recovery", error)
        recorded.assert_called_once()
        joined = "\n".join(captured.output)
        self.assertIn("api_key=[REDACTED]", joined)
        self.assertIn("state.json", joined)
        self.assertNotIn("opaque", joined)
        self.assertNotIn("private_dir", joined)

    def test_blank_header_ending_with_equals_masks_next_line_value(self):
        raw = "Cookie:\nAuthorization=\nopaque"
        expected = "Cookie:\nAuthorization=\n[REDACTED]"
        masked = diagnostics.get_redacted_credentials(raw)
        self.assertEqual(expected, masked)
        self.assertEqual(expected, diagnostics.get_redacted_credentials(masked))
        self.assertEqual("Cookie:\nAuthorization:", diagnostics.get_redacted_credentials("Cookie:\nAuthorization:"))

    @given(
        label=st.sampled_from(("api_key=", "access_token=", "client_secret=", "password=")),
        head=st.text(alphabet=string.ascii_letters + string.digits, min_size=1, max_size=8),
        tail=st.text(alphabet=string.ascii_letters + string.digits, min_size=6, max_size=16),
    )
    @example(label="api_key=", head="ab", tail="opaqueSecret")
    def test_excepthook_masks_arbitrary_slash_credentials_and_strips_local_dir(self, label, head, tail):
        error = ValueError(f"401 refused {label}{head}/{tail} while reading /srv/private_dir/sample.json")
        rendered = self._run_installed_excepthook(error)
        self.assertNotIn(tail, rendered)
        self.assertNotIn("private_dir", rendered)
        self.assertIn(f"{label}[REDACTED]", rendered)
        self.assertIn("sample.json", rendered)


class Issue4728FailoverRetryDelayDefaultsTests(unittest.TestCase):
    """#4728: failover profiles omitting retry-delay keys inherit Setup defaults."""

    def test_omitted_failover_retry_delays_use_setup_defaults(self):
        expected_setup = get_llm_retry_delay_settings({})
        for config in ({}, {"model_name": "backup", "base_url": "http://localhost:1234/v1"}):
            with self.subTest(config=config):
                policy = badigadi_llm.get_failover_request_policy(config)
                self.assertEqual(1.0, policy["retry_initial_delay_seconds"])
                self.assertEqual(2.0, policy["retry_multiplier"])
                self.assertEqual(30.0, policy["retry_max_delay_seconds"])
                self.assertEqual(0.2, policy["retry_jitter"])
                for key, expected in expected_setup.items():
                    self.assertEqual(float(expected), policy[key])

    def test_llm_config_default_changes_flow_into_failover_policy(self):
        fields = LLMConfig.model_fields
        with patch.object(fields["retry_initial_delay_seconds"], "default", 4), \
                patch.object(fields["retry_jitter"], "default", 0.35):
            policy = badigadi_llm.get_failover_request_policy({})
        self.assertEqual(4.0, policy["retry_initial_delay_seconds"])
        self.assertEqual(0.35, policy["retry_jitter"])

    def test_explicit_zero_and_partial_failover_retry_delays_are_preserved(self):
        zero_cfg = {
            "retry_initial_delay_seconds": 0,
            "retry_multiplier": 1,
            "retry_max_delay_seconds": -0.0,
            "retry_jitter": -0.0,
        }
        policy = badigadi_llm.get_failover_request_policy(zero_cfg)
        self.assertEqual(0.0, policy["retry_initial_delay_seconds"])
        self.assertEqual(1.0, policy["retry_multiplier"])
        self.assertEqual(0.0, policy["retry_max_delay_seconds"])
        self.assertEqual(0.0, policy["retry_jitter"])
        self.assertEqual(1.0, math.copysign(1.0, policy["retry_max_delay_seconds"]))
        self.assertEqual(1.0, math.copysign(1.0, policy["retry_jitter"]))

        partial = badigadi_llm.get_failover_request_policy({"retry_initial_delay_seconds": 0})
        self.assertEqual(0.0, partial["retry_initial_delay_seconds"])
        self.assertEqual(2.0, partial["retry_multiplier"])
        self.assertEqual(30.0, partial["retry_max_delay_seconds"])
        self.assertEqual(0.2, partial["retry_jitter"])

    def test_ensure_run_request_params_applies_setup_defaults_on_failover(self):
        from openai import OpenAI

        sdk = OpenAI(base_url="http://fixture.invalid/v1", api_key="fixture", max_retries=0)
        self.addCleanup(sdk.close)
        wrapped = llm_provider.ConfiguredOpenAI(sdk, {})
        primary = badigadi_llm.LLMGenParams(
            context_length=8192,
            retry_initial_delay_seconds=5,
            retry_multiplier=4,
            retry_max_delay_seconds=60,
            retry_jitter=0.5,
        )
        for label, extra, expected in (
            ("omitted_defaults", {}, (1.0, 2.0, 30.0, 0.2)),
            ("explicit_zeros", {"retry_initial_delay_seconds": 0, "retry_jitter": 0}, (0.0, 2.0, 30.0, 0.0)),
        ):
            with self.subTest(case=label):
                secondary = {
                    "base_url": "http://local.invalid/v1",
                    "model_name": "local",
                    "api_key": "fixture",
                    **extra,
                }
                client = llm_provider.FailoverClient(
                    wrapped, "remote", wrapped, "local",
                    secondary_label="local", secondary_config=secondary,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    client.failover({"category": "rate_limited"})
                with patch("lmstudio_settings.get_current_status", return_value={
                    "available": True, "loaded": True, "context_length": 8192, "parallel": 1,
                }):
                    effective = badigadi_llm.ensure_run_request_params(client, primary)
                self.assertEqual(
                    expected,
                    (
                        effective.retry_initial_delay_seconds,
                        effective.retry_multiplier,
                        effective.retry_max_delay_seconds,
                        effective.retry_jitter,
                    ),
                )


class Issue4738ChunkStatusJournalFollowupTests(unittest.TestCase):
    """#4738: same-ID snapshot guard, post-read stale-save fencing, restart log, digest ordering."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "chunks.json"
        self.rows = [
            {"uid": "one", "text": "first", "status": "pending"},
            {"uid": "two", "text": "second", "status": "pending"},
        ]
        self.book = {"active_book_id": "book", "book_generation": "generation"}
        self.start_book()

    def start_book(self):
        self.path.write_bytes(json.dumps(self.rows, indent=2).encode("utf-8"))
        self.manager().path.unlink(missing_ok=True)
        self.manager()._generation_path.unlink(missing_ok=True)

    def manager(self):
        return journal.ChunkStatusJournal(self.path, self.book)

    def _restart(self, *, identical):
        first, second = self.manager(), self.manager()
        if identical:
            first.apply_update("one", {"status": "generating"})
            second.apply_update("one", {"status": "pending"})
            before = self.path.read_bytes()
            second.save_compacted(second.get_rows())
            self.assertEqual(before, self.path.read_bytes())
        else:
            first.apply_update("one", {"status": "done"})
            second.save_compacted(second.get_rows())
        second.apply_update("two", {"status": "done", "audio_path": "voicelines/kept.wav"})
        return first

    def test_same_journal_id_with_different_snapshot_is_rejected_even_without_epoch(self):
        # Epochless journal formats (#4386 intermediate builds) carry journal_id
        # without journal_epoch. Keeping that same journal_id while naming a
        # different snapshot (with edited or dropped records) must be refused.
        for variant in ("epochless_to_epochless", "epochless_to_modern", "modern_to_modern"):
            with self.subTest(variant=variant):
                self.start_book()
                manager = self.manager()
                if variant == "modern_to_modern":
                    manager.apply_update("one", {"status": "done"})
                    manager.apply_update("two", {"status": "error"})
                    header = json.loads(manager.path.read_bytes().splitlines()[0])
                else:
                    header = {
                        "version": 1,
                        "book_identity": self.book,
                        "snapshot_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                        "journal_id": "shared-journal-id",
                    }
                    update1 = {"sequence": 1, "type": "update", "uid": "one", "changes": {"status": "done"}}
                    update2 = {"sequence": 2, "type": "update", "uid": "two", "changes": {"status": "error"}}
                    manager.path.write_bytes(
                        b"\n".join(json.dumps(x).encode("utf-8") for x in (header, update1, update2)) + b"\n"
                    )
                    self.assertEqual("error", manager.get_row("two")["status"])

                swapped_rows = [dict(self.rows[0], text="tampered"), self.rows[1]]
                swapped_snapshot = json.dumps(swapped_rows, indent=2).encode("utf-8")
                new_header = {
                    "version": 1,
                    "book_identity": self.book,
                    "snapshot_sha256": hashlib.sha256(swapped_snapshot).hexdigest(),
                    "journal_id": header["journal_id"],
                }
                if variant in ("epochless_to_modern", "modern_to_modern"):
                    new_header["journal_epoch"] = header.get("journal_epoch", "epoch-new")
                    new_header["journal_generation"] = int(header.get("journal_generation") or 0) + 1
                # Drop record 2 and alter record 1 under the reused journal_id.
                altered_record = {"sequence": 1, "type": "update", "uid": "one", "changes": {"status": "pending"}}
                replaced_journal = (
                    json.dumps(new_header).encode("utf-8")
                    + b"\n"
                    + json.dumps(altered_record).encode("utf-8")
                    + b"\n"
                )
                self.path.write_bytes(swapped_snapshot)
                manager.path.write_bytes(replaced_journal)

                with self.assertRaisesRegex(ValueError, "outside this journal"):
                    manager.get_rows()
                with self.assertRaisesRegex(ValueError, "outside this journal"):
                    manager.apply_update("two", {"error": "late"})
                with self.assertRaisesRegex(ValueError, "outside this journal"):
                    manager.get_rows_from_bytes(swapped_snapshot, replaced_journal)
                self.assertEqual((swapped_snapshot, replaced_journal), (self.path.read_bytes(), manager.path.read_bytes()))

        # Control: a lawful restart from an epochless journal with a NEW journal_id succeeds.
        self.start_book()
        manager = self.manager()
        old_header = {
            "version": 1,
            "book_identity": self.book,
            "snapshot_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "journal_id": "old-id",
        }
        manager.path.write_bytes(json.dumps(old_header).encode("utf-8") + b"\n")
        manager.apply_update("one", {"status": "done"})
        second = self.manager()
        second.save_compacted(second.get_rows())
        second.apply_update("two", {"status": "error"})
        self.assertEqual("error", manager.get_row("two")["status"])

    def test_stale_save_refused_after_intermediate_row_read_following_restart(self):
        for identical in (False, True):
            for intermediate in ("get_row", "is_audio_path_referenced", "apply_update"):
                with self.subTest(identical=identical, intermediate=intermediate):
                    self.start_book()
                    earlier = self._restart(identical=identical)
                    stale = copy.deepcopy(earlier._rows)
                    self.assertNotEqual(stale, self.manager().get_rows())

                    if intermediate == "get_row":
                        self.assertEqual("one", earlier.get_row("one")["uid"])
                    elif intermediate == "is_audio_path_referenced":
                        self.assertTrue(earlier.is_audio_path_referenced("voicelines/kept.wav"))
                    else:
                        earlier.apply_update("one", {"error": "intermediate"})

                    expected = self.manager().get_rows()
                    files = self.path.read_bytes(), earlier.path.read_bytes()
                    for _ in range(2):
                        with self.assertRaisesRegex(ValueError, "outside this journal"):
                            earlier.save_compacted(stale)
                        self.assertEqual(files, (self.path.read_bytes(), earlier.path.read_bytes()))
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        earlier.get_rows_from_bytes(files[0], files[1], compact=True)

                    # Re-reading the full row list clears the stale-save fence.
                    if intermediate == "is_audio_path_referenced":
                        fresh = earlier.get_rows_from_bytes(files[0], files[1], compact=False)
                    else:
                        fresh = earlier.get_rows()
                    self.assertEqual(expected, fresh)
                    earlier.save_compacted(fresh)
                    saved = json.loads(self.path.read_bytes())
                    self.assertEqual("voicelines/kept.wav", saved[1]["audio_path"])

    def test_stale_save_refused_after_compaction_without_new_journal_and_row_read(self):
        self.start_book()
        first, second = self.manager(), self.manager()
        first.apply_update("one", {"status": "done"})
        stale = first.get_rows()
        second.apply_update("two", {"status": "done", "audio_path": "voicelines/kept.wav"})
        second.save_compacted(second.get_rows())
        self.assertFalse(first.path.exists())
        self.assertEqual("done", first.get_row("two")["status"])
        snapshot = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "outside this journal"):
            first.save_compacted(stale)
        self.assertEqual(snapshot, self.path.read_bytes())
        fresh = first.get_rows()
        first.save_compacted(fresh)
        self.assertEqual("voicelines/kept.wav", json.loads(self.path.read_bytes())[1]["audio_path"])

        # A fresh manager with no external restart can compact directly without a prior get_rows().
        direct = self.manager()
        direct.apply_update("one", {"error": "direct"})
        direct.save_compacted([dict(fresh[0], error="direct"), fresh[1]])
        self.assertEqual("direct", json.loads(self.path.read_bytes())[0]["error"])

    def test_adopting_restarted_journal_emits_concise_info_log(self):
        for identical in (False, True):
            with self.subTest(identical=identical):
                self.start_book()
                earlier = self._restart(identical=identical)
                gen = json.loads(earlier.path.read_bytes().splitlines()[0])["journal_generation"]
                with self.assertLogs(journal.logger, level="INFO") as captured:
                    self.assertEqual("voicelines/kept.wav", earlier.get_row("two")["audio_path"])
                adoption_lines = [line for line in captured.output if "Adopted restarted" in line]
                self.assertEqual(1, len(adoption_lines), captured.output)
                self.assertIn("chunks.json.status.jsonl", adoption_lines[0])
                self.assertIn(f"generation {gen}", adoption_lines[0])
                self.assertNotIn(str(self.path.parent), adoption_lines[0])

                # Subsequent cached read or ordinary append does not log adoption again.
                with patch.object(journal.logger, "info") as info_mock:
                    earlier.get_row("one")
                    earlier.apply_update("one", {"error": "ordinary"})
                info_mock.assert_not_called()

        # Adopting a legacy-format restart without a generation logs "generation legacy".
        self.start_book()
        legacy_a, legacy_b = self.manager(), self.manager()
        first_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        legacy_a.path.write_bytes(
            json.dumps({"version": 1, "book_identity": self.book, "snapshot_sha256": first_digest}).encode("utf-8") + b"\n"
        )
        legacy_a.apply_update("one", {"status": "done"})
        rows = legacy_b.get_rows()
        rows[0]["text"] = "legacy-restarted"
        legacy_b.save_compacted(rows)
        next_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        legacy_b.path.write_bytes(
            json.dumps({"version": 1, "book_identity": self.book, "snapshot_sha256": next_digest}).encode("utf-8") + b"\n"
        )
        legacy_b.apply_update("two", {"status": "error"})
        with self.assertLogs(journal.logger, level="INFO") as captured:
            self.assertEqual("error", legacy_a.get_row("two")["status"])
        self.assertTrue(
            any("Adopted restarted chunk status journal chunks.json.status.jsonl (generation legacy)" in line
                for line in captured.output),
            captured.output,
        )

    def test_rollback_digest_ordering_covers_both_directions_for_all_operations(self):
        # Find two modified texts whose snapshot SHA-256 digests sort strictly
        # below and strictly above the initial snapshot's SHA-256 digest.
        base_bytes = self.path.read_bytes()
        base_digest = hashlib.sha256(base_bytes).hexdigest()
        lower_text = higher_text = None
        for idx in range(100):
            candidate = f"variant-{idx}"
            rows = [dict(self.rows[0], status="done", text=candidate), self.rows[1]]
            digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")).hexdigest()
            if digest < base_digest and lower_text is None:
                lower_text = candidate
            elif digest > base_digest and higher_text is None:
                higher_text = candidate
            if lower_text and higher_text:
                break
        self.assertIsNotNone(lower_text)
        self.assertIsNotNone(higher_text)

        directions = []
        for text in (lower_text, higher_text):
            with self.subTest(text=text):
                self.start_book()
                before = self.path.read_bytes()
                manager = self.manager()
                manager.apply_update("one", {"status": "done"})
                rows = manager.get_rows()
                rows[0]["text"] = text
                # Interrupt right before journal deletion so the compact record remains.
                real_unlink = Path.unlink

                def fail_unlink(target, *args, _path=manager.path, _real=real_unlink, **kwargs):
                    if target == _path:
                        raise OSError("interrupted")
                    return _real(target, *args, **kwargs)

                with patch.object(Path, "unlink", fail_unlink), self.assertRaisesRegex(OSError, "interrupted"):
                    manager.save_compacted(rows)
                self.assertEqual(rows, manager.get_rows())
                directions.append(manager._snapshot_sha256 > hashlib.sha256(before).hexdigest())

                # Roll snapshot back to `before` and verify read, update, and compact all refuse.
                self.path.write_bytes(before)
                with patch.object(journal.logger, "warning"):
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        manager.get_rows()
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        manager.apply_update("two", {"status": "error"})
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        manager.save_compacted(rows)
                self.assertEqual(before, self.path.read_bytes())
        self.assertEqual([False, True], sorted(directions))

        # Also verify legacy snapshot-change adoption in both digest orders.
        legacy_orders = []
        for text in (lower_text, higher_text):
            with self.subTest(legacy_text=text):
                self.start_book()
                first, second = self.manager(), self.manager()
                first_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
                legacy_header = {"version": 1, "book_identity": self.book, "snapshot_sha256": first_digest}
                first.path.write_bytes(json.dumps(legacy_header).encode("utf-8") + b"\n")
                first.apply_update("one", {"status": "done"})
                rows = second.get_rows()
                rows[0]["text"] = text
                second.save_compacted(rows)
                second_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
                legacy_orders.append(second_digest > first_digest)
                second_header = {"version": 1, "book_identity": self.book, "snapshot_sha256": second_digest}
                second.path.write_bytes(json.dumps(second_header).encode("utf-8") + b"\n")
                second.apply_update("two", {"status": "error"})
                self.assertEqual("error", first.get_row("two")["status"])
        self.assertEqual([False, True], sorted(legacy_orders))


class Issue4750GitignoreChunkJournalTests(unittest.TestCase):
    """#4750: .gitignore covers chunks.json.status.jsonl and .torn-* backups."""

    def test_gitignore_ignores_chunk_status_journal_and_torn_backups_next_to_chunks_json(self):
        lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("chunks.json", lines)
        idx = lines.index("chunks.json")
        nearby = lines[idx : idx + 4]
        self.assertIn("chunks.json.status.jsonl", nearby)
        self.assertIn("chunks.json.status.jsonl.torn-*", nearby)

        for ignored_name in ("chunks.json.status.jsonl", "chunks.json.status.jsonl.torn-0123456789abcdef"):
            with self.subTest(path=ignored_name):
                proc = subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "check-ignore", "--no-index", ignored_name],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(0, proc.returncode, proc.stderr)
                self.assertEqual(ignored_name, proc.stdout.strip())

        unignored = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "--no-index", "chunks.json.status.keep"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(1, unignored.returncode, unignored.stdout)


class Issue4751LongFormatSpecPromptValidationTests(unittest.TestCase):
    """#4751: >4,300-digit format specs return brace errors (400/422), never HTTP 500."""

    def setUp(self):
        self.app = FastAPI()
        self.app.add_exception_handler(AppError, handle_app_error)
        self.app.include_router(system.router)
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.path = Path(self.root.name, "config.json")
        self.path.write_text("{}", encoding="utf-8")
        config_ctx = patch_family(
            (system, julie_config_secrets, julie_config_validation, julie_gpu_stats),
            "CONFIG_PATH",
            str(self.path),
        )
        config_ctx.__enter__()
        self.addCleanup(config_ctx.__exit__, None, None, None)
        patcher = patch.object(
            system, "project_manager", SimpleNamespace(reset_engine=lambda: None, engine=None)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_long_digit_format_specs_raise_brace_error_instead_of_value_error(self):
        bad_templates = (
            "{roster:" + "0" * 4301 + "} {batch}",
            "{roster:>" + "0" * 4301 + "10} {batch}",
            "{roster:." + "0" * 4301 + "s} {batch}",
            "{roster:" + "9" * 4301 + "} {batch}",
            "{roster:" + "\u0660" * 4301 + "} {batch}",
            "{roster:" + "0" * 101 + "} {batch}",
            "{roster:>00001001} {batch}",
        )
        for template in bad_templates:
            with self.subTest(length=len(template), sample=template[:24]):
                with self.assertRaises(PromptTemplateBraceError):
                    validate_prompt_template_braces(template, ("roster", "batch"), step="Step 2", preset="long")

        # Valid bounded specs remain accepted.
        valid_templates = (
            "{roster:00001000} {batch}",
            "{roster:>1000} {batch}",
            "{roster:" + "0" * 100 + "} {batch}",
            "{roster:.10s} {batch}",
        )
        for template in valid_templates:
            with self.subTest(valid_length=len(template)):
                self.assertEqual(
                    template,
                    validate_prompt_template_braces(template, ("roster", "batch"), step="Step 2", preset="ok"),
                )

    def test_config_preview_and_save_return_400_and_422_for_over_4300_digit_spec(self):
        name = "long-spec-fixture"
        initial = _config_payload(
            {"attribution_preset": name},
            [{"name": name, "variant": "default", "system_prompt": "S", "user_prompt": "{roster} {batch}"}],
        )
        before = json.dumps(initial).encode("utf-8")
        self.path.write_bytes(before)

        cases = (
            (
                "step2_4301_zeros",
                _config_payload(
                    {"attribution_preset": name},
                    [{
                        "name": name,
                        "variant": "default",
                        "system_prompt": "S",
                        "user_prompt": "{roster} {batch} {roster:" + "0" * 4301 + "}",
                    }],
                ),
                "Step 2",
                name,
            ),
            (
                "step2_4301_precision",
                _config_payload(
                    {"attribution_preset": name},
                    [{
                        "name": name,
                        "variant": "default",
                        "system_prompt": "S",
                        "user_prompt": "{roster} {batch} {roster:." + "0" * 4301 + "s}",
                    }],
                ),
                "Step 2",
                name,
            ),
            (
                "step1_4301_zeros",
                _config_payload({
                    "pass1_preset": "p1-long",
                    "pass1_prompt_presets": [{
                        "name": "p1-long",
                        "system_prompt": "S",
                        "user_prompt": "{chunk:" + "0" * 4301 + "}",
                    }],
                }),
                "Step 1",
                "p1-long",
            ),
            (
                "step3_4301_zeros",
                _config_payload({
                    "pass3_preset": "p3-long",
                    "pass3_prompt_presets": [{
                        "name": "p3-long",
                        "system_prompt": "S",
                        "user_prompt": "{batch:>" + "0" * 4301 + "10}",
                    }],
                }),
                "Step 3",
                "p3-long",
            ),
        )
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for label, proposal, expected_step, expected_preset in cases:
                with self.subTest(case=label):
                    preview = client.post("/api/config/preview", json=proposal)
                    self.assertEqual(400, preview.status_code, preview.text)
                    self.assertIn("Settings preview did not pass Save validation", preview.json()["detail"])
                    self.assertEqual(before, self.path.read_bytes())

                    saved = client.post("/api/config", json=proposal)
                    self.assertEqual(422, saved.status_code, saved.text)
                    body = saved.json()
                    self.assertEqual("error.prompts.unescaped_braces", body.get("message_key"))
                    self.assertEqual(expected_step, body["message_values"]["step"])
                    self.assertEqual(expected_preset, body["message_values"]["preset"])
                    self.assertEqual(before, self.path.read_bytes())

    @given(
        prefix=st.sampled_from(("", ">", "<", "^", ".")),
        digit=st.sampled_from(("0", "9", "\u0660")),
        count=st.integers(min_value=101, max_value=4500),
        suffix=st.sampled_from(("", "s", "10")),
    )
    @example(prefix="", digit="0", count=4301, suffix="")
    @example(prefix=".", digit="0", count=4301, suffix="s")
    def test_arbitrary_long_format_spec_digits_never_leak_raw_value_error(self, prefix, digit, count, suffix):
        template = "{roster:" + prefix + (digit * count) + suffix + "} {batch}"
        with self.assertRaises(PromptTemplateBraceError):
            validate_prompt_template_braces(template, ("roster", "batch"), step="Step 2", preset="prop")


if __name__ == "__main__":
    unittest.main()
