"""#3884: A damaged active-book journal must not stop the app at startup."""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import app as app_module
import book_state_recovery as recovery
import book_state_transaction as books
from routers import editor, scripts_library, voice_library
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
import ghislaine_book_journal
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
from tests.refactor_patch_helpers import get_editor_family, patch_family


def _run_startup(root, *, hooks=None):
    """Run app.lifespan against an isolated data folder."""
    steps = hooks if hooks is not None else {}

    async def start():
        async with app_module.lifespan(app_module.app):
            pass

    scripts_dir = root / "scripts"
    scripts_dir.mkdir(exist_ok=True)
    with patch("core.DATA_DIR", str(root)), \
         patch.object(app_module, "DATA_DIR", str(root)), \
         patch.object(app_module, "SCRIPTS_DIR", str(scripts_dir)), \
         patch.object(app_module, "reset_stuck_chunks",
                      side_effect=lambda: (steps.__setitem__("reset", True), 0)[1]), \
         patch.object(app_module, "finish_interrupted_voice_deletions",
                      side_effect=lambda: steps.__setitem__("voices", True)), \
         patch.object(app_module, "mark_interrupted_runs",
                      side_effect=lambda *a, **k: (steps.__setitem__("runs", True), [])[1]), \
         patch.object(app_module.evaluation_reviews, "prune_sessions",
                      side_effect=lambda *a, **k: (steps.__setitem__("prune", True), 0)[1]):
        asyncio.run(start())
    return steps


class DamagedActiveJournalStartupTests(unittest.TestCase):
    def _seed_book(self, root):
        (root / "scripts").mkdir(exist_ok=True)
        (root / "annotated_script.json").write_text(
            json.dumps([{"speaker": "Narrator", "text": "Hello world."}]),
            encoding="utf-8",
        )
        (root / "voice_config.json").write_text("{}", encoding="utf-8")
        (root / "chunks.json").write_text(
            json.dumps([{"id": 0, "uid": "u1", "speaker": "Narrator",
                         "text": "Hello world.", "status": "pending", "audio_path": None}]),
            encoding="utf-8",
        )

    def test_damaged_active_journal_variants_allow_startup_and_preserve_bytes(self):
        cases = (
            ("half_written", b"{bad"),
            ("empty_file", b""),
            ("empty_object", b"{}"),
            ("empty_array", b"[]"),
            ("null_bytes", b"\x00\x00\x00\x00"),
            ("newer", json.dumps({
                "version": 99,
                "phase": "publishing",
                "workspace": ".book-switch-future",
                "entries": [{"path": "annotated_script.json", "existed": False,
                             "old_sha256": None, "new_sha256": "0" * 64}],
            }).encode("utf-8")),
        )
        for label, payload in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._seed_book(root)
                journal = root / books.JOURNAL
                journal.write_bytes(payload)
                with self.assertLogs("AlexandriaUI", level="WARNING") as logs:
                    steps = _run_startup(root)
                self.assertEqual(payload, journal.read_bytes())
                self.assertFalse(steps.get("reset", False))
                self.assertTrue(steps.get("voices"))
                self.assertTrue(steps.get("runs"))
                self.assertTrue(steps.get("prune"))
                joined = "\n".join(logs.output)
                self.assertIn(books.JOURNAL, joined)
                self.assertIn("book_state_recovery.py inspect", joined)
                summary = recovery.get_book_recovery_summary(str(root))
                self.assertEqual("unreadable", summary["status"])
                self.assertEqual("newer" if label == "newer" else "damaged", summary["reason"])
                self.assertTrue(any("book_state_recovery.py inspect" in item["command"]
                                    for item in summary["commands"]))
                with self.assertRaises(books.BookTransactionError):
                    with books.ensure_book_state(str(root)):
                        pass
                self.assertEqual(payload, journal.read_bytes())

    def test_unreadable_permission_journal_allows_startup_and_refuses_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_book(root)
            journal = root / books.JOURNAL
            original = b'{"version":3,"phase":"publishing"}'
            journal.write_bytes(original)
            if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
                os.chmod(journal, 0o000)
                try:
                    with self.assertLogs("AlexandriaUI", level="WARNING") as logs:
                        steps = _run_startup(root)
                    self.assertTrue(steps.get("voices"))
                    self.assertTrue(steps.get("runs"))
                    self.assertIn(books.JOURNAL, "\n".join(logs.output))
                    with self.assertRaises(books.BookTransactionError):
                        with books.ensure_book_state(str(root)):
                            pass
                finally:
                    os.chmod(journal, 0o600)
                self.assertEqual(original, journal.read_bytes())
            # Also exercise PermissionError portably (works under root or Windows too).
            with patch_family((ghislaine_book_journal, ghislaine_book_transaction_recovery, books), '_read_book_journal',
                              side_effect=ValueError("Active-book journal could not be read")):
                with self.assertLogs("AlexandriaUI", level="WARNING") as logs:
                    steps = _run_startup(root)
                self.assertTrue(steps.get("voices"))
                self.assertIn(books.JOURNAL, "\n".join(logs.output))
            self.assertEqual(original, journal.read_bytes())

    def test_directory_at_journal_path_allows_startup_and_stays_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_book(root)
            journal = root / books.JOURNAL
            journal.mkdir()
            sentinel = journal / "inside.txt"
            sentinel.write_bytes(b"keep-me")
            with self.assertLogs("AlexandriaUI", level="WARNING") as logs:
                steps = _run_startup(root)
            self.assertTrue(journal.is_dir())
            self.assertEqual(b"keep-me", sentinel.read_bytes())
            self.assertTrue(steps.get("voices"))
            self.assertTrue(steps.get("runs"))
            self.assertIn(books.JOURNAL, "\n".join(logs.output))
            self.assertEqual("unreadable", recovery.get_book_recovery_summary(str(root))["status"])
            with self.assertRaises(books.BookTransactionError):
                with books.ensure_book_state(str(root)):
                    pass
            self.assertEqual(b"keep-me", sentinel.read_bytes())

    def test_power_loss_truncation_at_every_write_prefix_allows_startup(self):
        sample = json.dumps({
            "version": 3,
            "phase": "publishing",
            "workspace": ".book-switch-cut",
            "entries": [{
                "path": "annotated_script.json",
                "existed": False,
                "old_sha256": None,
                "new_sha256": "a" * 64,
                "new_file_identity": [1, 2],
            }],
        }).encode("utf-8")
        # Stop at every structural cut point from 0 bytes to 1 byte short.
        cut_points = sorted({0, 1, 2, 5, 16, len(sample) // 4, len(sample) // 2,
                             (3 * len(sample)) // 4, len(sample) - 2, len(sample) - 1})
        for cut in cut_points:
            prefix = sample[:cut]
            with self.subTest(cut=cut), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._seed_book(root)
                journal = root / books.JOURNAL
                journal.write_bytes(prefix)
                steps = _run_startup(root)
                self.assertEqual(prefix, journal.read_bytes())
                self.assertTrue(steps.get("runs"))
                with self.assertRaises(books.BookTransactionError):
                    with books.ensure_book_state(str(root)):
                        pass

    def test_http_recovery_and_safe_reads_work_while_active_book_mutations_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_book(root)
            journal = root / books.JOURNAL
            damaged = b"{truncated-after-power-loss"
            journal.write_bytes(damaged)
            with patch("core.DATA_DIR", str(root)), \
                 patch.object(app_module, "DATA_DIR", str(root)), \
                 patch.object(app_module, "SCRIPTS_DIR", str(root / "scripts")), \
                 patch.object(scripts_library, "DATA_DIR", str(root)), \
                 patch.object(scripts_library, "SCRIPTS_DIR", str(root / "scripts")), \
                 patch_family(get_editor_family(), "DATA_DIR", str(root)), \
                 patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(voice_library, "VOICE_LIBRARY_PATH", str(root / "voice_library.json")), \
                 TestClient(app_module.app, raise_server_exceptions=False) as client:
                home = client.get("/")
                self.assertEqual(200, home.status_code)
                rec = client.get("/api/book/recovery")
                self.assertEqual(200, rec.status_code)
                body = rec.json()
                self.assertEqual("unreadable", body["status"])
                self.assertTrue(any("book_state_recovery.py inspect" in c["command"]
                                    for c in body["commands"]))
                # Safe non-active-book read keeps working.
                voices = client.get("/api/voice_library")
                self.assertEqual(200, voices.status_code)
                # Active-book mutations refuse without changing the journal.
                for method, path, payload in (
                    ("POST", "/api/scripts/save", {"name": "demo"}),
                    ("POST", "/api/cancel_audio", {}),
                ):
                    response = client.request(method, path, json=payload)
                    self.assertGreaterEqual(response.status_code, 400, f"{path}: {response.text}")
                    self.assertNotIn(str(root), response.text)
            self.assertEqual(damaged, journal.read_bytes())

    def test_every_kind_of_stuck_journal_lets_the_app_start(self):
        # An old v1 journal needs its own command; it is not damaged.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_book(root)
            legacy = json.dumps({
                "version": 1, "phase": "committed", "workspace": ".book-switch-" + "b" * 32,
                "entries": [{"path": "state.json", "existed": False, "old_sha256": None, "new_sha256": None}],
            }).encode("utf-8")
            (root / books.JOURNAL).write_bytes(legacy)
            with self.assertRaises(books.BookJournalMigrationRequired), books.ensure_book_state(str(root)):
                pass
            with self.assertLogs("AlexandriaUI", level="WARNING") as logs:
                self.assertEqual({"voices": True, "runs": True, "prune": True}, _run_startup(root))
            self.assertIn(books.JOURNAL, "\n".join(logs.output))
            self.assertEqual(legacy, (root / books.JOURNAL).read_bytes())
            summary = recovery.get_book_recovery_summary(str(root))
            self.assertEqual(("migration_required", None), (summary["status"], summary["reason"]))
        self.assertEqual({books.BookTransactionError, books.BookJournalMigrationRequired,
                          books.BookJournalPublicationUncertain, books.BookExchangeDiverged},
                         set(app_module.BOOK_JOURNAL_FAULTS))
        for fault in app_module.BOOK_JOURNAL_FAULTS:
            with self.subTest(fault.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._seed_book(root)
                with patch.object(app_module, "ensure_book_state", side_effect=fault("stopped")), \
                     self.assertLogs("AlexandriaUI", level="WARNING") as logs:
                    self.assertEqual({"voices": True, "runs": True, "prune": True}, _run_startup(root))
                self.assertIn("book_state_recovery.py inspect", "\n".join(logs.output))

    def test_a_folder_that_cannot_be_read_is_not_called_a_damaged_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_book(root)
            report = books.inspect_book_recovery_state(root)
            with patch.object(books, "inspect_book_recovery_state",
                              return_value={**report, "retained_error": "PermissionError: denied"}):
                self.assertEqual(("unreadable", "folder"), self._get_state(root))
            self.assertEqual(("clean", None), self._get_state(root))
            (root / books.JOURNAL).write_bytes(b"{}")
            for error, reason in ((PermissionError("denied"), "folder"), (json.JSONDecodeError("bad", "", 0), "damaged")):
                failure = ValueError("Active-book journal could not be read")
                failure.__cause__ = error
                with patch_family((ghislaine_book_transaction_recovery, books), 'get_book_journal_diagnostic', return_value=("invalid", failure)):
                    self.assertEqual(("unreadable", reason), self._get_state(root))
            for version in (True, "9", 4):
                (root / books.JOURNAL).write_text(json.dumps({"version": version}), encoding="utf-8")
                self.assertEqual(("unreadable", "damaged"), self._get_state(root))

    def _get_state(self, root):
        summary = recovery.get_book_recovery_summary(str(root))
        return summary["status"], summary["reason"]

    def test_near_case_absent_journal_still_runs_normal_book_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_book(root)
            steps = _run_startup(root)
            self.assertEqual({"reset": True, "voices": True, "runs": True, "prune": True}, steps)

    def test_every_language_names_a_next_step_without_a_command_line(self):
        project = Path(__file__).resolve().parents[2]
        help_page = "https://github.com/on22s/alexandria-audiobook2/issues/new/choose"
        for language, suffix in (("en", ""), ("es-419", "_ES"), ("ja", "_JA"), ("zh-CN", "_CN")):
            with self.subTest(language):
                texts = json.loads((project / f"app/static/i18n/ui.{language}.json").read_text(encoding="utf-8"))
                damaged, folder, newer = (texts["safety.home.recovery.unreadable" + reason]
                                          for reason in ("", ".folder", ".newer"))
                guide = f"docs/guides/BOOK_SWITCH_RECOVERY{suffix}.md"
                for text in (damaged, folder, newer):
                    self.assertIn(guide, text)
                for words in (books.JOURNAL, help_page, "Files", "Open in File Explorer"):
                    self.assertIn(words, damaged)
                self.assertIn(books.JOURNAL, folder)
                self.assertIn("Update", newer)
                steps = (project / guide).read_text(encoding="utf-8")
                for words in (help_page, "**Files**", "**Open in File Explorer**", "**Reset**", "**Update**",
                              "**Ask AI**", "**Project Shell**", "`cmd`", "app\\env\\Scripts\\python"):
                    self.assertIn(words, steps)

    @given(
        payload=st.one_of(
            st.binary(min_size=0, max_size=256),
            st.integers(min_value=5, max_value=999).map(
                lambda version: json.dumps({
                    "version": version,
                    "phase": "publishing",
                    "workspace": ".book-switch-future",
                    "entries": [],
                }).encode("utf-8")
            ),
        ),
        restarts=st.integers(min_value=1, max_value=3),
    )
    @example(payload=b"{bad", restarts=2)
    @example(payload=b"", restarts=1)
    @example(payload=b"{}", restarts=1)
    @example(payload=b"[]", restarts=1)
    @example(payload=b"\x00\x00\x00\x00", restarts=2)
    @example(payload=b'{"version":99,"phase":"publishing","workspace":".book-switch-a","entries":[]}', restarts=2)
    def test_property_repeated_restarts_preserve_any_damaged_journal(self, payload, restarts):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            journal = root / books.JOURNAL
            journal.write_bytes(payload)
            if books.get_book_journal_status(root) == "valid":
                return
            for _ in range(restarts):
                steps = _run_startup(root)
                self.assertTrue(steps.get("runs"))
                self.assertEqual(payload, journal.read_bytes())
            with self.assertRaises((books.BookTransactionError, books.BookJournalMigrationRequired)):
                with books.ensure_book_state(str(root)):
                    pass
            self.assertEqual(payload, journal.read_bytes())


if __name__ == "__main__":
    unittest.main()
